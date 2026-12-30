"""读 Fluent 的网格文件（.msh）。ICEM CFD、Fluent Meshing、TurboGrid 都能导出这种格式，文本和二进制的都认。

文件由一节一节的 (编号 …) 组成：10 是节点，12 是单元，13 是面，39 和 45 是区域的名字。
前面加 20 是单精度二进制（2010），加 30 是双精度二进制（3010）。除了 39、45 以外，编号都是十六进制。
面的写法是：节点… c0 c1，按右手定则法向指向 c0；c1 是 0 表示这个面在边界上。
"""
from __future__ import annotations

import mmap
import re
from pathlib import Path

import numpy as np

from ..config import SimError

HEAD = re.compile(rb"\s*\(\s*(\d+)")
CHUNK = 1 << 24


def _hex(b) -> np.ndarray:
    """一大段空白分开的十六进制数 -> 整数。按块处理，几百兆的文件也不占太多内存。"""
    table = np.full(256, -1, np.int8)
    table[np.frombuffer(b"0123456789", np.uint8)] = np.arange(10)
    table[np.frombuffer(b"abcdef", np.uint8)] = table[np.frombuffer(b"ABCDEF", np.uint8)] = np.arange(10, 16)
    out, i, n = [], 0, len(b)
    while i < n:
        j = min(i + CHUNK, n)
        while j < n and b[j] > 32:                                    # 不在一个数的中间断开
            j += 1
        v = table[np.frombuffer(b[i:j], np.uint8)]
        on = v >= 0
        start = np.flatnonzero(on & ~np.r_[False, on[:-1]])
        if len(start):
            k = np.flatnonzero(on)
            s = np.searchsorted(k, start)                             # 每个数从第几个有效字符开始
            e = np.r_[s[1:], len(k)]
            p = np.repeat(e, e - s) - 1 - np.arange(len(k))           # 每一位的位权
            out.append(np.add.reduceat(v[k].astype(np.int64) << (4 * p), s))
        i = j
    return np.concatenate(out) if out else np.zeros(0, np.int64)


def _skip(b, i) -> int:
    """从左括号 i 开始，跳到和它配对的右括号之后。引号里的括号不算。"""
    d, q = 0, False
    for m in re.compile(rb'["()]').finditer(b, i):
        c = m[0]
        if c == b'"':
            q = not q
        elif not q:
            d += 1 if c == b"(" else -1
            if d == 0:
                return m.end()
    raise SimError("这个 .msh 文件不完整：括号没有配对")


def _records(a, n, start=0):
    """混合类型的面：每条记录第一个数是节点数。返回 (每条的开头, 节点数, 一共用掉几个数)。"""
    first, count, i, x = np.empty(n, np.int64), np.empty(n, np.int64), start, a.tolist() if len(a) < 5e7 else a
    for k in range(n):
        c = int(x[i])
        first[k], count[k] = i + 1, c
        i += c + 3
    return first, count, i - start


def _faces(a, n, kind):
    """一节面的数据 -> (off, lab, c0, c1)，节点编号从 0 开始，单元编号从 1 开始。"""
    if kind in (2, 3, 4):
        q = a[: n * (kind + 2)].reshape(n, kind + 2)
        return np.arange(n + 1) * kind, q[:, :kind].ravel() - 1, q[:, kind], q[:, kind + 1]
    first, count, _ = _records(a, n)
    off = np.r_[0, np.cumsum(count)]
    i = np.repeat(first - off[:-1], count) + np.arange(off[-1])
    return off, a[i] - 1, a[first + count], a[first + count + 1]


def read(path, check=None) -> dict:
    """{dim, points, cells, faces: [{zone, type, off, lab, c0, c1}], names: {区域编号: (类型, 名字)}}。
    check(单元数) 在读大块数据之前调用，嫌太大就在里面抛出错误。"""
    path = Path(path)
    if path.stat().st_size < 20:
        raise SimError(f"{path.name} 是空的")
    with open(path, "rb") as f, mmap.mmap(f.fileno(), 0, access=mmap.ACCESS_READ) as b:
        return _read(b, check or (lambda n: True))


def _read(b, check) -> dict:
    dim, pts, faces, tags, cells, i, size = 3, {}, [], [], 0, 0, len(b)
    total = 0
    while True:
        m = HEAD.match(b, i)
        if not m:
            j = b.find(b"(", i)                                       # 二进制段后面的说明文字，或者文件结束
            if j < 0:
                break
            m = HEAD.match(b, j)
            if not m:
                i = j + 1
                continue
        code, at = int(m[1]), b.find(b"(", m.start())
        kind, wide = code % 1000 if code >= 2000 else code, code // 1000
        if code in (39, 45):
            e = _skip(b, at)
            if t := re.match(rb"\(\s*\d+\s*\(\s*(\S+)\s+(\S+)\s+([^\s()]+)", b[at:e]):
                tags.append((t[1].decode("latin1"), t[2].decode("latin1"), t[3].decode("utf-8", "replace")))
            i = e
            continue
        if code == 2:
            e = _skip(b, at)
            dim = int(re.findall(rb"\d+", b[at:e])[1])
            i = e
            continue
        if kind not in (10, 12, 13):
            if code >= 2000:                                          # 用不到的二进制段：跳到它的结束标记
                e = b.find(b"End of Binary Section", at)
                i = size if e < 0 else b.find(b")", e) + 1
            else:
                i = _skip(b, at)
            continue
        h0 = b.find(b"(", at + 1)
        h1 = b.find(b")", h0)
        head = [int(x, 16) for x in b[h0 + 1:h1].split()]
        zone, lo, hi = head[:3]
        n = hi - lo + 1
        more = re.compile(rb"\s*([()])").match(b, h1 + 1)
        if not more or more[1] == b")":                               # 只有声明，没有数据
            if zone == 0 and kind == 10:
                total = hi
            elif zone == 0 and kind == 12:
                cells = max(cells, hi)
                check(cells)
            i = more.end() if more else h1 + 1
            continue
        d = more.end()
        if kind == 12:
            cells = max(cells, hi)
        if code < 2000:
            e = b.find(b")", d)
            if kind == 10:
                nd = head[4] if len(head) > 4 else dim
                x = np.fromstring(b[d:e], sep=" ")
                pts[lo] = x[: n * nd].reshape(n, nd)
            elif kind == 13:
                t = head[4] if len(head) > 4 else 0
                faces.append({"zone": zone, "type": head[3], **dict(zip(("off", "lab", "c0", "c1"), _faces(_hex(b[d:e]), n, t)))})
            i = b.find(b")", e + 1) + 1
        else:
            if kind == 10:
                nd, w = head[4] if len(head) > 4 else dim, 4 if wide == 2 else 8
                pts[lo] = np.frombuffer(b[d:d + n * nd * w], "<f4" if w == 4 else "<f8").reshape(n, nd).astype(float)
                d += n * nd * w
            elif kind == 13:
                t = head[4] if len(head) > 4 else 0
                if t in (2, 3, 4):
                    a = np.frombuffer(b[d:d + n * (t + 2) * 4], "<i4").astype(np.int64)
                else:
                    a = np.frombuffer(b[d:d + (min(size, d + n * 40 * 4) - d) // 4 * 4], "<i4").astype(np.int64)
                    a = a[: _records(a, n)[2]]
                faces.append({"zone": zone, "type": head[3], **dict(zip(("off", "lab", "c0", "c1"), _faces(a, n, t)))})
                d += len(a) * 4
            else:
                d += n * 4 if len(head) > 4 and head[4] == 0 else 0
            e = b.find(b"End of Binary Section", d)
            if e < 0 or e > d + 40:                                   # 有的程序不写结束标记，只写两个右括号
                q = re.compile(rb"\s*\)\s*\)").match(b, d)
                if not q:
                    raise SimError("这个 .msh 文件的二进制段读不通")
                i = q.end()
            else:
                i = b.find(b")", e) + 1
        if i <= 0:
            break
    if not pts or not faces:
        raise SimError("这个 .msh 文件里没有节点或没有面")
    P = np.zeros((max(max(k + len(v) - 1 for k, v in pts.items()), total), next(iter(pts.values())).shape[1]))
    for k, v in pts.items():
        P[k - 1:k - 1 + len(v)] = v
    return {"dim": dim, "points": P, "cells": cells, "faces": faces, "names": _names(tags, {f["zone"] for f in faces})}


def _names(tags, zones) -> dict:
    """区域的名字。规范里 39、45 的编号是十进制，也有程序写成十六进制：哪一种和面的编号对得上就用哪一种。"""
    best = {}
    for base in (10, 16):
        try:
            d = {int(z, base): (t, n) for z, t, n in tags}
        except ValueError:
            continue
        if len(zones & set(d)) > len(zones & set(best)):
            best = d
    return best


def areas(M) -> dict:
    """每个边界的面积。"""
    out = {}
    for name, p in M["patches"].items():
        o = M["off"][p["start"]:p["start"] + p["n"] + 1]
        out[name] = float(np.linalg.norm(_area(M["points"], o - o[0], M["lab"][o[0]:o[-1]])[1], axis=1).sum()) if p["n"] else 0.0
    return out


def foam(M, patch) -> dict:
    """整理成 OpenFOAM 的次序：{points, off, lab, owner, neighbour, patches: {边界: {start, n}}, volume}。

    patch(区域名, 这个区域各个面的中心) 返回它在平台里叫什么。"""
    if M["dim"] != 3:
        raise SimError("这个 .msh 是二维的")
    F, X = M["faces"], M["points"]
    c0, c1 = (np.concatenate([f[k] for f in F]).astype(np.int64) for k in ("c0", "c1"))
    n = np.concatenate([np.diff(f["off"]) for f in F])
    lab = np.concatenate([f["lab"] for f in F])
    off = np.r_[0, np.cumsum(n)]
    if lab.min() < 0 or lab.max() >= len(X):
        raise SimError("这个 .msh 里的面用到了不存在的节点")
    used = np.zeros(len(X), bool)                                     # 有的导出会带上没有用到的点
    used[lab] = True
    if not used.all():
        X, lab = X[used], (np.cumsum(used) - 1)[lab]
    # 文件里的法向指向 c0。OpenFOAM 要从小号单元指向大号单元，边界上指向外面
    own = np.where(c1 == 0, c0, np.where(c0 == 0, c1, np.minimum(c0, c1)))
    nb = np.where((c0 == 0) | (c1 == 0), 0, np.maximum(c0, c1))
    turn = own == c0
    C, S = _area(X, off, lab)
    d = np.einsum("ij,ij->i", C - X.mean(0), np.where(turn[:, None], -S, S)) / 3
    m = int(max(own.max(), nb.max())) + 1
    seen = np.bincount(own, minlength=m) + np.bincount(nb, minlength=m)
    vol = np.bincount(own, d, m) - np.bincount(nb, np.where(nb > 0, d, 0), m)
    if (seen[1:] == 0).any():
        raise SimError(f"这个 .msh 里有 {(seen[1:] == 0).sum()} 个单元没有面")
    if (vol[1:] < 0).sum() > (vol[1:] > 0).sum():                     # 整个文件的朝向是反的
        turn, vol = ~turn, -vol
    out, key, names = nb == 0, np.full(len(own), -1), []
    for k, f in enumerate(F):
        i = np.flatnonzero(out[(a := sum(len(x["c0"]) for x in F[:k])):a + len(f["c0"])]) + a
        if len(i):
            p = patch(M["names"].get(f["zone"], ("", ""))[1], C[i])
            if p not in names:
                names.append(p)
            key[i] = names.index(p)
    inner, rim = np.flatnonzero(~out), np.flatnonzero(out)
    inner = inner[np.lexsort((nb[inner], own[inner]))]
    rim = rim[np.lexsort((own[rim], key[rim]))]
    order = np.r_[inner, rim]
    k = n[order]
    o = np.r_[0, np.cumsum(k)]
    pos, kk = np.arange(o[-1]) - np.repeat(o[:-1], k), np.repeat(k, k)      # 在这个面里是第几个点
    pos = np.where(np.repeat(turn[order], k), (kk - pos) % kk, pos)   # 翻面时保持第一个点不变
    patches, at = {}, len(inner)
    for q, name in enumerate(names):
        patches[name] = {"start": at, "n": int((key == q).sum())}
        at += patches[name]["n"]
    return {"points": X, "off": o, "lab": lab[np.repeat(off[order], k) + pos], "owner": own[order] - 1, "neighbour": nb[inner] - 1, "patches": patches, "volume": vol[1:]}


def _area(X, off, lab):
    """每个面的中心和面积矢量。"""
    n = np.diff(off)
    i = np.repeat(np.arange(len(n)), n)
    add = lambda v: np.stack([np.bincount(i, v[:, k], len(n)) for k in range(3)], 1)
    c = add(X[lab]) / n[:, None]
    nxt = np.arange(len(lab)) + 1
    nxt[off[1:] - 1] = off[:-1]
    return c, add(np.cross(X[lab] - c[i], X[lab[nxt]] - c[i]) / 2)
