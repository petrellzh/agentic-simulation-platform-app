"""给网页三维视图准备网格：外表面和剖切面（不切开单元，沿单元边缘剖开，能看到边界层和加密）。"""
from __future__ import annotations

import json
from functools import lru_cache
from pathlib import Path

import numpy as np

from .. import config
from ..config import read_json
from ..foam.files import read_mesh
from ..pack import pack

MAX = 700_000


def regions(case: Path):
    """OpenFOAM 网格所在的目录：部件名 -> polyMesh。"""
    m = read_json(case / "网格" / "info.json") or {}
    if m.get("free"):                                                 # 自由算例：主算例可能在子文件夹里
        from ..foam.free import regions as R
        return R(case / "计算" / (m.get("folder") or "."))
    c = case / "计算" / "constant"
    out = {p.parent.name: p for p in sorted(c.glob("*/polyMesh"))}
    if (c / "polyMesh" / "owner").exists():
        out[""] = c / "polyMesh"
    return out


@lru_cache(maxsize=4)
def _load(path: str, stamp: float):
    M = read_mesh(Path(path))
    off, lab = M["off"], M["lab"]
    n = np.diff(off)
    fc = np.add.reduceat(M["points"][lab], off[:-1]) / n[:, None]
    nc = int(max(M["owner"].max(), M["neighbour"].max() if len(M["neighbour"]) else 0)) + 1
    s, c = np.zeros((nc, 3)), np.zeros(nc)
    for o, f in ((M["owner"], fc), (M["neighbour"], fc[: len(M["neighbour"])])):
        np.add.at(s, o, f)
        np.add.at(c, o, 1)
    M["cc"], M["fc"], M["cells"] = s / c[:, None], fc, nc
    return M


def load(p: Path):
    return _load(str(p), next(q for q in (p / "owner", p / "owner.gz") if q.exists()).stat().st_mtime)


def polygons(M, ids, flip=None):
    """一批面 -> (点, 三角形, 边线, 每个三角形对应的面序号)。"""
    off, lab = M["off"], M["lab"]
    n = off[ids + 1] - off[ids]
    tot = int(n.sum())
    if not tot:
        z = np.zeros((0, 3))
        return z, np.zeros((0, 3), int), np.zeros((0, 2), int), np.zeros(0, int), z
    start = np.r_[0, np.cumsum(n)[:-1]]
    pos = np.arange(tot) - np.repeat(start, n) + np.repeat(off[ids], n)
    v = lab[pos]
    k = np.arange(tot) - np.repeat(start, n)
    nxt = np.where(k + 1 == np.repeat(n, n), np.arange(tot) - k, np.arange(tot) + 1)
    face = np.repeat(np.arange(len(ids)), n)
    mid = (k >= 1) & (k + 1 < np.repeat(n, n))
    i = np.flatnonzero(mid)
    tri = np.c_[i - k[i], i, i + 1]
    if flip is not None:
        f = flip[face[i]]
        tri[f] = tri[f][:, ::-1]
    p = M["points"][v]
    q = p[tri]
    nn = np.cross(q[:, 1] - q[:, 0], q[:, 2] - q[:, 0])
    nor = np.zeros((len(ids), 3))
    np.add.at(nor, face[i], nn)
    nor /= np.maximum(np.linalg.norm(nor, axis=1, keepdims=True), 1e-300)
    a, b = v, v[nxt]
    e = np.sort(np.c_[a, b], axis=1)
    _, u = np.unique(e, axis=0, return_index=True)
    return p, tri, np.c_[np.arange(tot), nxt][u], face[i], nor[face]


def write(case: Path, info: dict, spec: dict):
    (case / "网格" / "view.bin").write_bytes(build(case, info))


def build(case: Path, info: dict, cut=None) -> bytes:
    """cut: {"axis": 0-2, "at": 0-1 的位置, "side": 1/-1}。"""
    s = info["scale"]
    P, T, L, G, N, groups, off = [], [], [], [], [], [], 0
    two = info["dim"] != "3d"
    kinds = {b["name"]: b["kind"] for b in info["bodies"]}
    alone = next((n for n, k in kinds.items() if k == "fluid"), "")      # 只有一个流体区时，网格文件里没有写它的名字

    def add(M, ids, name, region, flip=None, inside=False):
        nonlocal off
        if not len(ids):
            return
        step = int(np.ceil(len(ids) / MAX))
        p, t, e, _, n = polygons(M, ids[::step], None if flip is None else flip[::step])
        part = region if region in kinds else alone
        groups.append({"name": name, "region": part, "kind": kinds.get(part, "solid"), "inside": inside, "faces": int(len(ids))})
        P.append(p / s)
        T.append(t + off)
        L.append(e + off)
        N.append(n)
        G.append(np.full(len(p), len(groups) - 1))
        off += len(p)
    for reg, path in regions(case).items():
        M = load(path)
        keep = None
        if cut:
            lo, hi = np.array(info["bbox"]) * s
            ax = cut["axis"]
            keep = (M["cc"][:, ax] - (lo[ax] + (hi[ax] - lo[ax]) * cut["at"])) * cut.get("side", 1) <= 1e-6 * (hi[ax] - lo[ax])      # 单元中心正好在剖面上的，都算在留下的这一半
        for n, q in M["patches"].items():
            if two and q["type"] not in ("empty", "wedge"):
                continue
            ids = np.arange(q["start"], q["start"] + q["n"])
            if two:                                                   # 二维只画正面
                ids = ids[M["fc"][ids][:, 2] > M["cc"][M["owner"][ids]][:, 2]]
            if keep is not None:
                ids = ids[keep[M["owner"][ids]]]
            add(M, ids, n, reg)
        if keep is not None:
            ni = len(M["neighbour"])
            a, b = keep[M["owner"][:ni]], keep[M["neighbour"]]
            ids = np.flatnonzero(a != b)
            add(M, ids, "剖面", reg, flip=~a[ids], inside=True)
    f = case / "网格" / "solid.npz"
    if f.exists() and (case / "网格" / "solid.json").exists():
        d = config.npz(f)
        pts = d["points"]
        names = {i: x["name"] for i, x in enumerate(info["faces"] if not two else info["edges"])}
        if not two:
            t6, tg = d["face_9"], d["ftag_9"]
            for n in sorted(set(names[i] for i in tg)):
                q = t6[np.array([names[i] == n for i in tg])]
                u, inv = np.unique(q[:, :3], return_inverse=True)
                t = inv.reshape(-1, 3)
                p = pts[u]
                nn = np.zeros_like(p)
                w = np.cross(p[t[:, 1]] - p[t[:, 0]], p[t[:, 2]] - p[t[:, 0]])
                for k in range(3):
                    np.add.at(nn, t[:, k], w)
                nn /= np.maximum(np.linalg.norm(nn, axis=1, keepdims=True), 1e-300)
                groups.append({"name": n, "region": "结构", "inside": False, "faces": len(t)})
                P.append(p); T.append(t + off); N.append(nn); G.append(np.full(len(p), len(groups) - 1))
                L.append(np.unique(np.sort(np.r_[t[:, [0, 1]], t[:, [1, 2]], t[:, [2, 0]]], axis=1), axis=0) + off)
                off += len(p)
        else:
            for i, b in enumerate(sorted(set(info["order"]))):
                for et, k in ((9, 3), (16, 4), (10, 4)):
                    c = d.get(f"cell_{i}_{et}")
                    if c is None:
                        continue
                    c = c[:, :k]
                    tri = np.r_[c[:, :3], c[:, [0, 2, 3]]] if k == 4 else c
                    groups.append({"name": b, "region": "结构", "inside": False, "faces": len(c)})
                    P.append(pts); T.append(tri + off); N.append(np.tile([0, 0, 1.0], (len(pts), 1))); G.append(np.full(len(pts), len(groups) - 1))
                    L.append(np.unique(np.sort(np.concatenate([np.c_[c[:, j], c[:, (j + 1) % k]] for j in range(k)]), axis=1), axis=0) + off)
                    off += len(pts)
    if not P:
        return pack({"kind": "mesh", "groups": []}, {})
    cat = np.concatenate
    return pack({"kind": "mesh", "unit": info["unit"], "dim": info["dim"], "bbox": info["bbox"], "groups": groups}, {"position": cat(P), "normal": cat(N), "index": cat(T), "lines": cat(L), "group": cat(G)})
