"""分块：把一个实体自动切成六面体块。blockMesh 和 ICEM CFD 的结构化网格都从这里来。

  python -m sim.mesh.blocks 任务.json        读几何，把每个部件的分块写进 几何/blocks.json

分块只和几何有关，几何不变就只做一次；每条边分几段、两头多密，另外由 spacing.py 定。
三维实体按两种办法切：
  叠层      每个面不是平行就是垂直于某个方向（长方体、台阶、翅片、圆柱绕流、板上的方块、变径直管）：
            把各层的轮廓叠在一张截面上分块，再沿这个方向一层层叠起来
  沿路径    两头是平面，中间一圈一圈的面首尾相接（弯管、锥管、喷管、变截面风道）：
            一头的截面分块，沿着侧面一节节推到另一头
二维直接把截面分块。切完检查有没有翻转的块、体积对不对，不合格就说明原因。
"""
from __future__ import annotations

import json
import math
import sys
import time
from pathlib import Path

import numpy as np

from .section import Curve, Flat, Loop, No, patch, split, trace, uniq

VERSION = 2
GOOD = 0.12                                                           # 最差的角：低于它就算切坏了


# ---------------------------------------------------------------- 主进程用
def load(folder, info, names) -> dict:
    """每个部件的分块：{部件: {ok, why, form, straight, V, H, E, F, ...}}。没算过的现算。"""
    from ..config import read_json, write_json
    from ..config import SimError
    from . import plan
    folder = Path(folder)
    p, src = folder / "几何" / "blocks.json", folder / "几何" / "model.brep"
    key = [VERSION, src.stat().st_mtime_ns if src.exists() else 0, src.stat().st_size if src.exists() else 0]
    old = read_json(p) or {}
    got = old.get("bodies", {}) if old.get("key") == key else {}
    miss = [n for n in names if n not in got]
    if miss:
        if not src.exists():
            return {n: {"ok": False, "why": "它是三角网格文件（STL），没有 CAD 曲面，分不了块"} for n in names}
        job = folder / "几何" / "blocks_job.json"
        write_json(job, {"folder": str(folder), "bodies": miss})
        try:
            r = plan.call_gmsh(job, lambda s: None, None, 120, "sim.mesh.blocks")
            got = {**got, **r["bodies"]}
        except SimError as e:
            got = {**got, **{n: {"ok": False, "why": f"自动分块没有完成：{str(e).splitlines()[0][:200]}"} for n in miss}}
        write_json(p, {"key": key, "bodies": got})
    return {n: got.get(n) or {"ok": False, "why": "分不了块"} for n in names}


# 这些原因只对查程序的人有用，给用户看的是概括的说法
INNER = ("既不平行", "首尾相接", "接不上", "没有闭合", "缩成了一点", "收成了一个尖点", "共用一个面", "没有分出块", "四条边的", "上下两个底面", "只有一个面", "出现了两次", "侧面太多", "节数不一样", "别的面", "没有落在", "斜着的分界线", "还有分界点", "没有填满", "不出对得上", "对不上")


def check(folder, info, names) -> dict:
    return {n: {k: v for k, v in d.items() if k in ("ok", "why", "form", "straight", "blocks")} for n, d in load(folder, info, names).items()}


# ---------------------------------------------------------------- CAD 实体
class Line3:
    """一条空间曲线，按弧长取点。"""

    def __init__(self, M, c):
        (a,), (b,) = M.getParametrizationBounds(1, c)
        self.M, self.tag, self.straight = M, c, M.getType(1, c) == "Line"
        self.t = np.linspace(a, b, 2 if self.straight else 513)
        self.p = np.array(M.getValue(1, c, self.t)).reshape(-1, 3)
        self.s = np.r_[0, np.cumsum(np.linalg.norm(np.diff(self.p, axis=0), axis=1))]
        self.L = float(self.s[-1])

    def at(self, s):
        s = np.atleast_1d(np.asarray(s, float))
        if self.straight:
            return self.p[0] + (self.p[1] - self.p[0]) * (s / self.L)[:, None]
        return np.array(self.M.getValue(1, self.tag, np.interp(s, self.s, self.t))).reshape(-1, 3)


class Solid:
    """一个实体：面、边和它们之间的关系。"""

    def __init__(self, g, vol, name):
        M, occ = g.model, g.model.occ
        self.M, self.vol, self.name = M, vol, name
        self.faces = sorted({t for _, t in M.getBoundary([(3, vol)], combined=False, oriented=False)})
        self.kind = {t: M.getType(2, t) for t in self.faces}
        self.loops = {t: [[abs(int(c)) for c in l] for l in occ.getCurveLoops(t)[1]] for t in self.faces}
        self.up = {}
        for t, ls in self.loops.items():
            for c in (c for l in ls for c in l):
                self.up.setdefault(c, set()).add(t)
        self.volume, self._c = occ.getMass(3, vol), {}
        b = np.array(M.getBoundingBox(3, vol)).reshape(2, 3)
        self.D = float((b[1] - b[0]).max())

    def curve(self, c) -> Line3:
        if c not in self._c:
            self._c[c] = Line3(self.M, c)
        return self._c[c]

    def normals(self, t):
        a, b = (np.array(v) for v in self.M.getParametrizationBounds(2, t))
        g = [0.13, 0.5, 0.87]
        return np.array(self.M.getNormal(t, [q for i in g for j in g for q in (a[0] + i * (b[0] - a[0]), a[1] + j * (b[1] - a[1]))])).reshape(-1, 3)

    def has(self, p) -> bool:
        return bool(self.M.isInside(3, self.vol, [float(x) for x in p]))

    def side_name(self, c, among):
        return next((self.name[t] for t in self.up[c] if t in among), "")


def chain(cs, tol):
    """一圈曲线首尾接好：[(曲线, 是不是反向)]。"""
    rest = list(cs)
    d = lambda a, b: float(np.linalg.norm(a - b))
    first = rest.pop(0)
    if rest and min(d(first.p[-1], q) for r in rest for q in (r.p[0], r.p[-1])) > tol:
        raise No("有一圈边接不上")
    out, end = [(first, False)], first.p[-1]
    while rest:
        k = min(range(len(rest)), key=lambda i: min(d(end, rest[i].p[0]), d(end, rest[i].p[-1])))
        r = rest.pop(k)
        a, b = d(end, r.p[0]), d(end, r.p[-1])
        if min(a, b) > tol:
            raise No("有一圈边接不上")
        out.append((r, b < a))
        end = r.p[0] if b < a else r.p[-1]
    if d(end, first.p[0]) > tol:
        raise No("有一圈边没有闭合")
    return out


def loop2(S, cs, o, E, among=()):
    """空间里的一圈边 -> 平面坐标里的 Loop。"""
    out = []
    for c, back in chain([S.curve(c) for c in cs], 1e-5 * S.D):
        q = Curve(lambda s, c=c: (c.at(s) - o) @ E.T, c.L, c.tag, S.side_name(c.tag, among))
        out.append(q.flip() if back else q)
    return Loop(out)


# ---------------------------------------------------------------- 三维的块
class Blocks:
    """顶点 V，六面体 H（0123 是底，4567 是对应的顶），弯曲的边 E {(a, b): 点}，a < b。"""

    def __init__(self):
        self.V, self.H, self.E = [], [], {}

    def v(self, p):
        self.V.append(np.asarray(p, float))
        return len(self.V) - 1

    def bend(self, a, b, pts):
        pts = np.asarray(pts, float)
        u, w = pts[-1] - pts[0], pts - pts[0]
        c = float(u @ u)
        if a == b or c == 0:
            raise No("有一条边缩成了一点")
        if np.linalg.norm(w - np.outer(w @ u / c, u), axis=1).max() > 1e-7 * math.sqrt(c):
            self.E[(a, b) if a < b else (b, a)] = pts if a < b else pts[::-1]

    def hexa(self, bot, top):
        p = [self.V[i] for i in (*bot, *top)]
        n = np.cross(p[2] - p[0], p[3] - p[1])
        self.H.append((*bot, *top) if n @ (sum(p[4:]) - sum(p[:4])) > 0 else (*top, *bot))

    def outside(self) -> list:
        """只属于一个块的面，点的顺序朝外。"""
        seen = {}
        for h in self.H:
            for f in HEX:
                q = tuple(h[i] for i in f)
                seen.setdefault(tuple(sorted(q)), []).append(q)
        if any(len(v) > 2 for v in seen.values()):
            raise No("有三个块共用一个面")
        return [v[0] for v in seen.values() if len(v) == 1]

    def edge(self, a, b, n):
        return along(self.V, self.E, a, b, np.linspace(0, 1, n))


HEX = ((0, 3, 2, 1), (4, 5, 6, 7), (0, 1, 5, 4), (1, 2, 6, 5), (2, 3, 7, 6), (3, 0, 4, 7))
RIB = (((0, 1), (3, 2), (7, 6), (4, 5)), ((0, 3), (1, 2), (5, 6), (4, 7)), ((0, 4), (1, 5), (2, 6), (3, 7)))      # 三个方向各四条平行的边


def along(V, E, a, b, t):
    """边 a → b 上按长度比例 t 取的点。"""
    t = np.asarray(t, float)
    p = E.get((a, b) if a < b else (b, a))
    if p is None:
        return np.outer(1 - t, V[a]) + np.outer(t, V[b])
    p = np.asarray(p, float)
    p = p if a < b else p[::-1]
    s = np.r_[0, np.cumsum(np.linalg.norm(np.diff(p, axis=0), axis=1))]
    return np.stack([np.interp(t * s[-1], s, p[:, k]) for k in range(p.shape[1])], 1)


def fill(ribs, w=None):
    """十二条边 -> 块里面的点。和 blockMesh 的算法一样：每个点按到各条边的远近加权，公共面上的点只由这个面的四条边决定，相邻的块对得上。

    ribs: 三个方向各四条边的点，每条边的顺序和 RIB 一致。w: 每条边上点的位置（0..1），没有给就按均匀的算。返回 [i, j, k, 3]。"""
    n = [len(r[0]) for r in ribs]
    w = w or [[np.linspace(0, 1, n[d])] * 4 for d in range(3)]
    I = np.arange(n[0])[:, None, None], np.arange(n[1])[None, :, None], np.arange(n[2])[None, None, :]
    x, y, z = ([np.asarray(w[d][k])[I[d]] for k in range(4)] for d in range(3))
    no = lambda v: 1 - v
    W = [[no(x[0]) * no(y[0]) * no(z[0]) + x[0] * no(y[1]) * no(z[1]), no(x[1]) * y[0] * no(z[3]) + x[1] * y[1] * no(z[2]), no(x[2]) * y[3] * z[3] + x[2] * y[2] * z[2], no(x[3]) * no(y[3]) * z[0] + x[3] * no(y[2]) * z[1]],
         [no(y[0]) * no(x[0]) * no(z[0]) + y[0] * no(x[1]) * no(z[3]), no(y[1]) * x[0] * no(z[1]) + y[1] * x[1] * no(z[2]), no(y[2]) * x[3] * z[1] + y[2] * x[2] * z[2], no(y[3]) * no(x[3]) * z[0] + y[3] * no(x[2]) * z[3]],
         [no(z[0]) * no(x[0]) * no(y[0]) + z[0] * no(x[3]) * no(y[3]), no(z[1]) * x[0] * no(y[1]) + z[1] * x[3] * no(y[2]), no(z[2]) * x[1] * y[1] + z[2] * x[2] * y[2], no(z[3]) * no(x[1]) * y[0] + z[3] * no(x[2]) * y[3]]]
    X = 0.0
    for d in range(3):
        s = sum(W[d])
        for k in range(4):
            p = np.asarray(ribs[d][k])
            line = p[0] + (p[-1] - p[0]) * np.asarray(w[d][k])[:, None]
            X = X + (W[d][k] / s)[..., None] * (line / 3 + (p - line))[I[d]]
    return X


def worst(B) -> tuple:
    """(最差的角, 总体积)。每个块里取一些点看有没有翻转。"""
    low, vol = 1.0, 0.0
    for h in B.H:
        n = 9 if any(tuple(sorted((h[a], h[b]))) in B.E for r in RIB for a, b in r) else 3
        X = fill([[B.edge(h[a], h[b], n) for a, b in RIB[d]] for d in range(3)])
        q, v = jac(X)
        low, vol = min(low, q), vol + v
    return low, vol


def jac(X) -> tuple:
    """一块结构化网格点的最差角（归一化的雅可比）和体积。"""
    D = [np.diff(X, axis=d) for d in range(3)]
    low, vol = 1.0, 0.0
    for i in (0, 1):
        for j in (0, 1):
            for k in (0, 1):
                s = lambda q: slice(q, None) if q else slice(None, -1)
                a, b, c = D[0][:, s(j), s(k)], D[1][s(i), :, s(k)], D[2][s(i), s(j), :]
                v = np.einsum("...i,...i->...", np.cross(a, b), c)
                L = np.linalg.norm(a, axis=-1) * np.linalg.norm(b, axis=-1) * np.linalg.norm(c, axis=-1)
                low, vol = min(low, float((v / np.maximum(L, 1e-300)).min())), vol + float(v.sum()) / 8
    return low, vol


def finish(B, S, form, skin, straight=False) -> dict:
    """检查，并认出每个外表面属于哪个 CAD 面。"""
    if not B.H:
        raise No("没有分出块")
    if len(B.H) > 1500:
        raise No(f"要分成 {len(B.H)} 块，太多了")
    q, v = worst(B)
    if q < GOOD:
        raise No("分出来的块太歪，有的翻转了" if q <= 0 else "分出来的块太歪")
    if abs(v / S.volume - 1) > 0.03:
        raise No("分出来的块没有填满实体")
    out = B.outside()
    mid = np.array([(B.edge(a, b, 3)[1] + B.edge(b, c, 3)[1] + B.edge(c, d, 3)[1] + B.edge(d, a, 3)[1]) / 2 - (B.V[a] + B.V[b] + B.V[c] + B.V[d]) / 4 for a, b, c, d in out])
    k, far = nearest(mid, *skin)
    if far.max() > 0.02 * S.D:
        raise No("有的块表面没有落在几何表面上")
    # 每个边界的面积都要对得上：对不上说明有的块表面跨在两个边界上，那一片会被整个算给其中一个
    have, want = {}, {}
    for f, i in zip(out, k):
        have[S.called[i]] = have.get(S.called[i], 0) + face(B, *f)
    for t in S.faces:
        want[S.name[t]] = want.get(S.name[t], 0) + S.M.occ.getMass(2, t)
    off(have, want)
    return {"ok": True, "why": "", "form": form, "straight": straight, "blocks": len(B.H), "worst": round(q, 3), "V": np.round(np.array(B.V), 12).tolist(), "H": [list(map(int, h)) for h in B.H],
            "E": [[int(a), int(b), np.asarray(p).tolist()] for (a, b), p in B.E.items()], "F": [[*map(int, f), int(i)] for f, i in zip(out, k)]}


def face(B, a, b, c, d) -> float:
    """块的一个表面有多大。"""
    X = patch(*(along(B.V, B.E, i, j, np.linspace(0, 1, 9)) for i, j in ((a, b), (b, c), (d, c), (a, d))))
    p, q = X[1:, 1:] - X[:-1, :-1], X[1:, :-1] - X[:-1, 1:]
    return float(np.linalg.norm(np.cross(p, q), axis=-1).sum() / 2)


def off(have, want, most=0.03):
    """每个边界的面积（二维是长度）和几何差多少，差多了就不能用。"""
    for n, w in want.items():
        if abs(have.get(n, 0) / max(w, 1e-300) - 1) > most:
            raise No(f"边界 {n} 的边线落在块的中间，自动分块对不齐")


def nearest(X, P, T, F):
    """离每个点最近的三角形属于哪个面，以及距离。"""
    A, B, C = P[T[:, 0]], P[T[:, 1]], P[T[:, 2]]
    ab, ac = B - A, C - A
    face, dist = np.zeros(len(X), int), np.zeros(len(X))
    d00, d01, d11 = (ab * ab).sum(1), (ab * ac).sum(1), (ac * ac).sum(1)
    det = np.maximum(d00 * d11 - d01**2, 1e-300)

    def seg(p, a, d):
        t = np.clip(((p - a) * d).sum(1) / np.maximum((d * d).sum(1), 1e-300), 0, 1)
        return np.linalg.norm(p - a - t[:, None] * d, axis=1)
    for i, p in enumerate(X):
        w = p - A
        d20, d21 = (w * ab).sum(1), (w * ac).sum(1)
        v, u = (d11 * d20 - d01 * d21) / det, (d00 * d21 - d01 * d20) / det
        on = (v >= 0) & (u >= 0) & (u + v <= 1)
        d = np.where(on, np.linalg.norm(w - v[:, None] * ab - u[:, None] * ac, axis=1), np.minimum(np.minimum(seg(p, A, ab), seg(p, A, ac)), seg(p, B, C - B)))
        k = int(d.argmin())
        face[i], dist[i] = F[k], d[k]
    return face, dist


# ---------------------------------------------------------------- 叠层
def layered(S, a, skin):
    """沿 a 方向叠层。"""
    from .sweep import frame
    R = frame(a)
    E, tol = R[:2], 1e-6 * S.D
    caps, sides = [], []
    for t in S.faces:
        n = S.normals(t)
        if S.kind[t] == "Plane" and abs(n[0] @ a) > 1 - 1e-8:
            caps.append(t)
        elif np.abs(n @ a).max() < 1e-5:
            sides.append(t)
        else:
            raise No("有的面既不平行、也不垂直于同一个方向")
    z = []
    for c in {c for t in S.faces for l in S.loops[t] for c in l}:
        p = S.curve(c).p
        h = p @ a
        if np.ptp(h) < tol:
            z.append(float(h.mean()))
        elif np.linalg.norm(np.ptp(p @ E.T, axis=0)) > tol:
            raise No("侧面上有斜着的分界线")
    z = uniq(z, 10 * tol)
    if len(z) < 2:
        raise No("没有上下两个底面")
    mids, o = (z[1:] + z[:-1]) / 2, np.zeros(3)
    loops = []
    for t in caps:
        for l in S.loops[t]:
            q = loop2(S, l, o, E, sides)
            old = next((i for i, p in enumerate(loops) if abs(p.area - q.area) < 1e-6 * S.D**2 and np.linalg.norm(p.mid - q.mid) < 1e-5 * S.D and abs(p.L - q.L) < 1e-5 * S.D), None)
            if old is None:
                loops.append(q)
            elif len(q.c) > len(loops[old].c):
                loops[old] = q
    has = lambda p, h: S.has(p[0] * R[0] + p[1] * R[1] + h * a)
    # 侧面也许只在某一段高度上换了边界（底板的底面中间一块贴着芯片）：轮廓在这里也要断开，块才不会跨在两个边界上
    change = [S.curve(c).p[0] @ E.T for c, f in S.up.items() if len({S.name[t] for t in f}) > 1 and np.ptp(S.curve(c).p @ a) > tol]
    loops = [l.cut(change) for l in loops] if change else loops
    loops.sort(key=lambda l: -l.area)
    outer, holes, inner = loops[0], [], []
    for l in loops[1:]:
        p = l.mid if l.has(l.mid) else (l.at(0.0)[0] + l.at(l.L / 2)[0]) / 2
        (inner if any(has(p, h) for h in mids) or not l.has(p) else holes).append(l)
    F, text = split(outer, holes, inner, lambda p: any(has(p, h) for h in mids))
    B, at = Blocks(), {}

    def node(v, k):
        if (v, k) not in at:
            at[v, k] = B.v(F.V[v] @ E + z[k] * a)
        return at[v, k]
    for q in F.Q:
        m = sum(F.line(q[i], q[(i + 1) % 4], 3)[1] for i in range(4)) / 2 - sum(F.V[i] for i in q) / 4
        for k, h in enumerate(mids):
            if has(m, h):
                B.hexa([node(i, k) for i in q], [node(i, k + 1) for i in q])
    for (i, j), p in F.E.items():
        for k in range(len(z)):
            if (i, k) in at and (j, k) in at:
                B.bend(at[i, k], at[j, k], p @ E + z[k] * a)
    prism = len(z) == 2 and len(caps) == 2
    side = "" if prism else f"，叠 {len(z) - 1} 层"
    return finish(B, S, text + side, skin, prism)


# ---------------------------------------------------------------- 沿路径
class Strip:
    """一个侧面，夹在前后两圈边之间。carry 把前一圈上的点沿着这个面送到后一圈。"""

    def __init__(self, S, f, cs, whole):
        self.S, self.f, self.cs = S, f, cs
        L = [S.curve(c) for c in cs]
        mine = [c for l in S.loops[f] for c in l]
        rest = [c for c in dict.fromkeys(mine) if c not in cs and S.up[c] != {f}]
        if whole:                                                     # 围成一圈的面：圆柱、圆锥、弯管
            if not rest:
                raise No("侧面收成了一个尖点")
            chain([S.curve(c) for c in rest], 1e-5 * S.D)
            self.opp = rest
            M = S.M
            uv = lambda p: np.array(M.getParametrization(2, f, p.ravel().tolist())).reshape(-1, 2)
            A, Z = uv(np.concatenate([q.p for q in L])), uv(np.concatenate([S.curve(c).p for c in rest]))
            a, b = (np.array(v) for v in M.getParametrizationBounds(2, f))
            self.d = int(np.argmin(np.ptp(A, axis=0) / (b - a)))      # 沿路径的参数方向
            i = 1 - self.d
            k = np.argsort(Z[:, i])
            self.to, self.turn = (Z[k, i], Z[k, self.d]), float(b[i] - a[i])
            self.uv, self.side = uv, None
        else:
            self.uv = None
            q = order(L, 1e-5 * S.D)
            self.a = np.concatenate([(c.p[::-1] if r else c.p) for c, r in q])
            ends, left = [self.a[0], self.a[-1]], []
            for e in ends:                                            # 两条侧边：从这一圈的两端出发
                c = next((c for c in rest if c not in left and min(np.linalg.norm(S.curve(c).p[0] - e), np.linalg.norm(S.curve(c).p[-1] - e)) < 1e-5 * S.D), None)
                if c is None:
                    raise No("侧面不是四条边的")
                left.append(c)
            self.opp = [c for c in rest if c not in left]
            if not self.opp:
                raise No("侧面收成了一个尖点")
            back = lambda c, e: np.linalg.norm(S.curve(c).p[-1] - e) < np.linalg.norm(S.curve(c).p[0] - e)
            self.side = [(S.curve(c), back(c, e)) for c, e in zip(left, ends)]
            q = order([S.curve(c) for c in self.opp], 1e-5 * S.D)
            b = np.concatenate([(c.p[::-1] if r else c.p) for c, r in q])
            tip = self._side(0, np.array([1.0]))[0]
            if np.linalg.norm(b[-1] - tip) < np.linalg.norm(b[0] - tip):
                b = b[::-1]
            if np.linalg.norm(b[0] - tip) > 1e-4 * S.D or np.linalg.norm(b[-1] - self._side(1, np.array([1.0]))[0]) > 1e-4 * S.D:
                raise No("侧面不是四条边的")
            self.b = b
            self.sa, self.sb = (np.r_[0, np.cumsum(np.linalg.norm(np.diff(x, axis=0), axis=1))] for x in (self.a, self.b))
            self.L = L

    def _side(self, i, t):
        c, back = self.side[i]
        return c.at((1 - t if back else t) * c.L)

    def far(self, P):
        """点到这个面前一圈边的距离。"""
        return np.min([_to(P, self.S.curve(c).p) for c in self.cs], axis=0)

    def carry(self, P, ts):
        """返回 [len(ts), len(P), 3]。"""
        M, t = self.S.M, np.asarray(ts, float)[:, None]
        if self.uv:
            A = self.uv(P)
            i = 1 - self.d
            x, y = self.to
            z = np.interp(A[:, i], x, y, period=self.turn) if self.turn else np.interp(A[:, i], x, y)
            q = np.empty((len(ts), len(P), 2))
            q[..., i], q[..., self.d] = A[:, i], (1 - t) * A[:, self.d] + t * z
            return np.array(M.getValue(2, self.f, q.ravel().tolist())).reshape(len(ts), len(P), 3)
        u = _where(P, self.a) / self.sa[-1]
        at = lambda s, x: np.stack([np.interp(u * s[-1], s, x[:, k]) for k in range(3)], 1)
        opp, l, r = at(self.sb, self.b), self._side(0, t[:, 0]), self._side(1, t[:, 0])
        t, u = t[:, :, None], u[None, :, None]
        X = (1 - t) * P + t * opp + (1 - u) * l[:, None] + u * r[:, None] - ((1 - u) * (1 - t) * self.a[0] + u * (1 - t) * self.a[-1] + (1 - u) * t * self.b[0] + u * t * self.b[-1])
        if self.S.kind[self.f] == "Plane":
            return X
        return np.array(M.getClosestPoint(2, self.f, X.ravel().tolist())[0]).reshape(X.shape)


def order(cs, tol):
    """几段接着的曲线排好顺序和方向（不闭合）。"""
    if len(cs) == 1:
        return [(cs[0], False)]
    d = lambda a, b: float(np.linalg.norm(a - b)) < tol
    ends = [(c, e) for c in cs for e in (0, -1) if not any(d(c.p[e], q.p[k]) for q in cs if q is not c for k in (0, -1))]
    if len(ends) != 2:
        raise No("侧面的边界接不上")
    c, e = ends[0]
    out, rest, tip = [(c, e == -1)], [q for q in cs if q is not c], c.p[0 if e == -1 else -1]
    while rest:
        q = next((q for q in rest if d(q.p[0], tip) or d(q.p[-1], tip)), None)
        if q is None:
            raise No("侧面的边界接不上")
        back = d(q.p[-1], tip)
        out.append((q, back))
        rest = [x for x in rest if x is not q]
        tip = q.p[0 if back else -1]
    return out


def _to(P, L):
    """一串点到折线的距离。"""
    a, d = L[:-1], np.diff(L, axis=0)
    n = np.maximum((d * d).sum(1), 1e-300)
    out = np.empty(len(P))
    for i, p in enumerate(P):
        t = np.clip(((p - a) * d).sum(1) / n, 0, 1)
        out[i] = np.linalg.norm(p - a - t[:, None] * d, axis=1).min()
    return out


def _where(P, L):
    """一串点在折线上的弧长位置。"""
    a, d = L[:-1], np.diff(L, axis=0)
    n = np.maximum((d * d).sum(1), 1e-300)
    s = np.r_[0, np.cumsum(np.sqrt((d * d).sum(1)))]
    out = np.empty(len(P))
    for i, p in enumerate(P):
        t = np.clip(((p - a) * d).sum(1) / n, 0, 1)
        k = int(np.linalg.norm(p - a - t[:, None] * d, axis=1).argmin())
        out[i] = s[k] + t[k] * (s[k + 1] - s[k])
    return out


def walk(S, A, ring) -> tuple:
    """从平面 A 的一圈边出发，一节节走到另一头。返回 (各节的侧面, 末端的平面)。"""
    used, out = {A}, []
    ring = [c.tag for c, _ in chain([S.curve(c) for c in ring], 1e-5 * S.D)]
    for _ in range(200):
        on = []
        for c in ring:
            f = S.up[c] - used
            if len(f) != 1:
                raise No("侧面不是一圈一圈首尾相接的")
            on.append(next(iter(f)))
        if len(set(on)) == 1 and S.kind[on[0]] == "Plane" and any(set(l) == set(ring) for l in S.loops[on[0]]):
            if not out:
                raise No("只有一个面")
            return out, on[0], used | {on[0]}
        k = next((i for i in range(len(on)) if on[i] != on[i - 1]), 0)
        ring, on = ring[k:] + ring[:k], on[k:] + on[:k]
        group = []
        for c, f in zip(ring, on):
            if group and group[-1][0] == f:
                group[-1][1].append(c)
            else:
                group.append((f, [c]))
        if len({f for f, _ in group}) < len(group):
            raise No("同一个侧面在一圈里出现了两次")
        out.append([Strip(S, f, cs, len(group) == 1) for f, cs in group])
        used |= set(on)
        ring = [c.tag for c, _ in chain([S.curve(c) for s in out[-1] for c in s.opp], 1e-5 * S.D)]
    raise No("侧面太多")


def push(stage, P, ts):
    """一圈上的点沿这一节走到 ts 处。"""
    k = np.argmin([s.far(P) for s in stage], axis=0)
    X = np.empty((len(ts), len(P), 3))
    for i, s in enumerate(stage):
        if (k == i).any():
            X[:, k == i] = s.carry(P[k == i], ts)
    return X


def piped(S, A, skin):
    """从平面 A 沿路径推到另一头。"""
    from .sweep import frame
    n = S.normals(A)[0]
    R = frame(n / np.linalg.norm(n))
    E, o = R[:2], S.curve(S.loops[A][0][0]).p[0]
    walks = [walk(S, A, l) for l in S.loops[A]]
    if len({len(w[0]) for w in walks}) > 1 or len({w[1] for w in walks}) > 1 or len(S.loops[walks[0][1]]) != len(walks):
        raise No("里外两圈侧面的节数不一样")
    if set.union(*(w[2] for w in walks)) != set(S.faces):
        raise No("除了一圈圈的侧面，还有别的面")
    L = sorted((loop2(S, l, o, E, [t for t in S.faces if t != A]) for l in S.loops[A]), key=lambda l: -l.area)
    F, text = split(L[0], L[1:])
    # 截面上的点：边界上的跟着侧面走，里面的跟着整个截面平移、转动、缩放
    cnt = {}
    for q in F.Q:
        for i in range(4):
            k = tuple(sorted((q[i], q[(i + 1) % 4])))
            cnt[k] = cnt.get(k, 0) + 1
    rim = [k for k, c in cnt.items() if c == 1]
    out = sorted({v for k in rim for v in k})
    up = lambda p: np.atleast_2d(p) @ E + o
    ref2 = np.concatenate([l.at(np.linspace(0, l.L, 49)[:-1]) for l in L])
    fit = np.linalg.pinv(np.c_[np.ones(len(ref2)), ref2])
    path = {k: F.E.get(k, F.line(*k, 9)) for k in rim}
    near = {k: F.line(*k, 3)[1] for k in rim}
    stage = [[s for w in walks for s in w[0][i]] for i in range(len(walks[0][0]))]
    m, tt = 128, np.linspace(0, 1, 129)
    B, at = Blocks(), {}
    P = {"v": up(np.array([F.V[v] for v in out])), "m": up(np.array([near[k] for k in rim])), "r": up(ref2)}
    cut = np.cumsum([0] + [len(path[k]) for k in rim])
    line = up(np.concatenate([path[k] for k in rim]))
    row = {v: i for i, v in enumerate(out)}
    size = max(L[0].hi - L[0].lo)

    def station(j, V, C, G):
        """第 j 个截面：顶点、边界上的弯边、里面的弯边。"""
        for v in range(len(F.V)):
            at[v, j] = B.v(V[row[v]] if v in row else np.r_[1, F.V[v]] @ G)
        for i, k in enumerate(rim):
            B.bend(at[k[0], j], at[k[1], j], C[cut[i]:cut[i + 1]])
        for k, p in F.E.items():
            if k not in near:
                B.bend(at[k[0], j], at[k[1], j], np.c_[np.ones(len(p)), p] @ G)
    j = 0
    station(0, P["v"], line, fit @ P["r"])
    for st in stage:
        X = push(st, np.concatenate([P["v"], P["m"], P["r"]]), tt)
        nv, nm = len(out), len(rim)
        V, Mid, Rr = X[:, :nv], X[:, nv:nv + nm], X[:, nv + nm:]
        G = np.einsum("ij,tjk->tik", fit, Rr)
        a, b = np.array([row[k[0]] for k in rim]), np.array([row[k[1]] for k in rim])

        def bad(i, k):
            """i 到 k 这一段直接插值，侧面会偏多少。"""
            h = (i + k) // 2
            e = Mid[h] - (Mid[i] + Mid[k]) / 2 - (V[h][a] + V[h][b]) / 2 + (V[i][a] + V[i][b] + V[k][a] + V[k][b]) / 4
            return np.linalg.norm(e, axis=1).max() > 3e-3 * size
        stops = [0, m]
        while True:
            more = [(i + k) // 2 for i, k in zip(stops, stops[1:]) if k - i > 4 and bad(i, k)]
            if not more:
                break
            stops = sorted(stops + more)
        C = push(st, line, tt[stops])
        for i, k in zip(stops, stops[1:]):
            j += 1
            station(j, V[k], C[stops.index(k)], G[k])
            for v in range(len(F.V)):
                B.bend(at[v, j - 1], at[v, j], V[i:k + 1, row[v]] if v in row else np.einsum("i,tik->tk", np.r_[1, F.V[v]], G[i:k + 1]))
            for q in F.Q:
                B.hexa([at[v, j - 1] for v in q], [at[v, j] for v in q])
        P, line = {"v": V[-1], "m": Mid[-1], "r": Rr[-1]}, C[-1]
    return finish(B, S, f"{text}，沿路径分 {j} 节", skin)


# ---------------------------------------------------------------- 入口
def solid(g, vol, name, called, skin) -> dict:
    """给一个实体找最好的分法。name: {gmsh 的面: 边界名}，called: {平台的面编号: 边界名}。"""
    S = Solid(g, vol, name)
    S.called = called
    best, why = None, []
    axes = []
    for t in S.faces:
        if S.kind[t] == "Plane":
            n = S.normals(t)[0]
            if not any(abs(n @ a) > 1 - 1e-7 for a in axes):
                axes.append(n / np.linalg.norm(n))
    axes = [a * np.sign(a[np.abs(a).argmax()]) for a in axes]
    axes.sort(key=lambda a: (np.abs(a).max() < 1 - 1e-9, -int(np.abs(a).argmax())))      # 先试坐标轴方向
    ways = [lambda a=a: layered(S, a, skin) for a in axes[:12]] + [lambda t=t: piped(S, t, skin) for t in S.faces if S.kind[t] == "Plane"][:12]
    for i, f in enumerate(ways):
        if best and (best["worst"] >= 0.5 if i >= len(axes[:12]) else best["worst"] > 0.95 and best["blocks"] <= 3):
            break
        try:
            r = f()
        except No as e:
            why.append(str(e))
            continue
        if best is None or (min(r["worst"], 0.6), -r["blocks"]) > (min(best["worst"], 0.6), -best["blocks"]):
            best = r
    if best:
        return best
    hard = [w for w in why if w and not any(x in w for x in INNER)]
    raise No((hard or ["它不是一层层叠起来的形状，也不是沿一条路径延伸的管道（像三通、带球面的就不是），自动分不了块"])[0])


def flat(g, face, info, fmap) -> dict:
    """二维：一个平面区域。"""
    M, occ = g.model, g.model.occ
    ls = [[abs(int(c)) for c in l] for l in occ.getCurveLoops(face)[1]]

    class S:
        D = max(np.ptp(np.array(info["bbox"]), axis=0))
        _c = {}
        curve = staticmethod(lambda c: S._c.setdefault(c, Line3(M, c)))
        side_name = staticmethod(lambda c, among: info["edges"][fmap[c]]["name"])
    L = sorted((loop2(S, l, np.zeros(3), np.eye(3)[:2]) for l in ls), key=lambda l: -l.area)
    F, text = split(L[0], L[1:])
    cnt = {}
    for q in F.Q:
        for i in range(4):
            cnt.setdefault(tuple(sorted((q[i], q[(i + 1) % 4]))), []).append(q)
    tag = []
    for k, qs in cnt.items():
        if len(qs) == 1:
            p = F.line(*k, 3)[1]
            c = min(S._c, key=lambda c: _to(np.array([[*p, 0.0]]), S._c[c].p)[0])
            if _to(np.array([[*p, 0.0]]), S._c[c].p)[0] > 0.02 * S.D:
                raise No("有的块边没有落在几何边界上")
            tag.append([*map(int, k), int(fmap[c])])
    have, want = {}, {}
    for a, b, i in tag:
        x = info["edges"][i]["name"]
        have[x] = have.get(x, 0) + float(np.linalg.norm(np.diff(F.line(a, b, 33), axis=0), axis=1).sum())
    for c in {c for l in ls for c in l}:
        x = info["edges"][fmap[c]]["name"]
        want[x] = want.get(x, 0) + S.curve(c).L
    off(have, want)
    return {"ok": True, "why": "", "form": text, "straight": False, "blocks": len(F.Q), "worst": round(F.worst()[0], 3), "V": [list(map(float, v)) for v in F.V], "Q": [list(map(int, q)) for q in F.Q],
            "E": [[int(a), int(b), np.asarray(p).tolist()] for (a, b), p in F.E.items()], "L": tag}


def main(job) -> dict:
    from .gmsh_mesh import _import, match_faces
    g = _import()
    folder = Path(job["folder"])
    info = json.loads((folder / "几何" / "faces.json").read_text(encoding="utf-8"))
    dim = 3 if info["dim"] == "3d" else 2
    g.initialize(["", "-nopopup"], readConfigFiles=False)
    g.option.setNumber("General.Terminal", 0)
    g.option.setNumber("Geometry.OCCAutoFix", 0)
    g.model.add("m")
    g.model.occ.importShapes(str(folder / "几何" / "model.brep"), highestDimOnly=True)
    g.model.occ.synchronize()
    ents = sorted(t for _, t in g.model.getEntities(dim))
    if len(ents) != len(info["order"]):
        return {n: {"ok": False, "why": "几何读进来以后对不上"} for n in job["bodies"]}
    fmap, _ = match_faces(g, info, dim)
    d = np.load(folder / "几何" / "surface.npz")
    out = {}
    for n in job["bodies"]:
        mine = [t for t, b in zip(ents, info["order"]) if b == n]
        t0 = time.time()
        try:
            if not mine:
                raise No("它是三角网格文件（STL），没有 CAD 曲面，分不了块")
            if len(mine) > 1:
                raise No(f"它由 {len(mine)} 块分开的实体组成")
            if dim == 2:
                out[n] = flat(g, mine[0], info, fmap)
            else:
                ids = [f["id"] for f in info["faces"] if n in f["bodies"]]
                k = np.isin(d["face"], ids)
                out[n] = solid(g, mine[0], {t: info["faces"][i]["name"] for t, i in fmap.items()}, {f["id"]: f["name"] for f in info["faces"]}, (d["points"], d["tris"][k], d["face"][k]))
        except No as e:
            out[n] = {"ok": False, "why": str(e)}
        except Exception as e:                                        # 分不了块不影响别的方法，只说明原因
            import traceback
            traceback.print_exc()
            out[n] = {"ok": False, "why": f"自动分块时出错（{type(e).__name__}）"}
        out[n]["time"] = round(time.time() - t0, 2)
    g.finalize()
    return out


if __name__ == "__main__":
    r = main(json.loads(Path(sys.argv[1]).read_text(encoding="utf-8")))
    print("RESULT " + json.dumps({"ok": True, "bodies": r}, ensure_ascii=False), flush=True)
