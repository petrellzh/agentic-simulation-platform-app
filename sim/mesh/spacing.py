"""疏密：分好的块里，每条边分几段、两头多密。blockMesh 和 ICEM CFD 用同一套数。

平行的边必须分得一样多，所以先把它们归成一组，取各自需要的段数里最大的。
一条边上的分布都是三段：从一头按比率变大、中间均匀、到另一头按比率变小。
从壁面出去的边，壁面那头用边界层的第一层厚度；同一组里不贴壁面的边，离壁面越远放得越松。
"""
from __future__ import annotations

import math

import numpy as np

from .blocks import HEX, RIB, along, fill, jac

BACK, FRONT = -3, -2                                                  # 二维拉成一格厚以后的前后两个面


class Net:
    """分块加疏密。V 顶点，H 块，E 弯边，F 外表面 [a, b, c, d, 面编号]。"""

    def __init__(self, d, thick=None):
        if "Q" in d:                                                  # 二维：拉成一格厚
            v, n = np.array(d["V"], float), len(d["V"])
            self.V = np.concatenate([np.c_[v, np.zeros(n)], np.c_[v, np.full(n, float(thick))]])
            up = lambda a: a + n
            self.H = [(*q, *(up(i) for i in q)) for q in d["Q"]]
            self.E = {}
            for a, b, p in d["E"]:
                p = np.array(p, float)
                self.E[a, b], self.E[up(a), up(b)] = np.c_[p, np.zeros(len(p))], np.c_[p, np.full(len(p), float(thick))]
            self.F = [(a, b, up(b), up(a), t) for a, b, t in d["L"]] + [(*q[::-1], BACK) for q in d["Q"]] + [(*(up(i) for i in q), FRONT) for q in d["Q"]]
            self.one = {(a, up(a)) for a in range(n)}
        else:
            self.V, self.H, self.F, self.one = np.array(d["V"], float), [tuple(h) for h in d["H"]], [tuple(f) for f in d["F"]], set()
            self.E = {(a, b): np.array(p, float) for a, b, p in d["E"]}
        self._groups()

    # ------------------------------------------------------------ 平行的边归成一组
    def _groups(self):
        up = {}

        def root(e):
            f = False
            while up[e][0] != e:
                f, e = f ^ up[e][1], up[e][0]
            return e, f
        for h in self.H:
            for r in RIB:
                k = [((min(p), max(p)), p[0] > p[1]) for p in ((h[a], h[b]) for a, b in r)]
                for e, _ in k:
                    up.setdefault(e, (e, False))
                (a, fa) = root(k[0][0])
                for e, f in k[1:]:
                    b, fb = root(e)
                    if a != b:
                        up[b] = (a, fa ^ k[0][1] ^ fb ^ f)
        self.edges = sorted(up)
        self.at = {e: i for i, e in enumerate(self.edges)}
        r = [root(e) for e in self.edges]
        ids = {e: i for i, e in enumerate(dict.fromkeys(x[0] for x in r))}
        self.group = np.array([ids[x[0]] for x in r])                 # 每条边属于哪一组
        self.flip = np.array([x[1] for x in r])                       # 它的方向和这一组的方向是不是相反
        self.m = len(ids)

    def line(self, a, b, t):
        return along(self.V, self.E, a, b, t)

    # ------------------------------------------------------------ 定段数和分布
    def size(self, h, faces, first=None, ratio=1.2, zones=(), growth=1.2, cap=1e6, most=None):
        """h 整体尺寸；faces {面编号: 尺寸}；first {面编号: 第一层厚度}；zones [(判断点在不在里面的函数, 尺寸)]。
        单元数超过 cap 就把尺寸整体放大（第一层厚度不动）。返回放大了多少倍。"""
        first, ne = first or {}, len(self.edges)
        g = max(growth - 1, 0.05)
        t = np.linspace(0, 1, 33)
        P = np.array([self.line(a, b, t) for a, b in self.edges])
        L = np.linalg.norm(np.diff(P, axis=1), axis=2).sum(1)
        # 一条边上取点：两头按对数加密，边界层才积得准
        u = np.unique(np.r_[t, np.logspace(-8, -1.6, 60), 1 - np.logspace(-8, -1.6, 60)])
        X = L[:, None] * u
        own, corner = np.full(ne, np.inf), np.full(len(self.V), np.inf)
        wall = np.full((ne, 2), np.inf)                               # 两头的第一层厚度
        cell = {tuple(sorted(h[i] for i in f)): h for h in self.H for f in HEX}
        for *q, k in self.F:
            w = faces.get(k, np.inf)
            corner[q] = np.minimum(corner[q], w)
            for i in range(4):
                e = self.at[tuple(sorted((q[i], q[(i + 1) % 4])))]
                own[e] = min(own[e], w)
            if k in first:
                for r in RIB:
                    for a, b in ((h[a], h[b]) for h in [cell[tuple(sorted(q))]] for a, b in r):
                        if (a in q) != (b in q):
                            e = self.at[min(a, b), max(a, b)]
                            i = 0 if (a in q) == (a < b) else 1
                            wall[e, i] = min(wall[e, i], first[k])
        near = np.full((ne, len(u)), np.inf)
        for inside, w in zones:
            m = inside(P.reshape(-1, 3)).reshape(P.shape[:2])
            for i in np.flatnonzero(m.any(1)):
                near[i] = np.minimum(near[i], np.where(np.interp(u, t, m[i].astype(float)) > 0.5, w, np.inf))
            m = inside(self.V)
            corner[m] = np.minimum(corner[m], w)
        A, B = np.array(self.edges).T
        dist = np.linalg.norm(self.V[:, None] - self.V[None], axis=2) if len(self.V) < 4000 else None
        # 同一组里不贴壁面的边：跟着贴壁面的边，离得越远越松
        soft = wall.copy()
        lo = np.where(self.flip[:, None], wall[:, ::-1], wall)        # 换成按组的方向
        V0, V1 = np.where(self.flip, B, A), np.where(self.flip, A, B)
        for k in range(self.m):
            i = np.flatnonzero(self.group == k)
            for side, v in ((0, V0), (1, V1)):
                src = i[np.isfinite(lo[i, side])]
                if len(src) and len(src) < len(i):
                    d = np.linalg.norm(self.V[v[i]][:, None] - self.V[v[src]][None], axis=2)
                    w = (lo[src, side] + 0.15 * d).min(1)
                    j = np.where(self.flip[i], 1 - side, side)
                    soft[i, j] = np.minimum(soft[i, j], w)
        lnr, lng = math.log(ratio) / (ratio - 1), math.log1p(g) / g
        one = np.array([e in self.one for e in self.edges])

        def count(k):
            """尺寸放大 k 倍时每一组要分几段。"""
            c = np.minimum(corner, h) * k
            c = (c + g * dist).min(1) if dist is not None else c
            s = np.minimum(np.minimum(own, h)[:, None], near) * k
            s = np.minimum(s, np.minimum(c[A][:, None] * lng + math.log1p(g) * X, c[B][:, None] * lng + math.log1p(g) * (L[:, None] - X)))
            s = np.minimum(s, np.minimum(soft[:, :1] * lnr + math.log(ratio) * X, soft[:, 1:] * lnr + math.log(ratio) * (L[:, None] - X)))
            f = 1 / s
            n = ((f[:, 1:] + f[:, :-1]) / 2 * np.diff(X, axis=1)).sum(1)
            n = np.where(one, 1, n)
            N = np.zeros(self.m)
            np.maximum.at(N, self.group, n)
            return np.maximum(np.ceil(N - 0.15), 1).astype(int), c
        k = 1.0
        while True:
            N, c = count(k)
            if most:
                N = np.minimum(N, most)
            self.N = N[self.group]
            if self.cells() <= cap or k > 60:
                break
            k *= 1.08
        ends = np.minimum(soft, np.stack([c[A], c[B]], 1))
        rate = np.where(soft <= np.stack([c[A], c[B]], 1), ratio, 1 + g)
        self.L, self.ends, self.rate = L, ends, rate
        self.law = [law(int(n), float(l), *map(float, (e[0], r[0], e[1], r[1]))) for n, l, e, r in zip(self.N, L, ends, rate)]
        return k

    def cells(self) -> int:
        return int(sum(np.prod([float(self.N[self.at[min(h[a], h[b]), max(h[a], h[b])]]) for a, b in (r[0] for r in RIB)]) for h in self.H))

    def count(self, a, b) -> int:
        return int(self.N[self.at[min(a, b), max(a, b)]])

    def grade(self, a, b) -> tuple:
        """a → b 的分布：((段数, 占的长度, 末格/首格), …) 三段。"""
        q = self.law[self.at[min(a, b), max(a, b)]]
        return q if a < b else tuple((n, l, 1 / e) for n, l, e in reversed(q))

    def marks(self, a, b):
        """a → b 上的分点（0..1）。"""
        return marks(self.grade(a, b))

    def end(self, a, b) -> tuple:
        """a → b 两头的格子大小和变化率：(h1, r1, h2, r2)。"""
        i = self.at[min(a, b), max(a, b)]
        k = (0, 1) if a < b else (1, 0)
        return float(self.ends[i, k[0]]), float(self.rate[i, k[0]]), float(self.ends[i, k[1]]), float(self.rate[i, k[1]])

    def block(self, h):
        """一个块里的网格点 [i, j, k, 3]。"""
        w = [[self.marks(h[a], h[b]) for a, b in r] for r in RIB]
        return fill([[self.line(h[a], h[b], w[d][k]) for k, (a, b) in enumerate(r)] for d, r in enumerate(RIB)], w)

    def quality(self) -> float:
        """真正的网格里最差的角（归一化雅可比）。"""
        return min(jac(self.block(h))[0] for h in self.H)


def law(n, L, ha, ra, hb, rb) -> tuple:
    """长 L 的边分 n 段：两头从 ha、hb 起按比率 ra、rb 变大，中间均匀。返回三段 (段数, 占的长度, 末格/首格)。"""
    i = j = 0
    a = b = 0.0
    while i + j < n - 1:
        u = (L - a - b) / (n - i - j)
        p, q = ha * ra**i, hb * rb**j
        if p <= q and p < 0.999 * u:
            a, i = a + p, i + 1
        elif q < 0.999 * u:
            b, j = b + q, j + 1
        elif p < 0.999 * u:
            a, i = a + p, i + 1
        else:
            break
    out = ((i, a / L, ra ** (i - 1)) if i else None, (n - i - j, (L - a - b) / L, 1.0), (j, b / L, rb ** (1 - j)) if j else None)
    return tuple(x for x in out if x)


def marks(q):
    """三段的分布 -> 分点（0..1）。"""
    x, out = 0.0, [np.zeros(1)]
    for n, l, e in q:
        r = e ** (1 / (n - 1)) if n > 1 else 1.0
        w = r ** np.arange(n)
        out.append(x + l * np.cumsum(w) / w.sum())
        x += l
    out = np.concatenate(out)
    out[-1] = 1.0
    return out


def arc(p) -> tuple | None:
    """一串点是不是一段圆弧：(圆心, 半径, 起点方向, 法向, 转过的角度)。"""
    p = np.asarray(p, float)
    a, m, b = p[0], p[len(p) // 2], p[-1]
    u, v = m - a, b - a
    n = np.cross(u, v)
    A = float(n @ n)
    if len(p) < 3 or A < 1e-16 * float(v @ v) ** 2:
        return None
    c = a + (np.cross(n, u) * float(v @ v) + np.cross(v, n) * float(u @ u)) / (2 * A)
    R = float(np.linalg.norm(a - c))
    n = n / math.sqrt(A)
    if np.abs(np.linalg.norm(p - c, axis=1) - R).max() > 2e-6 * R or np.abs((p - c) @ n).max() > 2e-6 * R:
        return None
    x = (a - c) / R
    y = np.cross(n, x)
    t = np.unwrap(np.arctan2((p - c) @ y, (p - c) @ x))
    if (np.diff(t) <= 0).any() or t[-1] > math.pi * 0.99:
        return None
    return c, R, x, n, float(t[-1])


# ---------------------------------------------------------------- blockMesh
def block_dict(net, name, scale) -> str:
    """blockMeshDict 的内容。name: {面编号: 边界名}。"""
    f = lambda v: "(" + " ".join(f"{x + 0.0:.12g}" for x in v) + ")"

    def grade(a, b):
        q = net.grade(a, b)
        return f"{q[0][2]:.12g}" if len(q) == 1 else "(" + " ".join(f"({l:.12g} {n} {e:.12g})" for n, l, e in q) + ")"
    out = [f"\nscale           {scale:.12g};\n\nvertices\n(\n", *(f(v) + "\n" for v in net.V), ");\n\nblocks\n(\n"]
    for h in net.H:
        out.append(f"hex ({' '.join(map(str, h))}) ({' '.join(str(net.count(h[r[0][0]], h[r[0][1]])) for r in RIB)}) edgeGrading ({' '.join(grade(h[a], h[b]) for r in RIB for a, b in r)})\n")
    out.append(");\n\nedges\n(\n")
    for (a, b), p in net.E.items():
        out.append(f"arc {a} {b} {f(p[len(p) // 2])}\n" if arc(p) else f"polyLine {a} {b} ({' '.join(f(x) for x in p[1:-1])})\n")
    out.append(");\n\nboundary\n(\n")
    by = {}
    for *q, k in net.F:
        by.setdefault(name[k], []).append(q)
    for n, qs in by.items():
        out.append(f"{n}\n{{\n    type patch;\n    faces\n    (\n" + "".join(f"        ({' '.join(map(str, q))})\n" for q in qs) + "    );\n}\n")
    out.append(");\n\ndefaultPatch { name unlabelled; type patch; }\n")
    return "".join(out)
