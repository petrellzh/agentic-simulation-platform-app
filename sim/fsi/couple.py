"""流固界面：力和位移的映射，以及让两边收敛的加速算法。"""
from __future__ import annotations

import numpy as np
from scipy.sparse import coo_matrix

from ..ccx.case import FCORNER, shape
from ..config import SimError

# 二次面单元角点的参数坐标；四边形拆成两个三角形
TRI = {2: [(0, 1, 2)], 9: [(0, 1, 2)], 3: [(0, 1, 2), (0, 2, 3)], 10: [(0, 1, 2), (0, 2, 3)], 16: [(0, 1, 2), (0, 2, 3)]}
PAR = {2: [(0, 0), (1, 0), (0, 1)], 9: [(0, 0), (1, 0), (0, 1)], 3: [(-1, -1), (1, -1), (1, 1), (-1, 1)], 10: [(-1, -1), (1, -1), (1, 1), (-1, 1)], 16: [(-1, -1), (1, -1), (1, 1), (-1, 1)], 8: [(-1,), (1,)], 1: [(-1,), (1,)]}


class Surface:
    """固体的耦合表面。weights(X) 给出稀疏矩阵 H：X 处的位移 = H·节点位移；反过来节点力 = Hᵀ·X 处的力，合力守恒。"""

    def __init__(self, mesh, names):
        self.n, self.P, self.dim = len(mesh.points), mesh.points, mesh.dim
        self.tri = []                                                # (单元类型, 节点, 角点下标)
        for nm in names:
            if nm not in mesh.faces:
                raise SimError(f"固体网格里没有耦合面 {nm}")
            for ty, q in mesh.faces[nm]:
                for c in (TRI[ty] if mesh.dim == "3d" else [(0, 1)]):
                    self.tri.append((16 if ty == 10 else ty, q, c))
        self.nodes = np.unique(np.concatenate([q.ravel() for _, q, _ in self.tri]))

    def weights(self, X):
        from scipy.spatial import cKDTree
        cen = np.concatenate([self.P[q[:, list(c)]].mean(1) for _, q, c in self.tri])
        grp = np.concatenate([np.full(len(q), i) for i, (_, q, _) in enumerate(self.tri)])
        loc = np.concatenate([np.arange(len(q)) for _, q, _ in self.tri])
        X = np.array(X, float)
        if self.dim != "3d":
            X = np.c_[X[:, :2], np.zeros(len(X))]
        k = min(12, len(cen))
        _, cand = cKDTree(cen).query(X, k)
        cand = cand.reshape(len(X), k)
        best, dist, par = np.zeros(len(X), int), np.full(len(X), np.inf), np.zeros((len(X), 2))
        A = np.zeros((len(cen), 3, 3))
        for i, (_, q, c) in enumerate(self.tri):
            p = self.P[q[:, list(c)]]
            A[grp == i, :len(c)] = p
        two = self.dim != "3d"
        for j in range(k):
            t = cand[:, j]
            a, b, c = A[t, 0], A[t, 1], A[t, 2]
            if two:
                e = b - a
                u = np.clip(np.einsum("ij,ij->i", X - a, e) / np.einsum("ij,ij->i", e, e), 0, 1)
                y, uv = a + u[:, None] * e, np.c_[u, 0 * u]
            else:
                uv = bary(X, a, b, c)
                y = a + uv[:, :1] * (b - a) + uv[:, 1:] * (c - a)
            d = np.linalg.norm(X - y, axis=1)
            w = d < dist - 1e-15
            best[w], dist[w], par[w] = t[w], d[w], uv[w]
        I, J, V = [], [], []
        for i, (ty, q, c) in enumerate(self.tri):
            m = np.flatnonzero(grp[best] == i)
            if not len(m):
                continue
            nd = q[loc[best[m]]]
            C = np.array(PAR[ty], float)[list(c)]
            uv = par[m]
            xi = C[0] + uv[:, :1] * (C[1] - C[0]) + (uv[:, 1:] * (C[2] - C[0]) if len(c) > 2 else 0)
            N = np.array([shape(ty, x)[0] for x in xi]) if len(m) < 400 else shape(ty, tuple(xi.T))[0].T if ty != 9 else _tri6(xi)
            I.append(np.repeat(m, nd.shape[1])), J.append(nd.ravel()), V.append(N.ravel())
        self.gap = float(dist.max()) if len(dist) else 0.0
        return coo_matrix((np.concatenate(V), (np.concatenate(I), np.concatenate(J))), shape=(len(X), self.n)).tocsr()


def _tri6(xi):
    r, s = xi.T
    t = 1 - r - s
    return np.c_[t * (2 * t - 1), r * (2 * r - 1), s * (2 * s - 1), 4 * r * t, 4 * r * s, 4 * s * t]


def bary(x, a, b, c):
    """点到三角形最近点的重心坐标（u 对应 b，v 对应 c）。"""
    ab, ac, ap = b - a, c - a, x - a
    d1, d2 = np.einsum("ij,ij->i", ab, ap), np.einsum("ij,ij->i", ac, ap)
    g11, g12, g22 = np.einsum("ij,ij->i", ab, ab), np.einsum("ij,ij->i", ab, ac), np.einsum("ij,ij->i", ac, ac)
    D = np.maximum(g11 * g22 - g12**2, 1e-300)
    u, v = (g22 * d1 - g12 * d2) / D, (g11 * d2 - g12 * d1) / D
    out = np.c_[u, v]
    bad = (u < 0) | (v < 0) | (u + v > 1)
    if bad.any():                                                    # 落在外面：取三条边上最近的
        i = np.flatnonzero(bad)
        t1 = np.clip(d1[i] / np.maximum(g11[i], 1e-300), 0, 1)
        t2 = np.clip(d2[i] / np.maximum(g22[i], 1e-300), 0, 1)
        bc = c[i] - b[i]
        t3 = np.clip(np.einsum("ij,ij->i", x[i] - b[i], bc) / np.maximum(np.einsum("ij,ij->i", bc, bc), 1e-300), 0, 1)
        P = np.stack([np.c_[t1, 0 * t1], np.c_[0 * t2, t2], np.c_[1 - t3, t3]])
        y = a[i] + P[..., :1] * ab[i] + P[..., 1:] * ac[i]
        k = np.argmin(np.linalg.norm(x[i] - y, axis=2), 0)
        out[i] = P[k, np.arange(len(i))]
    return out


class IQN:
    """准牛顿加速（IQN-ILS）：用前几次迭代的变化量近似界面的雅可比，几次就能收敛，水这类重流体也稳。"""

    def __init__(self, omega=0.4, keep=6):
        self.omega, self.keep, self.old = omega, keep, []            # old：以前各时间步的差分 (V, W)
        self.reset()

    def reset(self):
        self.r, self.y = [], []

    def next(self, x, y):
        """x 是这次给流体的位移，y 是固体算出来的位移。返回下一次给流体的位移。"""
        r = y - x
        self.r.append(r)
        self.y.append(y)
        V = [a - b for a, b in zip(self.r[1:], self.r[:-1])][::-1]
        W = [a - b for a, b in zip(self.y[1:], self.y[:-1])][::-1]
        for v, w in reversed(self.old):
            V += v
            W += w
        if not V:
            return x + self.omega * r
        V, W = np.array(V[:40]).T, np.array(W[:40]).T
        keep, Q = [], []
        for i in range(V.shape[1]):                                   # 去掉几乎线性相关的列
            v = V[:, i].copy()
            n0 = np.linalg.norm(v)
            for q in Q:
                v -= (q @ v) * q
            n = np.linalg.norm(v)
            if n0 > 1e-14 and n > 1e-2 * n0:
                Q.append(v / n)
                keep.append(i)
        if not keep:
            return x + self.omega * r
        c, *_ = np.linalg.lstsq(V[:, keep], -r, rcond=None)
        return y + W[:, keep] @ c

    def done(self):
        """这个时间步收敛了，把差分留给后面用。"""
        V = [a - b for a, b in zip(self.r[1:], self.r[:-1])][::-1]
        W = [a - b for a, b in zip(self.y[1:], self.y[:-1])][::-1]
        if V:
            self.old = (self.old + [(V, W)])[-self.keep:]
        self.reset()
