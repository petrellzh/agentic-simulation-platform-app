"""让流体网格跟着固体变形（按 Luke 等人 2012 年的显式插值法）。

每个界面点带着自己的位移和转动，按距离加权传给周围的流体点；不动的边界也参与加权，把位移压到零。
贴壁的薄层跟着壁面整体平移和转动，所以边界层网格在大变形时也不容易翻转。
"""
from __future__ import annotations

import numpy as np

from ..foam import case as FC


def rotations(X, Y, i, j):
    """每个点附近的转动矩阵：由相邻点变形前后的方向求最佳旋转。(i, j) 是相邻点对，两个方向都要有。"""
    a, b = X[j] - X[i], Y[j] - Y[i]
    w = 1 / np.maximum(np.einsum("ij,ij->i", a, a), 1e-300)
    H = np.zeros((len(X), 9))
    M = (w[:, None, None] * a[:, :, None] * b[:, None, :]).reshape(-1, 9)
    for k in range(9):
        H[:, k] = np.bincount(i, M[:, k], len(X))
    U, _, Vt = np.linalg.svd(H.reshape(-1, 3, 3))
    V, Ut = Vt.transpose(0, 2, 1).copy(), U.transpose(0, 2, 1)
    V[:, :, 2] *= np.sign(np.linalg.det(V @ Ut))[:, None]
    return V @ Ut


def quality(M, P, ref=None):
    """变形后的网格好不好：返回 (最小体积比, 最大非正交角, 各单元体积)。体积比小于 0 就是翻转了。"""
    o, nb = M["owner"], M["neighbour"]
    nc, ni = int(o.max()) + 1, len(nb)
    c, A = FC.face_geometry({**M, "points": P}, np.arange(len(o)))
    add = lambda a, b: np.bincount(o, a, nc) + np.bincount(nb, b, nc)
    k = add(np.ones(len(o)), np.ones(ni))
    C = np.stack([add(c[:, q], c[:ni, q]) for q in range(3)], 1) / k[:, None]
    v = add(np.einsum("ij,ij->i", c - C[o], A), -np.einsum("ij,ij->i", c[:ni] - C[nb], A[:ni])) / 3
    d = C[nb] - C[o[:ni]]
    a = np.einsum("ij,ij->i", d, A[:ni]) / np.maximum(np.linalg.norm(d, axis=1) * np.linalg.norm(A[:ni], axis=1), 1e-300)
    return float((v / (v if ref is None else ref)).min()), float(np.degrees(np.arccos(np.clip(a.min() if ni else 1, -1, 1)))), v


class Morph:
    """M 是流体网格；moving、fixed 是会动和不动的边界名。flat：二维网格，前后两层点一起动。X：从哪个形状开始变形。"""

    def __init__(self, M, moving, fixed, flat=False, X=None, most=3000):
        self.M = M
        self.X = points = M["points"] if X is None else X
        n = len(points)
        self.m, i, j, area = self._surface(moving)
        self.i, self.j = np.r_[i, j], np.r_[j, i]
        self.L = float(np.ptp(points[self.m], axis=0).max())
        self.scale = 1 / area.sum()
        self.a = area * self.scale
        f, _, _, fa = self._surface(fixed)
        fa = fa[~np.isin(f, self.m)]
        f = f[~np.isin(f, self.m)]
        free = np.ones(n, bool)
        free[self.m] = free[f] = False
        self.free = np.flatnonzero(free)
        self.Q, self.qa = self._thin(points[f], fa * self.scale, most)
        self.src = np.arange(len(self.m))
        if flat:                                                      # 只用、只算一层，另一层照抄
            z = points[:, 2]
            low = z < (z.min() + z.max()) / 2
            self.src = np.flatnonzero(low[self.m])
            q = self.free[low[self.free]]
            key = {tuple(k): p for k, p in zip(np.round(points[q][:, :2] / self.L, 9), q)}
            up = self.free[~low[self.free]]
            self.twin = np.array([key[tuple(k)] for k in np.round(points[up][:, :2] / self.L, 9)], int) if len(up) else np.zeros(0, int)
            self.up, self.free = up, q
        else:
            self.up = self.twin = np.zeros(0, int)
        self.sf = np.concatenate([self._w(points[self.free[k:k + 4000]], self.Q) @ self.qa for k in range(0, len(self.free), 4000)] or [np.zeros(0)])

    def _surface(self, names):
        """这些边界上的点、相邻点对、每个点分到的面积。"""
        off, lab = self.M["off"], self.M["lab"]
        ids = np.concatenate([np.arange(q["start"], q["start"] + q["n"]) for q in (self.M["patches"][n] for n in names)] or [np.zeros(0, int)]).astype(int)
        if not len(ids):
            return np.zeros(0, int), np.zeros(0, int), np.zeros(0, int), np.zeros(0)
        n = off[ids + 1] - off[ids]
        s0 = np.r_[0, np.cumsum(n)[:-1]]
        k = np.arange(n.sum()) - np.repeat(s0, n)
        v = lab[k + np.repeat(off[ids], n)]
        w = v[np.where(k + 1 == np.repeat(n, n), np.arange(len(k)) - k, np.arange(len(k)) + 1)]
        p, inv = np.unique(v, return_inverse=True)
        inv = inv.ravel()
        at = np.full(len(self.X), -1)
        at[p] = np.arange(len(p))
        A = np.linalg.norm(FC.face_geometry({**self.M, "points": self.X}, ids)[1], axis=1)
        e = np.unique(np.sort(np.c_[at[v], at[w]], axis=1), axis=0)
        return p, e[:, 0], e[:, 1], np.bincount(inv, np.repeat(A / n, n), len(p))

    @staticmethod
    def _thin(P, a, most):
        """不动的边界点太多时按格子合并，权重相加。"""
        if len(P) <= most:
            return P, a
        lo, L, n, best = P.min(0), np.ptp(P, axis=0).max(), 8, None
        while n < 1000:
            _, k, c = np.unique(np.floor((P - lo) / L * n).astype(int), axis=0, return_inverse=True, return_counts=True)
            if len(c) > most and best is not None:
                break
            best = k.ravel(), c
            n = int(n * 1.3) + 1
        k, c = best
        return np.stack([np.bincount(k, P[:, q]) for q in range(3)], 1) / c[:, None], np.bincount(k, a)

    def _w(self, d, P):
        """权重 (L/r)³ + (L/4r)⁵。"""
        r2 = np.einsum("ij,ij->i", d, d)[:, None] + np.einsum("ij,ij->i", P, P)[None] - 2 * d @ P.T
        q = self.L**2 / np.maximum(r2, 1e-16 * self.L**2)
        return q * np.sqrt(q) * (1 + q / 1024)

    def __call__(self, disp):
        """disp：界面点的位移（与 self.m 同序）。返回全部流体点的新位置。"""
        P = self.X[self.m]
        Y = P + disp
        R = rotations(P, Y, self.i, self.j)[self.src]
        P, Y, a = P[self.src], Y[self.src], self.a[self.src] * (len(self.m) / max(len(self.src), 1))
        C = np.c_[(R - np.eye(3)).reshape(-1, 9), Y - np.einsum("nij,nj->ni", R, P)] * a[:, None]
        out = self.X.copy()
        out[self.m] += disp
        for k in range(0, len(self.free), 4000):
            q = self.free[k:k + 4000]
            r = self.X[q]
            w = self._w(r, P)
            S = (w @ C) / (w @ a + self.sf[k:k + 4000])[:, None]
            out[q] += np.einsum("nij,nj->ni", S[:, :9].reshape(-1, 3, 3), r) + S[:, 9:]
        if len(self.up):
            out[self.up, :2] = out[self.twin, :2]
        return out
