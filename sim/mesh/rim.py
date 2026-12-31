"""把周期面四周的网格点放到几何的棱边上。

snappyHexMesh 贴棱边时会漏掉一些点，留下小缺口。整个通道跟着叶片转的时候，两侧周期面、固定不动的机匣上，
这些缺口会变成穿过壁面的假流量，进出口就对不上。这里把漏掉的点移到棱边上，附近的点跟着匀开；网格质量变差的地方退回去。
"""
from __future__ import annotations

import numpy as np
from scipy import sparse
from scipy.sparse.linalg import cg
from scipy.spatial import cKDTree


def fix(M, P, E, side, names):
    """M：网格（read_mesh 的结果，points 会换成新的）；P、E、side：几何的点、棱边、棱边两侧的边界编号；names：编号对应的边界名。
    返回移动了多少个点。"""
    X, off, lab = np.asarray(M["points"], float), np.asarray(M["off"]), np.asarray(M["lab"])
    own, nei = np.asarray(M["owner"]), np.asarray(M["neighbour"])
    inner = len(own) if not M["patches"] else min(v["start"] for v in M["patches"].values())
    pid = np.full(len(own), -1)
    for n, v in M["patches"].items():
        pid[v["start"]:v["start"] + v["n"]] = names.index(n) if n in names else -2
    a, b, f = _sides(off, lab, np.arange(inner, len(own)))
    pp = np.unique(np.c_[a, pid[f]], axis=0)                           # 每个边界点挨着哪几个边界
    pts, first, num = np.unique(pp[:, 0], return_index=True, return_counts=True)
    L = np.zeros(len(X))                                               # 点周围的网格边长
    np.maximum.at(L, a, np.linalg.norm(X[a] - X[b], axis=1))
    D, want, side = np.zeros_like(X), np.zeros(len(X), bool), np.sort(side, 1)
    corner = {}
    for e, s in zip(E, side):
        for i in e:
            corner.setdefault(int(i), set()).update(map(int, s))
    groups = {}
    for i, k, n in zip(pts, first, num):
        s = tuple(sorted(int(x) for x in pp[k:k + n, 1]))
        if n > 1:
            groups.setdefault(s, []).append(i)
    for s, i in groups.items():
        i = np.array(i)
        if len(s) == 2:
            e = E[(side == s).all(1)]
            if not len(e):
                continue
            t = _nearest(P, e, X[i], np.median(L[i]) / 6)
        else:                                                          # 三个面以上碰到的地方：放到几何的角点上
            c = [k for k, q in corner.items() if set(s) <= q]
            if not c:
                continue
            t = P[c][cKDTree(P[c]).query(X[i])[1]]
        d = t - X[i]
        ok = np.linalg.norm(d, axis=1) < 1.2 * L[i]
        D[i[ok]], want[i[ok]] = d[ok], True
    r = np.linalg.norm(D, axis=1)
    lead = np.flatnonzero(want & (r > 0.01 * np.maximum(L, 1e-300)))
    if not len(lead):
        return 0
    # 附近的点跟着动：离得越远动得越少；边界上的点只沿着表面动
    reach = 5 * L[lead].max()
    near = cKDTree(X[lead]).query(X, distance_upper_bound=reach)[0] < reach
    a0, b0, f0 = _sides(off, lab, np.arange(len(own)), near)
    k = near[a0] | near[b0]
    a0, b0 = a0[k], b0[k]
    q = np.unique(np.sort(np.c_[a0, b0], 1), axis=0)
    w = 1 / np.maximum(np.linalg.norm(X[q[:, 0]] - X[q[:, 1]], axis=1), 1e-6 * reach) ** 2
    bound = np.zeros(len(X), bool)
    bound[pts] = True
    one = np.zeros(len(X), bool)
    one[pts[num == 1]] = True                                          # 只挨着一个边界：可以沿表面动
    C, S = _area(X, off[inner:] - off[inner], lab[off[inner]:])
    N = np.zeros_like(X)
    np.add.at(N, a, S[f - inner])
    N /= np.maximum(np.linalg.norm(N, axis=1), 1e-300)[:, None]
    flat = np.ones(len(X))                                             # 同一个边界里的尖棱：点不能随便滑，留在原处
    np.minimum.at(flat, a, (S[f - inner] * N[a]).sum(1) / np.maximum(np.linalg.norm(S[f - inner], axis=1), 1e-300))
    one &= flat > 0.9
    e = bound[q].all(1)
    _spread(D, q[e], w[e], near & one)
    D[one] -= (D[one] * N[one]).sum(1)[:, None] * N[one]
    _spread(D, q, w, near & ~bound)
    # 动过的点碰到的单元，逐个核对质量；变差的退回一半，直到不再变差
    go = np.linalg.norm(D, axis=1) > 1e-4 * reach
    hit = np.unique(np.r_[_touch(off, lab, go)])
    cells = np.zeros(int(max(own.max(), nei.max())) + 1, bool)
    cells[own[hit]] = True
    cells[nei[hit[hit < len(nei)]]] = True
    G = _Check(X, off, lab, own, nei, cells)
    old, k = G(X), np.ones(len(X))
    for n in range(9):
        new = G(X + D * k[:, None])
        bad = (new[0] > np.maximum(old[0] + 0.5, 65)) | (new[1] > np.maximum(old[1] + 0.05, 4)) | (new[2] < np.minimum(0.1 * old[2], 0.02))
        if not bad.any():
            break
        p = G.points(bad)
        k[p] = 0 if n > 5 else k[p] / 2
    else:
        return 0
    M["points"] = X + D * k[:, None]
    return int((k[lead] > 0).sum())


def _sides(off, lab, faces, near=None):
    """面的每条边：起点、终点、属于哪个面。near：只要碰到这些点的面。"""
    if near is not None:
        n = np.diff(off)
        faces = faces[np.logical_or.reduceat(near[lab], off[:-1])[faces] & (n[faces] > 0)]
    n = np.diff(off)[faces]
    k = np.repeat(np.arange(len(faces)), n)
    i = np.arange(n.sum()) - np.repeat(np.cumsum(n) - n, n)
    s = off[faces][k]
    return lab[s + i], lab[s + (i + 1) % n[k]], faces[k]


def _touch(off, lab, go):
    return np.flatnonzero(np.logical_or.reduceat(go[lab], off[:-1]))


def _nearest(P, e, x, step):
    """x 到折线 e 最近的点。"""
    n = np.maximum(np.ceil(np.linalg.norm(P[e[:, 1]] - P[e[:, 0]], axis=1) / max(step, 1e-300)), 1).astype(int)
    k = np.repeat(np.arange(len(e)), n + 1)
    t = (np.arange(len(k)) - np.repeat(np.cumsum(n + 1) - n - 1, n + 1)) / n[k]
    A, B = P[e[:, 0]], P[e[:, 1]]
    k = k[cKDTree(A[k] + (B - A)[k] * t[:, None]).query(x)[1]]
    u = (B - A)[k]
    return A[k] + u * np.clip(((x - A[k]) * u).sum(1) / np.maximum((u * u).sum(1), 1e-300), 0, 1)[:, None]


def _spread(D, q, w, free):
    """free 里的点取周围点位移的加权平均，别的点不变。"""
    i = np.flatnonzero(free)
    if not len(i):
        return
    n = np.full(len(D), -1)
    n[i] = np.arange(len(i))
    a, b, w = np.r_[q[:, 0], q[:, 1]], np.r_[q[:, 1], q[:, 0]], np.r_[w, w]
    k = free[a]
    a, b, w = a[k], b[k], w[k]
    d = np.bincount(n[a], w, len(i))
    keep = d > 0
    d[~keep] = 1
    j = free[b]
    A = sparse.diags(d) - sparse.csr_matrix((w[j], (n[a[j]], n[b[j]])), (len(i), len(i)))
    m = sparse.diags(1 / d)
    for c in range(3):
        rhs = np.bincount(n[a[~j]], w[~j] * D[b[~j], c], len(i))
        D[i, c] = cg(A, rhs, rtol=1e-4, maxiter=400, M=m)[0] if np.abs(rhs).max() > 0 else 0


def _area(X, off, lab):
    """面的中心和面积矢量，算法和 OpenFOAM 一样。"""
    n = np.diff(off)
    k = np.repeat(np.arange(len(n)), n)
    p = X[lab]
    j = np.arange(len(lab)) + 1
    j[off[1:] - 1] = off[:-1]
    q, m = X[lab[j]], np.add.reduceat(p, off[:-1]) / n[:, None]
    s = np.cross(q - p, m[k] - p) / 2
    S = np.add.reduceat(s, off[:-1])
    h = S / np.maximum(np.linalg.norm(S, axis=1), 1e-300)[:, None]
    g = (s * h[k]).sum(1)
    t = np.add.reduceat(g, off[:-1])
    C = np.add.reduceat(g[:, None] * (p + q + m[k]) / 3, off[:-1]) / np.where(np.abs(t) > 1e-300, t, 1)[:, None]
    return np.where((np.abs(t) > 1e-300)[:, None], C, m), S


class _Check:
    """给定点的位置，算选中单元的每个面：不正交的角度、偏斜、单元中心到面的距离和单元大小的比（小于 0 就是翻过来了）。"""

    def __init__(self, X, off, lab, own, nei, cells):
        N = np.full(len(own), -1)
        N[:len(nei)] = nei
        face = cells[own] | ((N >= 0) & cells[N])                      # 选中单元的面；另一侧的单元也要算中心，所以再往外一圈
        more = np.zeros_like(cells)
        more[own[face]] = True
        more[N[face & (N >= 0)]] = True
        f = np.flatnonzero(more[own] | ((N >= 0) & more[N]))
        n = np.diff(off)[f]
        k = np.repeat(np.arange(len(f)), n)
        i = np.arange(n.sum()) - np.repeat(np.cumsum(n) - n, n)
        self.lab, self.off = lab[off[f][k] + i], np.r_[0, np.cumsum(n)]
        num = np.cumsum(more) - 1
        self.o = np.where(more[own[f]], num[own[f]], -1)
        self.n = np.where((N[f] >= 0) & more[N[f]], num[N[f]], -1)
        self.count, self.k = int(more.sum()), k
        self.see = np.flatnonzero(face[f])

    def __call__(self, X):
        C, S = _area(X, self.off, self.lab)
        o, n, m = self.o, self.n, self.count
        A, B = o >= 0, n >= 0
        num = np.bincount(o[A], minlength=m) + np.bincount(n[B], minlength=m)
        c = np.stack([(np.bincount(o[A], C[A, i], m) + np.bincount(n[B], C[B, i], m)) / num for i in range(3)], 1)
        v, z = np.zeros(m), np.zeros((m, 3))
        for q, j, s in ((o, A, 1), (n, B, -1)):                        # 每个面和单元中心围成的棱锥
            t = s * (S[j] * (C[j] - c[q[j]])).sum(1) / 3
            v += np.bincount(q[j], t, m)
            for i in range(3):
                z[:, i] += np.bincount(q[j], t * (0.75 * C[j, i] + 0.25 * c[q[j], i]), m)
        c = np.where(np.abs(v)[:, None] > 1e-300, z / np.where(np.abs(v) > 1e-300, v, 1)[:, None], c)
        i = self.see
        o, n, C, S = o[i], n[i], C[i], S[i]
        # 边上的单元只有一侧
        q, two = np.where(o >= 0, o, n), (o >= 0) & (n >= 0)
        s = np.maximum(np.linalg.norm(S, axis=1), 1e-300)
        h = S / s[:, None] * np.where(o >= 0, 1, -1)[:, None]
        r = C - c[q]
        d = np.where(two[:, None], c[n] - c[q], h * (h * r).sum(1)[:, None])
        l = np.maximum(np.linalg.norm(d, axis=1), 1e-300)
        dot = (d * h).sum(1)
        angle = np.degrees(np.arccos(np.clip(dot / l, -1, 1)))
        u = r - ((h * r).sum(1) / np.where(np.abs(dot) > 1e-300, dot, 1e-300))[:, None] * d
        t = np.linalg.norm(u, axis=1)
        e = u / np.maximum(t, 1e-300)[:, None]
        k = np.full(len(self.off) - 1, -1)
        k[i] = np.arange(len(i))
        g = k[self.k]
        j = g >= 0
        w = np.zeros(len(i))
        np.maximum.at(w, g[j], np.abs((e[g[j]] * (X[self.lab[j]] - C[g[j]])).sum(1)))
        size = np.cbrt(np.maximum(np.abs(v), 1e-300))
        gap = np.minimum((h * r).sum(1) / size[q], np.where(two, (h * (c[n] - C)).sum(1) / size[n], np.inf))
        return np.where(two, angle, 0), t / np.maximum(np.maximum(w, np.where(two, 0.2, 0.4) * l), 1e-300), np.where(v[q] > 0, gap, -1)

    def points(self, bad):
        """这些面两侧的单元的全部顶点。"""
        c = np.zeros(self.count, bool)
        i = self.see[bad]
        for q in (self.o[i], self.n[i]):
            c[q[q >= 0]] = True
        f = ((self.o >= 0) & c[self.o]) | ((self.n >= 0) & c[self.n])
        return np.unique(self.lab[f[self.k]])
