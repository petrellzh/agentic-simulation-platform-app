"""测试用：划一个叶片通道的多块六面体网格，给 TurboGrid、AutoGrid5 的替身用，不随软件发布。

分块：叶片外面一圈 O 形网格，前、后、上、下接 H 形网格（和 AutoGrid5 的 O4H 一样）；有叶尖间隙时，间隙里再加一块。
在每一层上用（子午弧长 ÷ 半径，θ）这个保角平面排点，再放回三维。周期面是自己定的，和平台几何里的周期面不是同一个。
"""
import ctypes
import math
import re
from pathlib import Path

import numpy as np
from scipy.spatial import Delaunay, cKDTree

from sim.geometry.blades import Channel, polar, xyz


# ---------------------------------------------------------------- 排点
def geom(n, first):
    """0～1 之间 n 格，第一格是 first，往后按比例放大。"""
    if first * n >= 1:
        return np.linspace(0, 1, n + 1)
    a, b = 1.0, 50.0
    for _ in range(80):
        q = (a + b) / 2
        s = first * ((q ** n - 1) / (q - 1) if q > 1 + 1e-12 else n)
        a, b = (q, b) if s < 1 else (a, q)
    x = np.r_[0, np.cumsum(a ** np.arange(n))]
    return x / x[-1]


def both(n, a, b):
    """两头都加密：第一格 a，最后一格 b。"""
    m = n // 2
    f = lambda c, k: geom(k, min(2 * c, 1 / k)) / 2
    return np.r_[f(a, m), 1 - f(b, n - m)[::-1][1:]]


def coons(b, t, l, r):
    """四条边围成的曲面：b、t 从左到右，l、r 从下到上。返回 (i, j, 2)。"""
    f = lambda q: np.r_[0, np.cumsum(np.linalg.norm(np.diff(q, axis=0), axis=1))]
    g = lambda q: f(q) / max(f(q)[-1], 1e-300)
    u0, u1, v0, v1 = g(b), g(t), g(l), g(r)
    U, V = np.empty((len(b), len(l))), np.empty((len(b), len(l)))
    for i in range(len(b)):                                           # 对边的疏密不一样时，里面的点按两边线性过渡
        for j in range(len(l)):
            d = 1 - (u1[i] - u0[i]) * (v1[j] - v0[j])
            U[i, j] = (u0[i] + v0[j] * (u1[i] - u0[i])) / d
            V[i, j] = (v0[j] + u0[i] * (v1[j] - v0[j])) / d
    U, V = U[..., None], V[..., None]
    B, T, L, R = b[:, None], t[:, None], l[None], r[None]
    return (1 - V) * B + V * T + (1 - U) * L + U * R - ((1 - U) * (1 - V) * b[0] + U * (1 - V) * b[-1] + (1 - U) * V * t[0] + U * V * t[-1])


def along(P, s):
    d = np.r_[0, np.cumsum(np.linalg.norm(np.diff(P, axis=0), axis=1))]
    return np.stack([np.interp(s * d[-1], d, P[:, i]) for i in range(P.shape[1])], 1)


# ---------------------------------------------------------------- 一排叶片
class Passage:
    def __init__(self, hub, shroud, loops, count, tip=(0, 0), root=(0, 0)):
        """hub、shroud: (z, r)；loops: [(点 (n, 3), {第几个点: le1/le2/te1/te2})]。单位米。"""
        self.ch, self.count, self.tip, self.root = Channel(hub, shroud), count, tip, root
        rows, near = [], None
        for P, m in loops:
            zr, th = polar(np.r_[P, P[:1]], near)
            near = th.mean()
            t, s = self.ch.find(zr)
            le, te = (sorted(i for i, v in m.items() if v[:2] == k) for k in ("le", "te"))
            n, seg = len(P), []
            ring = lambda a, b: np.arange(a, b + (1 if b > a else n + 1)) % n
            a, b = (le[0], le[-1]), (te[0], te[-1])
            a = a if a[1] - a[0] < n / 2 else a[::-1]
            b = b if b[1] - b[0] < n / 2 else b[::-1]
            for i, j in ((a[1], b[0]), (b[0], b[1]), (b[1], a[0]), (a[0], a[1])):
                seg.append(ring(i, j) if i != j else np.array([i]))
            Q = np.c_[t[:-1], s[:-1], th[:-1]]
            rows.append([along(Q[k] * [self.ch.length, 1e-9, 1], np.linspace(0, 1, c)) / [self.ch.length, 1e-9, 1] if len(k) > 1 else Q[k] for k, c in zip(seg, (400, 25, 400, 25))])
        self.S = np.stack([np.concatenate([q[:-1] if len(q) > 1 else q[:0] for q in r]) for r in rows])      # (截面, 一圈的点, (t, s, θ))
        self.S = self.S[np.argsort(self.S[..., 1].mean(1))]
        self.iup = 0                                                  # 一圈的点从前缘（平的时候是它的一头）开始

    def level(self, sj):
        """这一层上的叶型：sj(t) 是这一层的叶高。返回 (t, θ)。"""
        T, S, H = self.S[..., 0], self.S[..., 1], self.S[..., 2]
        n = T.shape[1]
        s = np.full(n, float(np.mean(sj(T.mean(0)))))
        look = lambda A, s: np.array([np.interp(s[k], S[:, k], A[:, k]) for k in range(n)])
        for _ in range(5):
            s = sj(look(T, s))
        return look(T, s), look(H, s)

    def blocks(self, side=36, nose=8, ring=10, across=8, up=14, down=16, span=28, gap=6, first=1e-4, thick=0.24, own=0.0, open=None):
        """返回 {块的名字: (ni, nj, nk, 3)}，j 从轮毂到机匣；没有间隙的块 j 到顶，间隙里的块只有 gap 层。"""
        if open is None:                                              # 块的角放在哪儿、外圈多厚，单元才不会翻、也不太歪，跟叶片有多斜有关：挨个试
            make = lambda o, h, s=span, g=gap: self.blocks(side, nose, ring, across, up, down, s, g, first, h * thick, own, o)
            rough, best = lambda o, h: self.flipped(make(o, h, min(span, 4), 1)), None      # 挑参数时从轮毂到机匣只取几层，快得多
            for h in (1, 0.75, 0.5, 0.35, 0.25, 0.18, 0.12):
                tried = {}
                for o in (50, 60, 55, 68):
                    tried[o] = rough((o, o), h)
                    if not sum(n for n, _ in tried[o]) and max(a for _, a in tried[o]) < 78:
                        break
                o = tuple(min(tried, key=lambda q: tried[q][k]) for k in (0, 1))      # 前缘和尾缘各挑各的
                n, a = zip(*(tried[o[0]] if o[0] == o[1] else rough(o, h)))
                if best is None or (sum(n), max(a)) < best[0]:
                    best = ((sum(n), max(a)), o, h)
                if best[0] < (0, 78):
                    break
            g = make(*best[1:])
            n, a = zip(*self.flipped(g))
            self.info |= {"bad": sum(n), "angle": max(a), "open": best[1], "thick": best[2]}
            return g
        ch, N, X = self.ch, self.count, np.linspace(0, 1, 2001)
        h = np.linalg.norm(ch.shroud(X) - ch.hub(X), axis=1)
        a, b = self.S[..., 0].min(), self.S[..., 0].max()
        w = np.clip((X - a) / (b - a), 0, 1)
        far = [(g[0] + (g[1] - g[0]) * w) / h for g in (self.root, self.tip)]      # 间隙占叶高的多少
        lo, hi = lambda t: np.interp(t, X, far[0]), lambda t: 1 - np.interp(t, X, far[1])
        f = first / float(np.median(h))
        n0, n1 = gap if max(self.root) > 0 else 0, gap if max(self.tip) > 0 else 0
        eta = np.linspace(0, 1, gap + 1)
        L = [lambda t, e=e: e * lo(t) for e in eta[:-1]] if n0 else []
        L += [lambda t, e=e: lo(t) + (hi(t) - lo(t)) * e for e in both(span, f, f)]
        L += [lambda t, e=e: hi(t) + (1 - hi(t)) * e for e in eta[1:]] if n1 else []
        out, caps = {}, []
        for j, sj in enumerate(L):
            for k, q in self.plane(sj, side, nose, ring, across, up, down, first, thick, own, open).items():
                out.setdefault(k, []).append(q)
        full = {k: np.stack(v, 1) for k, v in out.items() if k not in ("gapO", "gapH")}
        for k in ("gapO", "gapH"):
            if n0:
                full[k + " hub"] = np.stack(out[k][:n0 + 1], 1)
            if n1:
                full[k + " shroud"] = np.stack(out[k][-n1 - 1:], 1)
        self.info = {"side": side, "nose": nose, "n0": n0, "n1": n1}
        return full

    @staticmethod
    def flipped(blocks):
        """前半边、后半边各有几个翻转的单元，最大的非正交角是多少：[[几个, 角度], [几个, 角度]]。"""
        out = [[0, 0.0], [0, 0.0]]
        for k, g in blocks.items():
            v, a = volumes(g), slant(g)
            b, h = v * np.sign(v.sum()) <= 0, len(v) // 2
            whole = k.startswith(("up", "down")) and len(k.split()[0]) > 4      # 叶片前面的块、后面的块
            for i, q in ((int(k.startswith("down")), slice(None)),) if whole else ((0, slice(h)), (1, slice(h, None))):
                out[i][0] += int(b[q].sum())
                out[i][1] = max(out[i][1], float(a[q].max()))
        return out

    def plane(self, sj, side, nose, ring, across, up, down, first, thick, own, open):
        ch, N, X = self.ch, self.count, np.linspace(0, 1, 2001)
        zr = ch.at(X, sj(X))
        r = zr[:, 1]
        m = np.r_[0, np.cumsum(np.linalg.norm(np.diff(zr, axis=0), axis=1) / ((r[1:] + r[:-1]) / 2))]      # 保角平面的横坐标
        t, th = self.level(sj)
        P = np.c_[np.interp(t, X, m), th]
        n = len(P)
        half, pitch = n // 2, 2 * math.pi / N
        # 一圈法线：把转角沿弧长抹匀，尖角处的外圈才连得起来
        Q = np.r_[P, P[:1]]
        d = np.linalg.norm(np.diff(Q, axis=0), axis=1)
        s = np.r_[0, np.cumsum(d)]
        g = np.linspace(0, s[-1], 4001)
        F = np.stack([np.interp(g, s, Q[:, i]) for i in (0, 1)], 1)
        e = np.diff(F, axis=0)
        ang = np.unwrap(np.arctan2(e[:, 1], e[:, 0]))
        turn = 2 * math.pi * np.sign(ang[-1] - ang[0])
        k = 14                                                        # 高斯平滑的半宽
        ker = np.exp(-np.linspace(-2.5, 2.5, 5 * k + 1) ** 2 / 2)
        A = np.r_[ang - turn, ang, ang + turn]
        A = np.convolve(A, ker / ker.sum(), "same")[len(ang):2 * len(ang)]
        out = 1 if turn < 0 else -1                                   # 顺时针时外面在左边
        nor = np.c_[-np.sin(A), np.cos(A)] * out
        G = F[:-1]
        near = cKDTree(np.r_[G + [0, pitch], G - [0, pitch]]).query(G)[0].min() if N > 1 else 0.5
        depth = thick * min(near, 1.2 * np.linalg.norm(np.ptp(G, axis=0)))      # 外圈离叶片多远：看离相邻叶片最近处有多宽
        R = G + depth * nor
        # 沿叶片一圈的疏密：叶片上的长度和外圈上的长度各算一半
        lb, lr = np.linalg.norm(np.diff(np.r_[G, G[:1]], axis=0), axis=1), np.linalg.norm(np.diff(np.r_[R, R[:1]], axis=0), axis=1)
        c = np.r_[0, np.cumsum(lb / lb.sum() + 1.5 * lr / lr.sum())]
        at = lambda x: np.interp(x, c, np.arange(len(c)))
        le, te = int(np.argmin(G @ self.axis(P))), int(np.argmax(G @ self.axis(P)))
        ends = []
        y = np.r_[A - turn, A, A + turn]
        for i, o in zip((le, te), open):                              # 前后两小段：外圈的法线从前缘（尾缘）方向偏开这么多度的地方
            j = i + len(A)
            far = math.radians(o)
            lo_ = j - np.argmax(np.abs(y[j - np.arange(len(A) // 2)] - y[j]) > far)
            hi_ = j + np.argmax(np.abs(y[j + np.arange(len(A) // 2)] - y[j]) > far)
            ends.append((lo_ - len(A), hi_ - len(A)))
        C = np.r_[c[:-1] - c[-1], c[:-1], c[:-1] + c[-1], 3 * c[-1]]
        cc = lambda i: C[i + len(A)]
        (a0, a1), (b0, b1) = ends
        if b0 < a1:
            b0, b1 = b0 + len(A), b1 + len(A)
        c0, c1, c2, c3 = cc(a0), cc(a1), cc(b0), cc(b1)
        c4 = c0 + c[-1]
        x = np.r_[np.linspace(c0, c1, nose + 1)[:-1], np.linspace(c1, c2, side + 1)[:-1], np.linspace(c2, c3, nose + 1)[:-1], np.linspace(c3, c4, side + 1)]
        x = x % c[-1]
        pick = lambda V: np.stack([np.interp(at(x), np.arange(len(V) + 1), np.r_[V[:, i], V[:1, i]]) for i in (0, 1)], 1)
        B, O = pick(G), pick(R)
        B[-1], O[-1] = B[0], O[0]
        rad = float(np.interp(P[:, 0].mean(), m, r))
        z = geom(ring, first / (rad * depth))
        res = {"skin": B[:, None] + (O - B)[:, None] * z[None, :, None]}
        i1, i2, i3 = nose, nose + side, 2 * nose + side
        q = np.arange(len(B))
        kf, ku, kb, kl = q[:i1 + 1], q[i1:i2 + 1], q[i2:i3 + 1][::-1], q[i3:][::-1]      # 前（下→上）、上面、后（下→上）、下面，上下两侧都从前往后
        if O[ku, 1].mean() < O[kl, 1].mean():
            kf, ku, kb, kl = kf[::-1], kl, kb[::-1], ku
        front, upper, back, lower = O[kf], O[ku], O[kb], O[kl]
        # 中弧线，前后按叶片的角度延长
        u = np.linspace(0, 1, 81)
        cam = (along(upper, u) + along(lower, u)) / 2
        k0, k1 = (cam[8] - cam[0]), (cam[-1] - cam[-9])
        k0, k1 = k0[1] / k0[0], k1[1] / k1[0]
        far = 0.5 * (cam[-1, 0] - cam[0, 0])

        def line(x):
            x = np.asarray(x, float)
            y = np.interp(x, cam[:, 0], cam[:, 1])
            y = np.where(x < cam[0, 0], cam[0, 1] - k0 * far * (1 - np.exp((x - cam[0, 0]) / far)), y)
            return np.where(x > cam[-1, 0], cam[-1, 1] + k1 * far * (1 - np.exp(-(x - cam[-1, 0]) / far)), y) + own * pitch * np.sin(math.pi * (x - m[0]) / m[-1])
        xa, xb = float((upper[0, 0] + lower[0, 0]) / 2), float((upper[-1, 0] + lower[-1, 0]) / 2)
        f = lambda q: np.r_[0, np.cumsum(np.linalg.norm(np.diff(q, axis=0), axis=1))] / np.linalg.norm(np.diff(q, axis=0), axis=1).sum()
        mid = xa + (xb - xa) * (f(upper) + f(lower)) / 2
        step = max(mid[1] - mid[0], mid[-1] - mid[-2])
        g0, g1 = geom(up, min(step / (xa - m[0]), 1 / up)), geom(down, min(step / (m[-1] - xb), 1 / down))
        pre, post = xa - (xa - m[0]) * g0[::-1], xb + (m[-1] - xb) * g1
        per = lambda x, k: np.c_[x, line(x) + k * pitch / 2]
        edge = lambda p, q, w: p + (q - p) * w[:, None]
        last = float(np.linalg.norm(O[i1 + side // 2] - B[i1 + side // 2])) * float(z[-1] - z[-2])
        fan = lambda p, q: geom(across, min(1.2 * last / max(np.linalg.norm(q - p), 1e-300), 1 / across))
        y0, y1 = line(m[0]), line(m[-1])
        w = 0.17 * pitch
        I1, I2, E1, E2 = np.array([m[0], y0 - w]), np.array([m[0], y0 + w]), np.array([m[-1], y1 - w]), np.array([m[-1], y1 + w])
        P1, P2, M1, M2, Z1, Z2 = per(pre, -1), per(pre, 1), per(mid, -1), per(mid, 1), per(post, -1), per(post, 1)
        fine = f(front)

        def corner(p, wall, a, b):                                    # 外圈的四个角上，外面有三个块：两条分界线把那 180° 分成三份
            n, a, b = p - wall, a - p, b - p
            at_ = lambda v: math.atan2(v[1], v[0])
            wrap = lambda v: (v + math.pi) % (2 * math.pi) - math.pi
            return [np.array([math.cos(q), math.sin(q)]) for q in (at_(n) + wrap(at_(a) - at_(n)) / 3, at_(n) + wrap(at_(b) - at_(n)) / 3)]

        def bend(p, q, d, w):                                         # 从角上顺着方向 d 出发，弯到 q；w 是各点占全长的比例
            L, s_ = np.linalg.norm(q - p), np.linspace(0, 1, 201)[:, None]
            c1, c2 = p + d * min(0.4 * L, 0.3 * pitch), q + (p - q) / L * min(0.3 * L, 0.3 * pitch)
            C = (1 - s_) ** 3 * p + 3 * (1 - s_) ** 2 * s_ * c1 + 3 * (1 - s_) * s_ ** 2 * c2 + s_ ** 3 * q
            return np.stack([np.interp(w, f(C), C[:, i]) for i in (0, 1)], 1)
        dl, du = corner(lower[0], B[kl[0]], front[1], lower[1]), corner(upper[0], B[ku[0]], front[-2], upper[1])
        el, eu = corner(lower[-1], B[kl[-1]], back[1], lower[-2]), corner(upper[-1], B[ku[-1]], back[-2], upper[-2])
        w0, w1 = (pre - m[0]) / (xa - m[0]), (post - xb) / (m[-1] - xb)
        la, ua = bend(lower[0], I1, dl[0], 1 - w0), bend(upper[0], I2, du[0], 1 - w0)
        lb_, ub = bend(lower[-1], E1, el[0], w1), bend(upper[-1], E2, eu[0], w1)
        l0, l1 = bend(lower[0], M1[0], dl[1], fan(lower[0], M1[0]))[::-1], bend(lower[-1], M1[-1], el[1], fan(lower[-1], M1[-1]))[::-1]
        u0, u1 = bend(upper[0], M2[0], du[1], fan(upper[0], M2[0])), bend(upper[-1], M2[-1], eu[1], fan(upper[-1], M2[-1]))
        e = np.linspace(0, 1, across + 1)
        res["down"], res["up"] = coons(M1, lower, l0, l1), coons(upper, M2, u0, u1)
        res["upStream"] = coons(la, ua, edge(I1, I2, fine), front)
        res["upStream down"], res["upStream up"] = coons(P1, la, edge(P1[0], I1, e), l0), coons(ua, P2, edge(I2, P2[0], e), u0)
        res["downStream"] = coons(lb_, ub, back, edge(E1, E2, f(back)))
        res["downStream down"], res["downStream up"] = coons(Z1, lb_, l1, edge(Z1[-1], E1, e)), coons(ub, Z2, u1, edge(E2, Z2[-1], e))
        # 叶尖间隙：里面再缩一圈，中间一块 H
        c_ = (B[ku] + B[kl]) / 2
        v = np.empty(len(B))
        v[:i1 + 1], v[i1:i2 + 1], v[i2:i3 + 1], v[i3:] = 0, np.linspace(0, 1, side + 1), 1, np.linspace(1, 0, side + 1)
        v = np.clip(v, 0.06, 0.94)
        core = np.stack([np.interp(v, np.linspace(0, 1, side + 1), c_[:, i]) for i in (0, 1)], 1)
        I = core + 0.45 * (B - core)
        res["gapO"] = I[:, None] + (B - I)[:, None] * np.linspace(0, 1, 5)[None, :, None]
        res["gapH"] = coons(I[kl], I[ku], I[kf], I[kb])

        def back3(q):
            tt = np.interp(q[..., 0], m, X)
            return xyz(ch.at(tt.ravel(), sj(tt.ravel())), q[..., 1].ravel()).reshape(*q.shape[:-1], 3)
        return {k: back3(q) for k, q in res.items()}

    def axis(self, P):
        """弦线的方向。"""
        i, j = int(P[:, 0].argmin()), int(P[:, 0].argmax())
        d = P[j] - P[i]
        return d / np.linalg.norm(d)


def volumes(g):
    """六面体的有向体积。"""
    cut = lambda i: slice(1, None) if i else slice(None, -1)
    a = g[:-1, :-1, :-1]
    c = {(i, j, k): g[cut(i), cut(j), cut(k)] - a for i in (0, 1) for j in (0, 1) for k in (0, 1)}
    x = c[1, 1, 1]
    v = 0
    for q, r in (((1, 0, 0), (1, 1, 0)), ((1, 1, 0), (0, 1, 0)), ((0, 1, 0), (0, 1, 1)), ((0, 1, 1), (0, 0, 1)), ((0, 0, 1), (1, 0, 1)), ((1, 0, 1), (1, 0, 0))):
        v = v + np.einsum("...i,...i->...", np.cross(c[q], c[r]), x)
    return v / 6


def slant(g):
    """每个单元六个面里最歪的一个：和相邻单元中心的连线偏离面的法线多少度。"""
    n = np.array(g.shape[:3]) - 1
    cut = lambda i, m: slice(i, i + m)
    c = sum(g[cut(i, n[0]), cut(j, n[1]), cut(k, n[2])] for i in (0, 1) for j in (0, 1) for k in (0, 1)) / 8
    out = np.zeros(n)
    for x in range(3):
        if n[x] < 2:
            continue
        q, m, o = np.moveaxis(g, x, 0)[1:-1], np.moveaxis(c, x, 0), np.moveaxis(out, x, 0)
        s, d = np.cross(q[:, 1:, 1:] - q[:, :-1, :-1], q[:, :-1, 1:] - q[:, 1:, :-1]), m[1:] - m[:-1]
        e = np.abs(np.einsum("...i,...i->...", s, d)) / np.maximum(np.linalg.norm(s, axis=-1) * np.linalg.norm(d, axis=-1), 1e-300)
        a = np.degrees(np.arccos(np.clip(e, 0, 1)))
        np.maximum(o[:-1], a, out=o[:-1])
        np.maximum(o[1:], a, out=o[1:])
    return out


WORD = 8                                                              # VTK 自带的 CGNS 库用 64 位整数


# ---------------------------------------------------------------- 写 CGNS：用 VTK 自带的 CGNS 库，和真的软件用的是同一个库
class Cgns:
    def __init__(self, path, adf=False):
        import vtkmodules
        d = Path(vtkmodules.__file__).parent
        f = [p for q in (d, d.parent / "vtk.libs", d / ".dylibs") if q.is_dir() for p in q.iterdir() if re.match(r"(lib)?vtkcgns", p.name) and re.search(r"\.(so|dylib|dll)", p.name)]
        self.lib = ctypes.CDLL(str(min(f, key=lambda p: len(p.name))))
        self.f = ctypes.c_int()
        self._("cg_set_file_type", 1 if adf else 2)                   # 1 ADF，2 HDF5
        self._("cg_open", str(path).encode(), 1, ctypes.byref(self.f))
        self.b = ctypes.c_int()
        self._("cg_base_write", self.f, b"Base", 3, 3, ctypes.byref(self.b))

    def _(self, name, *a):
        if getattr(self.lib, "vtkcgns_" + name)(*a):
            self.lib.vtkcgns_cg_get_error.restype = ctypes.c_char_p
            raise RuntimeError(name + ": " + self.lib.vtkcgns_cg_get_error().decode())

    def coords(self, z, X):
        for i, n in enumerate("XYZ"):
            x = np.ascontiguousarray(X[..., i].ravel(order="F"), float)
            self._("cg_coord_write", self.f, self.b, z, 4, b"Coordinate" + n.encode(), x.ctypes.data_as(ctypes.c_void_p), ctypes.byref(ctypes.c_int()))

    def grid(self, name, X):
        n = np.array(X.shape[:3])
        size = np.r_[n, n - 1, 0, 0, 0].astype(self.word())
        z = ctypes.c_int()
        self._("cg_zone_write", self.f, self.b, name.encode()[:32], size.ctypes.data_as(ctypes.c_void_p), 2, ctypes.byref(z))
        self.coords(z, X)

    def cells(self, name, X, sections, bcs):
        """sections: [(名字, CGNS 单元类型, 连接表)]；bcs: {边界名: (类型, 连接表)}。"""
        n = sum(len(c) for _, _, c in sections)
        size, z, at = np.array([len(X), n, 0], self.word()), ctypes.c_int(), 1
        self._("cg_zone_write", self.f, self.b, name.encode(), size.ctypes.data_as(ctypes.c_void_p), 3, ctypes.byref(z))
        self.coords(z, X)
        for nm, ty, c in [*sections, *((k, t, c) for k, (t, c) in bcs.items())]:
            q = np.ascontiguousarray(c + 1, self.word())
            i = ctypes.c_int64 if q.itemsize == 8 else ctypes.c_int
            self._("cg_section_write", self.f, self.b, z, nm.encode()[:32], ty, i(at), i(at + len(c) - 1), 0, q.ctypes.data_as(ctypes.c_void_p), ctypes.byref(ctypes.c_int()))
            if nm in bcs:
                r = np.array([at, at + len(c) - 1], self.word())
                self._("cg_boco_write", self.f, self.b, z, nm.encode()[:32], 20, 6, i(2), r.ctypes.data_as(ctypes.c_void_p), ctypes.byref(ctypes.c_int()))
            at += len(c)

    @staticmethod
    def word():
        """这个库的整数是 32 位还是 64 位。"""
        return np.int64 if WORD == 8 else np.int32

    def close(self):
        self._("cg_close", self.f)
