"""叶轮机械的一排叶片：轮毂线、机匣线、叶型、叶片数 → 一个叶片通道的流体域。

转轴固定是 Z 轴，子午面上的点写成 (z, r)，都从进口往出口。
通道两侧的周期面跟着叶片的弯曲走，把其中一个绕 Z 轴转一个叶片间距正好得到另一个，所以网格能严格对上。
原始的曲线和叶型另外存一份（几何/blades.json），TurboGrid、AutoGrid5 直接用它来划网格。
"""
from __future__ import annotations

import math
import re

import numpy as np
from scipy.interpolate import CubicSpline, PchipInterpolator, make_interp_spline
from scipy.spatial import cKDTree

NAMES = {"inlet": "inlet", "outlet": "outlet", "hub": "hub", "shroud": "shroud", "blade": "blade", "per1": "per1", "per2": "per2"}
TAU = 2 * math.pi


def _bad(msg):
    from .api import GeometryError
    raise GeometryError(msg)


# ---------------------------------------------------------------- 子午面
class Line:
    """子午面上的一条线，按弧长归一化：line(0) 是进口，line(1) 是出口，两头按切线延长。点稀的时候也不会鼓出去。"""

    def __init__(self, pts, what):
        p = np.asarray([tuple(map(float, q)) for q in pts], float)
        if p.ndim != 2 or len(p) < 2 or p.shape[1] not in (2, 3):
            _bad(f"{what}要给至少两个点，每个点是 (z, r) 或 (x, y, z)，从进口到出口")
        if p.shape[1] == 3:
            p = np.c_[p[:, 2], np.hypot(p[:, 0], p[:, 1])]
        if (p[:, 1] < 0).any():
            _bad(f"{what}里有半径小于 0 的点")
        d = np.r_[0, np.cumsum(np.linalg.norm(np.diff(p, axis=0), axis=1))]
        ok = np.r_[True, np.diff(d) > 1e-9 * d[-1]]
        if d[-1] <= 0 or ok.sum() < 2:
            _bad(f"{what}的点都重合了")
        self.p, self.s, self.length = p[ok], d[ok] / d[-1], float(d[-1])
        self.f = PchipInterpolator(self.s, self.p) if len(self.p) > 2 else None
        self.g = self.f.derivative() if self.f else None

    def __call__(self, t):
        t = np.asarray(t, float)
        c = np.clip(t, 0, 1)
        return (self.f(c) if self.f else self.p[0] + (self.p[1] - self.p[0]) * c[..., None]) + self.slope(c) * (t - c)[..., None]

    def slope(self, t):
        t = np.clip(np.asarray(t, float), 0, 1)
        return self.g(t) if self.f else np.broadcast_to(self.p[1] - self.p[0], (*t.shape, 2))


class Channel:
    """轮毂和机匣之间的流道。t 从进口 0 到出口 1，s 从轮毂 0 到机匣 1。"""

    def __init__(self, hub, shroud):
        self.hub, self.shroud = Line(hub, "轮毂线 hub "), Line(shroud, "机匣线 shroud ")
        t = np.linspace(0, 1, 201)
        gap = self.shroud(t) - self.hub(t)
        self.span = float(np.median(np.linalg.norm(gap, axis=1)))
        a = self.hub.slope(t)
        side = a[:, 0] * gap[:, 1] - a[:, 1] * gap[:, 0]
        if not ((side > 0).all() or (side < 0).all()):
            _bad("轮毂线和机匣线交叉了，或者方向相反。两条线都要从进口画到出口，机匣在外面")
        self.length = (self.hub.length + self.shroud.length) / 2
        tt, ss = np.meshgrid(np.linspace(-0.1, 1.1, 121), np.linspace(-0.4, 1.4, 37), indexing="ij")
        self.grid, self.tree = np.c_[tt.ravel(), ss.ravel()], cKDTree(self.at(tt.ravel(), ss.ravel()))

    def at(self, t, s):
        s = np.asarray(s, float)[..., None]
        return (1 - s) * self.hub(t) + s * self.shroud(t)

    def find(self, zr):
        """(z, r) → (t, s)。"""
        zr = np.asarray(zr, float).reshape(-1, 2)
        t, s = self.grid[self.tree.query(zr)[1]].T.copy()
        for _ in range(12):
            F = self.at(t, s) - zr
            a, b = (1 - s)[:, None] * self.hub.slope(t) + s[:, None] * self.shroud.slope(t), self.shroud(t) - self.hub(t)
            det = a[:, 0] * b[:, 1] - a[:, 1] * b[:, 0]
            det = np.where(np.abs(det) < 1e-300, 1e-300, det)
            dt, ds = (F[:, 0] * b[:, 1] - F[:, 1] * b[:, 0]) / det, (a[:, 0] * F[:, 1] - a[:, 1] * F[:, 0]) / det
            t, s = t - np.clip(dt, -0.1, 0.1), s - np.clip(ds, -0.3, 0.3)
        return t, s


def polar(P, near=None):
    """(x, y, z) → (z, r)、θ。θ 沿着点的顺序连续；near 是要靠近的角度。"""
    P = np.asarray(P, float)
    th = np.unwrap(np.arctan2(P[:, 1], P[:, 0]))
    if near is not None:
        th = th - TAU * round((th.mean() - near) / TAU)
    return np.c_[P[:, 2], np.hypot(P[:, 0], P[:, 1])], th


def xyz(zr, th):
    zr = np.asarray(zr, float)
    return np.stack([zr[..., 1] * np.cos(th), zr[..., 1] * np.sin(th), zr[..., 0]], -1)


# ---------------------------------------------------------------- 叶型
class Section:
    """一个截面的叶型：一圈封闭的点。统一成同一个绕向，找出前缘、尾缘和尖角。"""

    def __init__(self, pts, ch, near=None, what="叶型"):
        P = np.asarray([tuple(map(float, q)) for q in pts], float)
        if P.ndim != 2 or P.shape[1] != 3 or len(P) < 8:
            _bad(f"{what}要给一圈 (x, y, z) 点，至少 8 个")
        size = np.ptp(P, axis=0).max()
        P = P[np.r_[True, np.linalg.norm(np.diff(P, axis=0), axis=1) > 1e-7 * size]]
        if np.linalg.norm(P[0] - P[-1]) < 1e-6 * size:
            P = P[:-1]
        zr, th = polar(P, near)
        if abs(th[-1] - th[0]) > math.pi:
            _bad(f"{what}绕着 Z 轴转了一整圈，不是一个叶片的截面。转轴必须是 Z 轴")
        t, self.s = ch.find(zr)
        m, y = t * ch.length, zr[:, 1].mean() * th
        if (m * np.roll(y, -1) - y * np.roll(m, -1)).sum() < 0:
            P, m, y, t, th = P[::-1], m[::-1], y[::-1], t[::-1], th[::-1]
            self.s = self.s[::-1]
        k = np.arange(0, len(P), max(len(P) // 400, 1))
        d = (m[k, None] - m[None, k]) ** 2 + (y[k, None] - y[None, k]) ** 2
        a, b = np.unravel_index(int(d.argmax()), d.shape)
        a, b = k[a], k[b]
        self.le, self.te = (a, b) if m[a] < m[b] else (b, a)
        self.P, self.t, self.th, self.chord = P, t, th, float(math.sqrt(d.max()))
        e = np.roll(P, -1, 0) - P
        e /= np.maximum(np.linalg.norm(e, axis=1, keepdims=True), 1e-300)
        turn = np.degrees(np.arccos(np.clip((np.roll(e, 1, 0) * e).sum(1), -1, 1)))
        self.corner = np.nonzero(turn > 50)[0]

    def parts(self, corners=True):
        """在尖角处断开。第一段一定包含前缘（或者从前缘开始）。返回 [(点, 前缘在第几个或 None)]。"""
        n, C = len(self.P), list(self.corner) if corners else []
        if not C:
            C = [self.te]
        C = sorted(C)
        near = [c for c in C if np.linalg.norm(self.P[c] - self.P[self.le]) < 0.01 * self.chord]
        first = near[0] if near else max((c for c in C if c < self.le), default=C[-1])
        C = C[C.index(first):] + C[:C.index(first)]
        out = []
        for a, b in zip(C, [*C[1:], C[0]]):
            k = np.arange(a, b + 1 if b > a else b + n + 1) % n
            hit = np.nonzero(k == self.le)[0]
            out.append((self.P[k], int(hit[0]) if len(hit) and 0 < hit[0] < len(k) - 1 and not near else None))
        return out


def _spline(P):
    d = np.r_[0, np.cumsum(np.linalg.norm(np.diff(P, axis=0), axis=1))]
    return CubicSpline(d / d[-1], P) if len(P) > 3 else make_interp_spline(d / d[-1], P, k=len(P) - 1)


def _spread(curves, n):
    """几个截面共用的取点位置：弯得厉害的地方（前缘）密。"""
    g, W = np.linspace(0, 1, 1601), 0
    for f in curves:
        a, b = f(g, 1), f(g, 2)
        L = np.linalg.norm(a, axis=1)
        w = 1 + np.minimum(np.linalg.norm(np.cross(a, b), axis=1) / np.maximum(L, 1e-300) ** 2, 4000) / math.pi
        W = W + w / w.mean()
    F = np.r_[0, np.cumsum((W[1:] + W[:-1]) / 2)]
    return np.interp(np.linspace(0, 1, n), F / F[-1], g)


def _grid(curves, n):
    s = _spread(curves, n)
    return np.stack([f(s) for f in curves], 1)                       # (沿叶型, 沿叶高, 3)


# ---------------------------------------------------------------- 生成 CAD
def _surface(G, u, v):
    """过所有点的样条曲面。"""
    from OCP.BRepBuilderAPI import BRepBuilderAPI_MakeFace
    from OCP.Geom import Geom_BSplineSurface
    from OCP.gp import gp_Pnt
    from OCP.TColgp import TColgp_Array2OfPnt
    from OCP.TColStd import TColStd_Array1OfInteger, TColStd_Array1OfReal
    ku, kv = min(3, len(u) - 1), min(3, len(v) - 1)
    a = make_interp_spline(u, G, k=ku)
    b = make_interp_spline(v, np.moveaxis(a.c, 1, 0), k=kv)
    C = np.moveaxis(b.c, 1, 0)
    A = TColgp_Array2OfPnt(1, C.shape[0], 1, C.shape[1])
    for i in range(C.shape[0]):
        for j in range(C.shape[1]):
            A.SetValue(i + 1, j + 1, gp_Pnt(*map(float, C[i, j])))

    def knots(t):
        q, c = np.unique(t, return_counts=True)
        K, M = TColStd_Array1OfReal(1, len(q)), TColStd_Array1OfInteger(1, len(q))
        for i, (x, y) in enumerate(zip(q, c)):
            K.SetValue(i + 1, float(x))
            M.SetValue(i + 1, int(y))
        return K, M
    (uk, um), (vk, vm) = knots(a.t), knots(b.t)
    return BRepBuilderAPI_MakeFace(Geom_BSplineSurface(A, uk, vk, um, vm, ku, kv), 1e-6).Face()


def _turn(shape, start, angle):
    """绕 Z 轴转出来的形状。"""
    from OCP.BRepBuilderAPI import BRepBuilderAPI_Transform
    from OCP.BRepPrimAPI import BRepPrimAPI_MakeRevol
    from OCP.gp import gp_Ax1, gp_Dir, gp_Pnt, gp_Trsf
    ax = gp_Ax1(gp_Pnt(0, 0, 0), gp_Dir(0, 0, 1))
    if start:
        t = gp_Trsf()
        t.SetRotation(ax, start)
        shape = BRepBuilderAPI_Transform(shape, t, True).Shape()
    return BRepPrimAPI_MakeRevol(shape, ax, angle).Shape()


class Blades:
    """一排叶片的全部数据。sections 从轮毂往机匣排，每个是一圈 (x, y, z) 点；tip、root 是机匣侧、轮毂侧的间隙 (前缘, 尾缘)。"""

    def __init__(self, hub, shroud, sections, count, tip=0, root=0, label="Blade 1", rpm=None, wheel=None):
        self.ch, self.count, self.label, self.rpm, self.wheel, self.cuts = Channel(hub, shroud), int(count), label, rpm, wheel, {}
        if self.count < 1:
            _bad("叶片数 blades 至少是 1")
        if len(sections) < 2:
            _bad("叶型至少要给两个截面：靠近轮毂的和靠近机匣的")
        self.tip, self.root = self._gap(tip), self._gap(root)
        S, near = [], None
        for i, q in enumerate(sections):
            S.append(Section(q, self.ch, near, f"第 {i + 1} 个叶型"))
            near = S[-1].th.mean()
        S.sort(key=lambda q: q.s.mean())
        if any(b.s.mean() - a.s.mean() < 1e-3 for a, b in zip(S, S[1:])):
            _bad("有两个叶型截面在同一个高度上。截面要沿叶高分开，从轮毂往机匣排")
        self.sections = S
        self.notes, self.pitch = [], TAU / self.count
        wrap = [abs(math.degrees(q.th[q.te] - q.th[q.le])) for q in S]        # 从前缘到尾缘绕着转轴转过多少度
        if max(wrap) > 220:
            _bad(f"叶片从前缘到尾缘绕着轴转了 {max(wrap):.0f}°，绕得太多，叶片之间的流道会又窄又长，划不了网格。离心叶轮一般是 90°～160°。"
                 "把前缘往流道里面移（移到转弯的地方，半径大一些），或者把叶片角写小一点：角度是和子午方向的夹角，越大绕得越多")
        t = [x for q in S for x in (float(q.t.min()), float(q.t.max()))]
        a, b = min(t), max(t)
        near_ = [f"{n}离叶片{e}只有 {d * self.ch.length:.3g}" for n, e, d, k in (("进口", "前缘", a, 0.1), ("出口", "尾缘", 1 - b, 0.2)) if d < k * (b - a)]
        if near_:
            self.notes.append(f"{'，'.join(near_)}，太近了：边界条件会影响叶片，周期面也来不及转直，那里的网格划不好。在 blade_row 里加 extend=(0.5, 0.8)，会自动把流道延长")
        for n, e in (("前缘", "le"), ("尾缘", "te")):
            (p, u), (q, v) = (polar(x.P[[getattr(x, e)]]) for x in (S[0], S[-1]))
            wide, off = math.dist(p[0], q[0]), abs(math.remainder(float(v[0] - u[0]), TAU)) * (p[0, 1] + q[0, 1]) / 2
            if off > 2.2 * wide:                                      # 歪了 65° 以上
                self.notes.append(f"叶片{n}从轮毂到机匣歪了 {math.degrees(math.atan2(off, wide)):.0f}°（沿圆周差 {off:.3g}，那里的流道只有 {wide:.3g} 宽），叶片和轮毂、机匣之间的夹角太尖，网格划不好。"
                                  f"用 blade_angles 时写 stack=\"{e}\"，让{n}对齐")
        if max(wrap) > 40:
            self.notes.append(f"叶片从前缘到尾缘绕着轴转过 {wrap[0]:.0f}°（轮毂一侧）、{wrap[-1]:.0f}°（机匣一侧）")

    @staticmethod
    def _gap(g):
        g = [float(x) for x in (g if isinstance(g, (list, tuple)) else (g, g))]
        if len(g) != 2 or min(g) < 0:
            _bad("间隙要写成一个数，或者 (前缘, 尾缘) 两个数，不能是负的")
        return g if max(g) > 0 else [0.0, 0.0]

    # ---- 叶片表面：把每个截面重新取成一一对应的点，再往轮毂、机匣外面各延长一点
    def _skin(self, n=61):
        S = self.sections
        cut = [q.parts() for q in S]
        if len({(len(c), tuple(e is None for _, e in c)) for c in cut}) > 1:
            cut = [q.parts(False) for q in S]                         # 各个截面的尖角对不上：只在尾缘断开
        self.grids = []
        for k in range(len(cut[0])):
            if cut[0][k][1] is not None:                              # 这一段经过前缘：前缘两边分开取点，让各截面的前缘对齐
                a = _grid([_spline(c[k][0][:c[k][1] + 1]) for c in cut], n)
                b = _grid([_spline(c[k][0][c[k][1]:]) for c in cut], n)
                self.grids.append((np.concatenate([a, b[1:]]), n - 1))
            else:
                m = min(len(c[k][0]) for c in cut)
                self.grids.append((_grid([_spline(c[k][0]) for c in cut], 2 if m == 2 else min(n, max(4 * m, 9))), None))
        s = np.array([q.s.mean() for q in S])
        self.v = (s - s[0]) / (s[-1] - s[0])
        out = []
        ends = []
        for end in (0, 1):
            step = 0.0
            for G, _ in self.grids:
                f = make_interp_spline(self.v, np.moveaxis(G, 1, 0), k=min(3, len(S) - 1))
                d = f(float(end), 1) * (1 if end else -1)
                P = G[:, -1 if end else 0]
                h = 0.02 / (s[-1] - s[0])
                have, more = (self.ch.find(np.c_[q[:, 2], np.hypot(q[:, 0], q[:, 1])])[1] for q in (P, P + d * h))
                have, more = (have - 1, more - 1) if end else (-have, -more)      # 露出流道外面多少（叶高的倍数）
                step = max(step, float(np.max((0.07 - have) / np.maximum((more - have) / h, 1e-6))))
            ends.append(step)
        if max(e * (s[-1] - s[0]) - max(g) / self.ch.span for e, g in zip(ends, (self.root, self.tip))) > 0.35:      # 间隙那一段本来就没有叶片
            self.notes.append(f"叶型只覆盖了叶高的 {s[0] * 100:.0f}%～{s[-1] * 100:.0f}%，其余部分是按趋势延长出来的，最好补上靠近轮毂和机匣的截面")
        for G, le in self.grids:
            f = make_interp_spline(self.v, np.moveaxis(G, 1, 0), k=min(3, len(S) - 1))
            rows, v = [G[:, j] for j in range(G.shape[1])], list(self.v)
            if ends[0] > 1e-3:
                rows.insert(0, rows[0] - f(0.0, 1) * ends[0])
                v.insert(0, -ends[0])
            if ends[1] > 1e-3:
                rows.append(rows[-1] + f(1.0, 1) * ends[1])
                v.append(1 + ends[1])
            out.append((np.stack(rows, 1), np.array(v), le))
        return out

    def _profiles(self, skin, spans):
        """叶高 spans 处的叶型：每个高度返回 (t, θ, 前缘在第几个)。"""
        rows = []
        for G, v, _ in skin:
            q = np.linspace(v[0], v[-1], 61)
            P = make_interp_spline(v, np.moveaxis(G, 1, 0), k=min(3, len(v) - 1))(q)      # (沿叶高, 沿叶型, 3)
            t, s = self.ch.find(np.c_[P[..., 2].ravel(), np.hypot(P[..., 0], P[..., 1]).ravel()])
            t, s, th = t.reshape(P.shape[:2]), np.maximum.accumulate(s.reshape(P.shape[:2]), 0), np.arctan2(P[..., 1], P[..., 0])
            rows.append((t, s, th))
        mid = rows[0][2][30, 0]
        out = []
        for x in spans:
            T, H = [], []
            for t, s, th in rows:
                th = mid + np.angle(np.exp(1j * (th - mid))) if np.ptp(th) < 5 else np.unwrap(np.unwrap(th, axis=1), axis=0)
                T.append([np.interp(x, s[:, k], t[:, k]) for k in range(t.shape[1])])
                H.append([np.interp(x, s[:, k], th[:, k]) for k in range(t.shape[1])])
            out.append((np.concatenate(T), np.concatenate(H)))
        return out

    def _camber(self, skin, t, spans):
        """中弧线的 θ，前后按叶片的角度延长、慢慢变平。返回 (t 个数, 叶高个数)。"""
        out = np.zeros((len(t), len(spans)))
        self.edge, part = [], []
        for j, (x, (T, H)) in enumerate(zip(spans, self._profiles(skin, spans))):
            a, b = float(T.min()), float(T.max())
            q = np.linspace(a, b, 41)[1:-1]
            lo, hi = np.full(len(q), np.inf), np.full(len(q), -np.inf)
            T2, H2 = np.r_[T, T[0]], np.r_[H, H[0]]
            for i in range(len(T2) - 1):                              # 每个 t 处叶片两侧的 θ
                u0, u1 = sorted((T2[i], T2[i + 1]))
                k = (q >= u0) & (q <= u1)
                if k.any():
                    w = (q[k] - T2[i]) / (T2[i + 1] - T2[i]) if T2[i + 1] != T2[i] else np.full(k.sum(), 0.5)
                    h = H2[i] + (H2[i + 1] - H2[i]) * w
                    lo[k], hi[k] = np.minimum(lo[k], h), np.maximum(hi[k], h)
            c = (lo + hi) / 2
            zr = self.ch.at(q, np.full(len(q), x))
            m = np.r_[0, np.cumsum(np.linalg.norm(np.diff(zr, axis=0), axis=1))]
            fit = np.polynomial.Polynomial.fit(m, c, 5)
            L = m[-1]
            zz = self.ch.at(t, np.full(len(t), x))
            M = np.r_[0, np.cumsum(np.linalg.norm(np.diff(zz, axis=0), axis=1))]
            M = M - np.interp(q[0], t, M)                             # 每个 t 对应的弧长，前缘处是 0
            d = fit.deriv()
            part.append((M, L, fit, d, zz[:, 1], float(d(0.04 * L)), float(d(0.96 * L))))
            self.edge.append((a, b, float(np.min(hi - lo)), float(np.max(hi - lo))))
        # 叶片前后的流道：先顺着叶片的角度走，很快改成各个高度一起转（不然轮毂、机匣两侧越走越歪，周期面和它们的夹角会很尖），再慢慢转直
        mean = np.maximum(np.mean([q[4] for q in part], axis=0), 1e-9)
        D0, D1 = (np.mean([q[k] * np.interp(q[1] * (k - 5), q[0], q[4]) for q in part]) / mean for k in (5, 6))      # r dθ/dm 是叶片角度的正切
        for j, (M, L, fit, d, _, d0, d1) in enumerate(part):
            near, far = 0.12 * L, 0.6 * L
            up, down = np.minimum(M, 0), np.maximum(M - L, 0)
            g = np.where(M < 0, (D0 + (d0 - D0) * np.exp(up / near)) * np.exp(up / far), np.where(M > L, (D1 + (d1 - D1) * np.exp(-down / near)) * np.exp(-down / far), d(np.clip(M, 0, L))))
            th = np.r_[0, np.cumsum((g[1:] + g[:-1]) / 2 * np.diff(M))]
            k = (M >= 0) & (M <= L)
            out[:, j] = th + np.mean(fit(M[k]) - th[k]) if k.sum() > 2 else th + fit(L / 2) - np.interp(L / 2, M, th)
        return out

    def solid(self):
        """一个叶片通道的实体（CadQuery）。"""
        import cadquery as cq
        from OCP.BOPAlgo import BOPAlgo_MakerVolume
        from OCP.TopTools import TopTools_ListOfShape
        ch, skin = self.ch, self._skin()
        spans = np.linspace(0, 1, 9)
        lead = [self._profiles(skin, [x])[0][0] for x in (0.0, 0.5, 1.0)]
        a, b = min(q.min() for q in lead), max(q.max() for q in lead)
        if a < 1e-3 or b > 1 - 1e-3:
            _bad("叶片伸到进口或出口外面了。把轮毂线和机匣线往上游、下游延长，一般前后各留 0.5～1 倍弦长")
        self.cuts = self._ends(lead[0], lead[2])
        t = np.unique(np.r_[np.linspace(0, a, 22), np.linspace(a, b, 45), np.linspace(b, 1, 22), list(self.cuts.values())])
        self.t, self.spans, self.cam = t, spans, self._camber(skin, t, spans)
        tt, ss = np.meshgrid(t, spans, indexing="ij")
        zr = ch.at(tt.ravel(), ss.ravel()).reshape(*tt.shape, 2)
        for G, _, _ in skin:                                          # 叶片必须整个在两个周期面之间
            P = G[:, 1:-1].reshape(-1, 3)
            z, th = polar(P)
            q, s = ch.find(z)
            k = (s > -0.01) & (s < 1.01)
            off = np.angle(np.exp(1j * (th - self.camber(q, s)))) / (self.pitch / 2)
            if k.any() and np.abs(off[k]).max() > 0.97:
                _bad(f"{self.count} 个叶片太挤了：相邻叶片会碰到一起。减少叶片数，或者把叶片变薄、变短")
        per = _surface(xyz(zr, self.cam - self.pitch / 2), t, spans)
        room = _turn(per, 0, self.pitch)
        # 叶片实体：外皮 + 上下两个盖子。没有间隙的一端伸到流道外面，有间隙的一端停在间隙处
        ang = np.concatenate([polar(G.reshape(-1, 3))[1] for G, _, _ in skin])
        mid = float(np.angle(np.exp(1j * ang).mean()))
        width = min(2 * float(np.abs(np.angle(np.exp(1j * (ang - mid)))).max()) + 0.2, TAU * 0.98)
        x = np.linspace(max(a - 0.3 * (b - a), -0.08), min(b + 0.3 * (b - a), 1.08), 60)
        args = TopTools_ListOfShape()
        for G, v, _ in skin:
            args.Append(_surface(G, np.linspace(0, 1, len(G)) if len(G) < 4 else _param(G), v))
        for end, gap in ((0, self.root), (1, self.tip)):
            args.Append(_turn(_edge(xyz(self._lid(x, end, gap, a, b), np.zeros(len(x)))), mid - width / 2, width))
        mk = BOPAlgo_MakerVolume()
        mk.SetArguments(args)
        mk.SetIntersect(True)
        mk.Perform()
        got = [] if mk.HasErrors() else cq.Shape.cast(mk.Shape()).Solids()
        if not got:
            _bad("叶片没有合成封闭的实体。检查叶型的点有没有自己交叉、前后截面的绕向是不是一致")
        blade = max(got, key=lambda q: q.Volume())
        out = cq.Shape.cast(room).cut(blade)
        got = sorted(out.Solids(), key=lambda q: -q.Volume())
        if not got or len(got) > 1 and got[1].Volume() > 1e-6 * got[0].Volume():
            _bad(f"从通道里挖掉叶片以后得到 {len(got)} 块，应该是一块。检查叶片有没有把通道堵死、间隙有没有写错")
        self.blade = blade
        return cq.Workplane(obj=self._ring(got[0]) if self.cuts else got[0])

    def _ends(self, hub, shroud):
        """轮子到哪里为止。流道里叶片以外、不跟着转的那一段，轮毂、机匣要单独成面，不然算扭矩时会多算。返回 {"hub_out": t, "shroud_out": t, …}。
        wheel 不写：离心、向心的叶轮在半径大的那一头分开，那里接的是固定的扩压段、蜗壳；轴流不分。False：不分。
        (前, 后)：叶片前、后各留几倍子午弦长算轮子的，None 是那一头不分。"""
        A, B = (hub.min(), shroud.min()), (hub.max(), shroud.max())    # 前缘、尾缘在轮毂、机匣上的位置
        w, chord, lines = self.wheel, float(np.mean(B) - np.mean(A)), (self.ch.hub, self.ch.shroud)
        if w is None or w is True:
            r0, r1 = (np.mean([f(x)[1] for f, x in zip(lines, T)]) for T in (A, B))
            d = sum(f.slope(x) / np.linalg.norm(f.slope(x)) for f, x in zip(lines, B if r1 > r0 else A))
            w = (None, None) if max(r0, r1) < 1.1 * min(r0, r1) or abs(d[1]) < abs(d[0]) else (None, 0.02) if r1 > r0 else (0.02, None)
        elif w is False:
            w = (None, None)
        w = w if isinstance(w, (list, tuple)) else (w, w)
        if len(w) != 2 or any(x is not None and not 0 <= float(x) < 5 for x in w):
            _bad("wheel 写 (前, 后)：叶片前、后各有几倍子午弦长跟着叶片转，如 (0.1, 0.02)；写 None 是那一头整个跟着转，写 False 是全都跟着转")
        out = {}
        for end, T, g, s in (("in", A, w[0], -1), ("out", B, w[1], 1)):
            for n, x in zip(("hub", "shroud"), T):
                x = float(x + s * max(float(g), 0.01) * chord) if g is not None else -1
                if 0.02 < x < 0.98:                                   # 外面还剩一小段才分
                    out[f"{n}_{end}"] = x
        return out

    def _ring(self, solid):
        """在轮毂面、机匣面上切出一圈分界线，形状不变。"""
        import cadquery as cq
        from OCP.BRepAlgoAPI import BRepAlgoAPI_Splitter
        from OCP.BRepBuilderAPI import BRepBuilderAPI_MakeEdge
        from OCP.gp import gp_Ax2, gp_Circ, gp_Dir, gp_Pnt
        from OCP.TopTools import TopTools_ListOfShape
        a, want = TopTools_ListOfShape(), len(solid.Faces()) + len(self.cuts)
        a.Append(solid.wrapped)
        for whole, loose in ((False, 0), (False, 1e-5), (True, 1e-5), (True, 0)):      # 正好从一侧周期面到另一侧的一段弧；不行就用整个圆、放宽一点误差
            b = TopTools_ListOfShape()
            for k, t in self.cuts.items():
                s = 0.0 if k.startswith("hub") else 1.0
                (z, r), th = self.ch.at(np.array([t]), np.array([s]))[0], float(self.camber([t], [s])[0]) + math.pi      # 圆的接头放在通道背面
                c = gp_Circ(gp_Ax2(gp_Pnt(0, 0, float(z)), gp_Dir(0, 0, 1), gp_Dir(math.cos(th), math.sin(th), 0)), float(r))
                b.Append((BRepBuilderAPI_MakeEdge(c) if whole or self.count == 1 else BRepBuilderAPI_MakeEdge(c, math.pi - self.pitch / 2, math.pi + self.pitch / 2)).Edge())
            mk = BRepAlgoAPI_Splitter()
            mk.SetArguments(a)
            mk.SetTools(b)
            mk.SetFuzzyValue(loose * self.ch.length)
            mk.Build()
            got = cq.Shape.cast(mk.Shape()).Solids() if mk.IsDone() else []
            if len(got) == 1 and len(got[0].Faces()) == want and got[0].isValid():
                return got[0]
        self.cuts = {}
        self.notes.append("没能把叶轮和它外面的固定壁面分开，轮毂、机匣各是一整个面。这时算出来的扭矩会带上外面那一段")
        return solid

    def _lid(self, x, end, gap, a, b):
        """叶片这一端停在哪里：没有间隙时伸到流道外面叶高的 3.5%。"""
        if max(gap) <= 0:
            return self.ch.at(x, np.full(len(x), 1.035 if end else -0.035))
        line, other = (self.ch.shroud, self.ch.hub) if end else (self.ch.hub, self.ch.shroud)
        p, g = line(x), line.slope(x)
        n = np.c_[-g[:, 1], g[:, 0]] / np.linalg.norm(g, axis=1, keepdims=True)
        n *= np.sign(((other(x) - p) * n).sum(1))[:, None]            # 指向流道里面
        w = np.clip((x - a) / max(b - a, 1e-9), 0, 1)
        return p + n * (gap[0] + (gap[1] - gap[0]) * w)[:, None]

    def camber(self, t, s):
        """任意位置的中弧线 θ。"""
        from scipy.interpolate import RegularGridInterpolator
        return RegularGridInterpolator((self.t, self.spans), self.cam, bounds_error=False, fill_value=None)(np.c_[np.clip(t, 0, 1), np.clip(s, 0, 1)])

    def which(self, P):
        """通道表面上的一片点属于哪个面：inlet、outlet、hub、shroud、per1、per2、blade，还有轮子以外的 hub_out 这些。"""
        zr, th = polar(P)
        t, s = self.ch.find(zr)
        L, tol = self.ch.length, 0.01 * self.ch.span                  # 曲面是穿过一排点的样条，和流道线差千分之几很正常
        for name, d, gap in (("hub", np.abs(s), self.root), ("shroud", np.abs(s - 1), self.tip)):
            d = d * self.ch.span
            if d.max() < tol and (max(gap) <= 0 or np.median(d) < max(gap) / 4):      # 有间隙时，叶片的端面离它也很近
                return self.part(name, np.array([(t.min() + t.max()) / 2]))[0]
        if np.abs(t).max() * L < tol:
            return "inlet"
        if np.abs(t - 1).max() * L < tol:
            return "outlet"
        d = np.angle(np.exp(1j * (th - self.camber(t, s)))) / (self.pitch / 2) if self.count > 1 else (th - self.camber(t, s)) / math.pi
        if np.median(np.abs(np.abs(d) - 1)) < 0.02:
            return "per2" if np.median(d) > 0 else "per1"
        return "blade"

    def part(self, name, t):
        """轮毂（机匣）上 t 处属于轮子还是外面固定的那一段。"""
        out = np.full(len(t), name, object)
        for end, s in (("in", -1), ("out", 1)):
            if f"{name}_{end}" in self.cuts:
                out[s * (np.asarray(t) - self.cuts[f"{name}_{end}"]) > 0] = f"{name}_{end}"
        return out

    def lead(self):
        """叶高一半处前缘的半径、叶片角度（从子午方向量起，偏向 +θ 为正，度），以及进口截面和前缘截面的面积比。用来核对转向。"""
        j = int(np.abs(self.spans - 0.5).argmin())
        a, b = self.edge[j][:2]
        t, x = a + np.array([0.05, 0.2]) * (b - a), np.full(2, self.spans[j])
        zr, th = self.ch.at(t, x), self.camber(t, x)
        ring = lambda q: (lambda p: (p[0][1] + p[1][1]) * math.dist(p[0], p[1]))(self.ch.at(np.full(2, q), np.array([0.0, 1.0])))
        return {"r": float(zr[0, 1]), "angle": math.degrees(math.atan2(float(zr[:, 1].mean() * (th[1] - th[0])), math.dist(*zr))), "ratio": float(ring(0.0) / ring(a))}

    def data(self, unit):
        """存下来给划网格的软件用。长度是几何单位。"""
        r = lambda a: np.round(np.asarray(a, float), 9).tolist()
        x = np.linspace(0, 1, 201)
        return {"unit": unit, "count": self.count, "label": self.label, "hub": r(self.ch.hub(x)), "shroud": r(self.ch.shroud(x)), "tip": self.tip, "root": self.root, "rpm": self.rpm, "cuts": self.cuts,
                "sections": [{"span": round(float(q.s.mean()), 5), "le": int(q.le), "te": int(q.te), "points": r(q.P)} for q in self.sections]}


def _onward(ch, c, x):
    """从流道的一头（c 是 0 或 1）延长到 x：轮毂线、机匣线各走到哪一点。顺着两条线自己的方向走，流道宽度变化太大（甚至交叉）时，
    改成朝两条线的平均方向走，宽度不变。返回 None 就是顺着走。"""
    a, b, u, v = ch.hub(c), ch.shroud(c), ch.hub.slope(c) * (x - c), ch.shroud.slope(c) * (x - c)
    w = u / np.linalg.norm(u) + v / np.linalg.norm(v)
    if np.linalg.norm(w) < 0.5:
        return None
    w /= np.linalg.norm(w)
    wide = lambda d: d[0] * w[1] - d[1] * w[0]                        # 垂直于流动方向的宽度
    if 0.75 < wide(b + v - a - u) / wide(b - a) < 1.33:
        return None
    w = w * (np.linalg.norm(u) + np.linalg.norm(v)) / 2
    return a + w, b + w


def trim(hub, shroud, sections, extend=None, other=()):
    """把流道线截到叶片附近。extend：上游、下游各留几倍子午弦长；不写时用整条线，有相邻叶片排时取到中间。"""
    ch = Channel(hub, shroud)
    where = lambda P: ch.find(polar(P)[0])[0]
    ts = [where(np.asarray([tuple(map(float, x)) for x in q], float)) for q in sections]
    a, b = min(t.min() for t in ts), max(t.max() for t in ts)
    lo, hi = min(0.0, a - 0.5 * (b - a) if a < 0.02 else 0.0), max(1.0, b + 0.5 * (b - a) if b > 0.98 else 1.0)      # 线刚好到叶片边上：顺着延长一点
    if extend is not None:
        e = extend if isinstance(extend, (list, tuple)) else (extend, extend)
        lo, hi = a - float(e[0]) * (b - a), b + float(e[1]) * (b - a)
    else:
        for q in other:
            t = where(q)
            if t.max() < (a + b) / 2:
                lo = max(lo, (t.max() + a) / 2)
            elif t.min() > (a + b) / 2:
                hi = min(hi, (t.min() + b) / 2)
    if lo == 0 and hi == 1:
        return hub, shroud
    beyond = {x: _onward(ch, c, x) for c, x in ((0.0, lo), (1.0, hi)) if x < 0 or x > 1}
    out = []
    for k, f in enumerate((ch.hub, ch.shroud)):
        x = np.unique(np.clip(np.r_[lo, f.s[(f.s > lo) & (f.s < hi)], hi], lo, hi))
        p = f(x)
        for i, v in ((0, lo), (-1, hi)):
            if beyond.get(v) is not None:
                p[i] = beyond[v][k]
        if p[:, 1].min() <= 0:
            _bad("流道延长以后半径小于 0 了，请把 extend 写小一点")
        out.append([tuple(q) for q in p.tolist()])
    return out


def volume(q) -> float:
    """叶片通道的体积。CAD 内核默认的积分在这种弯曲又带孔的面上能差 1%～3%，这里让它自己加密到十万分之一。"""
    from OCP.BRepGProp import BRepGProp
    from OCP.GProp import GProp_GProps
    g = GProp_GProps()
    e = BRepGProp.VolumeProperties_s(q.wrapped, g, 1e-5, False, False)
    return g.Mass() if 0 <= e < 1e-3 and g.Mass() > 0 else q.Volume()


def _param(G):
    """各截面平均的弧长参数。"""
    d = np.linalg.norm(np.diff(G, axis=0), axis=2)
    u = np.r_[0, np.cumsum((d / d.sum(0)).mean(1))]
    return u / u[-1]


def _edge(P):
    from OCP.BRepBuilderAPI import BRepBuilderAPI_MakeEdge
    from OCP.GeomAPI import GeomAPI_Interpolate
    from OCP.gp import gp_Pnt
    from OCP.TColgp import TColgp_HArray1OfPnt
    a = TColgp_HArray1OfPnt(1, len(P))
    for i, p in enumerate(P):
        a.SetValue(i + 1, gp_Pnt(*map(float, p)))
    f = GeomAPI_Interpolate(a, False, 1e-9)
    f.Perform()
    return BRepBuilderAPI_MakeEdge(f.Curve()).Edge()
