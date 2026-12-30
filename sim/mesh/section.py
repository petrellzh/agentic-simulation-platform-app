"""把一个平面截面分成规整的四边形块。只用 numpy，曲线由调用的人给出。

截面由一圈外轮廓和若干个孔围成。按外轮廓的样子选分法：
  直角多边形        用横竖线切开；圆孔、翼型这类孔外面套一个方框，框和孔之间分一圈
  四条边的曲边形    四条边对应矩形的四条边，里面的孔同样处理（弯道、喷管、叶片通道）
  光滑的一圈        中间放一个方形的芯，外面分一圈（圆管）；里面只有一个大孔时直接分一圈（圆环）
  三条边、两条边、五六条边   从中间分开
每种分法都检查有没有翻转、太扁的块，不合格就换下一种，都不行就说明原因。
"""
from __future__ import annotations

import math

import numpy as np


class No(Exception):
    """分不了块，写明原因。"""


def trace(f, tol=1e-5):
    """曲线 f(0..1) 上的一串点：弯得急的地方点密，误差在长度的十万分之一以内。"""
    t = np.linspace(0, 1, 9)
    p = f(t)
    d = np.linalg.norm(np.diff(p, axis=0), axis=1).sum()
    for _ in range(9):
        m = (t[1:] + t[:-1]) / 2
        q = f(m)
        k = np.flatnonzero(np.linalg.norm(q - (p[1:] + p[:-1]) / 2, axis=1) > tol * d)
        if not len(k):
            break
        t, p = np.insert(t, k + 1, m[k]), np.insert(p, k + 1, q[k], axis=0)
    return p


class Curve:
    """一段曲线，从 at(0) 到 at(L)，按弧长取点。key 是它属于哪个 CAD 面或边，name 是边界名。"""

    def __init__(self, at, L, key, name=""):
        self.at, self.L, self.key, self.name = at, float(L), key, name

    @staticmethod
    def poly(p, key, name=""):
        """由密集的点给出的曲线。"""
        p = np.asarray(p, float)
        s = np.r_[0, np.cumsum(np.linalg.norm(np.diff(p, axis=0), axis=1))]
        return Curve(lambda t: np.c_[np.interp(t, s, p[:, 0]), np.interp(t, s, p[:, 1])], s[-1], key, name)

    def flip(self):
        return Curve(lambda t, f=self.at, L=self.L: f(L - np.asarray(t, float)), self.L, self.key, self.name)


class Loop:
    """首尾相接的一圈曲线，逆时针。s 是从第一段起点量起的弧长。must 是边界在这里分开的点（两侧的名字也许看不出来）。"""

    def __init__(self, curves, must=()):
        self.c, self.must = curves, [np.asarray(p, float) for p in must]
        p = np.concatenate([c.at(np.linspace(0, c.L, 65)[:-1]) for c in curves])
        q = np.roll(p, -1, 0)
        if (p[:, 0] * q[:, 1] - p[:, 1] * q[:, 0]).sum() < 0:
            self.c = [c.flip() for c in reversed(curves)]
        self.s0 = np.r_[0, np.cumsum([c.L for c in self.c])]
        self.L = float(self.s0[-1])
        self.S = np.concatenate([a + np.linspace(0, c.L, max(8, math.ceil(400 * c.L / self.L)) + 1)[:-1] for a, c in zip(self.s0, self.c)])      # 连接点都在里面
        self.P = self.at(self.S)
        q = np.roll(self.P, -1, 0)
        w = self.P[:, 0] * q[:, 1] - self.P[:, 1] * q[:, 0]
        self.area = float(w.sum() / 2)
        self.mid = ((self.P + q) * w[:, None]).sum(0) / (6 * self.area) if self.area else self.P.mean(0)
        self.lo, self.hi = self.P.min(0), self.P.max(0)
        self.D = float((self.hi - self.lo).max())
        self.corner = self._corners()

    def at(self, s):
        s = np.mod(np.atleast_1d(np.asarray(s, float)), self.L)
        k = np.clip(np.searchsorted(self.s0, s, "right") - 1, 0, len(self.c) - 1)
        out = np.empty((len(s), 2))
        for i in np.unique(k):
            m = k == i
            out[m] = self.c[i].at(np.clip(s[m] - self.s0[i], 0, self.c[i].L))
        return out

    def path(self, s, d):
        """从 s 走 d 这么长的一段曲线。"""
        return trace(lambda x: self.at(s + d * x))

    def _corners(self):
        """每个连接点：(弧长, 里面的角度)。角度接近 180° 就是光滑过渡。"""
        out = []
        for i, c in enumerate(self.c):
            b = self.c[i - 1]
            e = 1e-4
            u, v = b.at([b.L * (1 - e), b.L]), c.at([0, c.L * e])
            u, v = u[1] - u[0], v[1] - v[0]
            turn = math.degrees(math.atan2(u[0] * v[1] - u[1] * v[0], u @ v))
            p = c.at([0.0])[0]
            out.append((float(self.s0[i]), 180 - turn, b.name != c.name or any(np.linalg.norm(p - q) < 1e-6 * self.D for q in self.must)))
        return out

    def cut(self, pts):
        """在这些点上断开，并记成边界分开的地方。不在这一圈上的点不管。"""
        S = []
        for p in pts:
            s, e = self.find(p), 1e-4 * self.L
            if s not in self.s0:
                for _ in range(4):                                    # find 给的是近似位置，沿切线方向再修几次
                    u = self.at([s - e, s, s + e])
                    s = (s + 2 * e * float((p - u[1]) @ (u[2] - u[0])) / max(float((u[2] - u[0]) @ (u[2] - u[0])), 1e-300)) % self.L
            if np.linalg.norm(self.at(s)[0] - p) < 1e-5 * self.D:
                S.append(s)
        if not S:
            return self
        out, e = [], 1e-6 * self.L
        for a, c in zip(self.s0, self.c):
            t = [0.0, *uniq([s - a for s in S if e < s - a < c.L - e], e), c.L]
            out += [Curve(lambda q, f=c.at, u=u: f(u + np.asarray(q, float)), v - u, c.key, c.name) for u, v in zip(t, t[1:])] if len(t) > 2 else [c]
        return Loop(out, [*self.must, *self.at(S)])

    def find(self, p):
        """离 p 最近的弧长位置。"""
        p = np.asarray(p, float)
        d = np.linalg.norm(self.P - p, axis=1)
        h, s = float(np.diff(np.r_[self.S, self.L]).max()), self.S[int(d.argmin())]
        for _ in range(4):
            t = s + np.linspace(-h, h, 21)
            s, h = float(t[int(np.linalg.norm(self.at(t) - p, axis=1).argmin())]), h / 8
        for c in self.s0[:-1]:                                        # 就在连接点上时用连接点本身
            if abs((s - c + self.L / 2) % self.L - self.L / 2) < 1e-6 * self.L:
                return float(c)
        return s % self.L

    def has(self, p) -> bool:
        q = np.roll(self.P, -1, 0)
        up = (self.P[:, 1] > p[1]) != (q[:, 1] > p[1])
        with np.errstate(divide="ignore", invalid="ignore"):
            x = self.P[:, 0] + (p[1] - self.P[:, 1]) * (q[:, 0] - self.P[:, 0]) / (q[:, 1] - self.P[:, 1])
        return bool((up & (p[0] < x)).sum() % 2)

    def far(self, d):
        """朝 d 方向最突出的点；一整条边都一样突出时取边的中间。"""
        v = self.P @ d
        k = np.flatnonzero(v > v.max() - 1e-3 * self.D)
        s = self.S[k]
        g = np.diff(np.r_[s, s[0] + self.L])
        s = np.roll(s, -(int(g.argmax()) + 1))
        on = [c for c, a, _ in self.corner if abs(a - 180) > 20 and self.at(c)[0] @ d > v.max() - 1e-3 * self.D]
        if len(on) == 1:
            return on[0]
        return float((s[0] + ((s[-1] - s[0]) % self.L) / 2) % self.L)


def kind(a) -> int:
    """角度分成几个 90°。"""
    return int(np.clip(round(a / 90), 1, 4))


class Flat:
    """平面上的块：V 顶点，Q 四边形（逆时针），E 弯曲的边 {(a, b): 从 a 到 b 的点}，a < b。"""

    def __init__(self):
        self.V, self.Q, self.E = [], [], {}

    def v(self, p):
        self.V.append(np.asarray(p, float).ravel()[:2])
        return len(self.V) - 1

    def bend(self, a, b, pts):
        pts = np.asarray(pts, float)
        u = pts[-1] - pts[0]
        c = max(np.linalg.norm(u), 1e-300)
        w = pts - pts[0]
        if np.abs(w[:, 0] * u[1] - w[:, 1] * u[0]).max() > 1e-7 * c * c:       # 直的就不用存
            self.E[(a, b) if a < b else (b, a)] = pts if a < b else pts[::-1]

    def line(self, a, b, n=9):
        """从 a 到 b 的 n 个点。"""
        t = np.linspace(0, 1, n)
        p = self.E.get((a, b) if a < b else (b, a))
        if p is None:
            return self.V[a] * (1 - t[:, None]) + self.V[b] * t[:, None]
        p = p if a < b else p[::-1]
        s = np.r_[0, np.cumsum(np.linalg.norm(np.diff(p, axis=0), axis=1))]
        return np.c_[np.interp(t * s[-1], s, p[:, 0]), np.interp(t * s[-1], s, p[:, 1])]

    def quad(self, a, b, c, d):
        p = [self.V[i] for i in (a, b, c, d)]
        ar = sum(p[i][0] * p[(i + 1) % 4][1] - p[i][1] * p[(i + 1) % 4][0] for i in range(4))
        self.Q.append((a, b, c, d) if ar > 0 else (a, d, c, b))

    def worst(self, n=9):
        """最差的角：1 是正方，0 是压扁，负的是翻转。"""
        low, area = 1.0, 0.0
        for a, b, c, d in self.Q:
            X = patch(self.line(a, b, n), self.line(b, c, n), self.line(d, c, n), self.line(a, d, n))
            u, v = X[1:] - X[:-1], X[:, 1:] - X[:, :-1]
            for uu, vv in ((u[:, :-1], v[:-1]), (u[:, 1:], v[:-1]), (u[:, :-1], v[1:]), (u[:, 1:], v[1:])):
                j = uu[..., 0] * vv[..., 1] - uu[..., 1] * vv[..., 0]
                low = min(low, float((j / np.maximum(np.linalg.norm(uu, axis=-1) * np.linalg.norm(vv, axis=-1), 1e-300)).min()))
            area += float(((u[:, :-1, 0] * v[:-1, :, 1] - u[:, :-1, 1] * v[:-1, :, 0]) + (u[:, 1:, 0] * v[1:, :, 1] - u[:, 1:, 1] * v[1:, :, 0])).sum() / 2)
        return low, area


def patch(ab, bc, dc, ad):
    """四条边 -> 中间的点（超限插值）。结果 [沿 ab, 沿 ad]。"""
    n, m = len(ab), len(ad)
    s, t = np.linspace(0, 1, n)[:, None, None], np.linspace(0, 1, m)[None, :, None]
    return (1 - t) * ab[:, None] + t * dc[:, None] + (1 - s) * ad[None] + s * bc[None] - ((1 - s) * (1 - t) * ab[0] + s * (1 - t) * ab[-1] + (1 - s) * t * dc[0] + s * t * dc[-1])


# ---------------------------------------------------------------- 横竖线切开
class Straight:
    """外轮廓本来就是直角多边形：转一下就行。"""

    def __init__(self, ang):
        c, s = math.cos(ang), math.sin(ang)
        self.R, self.bent = np.array([[c, s], [-s, c]]), False        # 行向量 p @ R.T 得到转正以后的坐标

    def to(self, p):
        return np.atleast_2d(p) @ self.R.T

    def back(self, q):
        return np.atleast_2d(q) @ self.R


class Mapped:
    """四条曲边的区域对应到矩形 [0, W] × [0, H]。"""

    def __init__(self, sides):
        self.f, self.bent = sides, True                               # 四个函数：下、右、上、左，参数 0..1，下和上都从左到右，左和右都从下到上
        t = np.linspace(0, 1, 201)
        n = [float(np.linalg.norm(np.diff(f(t), axis=0), axis=1).sum()) for f in sides]
        self.W, self.H = (n[0] + n[2]) / 2, (n[1] + n[3]) / 2
        g = np.linspace(0, 1, 61)
        self.tab = np.array([(x * self.W, y * self.H) for x in g for y in g])
        self.pos = self.back(self.tab)

    def back(self, q):
        q = np.atleast_2d(q)
        x, y = np.clip(q[:, 0] / self.W, 0, 1), np.clip(q[:, 1] / self.H, 0, 1)
        B, R, T, L = self.f[0](x), self.f[1](y), self.f[2](x), self.f[3](y)
        c = [self.f[0](np.array([0.0])), self.f[0](np.array([1.0])), self.f[2](np.array([0.0])), self.f[2](np.array([1.0]))]
        X, Y = x[:, None], y[:, None]
        return (1 - Y) * B + Y * T + (1 - X) * L + X * R - ((1 - X) * (1 - Y) * c[0] + X * (1 - Y) * c[1] + (1 - X) * Y * c[2] + X * Y * c[3])

    def to(self, p):
        p = np.atleast_2d(p)
        out = np.empty_like(p)
        for i, a in enumerate(p):
            q = self.tab[int(np.linalg.norm(self.pos - a, axis=1).argmin())].copy()
            for _ in range(12):
                r = self.back(q)[0] - a
                e = 1e-5 * max(self.W, self.H)
                J = np.c_[(self.back(q + [e, 0])[0] - self.back(q - [e, 0])[0]) / (2 * e), (self.back(q + [0, e])[0] - self.back(q - [0, e])[0]) / (2 * e)]
                try:
                    d = np.linalg.solve(J, r)
                except np.linalg.LinAlgError:
                    break
                q = np.clip(q - d, 0, [self.W, self.H])
                if np.abs(d).max() < 1e-10 * max(self.W, self.H):
                    break
            out[i] = q
        return out


class Ring:
    """一个孔外面套的方框，框和孔之间分一圈。坐标都是转正以后的。"""

    def __init__(self, loop, frame):
        self.l, self.f = loop, frame
        self.p = frame.to(loop.P)                                     # 转正以后的轮廓点
        self.lo, self.hi = self.p.min(0), self.p.max(0)
        self.D = float((self.hi - self.lo).max())
        self.lines, self.fan = [], []


def grid(outer, holes, frame, segs, inside, two=False, limit=400):
    """外轮廓是直角多边形（在 frame 里看）。segs：横竖线要经过的线段 [(p, q)]；holes：要套方框的孔；inside(p)：这一点要不要分块；two：方柱的每个角伸出两条线。"""
    pts = frame.to(np.array([p for s in segs for p in s])) if segs else np.array([[0, 0], [frame.W, frame.H]])
    lo, hi = pts.min(0), pts.max(0)
    size = float((hi - lo).max())
    fixed = [uniq(pts[:, 0], 1e-6 * size), uniq(pts[:, 1], 1e-6 * size)]
    R = [Ring(h, frame) for h in holes]
    walls = [(np.minimum(a, b), np.maximum(a, b)) for a, b in ((frame.to(p)[0], frame.to(q)[0]) for p, q in segs)] if segs else [((0, 0), (frame.W, 0)), ((0, frame.H), (frame.W, frame.H)), ((0, 0), (0, frame.H)), ((frame.W, 0), (frame.W, frame.H))]
    walls = [(np.array(a, float), np.array(b, float)) for a, b in walls]
    for r in R:                                                       # 方框每一边离孔多远：不碰到别的东西
        r.box = np.zeros((2, 2))
        want = 0.5 * r.D
        for ax in (0, 1):
            for e, sg in ((0, -1), (1, 1)):
                at = (r.lo, r.hi)[e][ax]
                room, own = want, None
                for q in R:
                    if q is not r and q.lo[1 - ax] < r.hi[1 - ax] + 0.6 * want and q.hi[1 - ax] > r.lo[1 - ax] - 0.6 * want:
                        g = ((q.lo if sg > 0 else q.hi)[ax] - at) * sg
                        if g > 1e-9 * size:
                            room = min(room, g / 2)
                for a, b in walls:
                    if b[1 - ax] > r.lo[1 - ax] - 1e-9 * size and a[1 - ax] < r.hi[1 - ax] + 1e-9 * size:
                        g = ((a if sg > 0 else b)[ax] - at) * sg
                        if g > 1e-9 * size and g < 2.2 * room:
                            if g < 0.35 * r.D and g < 1.05 * room or g <= 0.7 * room:
                                room, own = g, (a if sg > 0 else b)[ax]
                            elif g / 2 < room:
                                room, own = g / 2, None
                r.box[e, ax] = own if own is not None else at + sg * room
    for _ in range(3):                                                # 错开排列的孔，方框的角会叠在一起：在两个孔中间分开
        for i, r in enumerate(R):
            for q in R[i + 1:]:
                if (r.box[0] < q.box[1] - 1e-9 * size).all() and (q.box[0] < r.box[1] - 1e-9 * size).all():
                    g = np.maximum(q.lo - r.hi, r.lo - q.hi)
                    ax = int(np.argmax(g))
                    if g[ax] <= 0:
                        raise No("两个孔离得太近，中间分不了块")
                    a, b = (r, q) if q.lo[ax] > r.hi[ax] else (q, r)
                    a.box[1, ax] = b.box[0, ax] = (a.hi[ax] + b.lo[ax]) / 2
    soft = [[], []]
    for r in R:
        match(r, two)
        for ax in (0, 1):
            soft[ax] += [r.box[0, ax], r.box[1, ax]]
    for r in R:
        for _, q in r.lines:
            for ax in (0, 1):
                if min(abs(q[1 - ax] - r.box[0, 1 - ax]), abs(q[1 - ax] - r.box[1, 1 - ax])) < 1e-9 * size:
                    soft[ax].append(q[ax])
    gap = min([0.12 * r.D for r in R], default=0)
    X = [snap(fixed[ax], soft[ax], gap, 1e-7 * size) for ax in (0, 1)]
    near = lambda ax, v: float(X[ax][int(np.abs(X[ax] - v).argmin())])
    for r in R:
        r.box = np.array([[near(0, r.box[e, 0]), near(1, r.box[e, 1])] for e in (0, 1)])
        if (r.box[0] >= r.lo - 1e-9 * size).any() or (r.box[1] <= r.hi + 1e-9 * size).any():
            raise No("孔和旁边的东西离得太近，放不下一圈块")
        r.lines = [(s, np.array([near(0, q[0]), near(1, q[1])])) for s, q in r.lines]
    # 尖角一侧伸出三条线的孔，框边上多出来的分点要绕孔一圈再出来，上下要对得上
    for _ in range(6):
        add = [[], []]
        for r in R:
            r.F = []
            for ax, e, w, z in r.fan:                                 # 尖角朝 ax 方向的 e 端；尾迹线落在这一边的 w 处，这是它到 z 端的半边
                b = 1 - ax
                w, far = near(b, w), r.box[z, b]
                r.F += [(y - w) / (far - w) for y in X[b] if min(w, far) + 1e-9 * size < y < max(w, far) - 1e-9 * size]
            r.F = uniq(r.F, 1e-5)
            for ax, e, w, z in r.fan:
                b = 1 - ax
                w = near(b, w)
                add[b] += [y for y in w + np.array(r.F) * (r.box[z, b] - w) if np.abs(X[b] - y).min() > 1e-6 * size]
        if not add[0] and not add[1]:
            break
        X = [uniq(np.r_[X[0], add[0]], 1e-7 * size), uniq(np.r_[X[1], add[1]], 1e-7 * size)]
        if len(X[0]) * len(X[1]) > 6 * limit:
            raise No("孔和台阶太多，分出来的块太多")
    else:
        raise No("几个带尖角的孔排在一起，分不出对得上的块")
    F, at = Flat(), {}
    if (len(X[0]) - 1) * (len(X[1]) - 1) > 6 * limit:
        raise No("孔和台阶太多，分出来的块太多")

    def node(i, j):
        if (i, j) not in at:
            at[i, j] = F.v(frame.back([X[0][i], X[1][j]])[0])
        return at[i, j]

    def side(a, b, p, q):
        if frame.bent:
            F.bend(a, b, trace(lambda t: frame.back(np.array(p) * (1 - t[:, None]) + np.array(q) * t[:, None])))
    for i in range(len(X[0]) - 1):
        for j in range(len(X[1]) - 1):
            c = np.array([(X[0][i] + X[0][i + 1]) / 2, (X[1][j] + X[1][j + 1]) / 2])
            if any((c > r.box[0]).all() and (c < r.box[1]).all() for r in R) or not inside(frame.back(c)[0]):
                continue
            q = [(i, j), (i + 1, j), (i + 1, j + 1), (i, j + 1)]
            n = [node(*a) for a in q]
            F.quad(*n)
            for k in range(4):
                a, b = q[k], q[(k + 1) % 4]
                side(n[k], n[(k + 1) % 4], (X[0][a[0]], X[1][a[1]]), (X[0][b[0]], X[1][b[1]]))
    for r in R:
        around(F, r, X, node, side, frame, inside)
    return F


def uniq(v, tol):
    v = np.sort(np.asarray(v, float))
    return v[np.r_[True, np.diff(v) > tol]] if len(v) else v


def snap(fixed, soft, gap, tol):
    """方框的边可以挪一点：离固定的线很近就并过去，互相很近就并成一条。"""
    out, k = list(fixed), sorted(soft)
    i = 0
    while i < len(k):
        j = i
        while j + 1 < len(k) and k[j + 1] - k[i] < gap:
            j += 1
        m = float(np.mean(k[i:j + 1])) if k[j] - k[i] > tol else k[i]
        d = np.abs(np.array(fixed) - m) if len(fixed) else np.array([1e300])
        if d.min() > (gap if k[j] - k[i] > tol else 0.5 * gap):
            out.append(m)
        i = j + 1
    return uniq(out, tol)


DIAG = [np.array(d, float) / math.sqrt(2) for d in ((-1, -1), (1, -1), (1, 1), (-1, 1))]      # 方框的四个角：左下、右下、右上、左上


def match(r, two=False):
    """方框的四个角各连到孔上哪一点；尖角（翼型后缘）伸出三条线：两侧和尾迹。"""
    l, f, box = r.l, r.f, r.box
    corner = [(s, 360 - a, q) for s, a, q in l.corner]                # 流体一侧的角度
    if any(kind(a) == 1 for _, a, _ in corner):
        raise No("孔上有往里凹的尖角")
    toward = lambda d: f.back(f.to(l.mid) + 1e-3 * r.D * d)[0] - f.back(f.to(l.mid))[0] if f.bent else f.back(d)[0]
    S = [l.far(toward(d) / np.linalg.norm(toward(d))) for d in DIAG]
    P = [f.to(l.at(s))[0] for s in S]
    C = [np.array([box[int(k in (1, 2)), 0], box[int(k in (2, 3)), 1]]) for k in range(4)]
    angle = lambda s: next((a for c, a, _ in corner if abs((s - c + l.L / 2) % l.L - l.L / 2) < 1e-6 * l.L), 180)
    side = [(1, 0), (0, 1), (1, 1), (0, 0)]                           # 第 k 条边在角 k 和 k+1 之间：下、右、上、左 -> (哪个方向, 哪一端)
    r.lines, r.fan, done = [], [], set()

    def fan(k, a, b, h):
        """朝第 k 条边伸出去：从孔上 a（靠角 k）、b（靠角 k+1）两点。h 是尾迹在这一边上的半宽，尖的后缘 a = b，h = 0。"""
        ax, e = side[k]
        n, up = 1 - ax, 1 if k in (1, 0) else -1                      # up：从角 k 走到角 k+1，坐标是变大还是变小
        q = lambda u, v: np.array([u, v]) if ax == 0 else np.array([v, u])
        pa, pb = f.to(l.at(a))[0], f.to(l.at(b))[0]
        d = tip(l, a, f) if h == 0 else q(1.0 if e else -1.0, 0.0)
        go = (box[e, ax] - pa[ax]) / d[ax] if d[ax] * (1 if e else -1) > 1e-6 else 0
        m, width = (pa[n] + pb[n]) / 2, box[1, n] - box[0, n]
        w = float(np.clip(m + go * d[n], box[0, n] + 0.25 * width, box[1, n] - 0.25 * width)) if h == 0 else m
        z0, z1 = (0, 1) if up > 0 else (1, 0)
        r.lines.extend([(a, q(pa[ax], box[z0, n])), (a, q(box[e, ax], w - up * h))] + ([(b, q(box[e, ax], w + up * h))] if h else []) + [(b, q(pb[ax], box[z1, n]))])
        r.fan += [(ax, e, w - up * h, z0), (ax, e, w + up * h, z1)]
        done.update((k, (k + 1) % 4))
    for k in range(4):
        n = (k + 1) % 4
        gap = float(np.linalg.norm(P[k] - P[n]))
        if k not in done and n not in done and gap < 0.1 * r.D and min(angle(S[k]), angle(S[n])) > 225:
            if gap < 1e-6 * r.D:
                fan(k, S[k], S[k], 0)
            else:                                                     # 平的后缘：两个角各两条线，中间是一条尾迹
                b = 1 - side[k][0]
                fan(k, S[k], S[n], 0.5 * abs(P[k][b] - P[n][b]) + 0.065 * r.D)
    for k in range(4):                                                # 斜着放的翼型：尖角只对着方框的一个角，朝更顺的那一边伸出去
        if k not in done and angle(S[k]) > 315:
            d = tip(l, S[k], f)
            out = lambda j: d[side[j][0]] * (1 if side[j][1] else -1)
            j = max((x for x in (k, (k + 3) % 4) if not {x, (x + 1) % 4} & done), key=out, default=None)
            if j is None:
                raise No("孔上的尖角太多，分不了块")
            fan(j, S[k], S[k], 0)
    if two:                                                           # 90° 上下的角伸出两条线，各垂直于方框的一边
        turn = [k for k in range(4) if k not in done and 225 < angle(S[k]) < 315]
        c, even = (box[0] + box[1]) / 2, len(turn) == 4 and len({round(s, 9) for s in S}) == 4
        a = [min(float(np.mean([abs(p[i] - c[i]) for p in P])), 0.4 * (box[1, i] - box[0, i])) for i in (0, 1)]
        for k in turn:
            sx, sy = (1 if k in (1, 2) else -1), (1 if k in (2, 3) else -1)
            u, v = (c[0] + sx * a[0], c[1] + sy * a[1]) if even else P[k]
            x, y = np.array([u, C[k][1]]), np.array([C[k][0], v])
            r.lines += [(S[k], q) for q in ((x, y) if k in (1, 3) else (y, x))]
        done.update(turn)
    r.lines += [(S[k], C[k]) for k in range(4) if k not in done]
    where = lambda q: perimeter(box, q)
    r.lines.sort(key=lambda x: where(x[1]))
    # 沿孔走一圈的顺序要和沿方框走一圈一致
    s = np.array([x[0] for x in r.lines])
    g = np.mod(np.diff(np.r_[s, s[0]]), l.L)
    g[g > l.L * (1 - 1e-7)] = 0
    if abs(g.sum() - l.L) > 1e-6 * l.L:
        raise No("孔的形状太扭，方框套不上")
    for c, a, change in corner:                                       # 剩下的尖角、边界分界点：连到方框边上
        if (kind(a) == 2 and not change) or np.min(np.abs((s - c + l.L / 2) % l.L - l.L / 2)) < 1e-6 * l.L:
            continue
        i = next(i for i in range(len(s)) if (c - s[i]) % l.L < g[i])
        a0, a1 = where(r.lines[i][1]), where(r.lines[(i + 1) % len(s)][1])
        a1 += 4 if a1 <= a0 else 0
        r.lines.append((c, unwrap(box, a0 + (a1 - a0) * ((c - s[i]) % l.L) / g[i])))
    r.lines.sort(key=lambda x: where(x[1]))


def tip(l, s, f):
    """尖角朝外指的方向（转正以后的坐标）。"""
    e = 2e-3 * l.L
    a, b, c = f.to(l.at([s - e, s, s + e]))
    u, v = b - a, b - c
    d = u / np.linalg.norm(u) + v / np.linalg.norm(v)
    return d / max(np.linalg.norm(d), 1e-300)


def perimeter(box, q) -> float:
    """方框边上一点的位置：左下角 0，右下角 1，右上角 2，左上角 3，逆时针。"""
    (x0, y0), (x1, y1) = box
    w, h = x1 - x0, y1 - y0
    d = [abs(q[1] - y0) / h, abs(q[0] - x1) / w, abs(q[1] - y1) / h, abs(q[0] - x0) / w]
    k = int(np.argmin(d))
    t = [(q[0] - x0) / w, (q[1] - y0) / h, (x1 - q[0]) / w, (y1 - q[1]) / h][k]
    return (k + float(np.clip(t, 0, 1))) % 4


def unwrap(box, u):
    (x0, y0), (x1, y1) = box
    k, t = int(u % 4), (u % 4) % 1
    return np.array([[x0 + t * (x1 - x0), y0], [x1, y0 + t * (y1 - y0)], [x1 - t * (x1 - x0), y1], [x0, y1 - t * (y1 - y0)]][k])


def around(F, r, X, node, side, frame, inside):
    """方框和孔之间的一圈块；孔里面也要分块时（矮圆柱的上面），接着分里面。"""
    box, l = r.box, r.l
    ii = [int(np.abs(X[0] - box[e, 0]).argmin()) for e in (0, 1)]
    jj = [int(np.abs(X[1] - box[e, 1]).argmin()) for e in (0, 1)]
    ring = [(i, jj[0]) for i in range(ii[0], ii[1])] + [(ii[1], j) for j in range(jj[0], jj[1])] + [(i, jj[1]) for i in range(ii[1], ii[0], -1)] + [(ii[0], j) for j in range(jj[1], jj[0], -1)]
    U = np.array([perimeter(box, (X[0][i], X[1][j])) for i, j in ring])
    L = [(s, perimeter(box, q)) for s, q in r.lines]
    n, sub = len(L), [0.0, *r.F, 1.0]
    hole = {}

    def on(s):
        k = round((s % l.L) / l.L * 1e9) % 10**9
        if k not in hole:
            hole[k] = F.v(l.at(s)[0])
        return hole[k]

    def radial(s, k):
        """从孔上 s 到方框上第 k 个点的一条线，按 sub 分段。"""
        a, b = on(s), node(*ring[k])
        key = (a, b)
        if key not in rad:
            rad[key] = [a] + [F.v(F.V[a] * (1 - t) + F.V[b] * t) for t in sub[1:-1]] + [b]
        return rad[key]
    rad, inner = {}, []
    for i in range(n):
        (s0, u0), (s1, u1) = L[i], L[(i + 1) % n]
        if u1 <= u0 + 1e-9:
            u1 += 4
        w = np.where(U < u0 - 1e-9, U + 4, U)
        k = [int(q) for q in np.argsort(w) if u0 - 1e-9 <= w[q] <= u1 + 1e-9]
        if abs(u1 - u0 - 4) < 1e-9 or abs(w[k[0]] - u0) > 1e-6 or abs((w[k[-1]] if w[k[-1]] > u0 + 1e-9 else w[k[-1]] + 4) - u1) > 1e-6:
            nxt = int(np.argmin(np.abs((U - u1 + 2) % 4 - 2)))
            if abs((U[nxt] - u1 + 2) % 4 - 2) < 1e-6 and nxt not in k:
                k.append(nxt)
        ds = (s1 - s0) % l.L
        if ds < 1e-7 * l.L or ds > l.L * (1 - 1e-7):                  # 同一个尖角伸出的两条线之间
            fan_cell(F, r, X, ring, k, radial(s0, k[0]), radial(s0, k[-1]), node, side, sub, box)
            continue
        t = np.array([w[q] if w[q] >= u0 - 1e-9 else w[q] + 4 for q in k])
        t = (t - t[0]) / ((u1 - u0) if len(k) > 1 else 1)
        t[-1] = 1.0
        col = [radial(s0 + ds * a if a < 1 else s1, q) for a, q in zip(t, k)]
        for a, b, q in zip(col, col[1:], range(len(k) - 1)):
            for m in range(len(sub) - 1):
                F.quad(a[m], b[m], b[m + 1], a[m + 1])
            F.bend(a[0], b[0], l.path(s0 + ds * t[q], ds * (t[q + 1] - t[q])))
            p, z = ring[k[q]], ring[k[q + 1]]
            side(a[-1], b[-1], (X[0][p[0]], X[1][p[1]]), (X[0][z[0]], X[1][z[1]]))
            inner.append((ring[k[q]], a[0], b[0]))
    if inside(l.mid):
        if r.fan or len(sub) > 2:
            raise No("带尖角的柱体只占一部分高度，分不了块")
        core(F, r, X, ring, inner, ii, jj, l)


def fan_cell(F, r, X, ring, k, A, B, node, side, sub, box):
    """尖角旁边的一格：A 是朝上（下）的线，B 是尾迹线，或者反过来；方框在这一格里拐一个角。"""
    P = [np.array([X[0][ring[q][0]], X[1][ring[q][1]]]) for q in k]
    turn = next((i for i in range(1, len(k) - 1) if (abs(P[i] - box[0]) < 1e-9 * r.D).sum() + (abs(P[i] - box[1]) < 1e-9 * r.D).sum() == 2), None)
    if turn is None:
        raise No("尖角旁边的块拐不过来")
    one, two = [node(*ring[q]) for q in k[:turn + 1]], [node(*ring[q]) for q in k[turn:]]      # A 的末端 → 拐角 → B 的末端
    # 对边：A 对着 two（从拐角到 B 末端反过来），B 对着 one
    na, nb = len(two), len(one)
    f1 = [np.linalg.norm(p - P[0]) / np.linalg.norm(P[turn] - P[0]) for p in P[:turn + 1]]
    f2 = [np.linalg.norm(p - P[-1]) / np.linalg.norm(P[turn] - P[-1]) for p in P[turn:]][::-1]
    a = refill(F, A, f2, sub, na)                                     # 沿 A：从尖角到方框，分点和 two 一样多
    b = refill(F, B, f1, sub, nb)
    two = two[::-1]
    G = [[None] * nb for _ in range(na)]
    for i in range(na):
        for j in range(nb):
            G[i][j] = a[i] if j == 0 else b[j] if i == 0 else one[j] if i == na - 1 else two[i] if j == nb - 1 else None
    if G[0][0] != a[0]:
        raise No("尖角旁边的块对不上")
    for i in range(1, na - 1):
        for j in range(1, nb - 1):
            u, v = f2[i], f1[j]
            p = lambda x: F.V[x]
            G[i][j] = F.v((1 - u) * p(b[j]) + u * p(one[j]) + (1 - v) * p(a[i]) + v * p(two[i]) - ((1 - u) * (1 - v) * p(a[0]) + u * (1 - v) * p(a[-1]) + (1 - u) * v * p(b[-1]) + u * v * p(one[-1])))
    for i in range(na - 1):
        for j in range(nb - 1):
            F.quad(G[i][j], G[i][j + 1], G[i + 1][j + 1], G[i + 1][j])
    for q in range(len(k) - 1):
        n0, n1 = node(*ring[k[q]]), node(*ring[k[q + 1]])
        side(n0, n1, tuple(P[q]), tuple(P[q + 1]))


def refill(F, line, f, sub, n):
    """把一条线的分点换成 f 给的位置（尾迹线两侧共用，第一次用到时建点）。"""
    if len(line) == n:
        return line
    if len(line) != 2:
        raise No("尖角旁边的块两侧分点数不一样")
    a, b = line
    line[1:1] = [F.v(F.V[a] * (1 - t) + F.V[b] * t) for t in f[1:-1]]
    return line


def core(F, r, X, ring, inner, ii, jj, l):
    """孔里面：方形的芯加一圈，横竖的分点和方框一样多。"""
    c = l.mid
    at = {q: a for q, a, _ in inner}
    n, m = ii[1] - ii[0], jj[1] - jj[0]
    K = {}
    P = {q: c + 0.55 * (F.V[a] - c) for q, a in at.items()}
    for a in range(n + 1):
        for b in range(m + 1):
            q = (ii[0] + a, jj[0] + b)
            if q in P:
                K[q] = F.v(P[q])
            else:
                u, v = a / n, b / m
                e = lambda i, j: P[(ii[0] + i, jj[0] + j)]
                K[q] = F.v((1 - v) * e(a, 0) + v * e(a, m) + (1 - u) * e(0, b) + u * e(n, b) - ((1 - u) * (1 - v) * e(0, 0) + u * (1 - v) * e(n, 0) + (1 - u) * v * e(0, m) + u * v * e(n, m)))
    for a in range(n):
        for b in range(m):
            q = (ii[0] + a, jj[0] + b)
            F.quad(K[q], K[q[0] + 1, q[1]], K[q[0] + 1, q[1] + 1], K[q[0], q[1] + 1])
    for i, q in enumerate(ring):
        z = ring[(i + 1) % len(ring)]
        F.quad(K[q], K[z], at[z], at[q])


# ---------------------------------------------------------------- 其他分法
def shell(outer, core_loop, holes, inside, shrink=0.62):
    """光滑的外轮廓：里面放一个四边形的芯（芯里可以有孔），芯和外轮廓之间分一圈。"""
    c = outer.mid
    must = [s for s, a, q in outer.corner if q or kind(a) != 2]
    base = math.atan2(*(outer.at(must[0])[0] - c)[::-1]) if must else math.pi / 4
    S = []
    for k in range(4):
        a = base + k * math.pi / 2
        s = ray(outer, c, a)
        n = min(must, key=lambda m: abs((m - s + outer.L / 2) % outer.L - outer.L / 2), default=None)
        S.append(n if n is not None and abs((n - s + outer.L / 2) % outer.L - outer.L / 2) < 0.1 * outer.L else s)
    if len({round(s / outer.L, 6) for s in S}) < 4:
        raise No("外轮廓上的分界点太密，分不了块")
    if holes:
        lo, hi = np.min([h.lo - 0.55 * h.D for h in holes], 0), np.max([h.hi + 0.55 * h.D for h in holes], 0)
        K = [np.array(p) for p in ((hi[0], hi[1]), (lo[0], hi[1]), (lo[0], lo[1]), (hi[0], lo[1]))]
        S = [ray(outer, c, math.atan2(*(k - c)[::-1])) for k in K]
        for k, s in zip(K, S):
            if np.linalg.norm(k - c) > 0.86 * np.linalg.norm(outer.at(s)[0] - c):
                raise No("孔离外圈太近，中间放不下")
        sides = [(K[0], K[1]), (K[1], K[2]), (K[2], K[3]), (K[3], K[0])]
        F = grid(None, holes, Straight(0.0), sides, inside)
        rim = [list(sides[i]) for i in range(4)]
    else:
        K = [c + shrink * (outer.at(s)[0] - c) for s in S]
        rim = []
        for i in range(4):
            a, b = K[i], K[(i + 1) % 4]
            t = np.linspace(0, 1, 33)[:, None]
            q = c + shrink * (outer.at(S[i] + ((S[(i + 1) % 4] - S[i]) % outer.L) * t[:, 0]) - c)
            rim.append(0.65 * (a * (1 - t) + b * t) + 0.35 * q)       # 芯的四条边略微鼓起来，角上不会太尖
        g = lambda p: (lambda x: np.c_[np.interp(x, np.linspace(0, 1, 33), p[:, 0]), np.interp(x, np.linspace(0, 1, 33), p[:, 1])])
        need = [[], []]
        for m in must:
            i = next((i for i in range(4) if (m - S[i]) % outer.L < (S[(i + 1) % 4] - S[i]) % outer.L), 0)
            f = ((m - S[i]) % outer.L) / ((S[(i + 1) % 4] - S[i]) % outer.L)
            if 1e-6 < f < 1 - 1e-6:
                need[i % 2].append(f if i in (0, 1) else 1 - f)
        fr = Mapped([g(rim[0]), g(rim[1]), g(rim[2][::-1]), g(rim[3][::-1])])
        x = [np.r_[0, uniq(need[0], 1e-3), 1] * fr.W, np.r_[0, uniq(need[1], 1e-3), 1] * fr.H]
        F, at = Flat(), {}
        for i in range(len(x[0])):
            for j in range(len(x[1])):
                at[i, j] = F.v(fr.back([x[0][i], x[1][j]])[0])
        for i in range(len(x[0]) - 1):
            for j in range(len(x[1]) - 1):
                F.quad(at[i, j], at[i + 1, j], at[i + 1, j + 1], at[i, j + 1])
        t = np.linspace(0, 1, 33)[:, None]
        for (i, j), a in at.items():
            for d in ((1, 0), (0, 1)):
                b = at.get((i + d[0], j + d[1]))
                if b is not None:
                    p, q = np.array([x[0][i], x[1][j]]), np.array([x[0][i + d[0]], x[1][j + d[1]]])
                    F.bend(a, b, fr.back(p * (1 - t) + q * t))
    # 芯的边上每个点连到外轮廓
    cnt = {}
    for a, b, d, e in F.Q:
        for k in ((a, b), (b, d), (d, e), (e, a)):
            cnt[tuple(sorted(k))] = cnt.get(tuple(sorted(k)), 0) + 1
    free = [k for k, n in cnt.items() if n == 1]
    corner = [min(range(len(F.V)), key=lambda v: np.linalg.norm(F.V[v] - k)) for k in K]
    nb = {}
    for a, b in free:
        nb.setdefault(a, []).append(b)
        nb.setdefault(b, []).append(a)
    out = {}
    for i in range(4):
        a, b = corner[i], corner[(i + 1) % 4]
        best = None
        for first in nb[a]:
            path, prev = [a, first], a
            while path[-1] not in corner:
                path, prev = path + [next(q for q in nb[path[-1]] if q != prev)], path[-1]
            if path[-1] == b:
                best = path
        if best is None:
            raise No("芯的边对不上外圈")
        d = np.r_[0, np.cumsum([np.linalg.norm(np.diff(F.line(p, q), axis=0), axis=1).sum() for p, q in zip(best, best[1:])])]
        ds = (S[(i + 1) % 4] - S[i]) % outer.L
        for p, q, u, v in zip(best, best[1:], d / d[-1], d[1:] / d[-1]):
            for z, w in ((p, u), (q, v)):
                if z not in out:
                    out[z] = F.v(outer.at(S[i] + ds * w)[0])
            F.quad(p, q, out[q], out[p])
            F.bend(out[p], out[q], outer.path(S[i] + ds * u, ds * (v - u)))
    return F


def nested(outer, loops, inside):
    """几个光滑的圈一个套一个（变径的圆管）：最里面放一个方芯，往外一圈一圈接。"""
    L = sorted([*loops, outer], key=lambda l: l.area)
    c = L[0].mid
    if any(s for l in L for s, a, q in l.corner if q or kind(a) != 2):
        raise No("里外几圈上有尖角，分不了块")
    if any(not all(b.has(p) for p in a.P[::40]) for a, b in zip(L, L[1:])):
        raise No("里外几圈没有一个套一个")
    A = [math.pi / 4 + k * math.pi / 2 for k in range(4)]
    if inside(c):
        F = shell(L[0], None, [], inside)
        rim = [min(range(len(F.V)), key=lambda v: np.linalg.norm(F.V[v] - L[0].at(ray(L[0], c, a))[0])) for a in A]
    else:
        F = Flat()
        rim = [F.v(L[0].at(ray(L[0], c, a))[0]) for a in A]
    for i, (l, m) in enumerate(zip(L, L[1:])):
        S = [ray(m, c, a) for a in A]
        out = [F.v(m.at(s)[0]) for s in S]
        for k in range(4):
            n = (k + 1) % 4
            F.quad(rim[k], rim[n], out[n], out[k])
            F.bend(out[k], out[n], m.path(S[k], (S[n] - S[k]) % m.L))
            if i == 0 and not inside(c):
                s = ray(l, c, A[k])
                F.bend(rim[k], rim[n], l.path(s, (ray(l, c, A[n]) - s) % l.L))
        rim = out
    F.Q = [q for q in F.Q if inside(F.V[q[0]] * 0.25 + F.V[q[1]] * 0.25 + F.V[q[2]] * 0.25 + F.V[q[3]] * 0.25)]
    return F


def ray(l, c, a):
    """从 c 朝角度 a 射出去，和一圈曲线的交点。"""
    d = np.array([math.cos(a), math.sin(a)])
    q = l.P - c
    x, y = q @ d, q @ np.array([-d[1], d[0]])
    k = np.flatnonzero((x > 0) & (np.sign(y) != np.sign(np.roll(y, -1))) | (np.abs(y) < 1e-12) & (x > 0))
    if not len(k):
        return l.find(c + d * l.D)
    k = int(k[np.argmin(x[k])])
    lo, hi = l.S[k], np.r_[l.S, l.L][k + 1]
    f = lambda s: float((l.at(s)[0] - c) @ np.array([-d[1], d[0]]))
    a0 = f(lo)
    for _ in range(50):
        m = (lo + hi) / 2
        if (f(m) > 0) == (a0 > 0):
            lo = m
        else:
            hi = m
    s = (lo + hi) / 2 % l.L
    return next((float(x) for x in l.s0[:-1] if abs((s - x + l.L / 2) % l.L - l.L / 2) < 1e-6 * l.L), s)


def annulus(outer, hole):
    """外圈和一个孔之间直接分一圈。"""
    c = hole.mid
    ang = lambda l, s: math.atan2(*(l.at(s)[0] - c)[::-1]) % (2 * math.pi)
    need = [(ang(l, s), l, s) for l in (outer, hole) for s, a, q in l.corner if q or kind(a) != 2 or kind(360 - a) != 2]
    A = []
    for a, l, s in sorted(need, key=lambda x: x[0]):
        z = next((x for x in A if abs((x[0] - a + math.pi) % (2 * math.pi) - math.pi) < 0.2 and l not in x[1]), None)
        if z:
            z[1][l] = s
        else:
            A.append([a, {l: s}])
    if not A:
        A = [[math.pi / 4 + k * math.pi / 2, {}] for k in range(4)]
    while True:                                                       # 太宽的一格从中间分开
        A.sort(key=lambda x: x[0])
        g = np.diff(np.r_[[x[0] for x in A], A[0][0] + 2 * math.pi])
        k = int(np.argmax(g))
        if g[k] <= math.radians(100) and len(A) >= 3:
            break
        A.append([(A[k][0] + g[k] / 2) % (2 * math.pi), {}])
    F, V = Flat(), []
    for a, z in A:
        V.append([(l, z.get(l, None) if l in z else ray(l, c, a)) for l in (hole, outer)])
    I = [[F.v(l.at(s)[0]) for l, s in q] for q in V]
    for i in range(len(A)):
        j = (i + 1) % len(A)
        F.quad(I[i][0], I[j][0], I[j][1], I[i][1])
        for k, l in enumerate((hole, outer)):
            s0, ds = V[i][k][1], (V[j][k][1] - V[i][k][1]) % l.L
            F.bend(I[i][k], I[j][k], l.path(s0, ds))
    return F


def sides(outer, ends):
    """按角把一圈分成几条边：[(起点弧长, 长度, 中间的分界点)]。"""
    out = []
    for i, s in enumerate(ends):
        d = (ends[(i + 1) % len(ends)] - s) % outer.L or outer.L
        out.append((s, d, [((c - s) % outer.L) / d for c, a, q in outer.corner if (q or abs(a - 180) > 20) and 1e-9 < (c - s) % outer.L < d - 1e-9 * outer.L]))
    return out


def four(outer, ends, holes, inside):
    """四条边的曲边形。相对的两条边上的分界点成对连起来。"""
    e = sides(outer, ends)
    every = [sorted(((c - s) % outer.L) / d for c, _, _ in outer.corner if 1e-9 < (c - s) % outer.L < d - 1e-9 * outer.L) for s, d, _ in e]      # 连同光滑的连接点（直段接弯段）
    close = lambda a, b: len(a) == len(b) and all(abs(x - y) < 0.3 for x, y in zip(a, b))

    def pair(i, k):
        a, b = every[i], sorted(1 - x for x in every[k])
        if close(a, b) and len(a) <= 8:
            return a, b
        a, b = sorted(e[i][2]), sorted(1 - x for x in e[k][2])
        return (a, b) if close(a, b) else (sorted({*a, *b}), sorted({*a, *b}))
    B, T = pair(0, 2)
    R, L = pair(1, 3)
    mean = lambda a, b: np.r_[0, [(x + y) / 2 for x, y in zip(a, b)], 1]

    def f(i, back, own, common):
        s, d, _ = e[i]
        return lambda t: outer.at(s + d * (lambda q: 1 - q if back else q)(np.interp(t, common, np.r_[0, own, 1])))
    x, y = mean(B, T), mean(L, R)
    fr = Mapped([f(0, False, B, x), f(1, False, R, y), f(2, True, T, x), f(3, True, L, y)])
    P = [fr.back([[a * fr.W, 0], [a * fr.W, fr.H]]) for a in x] + [fr.back([[0, b * fr.H], [fr.W, b * fr.H]]) for b in y]
    segs = [(p[0], p[1]) for p in P]
    if holes:
        return grid(outer, holes, _Lines(fr, x * fr.W, y * fr.H), segs, inside)
    F, at = Flat(), {}
    for i, a in enumerate(x):
        for j, b in enumerate(y):
            at[i, j] = F.v(fr.back([a * fr.W, b * fr.H])[0])
    for i in range(len(x)):
        for j in range(len(y)):
            for d in ((1, 0), (0, 1)):
                if (i + d[0], j + d[1]) in at:
                    p, q = np.array([x[i] * fr.W, y[j] * fr.H]), np.array([x[i + d[0]] * fr.W, y[j + d[1]] * fr.H])
                    F.bend(at[i, j], at[i + d[0], j + d[1]], trace(lambda t: fr.back(p * (1 - t[:, None]) + q * t[:, None])))
            if i < len(x) - 1 and j < len(y) - 1:
                F.quad(at[i, j], at[i + 1, j], at[i + 1, j + 1], at[i, j + 1])
    return F


class _Lines:
    """曲边形里的横竖线：把 Mapped 包一层，端点直接用矩形里的坐标。"""

    def __init__(self, m, x, y):
        self.m, self.bent, self.W, self.H, self.to, self.back = m, True, m.W, m.H, m.to, m.back


def middle(outer, ends):
    """三条边、五条边……：每条边取中点，连到中心。"""
    e = sides(outer, ends)
    if any(x[2] for x in e):
        raise No("边上还有分界点")
    F = Flat()
    c = F.v(outer.at(ends).mean(0) * 0.5 + outer.mid * 0.5)
    V, M = [F.v(outer.at(s)[0]) for s in ends], [F.v(outer.at(s + d / 2)[0]) for s, d, _ in e]
    n = len(ends)
    for i in range(n):
        F.quad(V[i], M[i], c, M[i - 1])
        s, d, _ = e[i]
        F.bend(V[i], M[i], outer.path(s, d / 2))
        F.bend(M[i], V[(i + 1) % n], outer.path(s + d / 2, d / 2))
    return F


def half(outer, ends):
    """两条边（半圆）：贴着直边放半个芯，外面三块。"""
    e = sides(outer, ends)
    if any(x[2] for x in e):
        raise No("边上还有分界点")
    st = [np.linalg.norm(outer.at(s + d)[0] - outer.at(s)[0]) / d for s, d, _ in e]
    k = int(np.argmax(st))
    (s, d, _), (t, h, _) = e[k], e[1 - k]                             # s：较直的一条，t：较弯的一条
    F = Flat()
    at = lambda q: F.v(outer.at(q)[0])
    A, B, a, b, p, q = at(s), at(s + d), at(s + 0.27 * d), at(s + 0.73 * d), at(t + 0.29 * h), at(t + 0.71 * h)
    m = (F.V[a] + F.V[b]) / 2
    u, v = F.v(m + 0.62 * (F.V[p] - m)), F.v(m + 0.62 * (F.V[q] - m))
    for x in ((a, b, u, v), (b, B, p, u), (u, p, q, v), (A, a, v, q)):
        F.quad(*x)
    for x, y, s0, l in ((A, a, s, 0.27 * d), (a, b, s + 0.27 * d, 0.46 * d), (b, B, s + 0.73 * d, 0.27 * d), (B, p, t, 0.29 * h), (p, q, t + 0.29 * h, 0.42 * h), (q, A, t + 0.71 * h, 0.29 * h)):
        F.bend(x, y, outer.path(s0, l))
    return F


def aligned(curves, tol=0.4):
    """所有线段是不是都平行于两个互相垂直的方向。返回转角或 None。"""
    a, w = [], []
    for c in curves:
        p = c.at(np.linspace(0, c.L, 9))
        d = p[-1] - p[0]
        n = np.linalg.norm(d)
        if n < 1e-9 * c.L or np.abs(np.cross(np.c_[p - p[0], np.zeros(9)], np.r_[d / n, 0])[:, 2]).max() > 1e-4 * n:
            return None
        a.append(math.atan2(d[1], d[0]))
        w.append(n)
    t = math.atan2(sum(k * math.sin(4 * x) for x, k in zip(a, w)), sum(k * math.cos(4 * x) for x, k in zip(a, w))) / 4
    off = max(abs((x - t + math.pi / 4) % (math.pi / 2) - math.pi / 4) for x in a)
    return t if math.degrees(off) < tol else None


def split(outer, holes, inner=(), inside=None, low=0.12, good=0.5) -> tuple:
    """分块。outer、holes 是 Loop；inner 是截面里面还要对齐的线（叠层时别的层的轮廓），直线段或整圈的 Loop。
    返回 (Flat, 说明)。inside(p) 判断一点要不要分块，默认是外圈以内、孔以外。"""
    inside = inside or (lambda p: outer.has(p) and not any(h.has(p) for h in holes))
    extra, rings = [x for x in inner if isinstance(x, Curve)], [x for x in inner if isinstance(x, Loop)]
    why, best = [], None
    ends = [s for s, a, _ in outer.corner if kind(a) != 2]
    ones = [s for s, a, _ in outer.corner if kind(a) == 1]
    tilt = aligned([*outer.c, *extra])
    ways = []
    if tilt is not None:
        fr = Straight(tilt)
        box, rnd = [], []
        for h in [*holes, *rings]:
            q = aligned([*outer.c, *extra, *h.c])
            (box if q is not None and abs((q - tilt + math.pi / 4) % (math.pi / 2) - math.pi / 4) < 0.01 else rnd).append(h)
        lines = [*outer.c, *extra, *(c for h in box for c in h.c)]
        segs = [tuple(c.at([0, c.L])) for c in lines]
        way = "横竖线切开" + (f"，{len(rnd)} 个孔外面各套一圈" if rnd else "")
        ways += [(way, lambda: grid(outer, rnd, fr, segs, inside, two=True))] + ([(way, lambda: grid(outer, rnd, fr, segs, inside))] if any(225 < 360 - a < 315 for h in rnd for _, a, _ in h.corner) else [])
    if rings and not extra and not ends:
        ways.append(("中间一个方芯，外面一圈套一圈", lambda: nested(outer, [*holes, *rings], inside)))
    if not extra and not rings:
        if len(ends) == len(ones) == 4 and tilt is None:
            ways.append(("四条边对应成一个矩形" + (f"，{len(holes)} 个孔外面各套一圈" if holes else ""), lambda: four(outer, ones, holes, inside)))
        if not ends:
            if len(holes) == 1 and math.sqrt(holes[0].area / outer.area) > 0.3:
                ways.append(("圆环分一圈", lambda: annulus(outer, holes[0])))
            ways.append(("中间一个方芯，外面一圈", lambda: shell(outer, None, holes, inside)))
            if len(holes) == 1:
                ways.append(("圆环分一圈", lambda: annulus(outer, holes[0])))
        if len(holes) == 1 and ends:
            ways.append(("孔和外圈之间分一圈", lambda: annulus(outer, holes[0])))
        if not holes and len(ends) == len(ones):
            if len(ones) == 2:
                ways.append(("半个芯，外面三块", lambda: half(outer, ones)))
            elif len(ones) in (3, 5, 6):
                ways.append((f"从中心分成 {len(ones)} 块", lambda: middle(outer, ones)))
    area = None
    if not extra and not rings:
        area = outer.area - sum(h.area for h in holes)
    for text, f in ways:
        try:
            F = f()
        except No as e:
            why.append(str(e))
            continue
        if not F.Q:
            why.append("没有分出块")
            continue
        q, a = F.worst()
        if area and abs(a / area - 1) > 0.02:
            why.append("分出来的块没有填满截面")
            continue
        if q >= good:
            return F, text
        if best is None or q > best[0]:
            best = (q, F, text)
    if best and best[0] >= low:
        return best[1], best[2]
    raise No(why[0] if why and not best else "分出来的块太歪" if best else "截面的形状不规则，没有合适的分法")
