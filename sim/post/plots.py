"""XY 曲线、直方图、积分报表、沿程平均、频谱（Fluent 里 Plots 和 Reports 那一类功能）。

所有函数都先“取样”：在一条线、一条弧、几个面、一个切面、一个等值面或者整个体积上拿到 位置、权重、值，再画曲线或者做积分。
取样的位置 at 可以写成：
  "wall" 或 ["wall", "inlet"]                                     几何里起过名字的面
  {"line": [[0,0,0],[100,0,0]], "n": 200}                         直线；多给几个点就是折线
  {"arc": {"center": [0,0,0], "radius": 10, "axis": "z", "from": 0, "to": 360}}      圆弧，角度从 +x 起逆时针
  {"slice": {"axis": "x", "at": 50}} 或 {"slice": {"origin": [..], "normal": [..]}}      平面切面
  {"iso": {"field": "T", "value": 60}}                            等值面
  None                                                            整个体积
坐标和长度用几何单位，积分结果用国际单位。
"""
from __future__ import annotations

import math

import numpy as np

from ..config import SimError

AX = "xyz"


def vec(a, what="方向") -> np.ndarray:
    """"x"、"-z" 或矢量 -> 单位矢量。"""
    if isinstance(a, str):
        s = a.strip().lower()
        if s.lstrip("+-") not in AX or not s.lstrip("+-"):
            raise SimError(f"{what}写 x、y、z、-x 或 [a, b, c]，不能写 {a}")
        v = np.zeros(3)
        v[AX.index(s[-1])] = -1.0 if s[0] == "-" else 1.0
        return v
    v = np.r_[np.asarray(a, float), 0.0][:3]
    if not np.linalg.norm(v) > 0:
        raise SimError(f"{what}不能是零矢量")
    return v / np.linalg.norm(v)


def pt(p):
    return np.r_[np.asarray(p, float), 0.0, 0.0][:3]


# ---------------------------------------------------------------- 取样
def chain(a, b):
    """一堆线段（两端的点号）-> 首尾相接的几条线：[(线段号, 是否掉头, 是否闭合)]。"""
    at = {}
    for i, (x, y) in enumerate(zip(a.tolist(), b.tolist())):
        at.setdefault(x, []).append(i)
        at.setdefault(y, []).append(i)
    left, out = set(range(len(a))), []

    def walk(p):
        seg, flip = [], []
        while True:
            j = next((q for q in at[p] if q in left), None)
            if j is None:
                return seg, flip, p
            left.discard(j)
            f = a[j] != p
            seg.append(j)
            flip.append(bool(f))
            p = int(a[j] if f else b[j])
    ends = [p for p, q in at.items() if len(q) == 1]
    for p in ends:
        if any(q in left for q in at[p]):
            s, f, _ = walk(p)
            out.append((np.array(s), np.array(f), False))
    while left:
        p = int(a[next(iter(left))])
        s, f, e = walk(p)
        out.append((np.array(s), np.array(f), e == p))
    return out


def _rim(p, names):
    """二维网格里这些边界在正面上的线段：(两端点号 a, b)，顺序和 p.on 返回的面一致。"""
    ids = p._faces(names)
    M = p.M
    off, lab, z = M["off"], M["lab"], M["points"][:, 2]
    mid = (z.min() + z.max()) / 2
    n = off[ids + 1] - off[ids]
    pos = np.repeat(off[ids] - np.r_[0, np.cumsum(n)[:-1]], n) + np.arange(n.sum())
    v, own = lab[pos], np.repeat(np.arange(len(ids)), n)
    up = z[v] >= mid
    if p.res.dim == "axi":                                            # 楔形：中面两侧各一份，轴上的点两侧共用
        up = z[v] >= -1e-12
    v, own = v[up], own[up]
    first = np.r_[True, own[1:] != own[:-1]]
    i = np.flatnonzero(first)
    cnt = np.diff(np.r_[i, len(v)])
    if len(i) != len(ids) or (cnt < 2).any():
        return None
    return v[i], v[i + 1]


def faces(r, fields, names, i):
    """面上的取样。二维的边界连成曲线，三维是一片散点。"""
    names = [names] if isinstance(names, str) else list(names)
    f0 = next((f for f in fields if f), None) or r._any(names)
    a0 = r._split(f0)[0]
    for p in r.foam:
        n = p.pick(names)
        if not n or a0 not in p.available():
            continue
        for a in {r._split(f)[0] for f in fields if f}:               # 剪应力、热流这类量只有壁面上有
            if a in p.available() and p.F[a].where == "s":
                n = [q for q in n if p.wet(a, q)]
                if not n:
                    raise SimError(f"{'、'.join(names)} 上没有{p.F[a].label}：它只在壁面上有")
        t, V, per = r.times[i], {}, r.per(p)
        x, s, _ = p.on(a0, n, t)
        for f in {f for f in fields if f}:
            a, c = r._split(f)
            if a not in p.available():
                raise SimError(f"面 {'、'.join(names)} 上没有 {f}")
            V[f] = r.scalar(p.on(a, n, t)[2], c)
        A = np.linalg.norm(s, axis=1)
        out = {"x": x / r.scale, "w": A * per, "v": V, "n": s / np.maximum(A[:, None], 1e-300), "name": "、".join(names), "part": p, "curve": False}
        if p.kind == "fluid":                                         # 质量和体积流量，流进为正
            for k, what in (("m", "mass"), ("q", "volume")):
                if (m := p.through(n, t, what)) is not None:
                    out[k] = -m * per
        rim = _rim(p, n) if r.dim != "3d" else None
        if rim is None:
            return [out]
        a, b = rim
        P = p.M["points"]
        which = np.concatenate([np.full(p.patches[q]["n"], k) for k, q in enumerate(n)])
        res = []
        for seg, flip, loop in chain(a, b):
            q0, q1 = P[np.where(flip, b[seg], a[seg])], P[np.where(flip, a[seg], b[seg])]
            if loop:                                                  # 闭合的从最靠 -x 的点开始，逆时针
                k = int(np.argmin(q0[:, 0]))
                area = float((q0[:, 0] * q1[:, 1] - q1[:, 0] * q0[:, 1]).sum())
                seg, q0, q1 = np.roll(seg, -k), np.roll(q0, -k, 0), np.roll(q1, -k, 0)
                if area < 0:
                    seg, q0, q1 = seg[::-1], q1[::-1], q0[::-1]
            elif np.lexsort((np.round([q0[0, 1], q1[-1, 1]], 12), np.round([q0[0, 0], q1[-1, 0]], 12)))[0] == 1:      # 开口的从 x 小的一头开始
                seg, q0, q1 = seg[::-1], q1[::-1], q0[::-1]
            L = np.linalg.norm(q1 - q0, axis=1)
            res.append({**{k: out[k][seg] for k in ("x", "w", "n", "m", "q") if k in out}, "v": {f: v[seg] for f, v in V.items()}, "s": (np.cumsum(L) - L / 2) / r.scale, "loop": loop, "curve": True, "part": p,
                        "name": "、".join(dict.fromkeys(n[k] for k in which[seg]))})
        return sorted(res, key=lambda q: -len(q["x"]))
    if r.struct and not r.struct.two and r.struct.pick(names):
        V, q = {}, None
        for f in {f for f in fields if f} or {f0}:
            q = r.on(f, names, i)
            V[f] = q["value"]
        return [{"x": q["x"], "w": q["area"], "n": q["normal"], "v": V, "name": "、".join(names), "curve": False, "part": r.struct}]
    if r.struct and r.struct.two and r.struct.pick(names):
        raise SimError("二维受力分析没有面上的取样，用两个端点画线：at={\"line\": [[x0,y0],[x1,y1]]}")
    raise SimError(f"没有找到面 {'、'.join(names)} 上的 {f0}。现有的面：{'、'.join(r.faces())}")


def path(r, at):
    """直线、折线、圆弧上的点：(坐标, 从起点量的长度)。"""
    n = int(at.get("n") or 200)
    if not 2 <= n <= 20000:
        raise SimError("取点数 n 在 2 到 20000 之间")
    if at.get("arc"):
        q = at["arc"]
        c, R, a0, a1 = pt(q.get("center", [0, 0, 0])), float(q["radius"]), float(q.get("from", 0)), float(q.get("to", 360))
        e = vec(q.get("axis", "z"), "arc 的 axis ")
        u, w = _frame(e)
        g = np.radians(np.linspace(a0, a1, n))
        return c + R * (np.cos(g)[:, None] * u + np.sin(g)[:, None] * w), R * np.abs(g - g[0])
    P = np.array([pt(p) for p in (at.get("line") or at.get("points"))])
    if len(P) < 2:
        raise SimError("line 至少要两个点")
    L = np.r_[0, np.cumsum(np.linalg.norm(np.diff(P, axis=0), axis=1))]
    if not L[-1] > 0:
        raise SimError("line 的两个端点重合了")
    s = np.unique(np.r_[np.linspace(0, L[-1], n), L]) if len(P) > 2 else np.linspace(0, L[-1], n)
    return np.stack([np.interp(s, L, P[:, k]) for k in range(3)], 1), s


def _frame(e):
    """和轴垂直的两个方向：角度的 0° 尽量取 +x，绕轴逆时针为正。"""
    x = np.array([1.0, 0, 0]) if abs(e[0]) < 0.9 else np.array([0, 1.0, 0])
    u = x - (x @ e) * e
    u /= np.linalg.norm(u)
    return u, np.cross(e, u)


def shards(r, p, s):
    """切出来的面 -> (每一小块的点号, 面积或长度（国际单位）, 法向)。二维流场的网格其实有一格厚，切出来是一条窄带，面积除以厚度就是长度。"""
    X = np.asarray(s.points, float)
    if s.n_cells and not s.n_lines:
        c = np.asarray(s.triangulate().faces).reshape(-1, 4)[:, 1:]
        n = np.cross(X[c[:, 1]] - X[c[:, 0]], X[c[:, 2]] - X[c[:, 0]])
        return c, np.linalg.norm(n, axis=1) / 2 * r.scale**2 * (r.per(p) if p.kind != "structure" else 1.0), n
    c = np.asarray(s.lines).reshape(-1, 3)[:, 1:]
    d = X[c[:, 1]] - X[c[:, 0]]
    w = np.linalg.norm(d, axis=1) * r.scale
    return c, w * 2 * math.pi * np.abs(X[c][:, :, 1].mean(1)) * r.scale if r.dim == "axi" else w, np.stack([d[:, 1], -d[:, 0], 0 * w], 1)


def facets(r, p, k, s, c, names):
    """切出来的每一小块中心的值 {量: 值}。流体和传热用所在单元的值加梯度修正：在切面上积分出来的流量和进口流量只差万分之几，
    用节点插值会因为壁面那一层偏小 2% 左右。结构本来就是节点值。"""
    X = np.asarray(s.points, float)
    if p.kind == "structure":
        return {a: np.asarray(s[a], float)[c].mean(1) for a in names}
    j = np.asarray(s.cell_data["cell"]).astype(int)
    d, out = X[c].mean(1) * r.scale - p.geo(k)[2][j], {}
    for a in names:
        q = p.get(a, k)
        if q[0] is None:
            raise SimError(f"{p.F[a].label}只在壁面上有，位置要选壁面")
        if q[0].dtype.kind != "f" or q[0].ndim > 1 and q[0].shape[1] > 3:
            out[a] = q[0][j]
            continue
        G = p.grad(q, k)[j]
        v = q[0][j] + (np.einsum("ij,ij->i", d, G) if G.ndim == 2 else np.einsum("ij,ijk->ik", d, G))
        lo, hi = np.nanmin(q[0], 0), np.nanmax(q[0], 0)               # 修正不能超出原来的范围
        out[a] = np.clip(v, np.minimum(lo, np.nanmin(q[1], 0)) if len(q[1]) else lo, np.maximum(hi, np.nanmax(q[1], 0)) if len(q[1]) else hi)
    return out


def cut(r, fields, at, i, part=None):
    """切面和等值面上的取样：每一小块中心的值，面积做权重。带上速度和密度，好算流量。"""
    import pyvista as pv
    want = [f for f in dict.fromkeys(fields) if f]
    _, _, ps = r._parts(want[0], part) if want else (None, None, r.parts)
    out = []
    for p in ps:
        have = p.available()
        need = [r._split(f)[0] for f in want]
        if any(a not in have for a in need):
            continue
        flow = p.kind == "fluid"
        k = r.key(p, i)
        g = p.grid(k, need if p.kind == "structure" else [])
        if "slice" in at:
            q = at["slice"]
            if "axis" in q:
                e = vec(q["axis"], "slice 的 axis ")
                m = int(np.argmax(np.abs(e)))
                lo, hi = r.info["bbox"]
                o = np.zeros(3)
                o[m] = float(q["at"]) if q.get("at") is not None else (lo[m] + hi[m]) / 2
            else:
                e, o = vec(q["normal"], "slice 的 normal "), pt(q["origin"])
            s = g.slice(normal=e, origin=o, generate_triangles=True)
        else:
            q = at["iso"]
            a, c = r._split(q["field"])
            if a not in have:
                continue
            h = p.grid(r.key(p, i), [a])
            g = g.copy(deep=False)
            g.point_data["_iso"] = r.scalar(np.asarray(h[a]), c)
            s = g.contour([float(q["value"])], scalars="_iso", method="contour")
            e = None
        if not s.n_cells:
            continue
        X = np.asarray(s.points, float)
        c, w, nn = shards(r, p, s)
        nn = nn / np.maximum(np.linalg.norm(nn, axis=1, keepdims=True), 1e-300)
        if e is not None:                                             # 法向统一成要求的方向
            nn = np.tile(e, (len(w), 1))
        ok, vel = w > 0, flow and "U" in have and "slice" in at
        V = {a: v[ok] for a, v in facets(r, p, k, s, c, list(dict.fromkeys([*need, *(["U"] if vel else []), *(["rho"] if vel and "rho" in have else [])]))).items()}
        o = {"x": X[c].mean(1)[ok], "w": w[ok], "n": nn[ok], "v": {f: r.scalar(V[r._split(f)[0]], r._split(f)[1]) for f in want}, "name": p.name if len(ps) > 1 else "", "curve": False, "part": p}
        if vel:
            o["q"] = np.einsum("ij,ij->i", V["U"], o["n"]) * o["w"]   # 沿法向为正
            rho = V["rho"] if "rho" in have else p.mat.get("rho")
            if rho is not None:
                o["m"] = o["q"] * rho
        out.append(o)
    if not out:
        raise SimError("这个切面没有切到计算域，检查位置" if "slice" in at else f"没有 {at['iso']['field']} = {at['iso']['value']} 的等值面")
    return out


def cells(r, fields, i, part=None):
    """整个体积：每个单元的中心、体积和值。受力分析用节点值，权重是节点分到的体积。"""
    want = [f for f in dict.fromkeys(fields) if f]
    _, _, ps = r._parts(want[0], part) if want else (None, None, [q for q in r.parts if not part or q.name == part])
    out = []
    for p in ps:
        k = r.key(p, i)
        if p.kind == "structure":
            g = p.grid(k, [r._split(f)[0] for f in want])
            s = g.compute_cell_sizes(length=False, area=p.two, volume=not p.two)
            w = np.abs(np.asarray(s["Area" if p.two else "Volume"], float)) * r.scale ** (2 if p.two else 3)
            m = g.point_data_to_cell_data()
            out.append({"x": np.asarray(g.cell_centers().points, float), "w": w, "v": {f: r.scalar(np.asarray(m[r._split(f)[0]], float), r._split(f)[1]) for f in want}, "name": p.name, "part": p, "curve": False})
            continue
        if any(r._split(f)[0] not in p.available() for f in want):
            continue
        V = {}
        for f in want:
            a, c = r._split(f)
            v = p.get(a, k)[0]
            if v is None:
                raise SimError(f"{p.F[a].label}只在壁面上有，位置要选壁面")
            V[f] = r.scalar(v, c)
        _, _, cc, vol = p.geo(k)
        o = {"x": cc / r.scale, "w": vol * r.per(p), "v": V, "name": p.name, "part": p, "curve": False}
        if p.kind == "fluid" and "rho" in p.available():
            o["rho"] = p.get("rho", k)[0]
        out.append(o)
    if not out:
        raise SimError(f"没有部件有 {'、'.join(want)}")
    return out


def sample(r, fields, at=None, time=None, part=None):
    """按 at 取样，返回一组 {x 坐标, w 权重, v {量: 值}, n 法向, m 质量流量, s 弧长, curve 是不是连续曲线, name}。"""
    i = r._t(time)
    if at is None or at == "all" and "all" not in r.faces():
        return cells(r, fields, i, part)
    if isinstance(at, (str, list, tuple)) and not (isinstance(at, (list, tuple)) and at and not isinstance(at[0], str)):
        return faces(r, fields, at, i)
    if isinstance(at, (list, tuple)):
        at = {"line": at}
    if at.get("faces"):
        return faces(r, fields, at["faces"], i)
    if at.get("line") or at.get("points") or at.get("arc"):
        X, s = path(r, at)
        return [{"x": X, "s": s, "w": np.gradient(s), "v": {f: r.probe(f, X, i, part) for f in dict.fromkeys(fields) if f}, "name": "", "curve": True, "loop": False}]
    if at.get("slice") and r.dim != "3d" and at["slice"].get("axis"):  # 二维里切一刀就是一条直线
        k = AX.index(str(at["slice"]["axis"])[-1])
        lo, hi = (np.array(b[:2], float) for b in r.info["bbox"])
        if k > 1:
            raise SimError("二维结果的切线 axis 写 x 或 y")
        a, b = lo.copy(), hi.copy()
        a[k] = b[k] = float(at["slice"]["at"]) if at["slice"].get("at") is not None else (lo[k] + hi[k]) / 2
        q = sample(r, fields, {"line": [a, b], "n": at.get("n", 400)}, i, part)
        return q
    if at.get("slice") or at.get("iso"):
        return cut(r, fields, at, i, part)
    raise SimError("at 可以是面名、{\"line\": [起点, 终点]}、{\"arc\": {…}}、{\"slice\": {\"axis\": \"x\", \"at\": 50}}、{\"iso\": {\"field\": …, \"value\": …}}")


# ---------------------------------------------------------------- 横坐标
def abscissa(r, q, x, center=None, axis=None):
    """横坐标的值、名字、单位。x：x、y、z、s（沿线长度）、r（到中心的距离）、angle（角度）、方向矢量、另一个量的名字。"""
    X = q["x"]
    if isinstance(x, str) and x in q["v"]:
        a, c = r._split(x)
        return q["v"][x], r.title(a, c), r.F[a].unit
    if isinstance(x, str) and x.lower() in AX:
        return X[:, AX.index(x.lower())], f"{x.upper()} 坐标", r.unit
    if x == "s":
        if "s" not in q:
            raise SimError("三维的面和切面没有“沿线长度”，横坐标写 x、y、z、r、angle 或方向矢量")
        return q["s"], "沿线长度", r.unit
    if x in ("r", "angle"):
        c = pt(center) if center is not None else (X.min(0) + X.max(0)) / 2
        e = vec(axis or "z", "axis ")
        d = X - c
        if x == "r":
            return np.linalg.norm(d - np.outer(d @ e, e), axis=1), "半径", r.unit
        u, w = _frame(e)
        return np.degrees(np.arctan2(d @ w, d @ u)), "角度", "°"
    if isinstance(x, (list, tuple, np.ndarray)):
        e = vec(x, "横坐标的方向")
        return X @ e, "沿 (" + ", ".join(f"{v:.3g}" for v in e[: 3 if r.dim == "3d" else 2]) + ") 方向的位置", r.unit
    raise SimError("横坐标 x 可以写 x、y、z、s、r、angle、[a, b, c] 或另一个量的名字")


class Curve(dict):
    """一条曲线。print 时给范围，取数用 c["x"]、c["y"]；可以直接交给 chart 画。"""

    def __iter__(self):                                               # 允许 x, y = r.xy(…)
        return iter((self["x"], self["y"]))

    def keys(self):
        return dict.keys(self)

    def __repr__(self):
        x, y = np.asarray(self["x"], float), np.asarray(self["y"], float)
        ok = np.isfinite(x) & np.isfinite(y)
        if not ok.any():
            return f"{self['label']}：没有数值"
        x, y = x[ok], y[ok]
        g = lambda v: f"{v:.5g}"
        return (f"{self['label']}{' [' + self['unit'] + ']' if self['unit'] else ''} 对 {self['x_label']}{' [' + self['x_unit'] + ']' if self['x_unit'] else ''}：{len(x)} 个点，"
                f"横坐标 {g(x.min())}～{g(x.max())}，最小 {g(y.min())}（在 {g(x[y.argmin()])}），最大 {g(y.max())}（在 {g(x[y.argmax()])}）")


def xy(r, field, at, x=None, time=None, part=None, center=None, axis=None, bins=None, limit=20000):
    """一个量沿线、沿面的分布。bins 给了就把散点按横坐标分成几段，每段取面积平均（附最小、最大）。"""
    a, c = r._split(field)
    fx = x if isinstance(x, str) and x.lower() not in (*AX, "s", "r", "angle") else None
    if fx:
        r._split(fx)
    S = sample(r, [field, fx], at, time, part)
    out = []
    for q in S:
        k = x if x is not None else "s" if "s" in q else AX[int(np.argmax(np.ptp(q["x"], axis=0)))]
        X, xl, xu = abscissa(r, q, k, center, axis)
        Y, w = q["v"][field], q["w"]
        o = Curve(label=r.title(a, c), unit=r.F[a].unit, x_label=xl, x_unit=xu, name=q["name"], kind="line" if q["curve"] else "scatter", loop=bool(q.get("loop")))
        ok = np.isfinite(X) & (np.isfinite(Y) | bool(q["curve"]))
        X, Y, w = X[ok], Y[ok], w[ok]
        if bins:
            fine = np.isfinite(Y)
            X, Y, w = X[fine], Y[fine], w[fine]
            o.update(_bin(X, Y, w, int(bins)), kind="line", loop=False)
        else:
            if q["curve"] and k == "angle":                           # 角度按大小排，免得在 ±180° 处跳一下
                j = np.argsort(X, kind="stable")
                X, Y = X[j], Y[j]
            if len(X) > limit:
                j = np.sort(np.random.default_rng(0).choice(len(X), limit, replace=False))
                X, Y, o["thinned"] = X[j], Y[j], len(X)
            elif o["loop"] and len(X) > 2 and k not in ("s", "angle"):  # 绕一圈的壁面：首尾接上
                X, Y = np.r_[X, X[:1]], np.r_[Y, Y[:1]]
            o.update(x=X, y=Y)
        out.append(o)
    return out[0] if len(out) == 1 else Curves(out)


class Curves(list):
    """几条曲线（选的面不连在一起时）。"""

    def __repr__(self):
        return "\n".join(f"{q['name'] or i + 1}：{q!r}" for i, q in enumerate(self))


def _bin(X, Y, w, n):
    e = np.linspace(X.min(), X.max() * (1 + 1e-12) + 1e-300, n + 1)
    k = np.clip(np.searchsorted(e, X, "right") - 1, 0, n - 1)
    W = np.bincount(k, w, n)
    ok = W > 0
    lo, hi = np.full(n, np.inf), np.full(n, -np.inf)
    np.minimum.at(lo, k, Y)
    np.maximum.at(hi, k, Y)
    return {"x": ((e[1:] + e[:-1]) / 2)[ok], "y": (np.bincount(k, w * Y, n)[ok] / W[ok]), "low": lo[ok], "high": hi[ok]}


def along(r, field, axis="x", n=40, weight="area", time=None, part=None, span=None):
    """沿程变化：垂直于 axis 切 n 个截面，每个截面上取平均。weight 是 area（面积平均）或 mass（质量流量平均）。"""
    a, comp = r._split(field)
    e, i = vec(axis, "axis "), r._t(time)
    _, _, ps = r._parts(field, part)
    if r.F[a].where == "s":
        return xy(r, field, list(r.faces()), axis if isinstance(axis, str) else list(e), time, bins=n)
    acc = None
    for p in ps:
        have = p.available()
        mass = weight == "mass"
        if mass and not (p.kind == "fluid" and "U" in have):
            continue
        rho = mass and "rho" in have
        q = r.key(p, i)
        g = p.grid(q, [a] if p.kind == "structure" else []).copy(deep=False)
        d = np.asarray(g.points, float) @ e
        lo, hi = span or (float(d.min()), float(d.max()))
        at = lo + (hi - lo) * (np.arange(n) + 0.5) / n
        g.point_data["_d"] = d
        s = g.contour(at, scalars="_d", method="contour")
        if not s.n_cells:
            continue
        X = np.asarray(s.points, float)
        c, w, _ = shards(r, p, s)
        k = np.clip(np.round(((X[c].mean(1) @ e) - lo) / (hi - lo) * n - 0.5).astype(int), 0, n - 1)
        F = facets(r, p, q, s, c, list(dict.fromkeys([a, *(["U"] if mass else []), *(["rho"] if rho else [])])))
        v = r.scalar(F[a], comp)
        if mass:
            w = w * np.abs(F["U"] @ e) * (F["rho"] if rho else 1.0)
        W, V = np.bincount(k, w, n), np.bincount(k, w * v, n)
        mn, mx = np.full(n, np.inf), np.full(n, -np.inf)
        np.minimum.at(mn, k, v)
        np.maximum.at(mx, k, v)
        acc = (W, V, mn, mx, at) if acc is None else (acc[0] + W, acc[1] + V, np.minimum(acc[2], mn), np.maximum(acc[3], mx), acc[4])
    if acc is None:
        raise SimError("质量流量平均只对流体有意义" if weight == "mass" else "没有切到计算域")
    W, V, mn, mx, at = acc
    ok = W > 0
    nm = axis.strip("+-").upper() if isinstance(axis, str) else ""
    return Curve(x=at[ok], y=V[ok] / W[ok], low=mn[ok], high=mx[ok], label=r.title(a, comp) + ("（截面质量平均）" if weight == "mass" else "（截面平均）"), unit=r.F[a].unit, x_label=f"{nm} 坐标" if nm else "沿程位置", x_unit=r.unit, name="", kind="line", loop=False)


def histogram(r, field, at=None, bins=30, time=None, part=None, lim=None):
    """一个量的分布：每一段占总体积（或面积）的百分比。返回 {"x": 段中点, "y": 百分比, "edges": 分界, …}。"""
    a, c = r._split(field)
    S = sample(r, [field], at, time, part)
    v, w = np.concatenate([q["v"][field] for q in S]), np.concatenate([q["w"] for q in S])
    ok = np.isfinite(v) & np.isfinite(w)
    v, w = v[ok], w[ok]
    if not len(v):
        raise SimError(f"{field} 在这里没有数值")
    lo, hi = lim or (float(v.min()), float(v.max()))
    if not hi > lo:
        lo, hi = lo - (abs(lo) or 1) * 1e-3, hi + (abs(hi) or 1) * 1e-3
    h, e = np.histogram(v, bins=int(bins), range=(lo, hi), weights=w)
    kind = "体积" if at is None else "面积" if not S[0]["curve"] or "m" in S[0] else "长度"
    return Curve(x=(e[1:] + e[:-1]) / 2, y=100 * h / w.sum(), edges=e, label=f"占{kind}的比例", unit="%", x_label=r.title(a, c), x_unit=r.F[a].unit, name="", kind="bar", loop=False, mean=float((v * w).sum() / w.sum()))


# ---------------------------------------------------------------- 报表
SURF = {"area": "面积", "mean": "面积平均", "mass_mean": "质量流量平均", "min": "最小", "max": "最大", "std": "标准差", "integral": "面积分", "mass_flow": "质量流量", "volume_flow": "体积流量", "flow_rate": "随流量", "uniformity": "均匀性（面积）", "uniformity_mass": "均匀性（质量）"}
VOL = {"volume": "体积", "mass": "质量", "mean": "体积平均", "mass_mean": "质量平均", "min": "最小", "max": "最大", "std": "标准差", "integral": "体积分", "mass_integral": "质量加权积分"}


class Report(dict):
    """积分报表：{"rows": {名字: {量: 值}}, "units": {量: 单位}}。print 出来是一张表；取数用 rep["inlet"]["mean"]。"""

    def __missing__(self, k):
        if k in self["rows"]:
            return self["rows"][k]
        raise KeyError(k)

    def __repr__(self):
        N, U = self["names"], self["units"]
        cols = [k for k in N if any(k in q for q in self["rows"].values())]
        L = [f"{self['label']}{' [' + self['unit'] + ']' if self['unit'] else ''}"]
        for n, q in self["rows"].items():
            L.append(f"- {n}：" + "，".join(f"{N[k]} {q[k]:.5g}{' ' + U[k] if U.get(k) else ''}" for k in cols if q.get(k) is not None))
        return "\n".join(L)


def _moments(v, w):
    W = w.sum()
    m = float((v * w).sum() / W)
    return W, m, float(np.sqrt(max((w * (v - m) ** 2).sum() / W, 0.0)))


def _even(v, w):
    """均匀性指数：1 表示完全均匀。"""
    W = w.sum()
    m = (v * w).sum() / W
    return float(1 - (np.abs(v - m) * w).sum() / (2 * abs(m) * W)) if abs(m) > 0 else None


def report(r, field, at=None, time=None, part=None):
    """积分报表。at 是几个面时每个面一行，再加一行合计；切面、等值面一行；几个切面、面混在一个列表里时每个一行；不给 at 时每个部件一行。"""
    if isinstance(at, (list, tuple)) and any(isinstance(x, dict) for x in at):
        from .figures import at_of
        out, rows = None, {}
        for x in at:
            q, name = at_of(r, x)
            o = report(r, field, q, time, part)
            if out is not None and o["kind"] != out["kind"]:
                raise SimError("线和面的单位不一样，分两次取")
            out = out or o
            rows.update({n if isinstance(x, str) else name if len(o["rows"]) == 1 else f"{name}，{n}": d for n, d in o["rows"].items()})
        return Report({**out, "rows": rows})
    a, c = r._split(field)
    u, rows, tail = r.F[a].unit, {}, "" if r.dim != "2d" else "/m"
    one = lambda s: f"{u}·{s}" if u else s
    if at is None:
        got = cells(r, [field], r._t(time), part)
        for q in got:
            v, w = q["v"][field], q["w"]
            ok = np.isfinite(v)
            v, w = v[ok], w[ok]
            W, m, sd = _moments(v, w)
            d = {"volume": float(W), "mean": m, "min": float(v.min()), "max": float(v.max()), "std": sd, "integral": float((v * w).sum())}
            if "rho" in q:
                g = w * q["rho"][ok]
                d.update(mass=float(g.sum()), mass_mean=float((v * g).sum() / g.sum()), mass_integral=float((v * g).sum()))
            rows[q["name"]] = d
        V = "m³" + tail
        return Report(rows=rows, names=VOL, units={"volume": V, "mass": "kg" + tail, "mean": u, "mass_mean": u, "min": u, "max": u, "std": u, "integral": one(V), "mass_integral": one("kg" + tail)}, label=r.title(a, c), unit=u, kind="volume")
    names = [at] if isinstance(at, str) else list(at) if isinstance(at, (list, tuple)) and at and isinstance(at[0], str) else list(at["faces"]) if isinstance(at, dict) and at.get("faces") else None
    if isinstance(at, (list, tuple)) and at and not isinstance(at[0], str):
        at = {"line": at}
    if isinstance(at, dict) and (at.get("line") or at.get("points") or at.get("arc")):
        q = sample(r, [field], at, time, part)[0]
        v, w = q["v"][field], q["w"]
        ok = np.isfinite(v)
        v, w = v[ok], w[ok]
        if not len(v):
            raise SimError("这条线没有经过计算域")
        W, m, sd = _moments(v, w)
        return Report(rows={"线": {"area": float(W), "mean": m, "min": float(v.min()), "max": float(v.max()), "std": sd, "integral": float((v * w).sum())}}, names={**SURF, "area": "长度", "mean": "沿线平均", "integral": "线积分"},
                      units={"area": r.unit, "mean": u, "min": u, "max": u, "std": u, "integral": one(r.unit)}, label=r.title(a, c), unit=u, kind="line")
    tot = []
    for n in names or [None]:
        got = faces(r, [field], n, r._t(time)) if n else cut(r, [field], at, r._t(time), part)
        for q in got if names is None else [_join(got)]:
            rows[n or q["name"] or ("切面" if at.get("slice") else "等值面")] = _surf(q["v"][field], q["w"], q.get("m"), q["part"], r, a, q)
            tot.append(q)
    if len(tot) > 1:
        q = _join(tot)
        rows["合计"] = _surf(q["v"][field], q["w"], q.get("m"), q["part"], r, a, q)
    A, kg, m3 = ("m²/m", "kg/(s·m)", "m³/(s·m)") if tail else ("m²", "kg/s", "m³/s")
    return Report(rows=rows, names=SURF, units={"area": A, "mean": u, "mass_mean": u, "min": u, "max": u, "std": u, "integral": one(A), "mass_flow": kg, "volume_flow": m3, "flow_rate": one(kg)}, label=r.title(a, c), unit=u, kind="surface")


def _join(Q):
    Q = list(Q)
    if len(Q) == 1:
        return Q[0]
    f = next(iter(Q[0]["v"]))
    o = {"w": np.concatenate([q["w"] for q in Q]), "v": {f: np.concatenate([q["v"][f] for q in Q])}, "part": Q[0]["part"], "x": np.concatenate([q["x"] for q in Q]), "name": Q[0]["name"]}
    for k in ("m", "q"):
        if all(k in q for q in Q):
            o[k] = np.concatenate([q[k] for q in Q])
    return o


def _surf(v, w, m, p, r, a, q):
    ok = np.isfinite(v) & (w > 0)
    if not ok.any():
        return {"area": float(w.sum())}
    v, w = v[ok], w[ok]
    W, mean, sd = _moments(v, w)
    d = {"area": float(W), "mean": mean, "min": float(v.min()), "max": float(v.max()), "std": sd, "integral": float((v * w).sum()), **({"uniformity": _even(v, w)} if v.min() * v.max() >= 0 else {})}
    f = m if m is not None else q.get("q")
    if f is not None and np.abs(f[ok]).sum() > 1e-9 * W:              # 真有流量穿过（壁面上只剩舍入误差）
        if m is not None:
            d["mass_flow"] = float(m[ok].sum())
        if q.get("q") is not None:
            d["volume_flow"] = float(q["q"][ok].sum())
        f = f[ok]
        g = np.abs(f)
        if abs(f.sum()) > 0.02 * g.sum():                             # 有进有出、互相抵消时加权平均没有意义
            d.update(mass_mean=float((v * g).sum() / g.sum()), **({"flow_rate": float((v * f).sum())} if m is not None else {}), **({"uniformity_mass": _even(v, g)} if v.min() * v.max() >= 0 else {}))
    return d


def timeline(r, field, at, kind="mean", part=None, frames=80):
    """逐帧计算一个数，得到随时间的变化。at 是一个点 [x, y, z]、面名、切面或 None（整个体积）；kind 是报表里的量（mean、max、min、integral、mass_flow…）。"""
    a, c = r._split(field)
    n = len(r.times)
    if n < 2:
        raise SimError("只保存了一个时刻，没有随时间的变化。计算时用 time.save 多存几帧，或者加监测量")
    from .data import Frame
    pick = sorted({int(round(k)) for k in np.linspace(0, n - 1, min(n, frames))})
    point = isinstance(at, (list, tuple)) and at and not isinstance(at[0], (str, list, tuple))
    out = []
    for k in pick:
        f = Frame(k)
        if point:
            out.append(r.value(field, at, f, part))
            continue
        rep = report(r, field, at, f, part)
        q = rep["rows"].get("合计") or next(iter(rep["rows"].values()))
        if kind not in q:
            raise SimError(f"没有 {kind}。可用：{'、'.join(q)}")
        out.append(q[kind])
    T = [float(r.times[k]) for k in pick]
    label = r.title(a, c) if point else f"{r.title(a, c)}的{rep['names'].get(kind, kind)}"
    return Curve(x=np.array(T), y=np.array(out, float), label=label, unit=r.F[a].unit if point else rep["units"].get(kind) or "", x_label="时间" if r.run.get("transient") else "迭代步", x_unit="s" if r.run.get("transient") else "", name="", kind="line", loop=False)


def spectrum(t, v, start=None, kind="amplitude", unit=""):
    """信号的频谱。t、v 是时间序列（步长可以不均匀）；start 之前的不算（默认去掉前三分之一的过渡过程）。kind：amplitude 幅值谱，psd 功率谱密度。"""
    t, v = np.asarray(t, float), np.asarray(v, float)
    ok = np.isfinite(t) & np.isfinite(v)
    t, v = t[ok], v[ok]
    if len(t) < 16:
        raise SimError("数据点太少，做不了频谱（至少 16 个点）")
    t0 = t[0] + (t[-1] - t[0]) / 3 if start is None else float(start)
    k = t >= t0
    if k.sum() < 16:
        raise SimError(f"{t0:g} s 以后的数据点太少，做不了频谱")
    t, v = t[k], v[k]
    dt = float(np.median(np.diff(t)))
    n = int(min((t[-1] - t[0]) / dt + 1, 2**20))
    s = np.linspace(t[0], t[-1], n)
    y = np.interp(s, t, v)
    y = y - np.polyval(np.polyfit(s - s[0], y, 1), s - s[0])          # 去掉平均值和缓慢漂移
    w = np.hanning(n)
    dt = (s[-1] - s[0]) / (n - 1)
    F = np.fft.rfft(y * w)
    f = np.fft.rfftfreq(n, dt)
    A = 2 * np.abs(F) / w.sum()
    P = 2 * np.abs(F) ** 2 * dt / (w**2).sum()
    Y = P if kind == "psd" else A
    top, pk = A.max(), []
    for j in np.flatnonzero((A[1:-1] > A[:-2]) & (A[1:-1] >= A[2:]) & (A[1:-1] > 0.05 * top)) + 1:
        a, b, c = np.log(np.maximum(A[j - 1 : j + 2], 1e-300))
        d = 0.5 * (a - c) / (a - 2 * b + c) if abs(a - 2 * b + c) > 0 else 0.0
        pk.append({"f": float((j + d) * f[1]), "amplitude": float(A[j])})
    pk = sorted(pk, key=lambda q: -q["amplitude"])[:6]
    return Spectrum(x=f, y=Y, label="功率谱密度" if kind == "psd" else "幅值", unit=f"({unit})²/Hz" if kind == "psd" and unit else unit, x_label="频率", x_unit="Hz", name="", kind="line", loop=False, peaks=pk, start=float(t[0]), end=float(t[-1]), resolution=float(f[1]), rms=float(np.sqrt(np.mean(y**2))))


class Spectrum(Curve):
    def __repr__(self):
        return (f"频谱（{self['start']:.4g}～{self['end']:.4g} s，频率分辨率 {self['resolution']:.3g} Hz，均方根 {self['rms']:.4g}）；主要频率：" +
                ("，".join(f"{q['f']:.5g} Hz（幅值 {q['amplitude']:.4g}）" for q in self["peaks"]) or "没有明显的峰"))
