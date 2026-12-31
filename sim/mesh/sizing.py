"""自动定网格尺寸：整体尺寸 + 每个面的局部尺寸。

每个面看三件事：曲率（一圈分多少格）、窄边（翅片顶面这类窄条要分几格）、到对面壁的距离（窄缝里要有几格）。
外流场另外在物体周围和尾流里加密。最后按单元数预算整体放粗。
"""
from __future__ import annotations

import math

import numpy as np

from .. import config

Q = {                                                                 # 一圈的格数、窄边格数、缝隙格数、主体格数、物体格数
    "coarse": dict(turn=16, strip=1.6, gap=4, base=14, body=14, budget=1.5e5, budget2=8e3),
    "medium": dict(turn=26, strip=2.5, gap=6, base=22, body=24, budget=6e5, budget2=3e4),
    "fine": dict(turn=44, strip=4.0, gap=10, base=34, body=42, budget=2.5e6, budget2=1.2e5),
}


# 固体：结构分析用二阶单元，要少很多；传热固体是一阶四面体
QS = {"coarse": dict(turn=8, strip=0.8, gap=1, base=2.2, long=22, budget=1.2e4, budget2=2e3), "medium": dict(turn=12, strip=1.2, gap=1.6, base=3, long=34, budget=4.5e4, budget2=8e3), "fine": dict(turn=22, strip=2.2, gap=3, base=5, long=60, budget=1.6e5, budget2=3e4)}
QT = {"coarse": dict(turn=10, strip=1.0, gap=1.5, base=3, long=30, budget=6e4, budget2=4e3), "medium": dict(turn=14, strip=1.6, gap=2.5, base=4, long=44, budget=2.2e5, budget2=1.5e4), "fine": dict(turn=24, strip=2.6, gap=4, base=7, long=80, budget=9e5, budget2=6e4)}


def face_data(case):
    return config.npz(case / "几何" / "surface.npz")


def _tri(p, t):
    q = p[t]
    n = np.cross(q[:, 1] - q[:, 0], q[:, 2] - q[:, 0])
    a = np.linalg.norm(n, axis=1)
    return n / np.maximum(a[:, None], 1e-300), a / 2, q.mean(1)


def curvature(p, t):
    """三角化曲面的曲率（1/长度）：相邻三角形的夹角除以中心距离，取较大的 20%。凹面（内圆角、孔）为负。"""
    n, a, c = _tri(p, t)
    e = np.sort(np.r_[t[:, [0, 1]], t[:, [1, 2]], t[:, [2, 0]]], axis=1)
    own = np.tile(np.arange(len(t)), 3)
    o = np.lexsort((e[:, 1], e[:, 0]))
    e, own = e[o], own[o]
    k = np.flatnonzero((e[1:] == e[:-1]).all(1))
    if not len(k):
        return 0.0
    i, j = own[k], own[k + 1]
    ang = np.arccos(np.clip(np.einsum("ij,ij->i", n[i], n[j]), -1, 1))
    ed = p[e[k, 1]] - p[e[k, 0]]
    L = np.linalg.norm(ed, axis=1)
    d = c[j] - c[i]
    d = np.linalg.norm(d - ed * (np.einsum("ij,ij->i", d, ed) / np.maximum(L**2, 1e-300))[:, None], axis=1)
    good = (d > 1e-12) & (ang > 1e-4)
    if good.sum() < 1:
        return 0.0
    kap, w = ang[good] / d[good] / 1.5, L[good]                       # 重心在高的 1/3 处，所以除以 1.5
    out = (np.einsum("ij,ij->i", n[j] - n[i], c[j] - c[i])[good] * kap * w).sum()
    o = np.argsort(kap)
    cw = np.cumsum(w[o])
    return float(kap[o][np.searchsorted(cw, 0.8 * cw[-1])]) * (1 if out >= 0 else -1)


def inside(P, T, lo, hi, n=4000):
    """封闭曲面内部的随机点。"""
    import pyvista as pv
    import vtk
    rng = np.random.default_rng(5)
    poly = pv.PolyData(P, np.c_[np.full(len(T), 3), T].ravel()).clean()
    e = vtk.vtkSelectEnclosedPoints()
    out, k = [], 0
    e.Initialize(poly)
    while len(out) < n and k < 40:
        for x in lo + (hi - lo) * rng.random((n, 3)):
            if e.IsInsideSurface(x):
                out.append(x)
                if len(out) >= n:
                    break
        k += 1
    e.Complete()
    return np.array(out)


class Tets:
    """四面体数量估算：在体内撒点，按每点的局部尺寸积分。"""

    def __init__(self, P, T, F, items, want, b, grow, two):
        from scipy.spatial import cKDTree
        lo, hi = np.array(b["bbox"])
        rng = np.random.default_rng(7)
        fid = [f["face"] if two else f["id"] for f in items]
        T1 = T[np.isin(F, fid)]
        self.V, self.g, self.two = b["volume"], grow, two
        self.X = inside(P, T1, lo, hi)
        ok = np.isfinite(want)
        cls = np.round(np.log(np.where(ok, want, 1)) / math.log(1.15)).astype(int)
        self.w, self.d = [], []
        for c in np.unique(cls[ok]):
            j = [i for i in np.flatnonzero(ok & (cls == c))]
            t = T[np.isin(F, [fid[i] for i in j])]
            _, a, _ = _tri(P, t)
            m = int(np.clip(a.sum() / (0.5 * want[j].min()) ** 2, 200, 20000))
            k = rng.choice(len(t), m, p=a / a.sum())
            r, u = np.sqrt(rng.random((m, 1))), rng.random((m, 1))
            q = P[t[k]]
            y = (1 - r) * q[:, 0] + r * (1 - u) * q[:, 1] + r * u * q[:, 2]
            self.w.append(float(want[j].min()))
            self.d.append(cKDTree(y).query(self.X)[0])

    def __call__(self, h, s, lim):
        z = np.full(len(self.X), h)
        for w, d in zip(self.w, self.d):
            w = min(max(w * s, lim), h)
            z = np.minimum(z, w + self.g * np.maximum(d - w, 0))
        return self.V * np.mean(9.0 / z**3)


def gaps(case, info, body, behind=False, n=9):
    """每个面到同一流体域里对面壁的距离（中位数）：从面上撒点沿内法向射线。返回 面编号 -> 距离。
    behind 时往外射，量的是面背后那一片（翅片、隔板）有多厚；背后是空的就没有这一项。"""
    import pyvista as pv
    import vtk
    d = face_data(case)
    P, T, F = d["points"], d["tris"], d["face"]
    mine = [f for f in info["faces"] if body in f["bodies"] and f["name"] != "front_back"]
    keep = np.isin(F, [f["id"] for f in mine])
    flip = {f["id"]: f["bodies"][0] != body for f in mine}
    T, F = T[keep].copy(), F[keep]
    fl = np.array([flip[i] for i in F])
    T[fl] = T[fl][:, ::-1]
    nor, a, _ = _tri(P, T)
    poly = pv.PolyData(P, np.c_[np.full(len(T), 3), T].ravel())
    loc = vtk.vtkStaticCellLocator()
    loc.SetDataSet(poly)
    loc.BuildLocator()
    L = float(np.linalg.norm(np.ptp(P, axis=0)))
    rng = np.random.default_rng(3)
    t, x, pc, sub, cid = vtk.mutable(0.0), [0.0] * 3, [0.0] * 3, vtk.mutable(0), vtk.mutable(0)
    out, way = {}, 1 if behind else -1
    for f in mine:
        i = np.flatnonzero(F == f["id"])
        if not len(i) or not a[i].sum():
            continue
        k = i[rng.choice(len(i), n, p=a[i] / a[i].sum())]
        r, s = np.sqrt(rng.random((n, 1))), rng.random((n, 1))
        q = P[T[k]]
        p = (1 - r) * q[:, 0] + r * (1 - s) * q[:, 1] + r * s * q[:, 2]
        hit = []
        for j in range(n):
            if loc.IntersectWithLine(p[j] + way * nor[k[j]] * 1e-5 * L, p[j] + way * nor[k[j]] * 2 * L, 1e-9 * L, t, x, pc, sub, cid):
                hit.append(float(np.linalg.norm(np.array(x) - p[j])))
        if hit:
            out[f["id"]] = float(np.median(hit))
    return out


def perimeter(p, t):
    e = np.sort(np.r_[t[:, [0, 1]], t[:, [1, 2]], t[:, [2, 0]]], axis=1)
    u, c = np.unique(e, axis=0, return_counts=True)
    b = u[c == 1]
    return float(np.linalg.norm(p[b[:, 0]] - p[b[:, 1]], axis=1).sum())


def plan(case, info, spec, body, quality="medium", base=None, max_level=6):
    """返回 {size, faces: {面编号: 尺寸}, external, body_box}。尺寸都是几何单位。"""
    from .. import spec as S
    two = info["dim"] != "3d"
    b = next(x for x in info["bodies"] if x["name"] == body)
    solid = b["kind"] == "solid"
    q = (QT if spec["physics"] == "heat" else QS)[quality] if solid else Q[quality]
    if two and solid:                                                 # 二维单元便宜，划密一些。孔边太粗时应力峰值会随网格跳动 3%
        q = {**q, "turn": 3.3 * q["turn"], "base": 3 * q["base"], "long": 2 * q["long"], "strip": 2 * q["strip"]}
    elif two:
        q = {**q, "turn": 1.8 * q["turn"], "base": 1.7 * q["base"], "body": 1.7 * q["body"], "gap": 1.6 * q["gap"], "budget2": 2 * q["budget2"]}
    lo, hi = np.array(b["bbox"])
    ext = (hi - lo)[: 2 if two else 3]
    d = face_data(case)
    P, T, F = d["points"], d["tris"], d["face"]
    items = [f for f in (info["edges"] if two else info["faces"]) if body in f["bodies"]]
    bs = S.body_size(info, spec) if b["kind"] == "fluid" else None
    external = bool(bs and (bs[1] or any(x["type"] == "freestream" for x in spec["boundaries"].values())))
    inside = np.zeros(len(items), bool)
    if bs:
        a0, b0 = bs[0]
        for i, f in enumerate(items):
            u, v = np.array(f["bbox"])[:, : len(a0)]
            inside[i] = np.all(u > a0 - 1e-6 * ext.max()) and np.all(v < b0 + 1e-6 * ext.max())
    gap = gaps(case, info, body)
    # 对称面、周期面不是真的壁面：两面之间只有薄薄一片时，不需要按窄缝加密，这个方向也不用来定整体尺寸
    cut = {n for n, x in spec["boundaries"].items() if x["type"] in ("symmetry", "periodic")}
    if not two:
        flat = lambda a, v: {f["name"] for f in items if abs(f["bbox"][0][a] - f["bbox"][1][a]) < 1e-5 * ext.max() and abs(f["center"][a] - v) < 1e-5 * ext.max()}
        thin = [a for a in range(3) if (u := flat(a, lo[a])) and (v := flat(a, hi[a])) and u | v <= cut and ext[a] < 0.5 * np.median(ext)]
        slab = min(ext[thin]) if len(thin) == 1 else None
    else:
        slab = None
    if slab:
        ext = np.delete(ext, thin)
    want, most = np.full(len(items), np.inf), np.full(len(items), np.inf)          # most：整体放粗时也不能超过的尺寸
    for i, f in enumerate(items):
        fid = f["face"] if two else f["id"]
        if slab and f["name"] in cut:
            continue
        tt = T[F == fid]
        if not len(tt):
            continue
        u, inv = np.unique(tt, return_inverse=True)
        p, t = P[u], inv.reshape(-1, 3)
        k = curvature(p, t)
        if abs(k) * ext.max() > 0.5:
            soft = 0.55 if solid and (k > 0) == (f["bodies"][0] == body) else 1.0     # 固体的外圆角没有应力集中，少分几格
            want[i] = min(want[i], 2 * math.pi / abs(k) / q["turn"] / soft)
        if two:
            want[i] = min(want[i], max(f["length"] / ({"coarse": 3, "medium": 5, "fine": 8}[quality] if not solid else 2 * q["strip"]), 1e-3 * ext.max()))
        else:
            per = perimeter(p, t)
            if per:
                want[i] = min(want[i], 2 * f["area"] / per / q["strip"])
        g = gap.get(fid)
        if g:
            want[i] = min(want[i], g / q["gap"])
    if external:
        L = float((bs[0][1] - bs[0][0]).max())
        h = min(float(ext.min()) / q["base"], 3.0 * L)
        want[inside] = np.minimum(want[inside], L / q["body"])
    else:
        h = float(ext.min()) / q["base"] if not solid else float(max(ext.min() / q["base"], ext.max() / q["long"]))
        h = min(h, ext.max() / 10)
        row = (info.get("blades") or {}).get(body)
        if row:                                                       # 叶片通道：外形很大，流道可能很窄，按流道的平均宽度、高度定
            at = lambda *k: [i for i, f in enumerate(items) if f["name"] in [n for x, n in row["names"].items() if x.split("_")[0] in k]]
            A = lambda *k: sum(items[i]["area"] for i in at(*k))
            h = min(h, min(b["volume"] / A("per1"), 2 * b["volume"] / A("hub", "shroud")) / q["base"])
            thick = gaps(case, info, body, behind=True, n=99)
            for i in at("hub", "shroud"):                             # 只看窄不窄：流道线拐弯处很小的圆角，不代表整个面
                want[i] = gap.get(items[i]["id"], np.inf) / q["gap"]
            for i in at("blade"):                                     # 叶片厚度方向要有几格，不然形状就走样了
                want[i] = min(want[i], thick.get(items[i]["id"], np.inf) / {"coarse": 3.5, "medium": 5, "fine": 8}[quality])
                most[i] = gap.get(items[i]["id"], np.inf) / 3.2       # 叶尖间隙里不到三格时，有的地方会被堵死
        if want.min() < h and not solid:                              # 主体尺寸不比最密处大太多
            h = min(h, max(np.quantile(want[np.isfinite(want)], 0.25) * 4 if np.isfinite(want).any() else h, h / 3))
    if slab:
        h = min(h, 1.5 * float(slab))                                 # 单元不能太扁
    if base:
        h = float(base)
    for i, f in enumerate(items if not two else []):                  # 弯的周期面密一级，转过去以后两侧的面才对得严
        if f["name"] in cut and f["kind"] != "plane" and spec["boundaries"][f["name"]]["type"] == "periodic":
            want[i] = min(want[i], 0.55 * h)
            pair = spec["boundaries"][f["name"]].get("pair")          # 两侧要一样密
            both = [j for j, g in enumerate(items) if g["name"] in (f["name"], pair)]
            want[both] = want[both].min()
    want = np.clip(want, h / 2**max_level, h)
    if (info.get("blades") or {}).get(body):                          # 网格只能逐级减半：取最接近的一级。总是往密里取的话，单元全花在叶尖间隙里
        want = h / 2 ** np.round(np.log2(h / want))
    area = np.array([f["length"] if two else f["area"] for f in items])
    vol = b["volume"] / (b["bbox"][1][2] - b["bbox"][0][2]) if two else b["volume"]
    cap = q["budget2" if two else "budget"]
    tet = solid and not two
    m = spec.get("mesh") or {}
    layers = 0 if m.get("layers", "auto") in (False, 0, None) else {"coarse": 2, "medium": 4, "fine": 7}[quality]
    wall = np.array([0 if f["name"] in cut and spec["boundaries"][f["name"]]["type"] == "periodic" else 1 for f in items])
    est = Tets(P, T, F, items, want, b, max((spec.get("mesh") or {}).get("growth", 1.2), 1.05) - 1, two) if tet else None

    def count(s):
        hh, w = h * (1 if base else s), np.minimum(np.maximum(want * s, h * s / 2**max_level), most)
        if tet:
            return est(hh, s, h * s / 2**max_level)
        if two:
            return vol / hh**2 + (area * 5 * np.maximum(1 / w - 1 / hh, 0)).sum()
        e = hh / 2 ** np.ceil(np.maximum(np.log2(hh / w) - 0.15, 0))   # snappy 只能逐级减半，实际尺寸比想要的更密
        return vol / hh**3 + (area * (4 + layers * wall) * np.maximum(1 / e**2 - 0.5 / hh**2, 0)).sum()
    if np.isfinite(most).any():                                       # 叶尖间隙里的单元省不掉，不占预算
        cap += (area * (4 + layers) / most**2).sum()
    s = 1.0
    while count(s) > cap and s < 64:                                  # 超预算就整体放粗
        s *= 1.1
    cells = int(count(s))
    h = h * (1 if base else s)
    want = np.minimum(np.minimum(want * s, h), most)
    return {"size": h, "faces": {(i if two else items[i]["id"]): float(w) for i, w in enumerate(want)} if not two else {info["edges"].index(items[i]): float(w) for i, w in enumerate(want)},
            "external": external, "body_box": [x.tolist() for x in bs[0]] if external else None, "body_cell": L / q["body"] * s if external else None, "coarsened": s if s > 1.05 else None, "estimate": cells}
