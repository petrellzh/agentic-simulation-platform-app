"""三维结果视图：表面、切面、等值面、流线、箭头、变形。打包成二进制给网页，也用来离屏出图。

一个视图用一个字典描述：
  field    场名，如 T、U、U.x、p、mises；不写就只画形状
  time     第几帧（默认最后一帧）
  faces    要画的面名列表；"walls"（默认，壁面和固体表面）、"all"、"none"
  slices   [{"axis": "x", "at": 坐标}] 或 [{"normal": [..], "origin": [..]}]，坐标用几何单位
  iso      [{"field": 场名, "value": 值}]，等值面用 field 着色
  stream   {"n": 60, "from": 面名 或 {"center": [..], "radius": r} 或 {"line": [a, b]}}
  arrows   {"n": 600}：在切面（二维是整个平面）上画速度箭头
  cloud    颗粒群的名字（或 true）：画出颗粒，可以是 {"name": 颗粒群, "field": 量}
  deform   true 时带上位移，前端可以放大显示
  cells    true 时按单元值上色，不在单元之间插值（和 Fluent 里取消 Node Values 一样）
"""
from __future__ import annotations

import math

import numpy as np

from ..config import SimError
from ..pack import pack
from .data import Frame, Result, when
from .quantities import COMP, WALL

def colormap(q, c, lo, hi):
    """按量的性质选配色：温度用热色，有正有负的量用正负色（以零为中心），其余用连续色。返回 (配色名, 下限, 上限)。"""
    if (q.signed or c is not None) and lo < 0 < hi and min(-lo, hi) > 0.12 * max(-lo, hi):
        m = max(-lo, hi)
        return "diverging", -m, m
    return ("heat" if q.unit in ("℃", "K") else "viridis"), lo, hi


def default_faces(r: Result, want, field=None):
    """返回 [(部件, [面名])]。接触面有两侧，优先画固体一侧；只有流体侧才有的量（y+、剪应力）画流体一侧。"""
    out = []
    F = r.F
    wet = field and F[field].where == "s" and not any(field in p.F for p in r.parts if p.kind != "fluid")
    for p in r.parts:
        if want in (None, "walls"):
            n = [k for k in p.patches if p.kind == "structure" or (p.wet(field, k) if wet and field in p.F else p.patches[k]["type"] in WALL)]
            flat = [k for k, q in p.patches.items() if p.kind != "structure" and q["type"] in ("empty", "wedge")]
            if flat and not wet:                                      # 不在 xy 平面上的二维网格：看前后面
                n = flat
            elif not n and p.kind != "structure" and not any(q["type"] in WALL for q in p.patches.values()):
                n = list(p.patches)                                   # 一个壁面也没有（如周期边界的盒子）
            if any(q.kind != "fluid" for q in r.parts) and (p.kind == "fluid") != bool(wet):
                n = [k for k in n if "_to_" not in k or p.kind != "fluid" and not any(q.kind == "fluid" and q.pick([k]) for q in r.parts)]
        elif want == "all":
            n = list(p.patches)
        elif want == "none" or want == []:
            n = []
        else:
            n = p.pick(want)
        if n:
            out.append((p, n))
    if want not in (None, "walls", "all", "none", []):
        bad = [w for w in ([want] if isinstance(want, str) else want) if not any(p.pick([w]) for p in r.parts)]
        if bad:
            raise SimError(f"没有面 {'、'.join(bad)}。现有：{'、'.join(r.faces())}")
        done, keep = set(), []
        for p, n in sorted(out, key=lambda x: (x[0].kind == "fluid") != bool(wet)):  # 同一个接触面只画一次
            n = [k for k in n if frozenset(k.split("_to_")) not in done]
            done |= {frozenset(k.split("_to_")) for k in n}
            if n:
                keep.append((p, n))
        out = keep
    return out


def plane(r: Result, s):
    lo, hi = np.array(r.info["bbox"])
    if s.get("normal"):
        n = np.array(s["normal"], float)
        o = np.array(s.get("origin", (lo + hi) / 2), float)
        return n / np.linalg.norm(n), o
    ax = "xyz".index(str(s.get("axis", "z")).lower()[-1])
    n = np.eye(3)[ax]
    o = (lo + hi) / 2
    if s.get("at") is not None:
        o[ax] = float(s["at"])
    if not lo[ax] - 1e-9 <= o[ax] <= hi[ax] + 1e-9:
        raise SimError(f"切面位置 {o[ax]:g} 不在计算域内，{'xyz'[ax]} 的范围是 {lo[ax]:.4g} 到 {hi[ax]:.4g} {r.unit}")
    o[ax] = np.clip(o[ax], lo[ax] + 1e-6 * (hi - lo)[ax], hi[ax] - 1e-6 * (hi - lo)[ax])
    return n, o


class Scene:
    """把各种图元攒起来，最后一起打包。"""

    def __init__(self, r: Result, q: dict):
        self.r, self.q = r, q
        self.i = r._t(when(q))
        self.groups, self.P, self.N, self.T, self.V, self.G, self.L, self.D = [], [], [], [], [], [], [], []
        self.off, self.extra, self.note = 0, {}, []
        self.f, self.c = r._split(q["field"]) if q.get("field") else (None, None)
        self.known, self.cellwise = r.fields(), bool(q.get("cells"))

    def add(self, name, part, kind, P, T, V=None, N=None, L=None, D=None):
        if not len(T):
            return
        k = len(self.groups)
        self.groups.append({"name": name, "part": part, "kind": kind, "tris": int(len(T)), "colored": V is not None})
        self.P.append(np.asarray(P, float)), self.T.append(np.asarray(T) + self.off)
        self.V.append(np.full(len(P), np.nan) if V is None else np.asarray(V, float))
        self.N.append(np.zeros_like(P) if N is None else N)
        self.D.append(np.zeros_like(P) if D is None else D)
        self.G.append(np.full(len(P), k))
        if L is not None and len(L):
            self.L.append(np.asarray(L) + self.off)
        self.off += len(P)

    def surfaces(self):
        r = self.r
        if r.dim != "3d":                                             # 二维：整个平面就是图
            return self.planar()
        for p, names in default_faces(r, self.q.get("faces"), self.f):
            key, f = r.key(p, self.i), self.f if self.f in p.F else None
            for g in p.surface([n for n in names if n in p.patches], f, key, self.cellwise):
                v = None if g["values"] is None else r.scalar(g["values"], self.c)
                if v is not None and p.F[f].where == "s" and p.kind != "structure" and not p.wet(f, g["name"]):
                    v = None
                self.add(g["name"], p.name, "surface", g["points"], g["tris"], v, g["normals"], g["rim"], g.get("disp") if self.q.get("deform", True) else None)

    def planar(self):
        r = self.r
        want = self.q.get("parts")
        for p in r.parts:
            if want and p.name not in want:
                continue
            key, f = r.key(p, self.i), self.f if self.f in p.F else None
            if f and p.F[f].where == "s":
                if p.kind != "structure":
                    self.band(p)
                f = None
            if p.kind == "structure":
                for g in p.surface(None, f, key):
                    self.add(g["name"], p.name, "plane", g["points"] * [1, 1, 0], g["tris"], None if f is None else r.scalar(g["values"], self.c), None, g["rim"], g.get("disp"))
                continue
            if r.struct is not None and p.kind == "solid":
                continue
            s = self.mid(p, key, [f] if f else [])
            self.add(p.name, p.name, "plane", s["_p"], s["_tri"], None if f is None else r.scalar(s[f], self.c), None, s["_rim"])

    def mid(self, p, key, fields):
        """二维网格的中面：直接用前面那一侧的面，比切一刀快，也没有插值误差。"""
        p.use(key)
        M, ids = p.M, p.front()
        off, lab = M["off"], M["lab"]
        m = off[ids + 1] - off[ids]
        st = np.r_[0, np.cumsum(m)[:-1]]
        k = np.arange(m.sum()) - np.repeat(st, m)
        v = lab[k + np.repeat(off[ids], m)]
        u, loc = np.unique(v, return_inverse=True)
        f = np.repeat(np.arange(len(ids)), m)
        j = np.flatnonzero((k >= 1) & (k + 1 < m[f]))
        T = np.c_[loc[j - k[j]], loc[j], loc[j + 1]]
        nx = np.where(k + 1 == m[f], np.arange(len(k)) - k, np.arange(len(k)) + 1)
        e = np.sort(np.c_[loc, loc[nx]], axis=1)
        _, a, c = np.unique(e, axis=0, return_index=True, return_counts=True)
        P = p.pts(key)[u] / self.r.scale
        rim = e[a[c == 1]]
        if self.cellwise and fields:                                  # 每个单元一个颜色：点不共用
            own = M["owner"][ids][f]
            at = np.zeros(len(u), int)
            at[loc] = np.arange(len(loc))
            return {"_p": P[loc] * [1, 1, 0], "_tri": np.c_[j - k[j], j, j + 1], "_rim": at[rim], **{x: p.get(x, key)[0][own] for x in fields}}
        return {"_p": P * [1, 1, 0], "_tri": T, "_rim": rim, **{x: p.nodal(x, key)[u] for x in fields}}

    def slices(self):
        r = self.r
        if r.dim != "3d":
            return
        for s in self.q.get("slices") or []:
            n, o = plane(r, s)
            o = o + n * 3.1e-6 * float(np.ptp(np.array(r.info["bbox"]), axis=0).max())        # 错开一点点，免得切面正好贴着一层网格面
            for p in r.parts:
                f = self.f if self.f in p.F and p.F[self.f].where == "v" else None
                if self.f and not f and not s.get("shape"):
                    continue
                key = r.key(p, self.i)
                c = p.grid(key, [f] if f else []).slice(normal=n, origin=o, generate_triangles=True)
                if not c.n_points:
                    continue
                T = c.regular_faces if c.is_all_triangles else c.triangulate().regular_faces
                v = None if f is None else r.scalar(np.asarray(c.point_data[f]), self.c)
                e = np.sort(np.r_[T[:, [0, 1]], T[:, [1, 2]], T[:, [2, 0]]], axis=1)
                _, a, k = np.unique(e, axis=0, return_index=True, return_counts=True)
                self.add("切面", p.name, "slice", np.asarray(c.points), T, v, np.tile(n, (c.n_points, 1)), e[a[k == 1]])

    def isos(self):
        r = self.r
        for s in self.q.get("iso") or []:
            a, c = r._split(s.get("field") or self.q.get("field"))
            name = r.F[a].label
            if r.F[a].where == "s":
                raise SimError(f"{name}只在壁面上有，不能做等值面")
            for p in r.parts:
                if a not in p.F:
                    continue
                key = r.key(p, self.i)
                f = self.f if self.f and self.f in p.F and p.F[self.f].where == "v" else None
                g = p.grid(key, [a, *([f] if f and f != a else [])])
                g.point_data["_v"] = r.scalar(np.asarray(g.point_data[a]), c)
                k = g.contour([float(s["value"])], scalars="_v")
                if not k.n_points:
                    self.note.append(f"{p.name} 里没有 {name} = {s['value']} 的地方")
                    continue
                k = k.triangulate()
                k = k.compute_normals(split_vertices=False, consistent_normals=False) if r.dim == "3d" and k.n_cells else k
                if r.dim != "3d":
                    self._lines(k)
                    continue
                v = r.scalar(np.asarray(k.point_data[f]), self.c) if f else None
                self.add(f"{name} = {s['value']}", p.name, "iso", np.asarray(k.points), k.regular_faces, v, np.asarray(k.point_data["Normals"]))

    def band(self, p):
        """二维里只在壁面上有的量：沿壁面画一条带颜色的粗线。"""
        from . import plots
        name = f"{self.f}.{self.known[self.f]['comps'][self.c]}" if self.c is not None else self.f
        n = [k for k, q in p.patches.items() if q["n"] and p.wet(self.f, k)]
        try:
            got = plots.faces(self.r, [name], n, self.i) if n else []
        except SimError:
            return
        for q in got:
            X, v = q["x"] * [1, 1, 0], np.asarray(q["v"][name], float)
            if q["loop"]:
                X, v = np.r_[X, X[:1]], np.r_[v, v[:1]]
            if len(X) > 1:
                for k, a in (("bp", X), ("bv", v), ("bn", len(X))):
                    self.extra.setdefault(k, []).append(a)

    def _lines(self, k):
        k = k.strip() if hasattr(k, "strip") else k
        seg = [np.asarray(k.points)[c] for c in _cells(k.lines)]
        self._curve(seg, [np.full(len(s), np.nan) for s in seg], None)

    def _curve(self, pts, val, tim):
        """曲线（流线、等值线）。"""
        x = self.extra
        for P, V, t in zip(pts, val, tim or [None] * len(pts)):
            x.setdefault("lp", []).append(P)
            x.setdefault("lv", []).append(V)
            x.setdefault("lt", []).append(np.zeros(len(P)) if t is None else t)
            x.setdefault("ln", []).append(len(P))

    def seeds(self, p, s, key):
        import pyvista as pv
        rng, n = np.random.default_rng(11), int(min(max(s.get("n", 60), 1), 1500))
        src = s.get("from")
        two = self.r.dim != "3d"
        z = p.grid(key).center[2]
        if isinstance(src, dict) and src.get("line"):
            a, b = (np.r_[np.array(x, float), 0, 0][:3] for x in src["line"])
            X = a + np.linspace(0, 1, n)[:, None] * (b - a)
        elif isinstance(src, dict):
            c, R = np.r_[np.array(src["center"], float), 0, 0][:3], float(src.get("radius", 1))
            d = rng.normal(size=(n, 3))
            X = c + d / np.linalg.norm(d, axis=1)[:, None] * R * rng.random((n, 1)) ** (1 / 3)
        else:
            bc = self.r.spec["boundaries"]
            names = p.pick(src) if src else [k for k in p.patches if (bc.get(k) or {}).get("type") in ("inlet", "freestream")] or inflow(p, key) or [k for k in p.patches if (bc.get(k) or {}).get("type") == "opening"]
            if src and not names:
                raise SimError(f"没有面 {src}。现有：{'、'.join(p.patches)}")
            if names and not all((bc.get(k) or {}).get("type") == "wall" for k in names):
                fc, Sf, _ = p.on(None, names, key)
                A = np.linalg.norm(Sf, axis=1)
                if two:                                               # 沿入口均匀分布
                    o = np.argsort(fc[:, 1] + fc[:, 0] * 1e-3)
                    cum = np.cumsum(A[o])
                    k = o[np.searchsorted(cum, (np.arange(n) + 0.5) / n * cum[-1])]
                else:
                    k = rng.choice(len(fc), n, p=A / A.sum())
                X = (fc[k] - Sf[k] / A[k][:, None] * 1e-3 * self.r.scale * np.ptp(self.r.info["bbox"], axis=0).max()) / self.r.scale
            else:                                                     # 封闭腔：在体内撒点
                cc, V = p.geo(key)[2:]
                X = cc[rng.choice(len(cc), n, p=np.maximum(V, 0) / np.maximum(V, 0).sum())] / self.r.scale
        if two:
            X[:, 2] = z
        return pv.PolyData(X)

    def streams(self):
        s = self.q.get("stream")
        if not s:
            return
        s = {} if s is True else s
        r = self.r
        for p in r.foam:
            w = speed(p, s)
            if not w:
                continue
            key = r.key(p, self.i)
            f = self.f if self.f in p.F and p.F[self.f].where == "v" else w
            g = p.grid(key, list({w, f}))
            U = np.nan_to_num(np.asarray(g.point_data[w])) / r.scale               # 几何单位每秒，积分时间才是真实时间
            if r.dim != "3d":
                U = U * [1, 1, 0]
            g.point_data["vel"] = U
            L = float(np.linalg.norm(np.ptp(np.array(r.info["bbox"])[:, : 3 if r.dim == "3d" else 2], axis=0)))
            k = g.streamlines_from_source(self.seeds(p, s, key), vectors="vel", integration_direction=s.get("direction", "both"), max_length=float(s.get("length", 4)) * L, initial_step_length=0.2, max_step_length=0.5, terminal_speed=1e-9 * L, max_steps=6000, compute_vorticity=False)
            if not k.n_points:
                self.note.append("没有画出流线，换一个起点试试")
                continue
            X, V, t = np.asarray(k.points), r.scalar(np.asarray(k.point_data[f]), self.c if f == self.f else None), np.asarray(k.point_data["IntegrationTime"])
            if self.f and f != self.f:                                # 要看的量在流体内部没有：流线不上色
                V = np.full(len(X), np.nan)
            pts, val, tim = [], [], []
            for c in _cells(k.lines):
                if len(c) < 3:
                    continue
                d = np.r_[0, np.cumsum(np.linalg.norm(np.diff(X[c], axis=0), axis=1))]
                if d[-1] < 1e-3 * L:
                    continue
                m = int(np.clip(len(c), 12, 220))                     # 每条线最多 220 个点，按弧长均匀取
                u = np.linspace(0, d[-1], m)
                pts.append(np.stack([np.interp(u, d, X[c, j]) for j in range(3)], 1))
                val.append(np.interp(u, d, V[c]))
                tim.append(np.interp(u, d, t[c]))
            if r.dim != "3d":
                pts = [q * [1, 1, 0] for q in pts]
            self._curve(pts, val, tim)
            if not self.f:
                self.f, self.c = w, None

    def arrows(self):
        a = self.q.get("arrows")
        if not a:
            return
        r, n = self.r, int(min((a if isinstance(a, dict) else {}).get("n", 500), 6000))
        import pyvista as pv
        X, U, h = [], [], 0.0
        lo, hi = np.array(r.info["bbox"])
        two = r.dim != "3d"
        cuts = [(np.array([0, 0, 1.0]), (lo + hi) / 2)] if two else [plane(r, s) for s in self.q.get("slices") or [{"axis": "z"}]]
        for p in r.foam:
            w = speed(p, a if isinstance(a, dict) else {})
            if not w:
                continue
            g = p.grid(r.key(p, self.i), [w])
            b = np.array(g.bounds).reshape(3, 2)
            for nor, o in cuts:                                       # 平面上均匀布点，再插值
                e1 = np.cross(nor, [0, 0, 1.0] if abs(nor[2]) < 0.9 else [0, 1.0, 0])
                e1 /= np.linalg.norm(e1)
                e2 = np.cross(nor, e1)
                C = np.array([[b[0, i], b[1, j], b[2, k]] for i in (0, 1) for j in (0, 1) for k in (0, 1)]) - o
                u, v = C @ e1, C @ e2
                w1, w2 = np.ptp(u), np.ptp(v)
                h = max(h, math.sqrt(w1 * w2 / n))
                A, B = np.meshgrid(np.arange(u.min() + h / 2, u.max(), h), np.arange(v.min() + h / 2, v.max(), h))
                Y = o + A.ravel()[:, None] * e1 + B.ravel()[:, None] * e2
                if two:
                    Y[:, 2] = b[2].mean()
                q = pv.PolyData(Y).sample(g)
                ok = np.asarray(q["vtkValidPointMask"]).astype(bool)
                vec = np.asarray(q[w])[ok]
                X.append(Y[ok] * ([1, 1, 0] if two else 1)), U.append(vec * ([1, 1, 0] if two else 1))
        if not X or not sum(map(len, X)):
            return
        X, U = np.concatenate(X), np.concatenate(U)
        self.extra["ap"], self.extra["au"], self.extra["ah"] = X, U, h

    def clouds(self):
        """颗粒：位置、颜色、大小（按粒径）。"""
        c = self.q.get("cloud")
        if not c:
            return
        r = self.r
        all_ = r.clouds()
        if not all_:
            raise SimError("结果里没有颗粒")
        c = c if isinstance(c, dict) else {"name": c}
        name = c.get("name") if isinstance(c.get("name"), str) else next(iter(all_))
        if name not in all_:
            raise SimError(f"没有颗粒群 {name}。现有：{'、'.join(all_)}")
        F = all_[name]["fields"]
        f = c.get("field")
        if not f and "d" in F:                                        # 不指定时按粒径，粒径都一样就按速度
            d = r.particles(name, self.i, ["d"])["d"]
            f = "d" if len(d) and np.ptp(d) > 0.01 * np.max(np.abs(d)) or "U" not in F else "U"
        f = f or ("U" if "U" in F else next(iter(F), None))
        if f and f.partition(".")[0] not in all_[name]["fields"]:
            raise SimError(f"颗粒群 {name} 没有量 {f}。现有：{'、'.join(all_[name]['fields'])}")
        q = r.particles(name, self.i, [x for x in {f, "d" if "d" in all_[name]["fields"] else None} if x])
        X, n = q["x"], len(q["x"])
        i = np.arange(n) if n <= 60000 else np.random.default_rng(3).choice(n, 60000, replace=False)
        if n > 60000:
            self.note.append(f"一共 {n} 个颗粒，只画其中 60000 个")
        if not n:
            self.note.append("这个时刻还没有颗粒")
        v = q[f][i] if f and n else np.full(len(i), np.nan)
        d = all_[name]["fields"].get((f or "").partition(".")[0], {"label": "", "unit": ""})
        size = q["d"][i] / r.scale if "d" in q and n else np.zeros(len(i))
        self.extra.update(cp=X[i], cv=v, cs=size, cloud={"name": name, "count": n, "field": f, "label": d["label"], "unit": d["unit"]})

    def build(self):
        """返回 (说明, 数组)。"""
        r = self.r
        self.surfaces(), self.slices(), self.isos(), self.streams(), self.arrows(), self.clouds()
        cat = lambda a, d=3: np.concatenate(a) if a else np.zeros((0, d) if d > 1 else 0)
        V = cat(self.V, 1)
        meta = {"kind": "result", "unit": r.unit, "dim": r.dim, "bbox": r.info["bbox"], "groups": self.groups, "frame": self.i, "frames": len(r.times), "label_time": r.frames()[self.i]["label"], "notes": self.note}
        x = self.extra
        shown = [v for v in (V[np.isfinite(V)], *[np.asarray(q)[np.isfinite(q)] for q in x.get("lv", []) + x.get("bv", [])]) if len(v)]
        if self.f:
            d = self.known[self.f]
            name = f"{self.f}.{d['comps'][self.c]}" if self.c is not None else self.f
            meta.update(field=name, label=r.title(self.f, self.c), field_unit=d["unit"], range=span(r, name))
            if shown:
                v = np.concatenate(shown)
                lo, hi = np.percentile(v, [0, 100])
                a, b = np.percentile(v, [1, 99])
                meta.update(shown=[float(lo), float(hi)], robust=[float(a), float(b)])
            else:
                meta["shown"] = meta["robust"] = meta["range"]
                self.note.append(f"{d['label']}在当前显示的内容上没有值" + ("，它只在壁面上有" if d["surface"] else ""))
            if x.get("bp"):
                self.note.append(f"{d['label']}只在壁面上有，画成了壁面上的彩色粗线；数值沿壁面的变化看曲线图")
            meta["cmap"], *meta["clim"] = colormap(r.F[self.f], self.c, *meta["shown"])
        arr = {"position": cat(self.P), "normal": cat(self.N), "index": cat(self.T).astype(np.uint32), "value": V, "group": cat(self.G, 1).astype(np.uint32), "lines": cat(self.L, 2).astype(np.uint32)}
        D = cat(self.D)
        if len(D) and np.abs(D).max() > 0:
            m = float(np.linalg.norm(D, axis=1).max())
            L = float(np.linalg.norm(np.ptp(np.array(r.info["bbox"]), axis=0)))
            an = r.run.get("analysis")
            meta.update(disp_max=m, auto_scale=nice(0.08 * L / m, 0 if an in ("modal", "buckling") else 1) if not r.moving and (m < 0.02 * L or an in ("modal", "buckling", "harmonic")) else 1.0)
            arr["disp"] = D
        if x.get("lp"):
            arr.update(line_position=np.concatenate(x["lp"]), line_value=np.concatenate(x["lv"]), line_time=np.concatenate(x["lt"]), line_count=np.array(x["ln"], np.uint32))
        if x.get("bp"):
            arr.update(band_position=np.concatenate(x["bp"]), band_value=np.concatenate(x["bv"]), band_count=np.array(x["bn"], np.uint32))
        if "ap" in x:
            arr.update(arrow_position=x["ap"], arrow_vector=x["au"])
            meta["arrow_spacing"] = x["ah"]
        if x.get("cp") is not None:
            arr.update(point_position=x["cp"], point_value=x["cv"], point_size=x["cs"])
            meta["cloud"] = x["cloud"]
            if not self.f and x["cloud"].get("field"):
                v = x["cv"][np.isfinite(x["cv"])]
                lo, hi = (float(v.min()), float(v.max())) if len(v) else (0.0, 1.0)
                meta.update(label=x["cloud"]["label"], field_unit=x["cloud"]["unit"], range=[lo, hi], shown=[lo, hi], robust=[lo, hi], cmap="viridis", field=x["cloud"]["field"])
        # 有切面、流线这些内部内容时，外表面默认画成半透明
        meta["opacity"] = float(self.q["opacity"]) if self.q.get("opacity") is not None else 0.14 if r.dim == "3d" and self.q.get("faces") in (None, "walls", "all") and (any(g["kind"] != "surface" for g in self.groups) or "lp" in x or "ap" in x or "cp" in x) else 1.0
        return meta, arr


def inflow(p, key):
    """自由算例没有写哪个面是进口：看流量，流进来的就是。"""
    if p.res.physics != "openfoam" or not p.has("phi"):
        return []
    out = []
    for k, q in p.patches.items():
        if q["type"] not in ("empty", "wedge", *WALL):
            v = p.flux([k], key)
            if v.sum() < -0.5 * np.abs(v).sum() and np.abs(v).sum() > 0:
                out.append(k)
    return out


def speed(p, q):
    """流线和箭头用哪个速度场：指定的，或者 U；多相算例没有 U 时用第一个速度场。"""
    F = p.F
    w = q.get("by")
    if w:
        return w if w in F and F[w].n == 3 and F[w].where == "v" else None
    if p.kind != "fluid" or p.kind == "structure":
        return None
    return "U" if "U" in F else next((k for k, v in F.items() if v.n == 3 and v.where == "v" and k.startswith("U")), None)


def nice(x, low=1.0):
    """取整到 1、2、5 这样的倍数，不小于 low。"""
    if x <= low:
        return float(low or 1)
    e = 10 ** math.floor(math.log10(x))
    return float(next(k for k in (1, 2, 5, 10) if x / e <= k * 1.42) * e)


def _cells(a):
    """VTK 的 [n, i0, i1, ...] 列表拆成各条线。"""
    a, k = np.asarray(a), 0
    while k < len(a):
        yield a[k + 1:k + 1 + a[k]]
        k += a[k] + 1


def span(r: Result, field) -> list:
    """场的全局范围。瞬态取几帧估计，这样播放动画时颜色不会跳。"""
    def make():
        n = len(r.times)
        idx = sorted({n - 1} | ({n // 4, n // 2, 3 * n // 4} if n > 3 and (r.run.get("transient") or r.physics == "structure" and r.run.get("analysis") in ("static", "transient")) else set()))
        s = [r.stats(field, Frame(i)) for i in idx]
        return [min(x["min"] for x in s), max(x["max"] for x in s)]
    c = r.__dict__.setdefault("_spans", {})
    if field not in c:
        c[field] = make()
    return c[field]


def view(r: Result, q: dict) -> bytes:
    return pack(*Scene(r, q).build())
