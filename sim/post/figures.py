"""界面上“曲线和报表”页的后台：把一张图、一张表的设置变成能直接画的数据。

设置是一个字典：
  kind     xy / along / hist / time / fft / surface / volume / flux / force / area / section
  field    物理量，如 "Cp"、"U.x"
  at       位置的列表，每个位置是一条曲线或表里的一行，写法见 plots.py；面写 {"faces": ["wing"]}，点写 {"point": [x, y, z]}
  x        横坐标：x、y、z、s、r、angle、[a, b, c] 或另一个量
  frames   第几帧的列表，不写就是最后一帧
返回 {"items": [图或表, …]}，图的格式和 chart.js 一致。
"""
from __future__ import annotations

import math

import numpy as np

from ..config import SimError
from . import plots as P
from .data import Frame

KINDS = {"xy": "XY 曲线", "along": "沿程平均", "hist": "直方图", "time": "随时间变化", "fft": "频谱", "surface": "面积分", "volume": "体积分", "flux": "通量", "force": "受力", "area": "投影面积", "section": "截面内力"}
SHOW = 3000                                                           # 一条散点最多画这么多点，存 CSV 时给全部


def g(v, n=4):
    return f"{float(v):.{n}g}"


def nums(a, n=6):
    return [None if not math.isfinite(x) else float(f"{x:.{n}g}") for x in np.asarray(a, float).ravel().tolist()]


def at_of(r, a):
    """界面上的一个位置 -> (plots.sample 用的 at, 名字)。"""
    two = r.dim != "3d"
    p = lambda v: "(" + ", ".join(g(x) for x in list(v)[: 2 if two else 3]) + ")"
    a = a or {}
    if isinstance(a, str) or isinstance(a, list) and a and isinstance(a[0], str):
        a = {"faces": [a] if isinstance(a, str) else a}
    if a.get("faces"):
        return list(a["faces"]), a.get("name") or "、".join(a["faces"])
    if a.get("line"):
        return {"line": a["line"], "n": a.get("n") or 200}, a.get("name") or f"{p(a['line'][0])} → {p(a['line'][-1])}"
    if a.get("arc"):
        return {"arc": a["arc"], "n": a.get("n") or 360}, a.get("name") or f"圆弧 R = {g(a['arc']['radius'])}"
    if a.get("slice"):
        s = a["slice"]
        if s.get("axis") and s.get("at") is None:
            k = "xyz".index(s["axis"][-1])
            s = {**s, "at": (r.info["bbox"][0][k] + r.info["bbox"][1][k]) / 2}
        return {"slice": s}, a.get("name") or (f"{s['axis']} = {g(s['at'])}" if s.get("axis") else f"切面 {p(s['origin'])}")
    if a.get("iso"):
        return {"iso": a["iso"]}, a.get("name") or f"{r.title(*r._split(a['iso']['field']))} = {g(a['iso']['value'])}"
    if a.get("point"):
        return [float(x) for x in a["point"]], a.get("name") or p(a["point"])
    if a.get("part"):
        return None, a["part"]
    return None, a.get("name") or "整个计算域"


def places(r, q, default=None):
    at = q.get("at") or default or []
    if not at:
        raise SimError("先选位置：点“加位置”，选一个面、一条直线或者一个切面")
    return [at_of(r, a) for a in at]


def frames(r, q):
    f = [int(i) for i in q.get("frames") or []]
    n = len(r.times)
    f = [i for i in f if -n <= i < n]
    return [Frame(i % n) for i in f] or [r._t(None)]


def _names(rows):
    """一组 (位置名, 时刻名)：只留下有区别的部分。"""
    a, b = {x for x, _ in rows}, {y for _, y in rows}
    return ["，".join(k for k, on in ((x, len(a) > 1 or len(b) < 2), (y, len(b) > 1)) if on and k) for x, y in rows]


def chart(title, series, x, y, kind="line", note="", **kw):
    if len(series) > 8:
        raise SimError(f"一张图最多画 8 条线，现在有 {len(series)} 条。去掉几个位置或时刻")
    return {"type": "chart", "title": title, "kind": kind, "x": x, "y": y, "series": series, "refs": [], "note": note, **kw}


def table(title, columns, rows, note=""):
    return {"type": "table", "title": title, "columns": columns, "rows": rows, "note": note}


def _series(name, c, full):
    x, y = np.asarray(c["x"], float), np.asarray(c["y"], float)
    n = len(x)
    if c.get("kind") == "scatter" and not full and n > SHOW:
        k = np.sort(np.random.default_rng(0).choice(n, SHOW, replace=False))
        x, y = x[k], y[k]
    return {"name": name, "x": nums(x, 7), "y": nums(y), **({"points": True} if c.get("kind") == "scatter" else {})}, n


def xy(r, q, full):
    f, rows, S, big, one = q["field"], [], [], 0, None
    fr = frames(r, q)
    lab = r.frames()
    for i in fr:
        for at, name in places(r, q):
            c = P.xy(r, f, at, q.get("x") or None, i, center=q.get("center"), axis=q.get("axis"), bins=q.get("bins") or None, limit=10**9)
            for k in c if isinstance(c, P.Curves) else [c]:
                rows.append((k["name"] or name if isinstance(c, P.Curves) else name, lab[i]["label"] if len(fr) > 1 else ""))
                if one and k["x_label"] != one["x_label"]:
                    raise SimError("这几个位置的横坐标不是同一种，给它们选同一个横坐标")
                one = one or k
                s, n = _series("", k, full)
                big = max(big, n if len(s["x"]) < n else 0)
                S.append(s)
                if q.get("band") and "low" in k:
                    for m, z in (("low", "最小"), ("high", "最大")):
                        S.append({"name": z, "x": nums(k["x"], 7), "y": nums(k[m]), "dash": True})
                        rows.append((f"{name} {z}", rows[-1][1]))
    for s, n in zip(S, _names(rows)):
        s["name"] = n or one["label"]
    if not any(v is not None for s in S for v in s["y"]):
        raise SimError("这些位置上没有数值，检查线是不是在计算域外面")
    where = "" if len({a for a, _ in rows}) > 1 else f"（{rows[0][0]}）"
    note = f"共 {big} 个点，图上随机画了 {SHOW} 个，存 CSV 时是全部。" if big else ""
    return [chart(f"{one['label']}{where}", S, {"label": one["x_label"], "unit": one["x_unit"]}, {"label": one["label"], "unit": one["unit"], **({"flip": True} if f in ("Cp", "Cpt") and len(S) and one.get("loop") else {})}, note=note)]


def along(r, q, full):
    f, S, one = q["field"], [], None
    fr, lab = frames(r, q), r.frames()
    for i in fr:
        c = one = P.along(r, f, q.get("axis") or "x", int(q.get("n") or 40), q.get("weight") or "area", i, q.get("part"))
        if not len(c["x"]):
            raise SimError("没有切到计算域")
        S.append({"name": lab[i]["label"] if len(fr) > 1 else "平均", "x": nums(c["x"], 7), "y": nums(c["y"])})
        if q.get("band") and len(fr) == 1:
            S += [{"name": n, "x": nums(c["x"], 7), "y": nums(c[k]), "dash": True} for k, n in (("low", "最小"), ("high", "最大"))]
    return [chart(one["label"], S, {"label": one["x_label"], "unit": one["x_unit"]}, {"label": one["label"], "unit": one["unit"]})]


def hist(r, q, full):
    f, bins = q["field"], min(max(int(q.get("bins") or 30), 2), 200)
    at = places(r, q, [{}])
    i = frames(r, q)[0]
    lim = None
    if len(at) > 1:                                                   # 几个位置用同一套分段才能比较
        v = [P.report(r, f, a, i)["rows"] for a, _ in at]
        v = [x for d in v for x in d.values() if "min" in x]
        lim = (min(x["min"] for x in v), max(x["max"] for x in v))
    C = [P.histogram(r, f, a, bins, i, lim=lim) for a, _ in at]
    c = C[0]
    e = nums(c["edges"], 5)
    return [chart(f"{c['x_label']}的分布", [{"name": n, "y": nums(k["y"], 4)} for k, (_, n) in zip(C, at)], {"label": c["x_label"], "unit": c["x_unit"]}, {"label": c["label"], "unit": "%"}, "bar",
                  categories=[f"{g(a)}～{g(b)}" for a, b in zip(e, e[1:])], edges=e, note="平均：" + "，".join(f"{n + ' ' if len(at) > 1 else ''}{g(k['mean'])} {k['x_unit']}" for k, (_, n) in zip(C, at)))]


def over_time(r, q, full):
    f, S, one = q["field"], [], None
    kind = q.get("stat") or "mean"
    for at, name in places(r, q, [{}]):
        c = one = P.timeline(r, f, at, kind, frames=10**6 if full else 120)
        S.append({"name": name, "x": nums(c["x"], 7), "y": nums(c["y"])})
    return [chart(one["label"] + (f"（{S[0]['name']}）" if len(S) == 1 else ""), S, {"label": one["x_label"], "unit": one["x_unit"]}, {"label": one["label"], "unit": one["unit"]})]


def fft(r, q, full):
    from .curves import name as title
    n = q.get("signal")
    if not n:
        raise SimError("先选一条监测曲线")
    t, v = r.history(n)
    nm = title(n, r.physics)
    lab, unit = (nm[0], nm[1] or "") if isinstance(nm, (tuple, list)) else (str(nm), "")
    s = P.spectrum(t, v, q.get("start"), "psd" if q.get("psd") else "amplitude", unit)
    top = s["peaks"][0]["f"] if s["peaks"] else s["x"][-1]
    m = np.asarray(s["x"]) <= max(8 * top, 20 * s["resolution"]) if not full and not q.get("all") else np.ones(len(s["x"]), bool)
    m[0] = False
    c = chart(f"{lab}的频谱", [{"name": lab, "x": nums(s["x"][m], 7), "y": nums(s["y"][m])}], {"label": "频率", "unit": "Hz"}, {"label": s["label"], "unit": s["unit"]},
              note=f"用 {g(s['start'])}～{g(s['end'])} s 的数据，频率分辨率 {g(s['resolution'], 3)} Hz，均方根 {g(s['rms'])}{' ' + unit if unit else ''}。")
    if q.get("psd"):
        c["y"]["log"] = True
    c["refs"] = [{"x": p["f"], "label": f"{g(p['f'])} Hz"} for p in s["peaks"][:1]]
    return [c, table(f"{lab}的主要频率", ["频率 [Hz]", f"幅值{' [' + unit + ']' if unit else ''}", "周期 [s]"], [[p["f"], p["amplitude"], 1 / p["f"] if p["f"] else None] for p in s["peaks"]])] if s["peaks"] else [c]


def _rep(r, q, rep, order, title):
    cols = [k for k in order if any(k in d for d in rep["rows"].values())]
    u = rep["units"]
    return table(title, ["", *[rep["names"][k] + (f" [{u[k]}]" if u.get(k) else "") for k in cols]], [[n, *[d.get(k) for k in cols]] for n, d in rep["rows"].items()])


def surface(r, q, full):
    f, i, T = q["field"], frames(r, q)[0], []
    faces, rest = [], []
    for a in q.get("at") or [{"faces": [n]} for n in r.faces()]:
        at, name = at_of(r, a)
        (faces.extend(at) if isinstance(at, list) and isinstance(at[0], str) else rest.append((at, name)))
    rows, rep = {}, None
    if faces:
        ok = []
        for n in dict.fromkeys(faces):                                # 有的量只在壁面上有，选了进出口就跳过
            try:
                P.faces(r, [f], n, i)
                ok.append(n)
            except SimError:
                pass
        if not ok:
            raise SimError(f"选中的面上没有 {r.title(*r._split(f))}")
        rep = P.report(r, f, ok, i)
        rows.update(rep["rows"])
        if len(ok) < len(set(faces)):
            T.append(f"{'、'.join(n for n in dict.fromkeys(faces) if n not in ok)} 上没有这个量")
    for at, name in rest:
        k = P.report(r, f, at, i)
        if rep and k["kind"] != rep["kind"]:
            raise SimError("线上的积分和面上的积分单位不同，分开算")
        rep = rep or k
        rows[name] = next(iter(k["rows"].values()))
    t = _rep(r, q, {**rep, "rows": rows}, ("area", "mean", "mass_mean", "min", "max", "std", "integral", "mass_flow", "volume_flow", "flow_rate", "uniformity", "uniformity_mass"), f"{rep['label']}的{'线积分' if rep['kind'] == 'line' else '面积分'}")
    t["note"] = "；".join([*T, *(["流量以流进计算域为正，切面以沿法向为正"] if any("mass_flow" in d for d in rows.values()) else [])])
    return [t]


def volume(r, q, full):
    rep = P.report(r, q["field"], None, frames(r, q)[0], q.get("part"))
    return [_rep(r, q, rep, ("volume", "mass", "mean", "mass_mean", "min", "max", "std", "integral", "mass_integral"), f"{rep['label']}的体积分")]


def flux(r, q, full):
    i, open_ = frames(r, q)[0], []
    want = [n for a in q.get("at") or [] for n in at_of(r, a)[0] or []]
    fluid = [p for p in r.foam if p.kind == "fluid"]
    if not fluid:
        raise SimError("这个结果里没有流体")
    p = fluid[0]
    for n in want or p.patches:
        if p.pick([n]) and p.patches[n]["type"] not in ("empty", "wedge"):
            open_.append(n)
    two = r.dim == "2d"
    U = {"m": "kg/(s·m)" if two else "kg/s", "v": "m³/(s·m)" if two else "m³/s", "q": "W/m" if two else "W"}
    hot, rows, tot, big = r.physics != "openfoam" and "T" in p.available(), [], [0.0, 0.0, 0.0], [0.0, 0.0, 0.0]
    mass, t, A = p.through(open_[:1], r.times[i]) is not None, r.times[i], {}
    for n in open_:
        q = p.through([n], t, "volume")
        if q is None:
            raise SimError("结果里没有速度，算不了流量")
        m, v = r.flow([n], i) if mass else None, r.volume_flow([n], i)
        h = r.heat([n], i, p.name) if hot else None
        if not want and np.abs(q).sum() <= 1e-9 * r.area([n]) / r.per(p) and not h:      # 壁面
            continue
        rows.append([n, *([m] if mass else []), v, *([h] if hot else [])])
        for k, x in enumerate((m or 0.0, v, h or 0.0)):
            tot[k] += x
            big[k] = max(big[k], abs(x))
    if not rows:
        raise SimError("选中的面上没有流量也没有热量")
    rows.append(["净流入", *([tot[0]] if mass else []), tot[1], *([tot[2]] if hot else [])])
    k = 0 if mass else 1
    note = f"流进计算域为正。{'质量' if mass else '体积'}不平衡 {g(100 * abs(tot[k]) / big[k], 2)}%" if big[k] and not want else "流进计算域为正"
    if hot and big[2] and not want:
        note += f"，热量不平衡 {g(100 * abs(tot[2]) / big[2], 2)}%"
    return [table("通量", ["", *([f"质量流量 [{U['m']}]"] if mass else []), f"体积流量 [{U['v']}]", *([f"热量 [{U['q']}]"] if hot else [])], rows, note)]


def force(r, q, full):
    i = frames(r, q)[0]
    names = [n for a in q.get("at") or [] for n in at_of(r, a)[0] or []] or [n for p in r.foam if p.kind == "fluid" for n in p.walls()]
    if not names:
        raise SimError("没有壁面")
    two, c = r.dim != "3d", q.get("center")
    ax = "xy" if two else "xyz"
    u = "N/m" if r.dim == "2d" else "N"
    p = next(p for p in r.foam if p.kind == "fluid")
    U0, r0 = p._ref()
    U0, r0, A = float(q.get("U") or U0 or 0), float(q.get("rho") or r0 or 0), float(q.get("A") or 0)
    k = 0.5 * r0 * U0**2 * A
    rows, mom = [], []
    for n in list(dict.fromkeys(names)) + (["合计"] if len(set(names)) > 1 else []):
        F = r.force(names if n == "合计" else [n], i, c)
        for key, zh in (("pressure", "压力"), ("viscous", "黏性力"), ("total", "合力")):
            rows.append([f"{n} {zh}", *F[key][: len(ax)], *([x / k for x in F[key][: len(ax)]] if k else [])])
        mom.append([n, *(F["moment"][2:] if two else F["moment"])])
    out = [table("受力", ["", *[f"F{a} [{u}]" for a in ax], *([f"C{a}" for a in ax] if k else [])], rows,
                 f"系数用速度 {g(U0)} m/s、密度 {g(r0)} kg/m³、面积 {g(A)} m²{'/m' if r.dim == '2d' else ''}" if k else "填参考速度和参考面积可以得到力系数")]
    if r.dim != "axi":
        out.append(table("力矩", ["", *[f"M{a} [N·m{'/m' if two else ''}]" for a in ("z" if two else "xyz")]], mom, f"对 ({', '.join(g(x) for x in (c or [0, 0, 0])[: len(ax)])}) {r.unit}"))
    return out


def silhouette(r, names, e):
    """沿 e 看过去的投影面积（m²）：前后重叠的只算一次，和 Fluent 的 Projected Areas 一样。二维给每米厚度。"""
    u, w = P._frame(e)
    if r.dim != "3d":
        for p in r.foam:
            n = p.pick(names)
            if n:
                a, b = P._rim(p, n)
                X = p.M["points"][:, :2]
                t = np.array([-e[1], e[0]])
                s = np.sort(np.stack([X[a] @ t, X[b] @ t], 1), 1)
                s = s[np.argsort(s[:, 0])]
                end = np.maximum.accumulate(s[:, 1])
                return float((s[:, 1] - s[:, 0]).sum() - np.maximum(np.minimum(end[:-1], s[1:, 1]) - s[1:, 0], 0).sum())
        raise SimError(f"没有面 {'、'.join(names)}")
    T = []
    for p in r.parts:
        n = p.pick(names)
        if n:
            for q in p.surface(n, None, r.key(p, r._t(None))):
                X = np.asarray(q["points"], float)
                T.append(np.stack([X @ u, X @ w], 1)[q["tris"]])
            break
    if not T:
        raise SimError(f"没有面 {'、'.join(names)}")
    T = np.concatenate(T) * r.scale
    lo, hi = T.min((0, 1)), T.max((0, 1))
    h = float((hi - lo).max()) / 1500                                 # 像素大小
    if not h > 0:
        return 0.0
    nx, ny = (np.ceil((hi - lo) / h).astype(int) + 1)
    hit = np.zeros((nx, ny), bool)
    L = np.max([np.abs(T[:, a] - T[:, b]).max(1) for a, b in ((0, 1), (1, 2), (2, 0))], axis=0)
    a, b = T[:, 1] - T[:, 0], T[:, 2] - T[:, 0]
    area = 0.5 * np.abs(a[:, 0] * b[:, 1] - a[:, 1] * b[:, 0])
    m = np.maximum(np.ceil(L / h * 1.5).astype(int), 1)
    for k in np.unique(m[area > 0]):                                  # 每个三角形撒点，间距小于一个像素
        t = T[(m == k) & (area > 0)]
        i, j = np.meshgrid(np.arange(k), np.arange(k), indexing="ij")
        ok = i + j < k
        a, b = (i[ok] + 1 / 3) / k, (j[ok] + 1 / 3) / k
        for s in range(0, len(t), max(1, 4_000_000 // len(a))):
            c = t[s : s + max(1, 4_000_000 // len(a))]
            x = c[:, None, 0] + a[None, :, None] * (c[:, None, 1] - c[:, None, 0]) + b[None, :, None] * (c[:, None, 2] - c[:, None, 0])
            v = ((x.reshape(-1, 2) - lo) / h).astype(int)
            hit[v[:, 0], v[:, 1]] = True
    n = hit.sum()
    edge = n - (hit[1:-1, 1:-1] & hit[:-2, 1:-1] & hit[2:, 1:-1] & hit[1:-1, :-2] & hit[1:-1, 2:]).sum()
    return float(min((n - edge / 2) * h * h, np.abs(area).sum()))     # 边上的像素平均只盖住一半


def area(r, q, full):
    names = [n for a in q.get("at") or [] for n in at_of(r, a)[0] or []] or list(r.faces())
    names = list(dict.fromkeys(names))
    A = "m²/m" if r.dim == "2d" else "m²"
    if r.dim == "axi":
        raise SimError("轴对称的结果没有投影面积")
    ax = "xy" if r.dim == "2d" else "xyz"
    rows = [[n, r.area([n]), *[silhouette(r, [n], P.vec(a)) for a in ax]] for n in names]
    if len(names) > 1 and all(any(p.pick([n]) for n in names) for p in r.parts[:1]):
        rows.append(["合在一起", sum(x[1] for x in rows), *[silhouette(r, names, P.vec(a)) for a in ax]])
    return [table("投影面积", ["", f"表面积 [{A}]", *[f"沿 {a} 看 [{A}]" for a in ax]], rows, "投影面积是沿那个方向看过去的轮廓面积，前后重叠的只算一次")]


def section(r, q, full):
    rows = []
    for a in q.get("at") or [{"slice": {"axis": "x"}}]:
        at, name = at_of(r, a)
        s = at.get("slice") if isinstance(at, dict) else None
        if not s:
            raise SimError("截面内力只能用切面")
        x = r.section(s["at"] if s.get("axis") else s["origin"], s.get("axis") or s["normal"], q.get("part"), frames(r, q)[0])
        rows.append([name, x["area"], x["N"], x["V"], x["M"], x["T"], x["axial"], x["min"], x["max"], x["mises"]])
    return [table("截面内力", ["", f"截面积 [{r.unit}²]", "轴力 [N]", "剪力 [N]", "弯矩 [N·m]", "扭矩 [N·m]", "轴力应力 [MPa]", "名义最小 [MPa]", "名义最大 [MPa]", "最大米塞斯 [MPa]"], rows, "轴力以拉为正")]


DO = {"xy": xy, "along": along, "hist": hist, "time": over_time, "fft": fft, "surface": surface, "volume": volume, "flux": flux, "force": force, "area": area, "section": section}


def kinds(r) -> list:
    """这个结果能做哪几种。"""
    fluid = any(p.kind == "fluid" for p in r.foam)
    no = set()
    if len(r.times) < 2 or not r.timed:
        no.add("time")
    if not r.run.get("transient") or not r.histories():
        no.add("fft")
    if not fluid:
        no |= {"flux", "force"}
    if r.physics == "openfoam":
        no.add("force")
    if r.dim == "axi":
        no.add("area")
    if not r.struct or r.dim == "axi" or "S" not in r.struct.d:
        no.add("section")
    if r.struct and r.struct.two and not r.foam:
        no |= {"surface", "area"}
    return [k for k in KINDS if k not in no]


def build(r, q, full=False) -> dict:
    k = q.get("kind") or "xy"
    if k not in DO:
        raise SimError(f"没有这种图：{k}。可用：{'、'.join(KINDS)}")
    return {"items": DO[k](r, q, full)}
