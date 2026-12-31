"""按物理类型自动挑几张最有用的图。报告、AI 的配图和界面上的常用视图都从这里取。"""
from __future__ import annotations

import numpy as np

from ..spec import body_size
from .quantities import WALL


VIEW = {"x": "+x", "y": "-y", "z": "+z"}


def cut_axis(r):
    """三维切面的方向：切面要包含主流方向（没有进口时是重力方向），剩下的两个方向里切较薄的那个。"""
    L = np.ptp(np.array(r.info["bbox"]), axis=0)
    main = None
    for p in r.foam:
        n = [k for k in p.patches if (r.spec["boundaries"].get(k) or {}).get("type") in ("inlet", "freestream")]
        if p.kind == "fluid" and n:
            u = p.on("U", n, r.times[-1])
            v = np.abs((u[2] * np.linalg.norm(u[1], axis=1)[:, None]).sum(0))
            main = int(v.argmax()) if v.max() > 0 else None
    if main is None and r.physics == "openfoam":
        p = next((p for p in r.foam if "U" in p.F and p.F["U"].where == "v"), None)
        if p:
            u, V = p.get("U", r.times[-1])[0], np.abs(p.geo(r.times[-1])[3])
            v = np.nan_to_num(np.abs((u * V[:, None]).sum(0)))
            main = int(v.argmax()) if v.max() > 0 else None
    if main is None and r.spec.get("gravity"):
        main = int(np.abs(np.asarray(r.spec["gravity"], float)).argmax())
    return "xyz"[min((i for i in range(3) if i != main), key=lambda i: L[i])]


def middle(r):
    """中间切面：(切面, 视角, 怎么称呼)。正中间看不到什么的（离心叶轮），换成截面最大的地方。"""
    from ..mesh.trace import half
    ax, q = cut_axis(r), half(r.dir, r.info) if r.info.get("blades") else None
    if q and q["at"] != 0.5:
        (lo, hi), i = r.info["bbox"], q["axis"]
        ax, at = "xyz"[i], lo[i] + (hi[i] - lo[i]) * q["at"]
        return {"axis": ax, "at": round(at, 6)}, VIEW[ax], f"{ax} = {at:.4g} {r.unit} 的切面"
    return {"axis": ax}, VIEW[ax], f"{ax} 方向中间切面"


def near(r):
    """很大的流场里只有一个小物体时，对准物体和它后面的尾流：[[最小], [最大]]，几何单位；别的情况返回 None。"""
    k = "faces" if r.dim == "3d" else "edges"
    g = {**r.info, k: [f for f in r.info[k] if f.get("type") in (None, *WALL)]}                 # 自由算例的外边界可以是弯的，只看壁面
    b = body_size(g) if r.physics != "structure" else None
    p = next((p for p in r.foam if p.kind == "fluid" and "U" in p.F and p.F["U"].where == "v"), None)
    if not b or not b[1] or not p:
        return None
    a, c = b[0]
    n, s = len(a), c - a
    lo, hi = np.array(r.info["bbox"], float)
    if (s / (hi - lo)[:n]).max() > 0.1:
        return None
    u, V = p.get("U", r.times[-1])[0], np.abs(p.geo(r.times[-1])[3])
    u = np.nan_to_num(u * V[:, None]).sum(0)[:n]
    i, m = int(np.abs(u).argmax()), 0.6 * s.max()
    a, c = a - m, c + m
    (c if u[i] > 0 else a)[i] += np.sign(u[i]) * (10 if len(r.times) > 2 else 2) * np.delete(s, i).max()      # 随时间变化的多看一段尾流（涡街）
    return [np.r_[np.maximum(a, lo[:n]), lo[n:]].tolist(), np.r_[np.minimum(c, hi[:n]), hi[n:]].tolist()], (i, np.sign(u[i]))


def close(info):
    """网格图：物体在大流场里太小时只看它附近，不然看不出物体周围的网格。返回 [[最小], [最大]]，几何单位；别的情况返回 None。"""
    b = body_size(info)
    if not b or not b[1]:
        return None
    (a, c), (lo, hi) = b[0], np.array(info["bbox"], float)
    n, mid, m = len(a), (a + c) / 2, (c - a).max()
    if ((c - a) / (hi - lo)[:n]).max() > 0.1:
        return None
    return [np.r_[mid - m, lo[n:]].tolist(), np.r_[mid + m, hi[n:]].tolist()]


def aim(r, out):
    """物体在大流场里太小时，常用视图都对准它，流线也从它前面放。"""
    q = near(r)
    if q:
        (a, c), (i, w) = np.array(q[0]), q[1]
        lo, hi = np.array(r.info["bbox"], float)
        x = a[i] if w > 0 else c[i]
        for v in out:
            if v["q"].get("parts") or v["q"].get("cloud"):
                continue
            h, k = {"x": (1, 2), "y": (0, 2), "z": (0, 1)}[(v.get("view") or "z")[-1]] if r.dim != "3d" or v.get("view") else (0, 2)
            size = float(max((c - a)[k], 0.72 * (c - a)[h]))          # 出图的高宽比约 0.7
            v.update(box=q[0], zoom={"center": ((a + c) / 2).tolist(), "size": size})
            if v["q"].get("stream") and r.dim != "3d" and i < 2:
                j, e = 1 - i, np.full((2, 2), x)
                e[:, j] = np.clip((a + c)[j] / 2 + np.array([-.5, .5]) * size, lo[j], hi[j])
                v["q"]["stream"] = {"n": 36, "from": {"line": e.tolist()}}
    return out


def main_fields(r) -> list:
    """自由算例里最该先看的场，按顺序。"""
    F = {k: v for k, v in r.F.items() if v.where == "v" and v.group not in ("网格", "时间平均")}
    app = str(r.run.get("app"))
    out = []

    def take(*names):
        for n in names:
            if n in F and n not in out:
                out.append(n)
    mix = [k for k in F if k.startswith("alpha") and k not in ("alphat",) and not k.startswith(("alphat", "alpha1", "alphaRho"))]
    take(*mix[:2 if len(mix) > 2 else 1])
    if any(k in app.lower() for k in ("react", "fire", "xi", "pdr", "spray", "coal", "chem")):
        take("T", "b", "Qdot", "CH4", "CO2", "H2O", "OH")
    if "solidDisplacement" in app or "solidEquilibrium" in app:
        take("sigmaEq", "D")
    take("U", *[k for k in F if k.startswith("U.")][:2], "T", "p_rgh" if "p_rgh" in F and "p" not in F else "p", "Ma", "D", "B", "phi", "rho", "k", "nut")
    return out or list(F)[:1]


def free(r) -> list[dict]:
    """自由算例的常用视图。"""
    F, two, out = r.F, r.dim != "3d", []
    p = r.parts[0]
    flat = None if two else next((k for q in r.parts for k, v in q.patches.items() if v["type"] in ("empty", "wedge")), None)
    side = None
    if flat:                                                          # 躺在 xz、yz 平面里的二维算例：正对着看
        q = next(q for q in r.parts if flat in q.patches)
        n = q.on(None, [flat], r.times[-1])[1].sum(0)
        i = int(np.abs(n).argmax())
        side = {0: "+x", 1: "-y", 2: "+z"}[i]
    ax = None if two or flat else cut_axis(r)
    unit = lambda k: F[k].label
    for k in main_fields(r)[:5]:
        w = {"field": k}
        if ax and p.kind == "fluid":
            w.update(slices=[{"axis": ax}], faces="none")
            out.append({"title": f"{unit(k)}，{ax} 方向中间切面", "q": w, "view": {"x": "+x", "y": "-y", "z": "+z"}[ax]})
        else:
            out.append({"title": unit(k), "q": w, **({"view": side} if side else {})})
    if "U" in F and F["U"].where == "v" and not flat:
        i = next((i for i, x in enumerate(out) if x["q"]["field"] == "U"), None)
        s = {"title": "速度和流线" if two else "流线", "q": {"field": "U", "stream": {"n": 40 if two else 90}}}
        if two and i is not None:
            out[i] = s
        else:
            out.append(s)
    if r.clouds():
        n = next(iter(r.clouds()))
        out.insert(0, {"title": f"颗粒 {n}", "q": {"cloud": {"name": n}}})
    wall = [k for k, v in F.items() if v.where == "s"]
    for k in wall[:2]:
        out.append({"title": unit(k), "q": {"field": k, "opacity": 1}})
    return out


def views(r) -> list[dict]:
    """[{title, q: 视图内容, view: 视角}]，第一个是默认视图。"""
    if r.physics == "openfoam":
        return aim(r, free(r))
    f, two, out = r.fields(), r.dim != "3d", []

    def add(title, q, view=None):
        out.append({"title": title, "q": q, **({"view": view} if view else {})})
    if r.physics != "structure":
        if two:
            if "U" in f:
                add("速度和流线", {"field": "U", "stream": {"n": 40}})
            for k, n in (("T", "温度"), ("p", "压力"), ("Mach", "马赫数")):
                if k in f:
                    add(n, {"field": k})
        else:
            cut, v, at = middle(r)
            cut = [cut]
            if "U" in f:
                add(f"速度，{at}", {"field": "U", "slices": cut, "faces": "none"}, v)
            if "T" in f:
                s = [n for p in r.parts if p.kind == "solid" for n in p.patches]
                add("固体表面温度" if s else "壁面温度", {"field": "T", "faces": s or "walls", "opacity": 1})
                add(f"温度，{at}", {"field": "T", "slices": cut, "faces": "none"}, v)
            elif "p" in f:
                add("壁面压力", {"field": "p", "opacity": 1})
            if "U" in f:
                add("流线", {"field": "U", "stream": {"n": 90}})
        if r.physics == "heat" and out and "T" in f:                  # 传热先看温度
            i = next(i for i, x in enumerate(out) if x["q"]["field"] == "T")
            out.insert(0, out.pop(i))
    if r.struct:
        if r.run.get("analysis") in ("modal", "buckling"):
            for i in range(min(4, len(r.times))):
                add(r.frames()[i]["label"], {"field": "disp", "time": i, "parts": ["结构"]})
        else:
            at = f"（{r.frames()[r._t(None)]['label']}）" if r.run.get("analysis") == "harmonic" else ""
            add("米塞斯应力" + at, {"field": "mises", "parts": ["结构"]})
            add(("振幅" if at else "位移") + at, {"field": "disp", "parts": ["结构"]})
    return aim(r, out)
