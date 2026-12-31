"""划网格的总入口：按几何和设置选方法、定尺寸，调用网格程序，写出 OpenFOAM / CalculiX 能用的网格，检查质量。

三种情况：
  二维、轴对称        Gmsh 平面网格 + 边界层四边形，拉成一层
  三维流体            下面 MESHERS 里的几种方法；自动时用 snappyHexMesh，划不成就换 cfMesh
  固体                Gmsh 四面体（结构分析用二阶；传热用一阶）；三角网格文件用 TetWild
每个部件单独划，部件之间的接触面各划各的，求解时插值传热。
"""
from __future__ import annotations

import json
import math
import shutil
import sys
from pathlib import Path

import numpy as np

from ..config import SimError, cores, read_json, write_json
from ..foam import files, runtime
from .. import config, spec as S
from . import autogrid, cf, icem, passage, sizing, snappy, structured, topology, trace, turbogrid


def plans(case, info, spec):
    """每个部件的尺寸方案。用户给了 size 就用用户的，局部尺寸仍然自动细化。"""
    m = spec.get("mesh") or {}
    out = {}
    for b in info["bodies"]:
        o = (m.get("bodies") or {}).get(b["name"], {})
        out[b["name"]] = sizing.plan(case, info, spec, b["name"], o.get("quality", m.get("quality", "medium")), o.get("size") or m.get("size"))
    return out


def layer_spec(info, spec, body, plan):
    """边界层设置。没有要求边界层时返回 None，否则返回
    {ratio, absolute, groups: [{faces, n, first, thickness, size}], bodies}；长度是几何单位。
    默认最外层取当地网格尺寸的一半，往壁面逐层变薄；给了 first 或 y_plus 就按第一层厚度往外长。"""
    m = spec.get("mesh") or {}
    L = m.get("layers", "auto")
    if not L or body["kind"] != "fluid":
        return None
    L = {} if L == "auto" or L is True else dict(L) if isinstance(L, dict) else {"n": int(L)}
    faces = L.get("faces") or wall_names(info, spec, body["name"])
    if isinstance(faces, str):
        faces = [faces]
    if not faces:
        return None
    ratio = float(L.get("ratio", 1.2))
    turb = (spec.get("turbulence") or {}).get("model", "laminar") != "laminar" and not {"first", "y_plus", "n", "thickness"} & set(L)
    high = turb and spec["turbulence"]["model"] in S.HIGHRE           # 这几个模型只能配壁面函数
    if turb and not high and info["dim"] != "3d" and (S.is_external(info, spec) or spec["turbulence"]["model"] in S.LOWRE):    # 二维外流（翼型等）默认解析到壁面
        L["y_plus"] = 0.5
    first = float(L["first"]) if L.get("first") else first_height(spec, body, info, float(L["y_plus"])) if L.get("y_plus") else None
    items = info["faces"] if info["dim"] == "3d" else info["edges"]
    local = {}
    for i, w in plan["faces"].items():
        if items[i]["name"] in faces:
            local[items[i]["name"]] = min(w, local.get(items[i]["name"], 1e30))
    for r in refinements(info, spec, body, plan["size"]):             # 要求加密的面、整个落在加密框里的面，边界层按加密后的尺寸接上去
        for f in local:
            if f in (r.get("faces") or []) or r.get("box") and _inside(items, f, r["box"]):
                local[f] = min(local[f], r["size"])
    gap = body.get("min_gap")
    groups = []
    for f, w in sorted(local.items(), key=lambda x: x[1]):
        n = int(L.get("n", 0))
        if first:
            t1 = first
            n = n or int(np.clip(math.ceil(math.log(max(0.6 * w / first, 1.0)) / math.log(ratio)) + 1, 2, 40))
        else:
            n = n or {"coarse": 3, "medium": 5, "fine": 8}[m.get("quality", "medium")]
            t1 = 0.5 * w / ratio ** (n - 1)
            if turb:                                                  # y+ 在 3～30 之间壁面函数最不准：要么细到能解析，要么粗到能用壁面函数
                h1 = first_height(spec, body, info, 1.0)
                if high:                                              # 第一层取 y+ 约 40；三维里贴壁网格本来就这么细时不再加层
                    t1 = min(40 * h1, 0.12 * gap) if gap else 40 * h1
                    if info["dim"] == "3d" and t1 > 0.8 * w:
                        continue
                    n = math.log(max(0.6 * w / t1, 1.0)) / math.log(ratio) + 1 if info["dim"] != "3d" else math.log1p(0.6 * w * (ratio - 1) / t1) / math.log(ratio)     # 三维的总厚度不超过 0.6 格，再厚 snappyHexMesh 会整体压薄
                    n = int(np.clip(round(n), 1, 12))
                elif 3 < t1 / h1 < 28 and 30 * h1 <= 0.8 * w:           # 放得下就用壁面函数（误差 1%～2%，也省单元）
                    t1 = 35 * h1
                    n = int(np.clip(round(math.log(max(0.6 * w / t1, 1.0)) / math.log(ratio)) + 1, 1, 4))
                elif 3 < t1 / h1 < 28:
                    n, ratio = 8, 1.3
                    t1 = 0.5 * w / ratio ** (n - 1)
                elif t1 / h1 > 200:
                    t1 = 100 * h1
                    n = int(np.clip(math.ceil(math.log(0.5 * w / t1) / math.log(ratio)) + 1, 3, 12))
        th = t1 * (ratio**n - 1) / (ratio - 1) if ratio > 1.0001 else t1 * n
        if gap and th > 0.3 * gap and not first:                      # 窄缝里边界层不能占满
            t1, th = t1 * 0.3 * gap / th, 0.3 * gap
        g = {"faces": [f], "n": n, "first": t1, "thickness": float(L.get("thickness", th)), "size": w}
        if groups and groups[-1]["n"] == n and abs(groups[-1]["first"] / t1 - 1) < 0.25:
            groups[-1]["faces"].append(f)
        else:
            groups.append(g)
    return {"ratio": ratio, "absolute": bool(first) or high, "groups": groups, "bodies": [body["name"]]} if groups else None


def wall_names(info, spec, body):
    """这个部件上所有“壁面”类型的边界（含和固体的接触面）。"""
    b = spec.get("boundaries") or {}
    out = []
    for f in info["faces"] if info["dim"] == "3d" else info["edges"]:
        if body in f["bodies"] and f["name"] not in out and f["name"] != "front_back":
            t = (b.get(f["name"]) or {}).get("type", "wall")
            if t == "wall" and not (b.get(f["name"]) or {}).get("slip"):
                out.append(f["name"])
    return out


def reference(spec, info, body):
    """特征速度（m/s）、运动粘度、特征长度（m）、是不是外流。用来换算 y+。"""
    m, r = spec["_mat"][body], (spec.get("_re") or {}).get(body) or {}
    return float(r.get("U") or r.get("Ub") or 0), m["mu"] / m["rho"], float(r.get("L") or 1), S.is_external(info, spec)


def first_height(spec, body, info, yp):
    """由目标 y+ 估计第一层网格的厚度（几何单位）。第一层中心在厚度的一半处。"""
    U, nu, L, ext = reference(spec, info, body["name"])
    if U <= 0:
        raise SimError("用 y_plus 定边界层需要知道速度，请先给入口速度，或直接用 first 指定第一层厚度")
    Re = max(U * L / nu, 10)
    if ext:
        cf = 0.058 * Re**-0.2 if Re > 5e5 else max(0.664 / math.sqrt(Re), 0.004 if Re > 5e4 else 0)
    else:                                                             # 管道：布拉修斯公式（摩擦系数的四分之一）
        cf = 0.079 * Re**-0.25 if Re > 2300 else 16 / Re
    return 2 * yp * nu / (U * math.sqrt(cf / 2)) / info["scale"]


def _inside(items, name, box) -> bool:
    """这个名字的面（二维是边）是不是整个在方框里。"""
    b = np.array([x["bbox"] for x in items if x["name"] == name], float)
    lo, hi = (np.array(x, float) for x in box)
    n = len(lo)
    return bool((b[:, 0, :n].min(0) >= lo).all() and (b[:, 1, :n].max(0) <= hi).all())


def refinements(info, spec, body, h):
    """加密要求 -> 统一格式。"""
    out = []
    for r in (spec.get("mesh") or {}).get("refine") or []:
        if r.get("body") and r["body"] != body["name"]:
            continue
        r = dict(r)
        if r.get("faces"):
            r["faces"] = [r["faces"]] if isinstance(r["faces"], str) else list(r["faces"])
            mine = {f["name"] for f in (info["faces"] if info["dim"] == "3d" else info["edges"]) if body["name"] in f["bodies"]}
            r["faces"] = [f for f in r["faces"] if f in mine]
            if not r["faces"]:
                continue
        r["size"] = float(r.get("size") or h / 2 ** float(r.get("level", 1)))
        out.append(r)
    return out


# ---------------------------------------------------------------- 主入口
def make(case: Path, spec: dict, on_line=None, job=None) -> dict:
    """划网格。每一步都留下画面（trace.py），界面边划边显示。"""
    info = read_json(case / "几何" / "faces.json")
    if not info:
        raise SimError("还没有几何，先建几何")
    (case / "网格").mkdir(exist_ok=True)
    say = trace.Recorder(case, info, on_line)
    try:
        return _make(case, info, spec, case / "网格", say, job)
    except BaseException as e:
        say.fail(str(e).splitlines()[0] if isinstance(e, SimError) and str(e) else "已停止")
        raise
    finally:
        say.close()


def _start(case, info, spec, plan, bodies, tool, keys, say, size=True):
    """告诉界面接下来的步骤，并做出前两步的画面：几何、每个面的网格大小。换方法重划时不再重复这两步。
    size：有没有“网格大小”这一步。叶轮机械的软件按总数自己排，没有。"""
    names, items = [b["name"] for b in bodies], info["faces"] if info["dim"] == "3d" else info["edges"]
    who, rec, unit = "、".join(names), trace.of(say), info["unit"]
    again = any(s["body"] == who and s["key"] == "geometry" for s in getattr(rec, "steps", []))
    rec.start(who, tool, keys if again else ["geometry", *(["size"] if size else []), *keys])
    if again or not rec.on:
        return
    mine = [i for i, f in enumerate(items) if set(names) & set(f["bodies"])]
    L = np.ptp(np.array(info["bbox"] if len(bodies) > 1 else bodies[0]["bbox"]), axis=0)
    one = names[0] if len(names) == 1 else None
    rec.stage("geometry", lambda p: p.geometry(case, one), {"面" if info["dim"] == "3d" else "边": len(mine), "长宽高" if info["dim"] == "3d" else "长宽": trace.span(L if info["dim"] == "3d" else L[:2], unit)})
    if not size:
        return
    want, h, boxes, lay = {}, max(plan[n]["size"] for n in names), [], []
    for b in bodies:
        p = plan[b["name"]]
        want.update({i: min(w, want.get(i, 1e30)) for i, w in p["faces"].items()})
        for r in refinements(info, spec, b, p["size"]):
            want.update({i: r["size"] for i in mine if items[i]["name"] in (r.get("faces") or [])})
            boxes += [r["box"]] if r.get("box") else []
        try:
            lay += (layer_spec(info, spec, b, p) or {}).get("groups", [])
        except SimError:                                              # 设置里缺东西：真正用到的时候再说清楚
            pass
        want.update({i: p["size"] for i in mine if i not in want and b["name"] in items[i]["bodies"]})
    rec.stage("size", lambda p: (p.sizes(case, one, want, h), [p.box(*q) for q in boxes]), {"整体大小": trace.span([h], unit), "最细的面": f"{min([h, *want.values()]):.3g} {unit}", "边界层": f"{max(g['n'] for g in lay)} 层，第一层 {min(g['first'] for g in lay):.3g} {unit}" if lay else None, "加密区": f"{len(boxes)} 个" if boxes else None})


def _make(case, info, spec, out, say, job) -> dict:
    plan = plans(case, info, spec)
    H = {k: v["size"] for k, v in plan.items()}
    phys = spec["physics"]
    res = {"size": H, "bodies": {}, "unit": info["unit"]}
    flowing = [b for b in info["bodies"] if b["kind"] == "fluid"] if phys != "structure" else []
    solids = [b for b in info["bodies"] if b["kind"] == "solid"]
    if phys in ("flow", "heat", "fsi"):
        foam_case = case / "计算"
        foam_case.mkdir(exist_ok=True)
        regions = flowing + (solids if phys == "heat" else [])
        if info["dim"] != "3d":
            how = mesher(info, spec, regions[0]) if regions else "auto"
            res["bodies"].update(structured.planar(case, info, spec, plan, regions, how, say, job) if how in ("blocks", "icem") else _planar(case, info, spec, plan, regions, say, job))
        else:
            for b in regions:
                n, how, auto = b["name"], mesher(info, spec, b), wanted(spec, b) == "auto"
                try:
                    res["bodies"][n] = _three(case, info, spec, plan, b, how, say, job)
                except SimError as e:                                 # 自动选的方法划不成时换一种，用户指定的不换
                    if not auto or how != "snappy" or "算不动" in str(e) or not has("cartesian"):
                        raise
                    why = str(e).splitlines()[0][:160].rstrip("。")
                    trace.of(say).fail(f"{why}。改用 cfMesh 再划")
                    say(f"{n}：{why}。改用 cfMesh 再划")
                    try:
                        res["bodies"][n] = _three(case, info, spec, plan, b, "cartesian", say, job)
                    except SimError as e2:
                        raise SimError(f"{e}\n又用 cfMesh 试了一次，也没有划成：{e2}") from None
                    res["bodies"][n]["note"] = "snappyHexMesh 没有划成，自动换成了 cfMesh"
    if phys in ("structure", "fsi"):
        res["structure"] = _solid(case, info, spec, plan, solids, say, job)
    res["cells"] = sum(b.get("cells", 0) for b in res["bodies"].values()) + (res.get("structure") or {}).get("elements", 0)
    if res["bodies"]:
        trace.of(say).start("、".join(res["bodies"]), "checkMesh", ["check"])
        res["quality"] = quality(case, info, spec, list(res["bodies"]), say, job)
        if info["dim"] == "3d" and has("cartesian"):
            for b in info["bodies"]:
                q = res["quality"].get(b["name"])
                if q and not q["usable"] and res["bodies"][b["name"]]["mesher"] == "snappy" and wanted(spec, b) == "auto":
                    _checked(case, info, spec, res, trace.of(say), f"{b['name']}有不能用的单元，改用 cfMesh 再划")
                    trace.of(say).wait()                              # 画面要读这份网格，画完才能换掉
                    _second_try(case, info, spec, plan, b, res, say, job)
        res["cells"] = sum(b.get("cells", 0) for b in res["bodies"].values()) + (res.get("structure") or {}).get("elements", 0)
    for b in info["bodies"]:                                         # “最细”要算上用户要求的局部加密
        q, w = res["bodies"].get(b["name"]), min([r["size"] for r in refinements(info, spec, b, H[b["name"]])], default=None)
        if q and w and w < 0.93 * (q.get("finest") or q.get("size") or 0):
            q["finest"] = w
    res["notes"], res["surfaces"] = missed(case, info, spec, H), surfaces(case, info, spec)
    write_json(out / "info.json", res)
    from . import view
    view.write(case, info, spec)
    if res["bodies"]:
        _checked(case, info, spec, res, trace.of(say))
    return res


def _checked(case, info, spec, res, rec, note=None):
    """检查质量这一步的画面：整个网格半透明，最差的地方标红。"""
    from . import view
    q = list(res["quality"].values())
    top = lambda k: max((x[k] or 0 for x in q), default=0)
    kinds = {t: sum(x.get(k) or 0 for x in q) for k, t in (("hex", "六面体"), ("prism", "棱柱"), ("tet", "四面体"), ("poly", "多面体"))}
    good = all(x.get("usable", True) for x in q)
    rec.stage("check", note=note, build=lambda p: [p.worst(view.load(case / "计算" / "constant" / region_dir(spec, n) / "polyMesh"), 1 / info["scale"]) for n in res["bodies"]],
              facts={"单元": trace.count(res["cells"]), "其中": "、".join(f"{t} {v / max(sum(kinds.values()), 1):.0%}" for t, v in kinds.items() if v), "最大非正交角": f"{top('max_non_ortho'):.3g}°", "最大偏斜": f"{top('max_skewness'):.3g}", "结论": "可以计算" if good else "有不能用的单元，要改网格"})


def side(x, dim):
    """一个面的边长；二维是在平面里的长度。"""
    if dim != "3d":
        x = np.c_[x[:, 0], np.hypot(x[:, 1], x[:, 2]) if dim == "axi" else x[:, 1]]
        return np.linalg.norm(x - np.roll(x, -1, 0), axis=1).max()
    return (np.linalg.norm(np.cross(x - x[0], np.roll(x, -1, 0) - x[0]).sum(0)) / 2 * (2.3 if len(x) == 3 else 1)) ** 0.5


def sampled(M, q, scale):
    """边界 q 上的面，太多时隔几个取一个。"""
    return [M["points"][M["lab"][M["off"][i]:M["off"][i + 1]]] / scale for i in range(q["start"], q["start"] + q["n"], q["n"] // 3000 + 1)]


def surfaces(case, info, spec) -> dict:
    """流体每个壁面实际分成了多少个面、多大：{面: {n, size, low, high}}。看网格够不够细要用。"""
    from . import view
    out = {}
    for b in info["bodies"]:
        p = case / "计算" / "constant" / region_dir(spec, b["name"]) / "polyMesh"
        if b["kind"] != "fluid" or not p.is_dir():
            continue
        M, own = view.load(p), interfaces(info)
        for f in info["faces"]:
            n = f["name"]
            if b["name"] not in f["bodies"] or n in out or n not in own and (spec.get("boundaries", {}).get(n) or {}).get("type") != "wall":
                continue
            q = M["patches"].get(interface_patch(info, spec, b["name"], n)[0] if n in own else n)
            if q and q["n"]:
                x = np.array([side(v, info["dim"]) for v in sampled(M, q, info["scale"])])
                out[n] = {"n": int(q["n"]), "size": float(np.median(x)), "low": float(x.min()), "high": float(x.max())}
    return out


def missed(case, info, spec, H) -> list:
    """要求加密的面实际划成了多大（中位数）。没有做到就提醒，免得把同一套网格当成加密过的来比较。"""
    from . import view
    out, unit, dim, two, s = [], info["unit"], info["dim"], info["dim"] != "3d", case / "网格" / "solid.npz"
    for b in info["bodies"]:
        n, asked = b["name"], {}
        for r in refinements(info, spec, b, H[b["name"]]):
            for f in r.get("faces") or []:
                asked[f] = min(r["size"], asked.get(f, 1e30))
        p = case / "计算" / "constant" / region_dir(spec, n) / "polyMesh"
        stress = b["kind"] == "solid" and spec["physics"] in ("structure", "fsi")
        if not asked or not (s.exists() if stress else p.is_dir()):
            continue
        if stress:
            d, names = config.npz(s), names_of(info, not two)
            k = next(x[5:] for x in d.files if x.startswith("face_"))
        else:
            M = view.load(p)
        for f, w in asked.items():
            if stress:                                                # 二阶单元，前面几个是角点
                i = np.flatnonzero(np.isin(d["ftag_" + k], [j for j, x in names.items() if x == f]))
                X = [d["points"][q] for q in d["face_" + k][i[:: len(i) // 3000 + 1], : 2 if two else 3]]
            else:
                q = M["patches"].get(interface_patch(info, spec, n, f)[0] if f in interfaces(info) else f) or {"start": 0, "n": 0}
                X = sampled(M, q, info["scale"]) if q["n"] else []
            got = float(np.median([side(x, dim) for x in X])) if X else 0
            if got > 1.5 * w:
                out.append(f"{f} 要求加密到 {w:.3g} {unit}，实际只划到约 {got:.3g} {unit}，加密没有做到")
    return out


def _three(case, info, spec, plan, b, how, say, job):
    """三维的一个部件，按指定的方法划。"""
    n = b["name"]
    h = plan[n]["size"]
    lay = layer_spec(info, spec, b, plan[n])
    way = {"icem": "icem-hexa" if (spec.get("mesh") or {}).get("kind") == "structured" else "icem-tetra", "numeca": "autogrid"}.get(how, how)
    _start(case, info, spec, plan, [b], MESHERS[how][1], [k for k in trace.WAYS[way] if lay or k not in ("layers", "shell", "icem-prism") if not (k == "poly" and b["kind"] != "fluid")], say, how not in passage.WAY)
    say(f"划分 {n}（{MESHERS[how][1]}" + ("）" if how in passage.WAY else f"，尺寸 {h:.4g} {info['unit']}）"))
    if how == "sweep":
        return _sweep(case, info, spec, plan, b, say, job)
    if how == "gmsh":
        try:
            return _tets(case, info, spec, plan, b, say, job)
        except SimError as e:                                         # 尖锥一类的面 Gmsh 有时划不成，cfMesh 不怕尖角
            if "Gmsh 划网格失败" not in str(e):
                raise
            if wanted(spec, b) != "auto" or not has("tet"):
                raise SimError(f"{e}。可以换一种网格方法，如 mesh.mesher: snappy") from None
            trace.of(say).fail("Gmsh 没有划成，改用 cfMesh 划四面体")
            say(f"{n}：Gmsh 没有划成，改用 cfMesh 划四面体")
            return {**_three(case, info, spec, plan, b, "tet", say, job), "note": "Gmsh 没有划成，自动换成了 cfMesh 四面体"}
    a = (h, plan[n], refinements(info, spec, b, h), lay, region_dir(spec, n), say, job)
    own = {"blocks": structured.mesh, "icem": icem.mesh, "turbogrid": turbogrid.mesh, "numeca": autogrid.mesh}
    return cf.mesh(case, info, spec, b, how, *a) if how in cf.APP else own.get(how, snappy.mesh)(case, info, spec, b, *a)


def _second_try(case, info, spec, plan, b, res, say, job):
    """自动划的网格不能用时换 cfMesh 再划，两个里留能用的。"""
    n = b["name"]
    mine, keep = case / "计算" / "constant" / region_dir(spec, n) / "polyMesh", case / "网格" / f"first_{n}"
    say(f"{n}：网格有不能用的单元，改用 cfMesh 再划")
    config.remove(keep)
    shutil.copytree(mine, keep)
    try:
        new = _three(case, info, spec, plan, b, "cartesian", say, job)
        q = quality(case, info, spec, [n], say, job)[n]
    except SimError as e:
        say(f"{n}：cfMesh 也没有划成（{str(e).splitlines()[0][:160]}）")
        q = {"usable": False}
    if q["usable"]:
        res["bodies"][n], res["quality"][n] = {**new, "note": "snappyHexMesh 的网格不能用，自动换成了 cfMesh"}, q
    else:
        config.remove(mine)
        shutil.copytree(keep, mine)
        res["quality"][n] = quality(case, info, spec, [n], say, job)[n]
    config.remove(keep)


def region_dir(spec, body):
    """OpenFOAM 里每个部件的子目录名；只有流体的流动问题不分区域。"""
    return body if spec["physics"] == "heat" else ""


# 名字: (界面上的叫法, 程序, 什么时候用, 能不能用三角网格文件 STL)
MESHERS = {
    "snappy": ("六面体为主", "snappyHexMesh", "默认。形状复杂、部件多、表面有小缝都能划", True),
    "cartesian": ("笛卡尔六面体", "cfMesh cartesianMesh", "边界层长得完整，划得快；表面必须封闭", True),
    "poly": ("多面体", "cfMesh pMesh", "带边界层；单元形状接近各向同性，适合流向多变的复杂流道", True),
    "tet": ("四面体＋棱柱层", "cfMesh tetMesh", "带边界层；单元数最多，尖角、窄缝多时用", True),
    "sweep": ("扫掠六面体", "Gmsh", "等截面的直通道、板、翅片：截面划四边形和边界层，沿轴向拉伸，最省单元", False),
    "gmsh": ("四面体转多面体", "Gmsh＋polyDualMesh", "很窄的弯曲缝隙；没有边界层", False),
    "blocks": ("分块六面体", "blockMesh", "结构化网格：自动把形状切成规整的块，块里排成整齐的六面体；形状要能一层层叠出来，或者沿一条路径延伸", False),
    "icem": ("ICEM CFD 网格", "ICEM CFD", "用这台电脑上装好的 ICEM CFD 划，kind 选 structured 或 unstructured", True),
    "turbogrid": ("叶片通道六面体", "TurboGrid", "用这台电脑上装好的 TurboGrid 划叶轮机械的叶片通道；几何要用 blade_row 建，或者导入叶片文件", False),
    "numeca": ("叶片通道六面体", "NUMECA AutoGrid5", "用这台电脑上装好的 NUMECA AutoGrid5 划叶轮机械的叶片通道；几何要用 blade_row 建，或者导入叶片文件", False),
}
MADE = {"gmsh-2d": "Gmsh 平面网格", "gmsh-poly": "Gmsh 四面体转多面体", "gmsh-tet": "Gmsh 四面体"}


def made(b):
    """info.json 里一个部件的 mesher、kind -> 给人看的方法名。"""
    k = b.get("mesher")
    if k == "icem":
        return "结构化六面体（ICEM CFD Hexa）" if b.get("kind") == "structured" else "四面体＋棱柱层（ICEM CFD Tetra、Prism）"
    return MADE.get(k) or (f"{MESHERS[k][0]}（{MESHERS[k][1]}）" if k in MESHERS else k)


ALIAS = {"hex": "snappy", "snappyhexmesh": "snappy", "cfmesh": "cartesian", "cartesianmesh": "cartesian", "polyhedral": "poly", "polymesh": "poly", "pmesh": "poly", "cfpoly": "poly", "tetmesh": "tet", "cftet": "tet", "structured": "blocks", "blockmesh": "blocks", "block": "blocks", "multiblock": "blocks", "hexa": "blocks", "icemcfd": "icem", "icem cfd": "icem", "extrude": "sweep", "tetrahedral": "tet",
         "ansys turbogrid": "turbogrid", "cfx-turbogrid": "turbogrid", "autogrid": "numeca", "autogrid5": "numeca", "igg": "numeca", "numeca autogrid5": "numeca"}


def has(how):
    """这台电脑上的 OpenFOAM 带不带这个 cfMesh 程序。"""
    from ..foam import free
    return free.exists(cf.APP[how])


def wanted(spec, b):
    m = spec.get("mesh") or {}
    want = str((m.get("bodies") or {}).get(b["name"], {}).get("mesher") or m.get("mesher") or "auto").lower()
    return ALIAS.get(want, want)


def mesher(info, spec, b):
    """这个部件用哪种方法划。没有 cfMesh 的系统上，四面体和多面体改用 Gmsh。"""
    want = wanted(spec, b)
    stl = b["source"] == "mesh" or any(f["kind"] == "mesh" for f in info["faces"] if b["name"] in f["bodies"])
    if want == "auto":
        return "snappy" if b["kind"] == "fluid" or stl else "gmsh"
    if want not in MESHERS:
        raise SimError(f"mesh.mesher 没有 {want}。可以选：{'、'.join(f'{k}（{v[0]}）' for k, v in MESHERS.items())}")
    if stl and not MESHERS[want][3]:
        raise SimError(f"{b['name']} 是三角网格文件，不能用 {want}（{MESHERS[want][0]}），它需要 CAD 实体。可以用 snappy、cartesian、poly、tet")
    if want in passage.WAY and (w := passage.why(info, b["name"])):
        raise SimError(w)
    if want == "blocks" and stl:
        raise SimError(f"{b['name']} 是三角网格文件，分不了块，划不了结构化网格")
    if want in cf.APP and not has(want):
        return "snappy" if want == "cartesian" or stl else "gmsh"
    return want


# ---------------------------------------------------------------- Gmsh
def call_gmsh(job_file: Path, say, job, timeout=3600, module="sim.mesh.gmsh_mesh"):
    env = runtime.python_env()
    res, rec = {}, trace.of(say)

    def line(s):
        if s.startswith("RESULT "):
            res.update(json.loads(s[7:]))
        elif s.startswith("STAGE ") and rec.on:                       # 做完了一步，网格存在一个文件里
            q = json.loads(s[6:])
            rec.stage(q["key"], lambda p: p.saved(q, res.get("place")), q["facts"], cmd=f"Gmsh：{q['cmd']}", files=[f"网格/{job_file.name}"])
        elif "Error" in s or "Warning : " in s and "ill-shaped" in s:
            say(s.strip())
    code, tail = runtime.stream([sys.executable, "-X", "utf8", "-m", module, str(job_file)], job_file.parent, env, job_file.with_suffix(".log"), line, job, timeout)
    if res.get("note"):
        say(res["note"])
    if not res.get("ok"):
        raise SimError(res.get("error") or f"Gmsh 没有完成（退出码 {code}）：{tail[-400:]}")
    return res


def _job(case, info, spec, plan, bodies, name, **k):
    H = {k: v["size"] for k, v in plan.items()}
    j = {"folder": str(case), "bodies": [b["name"] for b in bodies], "size": max(H[b["name"]] for b in bodies), "out": str(case / "网格" / f"{name}.npz"), "threads": min(cores(), 4), "growth": (spec.get("mesh") or {}).get("growth", 1.2),
         "curvature": (spec.get("mesh") or {}).get("curvature", 0), **k}
    j["refine"] = [r for b in bodies for r in refinements(info, spec, b, H[b["name"]])]
    given = {f for r in j["refine"] for f in r.get("faces") or []}
    items = info["faces"] if info["dim"] == "3d" else info["edges"]
    auto = {}
    for b in bodies:
        for i, w in plan[b["name"]]["faces"].items():
            if w < 0.93 * j["size"] and items[i]["name"] not in given:
                auto[i] = min(w, auto.get(i, 1e30))
    j["local"] = [[i, w] for i, w in auto.items()]
    ex = next((plan[b["name"]] for b in bodies if plan[b["name"]].get("external")), None)
    if ex and (spec.get("mesh") or {}).get("wake", True) is not False:      # 外流：物体周围和尾流加密
        x0, x1 = (np.array(v) for v in ex["body_box"])
        L, w = float((x1 - x0).max()), ex["body_cell"]
        d = snappy._direction(spec)[: len(x0)]
        for up, side, down, f in ((0.5, 0.5, 2.0, 3.0), (1.2, 1.0, 6.0, 6.0)):
            u, v = x0 - side * L, x1 + side * L
            for ax in range(len(x0)):
                if abs(d[ax]) > 0.35:
                    u[ax], v[ax] = (x0[ax] - up * L, x1[ax] + down * L) if d[ax] > 0 else (x0[ax] - down * L, x1[ax] + up * L)
            if w * f < j["size"]:
                j["refine"].append({"box": [u.tolist(), v.tolist()], "size": w * f})
    for b in bodies:                                                  # 尺寸比整体小的部件：用它自己的尺寸加密
        if H[b["name"]] < 0.95 * j["size"]:
            j["refine"].append({"box": [np.subtract(b["bbox"][0], 0).tolist(), np.add(b["bbox"][1], 0).tolist()] if info["dim"] == "3d" else [b["bbox"][0][:2], b["bbox"][1][:2]], "size": H[b["name"]]})
    p = case / "网格" / f"{name}.json"
    j["show"] = str(case / "网格" / "过程")
    write_json(p, j)
    return p, j


def names_of(info, dim3):
    return {i: f["name"] for i, f in enumerate(info["faces"] if dim3 else info["edges"])}


def patch_types(spec, info, names):
    """OpenFOAM 边界的几何类型。"""
    b = spec.get("boundaries") or {}
    out, extra = {}, {}
    for n in names:
        t = (b.get(n) or {}).get("type", "wall")
        if t in ("symmetry",):
            out[n] = "symmetry"
        elif t == "periodic":
            o = b[n]
            out[n] = "cyclicAMI"
            extra[n] = {"neighbourPatch": o["pair"], "matchTolerance": 0.02, "lowWeightCorrection": 0.2, **({"transform": "rotational", "rotationAxis": o["axis"], "rotationCentre": [v * info["scale"] for v in o.get("center", [0, 0, 0])], **({"rotationAngle": float(o["angle"])} if o.get("angle") else {})} if o.get("axis") else {"transform": "translational", "separationVector": [v * info["scale"] for v in o["offset"]]} if o.get("offset") else {"transform": "noOrdering"})}
        elif t in ("inlet", "outlet", "opening", "freestream"):
            out[n] = "patch"
        else:
            out[n] = "wall"
    return out, extra


def interface_patch(info, spec, region, name):
    """接触面 a_to_b 在某个区域里的边界名和映射设置。"""
    a, b = name.split("_to_")
    other = b if region == a else a
    return f"{region}_to_{other}", other


def interfaces(info):
    return sorted({f["name"] for f in (info["faces"] if info["dim"] == "3d" else info["edges"]) if len(f["bodies"]) == 2})


def mapped(info, region, other, conformal=False):
    """接触面怎么取对面的温度和导热能力：网格对齐，或者两边都是固体时，取最近的那个面；其余按重叠的面积平均。

    两块固体的四面体大小不匀，按面积平均时两边的热量会差 1% 到 2%，加密也不变小（平均值的乘积不等于乘积的平均值）。流体一侧的格子细得多，又有边界层，平均更准。"""
    solid = all(b["kind"] == "solid" for b in info["bodies"] if b["name"] in (region, other))
    return {"inGroups": "1(wall)", "sampleMode": "nearestPatchFace" if conformal or solid else "nearestPatchFaceAMI", "sampleRegion": other, "samplePatch": f"{other}_to_{region}"}


def patches_of(info, spec, region) -> dict:
    """这个部件的每个 CAD 面在网格里叫什么：{面编号: 边界名}。"""
    own = set(interfaces(info))
    return {f["id"]: interface_patch(info, spec, region, f["name"])[0] if f["name"] in own else f["name"] for f in info["faces"] if region in f["bodies"]}


def adopt(case, info, spec, name, M, region) -> int:
    """把划好的网格（几何单位，边界已经按 patches_of 命名）写成算例的 polyMesh，返回单元数。"""
    uniq = sorted(set(patches_of(info, spec, name).values()))
    lost = [p for p in uniq if M["patches"].get(p, {}).get("n", 0) == 0]
    if lost:
        raise SimError(f"边界 {'、'.join(lost)} 在网格里消失了。这些面相对网格太小，请在 mesh.refine 里给它们更小的 size")
    types, extra = patch_types(spec, info, uniq)
    for f in interfaces(info):
        if name in f.split("_to_"):
            q, other = interface_patch(info, spec, name, f)
            types[q], extra[q] = ("mappedWall", mapped(info, name, other)) if spec["physics"] == "heat" else ("wall", {})
    patches = []
    for p, v in M["patches"].items():
        if v["n"] == 0:
            continue
        if p not in types:
            raise SimError(f"网格外表面有 {v['n']} 个面不属于任何边界（{p}）：几何表面没有封闭")
        patches.append((p, types[p], v["start"], v["n"], extra.get(p, {})))
    files.write_polymesh(case / "计算" / "constant" / region / "polyMesh", M["points"] * info["scale"], (M["off"], M["lab"]), M["owner"], M["neighbour"], patches)
    return int(max(M["owner"].max(), M["neighbour"].max() if len(M["neighbour"]) else 0)) + 1


def _planar(case, info, spec, plan, regions, say, job):
    """二维和轴对称。"""
    H = {k: v["size"] for k, v in plan.items()}
    fl = [b for b in regions if b["kind"] == "fluid"]
    lay = None
    for b in fl:
        L = layer_spec(info, spec, b, plan[b["name"]])
        if L:
            lay = L if lay is None else {**lay, "groups": lay["groups"] + L["groups"], "bodies": lay["bodies"] + L["bodies"]}
    m = spec.get("mesh") or {}
    say(f"Gmsh 平面网格，尺寸 {max(H[b['name']] for b in regions):.4g} {info['unit']}" + (f"，边界层 {lay['groups'][0]['n']} 层、第一层 {lay['groups'][0]['first']:.3g}" if lay else ""))
    boxy = all(len([e for e in info["edges"] if b["name"] in e["bodies"]]) == 4 for b in regions)
    grid = m.get("structured", boxy)
    turn = m.get("curvature", sizing.Q[m.get("quality", "medium")]["turn"])      # 曲率处处不同的边（翼型的前缘）按当地曲率加密
    rec = trace.of(say)
    _start(case, info, spec, plan, regions, "Gmsh", trace.WAYS["planar"], say)
    p, j = _job(case, info, spec, plan, regions, "planar", layers=lay, quads=m.get("quads", True), transfinite=bool(grid), divisions=m.get("divisions"), curvature=turn)
    r = call_gmsh(p, say, job)
    d = config.npz(Path(j["out"]))
    ks = [k for k in d.files if k.startswith("cell_")]
    num = lambda t: sum(len(d[k]) for k in ks if k.endswith(f"_{t}"))
    rec.stage("flat", lambda p: p.plane(d["points"], [d[k] for k in ks], mark=[d["layer_" + k[5:]] if "layer_" + k[5:] in d.files else None for k in ks]), {"四边形": trace.count(num(3)), "三角形": trace.count(num(2)), "边界层": f"{lay['groups'][0]['n']} 层" if r.get("layers") else None}, cmd="Gmsh", files=[f"网格/{p.name}"])
    s = info["scale"]
    pts = d["points"][:, :2] * s
    names = names_of(info, False)
    axi = info["dim"] == "axi"
    thick = float(m.get("thickness", 0)) * s or float(np.ptp(np.array(info["bbox"])[:, 0])) * s * 0.02
    out = {}
    et, tg = d["face_1"], d["ftag_1"]
    iface = interfaces(info)
    for i, b in enumerate(r["bodies"]):
        cells = [d[k] for k in (f"cell_{i}_2", f"cell_{i}_3") if k in d]
        own = np.array([b in info["edges"][t]["bodies"] for t in tg]) if len(tg) else np.zeros(0, bool)
        ln, lt = _on_cells(cells, et[own], tg[own])
        P, B, faces, tags = topology.extrude(pts, cells, ln, lt, thick, math.radians(2.5) if axi else None)
        nm = dict(names)
        for t, n in names.items():
            if n in iface:
                nm[t] = interface_patch(info, spec, b, n)[0]
        nm = {**nm, -2: "front", -3: "back"} if axi else {**nm, -2: "front_back", -3: "front_back"}
        tags = np.array([_canon(nm, t) for t in tags])
        types, extra = patch_types(spec, info, set(nm.values()))
        types.update({"front": "wedge", "back": "wedge", "front_back": "empty"})
        for n in iface:
            if b in n.split("_to_"):
                q, other = interface_patch(info, spec, b, n)
                types[q] = "mappedWall" if spec["physics"] == "heat" else "wall"
                extra[q] = mapped(info, b, other, True) if spec["physics"] == "heat" else {}
        reg = region_dir(spec, b)
        nc = topology.write_region(case / "计算" / "constant" / reg / "polyMesh", P, B, faces, tags, nm, types, extra)
        out[b] = {"cells": nc, "mesher": "gmsh-2d", "size": H[b], "finest": float(min([H[b], *plan[b]["faces"].values()])), "layers": r.get("layers") if lay and b in lay["bodies"] else None, **({"note": r["note"]} if r.get("note") else {})}
    return out


def _canon(nm, t):
    """同名的几个面用同一个标签。"""
    return min((k for k, v in nm.items() if v == nm[t]), key=lambda k: (k < 0, k))


def _on_cells(cells, lines, tags):
    """只保留这个部件单元上确实有的边。"""
    e = np.concatenate([np.sort(np.c_[c[:, k], np.roll(c, -1, 1)[:, k]], axis=1) for c in cells for k in range(c.shape[1])])
    m = topology._match(np.unique(e, axis=0), np.sort(lines, axis=1))
    return lines[m >= 0], tags[m >= 0]


def _sweep(case, info, spec, plan, b, say, job):
    """等截面的直柱体：截面划四边形和边界层，沿轴向拉伸成六面体。"""
    from . import sweep
    m = spec.get("mesh") or {}
    H = {k: v["size"] for k, v in plan.items()}
    L = layer_spec(info, spec, b, plan[b["name"]])
    ax = m.get("sweep")
    ax = {"x": [1, 0, 0], "y": [0, 1, 0], "z": [0, 0, 1]}.get(ax, ax)
    ways = [n for n, q in spec["boundaries"].items() if q["type"] in ("inlet", "outlet", "opening", "periodic")]
    p, j = _job(case, info, spec, plan, [b], f"sweep_{b['name']}", layers=L, quads=m.get("quads", True), transfinite=m.get("structured", True), sweep={"axis": ax, "open": ways, "divisions": (m.get("divisions") or {}).get("sweep")})
    r = call_gmsh(p, say, job)
    d = config.npz(Path(j["out"]))
    rec, at, ks = trace.of(say), r["swept"], [k for k in d.files if k.startswith("cell_")]
    flat = np.c_[d["points"][:, :2], np.zeros(len(d["points"]))] @ np.array(at["R"]) + np.array(at["o"])
    rec.stage("section", lambda p: (p.plane(flat, [d[k] for k in ks], "截面", mark=[d["layer_" + k[5:]] if "layer_" + k[5:] in d.files else None for k in ks]), p.geometry(case, b["name"], "ghost")), {"截面上的格子": trace.count(sum(len(d[k]) for k in ks)), "边界层": f"{L['groups'][0]['n']} 层" if L and r.get("layers") else None}, cmd="Gmsh", files=[f"网格/{p.name}"])
    cells = [(int(n[1:]), d[f"cell_{i}_{et}"]) for i, n in enumerate(r["bodies"]) for et in (2, 3) if f"cell_{i}_{et}" in d]
    P, B, faces, tags = sweep.extrude(d["points"], cells, d["face_1"], d["ftag_1"], r["swept"])
    names, iface = names_of(info, True), interfaces(info)
    nm = {t: (interface_patch(info, spec, b["name"], n)[0] if n in iface else n) for t, n in names.items()}
    tags = np.array([_canon(nm, t) for t in tags])
    types, extra = patch_types(spec, info, set(nm.values()))
    for n in iface:
        if b["name"] in n.split("_to_"):
            q, other = interface_patch(info, spec, b["name"], n)
            types[q], extra[q] = ("mappedWall", mapped(info, b["name"], other)) if spec["physics"] == "heat" else ("wall", {})
    to = case / "计算" / "constant" / region_dir(spec, b["name"]) / "polyMesh"
    nc = topology.write_region(to, P * info["scale"], B, faces, tags, nm, types, extra)
    rec.stage("extrude", lambda p: p.volume(files.read_mesh(to), f=1 / info["scale"]), {"层数": len(at["z"]) - 1, "单元": trace.count(nc)})
    rec.wait()
    w = [float(x) for x in plan[b["name"]]["faces"].values()]
    return {"cells": nc, "mesher": "sweep", "size": H[b["name"]], "finest": float(min([H[b["name"]], *w])), "layers": r.get("layers"), **({"note": r["note"]} if r.get("note") else {}), "sections": len(r["swept"]["z"]) - 1}


def _tets(case, info, spec, plan, b, say, job):
    """一个部件的四面体网格（传热固体、薄流道）。"""
    H = {k: v["size"] for k, v in plan.items()}
    p, j = _job(case, info, spec, plan, [b], f"tet_{b['name']}", optimize=False)
    call_gmsh(p, say, job)
    d = config.npz(Path(j["out"]))
    pts = d["points"] * info["scale"]
    names = names_of(info, True)
    iface = interfaces(info)
    nm = {t: (interface_patch(info, spec, b["name"], n)[0] if n in iface else n) for t, n in names.items()}
    tags = np.array([_canon(nm, t) for t in d["ftag_2"]])
    types, extra = patch_types(spec, info, set(nm.values()))
    for n in iface:
        if b["name"] in n.split("_to_"):
            q, other = interface_patch(info, spec, b["name"], n)
            types[q], extra[q] = ("mappedWall", mapped(info, b["name"], other)) if spec["physics"] == "heat" else ("wall", {})
    f = np.c_[d["face_2"], np.full(len(d["face_2"]), -1)]
    to, rec = case / "计算" / "constant" / region_dir(spec, b["name"]) / "polyMesh", trace.of(say)
    nc = topology.write_region(to, pts, [_right(pts, d["cell_0_4"])], f, tags, nm, types, extra)
    rec.stage("volume", lambda p: p.volume(files.read_mesh(to), f=1 / info["scale"]), {"四面体": trace.count(nc)}, cmd="Gmsh：generate(3)", files=[f"网格/{p.name}"])
    rec.wait()
    if b["kind"] == "fluid":
        rec.begin("poly", cmd="polyDualMesh 35")
        nc = _poly(case, region_dir(spec, b["name"]), b["name"], job) or nc
        rec.stage("poly", lambda p: p.volume(files.read_mesh(to), f=1 / info["scale"]), {"多面体": trace.count(nc)})
        rec.wait()
    w = [float(x) for x in plan[b["name"]]["faces"].values()]
    return {"cells": nc, "mesher": "gmsh-poly" if b["kind"] == "fluid" else "gmsh-tet", "size": H[b["name"]], **({"finest": min(w)} if w and min(w) < 0.93 * H[b["name"]] else {})}


def _poly(case, reg, name, job):
    """流体的四面体换成多面体（对偶网格）：四面体上的梯度误差大，圆管压降会偏高百分之十几；多面体单元少、准得多。"""
    src, tmp = case / "计算" / "constant" / reg / "polyMesh", case / "网格" / f"_dual_{name}"
    config.remove(tmp)
    try:
        shutil.copytree(src, tmp / "constant" / "polyMesh")
        ensure_control(tmp)
        for f in ("fvSchemes", "fvSolution"):
            snappy.stub(tmp, f"system/{f}")
        runtime.run(["polyDualMesh", "35", "-overwrite"], tmp, case / "网格" / f"polyDualMesh.{name}.log", job=job)
        n = int(files.read_mesh(tmp / "constant" / "polyMesh")["owner"].max()) + 1
        config.remove(src)
        shutil.move(str(tmp / "constant" / "polyMesh"), str(src))
        return n
    except SimError:                                                  # 转换失败就用原来的四面体
        return None
    finally:
        config.remove(tmp)


def _right(p, t):
    """保证四面体的点顺序是正体积。"""
    a = p[t]
    v = np.einsum("ij,ij->i", np.cross(a[:, 1] - a[:, 0], a[:, 2] - a[:, 0]), a[:, 3] - a[:, 0])
    t = t.copy()
    t[v < 0] = t[v < 0][:, [0, 2, 1, 3]]
    return t


def _solid(case, info, spec, plan, solids, say, job):
    """结构分析的网格：三维用二阶四面体，二维用二阶四边形 / 三角形。存成 npz，写 CalculiX 文件时再用。"""
    H = {k: v["size"] for k, v in plan.items()}
    if not solids:
        raise SimError("结构分析需要至少一个 solid 部件")
    if any(b["source"] == "mesh" for b in solids):
        return _solid_stl(case, info, spec, plan, solids, say, job)
    d3, rec = info["dim"] == "3d", trace.of(say)
    _start(case, info, spec, plan, solids, "Gmsh", trace.WAYS["solid"] if d3 else ["curves", "surface", "second"], say)
    say(f"划分固体（Gmsh 二阶{'四面体' if info['dim'] == '3d' else '平面单元'}，尺寸 {max(H[b['name']] for b in solids):.4g} {info['unit']}）")
    k = {} if info["dim"] == "3d" else {"quads": (spec.get("mesh") or {}).get("quads", True), "transfinite": all(len([e for e in info["edges"] if b["name"] in e["bodies"]]) == 4 for b in solids)}
    p, j = _job(case, info, spec, plan, solids, "solid", second=True, optimize=True, **k)
    r = call_gmsh(p, say, job)
    rec.stage("second", lambda p: p.curved(config.npz(Path(j["out"]))), {"单元": trace.count(sum(r["cells"].values())), "节点": trace.count(r["nodes"])}, cmd="Gmsh：setOrder(2)", files=[f"网格/{p.name}"])
    return {"elements": sum(r["cells"].values()), "nodes": r["nodes"], "bodies": r["bodies"], "file": "solid.npz", "size": {b["name"]: H[b["name"]] for b in solids}}


def _solid_stl(case, info, spec, plan, solids, say, job):
    """三角网格文件（STL）围成的固体：TetWild 直接划四面体，再变成二阶。"""
    if len(solids) > 1:
        raise SimError("三角网格文件（STL）的受力分析一次只能算一个部件：几个部件之间的接触面对不上。把它们在几何脚本里合成一个，或者改用 STEP 文件")
    b = solids[0]
    h = plan[b["name"]]["size"]
    _start(case, info, {**(spec or {}), "mesh": (spec or {}).get("mesh") or {}}, plan, [b], "TetWild", trace.WAYS["wild"], say)
    say(f"划分固体（TetWild 二阶四面体，尺寸 {h:.4g} {info['unit']}）")
    p, out = case / "网格" / "solid.json", case / "网格" / "solid.npz"
    write_json(p, {"surface": str(case / "几何" / "surface.npz"), "size": h, "bodies": [b["name"]], "out": str(out)})
    r = call_gmsh(p, say, job, module="sim.mesh.wild")
    trace.of(say).stage("wild", lambda q: q.curved(config.npz(out)), {"四面体": trace.count(sum(r["cells"].values())), "节点": trace.count(r["nodes"])}, cmd="TetWild", files=[f"网格/{p.name}"])
    return {"elements": sum(r["cells"].values()), "nodes": r["nodes"], "bodies": r["bodies"], "file": "solid.npz", "size": {b["name"]: h}}


# ---------------------------------------------------------------- 质量
def read_check(t: str, code=0) -> dict:
    """读 checkMesh 的输出。"""
    import re
    g = lambda p: (lambda m: round(float(m[1]), 4) if m else None)(re.search(p, t))      # 1e-14 这种是舍入误差，写成 0
    q = {"cells": int(g(r"\n\s+cells:\s+(\d+)") or 0), "max_non_ortho": g(r"non-orthogonality Max:\s*([\d.eE+-]+)"), "avg_non_ortho": g(r"non-orthogonality Max:.*average:\s*([\d.eE+-]+)"), "max_skewness": g(r"[Mm]ax skewness = ([\d.eE+-]+)"), "max_aspect": g(r"[Mm]ax aspect ratio = ([\d.eE+-]+)"),
         "hex": int(g(r"hexahedra:\s+(\d+)") or 0), "tet": int(g(r"tetrahedra:\s+(\d+)") or 0), "prism": int(g(r"prisms:\s+(\d+)") or 0), "poly": int(g(r"polyhedra:\s+(\d+)") or 0), "ok": "Mesh OK." in t}
    bad = [x.strip(" *") for x in t.splitlines() if x.lstrip().startswith("***") or "FOAM FATAL" in x]
    if "Failed" in t or bad:
        q["problems"] = bad[:8]
    q["usable"] = code == 0 and not any(("negative" in x.lower() or "open cells" in x.lower() or "zero or" in x.lower() or "FATAL" in x) for x in bad) and (q["max_non_ortho"] or 0) < 86
    if code:
        q["problems"] = [runtime.explain("checkMesh", t[-4000:], code)]
    return q


def stuck(info, name, M) -> int:
    """叶尖间隙有没有被堵死：叶片和机匣（轮毂）在几何里不相接，在网格里却连在一起的点有多少。只有零星几个的不算。"""
    row = (info.get("blades") or {}).get(name)
    if not row:
        return 0

    def at(k):
        p = M["patches"].get(row["names"][k])
        return np.unique(M["lab"][M["off"][p["start"]]:M["off"][p["start"] + p["n"]]]) if p else np.zeros(0, int)
    k = sum(len(np.intersect1d(at("blade"), at(w))) for w, gap in (("hub", row["root"]), ("shroud", row["tip"])) if min(gap) > 0)
    return k if k > 20 else 0


def compare(case, info, spec, name, q, t):
    """三维网格和几何对一遍：总体积，每个边界的面积。粗网格会丢掉薄片，或者把一片面算给旁边的边界，checkMesh 查不出来。写进 q。"""
    import re

    from . import fluent, view
    p, s = case / "计算" / "constant" / region_dir(spec, name) / "polyMesh", info["scale"]
    if info["dim"] != "3d" or not p.is_dir() or not q["cells"]:
        return
    have, want = fluent.areas(view.load(p)), {}
    for i, x in patches_of(info, spec, name).items():
        want[x] = want.get(x, 0) + info["faces"][i]["area"] * s * s
    if wanted(spec, {"name": name}) in passage.WAY:      # 周期面放在哪里由那个软件自己定
        for k in ("per1", "per2"):
            want.pop(info["blades"][name]["names"][k], None)
        passage.together(info["blades"][name]["names"], have, want)
    far = {x: have.get(x, 0) / a - 1 for x, a in want.items() if a > 0}
    v, b = re.search(r"Total volume = ([\d.eE+-]*\d)", t), next(b for b in info["bodies"] if b["name"] == name)
    vol = float(v[1]) / (b["volume"] * s**3) - 1 if v and b.get("volume") else 0.0
    cad = (case / "几何" / "model.brep").exists()                      # STL 的细碎起伏本来就会被抹平，只在差得多时提醒
    say_ = lambda x: f"比几何{'大' if x > 0 else '小'} {abs(x):.0%}"
    bad = ([f"体积{say_(vol)}"] if abs(vol) > (0.03 if cad else 0.1) else []) + [f"边界 {x} 的面积{say_(e)}" for x, e in sorted(far.items(), key=lambda k: -abs(k[1])) if abs(e) > (0.05 if cad else 0.2)][:4]
    if stuck(info, name, view.load(p)):
        bad.append("叶尖间隙有的地方被堵住了，叶片和对面的壁面连在了一起")
    if bad:
        q["amiss"] = "、".join(bad) + "，网格太粗，有的地方没有划准；把网格划细一点，或者换一种方法"
        q["ok"], q["problems"] = False, [q["amiss"], *(q.get("problems") or [])]
        q["usable"] = q["usable"] and not (cad and (abs(vol) > 0.1 or max(map(abs, far.values()), default=0) > 0.25))


def quality(case, info, spec, bodies, say, job):
    out = {}
    fc = case / "计算"
    ensure_control(fc)
    for b in bodies:
        reg = region_dir(spec, b)
        if reg:
            for f in ("fvSchemes", "fvSolution"):
                snappy.stub(fc, f"system/{reg}/{f}")
        log = case / "网格" / f"checkMesh.{b}.log"
        code, _ = runtime.run(["checkMesh", *(["-region", reg] if reg else []), "-constant"], fc, log, job=job, check=False)
        t = log.read_text(encoding="utf-8", errors="replace")
        out[b] = read_check(t, code)
        compare(case, info, spec, b, out[b], t)
    return out


def ensure_control(fc: Path):
    from ..foam.files import write_dict
    if not (fc / "system" / "controlDict").exists():
        write_dict(fc, "system/controlDict", {"application": "simpleFoam", "startFrom": "startTime", "startTime": 0, "stopAt": "endTime", "endTime": 1, "deltaT": 1, "writeControl": "timeStep", "writeInterval": 1})
    for f in ("fvSchemes", "fvSolution"):
        snappy.stub(fc, f"system/{f}")
