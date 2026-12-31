"""cfMesh：笛卡尔六面体、四面体、多面体三种体网格，都从封闭的表面出发，由外往里长边界层。

和 snappyHexMesh 相比：不用背景网格和域内一点，边界层覆盖更完整；但表面必须封闭，共享内存并行。
在几何单位里划，划完换算成米。每个 CAD 面按名字合成边界，特征边（折角、边界分界线）写进 .fms 文件。
"""
from __future__ import annotations

import math
import re

import numpy as np

from .. import config
from ..config import SimError, cores, max_cells, memory
from ..foam import runtime
from ..foam.files import read_mesh, write_dict
from . import fluent
from .snappy import _direction, feature_edges, level, stub, surface

APP = {"cartesian": "cartesianMesh", "tet": "tetMesh", "poly": "pMesh"}
NAME = {"cartesian": "笛卡尔六面体", "tet": "四面体", "poly": "多面体"}


def write_fms(path, P, T, tag, names, E):
    """cfMesh 的表面文件：边界名、点、三角形（带边界号）、特征边。"""
    with open(path, "w", encoding="ascii", newline="\n") as f:
        f.write(f"{len(names)}\n(\n" + "".join(f"{n} wall\n" for n in names) + f")\n\n{len(P)}\n(\n")
        np.savetxt(f, P, fmt="(%.10g %.10g %.10g)")
        f.write(f")\n\n{len(T)}\n(\n")
        np.savetxt(f, np.c_[T, tag], fmt="((%d %d %d) %d)")
        f.write(f")\n\n{len(E)}\n(\n")
        np.savetxt(f, E, fmt="(%d %d)")
        f.write(")\n\n0()\n\n0()\n\n0()\n")


def box(k, lo, hi, size):
    lo, hi = np.asarray(lo, float), np.asarray(hi, float)
    return {k: {"type": "box", "cellSize": float(size), "centre": ((lo + hi) / 2).tolist(), "lengthX": float(hi[0] - lo[0]), "lengthY": float(hi[1] - lo[1]), "lengthZ": float(hi[2] - lo[2])}}


def apart(ids, patch, want, h) -> tuple[dict, dict]:
    """cfMesh 的尺寸只能按边界名给，整个边界都跟着最细的那个面走（叶尖一小块就会让整片叶片变细）。

    同一个边界里各个面要的粗细差得多时，先拆成几个名字，划完再用 join 合回去。返回 {面: 名字}、{拆出来的名字: 原来的名字}。"""
    out, main = dict(patch), {}
    for p in sorted(set(patch.values())):
        g = {}
        for i, q in patch.items():
            if q == p:
                g.setdefault(level(h, want[i]), []).append(i)
        area = {k: sum(ids[i]["area"] for i in v) for k, v in g.items()}
        if len(g) < 2 or sum(area.values()) * 4 ** max(g) < 1.5 * sum(a * 4 ** k for k, a in area.items()):
            continue
        for k in g:
            if k != max(area, key=area.get):
                n = f"{p}_level{k}"
                while n in patch.values():
                    n += "_"
                main[n] = p
                out.update({i: n for i in g[k]})
    return out, main


def join(M, main) -> dict:
    """把 apart 拆开的边界合回去。"""
    if not main:
        return M
    g = {}
    for k, p in M["patches"].items():
        g.setdefault(main.get(k, k), []).append(p)
    n, size, at, patches = len(M["neighbour"]), np.diff(M["off"]), len(M["neighbour"]), {}
    order = np.concatenate([np.arange(n), *(np.arange(p["start"], p["start"] + p["n"]) for v in g.values() for p in v)]).astype(np.int64)
    for k, v in g.items():
        patches[k] = {**v[0], "start": at, "n": sum(p["n"] for p in v)}
        at += patches[k]["n"]
    k = size[order]
    off = np.r_[0, np.cumsum(k)]
    return {**M, "off": off, "lab": M["lab"][np.repeat(M["off"][:-1][order] - off[:-1], k) + np.arange(off[-1])], "owner": M["owner"][order], "patches": patches}


def mesh(case, info, spec, body, how, h, plan, refine, layers, region, say, job):
    from . import plan as P_
    from . import trace
    rec = trace.of(say)
    name, app = body["name"], APP[how]
    work = case / "网格" / f"cf_{name}"
    config.remove(work)
    work.mkdir(parents=True)
    m = spec.get("mesh") or {}
    if big := not (m.get("size") or (m.get("bodies") or {}).get(name, {}).get("size")) and {"tet": 1.4}.get(how):      # 同样的尺寸，四面体的单元数是六面体的好几倍
        h, plan = h * big, {**plan, "faces": {k: v * big for k, v in plan["faces"].items()}}
    ids = {f["id"]: f for f in info["faces"] if name in f["bodies"]}
    size = {i: next((r["size"] for r in reversed(refine) if f["name"] in (r.get("faces") or [])), plan["faces"].get(i, h)) for i, f in ids.items()}
    patch, main = apart(ids, P_.patches_of(info, spec, name), size, h)
    P, T, F = surface(case, info, name)
    uniq = sorted(set(patch.values()))
    tag = np.array([uniq.index(patch[i]) for i in F])
    write_fms(work / "body.fms", P, T, tag, uniq, feature_edges(P, T, tag))
    fit = lambda w: 1.0001 * h / 2 ** level(h, w)                     # cfMesh 只会一半一半地细分，而且总往细里取；先换算成级别，和 snappyHexMesh 取一样的粗细
    want = {}
    for i in ids:
        want[patch[i]] = min(size[i], want.get(patch[i], 1e30))
    thick = {patch[i]: float(r["distance"]) for r in refine if r.get("faces") and r.get("distance") for i, f in ids.items() if f["name"] in r["faces"]}
    want = {p: fit(w) for p, w in want.items()}
    local = {p: {"cellSize": w, **({"refinementThickness": thick[p]} if p in thick else {})} for p, w in want.items() if w < 0.93 * h}
    zones = {}
    for k, r in enumerate(refine):
        if r.get("box"):
            zones |= box(f"zone{k}", *r["box"], fit(r["size"]))
        elif r.get("cylinder"):
            p1, p2, rad = r["cylinder"]
            zones[f"zone{k}"] = {"type": "cone", "cellSize": fit(r["size"]), "p0": list(map(float, p1)), "p1": list(map(float, p2)), "radius0": float(rad), "radius1": float(rad)}
    if plan.get("external") and (spec.get("mesh") or {}).get("wake", True) is not False:
        x0, x1 = (np.array(v, float) for v in plan["body_box"])
        L, w, flow = float((x1 - x0).max()), float(plan["body_cell"]), _direction(spec)
        for m, (up, side, down, f) in enumerate(((0.35, 0.35, 1.6, 4), (0.9, 0.8, 4.5, 8))):
            if w * f < 0.75 * h:
                u, v = x0 - side * L, x1 + side * L
                for ax in range(3):
                    if abs(flow[ax]) > 0.35:
                        u[ax], v[ax] = (x0[ax] - up * L, x1[ax] + down * L) if flow[ax] > 0 else (x0[ax] - down * L, x1[ax] + up * L)
                zones |= box(f"wake{m}", u, v, fit(w * f))
    d = {"surfaceFile": "body.fms", "maxCellSize": float(h), **({"localRefinement": local} if local else {}), **({"objectRefinements": zones} if zones else {})}
    if layers:
        own, r = {}, float(layers["ratio"])
        for g in layers["groups"]:
            if layers["absolute"]:                                    # 总厚度由表面单元的大小决定（约 0.7 格）：第一层要求得厚时层数得相应减少，不然 y+ 会比要求的小很多
                g["n"] = min(int(g["n"]), max(1, int(math.log1p(0.7 * want.get(patch[next(i for i in ids if ids[i]["name"] in g["faces"])], h) * (r - 1) / g["first"]) / math.log(r))))
            for p in sorted({patch[i] for i in ids if ids[i]["name"] in g["faces"]}):
                own[p] = {"nLayers": int(g["n"]), "thicknessRatio": r, **({"maxFirstLayerThickness": float(g["first"])} if layers["absolute"] else {}), "allowDiscontinuity": 1}
        d["boundaryLayers"] = {"patchBoundaryLayers": own, "optimiseLayer": 1, "untangleLayers": 1}
    write_dict(work, "system/meshDict", d)
    write_dict(work, "system/controlDict", {"application": app, "startFrom": "startTime", "startTime": 0, "stopAt": "endTime", "endTime": 1, "deltaT": 1, "writeControl": "timeStep", "writeInterval": 1, "writeFormat": "binary", "writePrecision": 12})
    for f in ("fvSchemes", "fvSolution"):
        stub(work, f"system/{f}")
    np_ = cores()
    say(f"{name}：cfMesh {NAME[how]}，尺寸 {h:.4g}，局部最细 {min([h, *want.values()]):.3g}" + (f"，边界层 {layers['groups'][0]['n']} 层" if layers else "") + f"，{np_} 核")
    last, seen, STEP = {"s": ""}, {"cells": 0}, (("Creating octree", "生成八叉树"), ("Starting creating", "生成模板网格"), ("Mapping vertices", "贴合表面"), ("Adding boundary layers", "长边界层"), ("Refining boundary layers", "细分边界层"), ("Starting optimisation|Optimising|Starting smoothing", "优化质量"))

    def line(s):
        for k, txt in STEP:
            if txt != last["s"] and re.search(k, s):
                last["s"] = txt
                say(f"{name}：{txt}")
        if m := re.search(r"Number of internal boxes is (\d+)|^(\d+) cells|Number of newly generated cells (\d+)|New cells size (\d+)", s):
            seen["cells"] = int(next(x for x in m.groups() if x))
        elif (m := re.match(r"Found (\d+) boundary faces", s)) and "faces" not in seen:
            seen["faces"], seen["cells"] = int(m[1]), seen["cells"] + int(m[1]) * (max(g["n"] for g in layers["groups"]) if layers and layers["groups"] else 0)      # 边界层还没长，先算进去
        if seen["cells"] > 1.5 * max_cells():
            raise SimError(f"{name} 的网格会有 {seen['cells'] / 1e4:.0f} 万个单元，已经停下，这台电脑（内存 {memory():.0f} GB）算不动这么大的网格。把 mesh.quality 调低，或者加大 mesh.size，减少局部加密")
    whole = {}
    for i, p in patch.items():
        whole[p] = whole.get(p, 0) + ids[i]["area"]
    # 做完一步停一下，读出这一步的网格给界面看，再接着做；和一口气做完得到的网格一样
    parts = [("template", "templateGeneration"), ("project", "edgeExtraction"), *([("shell", "boundaryLayerGeneration")] if layers else []), ("optimise", None)]
    dicts = {**d}
    for left in (2, 1, 0):
        todo, i = list(parts) if rec.on else [("optimise", None)], 0
        while todo:
            key, stop = todo.pop(0)
            write_dict(work, "system/meshDict", {**dicts, **({"workflowControls": {**({"stopAfter": stop} if stop else {}), **({"restartFromLatestStep": 1} if i else {})}} if stop or i else {})})
            rec.begin(key, name, cmd=app, files=[f"网格/{work.name}/system/meshDict"])
            runtime.run([app], work, work / f"log.{app}{f'.{i + 1}' if stop else ''}", on_line=line, job=job, threads=np_)
            raw = read_mesh(work / "constant" / "polyMesh")
            M = join(raw, main)
            n = trace.cells(M)
            rec.stage(key, None if trace.big(n) else lambda p, M=M: p.volume(M), {"单元": trace.count(n), **({"边界层": f"{max(g['n'] for g in layers['groups'])} 层"} if layers and not stop else {})})
            if trace.big(n):                                          # 网格很大：后面几步一口气做完
                todo = todo[-1:]
            i += 1
        write_dict(work, "system/meshDict", dicts)
        have = fluent.areas(raw)                                        # 薄片里放不下一格时，cfMesh 会不声不响地丢掉它
        lack = [p for p, a in whole.items() if have.get(p, 0) < 0.85 * a] if (case / "几何" / "model.brep").exists() else []
        if not lack or not left:
            break
        thin = "、".join(list(dict.fromkeys(main.get(p, p) for p in lack))[:4])
        say(f"{name}：{thin} 有一部分太薄，没有划出来，加密一级再划")
        config.remove(work / "constant" / "polyMesh")
        for p in lack:
            want[p] /= 2
            local[p] = {**local.get(p, {}), "cellSize": want[p]}
        dicts = {**d, "localRefinement": local}
        rec.start(name, app, [k for k, _ in parts], f"{thin} 有一部分太薄，加密一级重划")
        last["s"] = ""
        seen.clear()
        seen["cells"] = 0
    nc = P_.adopt(case, info, spec, name, M, region)
    config.remove(work / "constant" / "polyMesh")
    return {"cells": nc, "mesher": how, "size": h, "finest": float(min([h, *want.values()])), "layers": layers}
