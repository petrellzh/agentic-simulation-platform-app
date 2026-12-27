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
from ..foam.files import read_mesh, write_dict, write_polymesh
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


def mesh(case, info, spec, body, how, h, plan, refine, layers, region, say, job):
    from . import plan as P_
    name, app = body["name"], APP[how]
    work = case / "网格" / f"cf_{name}"
    config.remove(work)
    work.mkdir(parents=True)
    m = spec.get("mesh") or {}
    if big := not (m.get("size") or (m.get("bodies") or {}).get(name, {}).get("size")) and {"tet": 1.4}.get(how):      # 同样的尺寸，四面体的单元数是六面体的好几倍
        h, plan = h * big, {**plan, "faces": {k: v * big for k, v in plan["faces"].items()}}
    ids = {f["id"]: f for f in info["faces"] if name in f["bodies"]}
    iface = set(P_.interfaces(info))
    patch = {i: (P_.interface_patch(info, spec, name, f["name"])[0] if f["name"] in iface else f["name"]) for i, f in ids.items()}
    P, T, F = surface(case, info, name)
    uniq = sorted(set(patch.values()))
    tag = np.array([uniq.index(patch[i]) for i in F])
    write_fms(work / "body.fms", P, T, tag, uniq, feature_edges(P, T, tag))
    fit = lambda w: 1.0001 * h / 2 ** level(h, w)                     # cfMesh 只会一半一半地细分，而且总往细里取；先换算成级别，和 snappyHexMesh 取一样的粗细
    want = {}
    for i, f in ids.items():
        w = plan["faces"].get(i, h)
        for r in refine:
            if f["name"] in (r.get("faces") or []):
                w = r["size"]
        want[patch[i]] = min(w, want.get(patch[i], 1e30))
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
    runtime.run([app], work, on_line=line, job=job, threads=np_)
    M = read_mesh(work / "constant" / "polyMesh")
    lost = [p for p in uniq if M["patches"].get(p, {}).get("n", 0) == 0]
    if lost:
        raise SimError(f"边界 {'、'.join(lost)} 在网格里消失了。这些面相对网格太小，请在 mesh.refine 里给它们更小的 size")
    types, extra = P_.patch_types(spec, info, uniq)
    for f in iface:
        if name in f.split("_to_"):
            q, other = P_.interface_patch(info, spec, name, f)
            types[q], extra[q] = ("mappedWall", P_.mapped(info, name, other)) if spec["physics"] == "heat" else ("wall", {})
    patches = []
    for p, v in M["patches"].items():
        if v["n"] == 0:
            continue
        if p not in types:
            raise SimError(f"网格外表面有 {v['n']} 个面不属于任何边界（{p}）：几何表面没有封闭")
        patches.append((p, types[p], v["start"], v["n"], extra.get(p, {})))
    write_polymesh(case / "计算" / "constant" / region / "polyMesh", M["points"] * info["scale"], (M["off"], M["lab"]), M["owner"], M["neighbour"], patches)
    config.remove(work / "constant" / "polyMesh")
    return {"cells": int(max(M["owner"].max(), M["neighbour"].max())) + 1, "mesher": how, "size": h, "finest": float(min([h, *want.values()])), "layers": layers}
