"""结构化网格：自动分块（blocks.py），定疏密（spacing.py），用 OpenFOAM 的 blockMesh 划成六面体。

ICEM CFD 的结构化网格用的是同一套分块和疏密，只是换成 ICEM 来划（icem.py）。
"""
from __future__ import annotations

import math

import numpy as np

from .. import config
from ..config import SimError, max_cells
from ..foam import runtime
from ..foam.files import read_mesh, write_dict
from . import blocks, sizing, spacing, trace
from .snappy import _direction, stub


def net(case, info, spec, b, plan, layers, refine=(), limit=None):
    """一个部件的分块加疏密。"""
    n, two = b["name"], info["dim"] != "3d"
    d = blocks.load(case, info, [n])[n]
    if not d["ok"]:
        raise SimError(f"{n} 划不了结构化网格：{d['why']}。可以改选非结构化网格")
    items = info["edges"] if two else info["faces"]
    m = spec.get("mesh") or {}
    q = m.get("quality", "medium")
    ids = {i: f["name"] for i, f in enumerate(items) if n in f["bodies"]}
    h, sizes = plan["size"], {i: w for i, w in plan["faces"].items()}
    for r in refine:
        for i, f in ids.items():
            if f in (r.get("faces") or []):
                sizes[i] = min(r["size"], sizes.get(i, h))
    first = {i: g["first"] for g in (layers or {}).get("groups", []) for i, f in ids.items() if f in g["faces"]}
    N = spacing.Net(d, _thick(info))
    cap = (sizing.QT if spec["physics"] == "heat" and b["kind"] == "solid" else sizing.Q)[q]["budget2" if two else "budget"]
    fixed = m.get("size") or (m.get("bodies") or {}).get(n, {}).get("size")
    hold = isinstance(m.get("layers"), dict) and bool({"first", "y_plus", "n", "thickness"} & set(m["layers"]))
    k, t = N.size(h, sizes, first, float((layers or {}).get("ratio", 1.2)), [(within(z), z["size"]) for z in zones(spec, plan, refine, two)], float(m.get("growth", 1.2)), limit or (max_cells() if fixed else min(2.5 * cap, max_cells())), hold=hold)
    if N.cells() > 1.05 * max_cells():
        raise SimError(f"{n} 的结构化网格会有 {N.cells() / 1e4:.0f} 万个单元，这台电脑（内存 {config.memory():.0f} GB）算不动。把网格选粗一档，" + ("不指定边界层的第一层厚度，" if hold else "") + "或者改选非结构化网格")
    low = N.quality()
    if low <= 0.02:
        raise SimError(f"{n} 分出来的块在加密以后有翻转的单元，这个形状请改选非结构化网格")
    N.info = {"blocks": len(N.H), "cells": N.cells(), "form": d["form"], "coarsened": k if k > 1.05 else None, "worst": low, "finest": float(min(min(sizes.values(), default=h) * k, h * k)), "size": h * k, "layers": thicker(layers, t),
              "note": f"单元太多，尺寸放粗了 {k:.2g} 倍" + (f"，贴壁第一层加厚了 {t:.2g} 倍" if t > 1.05 else "") if k > 1.2 else ""}
    return N


def thicker(layers, t):
    """第一层加厚 t 倍以后的边界层：总厚度差不多，层数变少。"""
    if not layers or t <= 1.05:
        return layers
    r, out = layers["ratio"], []
    for g in layers["groups"]:
        n = max(1, round(g["n"] - math.log(t) / math.log(r)))
        out.append({**g, "first": g["first"] * t, "n": n, "thickness": g["first"] * t * ((r**n - 1) / (r - 1) if r > 1.0001 else n)})
    return {**layers, "groups": out}


def _thick(info):
    """二维拉成一格厚：厚度只影响文件，不影响结果。"""
    return float(np.ptp(np.array(info["bbox"])[:, :2], axis=0).max()) * 0.02


def zones(spec, plan, refine, two, wake=((0.5, 0.5, 2.0, 3.0), (1.2, 1.0, 6.0, 6.0))) -> list:
    """加密区：用户给的方框、圆柱，外流时物体周围和尾流。[{box: (低角, 高角)} 或 {rod: (起点, 终点, 半径)}, 都带 size]。
    wake: 尾流的方框往上游、两侧、下游各伸出几个物体长度，尺寸是物体表面的几倍。"""
    n, out = 2 if two else 3, []
    for r in refine:
        if r.get("box"):
            out.append({"box": tuple(np.array(v, float)[:n] for v in r["box"]), "size": float(r["size"])})
        elif r.get("cylinder"):
            a, b, R = r["cylinder"]
            out.append({"rod": (np.array(a, float), np.array(b, float), float(R)), "size": float(r["size"])})
    if plan.get("external") and (spec.get("mesh") or {}).get("wake", True) is not False:
        x0, x1 = (np.array(v, float)[:n] for v in plan["body_box"])
        L, w, d = float((x1 - x0).max()), float(plan["body_cell"]), _direction(spec)[:n]
        for up, side, down, f in wake:
            u, v = x0 - side * L, x1 + side * L
            for ax in range(n):
                if abs(d[ax]) > 0.35:
                    u[ax], v[ax] = (x0[ax] - up * L, x1[ax] + down * L) if d[ax] > 0 else (x0[ax] - down * L, x1[ax] + up * L)
            if w * f < plan["size"]:
                out.append({"box": (u, v), "size": w * f})
    return out


def within(z):
    """判断点在不在一个加密区里的函数。"""
    if "box" in z:
        lo, hi = z["box"]
        return lambda P: ((P[:, :len(lo)] >= lo) & (P[:, :len(lo)] <= hi)).all(1)
    a, b, R = z["rod"]

    def rod(P):
        t = (P - a) @ (b - a) / ((b - a) @ (b - a))
        return (t >= 0) & (t <= 1) & (np.linalg.norm(P - a - t[:, None] * (b - a), axis=1) <= R)
    return rod


def tell(N, name) -> str:
    q = N.info
    return f"{name}：{q['form']}，共 {q['blocks']} 块，约 {q['cells'] / 1e4:.1f} 万个六面体" if q["cells"] >= 1e4 else f"{name}：{q['form']}，共 {q['blocks']} 块，{q['cells']} 个单元"


def block_mesh(case, name, N, names, say, job) -> dict:
    """写 blockMeshDict，运行 blockMesh，返回读进来的网格（几何单位）。names: {面编号: 边界名}。"""
    work = case / "网格" / f"blocks_{name}"
    config.remove(work)
    work.mkdir(parents=True)
    write_dict(work, "system/blockMeshDict", spacing.block_dict(N, names, 1))
    write_dict(work, "system/controlDict", {"application": "blockMesh", "startFrom": "startTime", "startTime": 0, "stopAt": "endTime", "endTime": 1, "deltaT": 1, "writeControl": "timeStep", "writeInterval": 1, "writeFormat": "binary", "writePrecision": 12})
    for f in ("fvSchemes", "fvSolution"):
        stub(work, f"system/{f}")
    say(tell(N, name))
    rec = trace.of(say)
    rec.begin("fill", name, cmd="blockMesh", files=[f"网格/{work.name}/system/blockMeshDict"])
    runtime.run(["blockMesh"], work, job=job)
    M = read_mesh(work / "constant" / "polyMesh")
    rec.stage("fill", lambda p: p.volume(M) if not N.one else p.front(M), {"单元": trace.count(N.info["cells"]), "形状": "全部是六面体"})
    config.remove(work / "constant" / "polyMesh")
    if M["patches"].get("unlabelled", {}).get("n"):
        raise SimError(f"{name}：有 {M['patches']['unlabelled']['n']} 个外表面没有对上几何的面，请改选非结构化网格")
    return M


def mesh(case, info, spec, body, h, plan, refine, layers, region, say, job):
    """三维的一个部件。"""
    from . import plan as P_
    n = body["name"]
    N = net(case, info, spec, body, plan, layers, refine)
    trace.net(trace.of(say), case, n, N, info)
    M = block_mesh(case, n, N, P_.patches_of(info, spec, n), say, job)
    nc = P_.adopt(case, info, spec, n, M, region)
    return {"cells": nc, "mesher": "blocks", **result(N)}


def result(N) -> dict:
    return {k: N.info[k] for k in ("size", "finest", "layers", "blocks", "note") if N.info[k] or k == "layers"}


def planar(case, info, spec, plan, regions, how, say, job) -> dict:
    """二维和轴对称：拉成一格厚划好，取出一面的四边形，再按平台的办法拉成一层或楔形。"""
    from . import icem, topology
    from . import plan as P_
    m, s, out = spec.get("mesh") or {}, info["scale"], {}
    axi = info["dim"] == "axi"
    thick = float(m.get("thickness", 0)) * s or float(np.ptp(np.array(info["bbox"])[:, 0])) * s * 0.02
    iface, names = P_.interfaces(info), P_.names_of(info, False)
    for b in regions:
        n = b["name"]
        lay = P_.layer_spec(info, spec, b, plan[n])
        P_._start(case, info, spec, plan, [b], P_.MESHERS[how][1], trace.WAYS["icem-hexa" if how == "icem" else "blocks"], say)
        N = net(case, info, spec, b, plan[n], lay, P_.refinements(info, spec, b, plan[n]["size"]))
        trace.net(trace.of(say), case, n, N, info)
        tag = {**{i: f"e{i}" for i in names}, spacing.BACK: "back", spacing.FRONT: "front"}
        M = icem.hexa(case, info, spec, n, N, tag, say, job) if how == "icem" else block_mesh(case, n, N, tag, say, job)
        pts, quads, lines, tags = flatten(M)
        P, B, faces, tags = topology.extrude(pts * s, [quads], lines, tags, thick, math.radians(2.5) if axi else None)
        nm = {t: P_.interface_patch(info, spec, n, x)[0] if x in iface else x for t, x in names.items()}
        nm = {**nm, -2: "front", -3: "back"} if axi else {**nm, -2: "front_back", -3: "front_back"}
        tags = np.array([P_._canon(nm, t) for t in tags])
        types, extra = P_.patch_types(spec, info, set(nm.values()))
        types.update({"front": "wedge", "back": "wedge", "front_back": "empty"})
        for x in iface:
            if n in x.split("_to_"):
                q, other = P_.interface_patch(info, spec, n, x)
                types[q], extra[q] = ("mappedWall", P_.mapped(info, n, other)) if spec["physics"] == "heat" else ("wall", {})
        nc = topology.write_region(case / "计算" / "constant" / P_.region_dir(spec, n) / "polyMesh", P, B, faces, tags, nm, types, extra)
        out[n] = {"cells": nc, "mesher": how, **({"kind": "structured"} if how == "icem" else {}), **result(N)}
    return out


def flatten(M):
    """一格厚的网格 -> 平面的点、四边形、边界上的边和它们的编号。"""
    off, lab, x = M["off"], M["lab"], M["points"]
    get = lambda p: np.array([lab[off[i]:off[i + 1]] for i in range(p["start"], p["start"] + p["n"])])
    back = get(M["patches"]["back"])
    use = np.unique(back)
    new = np.full(len(x), -1)
    new[use] = np.arange(len(use))
    lines, tags = [], []
    for name, p in M["patches"].items():
        if name[0] == "e" and p["n"]:
            q = new[get(p)]
            k = np.sort(np.where(q >= 0, 1, 0), axis=1).sum(1)
            if (k != 2).any():
                raise SimError("二维网格的边界对不上")
            lines.append(q[q >= 0].reshape(-1, 2))
            tags.append(np.full(p["n"], int(name[1:])))
    return x[use][:, :2], new[back], np.concatenate(lines), np.concatenate(tags)
