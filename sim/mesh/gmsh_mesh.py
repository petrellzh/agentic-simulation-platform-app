"""用 Gmsh 划网格（单独的进程）：二维/轴对称流场和传热、固体的二阶四面体、薄壁共轭传热的四面体。

  python -m sim.mesh.gmsh_mesh 任务.json

任务由 mesh/plan.py 写。结果写成 npz（点、单元、边界面和标签），再由主进程转成 OpenFOAM 或 CalculiX 的格式。
Gmsh 是 GPL 软件，这里作为独立进程调用。
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np


def _import():
    import os
    d = os.environ.get("SIM_GMSH")                                    # 没有 pip 包的平台：gmsh.py 所在目录
    if d:
        sys.path.insert(0, d)
    import gmsh
    return gmsh


class Fail(Exception):
    pass


def match_faces(gmsh, info, dim):
    """Gmsh 里的面（二维时是边）对应到 faces.json 里的编号：比中心、面积、包围盒。"""
    occ = gmsh.model.occ
    out = {}
    if dim == 3:
        ref = [f for f in info["faces"] if f["kind"] != "mesh"]
        key = lambda f: (np.array(f["center"]), f["area"], np.array(f["bbox"]).ravel())
    else:
        ref = info["edges"]
        key = lambda e: (np.array(e["center"]), e["length"], None)
    diag = float(np.linalg.norm(np.subtract(info["bbox"][1], info["bbox"][0])))
    C = np.array([key(f)[0] for f in ref])
    A = np.array([key(f)[1] for f in ref])
    B = np.array([key(f)[2] for f in ref]) if dim == 3 else None
    for _, t in gmsh.model.getEntities(dim - 1):
        c, a = np.array(occ.getCenterOfMass(dim - 1, t)), occ.getMass(dim - 1, t)
        d = np.linalg.norm(C - c, axis=1) / diag + np.abs(A - a) / max(a, 1e-300) * 0.3
        k = int(np.argmin(d))
        near = np.flatnonzero(d < d[k] + 1e-4)
        if len(near) > 1 and dim == 3:                                # 中心和面积都一样（比如同一圆柱的两半）时再比包围盒
            b = np.array(gmsh.model.getBoundingBox(2, t))
            k = int(near[np.argmin(np.abs(B[near] - b).sum(1))])
        if d[k] > 0.02:
            raise Fail(f"几何里有一个面（中心 {np.round(c, 4).tolist()}）在 Gmsh 里对不上，可能是几何太复杂或有破面")
        out[t] = k
    return out, ref


def fields(gmsh, job, tags_by_name, dim, by_id):
    """尺寸场：全局尺寸、各面的局部尺寸、加密区。"""
    F = gmsh.model.mesh.field
    size, out = job["size"], []
    for r in job.get("refine", []):
        if r.get("faces"):
            t = sorted({x for n in r["faces"] for x in tags_by_name.get(n, [])})
            if not t:
                raise Fail(f"加密用到的面 {'、'.join(r['faces'])} 不存在")
            out += spread(gmsh, t, r["size"], r.get("distance", 2 * r["size"]), job, dim)
        elif r.get("box"):
            lo, hi = r["box"]
            b = F.add("Box")
            F.setNumber(b, "VIn", r["size"])
            F.setNumber(b, "VOut", size)
            for k, a in enumerate("XYZ"):
                F.setNumber(b, f"{a}Min", lo[k] if k < len(lo) else -1e22)
                F.setNumber(b, f"{a}Max", hi[k] if k < len(hi) else 1e22)
            F.setNumber(b, "Thickness", (size - r["size"]) / max(job.get("growth", 1.2) - 1, 0.05))
            out.append(b)
        elif r.get("cylinder"):
            p1, p2, rad = r["cylinder"]
            c = F.add("Cylinder")
            ax = np.subtract(p2, p1)
            mid = np.add(p1, p2) / 2
            for k, a in enumerate("XYZ"):
                F.setNumber(c, f"{a}Center", float(mid[k]))
                F.setNumber(c, f"{a}Axis", float(ax[k] / 2))
            F.setNumber(c, "Radius", rad)
            F.setNumber(c, "VIn", r["size"])
            F.setNumber(c, "VOut", size)
            out.append(c)
    return out


def local(gmsh, job, fmap, dim):
    """自动算出来的各个面的尺寸：尺寸相近的面合成一组。"""
    size, out, groups = job["size"], [], {}
    want = {int(i): w for i, w in job.get("local", [])}
    for t, k in fmap.items():
        if k in want:
            g = round(np.log(want[k] / size) / np.log(1.08))
            groups.setdefault(g, []).append((t, want[k]))
    for g in groups.values():
        w = min(x for _, x in g)
        out += spread(gmsh, [t for t, _ in g], w, w, job, dim)
    return out


def spread(gmsh, tags, w, reach, job, dim) -> list:
    """这些面（二维是边）上的尺寸是 w，离开 reach 以后按增长率变粗。返回尺寸场。"""
    F, size, ent = gmsh.model.mesh.field, job["size"], "CurvesList" if dim == 2 else "SurfacesList"
    b = np.array([gmsh.model.getBoundingBox(dim - 1, t) for t in tags])
    n, most = 1.5 * np.linalg.norm(b[:, 3:] - b[:, :3], axis=1).max() / w, 4e5 / len(tags)     # 距离是按面上的取样点算的，取样要比网格密
    d = F.add("Distance")
    F.setNumbers(d, ent, tags)
    F.setNumber(d, "Sampling", int(max(min(n, most), 200) if dim == 2 else max(min(n, most**0.5), 40)))
    h, c = F.add("Threshold"), F.add("Constant")
    for k, v in (("InField", d), ("SizeMin", w), ("SizeMax", size), ("DistMin", reach), ("DistMax", reach + (size - w) / (max(job.get("growth", 1.2), 1.05) - 1))):
        F.setNumber(h, k, v)
    F.setNumbers(c, ent, tags)                                        # 面本身直接给定尺寸，不受取样疏密影响
    F.setNumber(c, "VIn", w)
    return [h, c]


def show(gmsh, job, key, dim, cmd):
    """做完了一步：把现在的点、边、面存成一个文件，告诉主进程去画。只给界面看，出错也不影响划网格。"""
    if not job.get("show"):
        return
    try:
        M, d, w = gmsh.model.mesh, {}, {1: 2, 2: 3, 3: 4}
        tags, xyz, _ = M.getNodes()
        at = np.zeros(int(tags.max()) + 1, int)
        at[np.asarray(tags, int)] = np.arange(len(tags))
        for et, _, c in zip(*M.getElements(dim)):
            if int(et) in w:
                d[f"w{w[int(et)]}"] = at[np.asarray(c, int)].reshape(-1, w[int(et)])
        f = Path(job["show"]) / f"{Path(job['out']).stem}_{key}.npz"
        f.parent.mkdir(parents=True, exist_ok=True)
        np.savez(f, points=np.asarray(xyz).reshape(-1, 3), **d)
        n = {k: len(v) for k, v in d.items()}
        facts = {"棱边上的小段": n.get("w2")} if dim == 1 else {"三角形": n.get("w3"), "四边形": n.get("w4")}
        print("STAGE " + json.dumps({"key": key, "file": str(f), "cmd": cmd, "facts": facts}, ensure_ascii=False), flush=True)
    except Exception as e:
        print("没有存下这一步的画面", type(e).__name__, str(e)[:200], flush=True)


def main(job, note=""):
    gmsh = _import()
    folder = Path(job["folder"])
    info = json.loads((folder / "几何" / "faces.json").read_text(encoding="utf-8"))
    dim = 3 if info["dim"] == "3d" else 2
    gmsh.initialize(["", "-nopopup"], readConfigFiles=False)
    O = gmsh.option.setNumber
    O("General.Terminal", 1)
    O("General.NumThreads", job.get("threads", 1))
    O("Geometry.OCCAutoFix", 0)
    O("Geometry.OCCParallel", 0)
    gmsh.model.add("m")
    gmsh.model.occ.importShapes(str(folder / "几何" / "model.brep"), highestDimOnly=True)
    gmsh.model.occ.synchronize()
    ents = [t for _, t in gmsh.model.getEntities(dim)]
    # 单元属于哪个部件：按体积和中心对应导入顺序
    if len(ents) != len(info["order"]):
        raise Fail(f"几何里有 {len(info['order'])} 块实体，Gmsh 读到 {len(ents)} 块")
    body = {t: info["order"][i] for i, t in enumerate(sorted(ents))}
    want = set(job["bodies"])
    if want != set(info["order"]):                                    # 只划一部分部件：把别的删掉
        gmsh.model.occ.remove([(dim, t) for t in ents if body[t] not in want], recursive=False)
        gmsh.model.occ.synchronize()
        keep = {t for d, t in gmsh.model.getBoundary([(dim, t) for t in ents if body[t] in want], combined=False, oriented=False)}
        extra = [(dim - 1, t) for _, t in gmsh.model.getEntities(dim - 1) if t not in keep]
        if extra:
            gmsh.model.occ.remove(extra, recursive=True)
            gmsh.model.occ.synchronize()
        ents = [t for t in ents if body[t] in want]
    fmap, ref = match_faces(gmsh, info, dim)
    if job.get("sweep") is not None:                                  # 等截面的直柱体：只划一端的截面，回到主进程再拉伸
        from . import sweep
        ents, body, fmap, job["swept"] = sweep.prepare(gmsh, job, info, fmap, ents, body, Fail)
        dim = 2
    by_name, by_id = {}, {}
    for t, k in fmap.items():
        by_name.setdefault(ref[k]["name"], []).append(t)
        by_id[t] = k
    size = job["size"]
    O("Mesh.MeshSizeMax", size)
    asked = [size, *(r["size"] for r in job.get("refine", [])), *(w for _, w in job.get("local", []))]
    O("Mesh.MeshSizeMin", min(asked) / (8 if job.get("curvature") else 2))      # 只防止按曲率加密得过细，不能挡住要求的尺寸
    O("Mesh.MeshSizeFromPoints", 0)
    O("Mesh.MeshSizeFromCurvature", job.get("curvature", 0))
    O("Mesh.MeshSizeExtendFromBoundary", 1)
    fs = fields(gmsh, job, by_name, dim, by_id)
    fs += local(gmsh, job, fmap, dim)
    F = gmsh.model.mesh.field
    if fs:
        m = F.add("Min")
        F.setNumbers(m, "FieldsList", fs)
        F.setAsBackgroundMesh(m)
    O("Mesh.Algorithm", job.get("algo2", 6))
    O("Mesh.Algorithm3D", job.get("algo3", 10 if job.get("threads", 1) > 1 and not job.get("second") else 1))
    O("Mesh.Optimize", 1)
    if job.get("quads") and dim == 2:
        O("Mesh.RecombineAll", 1)
        O("Mesh.Algorithm", job.get("algo2", 8))
        O("Mesh.RecombinationAlgorithm", 1)
    grid = dim == 2 and job.get("transfinite") and structured(gmsh, ents, job, by_name, body)
    if job.get("layers") and dim == 2 and not grid:
        from . import layers2d
        d = layers2d.mesh(gmsh, job, ents, body, by_name, job.get("layer_scale", 1.0))
        save(job, {"points": d["points"], **{f"cell_{b}_{et}": c for (b, et), c in d["cells"].items()}, **{f"layer_{b}_{et}": c for (b, et), c in d["layer"].items()}, "face_1": d["edges"], "ftag_1": np.array([by_curve(by_id, c) for c in d["curve"]])}, d["names"], note)
        gmsh.finalize()
        return
    swept = job.get("sweep") is not None
    for k in range(1, dim + 1):                                       # 一步步来：先棱边，再表面，最后里面。和一次做完得到的网格质量一样
        gmsh.model.mesh.generate(k)
        if k < dim and not swept:
            show(gmsh, job, ("curves", "surface")[k - 1], k, f"generate({k})")
    if dim == 2 and job.get("second"):
        show(gmsh, job, "surface", 2, "generate(2)")
    if dim == 3 and job.get("second"):
        solid(gmsh, job)
    if dim == 3:
        gmsh.model.mesh.optimize("Netgen") if job.get("optimize") else None
    if job.get("second"):
        O("Mesh.HighOrderOptimize", 0)
        O("Mesh.SecondOrderLinear", 0)
        gmsh.model.mesh.setOrder(2)
        straighten(gmsh)
    export(gmsh, job, body, ents, by_id, dim, folder, note)
    gmsh.finalize()


def solid(gmsh, job):
    """固体的四面体填好了（还没有加中点）：存下来给界面画剖面。"""
    if not job.get("show"):
        return
    try:
        M = gmsh.model.mesh
        tags, xyz, _ = M.getNodes()
        at = np.zeros(int(tags.max()) + 1, int)
        at[np.asarray(tags, int)] = np.arange(len(tags))
        c = at[np.asarray(M.getElementsByType(4)[1], int)].reshape(-1, 4)
        f = Path(job["show"]) / f"{Path(job['out']).stem}_volume.npz"
        np.savez(f, points=np.asarray(xyz).reshape(-1, 3), tet=c)
        print("STAGE " + json.dumps({"key": "volume", "file": str(f), "cmd": "generate(3)", "facts": {"四面体": len(c)}}, ensure_ascii=False), flush=True)
    except Exception as e:
        print("没有存下这一步的画面", type(e).__name__, str(e)[:200], flush=True)


# 二阶单元：角点数、每条边（中间节点, 两端）、直边单元的雅可比 = 体积（面积）× 几倍
CURVED = {11: (4, [(4, 0, 1), (5, 1, 2), (6, 0, 2), (7, 0, 3), (8, 2, 3), (9, 1, 3)], 6.0), 9: (3, [(3, 0, 1), (4, 1, 2), (5, 2, 0)], 2.0), 16: (4, [(4, 0, 1), (5, 1, 2), (6, 2, 3), (7, 3, 0)], 0.25)}


def straighten(gmsh):
    """曲面上的中间节点会把个别单元拧坏：只把这些单元的边拉直，别处保留曲面的形状（全部拉直会让细圆柱变细、变软）。"""
    M = gmsh.model.mesh
    tags, xyz, _ = M.getNodes()
    at = np.zeros(int(tags.max()) + 1, int)
    at[tags.astype(int)] = np.arange(len(tags))
    X = np.asarray(xyz).reshape(-1, 3).copy()
    els = []
    for ty, (n, edges, f) in CURVED.items():
        e, c = M.getElementsByType(ty)
        if len(e):
            c = at[np.asarray(c, int)].reshape(len(e), -1)
            a = X[c]
            v = np.einsum("ij,ij->i", np.cross(a[:, 1] - a[:, 0], a[:, 2] - a[:, 0]), a[:, 3] - a[:, 0]) / 6 if ty == 11 else np.linalg.norm(np.cross(a[:, 1] - a[:, 0], a[:, 2] - a[:, 0]) if n == 3 else np.cross(a[:, 2] - a[:, 0], a[:, 3] - a[:, 1]), axis=1) / 2
            els.append((e, c, edges, 0.15 * f * np.abs(v)))
    moved = 0
    for _ in range(30):
        fix = {}
        for e, c, edges, low in els:
            for k in np.flatnonzero(np.asarray(M.getElementQualities(e, "minDetJac")) < low):
                for m, i, j in edges:
                    p = (X[c[k, i]] + X[c[k, j]]) / 2
                    if np.linalg.norm(X[c[k, m]] - p) > 1e-9 * np.linalg.norm(X[c[k, i]] - X[c[k, j]]):
                        fix[int(c[k, m])] = p
        if not fix:
            break
        for q, p in fix.items():
            X[q] = p
            M.setNode(int(tags[q]), p.tolist(), [])
        moved += len(fix)
    return moved


def structured(gmsh, ents, job, by_name, body):
    """所有区域都是四条边时用结构网格：相对的边（跨部件传递）分同样多份，贴着流体壁面的一端加密，细长方向把单元拉长。"""
    occ, M = gmsh.model.occ, gmsh.model.mesh
    ends, quad = {}, {}
    for s in ents:
        c = [t for _, t in gmsh.model.getBoundary([(2, s)], combined=False, oriented=False)]
        for t in c:
            ends[t] = [q for _, q in gmsh.model.getBoundary([(1, t)], combined=False, oriented=False)]
        if len(c) != 4 or any(len(ends[t]) != 2 for t in c) or len({q for t in c for q in ends[t]}) != 4:
            return False
        ring, at = [(c[0], 1)], ends[c[0]][1]
        while len(ring) < 4:
            t = next(t for t in c if t not in [r[0] for r in ring] and at in ends[t])
            sg = 1 if ends[t][0] == at else -1
            ring.append((t, sg))
            at = ends[t][1] if sg > 0 else ends[t][0]
        quad[s] = ring
    par, sign = {t: t for t in ends}, {t: 1 for t in ends}

    def find(t):
        k = 1
        while par[t] != t:
            k *= sign[t]
            t = par[t]
        return t, k
    for r in quad.values():
        for i in (0, 1):                                              # 第 i 条和第 i+2 条相对，方向相反
            (a, sa), (b, sb) = r[i], r[i + 2]
            (ra, ka), (rb, kb) = find(a), find(b)
            if ra != rb:
                par[rb], sign[rb] = ra, ka * kb * sa * sb * -1
    bl = job.get("layers") or {}
    wall = {c: g for g in bl.get("groups", []) for n in g["faces"] for c in by_name.get(n, [])}
    G = {}
    for t in ends:
        r, k = find(t)
        G.setdefault(r, {"curves": [], "low": None, "high": None, "across": []})["curves"].append((t, k))
    for s, r in quad.items():
        for i in range(4):
            t, sg = r[i]
            g, k = find(t)
            G[g]["across"].append(occ.getMass(1, r[(i + 1) % 4][0]))
            if body[s] in bl.get("bodies", []):
                for nb, end in ((r[i - 1][0], -1), (r[(i + 1) % 4][0], 1)):      # 这条边起点、终点处的相邻边
                    if nb in wall:
                        side = "high" if end * sg * k > 0 else "low"
                        G[g][side] = min(filter(None, (G[g][side], wall[nb]["first"])))
    div = {find(t)[0]: d for n, d in (job.get("divisions") or {}).items() for t in by_name.get(n, [])}
    for r, g in G.items():
        L = max(occ.getMass(1, t) for t, _ in g["curves"])
        size, lo, hi = job["size"], g["low"], g["high"]
        k, law, c = div.get(r), "Progression", 1.0
        if lo and hi:
            law, c = "Bump", min(0.999, max(min(lo, hi) / size, 1e-7))
            q = np.sqrt(1 - c)
            k = k or max(4, int(np.ceil(L / size * np.log((1 + q) / (1 - q)) / 2 / q)))
        elif lo or hi:
            t1, n = min(lo or hi, L / 3), k or max(3, int(np.ceil(L / size)))
            while True:
                x, y = 1.0, 3.0
                for _ in range(60):
                    m = (x + y) / 2
                    f = t1 * ((m**n - 1) / (m - 1) if m > 1 + 1e-9 else n)
                    x, y = (m, y) if f < L else (x, m)
                if k or x < 1.15 and t1 * x ** (n - 1) < 1.3 * size or n > 400:
                    break
                n += 1
            k, c = n, max(x, 1.0) if lo else 1 / max(x, 1.0)
        elif not k:
            ar = L / max(np.mean(g["across"]), 1e-300)
            k = max(1, int(np.ceil(L / size / (min(6.0, ar / 4) if ar > 6 else 1.0))))
        for t, sg in g["curves"]:
            M.setTransfiniteCurve(t, k + 1, law, c if law == "Bump" or sg > 0 else 1 / c)
    for s in ents:
        M.setTransfiniteSurface(s)
        M.setRecombine(2, s)
    return True


def export(gmsh, job, body, ents, by_id, dim, folder, note):
    M = gmsh.model.mesh
    tags, xyz, _ = M.getNodes()
    order = np.argsort(tags)
    pts = np.asarray(xyz).reshape(-1, 3)[order]
    idx = np.zeros(int(tags.max()) + 1, int)
    idx[tags[order]] = np.arange(len(tags))
    nn = {2: 3, 3: 4, 4: 4, 9: 6, 11: 10, 1: 2, 5: 8, 6: 6, 7: 5, 8: 3, 16: 8, 10: 9}
    names = sorted({body[t] for t in ents})
    data = {"points": pts}
    for bi, b in enumerate(names):
        got = {}
        for t in ents:
            if body[t] == b:
                for et, _, c in zip(*M.getElements(dim, t)):
                    got.setdefault(int(et), []).append(idx[np.asarray(c)].reshape(-1, nn[int(et)]))
        for et, c in got.items():
            data[f"cell_{bi}_{et}"] = np.concatenate(c)
    F, T = {}, {}
    for t, k in by_id.items():
        for et, _, c in zip(*M.getElements(dim - 1, t)):
            c = idx[np.asarray(c)].reshape(-1, nn[int(et)])
            F.setdefault(int(et), []).append(c)
            T.setdefault(int(et), []).append(np.full(len(c), k))
    for et in F:
        data[f"face_{et}"] = np.concatenate(F[et])
        data[f"ftag_{et}"] = np.concatenate(T[et])
    save(job, data, names, note)


def by_curve(by_id, c):
    return by_id.get(int(c), -1)


def save(job, data, names, note):
    out = Path(job["out"])
    out.parent.mkdir(parents=True, exist_ok=True)
    np.savez(out, **data)
    q = {}
    data = {k: v for k, v in data.items() if not k.startswith("layer_")}
    for bi, b in enumerate(names):
        q[b] = int(sum(len(v) for k, v in data.items() if k.startswith(f"cell_{bi}_")))
    print("RESULT " + json.dumps({"ok": True, "bodies": names, "cells": q, "nodes": len(data["points"]), "note": note, "layers": job.get("layers"), "swept": job.get("swept")}, ensure_ascii=False), flush=True)


def attempts(job):
    """二维边界层长不出来时依次改薄，最后不要边界层。"""
    yield job, ""
    if job.get("layers"):
        for f in (0.6, 0.35, 0.2):
            yield {**job, "layer_scale": f}, f"边界层太厚放不下，总厚度改为原来的 {f:.0%}"
        yield {**job, "layers": None}, "边界层放不下，这个网格没有边界层"


def run(job):
    err = None
    for j, note in attempts(job):
        try:
            return main(j, note)
        except Fail:
            raise
        except Exception as e:                                        # gmsh 抛的都是普通 Exception
            err = e
            print("RETRY", str(e)[:200], flush=True)
            try:
                _import().finalize()
            except Exception:
                pass
    raise err


if __name__ == "__main__":
    try:
        run(json.loads(Path(sys.argv[1]).read_text(encoding="utf-8")))
    except Fail as e:
        print("RESULT " + json.dumps({"ok": False, "error": str(e)}, ensure_ascii=False))
    except Exception as e:                                            # gmsh 抛的都是普通 Exception
        tip = "。几何里有很尖的圆锥时，先把锥尖削成半径 0.3 mm 左右的小圆面" if "overlapping" in str(e) or "HXT" in str(e) else ""
        print("RESULT " + json.dumps({"ok": False, "error": f"Gmsh 划网格失败：{str(e)[:500]}{tip}"}, ensure_ascii=False))
