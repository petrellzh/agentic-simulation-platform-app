"""ICEM CFD：用这台电脑上装好的 ICEM CFD 划网格，再接到 OpenFOAM。

平台写一个 ICEM 的脚本（Tcl），让 ICEM 在后台运行它（不开窗口），导出 Fluent 格式的网格，读回来写成 OpenFOAM 的网格。
  结构化    Hexa：分块和疏密用平台自己算好的那一套（blocks.py、spacing.py），块、弯边、节点分布、边界都由脚本逐个建出来
  非结构化  Tetra 八叉树四面体，再从壁面长 Prism 棱柱层；尺寸、加密区、边界层和平台其他划法用同一套规则
脚本、几何、分块文件和网格都留在“网格/icem_部件名”里，可以在 ICEM 里打开接着改。

ICEM 里的 Tcl 是 8.4 版，脚本只用那时就有的写法，而且全部是英文字母：它读不了带中文或空格的路径。
"""
from __future__ import annotations

import math
import os
import re
import threading
import time
from pathlib import Path

import numpy as np

from .. import config
from ..config import WIN, SimError, max_cells, memory
from ..foam import runtime
from . import blocks, find, fluent, sizing, spacing, structured
from .snappy import feature_edges, level, surface

ORDER = (0, 4, 1, 5, 3, 7, 2, 6)                                      # blockMesh 的顶点次序 -> ICEM 的：000 001 100 101 010 011 110 111
STEP = {"start": "启动", "geometry": "读入几何", "blocks": "建块", "edges": "设置边和节点分布", "hexa": "生成六面体", "tetra": "划四面体", "smooth": "改善质量", "prism": "长棱柱层", "export": "导出网格"}


# ---------------------------------------------------------------- 平台来调用的两个入口
def mesh(case, info, spec, body, h, plan, refine, layers, region, say, job):
    """三维的一个部件。"""
    from . import plan as P_
    name, kind = body["name"], (spec.get("mesh") or {}).get("kind") or "unstructured"
    if kind == "structured":
        N = structured.net(case, info, spec, body, plan, layers, refine)
        M = hexa(case, info, spec, name, N, P_.patches_of(info, spec, name), say, job)
        more = structured.result(N)
    else:
        M, more = tetra(case, info, spec, body, h, plan, refine, layers, say, job)
    return {"cells": P_.adopt(case, info, spec, name, M, region), "mesher": "icem", "kind": kind, **more}


def hexa(case, info, spec, name, N, names, say, job) -> dict:
    """结构化网格。names: {面编号: 边界名}。"""
    lo, hi = N.V.min(0), N.V.max(0)
    k = unit(float((hi - lo).max()))
    work, part = folder(case, name), parts(name, names.values())
    vol, V = part[None], N.V * k
    size = float(np.ptp(V, axis=0).max())
    tin(work / "geo.tin", part.values(), size, points={f"V{i}": v for i, v in enumerate(V)})
    curves, edges = [], []
    for i, ((a, b), p) in enumerate(N.E.items()):
        curves.append(curve(f"C{i}", p * k) + f"\nsim_on {a} {b} C{i}")
    for a, b in N.edges:
        n, (h1, r1, h2, r2) = N.count(a, b), ends(N, a, b)
        edges.append(f"{a} {b} {n + 1} {num(h1 * k)} {num(r1)} {num(h2 * k)} {num(r2)}")
    faces = {tuple(sorted(h[i] for i in f)): tuple(h[i] for i in f) for h in N.H for f in blocks.HEX}
    z = lambda q: f"{q[0]} {q[1]} {q[3]} {q[2]}"                      # ICEM 认面用的次序是 00 01 10 11，不是绕一圈
    say(f"{structured.tell(N, name)}，交给 ICEM CFD 生成")
    rows = lambda it: "\n".join(it)
    far = apart(V, size)
    text = rows([
        f"set sim_fam {vol}", f"set sim_parts {{{' '.join(part.values())} CURVES}}", f"set sim_total {len(N.H)}", f"set sim_reach {num(size)}",
        "array set sim_at {", *(f"{i} {{{vec(v)}}}" for i, v in enumerate(V)), "}",
        "array set sim_put {", *(f"{i} {{{vec(far.get(i, v))}}}" for i, v in enumerate(V)), "}",
        HEXA_PROCS,
        "proc sim_blocks {} {\nsim_start", *(f"sim_block {{{' '.join(str(h[i]) for i in ORDER)}}}" for h in N.H), f"sim_check {len(N.H)} {len(V)}\n}}",
        "proc sim_curves {} {", *curves, "}",
        "set sim_edges {", *edges, "}",
        "set sim_faces {", *(z(q) for q in faces.values()), "}",
        "set sim_labels {", *(f"{part[names[t]]} {z(q)}" for *q, t in N.F), "}",
        "sim_step geometry", "sim_step blocks", "sim_step edges", "sim_step hexa"])
    area = {}
    for *q, t in N.F:
        area[names[t]] = area.get(names[t], 0) + blocks.face(N, *q)
    return finish(case, info, name, names, work, text, part, k, say, job, volume(N) * k**3, area)


def tetra(case, info, spec, body, h, plan, refine, layers, say, job):
    """非结构化网格：四面体加棱柱层。"""
    from . import plan as P_
    name, names, m = body["name"], P_.patches_of(info, spec, body["name"]), spec.get("mesh") or {}
    said = m.get("size") or (m.get("bodies") or {}).get(name, {}).get("size")
    if not said:                                                      # 同样的尺寸，四面体的单元数是六面体的好几倍
        h, plan = h * 1.6, {**plan, "faces": {i: w * (1.6 if w > 0.9 * h else 1.25) for i, w in plan["faces"].items()}}      # 要画得准的小曲面少放粗一点
    P, T, F = surface(case, info, name)
    k = unit(float(np.ptp(P, axis=0).max()))
    P = P * k
    work, part = folder(case, name), parts(name, names.values())
    want = {i: min([plan["faces"].get(i, h), *(r["size"] for r in refine if info["faces"][i]["name"] in (r.get("faces") or []))]) for i in names}
    near = [{"near": P[T[np.isin(F, [i for i in names if info["faces"][i]["name"] in r["faces"]])]].reshape(-1, 3), "d": float(r["distance"]) * k, "size": r["size"]} for r in refine if r.get("faces") and r.get("distance")]
    tag = np.array([list(part).index(names[i]) for i in F])
    E = feature_edges(P, T, tag)
    lines, corners = chains(P, E)
    areas = [*structured.zones(spec, plan, refine, False, ((0.35, 0.35, 1.6, 4.0), (0.9, 0.8, 4.5, 8.0))), *near]
    grow = prism(info, names, part, layers, k)
    cap = min(4 * sizing.Q[m.get("quality", "medium")]["budget"], 0.8 * max_cells())
    area, thin = {}, {}
    for i, n in names.items():
        area[n] = area.get(n, 0) + info["faces"][i]["area"]
    for behind in (False, True):                                      # 三角形比缝宽、比翅片厚时，八叉树会把那一片抹掉
        for i, d in sizing.gaps(case, info, name, behind).items():
            thin[i] = min(thin.get(i, math.inf), max(0.9 * d, want[i] / 8))
    h0, want0, areas0, lost = h, want, areas, []
    for left in (2, 1, 0):
        h, want, n, rough = octree(P, T, F, h0, want0, areas0, k, grow[0] if grow else 0, None if said else cap, thin)
        areas = [{**z, "size": z["size"] * rough} for z in areas0]
        if n > 3 * max_cells():
            tight = lost or sorted({names[i] for i, v in want.items() if v == thin.get(i) and v < 0.9 * rough * want0[i]})
            if tight:
                raise SimError(f"{name} 里有很薄的片或很窄的缝（{'、'.join(tight[:4])}），非结构化网格要划到 {min(want.values()):.3g} 才放得下，大约 {n / 1e4:.0f} 万个单元，这台电脑（内存 {memory():.0f} GB）算不动。可以改用结构化网格，或者把太薄的地方加厚、去掉")
            _big(name, n)
        fit = lambda w: 2.0 ** -level(h, w)                           # 最大尺寸当作 1，其余写成它的二分之几，ICEM 就不会自己往细里取整
        fine = h * min(fit(w) for w in [h, *want.values()])
        tin(work / "geo.tin", part.values(), 1, ref=h * k, points={f"P{i}": P[i] for i in corners},
            curves={f"C{i}": (P[q], f"P{q[0]}", f"P{q[-1]}") for i, q in enumerate(lines)},
            surfaces={f"S{i}": (part[names[i]], P, T[F == i], fit(want[i])) for i in names},
            zones=[(hull(z, k), fit(z["size"])) for z in areas if level(h, z["size"])],
            inside={part[None]: [np.array(p) * k for p in body["inside"]]})
        say(f"{name}：ICEM CFD 四面体，尺寸 {h:.4g}，局部最细 {fine:.3g}" + (f"，棱柱层 {grow[0]} 层" if grow else "") + (f"。估计单元太多，尺寸已经放粗 {rough:.2g} 倍" if rough > 1.2 else ""))
        text = TETRA.format(tol=num(1e-3 * fine * k), ref=num(h * k)) + (PRISM.format(n=grow[0], h=num(grow[1][0][1]), r=num(grow[1][0][2]), fams=" ".join(f"{{{f} height {num(a)} ratio {num(r)}}}" for f, a, r in grow[1])) if grow else "")
        try:
            M = finish(case, info, name, names, work, text, part, k, say, job, closed(P, T), area, again=left > 0)
            break
        except Lost as e:
            lost = e.names
            say(f"{name}：{'、'.join(lost[:4])} 有一部分太薄，没有划出来，加密一级再划")
            thin |= {i: h * fit(want[i]) / 2 for i in names if names[i] in lost}
            folder(case, name)
    more = {"size": h, "finest": fine, "layers": layers, **({"note": f"单元太多，尺寸放粗了 {rough:.2g} 倍"} if rough > 1.2 else {})}
    if grow and not wedges(M):
        more["note"] = "ICEM CFD 没有在壁面上长出棱柱层，现在贴着壁面的是四面体，壁面摩擦和换热会不准"
    return M, more


def octree(P, T, F, h, want, areas, k, layers, cap, thin):
    """八叉树的尺寸只能一半一半地细分。调整最大尺寸，让三角形最多的那个面正好得到要的尺寸；估计的单元数超过 cap 就整体放粗，
    但是不超过 thin：{面: 最大能用多大}，这一部分单元省不掉，不够时放宽 cap。
    返回 (最大尺寸, {面: 尺寸}, 估计的单元数, 放粗了多少倍)。P 已经乘过 k，其余都是几何单位。"""
    a, b, c = (P[T[:, i]] / k for i in range(3))
    A = np.linalg.norm(np.cross(b - a, c - a), axis=1) / 2
    area = {i: float(A[F == i].sum()) for i in want}
    lo, hi, vol, rough = P.min(0) / k, P.max(0) / k, closed(P, T) / k**3, 1.0
    room = [(float(np.prod(np.clip(np.minimum(q.max(0), hi) - np.maximum(q.min(0), lo), 0, None))), z["size"]) for z in areas for q in [np.array(hull(z, k)) / k]]
    must = sum(area[i] / (0.43 * v**2) for i, v in thin.items() if i in area) * (layers + 8)
    while True:
        w = {i: min(v * rough, thin.get(i, math.inf)) for i, v in want.items()}
        most = max(w, key=lambda i: area[i] / w[i] ** 2)
        H = w[most] * 2.0 ** round(math.log2(max(h * rough / w[most], 1)))
        size = lambda x: H * 2.0 ** -level(H, x)
        # 贴着表面的每个三角形上有几层棱柱，再往外大约 8 个四面体；一个四面体的体积约 0.1 个边长的立方
        n = sum(area[i] / (0.43 * size(w[i]) ** 2) for i in w) * (layers + 8) + sum(v / (0.1 * size(s * rough) ** 3) for v, s in room if s * rough < H) + vol / (0.1 * H**3)
        if cap is None or n <= max(cap, 1.3 * must + 0.3 * cap) or rough > 5:
            return H, w, n, rough
        rough *= 1.08


# ---------------------------------------------------------------- 写给 ICEM 的几何文件
def tin(path, families, size, points=None, curves=None, surfaces=None, zones=(), inside=None, ref=1):
    """ICEM 的几何文件（.tin），表面和线都用三角形、折线表示。长度已经换算过；网格尺寸都是 ref 的多少倍。"""
    out = ["// tetin file version 1.1", "// written by the simulation platform", "", "set_triangulation_tolerance 0.001"]
    out += [f"define_family {f} color {c}" for f, c in zip([*families, "CURVES", "POINTS"], np.resize([3407820, 16711680, 65280, 255, 16776960, 65535, 16711935, 12465088, 8532972, 11586867], len(families) + 2))]
    out += [f"prescribed_point {vec(p)} family POINTS name {n}" for n, p in (points or {}).items()]
    for i, (p, w) in enumerate(zones):
        out += [f"define_density_poly npnts {len(p)} size {num(w)} size_ratio 1.2 name density.{i}", *map(vec, p)]
    for n, (p, a, b) in (curves or {}).items():
        out += [f"define_curve family CURVES tetra_size 1e+10 name {n} vertex1 {a} vertex2 {b}", f"unstruct_curve n_points {len(p)} n_edges {len(p) - 1}", *map(vec, p), *(f"{i} {i + 1}" for i in range(len(p) - 1))]
    for n, (f, P, T, w) in (surfaces or {}).items():
        u, t = np.unique(T, return_inverse=True)
        out += [f"define_surface name {n} family {f} tetra_size {num(w)}", f"unstruct_mesh n_points {len(u)} n_triangles {len(T)}", *map(vec, P[u]), *(f"{a} {b} {c}" for a, b, c in t.reshape(-1, 3))]
    out += ["affix 0"]
    out += [f"material_point {vec(p)} name {f}.{i + 1} family {f}" for f, ps in (inside or {}).items() for i, p in enumerate(ps)]
    out += [f"define_model {num(size)} reference_size {num(ref)}", "return", ""]
    path.write_text("\n".join(out), encoding="ascii", newline="\n")


def chains(P, E):
    """特征边连成线：在岔口、拐角处断开。返回 ([点的编号…], 所有端点)。"""
    to = {}
    for i, (a, b) in enumerate(E.tolist()):
        to.setdefault(a, []).append((b, i))
        to.setdefault(b, []).append((a, i))
    d = lambda a, b: (P[b] - P[a]) / max(np.linalg.norm(P[b] - P[a]), 1e-300)
    stop = {a for a, q in to.items() if len(q) != 2 or d(q[0][0], a) @ d(a, q[1][0]) < math.cos(math.radians(40))}
    used, out = np.zeros(len(E), bool), []

    def walk(a, b, i):
        line = [a, b]
        used[i] = True
        while line[-1] not in stop and line[-1] != a:
            n = next(((c, j) for c, j in to[line[-1]] if not used[j]), None)
            if n is None:
                break
            used[n[1]] = True
            line.append(n[0])
        return line
    for a in sorted(stop):
        out += [walk(a, b, i) for b, i in to[a] if not used[i]]
    for i in range(len(E)):                                           # 剩下的是没有拐角的闭合圈，分成两条线
        if not used[i]:
            q = walk(*map(int, E[i]), i)
            k = len(q) // 2
            out += [q[: k + 1], q[k:]] if len(q) > 3 else [q]
    return out, sorted({q[j] for q in out for j in (0, -1)})


def hull(z, k):
    """加密区的顶点：方框 8 个；圆柱用外切的八棱柱；离某些面多近，用它们外扩以后的方框。"""
    if "near" in z:
        lo, hi = z["near"].min(0) - z["d"], z["near"].max(0) + z["d"]
    elif "rod" in z:
        a, b, R = z["rod"][0] * k, z["rod"][1] * k, z["rod"][2] * k / math.cos(math.pi / 8)
        w = (b - a) / np.linalg.norm(b - a)
        u = np.cross(w, np.eye(3)[np.abs(w).argmin()])
        u /= np.linalg.norm(u)
        v = np.cross(w, u)
        return [c + R * (math.cos(t) * u + math.sin(t) * v) for c in (a, b) for t in np.arange(8) * math.pi / 4]
    else:
        lo, hi = (x * k for x in z["box"])
    return [np.array([(lo, hi)[i][0], (lo, hi)[j][1], (lo, hi)[l][2]]) for i in (0, 1) for j in (0, 1) for l in (0, 1)]


def prism(info, names, part, layers, k):
    """棱柱层：(层数, [(部件, 第一层厚度, 变化率)])。ICEM 的层数对所有壁面是同一个数，所以让各个面的变化率去凑各自最外层的厚度。"""
    if not layers or not layers["groups"]:
        return None
    n = int(np.median([g["n"] for g in layers["groups"]]))
    out = {}
    for g in layers["groups"]:
        a, last = g["first"], g["first"] * layers["ratio"] ** (g["n"] - 1)
        r = layers["ratio"] if n < 2 else float(np.clip((last / a) ** (1 / (n - 1)), 1.05, 1.5))
        for p in {part[names[i]] for i in names if info["faces"][i]["name"] in g["faces"]}:
            if p not in out or a * k < out[p][0]:
                out[p] = (a * k, r)
    return n, [(p, *v) for p, v in sorted(out.items())]


# ---------------------------------------------------------------- 小工具
num = lambda x: f"{float(x) + 0.0:.12g}"
vec = lambda p: " ".join(num(x) for x in p)


def unit(L) -> float:
    """长度乘多少再交给 ICEM。它有一些绝对的容差（约千分之一），太大、太小的模型先换算到几百。"""
    return 1.0 if 10 <= L < 1e4 else 10.0 ** (2 - math.floor(math.log10(L)))


def folder(case, name) -> Path:
    work = case / "网格" / f"icem_{re.sub(r'[^A-Za-z0-9_-]', '_', name)}"
    config.remove(work)
    work.mkdir(parents=True)
    return work


def parts(body, names) -> dict:
    """平台的名字 -> ICEM 的部件名（大写英文、数字、下划线）。None 是实体本身。"""
    out, taken = {}, {"CURVES", "POINTS", "GEOM", "ORFN", "VORFN"}
    for n in [None, *dict.fromkeys(names)]:
        s = re.sub(r"[^A-Z0-9_]", "_", (body if n is None else n).upper())
        s = s[:40] if re.match(r"[A-Z]", s) else ("BODY" if n is None else f"FACE{len(out)}")
        t, i = s, 2
        while t in taken:
            t, i = f"{s}_{i}", i + 1
        taken.add(t)
        out[n] = t
    return out


def ends(N, a, b) -> tuple:
    """a → b 两头第一格的大小和变化率 (h1, r1, h2, r2)。某一头没有加密时大小写 0，由 ICEM 自己接上。"""
    w = np.diff(N.marks(a, b)) * float(N.L[N.at[min(a, b), max(a, b)]])
    _, r1, _, r2 = N.end(a, b)
    fine = lambda h, r: (float(h), r) if h < 0.98 * w.max() else (0.0, 2.0)
    return *fine(w[0], r1), *fine(w[-1], r2)


def apart(V, size) -> dict:
    """靠得太近的顶点：ICEM 用坐标建块时会把它们并成一个，所以先建在远处各不相同的位置，再挪回来。"""
    out = {}
    for i, v in enumerate(V):
        d = np.linalg.norm(V - v, axis=1)
        d[i] = np.inf
        if d.min() < 2e-3 * size:
            out[i] = v + size * np.array([20.0 + 3 * i, 7.0 * (i % 7), 5.0 * (i % 11)])
    return out


def curve(name, p) -> str:
    """弯边对应的线：圆弧用精确的圆弧，其余用过这些点的样条。"""
    if q := spacing.arc(p):
        c, R, x, n, t = q
        return f"ic_geo_cre_crv_arc_ctr_rad CURVES {name} {{{vec(c)}}} {{{vec(x)}}} {{{vec(n)}}} {num(R)} 0 {num(math.degrees(t))}"
    return f"ic_geo_cre_bsp_crv_n_pnts CURVES {name} {{{' '.join('{' + vec(x) + '}' for x in p)}}} {num(1e-6 * float(np.ptp(p, axis=0).max()))}"


def volume(N) -> float:
    return sum(blocks.jac(N.block(h))[1] for h in N.H)


def closed(P, T) -> float:
    """封闭表面围住的体积。"""
    a, b, c = (P[T[:, i]] - P.mean(0) for i in range(3))
    return abs(float(np.einsum("ij,ij->i", a, np.cross(b, c)).sum())) / 6


def wedges(M) -> bool:
    """有没有棱柱单元：看边界内侧的面里有没有四边形。"""
    n = np.diff(M["off"])[: len(M["neighbour"])]
    return bool((n == 4).any())


# ---------------------------------------------------------------- 脚本里固定的部分（Tcl 8.4）
# ICEM 自己有几千个过程和全局变量，所以这里的名字一律用 sim_ 开头，步骤都写成过程，里面用的是局部变量
HEAD = """# Mesh script for ANSYS ICEM CFD, written by the simulation platform.
# All lengths are model lengths ({unit}) times {k}.
# To run it again: icemcfd -batch -script mesh.tcl   (or File > Replay Scripts > Run from script file)
if {{[file isdirectory {{{dir}}}]}} {{cd {{{dir}}}}}
proc sim_note {{text}} {{
    regsub -all {{[\\r\\n]+}} $text {{ | }} text
    set f [open progress.txt a]
    puts $f $text
    close $f
}}
proc sim_step {{name}} {{
    global errorInfo
    sim_note "AT $name"
    if {{[catch {{sim_$name}} msg]}} {{
        sim_note "FAILED $name $msg"
        sim_note "TRACE $errorInfo"
        exit
    }}
}}
sim_note "AT start"
catch {{sim_note "TCL [info patchlevel]"}}
catch {{sim_note "VERSION [ic_get_global Version]"}}
"""

HEXA_PROCS = """proc sim_geometry {} {
    global sim_parts
    ic_load_tetin geo.tin
    foreach f $sim_parts {ic_geo_new_family $f}
}
proc sim_start {} {
    global sim_fam sim_known sim_done
    set sim_done 0
    ic_hex_new_blocking {} $sim_fam {{100000 100000 100000} {100010 100010 100010}} {} 110
    set seed [ic_hex_select_blocks 1 no_highlight all m $sim_fam]
    eval ic_hex_delete_blocks numbers $seed
    foreach n [ic_hex_select_nodes 1 all m $sim_fam node_numbers] {set sim_known($n) 1}
}
# One block. Vertices that exist already are given by number, new ones by position.
proc sim_block {names} {
    global sim_fam sim_at sim_put sim_id sim_known sim_reach sim_done sim_total
    set list {}
    set fresh {}
    foreach v $names {
        if {[info exists sim_id($v)]} {lappend list $sim_id($v)} else {lappend list $sim_put($v); lappend fresh $v}
    }
    eval ic_hex_create_block $sim_fam $list $sim_fam
    if {[llength $fresh]} {
        set new {}
        foreach n [ic_hex_select_nodes 1 all m $sim_fam node_numbers] {
            if {![info exists sim_known($n)]} {lappend new $n; set sim_known($n) 1}
        }
        if {[llength $new] != [llength $fresh]} {error "[llength $fresh] new vertices expected, [llength $new] made: vertices too close together were merged"}
        foreach v $fresh {
            foreach {x y z} $sim_put($v) break
            set best -1
            set near 0
            foreach n $new {
                foreach {a b c} [ic_hex_get_node_location $n] break
                set d [expr {abs($a-$x)+abs($b-$y)+abs($c-$z)}]
                if {$best < 0 || $d < $near} {set best $n; set near $d}
            }
            if {$near > 1e-3*$sim_reach} {error "vertex $v was not made at its position ($near away)"}
            set sim_id($v) $best
            foreach {x y z} $sim_at($v) break
            if {$near > 0 || $sim_put($v) ne $sim_at($v)} {ic_hex_set_node_location x $x y $y z $z node_numbers [list $best]}
        }
    }
    incr sim_done
    if {$sim_done % 20 == 0} {sim_note "BLOCK $sim_done $sim_total"}
}
proc sim_check {nb nv} {
    global sim_fam
    set b [llength [ic_hex_select_blocks 1 no_highlight all m $sim_fam]]
    set v [llength [ic_hex_select_nodes 1 all m $sim_fam node_numbers]]
    if {$b != $nb || $v != $nv} {error "$b blocks and $v vertices, expected $nb and $nv"}
}
proc sim_on {a b curve} {
    global sim_id
    ic_hex_set_edge_projection $sim_id($a) $sim_id($b) 0 1 $curve
}
# Everything free first, then curved edges, node counts and spacing, then the boundary names of the outer faces.
proc sim_edges {} {
    global sim_fam sim_id sim_edges sim_faces sim_labels
    foreach n [ic_hex_select_nodes 1 all m $sim_fam node_numbers] {ic_hex_set_node_projection $n to_none}
    foreach {a b n h1 r1 h2 r2} $sim_edges {ic_hex_set_edge_projection $sim_id($a) $sim_id($b) 0 3 0}
    foreach {a b c d} $sim_faces {ic_hex_unproject_face node_numbers [list $sim_id($a) $sim_id($b) $sim_id($c) $sim_id($d)]}
    sim_curves
    foreach {a b n h1 r1 h2 r2} $sim_edges {ic_hex_set_mesh $sim_id($a) $sim_id($b) n $n h1 $h1 h2 $h2 r1 $r1 r2 $r2 lmax 0 default unlocked}
    foreach {f a b c d} $sim_labels {ic_hex_project_face node_numbers [list $sim_id($a) $sim_id($b) $sim_id($c) $sim_id($d)] $f}
}
proc sim_hexa {} {
    global sim_fam sim_parts
    eval ic_hex_create_mesh $sim_parts proj 2 dim_to_mesh 3
    catch {sim_note "QUALITY [lindex [split [ic_hex_ratio_histogram 20 $sim_fam proj 2 -type determinant minval -1 maxval 1 new_format] \\n] 0]"}
    ic_hex_save_blocking hex.blk
    ic_save_tetin hex.tin
    eval ic_hex_write_file ./hex.uns $sim_parts proj 2 dim_to_mesh 3 no_boco
    if {[ic_uns_is_loaded]} {ic_unload_mesh 1}
    ic_uns_load ./hex.uns 3 0 {} 1
}
"""

TETRA = """proc sim_geometry {{}} {{ic_load_tetin geo.tin}}
proc sim_tetra {{}} {{
    ic_set_global geo_cad {tol} toler
    ic_set_meshing_params global 0 gref {ref} gmax 1 gfast 0 gedgec 0.2 gnat 0 gcgap 1 gnatref 10
    ic_save_tetin work.tin
    ic_run_tetra work.tin ./tetra.uns run_cutter 1 delete_auto 1 run_smoother 0 fix_holes 1 n_processors 1 in_process 1 auto_vol 1 log ./tetra.log
    if {{![ic_uns_is_loaded]}} {{ic_uns_load ./tetra.uns 3 0 {{}} 1}}
}}
proc sim_smooth {{}} {{
    catch {{ic_smooth_elements map all upto 0.4 iterations 5 fix_families {{}} n_processors 1 smooth TRI_3 float TETRA_4 laplace 1}}
    ic_smooth_elements map all upto 0.4 iterations 5 prism_warp_weight 0.5 fix_families {{}} n_processors 1 smooth TETRA_4 float PENTA_6 freeze TRI_3
    ic_smooth_elements map all upto 0.4 iterations 5 prism_warp_weight 0.5 fix_families {{}} metric Quality n_processors 1 smooth TETRA_4 smooth TRI_3 float PENTA_6
    catch {{ic_delete_empty_parts}}
}}
sim_step geometry
sim_step tetra
sim_step smooth
"""

PRISM = """proc sim_prism {{}} {{
    ic_save_unstruct tetra2.uns 1 {{}} {{}} {{}}
    # layer heights are lengths, not multiples of the scale factor
    ic_set_meshing_params global 0 gref 1.0
    ic_save_tetin prism.tin
    if {{[catch {{ic_run_prism prism.tin tetra2.uns prism.uns layers {n} height {h} ratio {r} family {{{fams}}}}} msg]}} {{sim_note "NOPRISM $msg"}}
    if {{![file exists prism.uns]}} {{sim_note "NOPRISM no result file"; return}}
    if {{[ic_uns_is_loaded]}} {{ic_unload_mesh 1}}
    ic_uns_load ./prism.uns 3 0 {{}} 1
    catch {{ic_smooth_elements map all upto 0.4 iterations 5 prism_warp_weight 0.5 fix_families {{}} n_processors 1 smooth TETRA_4 smooth TRI_3 freeze PENTA_6}}
    catch {{ic_smooth_elements map all upto 0.1 iterations 3 prism_warp_weight 0.5 fix_families {{}} n_processors 1 smooth TETRA_4 smooth TRI_3 float PENTA_6}}
}}
sim_step prism
"""

# 求解器的名字在不同版本里大小写不一样；导出程序也有几种叫法，前一种没有写出文件就用下一种
EXPORT = """proc sim_export {{}} {{
    set msg {{}}
    catch {{ic_uns_check_duplicate_numbers}}
    catch {{ic_uns_renumber_all_elements 1 1}}
    ic_save_unstruct body.uns 1 {{}} {{}} {{}}
    catch {{ic_uns_set_modified 1}}
    if {{[catch {{ic_boco_solver {{ANSYS Fluent}}; ic_solution_set_solver {{ANSYS Fluent}} 1}}]}} {{
        catch {{ic_boco_solver {{Ansys Fluent}}; ic_solution_set_solver {{Ansys Fluent}} 1}}
    }}
    foreach f {{{walls}}} {{catch {{ic_boco_set $f {{{{1 WALL 0}}}}}}}}
    catch {{ic_boco_save body.fbc}}
    set tool {{{tool}}}
    catch {{ic_exec $tool -dom body.uns -b body.fbc ./body}} msg
    if {{![file exists body.msh]}} {{catch {{ic_exec $tool -dom body.uns ./body}} msg}}
    if {{![file exists body.msh]}} {{catch {{ic_create_output {{Ansys Fluent}} [file join [pwd] body.uns] outfile [file join [pwd] body.msh] bocofile [file join [pwd] body.fbc] dim2d 0}} msg}}
    if {{![file exists body.msh]}} {{sim_note "NOEXPORT $msg"}}
}}
sim_step export
sim_note "DONE"
exit
"""


# ---------------------------------------------------------------- 运行 ICEM，把网格读回来
class Lost(Exception):
    """有的面没有划出来，或者只划出一部分。names: 边界名。"""
    def __init__(self, names):
        super().__init__(names)
        self.names = names


def finish(case, info, name, names, work, text, part, k, say, job, whole, area, again=False) -> dict:
    """运行脚本，读回网格（几何单位）。names: {面编号: 边界名}，whole: 应有的体积，area: {边界名: 应有的面积}。
    again 表示还可以加密再划：有的面丢了一部分时抛出 Lost。"""
    p = find.get("icem")
    if not p["usable"]:
        raise SimError(f"ICEM CFD：{p['why']}。可以在“设置”里指定它的位置，或者改用平台自带的开源工具")
    root = Path(p["root"])
    sub = Path(p["path"]).parent.parent
    tool = sub / "icemcfd" / "output-interfaces" / ("fluent6.exe" if WIN else "fluent6")
    here = config.ascii_path(work)
    run(p, work, here, HEAD.format(unit=info["unit"], k=num(k), dir=here.replace("\\", "/")) + text + "\n" + EXPORT.format(walls=" ".join(v for n, v in part.items() if n is not None), tool=plain(tool, root).removesuffix(".exe")), name, say, job)
    msh = work / "body.msh"
    if not msh.is_file() and tool.is_file() and (work / "body.uns").is_file():      # 脚本里没有导出成，直接运行它的导出程序
        runtime.stream([str(tool), "-dom", "body.uns", "./body"], Path(here), env(root), work / "export.log", job=job)
    if not msh.is_file():
        raise SimError(f"ICEM CFD 划好了 {name} 的网格，但没有导出成 Fluent 格式。请确认安装 ANSYS 时选了 ICEM CFD 的输出接口（{tool}）")
    say(f"{name}：读入 ICEM CFD 的网格（{msh.stat().st_size / 1e6:.0f} MB）")
    back = {v: n for n, v in part.items() if n is not None}
    skin = []

    def patch(zone, X):
        z = zone.upper()
        if n := back.get(z) or back.get(re.sub(r"[:.\-]\d+$", "", z)):
            return n
        if info["dim"] != "3d":
            raise SimError(f"ICEM CFD 的网格里有不认识的边界：{zone}")
        if not skin:                                                  # 名字对不上时按位置认
            P, T, F = surface(case, info, name)
            skin.extend((P * k, T, F))
        f, _ = blocks.nearest(X[:: len(X) // 60 + 1], *skin)
        return names[int(np.bincount(f).argmax())]
    raw = fluent.read(msh, lambda n: n < 1.05 * max_cells() or _big(name, n))
    M = fluent.foam(raw, patch)
    v = M.pop("volume")
    M["points"] = M["points"] / k
    have = fluent.areas(M)
    lack = [n for n, a in area.items() if have.get(n, 0) < 0.85 * a]
    if again and lack and abs(v.sum() / whole - 1) < 0.5:
        raise Lost(lack)
    if abs(v.sum() / whole - 1) > 0.05:
        raise SimError(f"ICEM CFD 划出来的 {name} 体积和几何差 {abs(v.sum() / whole - 1) * 100:.0f}%：没有填满，或者漏到了外面。可以换一种网格类型，或者改用开源工具")
    if (v <= 0).any():
        say(f"{name}：有 {(v <= 0).sum()} 个单元体积不是正的")
    wrong = {n: have.get(n, 0) / a - 1 for n, a in area.items() if abs(have.get(n, 0) / a - 1) > 0.25}
    if wrong:                                                         # 边界认错了一片，热流和受力都会跟着错
        raise SimError(f"ICEM CFD 划出来的 {name}，" + "、".join(f"边界 {n} 的面积比几何{'大' if x > 0 else '小'} {abs(x) * 100:.0f}%" for n, x in wrong.items()) + "：这些面相对网格太小，没有划准。请把网格加密，或者换一种网格类型")
    for f in ("hex.uns", "tetra.uns", "tetra2.uns", "prism.uns", "work.tin", "prism.tin"):      # 中间文件不留，最后的 body.uns 和 body.msh 留着
        (work / f).unlink(missing_ok=True)
    return M


def plain(path: Path, root: Path) -> str:
    """写进脚本的路径只能是英文字符。ICEM CFD 装在中文文件夹里时，绕一个链接过去。"""
    if not str(path).isascii():
        path = Path(config.ascii_path(root)) / path.relative_to(root)
    return str(path).replace("\\", "/")


def _big(name, n):
    raise SimError(f"{name} 的网格有 {n / 1e4:.0f} 万个单元，这台电脑（内存 {memory():.0f} GB）算不动。可以把网格选粗一档、加大 mesh.size，或者改用结构化网格")


def env(root: Path) -> dict:
    """icemcfd.bat 靠这几个环境变量找自己；装完没有重启、或者从别的程序里启动时可能没有。"""
    v = root.name[1:]
    return {**os.environ, f"AWP_ROOT{v}": str(root), f"ICEMCFD_ROOT{v}": str(root / "icemcfd")}


def run(p, work, here, script, name, say, job):
    """在后台运行一个脚本。脚本把进度写进 progress.txt，这里一边看一边报告。"""
    (work / "mesh.tcl").write_text(script, encoding="ascii", newline="\n")
    path = f"{here}/mesh.tcl".replace("\\", "/")
    cmd = [p["path"], "-batch", "-script", path]
    if WIN:                                                           # .bat 的路径里常有空格和括号，照 cmd 的规则整个再套一层引号
        cmd = f'"{os.environ.get("COMSPEC", "cmd.exe")}" /d /s /c ""{p["path"]}" -batch -script {path}"'
    log, over, at = work / "progress.txt", threading.Event(), {"n": 0, "step": "start"}

    def look():
        try:
            rows = log.read_text(encoding="utf-8", errors="replace").splitlines()
        except OSError:
            return []
        for r in rows[at["n"]:]:
            w = r.split(" ")
            if w[0] == "AT":
                at["step"] = w[1]
                if w[1] != "start":
                    say(f"{name}：ICEM CFD {STEP.get(w[1], w[1])}")
            elif w[0] == "BLOCK":
                say(f"{name}：ICEM CFD 建块 {w[1]}/{w[2]}")
        at["n"] = len(rows)
        return rows

    def watch():
        t, told = time.monotonic(), False
        while not over.wait(0.5):
            if not look() and not told and time.monotonic() - t > 60:
                told = True
                say(f"{name}：ICEM CFD 启动得比平时久，可能在等许可证。可以再等等，也可以停止，先打开一次 ICEM CFD 看看能不能用")
    say(f"{name}：启动 {p['name']} {p['version']}")
    t = threading.Thread(target=watch, daemon=True)
    t.start()
    try:
        code, out = runtime.stream(cmd, Path(here), env(Path(p["root"])), work / "icem.log", job=job)
    finally:
        over.set()
        t.join(5)
    rows = look()
    if "DONE" in rows:
        return rows
    if t := config.full(where=work):
        raise SimError("ICEM CFD 没有划完：" + t)
    bad = next((r for r in rows if r.startswith("FAILED ")), "")
    if re.search(r"licen[sc]e", out + bad, re.I):
        raise SimError("ICEM CFD 没有拿到许可证（license）。请先打开一次 ICEM CFD，确认它能正常使用，再回来划网格。\n" + _last(out or bad))
    if bad:
        w = bad.split(" ", 2)
        raise SimError(f"ICEM CFD 在“{STEP.get(w[1], w[1])}”这一步停下了：{w[2][:400] if len(w) > 2 else ''}\n完整记录在 {work}")
    if not rows:
        raise SimError(f"ICEM CFD 启动了，但没有执行平台写的脚本（退出码 {code}）。请先打开一次 ICEM CFD，确认它能正常使用。\n" + _last(out))
    raise SimError(f"ICEM CFD 在“{STEP.get(at['step'], at['step'])}”这一步中途退出了（退出码 {code}）。\n" + _last(out))


def _last(t, n=6) -> str:
    return "\n".join([x for x in t.splitlines() if x.strip()][-n:])[-800:]
