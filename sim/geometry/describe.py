"""看一个导入的几何文件：外形尺寸、实体、圆柱面、孔口。命令行：python -m sim.geometry.describe 文件"""
from __future__ import annotations

import math
import sys
from pathlib import Path

import numpy as np

from . import api, surface

G = lambda x: f"{0.0 if abs(x) < 1e-6 else x:.4g}"
P = lambda c: "(" + ", ".join(G(x) for x in c) + ")"


def cad(path: Path) -> list[str]:
    import cadquery as cq
    from OCP.BRepAdaptor import BRepAdaptor_Surface
    w = api.load(path.name)
    s = api._norm(w, path.name)
    b, solids = s.BoundingBox(), s.Solids()
    L = [f"{path.name}（CAD 文件，尺寸已换算成 mm）",
         f"外形 {G(b.xlen)}×{G(b.ylen)}×{G(b.zlen)}，范围 x {G(b.xmin)}～{G(b.xmax)}，y {G(b.ymin)}～{G(b.ymax)}，z {G(b.zmin)}～{G(b.zmax)}"]
    if not solids:
        L.append(f"里面没有实体，只有 {len(s.Faces())} 张曲面，不能直接当流体或固体用")
    for i, q in enumerate(solids[:8]):
        k = q.BoundingBox()
        L.append(f"实体{i + 1 if len(solids) > 1 else ''}：体积 {q.Volume():.5g}，{len(q.Faces())} 个面" + (f"，范围 x {G(k.xmin)}～{G(k.xmax)}，y {G(k.ymin)}～{G(k.ymax)}，z {G(k.zmin)}～{G(k.zmax)}" if len(solids) > 1 else ""))
    if len(solids) > 8:
        L.append(f"……共 {len(solids)} 个实体")
    cyl = {}
    for f in s.Faces():
        if f.geomType() != "CYLINDER":
            continue
        c = BRepAdaptor_Surface(f.wrapped).Cylinder()
        d, p, r = c.Axis().Direction(), c.Location(), c.Radius()
        d, p = np.array([d.X(), d.Y(), d.Z()]), np.array([p.X(), p.Y(), p.Z()])
        if d[np.abs(d).argmax()] < 0:
            d = -d
        p = p - (p @ d) * d
        v, t = f.tessellate(max(r * 0.05, 1e-3))
        v = np.array([q.toTuple() for q in v])
        m = v[list(t[0])].mean(0)
        n = f.normalAt(cq.Vector(*m)).toTuple()
        rad = m - p - ((m - p) @ d) * d
        key = (bool(np.dot(n, rad) < 0), round(r, 3), tuple(np.round(d, 3) + 0.0), tuple(np.round(p, 2) + 0.0))
        o = cyl.setdefault(key, [math.inf, -math.inf, 0.0])
        o[0], o[1], o[2] = min(o[0], (v @ d).min()), max(o[1], (v @ d).max()), o[2] + f.Area()
    many = {}
    for (hole, r, d, p), (lo, hi, a) in cyl.items():
        full = a > 0.97 * 2 * math.pi * r * (hi - lo) * 0.5
        if full:
            many.setdefault((hole, r, api._dir(d)[1:] if api._dir(d)[0] in "+-" else api._dir(d)), []).append((p, lo, hi, a))
    for hole in (True, False):
        rows = sorted(((k, v) for k, v in many.items() if k[0] == hole), key=lambda q: -sum(x[3] for x in q[1]))
        for (_, r, ax), v in rows[:8]:
            at = lambda p: "，".join(f"{q}={G(x)}" for q, x in zip("xyz", p) if q.upper() != ax) if len(ax) == 1 else P(p)
            L.append(f"{'孔（内圆柱面）' if hole else '外圆柱面'}：直径 {G(2 * r)}，沿 {ax}" + (f"，轴线 {at(v[0][0])}，从 {G(v[0][1])} 到 {G(v[0][2])}" if len(v) == 1 else f"，共 {len(v)} 个，轴线 " + "；".join(at(q[0]) for q in v[:8]) + ("…" if len(v) > 8 else "")))
    flat = {}
    for f in s.Faces():                                               # 垂直于坐标轴的平面，按位置合并；板厚、台阶高度从这里看
        if f.geomType() == "PLANE":
            n, c = np.abs(f.normalAt().toTuple()), f.Center().toTuple()
            if n.max() > 0.9999:
                a = int(n.argmax())
                flat.setdefault(a, {}).setdefault(round(c[a], 3), []).append(f.Area())
    if flat:
        big = {a: sorted(sorted(q, key=lambda z: -sum(q[z]))[:12]) for a, q in flat.items()}
        L.append("平面的位置：" + "；".join(f"{'xyz'[a]} = " + "、".join(G(z) for z in big[a]) + ("（只列最大的 12 个）" if len(flat[a]) > 12 else "") for a in sorted(big)))
    op = sorted(api.openings(s), key=lambda h: -h[3])
    if op:
        big = [h for h in op if h[3] > 0.45 * op[0][3]][:10]
        L.append("平面上的孔口：" + "；".join(f"中心 {P(h[1])}，直径 {G(h[3])}，朝 {api._dir(h[2])}" for h in big) + (f"；另有 {len(op) - len(big)} 个小孔（直径 {'～'.join(dict.fromkeys((G(op[-1][3]), G(op[len(big)][3]))))}）" if len(op) > len(big) else ""))
        L.append(f'要算里面的流动：fluid("water", cavity(load("{path.name}")))，自动封平管口、取出内腔。要算零件本身的受力或导热：solid("part", load("{path.name}"))')
    return L


def tri(path: Path) -> list[str]:
    m = api.load(path.name)
    lo, hi = m.bounds
    L = [f"{path.name}（三角网格，{len(m.tris)} 个三角形，文件里没有单位，数值当成 mm；不对的话在脚本里写 unit(...) 或用 .scale() 换算）",
         f"外形 {'×'.join(G(x) for x in hi - lo)}，范围 " + "，".join(f"{a} {G(u)}～{G(v)}" for a, u, v in zip("xyz", lo, hi))]
    P0, inv = np.unique(np.round(m.points, 6), axis=0, return_inverse=True)
    T = inv.reshape(-1)[m.tris]
    e = np.sort(np.concatenate([T[:, [0, 1]], T[:, [1, 2]], T[:, [2, 0]]]), 1)
    u, n = np.unique(e, axis=0, return_counts=True)
    rim = u[n == 1]
    if not len(rim):
        L.append(f"表面是封闭的，体积 {abs(m.volume()):.5g}")
        got = surface.inside(m)
        if got:
            q, mouths = got[0]
            L.append(f"里面有空腔，体积 {q.volume():.5g}，管口：" + "；".join(f"中心 {P(c)}，直径 {G(d)}，朝 {api._dir(n)}" for c, n, d in mouths[:10]) + (f"。另外还有 {len(got) - 1} 个小一些的空腔或通孔" if len(got) > 1 else ""))
            L.append(f'要算里面的流动：fluid("water", cavity(load("{path.name}")))，自动封平管口、取出内腔。要算零件本身的受力或导热：solid("part", load("{path.name}"))')
        return L
    up = {}
    find = lambda a: a if up.setdefault(a, a) == a else find(up[a])
    sys.setrecursionlimit(100000)
    for a, b in rim:
        up[find(a)] = find(b)
    loops = {}
    for a, b in rim:
        loops.setdefault(find(a), []).append((a, b))
    rows = []
    for q in loops.values():
        q = np.array(q)
        c = P0[np.unique(q)].mean(0)
        area = 0.5 * np.linalg.norm(np.cross(P0[q[:, 0]] - c, P0[q[:, 1]] - c), axis=1).sum()
        rows.append((2 * math.sqrt(area / math.pi), c))
    rows.sort(key=lambda r: -r[0])
    L.append(f"表面有 {len(rows)} 处开口：" + "；".join(f"中心 {P(c)}，直径约 {G(d)}" for d, c in rows[:10]) + f'。用 load("{path.name}", cap=True) 封起来')
    return L


def main():
    p = Path(sys.argv[1]).resolve()
    api.M = api.Model(folder=p.parent, overrides={})
    try:
        print("\n".join(cad(p) if p.suffix.lower() in (".step", ".stp", ".iges", ".igs", ".brep", ".brp") else tri(p)))
    except api.GeometryError as e:
        print(e)
        return 1


if __name__ == "__main__":
    sys.exit(main())
