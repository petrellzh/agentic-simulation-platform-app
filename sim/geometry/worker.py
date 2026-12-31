"""几何进程：运行脚本或读入文件，得到带名字的部件和面，写出给网格、界面用的文件。

  python -m sim.geometry.worker 算例文件夹

读 geometry.py、params.json；写 几何/model.brep、model.step、faces.json、view.bin、surface.npz。
"""
from __future__ import annotations

import json
import sys
import traceback
from collections import defaultdict
from pathlib import Path

import numpy as np

import cadquery as cq
from OCP.BOPAlgo import BOPAlgo_Builder, BOPAlgo_GlueEnum
from OCP.BRep import BRep_Builder, BRep_Tool
from OCP.BRepAdaptor import BRepAdaptor_Curve, BRepAdaptor_Surface
from OCP.BRepCheck import BRepCheck_Analyzer
from OCP.BRepClass3d import BRepClass3d_SolidClassifier
from OCP.BRepMesh import BRepMesh_IncrementalMesh
from OCP.BRepTools import BRepTools
from OCP.gp import gp_Pnt, gp_Vec
from OCP.TopAbs import TopAbs_EDGE, TopAbs_FACE, TopAbs_IN, TopAbs_ON, TopAbs_REVERSED
from OCP.TopLoc import TopLoc_Location
from OCP.TopoDS import TopoDS, TopoDS_Compound

from ..config import write_json
from ..pack import pack
from . import api, guard, surface
from .api import Domain, GeometryError, Mesh
from .blades import volume as blade_volume

KIND = {0: "plane", 1: "cylinder", 2: "cone", 3: "sphere", 4: "torus", 5: "bezier", 6: "spline", 7: "revolution", 8: "extrusion", 9: "offset", 10: "other"}


class Face:
    """一个面（CAD 面，或三角网格的一片）。"""

    def __init__(self, **k):
        self.__dict__.update(k)

    def info(self):
        r = lambda v: [float(f"{x:.6g}") + 0.0 for x in v]
        return {"id": self.id, "name": self.name, "bodies": self.bodies, "kind": self.kind, "area": float(f"{self.area:.6g}"), "center": r(self.center), "normal": r(self.normal),
                "bbox": [r(self.bbox[0]), r(self.bbox[1])], **({"radius": float(f"{self.radius:.6g}")} if self.radius else {})}


def run_script(folder: Path, overrides: dict):
    code = (folder / "geometry.py").read_text(encoding="utf-8")
    if bad := guard.check(code):
        raise GeometryError("脚本没有运行：" + "；".join(bad[:6]))
    M = api.M = api.Model(folder=folder, overrides=overrides)
    ns = {**api.PUBLIC, "__name__": "geometry"}
    try:
        exec(compile(code, "geometry.py", "exec"), ns)                # 已经过 guard 检查，并且在单独的进程里
    except GeometryError:
        raise
    except Exception as e:
        tb = [f for f in traceback.extract_tb(e.__traceback__) if f.filename == "geometry.py"]
        lines = code.splitlines()
        at = f"第 {tb[-1].lineno} 行 `{lines[tb[-1].lineno - 1].strip()[:120]}`：" if tb else ""
        raise GeometryError(f"几何脚本出错，{at}{type(e).__name__}: {str(e)[:600]}") from None
    if not M.bodies:
        raise GeometryError("脚本里没有声明部件。流体域用 fluid(名字, 形状)，固体用 solid(名字, 形状)")
    return M


# ---------------------------------------------------------------- 部件：扣除、合并公共面
def solids_of(s):
    return s.Solids() if isinstance(s, cq.Shape) else []


def combine(M):
    """流体扣掉固体；所有实体做一次“共面处理”，让相邻部件共用同一个面（网格才能一一对应）。返回 [(部件序号, 实体)] 和网格物体。"""
    cad, meshes, holes = [], [], defaultdict(list)                    # holes：流体域 -> 要挖掉的网格物体
    for i, (n, kind, s) in enumerate(M.bodies):
        if isinstance(s, Mesh):
            meshes.append((i, s))
        elif isinstance(s, Domain):
            cad.append((i, s.shape))
            holes[i] += s.holes
        else:
            cad.append((i, s))
    kinds = [b[1] for b in M.bodies]
    sol = [(i, s) for i, s in cad if kinds[i] == "solid"]
    out = []
    for i, s in cad:
        if kinds[i] == "fluid" and sol:
            bb = s.BoundingBox()
            tools = [t for _, t in sol if _touch(bb, t.BoundingBox())]
            if tools:
                s = s.cut(*tools)
                if not s.Solids():
                    raise GeometryError(f"流体域 {M.bodies[i][0]} 扣掉固体以后什么都没剩下，检查尺寸和位置")
        out.append((i, s))
    for a in range(len(sol)):                                         # 固体之间不能重叠
        for b in range(a + 1, len(sol)):
            if _touch(sol[a][1].BoundingBox(), sol[b][1].BoundingBox()):
                c = sol[a][1].intersect(sol[b][1])
                v = sum(x.Volume() for x in c.Solids()) if c else 0
                if v > 1e-6 * min(sol[a][1].Volume(), sol[b][1].Volume()):
                    raise GeometryError(f"固体 {M.bodies[sol[a][0]][0]} 和 {M.bodies[sol[b][0]][0]} 重叠了 {v:.4g} {M.unit}³，请先用 cut 减掉一个")
    parts = [(i, q) for i, s in out for q in solids_of(s)]
    for j, m in meshes:                                               # 三角网格固体泡在流体里：和 CAD 实体一样自动扣掉
        if kinds[j] == "solid":
            p = mesh_inside_closed(m)
            for i in {i for i, q in parts if kinds[i] == "fluid" and _state(q, p) == TopAbs_IN}:
                if not any(h is m or len(h.points) == len(m.points) and np.allclose(h.points, m.points) for h in holes[i]):
                    holes[i].append(m)
    if len(parts) > 1:
        bld = BOPAlgo_Builder()
        for _, q in parts:
            bld.AddArgument(q.wrapped)
        bld.SetRunParallel(True)
        bld.SetNonDestructive(True)
        bld.Perform()
        if bld.HasErrors():
            raise GeometryError("部件之间的公共面处理失败，通常是两个部件之间有极小的缝隙或重叠，请检查接触位置的尺寸")
        res = cq.Shape.cast(bld.Shape()).Solids()
        done = []
        for q in res:                                                 # 每块结果属于哪个部件：取内部一点去判断
            p = inner_point(q)
            i = next((i for i, o in parts if _state(o, p) == TopAbs_IN), None)
            if i is not None:
                done.append((i, q))
        parts = done
    return parts, meshes, holes


def _touch(a, b, e=1e-6):
    return a.xmin <= b.xmax + e and b.xmin <= a.xmax + e and a.ymin <= b.ymax + e and b.ymin <= a.ymax + e and a.zmin <= b.zmax + e and b.zmin <= a.zmax + e


def _state(solid, p, tol=1e-7):
    c = BRepClass3d_SolidClassifier(solid.wrapped)
    c.Perform(gp_Pnt(*map(float, p)), tol)
    return c.State()


def inner_point(solid, depth=0.5):
    """实体内部的一个点：从面上某点往里走，取穿过实体那一段的中间；候选点里挑离壁面最远的。"""
    from OCP.gp import gp_Dir, gp_Lin
    from OCP.IntCurvesFace import IntCurvesFace_ShapeIntersector
    found = []
    ic = IntCurvesFace_ShapeIntersector()
    ic.Load(solid.wrapped, 1e-7)
    faces = sorted(solid.Faces(), key=lambda f: -f.Area())[:14]
    for f in faces:
        for u, v in ((0.5, 0.5), (0.31, 0.63), (0.72, 0.27)):
            p, n = _surface_point(f, u, v)
            if p is None:
                continue
            ic.Perform(gp_Lin(gp_Pnt(*p), gp_Dir(*(-n))), 1e-6, 1e9)
            ts = sorted(ic.WParameter(k) for k in range(1, ic.NbPnt() + 1))
            ts = [t for t in ts if t > 1e-5]
            if ts:
                q = p - n * ts[0] * depth
                if _state(solid, q) == TopAbs_IN:
                    found.append((ts[0], q))
    if not found:
        raise GeometryError("找不到实体内部的点，几何可能有问题（自相交或体积为零）")
    found = [q for _, q in sorted(found, key=lambda x: -x[0])[:24]]
    tri = [triangulate(f) for f in solid.Faces()]
    if len(found) == 1 or not all(len(t) for _, t in tri):
        return found[0]
    import pyvista as pv
    off = np.r_[0, np.cumsum([len(p) for p, _ in tri])]
    T = np.concatenate([t + o for (_, t), o in zip(tri, off)])
    poly = pv.PolyData(np.concatenate([p for p, _ in tri]), np.c_[np.full(len(T), 3), T].ravel())
    d = np.abs(np.asarray(pv.PolyData(np.array(found)).compute_implicit_distance(poly)["implicit_distance"]))
    return found[int(np.argmax(d))]


def _surface_point(f, u, v):
    """面上参数位置 (u, v)（0–1）处的点和朝外的法向；不在面内返回 None。"""
    from OCP.BRepTopAdaptor import BRepTopAdaptor_FClass2d
    from OCP.gp import gp_Pnt2d
    a = BRepAdaptor_Surface(f.wrapped)
    u0, u1, v0, v1 = f._uvBounds()
    u, v = u0 + (u1 - u0) * u, v0 + (v1 - v0) * v
    if BRepTopAdaptor_FClass2d(f.wrapped, 1e-7).Perform(gp_Pnt2d(u, v)) != TopAbs_IN:
        return None, None
    p, du, dv = gp_Pnt(), gp_Vec(), gp_Vec()
    a.D1(u, v, p, du, dv)
    n = np.cross([du.X(), du.Y(), du.Z()], [dv.X(), dv.Y(), dv.Z()])
    L = np.linalg.norm(n)
    if L < 1e-14:
        return None, None
    n = n / L * (-1 if f.wrapped.Orientation() == TopAbs_REVERSED else 1)
    return np.array([p.X(), p.Y(), p.Z()]), n


# ---------------------------------------------------------------- 三角化
def triangulate(face):
    """返回 (点, 三角形, 每个点的法向)，方向朝外。"""
    loc = TopLoc_Location()
    t = BRep_Tool.Triangulation_s(face.wrapped, loc)
    if t is None or not t.NbTriangles():
        return np.zeros((0, 3)), np.zeros((0, 3), int)
    tr = loc.Transformation()
    pts = np.array([(q.X(), q.Y(), q.Z()) for q in (t.Node(i).Transformed(tr) for i in range(1, t.NbNodes() + 1))])
    tri = np.array([t.Triangle(i).Get() for i in range(1, t.NbTriangles() + 1)]) - 1
    if face.wrapped.Orientation() == TopAbs_REVERSED:
        tri = tri[:, ::-1]
    return pts, tri


def edge_lines(face):
    """面的各条边在三角化上的折线，用来画轮廓线。"""
    loc = TopLoc_Location()
    t = BRep_Tool.Triangulation_s(face.wrapped, loc)
    out = []
    if t is None:
        return out
    tr = loc.Transformation()
    for e in face.Edges():
        poly = BRep_Tool.PolygonOnTriangulation_s(e.wrapped, t, loc)
        if poly is None:
            continue
        idx = [poly.Node(i) for i in range(1, poly.NbNodes() + 1)]
        out.append((e.hashCode(), np.array([(q.X(), q.Y(), q.Z()) for q in (t.Node(i).Transformed(tr) for i in idx)])))
    return out


def tri_area(p, t):
    q = p[t]
    n = np.cross(q[:, 1] - q[:, 0], q[:, 2] - q[:, 0])
    return n, np.linalg.norm(n, axis=1) / 2


# ---------------------------------------------------------------- 面表和起名
def face_table(M, parts, meshes, holes, defl):
    faces, seen, shape_of = [], {}, {}
    names = [b[0] for b in M.bodies]
    for i, q in parts:
        for f in q.Faces():
            h = f.hashCode()
            k = next((k for k in seen.get(h, []) if shape_of[k].isSame(f)), None)
            if k is not None:                                         # 第二个部件也有这个面：接触面
                if names[i] not in faces[k].bodies:
                    faces[k].bodies.append(names[i])
                continue
            p, t = triangulate(f)
            if not len(t):
                continue
            n, a = tri_area(p, t)
            ad = BRepAdaptor_Surface(f.wrapped)
            kind = KIND.get(int(ad.GetType()), "other") if not isinstance(ad.GetType(), str) else "other"
            r = ad.Cylinder().Radius() if kind == "cylinder" else ad.Sphere().Radius() if kind == "sphere" else None
            c = f.Center()
            nn = n.sum(0)
            nn = nn / max(np.linalg.norm(nn), 1e-300) if kind == "plane" else np.zeros(3)
            fc = Face(id=len(faces), name=None, bodies=[names[i]], kind=kind, area=f.Area(), center=(c.x, c.y, c.z), normal=tuple(nn), bbox=(tuple(p.min(0)), tuple(p.max(0))), radius=r, p=p, t=t, cq=f, mesh=None)
            shape_of[fc.id] = f
            seen.setdefault(h, []).append(fc.id)
            faces.append(fc)

    skins = [(names[i], m, False) for i, m in meshes] + [(names[i], m, True) for i, hs in holes.items() for m in hs]
    mates = pair_up(skins)

    def add_mesh(e):
        body, m, flip = skins[e]
        for s, k in np.unique(np.c_[m.segments, mates[e]], axis=0):
            if 0 <= k < e:                                            # 接触面在对面的物体里已经加过
                continue
            t = m.tris[(m.segments == s) & (mates[e] == k)]
            u, inv = np.unique(t, return_inverse=True)
            p, t = m.points[u], inv.reshape(-1, 3)
            n, a = tri_area(p, t)
            A = a.sum()
            c = (p[t].mean(1) * a[:, None]).sum(0) / A
            nn = n.sum(0) / 2
            flat = np.linalg.norm(nn) > 0.9995 * A
            faces.append(Face(id=len(faces), name=None, bodies=[body] if k < 0 else [body, skins[k][0]], kind="plane" if flat else "mesh", area=float(A), center=tuple(c), normal=tuple(nn / A * (-1 if flip else 1)) if flat else (0.0, 0.0, 0.0),
                              bbox=(tuple(p.min(0)), tuple(p.max(0))), radius=None, p=p, t=t[:, ::-1] if flip else t, cq=None, mesh=m))
    for e in range(len(skins)):
        add_mesh(e)
    if skins and len(M.bodies) > 1:
        no_loose_contact(M, faces, {b for b, *_ in skins})
    return faces


def pair_up(skins):
    """三角网格物体之间共用的三角形（同一个文件来的）就是接触面。返回每个物体里每个三角形对面的物体序号，没有是 -1。"""
    if len(skins) < 2:
        return [np.full(len(m.tris), -1) for _, m, _ in skins]
    P = np.concatenate([m.points for _, m, _ in skins])
    vid = np.unique(np.round(P / (1e-7 * np.linalg.norm(np.ptp(P, axis=0)))).astype(np.int64), axis=0, return_inverse=True)[1].reshape(-1)
    off, cnt = np.cumsum([0] + [len(m.points) for _, m, _ in skins]), [len(m.tris) for _, m, _ in skins]
    tid = np.unique(np.concatenate([np.sort(vid[m.tris + o], 1) for (_, m, _), o in zip(skins, off)]), axis=0, return_inverse=True)[1].reshape(-1)
    own, body = np.repeat(np.arange(len(skins)), cnt), np.array([b for b, *_ in skins])
    o = np.argsort(tid, kind="stable")
    a, b = o[:-1], o[1:]
    ok = (tid[a] == tid[b]) & (body[own[a]] != body[own[b]])
    mate = np.full(len(tid), -1)
    mate[a[ok]], mate[b[ok]] = own[b[ok]], own[a[ok]]
    return np.split(mate, np.cumsum(cnt)[:-1])


def no_loose_contact(M, faces, meshed):
    """两个部件贴在一起、三角形却对不上时，热量和力传不过去，算出来是错的，所以直接报错。"""
    import pyvista as pv
    names = [b[0] for b in M.bodies]
    diag = float(np.linalg.norm(np.ptp(np.concatenate([f.p for f in faces]), axis=0)))
    skin = {n: [f for f in faces if f.bodies == [n]] for n in names}
    for x in range(len(names)):
        for y in range(x + 1, len(names)):
            A, B = skin[names[x]], skin[names[y]]
            if not A or not B or not {names[x], names[y]} & meshed:
                continue
            if sum(f.area for f in A) > sum(f.area for f in B):
                A, B = B, A
            q = np.concatenate([f.p[f.t] for f in A])
            w, rng = np.concatenate([tri_area(f.p, f.t)[1] for f in A]), np.random.default_rng(0)
            u = rng.dirichlet((1, 1, 1), 1500)                        # 在表面上按面积均匀撒点
            p = np.einsum("ij,ijk->ik", u, q[rng.choice(len(q), 1500, p=w / w.sum())])
            off = np.cumsum([0] + [len(f.p) for f in B])
            T = np.concatenate([f.t + o for f, o in zip(B, off)])
            s = pv.PolyData(np.concatenate([f.p for f in B]), np.c_[np.full(len(T), 3), T].ravel())
            near = np.linalg.norm(p - np.asarray(s.find_closest_cell(p, return_closest_point=True)[1]), axis=1) < 3e-4 * diag
            if near.mean() > 0.05:
                raise GeometryError(f"{names[x]} 和 {names[y]} 有贴在一起的面，但三角网格对不上，连不起来，热量和力会传不过去。办法：能用 STEP 就用 STEP；零件里面的流体用 cavity(同一个零件) 取；零件外面的流体直接写外形的盒子，软件会自动扣掉零件；两个零件其实是一体的就合成一个部件")


def on_shape(f, shape, tol):
    """面 f 是不是贴在 shape 的表面上。"""
    if isinstance(shape, Mesh):
        return f.mesh is not None and (f.mesh is shape or f.mesh.label == shape.label and len(f.mesh.tris) == len(shape.tris) and np.allclose(f.mesh.points, shape.points, atol=tol))
    if f.cq is None:
        return False
    pts = []
    for u, v in ((0.5, 0.5), (0.3, 0.6), (0.7, 0.35), (0.15, 0.2), (0.85, 0.8), (0.5, 0.1), (0.1, 0.5)):
        p, _ = _surface_point(f.cq, u, v)
        if p is not None:
            pts.append(p)
    if not pts:
        k = np.argmax(tri_area(f.p, f.t)[1])
        pts = [f.p[f.t[k]].mean(0)]
        tol = max(tol, 1e-3 * np.ptp(f.p, axis=0).max())
    return all(any(_state(s, p, tol) == TopAbs_ON for s in shape.Solids()) for p in pts[:4])


def apply_names(M, faces, diag):
    if M.dim != "3d":                                                 # 二维的前后面固定叫 front_back，不参与起名
        for f in faces:
            if f.kind == "plane" and abs(f.normal[2]) > 0.999:
                f.name = "front_back"
    outer = [f for f in faces if len(f.bodies) == 1 and f.name is None]
    names = [b[0] for b in M.bodies]
    warn = []
    for r in sorted(M.rules, key=lambda r: r["select"] == "rest"):          # “其余”总是最后处理
        pool = outer if r["of"] is None else [f for f in outer if f.bodies[0] == r["of"]]
        if r["of"] is not None and r["of"] not in names:
            raise GeometryError(f"name(\"{r['label']}\", of=\"{r['of']}\")：没有这个部件，现有 {'、'.join(names)}")
        hit = pool
        if r["select"] == "rest":
            hit = [f for f in pool if f.name is None]
            if not hit:
                continue
        elif r["select"]:
            got = [id(f) for q in r["select"] for f in select(pool, q, r["label"])]
            hit = [f for f in pool if id(f) in got]
        if r["on"] is not None:
            shapes = r["on"] if isinstance(r["on"], (list, tuple)) else [r["on"]]
            shapes = [api._norm(s, "on") if not isinstance(s, (Mesh, Domain)) else s for s in shapes]
            hit = [f for f in hit if any(on_shape(f, s, 1e-6 * diag + 1e-7) for s in shapes)]
        if r["near"] is not None:
            q = np.atleast_2d(np.asarray(r["near"], float))
            if q.shape[1] == 2:                                       # 二维只写 (x, y)
                q = np.c_[q, np.full(len(q), np.mean([f.p[:, 2].mean() for f in outer] or [0.0]))]
            hit = [min(hit, key=lambda f: _dist(f, p)) for p in q] if hit else []
        if r["where"] is not None:
            try:
                hit = [f for f in hit if r["where"](f)]
            except Exception as e:
                raise GeometryError(f"name(\"{r['label']}\") 的 where 函数出错：{type(e).__name__}: {e}") from None
        new = [f for f in hit if f.name is None or f.name == r["label"]]
        if not new:
            taken = sorted({f.name for f in hit if f.name})
            table = "；".join(f"{f.kind} 中心({f.center[0]:.4g},{f.center[1]:.4g},{f.center[2]:.4g}) 法向({f.normal[0]:.2g},{f.normal[1]:.2g},{f.normal[2]:.2g}) 面积{f.area:.4g}" + (f" 已叫{f.name}" if f.name else "") for f in sorted(pool, key=lambda f: -f.area)[:12])
            raise GeometryError(f"name(\"{r['label']}\") 没有选到面" + (f"，选中的面已经叫 {'、'.join(taken)}（先写的优先，把更具体的规则写在前面；同一平面上要分成几块起名，先用 imprint(形状, 工具体) 把面切开）" if taken else "") + f"。可选的面：{table}")
        for f in new:
            f.name = r["label"]
    multi = len({b[1] for b in M.bodies}) > 1 or len(M.bodies) > 1
    for f in faces:
        if len(f.bodies) == 2:
            a, b = sorted(f.bodies, key=lambda n: (M.bodies[names.index(n)][1] != "fluid", names.index(n)))
            f.name = f"{a}_to_{b}"
        elif f.name is None:
            f.name = f"{f.bodies[0]}_wall" if multi else ("wall" if M.bodies[0][1] == "fluid" else "surface")
    return warn


def _dist(f, p):
    """点到面的距离（用三角形近似）。"""
    a, b, c = (f.p[f.t[:, k]] for k in range(3))
    ab, ac, ap = b - a, c - a, p - a
    d1, d2 = np.einsum("ij,ij->i", ab, ap), np.einsum("ij,ij->i", ac, ap)
    d00, d01, d11 = np.einsum("ij,ij->i", ab, ab), np.einsum("ij,ij->i", ab, ac), np.einsum("ij,ij->i", ac, ac)
    den = np.maximum(d00 * d11 - d01**2, 1e-300)
    v, w = np.clip((d11 * d1 - d01 * d2) / den, 0, 1), np.clip((d00 * d2 - d01 * d1) / den, 0, 1)
    s = np.maximum(v + w, 1)
    q = a + ab * (v / s)[:, None] + ac * (w / s)[:, None]
    return float(np.linalg.norm(q - p, axis=1).min())


def select(pool, sel, label):
    """CadQuery 选择器。网格物体的平面片只支持 <X >X |X 这类方向选择。"""
    cad = [f for f in pool if f.cq is not None]
    out = []
    try:
        if cad:
            got = cq.Workplane(obj=cq.Compound.makeCompound([f.cq for f in cad])).faces(sel).vals()
            out = [f for f in cad if any(g.isSame(f.cq) for g in got)]
    except Exception as e:
        raise GeometryError(f"name(\"{label}\") 的选择器 {sel!r} 不对：{str(e)[:200]}") from None
    msh = [f for f in pool if f.cq is None]
    if msh and not cad and len(sel) == 2 and sel[0] in "<>|" and sel[1] in "XYZ":
        k = "XYZ".index(sel[1])
        if sel[0] == "|":
            out = [f for f in msh if abs(f.normal[k]) > 0.999]
        else:
            s = -1 if sel[0] == "<" else 1
            m = max(s * f.center[k] for f in msh)
            size = max(np.ptp([f.bbox for f in msh], axis=(0, 1)))
            out = [f for f in msh if s * f.center[k] > m - 1e-4 * size]
    return out


# ---------------------------------------------------------------- 尺度估计
def thickness(tris_p, tris_t, n_ray=350):
    """每个部件内部的最小厚度（固体壁厚 / 流道宽度）的估计：从表面往里射线，取较小的 2%。二维问题只传侧面。"""
    import vtk
    import pyvista as pv
    m = pv.PolyData(tris_p, np.c_[np.full(len(tris_t), 3), tris_t].ravel())
    n, a = tri_area(tris_p, tris_t)
    rng = np.random.default_rng(1)
    k = rng.choice(len(a), n_ray, p=a / a.sum())
    r = np.sqrt(rng.random((n_ray, 1)))
    s = rng.random((n_ray, 1))
    q = tris_p[tris_t[k]]
    p = (1 - r) * q[:, 0] + r * (1 - s) * q[:, 1] + r * s * q[:, 2]
    d = -n[k] / np.maximum(np.linalg.norm(n[k], axis=1, keepdims=True), 1e-300)
    L = np.linalg.norm(np.ptp(tris_p, axis=0))
    loc = vtk.vtkStaticCellLocator()
    loc.SetDataSet(m)
    loc.BuildLocator()
    out = []
    t, x, pc, sub, cid = vtk.mutable(0.0), [0.0] * 3, [0.0] * 3, vtk.mutable(0), vtk.mutable(0)
    for i in range(n_ray):
        a0, a1 = p[i] + d[i] * 1e-5 * L, p[i] + d[i] * 2 * L
        if loc.IntersectWithLine(a0, a1, 1e-9 * L, t, x, pc, sub, cid):
            out.append(np.linalg.norm(np.array(x) - p[i]))
    return float(np.percentile(out, 2)) if len(out) > 20 else None


# ---------------------------------------------------------------- 主流程
def build(folder: Path):
    prm = folder / "params.json"
    M = run_script(folder, json.loads(prm.read_text(encoding="utf-8")) if prm.exists() else {})
    out = folder / "几何"
    out.mkdir(exist_ok=True)
    parts, meshes, holes = combine(M)
    if M.dim != "3d":
        parts = one_plane(parts)
    names = [b[0] for b in M.bodies]
    notes = list(M.notes)
    pts = [np.array([[b.xmin, b.ymin, b.zmin], [b.xmax, b.ymax, b.zmax]]) for b in (q.BoundingBox() for _, q in parts)] + [np.array(m.bounds) for _, m in meshes]
    lo, hi = np.min([p[0] for p in pts], 0), np.max([p[1] for p in pts], 0)
    diag = float(np.linalg.norm(hi - lo))
    small = min([float(np.ptp(p, axis=0).max()) for p in pts])
    defl = max(min(1e-3 * diag, 4e-3 * small), 2e-5 * diag)
    for _, q in parts:
        BRepMesh_IncrementalMesh(q.wrapped, defl, False, 0.2, True)
        if not BRepCheck_Analyzer(q.wrapped).IsValid():
            notes.append("有实体没有通过 CAD 有效性检查，如果划网格失败，先从几何找原因")
    faces = face_table(M, parts, meshes, holes, defl)
    if M.dim != "3d":
        same_section(faces, parts, names)
    apply_names(M, faces, diag)
    # 部件汇总
    bodies = []
    for i, (n, kind, s) in enumerate(M.bodies):
        mine = [q for j, q in parts if j == i]
        fs = [f for f in faces if n in f.bodies]
        if not fs:
            raise GeometryError(f"部件 {n} 是空的，检查布尔运算的结果")
        off, P, T = 0, [], []
        for f in fs:
            P.append(f.p)
            T.append((f.t if f.bodies[0] == n else f.t[:, ::-1]) + off)
            off += len(f.p)
        P, T = np.concatenate(P), np.concatenate(T)
        q3 = P[T]
        side = T if M.dim == "3d" else np.concatenate([(f.t if f.bodies[0] == n else f.t[:, ::-1]) + o for f, o in zip(fs, np.cumsum([0] + [len(f.p) for f in fs])) if f.name != "front_back"])
        vol = sum(blade_volume(q) if M.blades else q.Volume() for q in mine) if mine else abs(float(np.einsum("ij,ij->i", q3[:, 0], np.cross(q3[:, 1], q3[:, 2])).sum() / 6))
        for h in holes.get(i, []):
            vol -= abs(h.volume())
        b = {"name": n, "kind": kind, "pieces": len(mine) or 1, "volume": vol, "bbox": [P.min(0).tolist(), P.max(0).tolist()], "min_gap": thickness(P, side), "area": float(sum(f.area for f in fs)), "source": "cad" if mine else "mesh"}
        if mine:
            b["inside"] = [[float(v) for v in inner_point(q)] for q in mine] if not holes.get(i) else [mesh_inside(mine, holes[i])]
        else:
            b["inside"] = [mesh_inside_closed(s)]
            op, nm = surface.health(s.points, s.tris)
            if op or nm:
                notes.append(f"{n} 的三角网格不封闭：{op} 条开口边、{nm} 条多面共用边。" + ("管口这类规则的开口用 load(文件, cap=True) 封口；" if op else "") + "破洞、自相交、零件互相穿插用 load(文件, repair=True) 修补")
        if kind == "fluid" and len(mine) > 1:
            notes.append(f"流体域 {n} 被隔成互不相通的 {len(mine)} 块，如果不是有意的，请检查几何")
        bodies.append(b)
    for i, hs in holes.items():
        for m in hs:
            op, nm = surface.health(m.points, m.tris)
            if op or nm:
                notes.append(f"导入的 {m.label} 表面不封闭（{op} 条开口边、{nm} 条多面共用边）。外流场计算通常可以容忍小缝，但缝大于网格尺寸时流体会漏进内部")
    # 二维：取拉伸体的底面和它的边
    edges = plane_edges(M, parts, faces, names) if M.dim != "3d" else []
    if M.dim == "axi" and lo[1] < -1e-6 * diag:
        raise GeometryError("轴对称问题的剖面必须全部在 Y ≥ 0（X 是对称轴）")
    save(M, out, parts, faces, edges, bodies, lo, hi, notes)
    return M


def mesh_inside_closed(m):
    """封闭三角网格内部的一个点。"""
    return ray_inside(m.points, m.tris)


def mesh_inside(solids, holes):
    """CAD 域里、网格物体外的一个点：在域内撒点，取离所有表面最远的。"""
    import pyvista as pv
    b = cq.Compound.makeCompound(solids).BoundingBox()
    rng = np.random.default_rng(0)
    q = np.c_[rng.uniform(b.xmin, b.xmax, 400), rng.uniform(b.ymin, b.ymax, 400), rng.uniform(b.zmin, b.zmax, 400)]
    q = np.array([p for p in q if any(_state(s, p) == TopAbs_IN for s in solids)])
    d = np.full(len(q), 1e30)
    for m in holes:
        poly = pv.PolyData(m.points, np.c_[np.full(len(m.tris), 3), m.tris].ravel())
        sd = np.asarray(pv.PolyData(q).compute_implicit_distance(poly)["implicit_distance"])
        d = np.minimum(d, sd)
    k = int(np.argmax(d))
    if d[k] <= 0:
        raise GeometryError("找不到流体里的点：导入的物体可能把整个流体域都占满了，检查尺寸单位")
    return [float(v) for v in q[k]]


def ray_inside(pts, tri):
    import pyvista as pv
    poly = pv.PolyData(pts, np.c_[np.full(len(tri), 3), tri].ravel())
    n, a = tri_area(pts, tri)
    k = np.argsort(-a)[:200]
    c = pts[tri[k]].mean(1)
    d = -n[k] / np.linalg.norm(n[k], axis=1, keepdims=True)
    L = np.linalg.norm(np.ptp(pts, axis=0))
    q = np.concatenate([c + d * L * s for s in (0.002, 0.01, 0.03, 0.08, 0.15)])
    sd = np.asarray(pv.PolyData(q).compute_implicit_distance(poly)["implicit_distance"])
    return [float(v) for v in q[int(np.argmin(sd))]]


def same_section(faces, parts, names):
    """二维：每个部件都要是沿 Z 从头到尾一样的截面，厚度和位置也要一样，否则取出来的截面不是用户想要的。"""
    z = [f.p[:, 2] for f in faces]
    a, b = min(q.min() for q in z), max(q.max() for q in z)
    tol = 2e-3 * (b - a)
    for f, q in zip(faces, z):
        cap = f.kind == "plane" and abs(f.normal[2]) > 0.999
        if (min(abs(q.mean() - a), abs(q.mean() - b)) > tol) if cap else (q.min() > a + tol or q.max() < b - tol):
            span = {}
            for i, s in parts:
                p = np.array([v.Center().z for v in s.Vertices()] or [a, b])
                span.setdefault(names[i], []).extend([p.min(), p.max()])
            text = "、".join(f"{n} 是 {min(v):.4g}～{max(v):.4g}" for n, v in span.items())
            raise GeometryError(f"二维几何要在 XY 平面画轮廓，再沿 Z 拉伸，所有部件和被减掉的物体的 Z 范围必须一样（现在 {text}，{'、'.join(f.bodies)} 里有一个面只到 Z {q.min():.4g}～{q.max():.4g}）")


def one_plane(parts):
    """二维：侧面被切成几段时（imprint），前后面也会跟着裂开。把前后面重新合成一整块，侧面的分段保留。"""
    flat = lambda q: [f for f in q.Faces() if f.geomType() == "PLANE" and abs(f.normalAt().z) > 0.999]
    if all(len(flat(q)) <= 2 for _, q in parts):
        return parts
    from OCP.ShapeUpgrade import ShapeUpgrade_UnifySameDomain
    comp = cq.Compound.makeCompound([q for _, q in parts])
    u = ShapeUpgrade_UnifySameDomain(comp.wrapped, False, True, False)
    for e in comp.Edges():
        if e.geomType() == "LINE" and abs(e.tangentAt(0.5).z) > 0.999:
            u.KeepShape(e.wrapped)
    u.Build()
    new = cq.Shape.cast(u.Shape()).Solids()
    return [(i, n) for (i, _), n in zip(parts, new)] if len(new) == len(parts) else parts


def plane_edges(M, parts, faces, names):
    """二维问题的边：每条边的名字取自拉伸后对应的侧面。"""
    by = defaultdict(list)
    for f in faces:
        if f.cq is not None:
            for e in f.cq.Edges():
                by[e.hashCode()].append((e, f))
    flat = {k: [f for f in q.Faces() if f.geomType() == "PLANE" and abs(f.normalAt().z) > 0.999] for k, (_, q) in enumerate(parts)}
    z0 = min((f.Center().z for v in flat.values() for f in v), default=0.0)       # 不用包围盒：三角化以后包围盒会带上误差
    diag = max(q.BoundingBox().DiagonalLength for _, q in parts)
    out, base = [], []
    for k, (i, q) in enumerate(parts):
        bot = [f for f in flat[k] if abs(f.Center().z - z0) < 1e-6 * diag]
        if not bot:
            raise GeometryError(f"二维问题要求所有部件都从同一个 XY 平面沿 Z 拉伸，{names[i]} 不符合")
        base += [(i, f) for f in bot]
    seen = {}
    for i, b in base:
        for e in b.Edges():
            k = next((k for k in seen.get(e.hashCode(), []) if out[k]["e"].isSame(e)), None)
            if k is not None:
                out[k]["bodies"].append(names[i])
                continue
            side = [f for g, f in by[e.hashCode()] if g.isSame(e) and not (f.kind == "plane" and abs(f.normal[2]) > 0.999)]
            c = e.Center()
            q3 = np.array([v.toTuple() for v in e.positions(np.linspace(0, 1, 33))])
            seen.setdefault(e.hashCode(), []).append(len(out))
            out.append({"e": e, "bodies": [names[i]], "name": side[0].name if side else "wall", "length": e.Length(), "center": (c.x, c.y, c.z), "face": side[0].id if side else -1,
                        "bbox": [q3.min(0).tolist(), q3.max(0).tolist()], "kind": e.geomType().lower()})
    M.base = base
    return out


def save(M, out, parts, faces, edges, bodies, lo, hi, notes):
    # B-rep：三维写全部实体，二维写底面
    comp, b = TopoDS_Compound(), BRep_Builder()
    b.MakeCompound(comp)
    order = []
    for i, q in (M.base if M.dim != "3d" else parts):
        b.Add(comp, q.wrapped)
        order.append(M.bodies[i][0])
    if order:
        BRepTools.Write_s(comp, str(out / "model.brep"))
        full = cq.Compound.makeCompound([q for _, q in parts])
        try:
            full.exportStep(str(out / "model.step"))
        except Exception:                                             # 导出 STEP 只是方便用户，失败不影响计算
            notes.append("STEP 导出失败")
    # 三角面：划网格和显示都用
    P, T, F, N, off = [], [], [], [], 0
    for f in faces:
        n, _ = tri_area(f.p, f.t)
        pn = np.zeros_like(f.p)
        for k in range(3):
            np.add.at(pn, f.t[:, k], n)
        pn /= np.maximum(np.linalg.norm(pn, axis=1, keepdims=True), 1e-300)
        P.append(f.p)
        T.append(f.t + off)
        F.append(np.full(len(f.p), f.id))
        N.append(pn)
        off += len(f.p)
    P, T, F, N = map(np.concatenate, (P, T, F, N))
    tf = np.concatenate([np.full(len(f.t), f.id) for f in faces])
    np.savez(out / "surface.npz", points=P, tris=T, face=tf)
    # 轮廓线
    seen, segs = set(), []
    for f in faces:
        if f.cq is not None:
            for h, line in edge_lines(f.cq):
                if h not in seen and len(line) > 1:
                    seen.add(h)
                    segs.append(np.repeat(line, 2, axis=0)[1:-1])
    lines = np.concatenate(segs) if segs else np.zeros((0, 3))
    info = {"unit": M.unit, "scale": api.UNITS[M.unit], "dim": M.dim, "bbox": [lo.tolist(), hi.tolist()], "bodies": bodies, "faces": [f.info() for f in faces],
            "edges": [{k: v for k, v in e.items() if k != "e"} for e in edges], "order": order, "params": M.params, "notes": sorted(set(notes), key=notes.index)}
    keep = {}
    for b in M.blades:                                                # 叶片排的原始数据。形状后来又改过的不存：和几何对不上了
        i = next((i for i, (n, kind, _) in enumerate(M.bodies) if kind == "fluid" and n not in keep and abs(bodies[i]["volume"] / b.volume - 1) < 1e-3), None)
        if i is not None:
            keep[M.bodies[i][0]] = {**b.data(M.unit), "names": b.names, "lead": b.lead()}
    info["blades"] = {k: {"count": v["count"], "sections": len(v["sections"]), "tip": v["tip"], "root": v["root"], "rpm": v["rpm"], "names": v["names"], "lead": v["lead"]} for k, v in keep.items()}
    if keep:
        write_json(out / "blades.json", keep)
    else:
        (out / "blades.json").unlink(missing_ok=True)
    write_json(out / "faces.json", info)
    (out / "view.bin").write_bytes(pack({"kind": "geometry", "unit": M.unit, "dim": M.dim, "bbox": [lo.tolist(), hi.tolist()]}, {"position": P, "normal": N, "index": T, "face": F, "lines": lines}))


def main():
    folder = Path(sys.argv[1])
    try:
        build(folder)
        print(json.dumps({"ok": True}))
    except GeometryError as e:
        print(json.dumps({"ok": False, "error": str(e)}, ensure_ascii=False))
    except Exception as e:
        print(json.dumps({"ok": False, "error": f"几何处理出错：{type(e).__name__}: {str(e)[:500]}", "trace": traceback.format_exc()[-3000:]}, ensure_ascii=False))


if __name__ == "__main__":
    main()
