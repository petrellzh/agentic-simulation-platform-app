"""三角网格文件的读取、检查、封口和分片。分片后的每一片就像 CAD 里的一个面，可以起名字、设边界条件。"""
from __future__ import annotations

import numpy as np


def _poly(points, tris):
    import pyvista as pv
    return pv.PolyData(np.asarray(points, float), np.c_[np.full(len(tris), 3), tris].ravel())


def read(path, cap=False, angle=35.0, repair=False):
    from .api import GeometryError, Mesh
    import pyvista as pv
    if path.suffix.lower() == ".3mf":
        pts, tri = _read_3mf(path)
        m = _poly(pts, tri)
    else:
        m = pv.read(str(path))
        if not isinstance(m, pv.PolyData):
            m = m.extract_surface()
    m = m.triangulate().clean(tolerance=1e-7)
    if m.n_cells < 4:
        raise GeometryError(f"{path.name} 里没有可用的三角面")
    capped = np.zeros(m.n_cells, bool)
    if cap and m.n_open_edges:
        import vtk
        f = vtk.vtkFillHolesFilter()
        f.SetInputData(m)
        f.SetHoleSize(1e12)
        f.Update()
        filled = pv.wrap(f.GetOutput()).triangulate()
        capped = np.r_[np.zeros(m.n_cells, bool), np.ones(filled.n_cells - m.n_cells, bool)]
        m = filled
    pts, tri = np.asarray(m.points, float), m.faces.reshape(-1, 4)[:, 1:]
    tri = _orient(pts, tri)
    if repair:
        from ..config import SimError
        from ..mesh import wild
        from .api import M
        try:
            pts, tri, note = wild.repair(pts, tri, None if repair is True else float(repair))
        except SimError as e:
            raise GeometryError(f"{path.name}：{e}") from None
        M.notes.append(f"{path.name} {note}")
        capped = None
    seg = segments(pts, tri, angle, capped)
    return Mesh(pts, tri, path.stem, seg)


MM = {"micron": 1e-3, "millimeter": 1.0, "centimeter": 10.0, "inch": 25.4, "foot": 304.8, "meter": 1000.0}


def _read_3mf(path):
    """3MF：一个零件可以由别的零件拼成，各有位置；按文件自带的单位换算成毫米。"""
    import re
    import zipfile
    import xml.etree.ElementTree as ET
    from .api import GeometryError
    tag = lambda e: e.tag.rsplit("}", 1)[-1]
    roots, P, T = {}, [], []
    with zipfile.ZipFile(path) as z:
        for f in z.namelist():
            if not f.endswith(".model") or z.getinfo(f).file_size > 400e6:
                continue
            text = z.read(f)
            if re.search(rb"<!(DOCTYPE|ENTITY)", text):               # 不解析带外部实体的文件
                raise GeometryError("3MF 文件里有不该出现的内容，没有读取")
            r = ET.fromstring(text)
            roots["/" + f.lstrip("/")] = (r, {o.get("id"): o for o in r.iter() if tag(o) == "object"}, MM.get(r.get("unit", "millimeter"), 1.0))

    def place(e):                                                     # 12 个数：前 9 个是旋转和缩放，后 3 个是平移（行向量在左边乘）
        a = np.eye(4)
        if e.get("transform"):
            a[:, :3] = np.array([float(x) for x in e.get("transform").split()]).reshape(4, 3)
        return a

    def add(f, oid, a, deep=0):
        o = roots.get(f, (None, {}))[1].get(oid)
        if o is None or deep > 30:
            return
        for c in o:
            if tag(c) == "mesh":
                v = np.array([[float(q.get(k)) for k in "xyz"] for q in c.iter() if tag(q) == "vertex"]).reshape(-1, 3)
                t = np.array([[int(q.get(k)) for k in ("v1", "v2", "v3")] for q in c.iter() if tag(q) == "triangle"], int).reshape(-1, 3)
                T.append(t + sum(len(q) for q in P))
                P.append((v @ a[:3, :3] + a[3, :3]) * roots[f][2])
            elif tag(c) == "components":
                for q in c:                                           # 有的软件把零件放在另一个 .model 文件里
                    add(next((v for k, v in q.attrib.items() if k.rsplit("}", 1)[-1] == "path"), f), q.get("objectid"), place(q) @ a, deep + 1)

    for f, (r, objects, _) in roots.items():
        for q in r.iter():
            if tag(q) == "item":
                add(next((v for k, v in q.attrib.items() if k.rsplit("}", 1)[-1] == "path"), f), q.get("objectid"), place(q))
    if not P:                                                         # 没写怎么摆放：全部按原位置读
        for f, (r, objects, _) in roots.items():
            for oid in objects:
                add(f, oid, np.eye(4))
    if not sum(len(q) for q in T):
        raise GeometryError(f"{path.name} 里没有网格")
    return np.vstack(P), np.vstack(T)


def _orient(pts, tri):
    """让三角形方向一致、法向朝外。"""
    import vtk
    import pyvista as pv
    f = vtk.vtkPolyDataNormals()
    f.SetInputData(_poly(pts, tri))
    f.ConsistencyOn()
    f.AutoOrientNormalsOn()
    f.SplittingOff()
    f.ComputePointNormalsOff()
    f.Update()
    out = pv.wrap(f.GetOutput())
    if out.n_cells != len(tri) or out.n_points != len(pts):
        return tri
    t = out.faces.reshape(-1, 4)[:, 1:]
    p = np.asarray(out.points)[t]
    return t if np.einsum("ij,ij->i", p[:, 0], np.cross(p[:, 1], p[:, 2])).sum() >= 0 else t[:, ::-1]


def edges_of(tri):
    e = np.sort(np.r_[tri[:, [0, 1]], tri[:, [1, 2]], tri[:, [2, 0]]], axis=1)
    return e, np.tile(np.arange(len(tri)), 3)


def segments(pts, tri, angle, capped=None):
    """按折角把表面分成片：相邻三角形夹角小于 angle 的算同一片。"""
    from scipy.sparse import coo_matrix
    from scipy.sparse.csgraph import connected_components
    p = pts[tri]
    n = np.cross(p[:, 1] - p[:, 0], p[:, 2] - p[:, 0])
    n /= np.maximum(np.linalg.norm(n, axis=1, keepdims=True), 1e-300)
    e, owner = edges_of(tri)
    order = np.lexsort((e[:, 1], e[:, 0]))
    e, owner = e[order], owner[order]
    same = np.flatnonzero((e[1:] == e[:-1]).all(1))
    a, b = owner[same], owner[same + 1]
    ok = np.einsum("ij,ij->i", n[a], n[b]) > np.cos(np.radians(angle))
    if capped is not None:
        ok &= capped[a] == capped[b]
    a, b = a[ok], b[ok]
    _, lab = connected_components(coo_matrix((np.ones(len(a)), (a, b)), shape=(len(tri),) * 2), directed=False)
    area = np.bincount(lab, np.linalg.norm(np.cross(p[:, 1] - p[:, 0], p[:, 2] - p[:, 0]), axis=1) / 2)
    small = np.argsort(-area)                                         # 大片排前面；特别碎的合成一片
    rank = np.empty_like(small)
    rank[small] = np.arange(len(small))
    lab = rank[lab]
    return np.minimum(lab, 199)


def health(pts, tri):
    """返回开口边数、重复连接的边数。"""
    e, _ = edges_of(tri)
    _, c = np.unique(e, axis=0, return_counts=True)
    return int((c == 1).sum()), int((c > 2).sum())


# ---------------------------------------------------------------- 零件的内腔
class _Links:
    """三角形之间的连接关系：每条有向边 i→j 属于哪个三角形。"""

    def __init__(self, tri, n):
        self.n = n
        d = np.r_[tri[:, [0, 1]], tri[:, [1, 2]], tri[:, [2, 0]]].astype(np.int64)
        k, own = d[:, 0] * n + d[:, 1], np.tile(np.arange(len(tri)), 3)
        o = np.argsort(k, kind="stable")
        self.key, self.own = k[o], own[o]
        back = d[:, 1] * n + d[:, 0]
        self.a, self.b = own, self.at(back)                          # 边两侧的三角形，-1 表示没有
        self.edge = np.minimum(k, back)

    def at(self, k):
        i = np.minimum(np.searchsorted(self.key, k), len(self.key) - 1)
        return np.where(self.key[i] == k, self.own[i], -1)


def _groups(a, b, n):
    from scipy.sparse import coo_matrix
    from scipy.sparse.csgraph import connected_components
    return connected_components(coo_matrix((np.ones(len(a), np.int8), (a, b)), shape=(n, n)), directed=False)[1]


def _rings(m, L, normal, area):
    """平面上的内圈（孔口）：[(圈上的点（按平面法向看顺时针）, 法向, 面积, 所在平面的一个三角形, 孔壁的一个三角形)]。"""
    P, T = m.points, m.tris
    diag = float(np.linalg.norm(P.max(0) - P.min(0)))
    tol = 3e-5 * diag
    c = P[T].mean(1)
    k = np.c_[normal / 4e-3, np.einsum("ij,ij->i", normal, c) / (4 * tol)]
    first = []                                                        # 候选平面：同一平面上至少有 6 个三角形，取其中最大的一个；两种分格，免得正好落在格子边上
    for shift in (0.0, 0.5):
        _, inv, cnt = np.unique(np.floor(k + shift).astype(np.int64), axis=0, return_inverse=True, return_counts=True)
        inv = inv.reshape(-1)
        f = np.lexsort((-area, inv))
        first += f[np.r_[True, inv[f][1:] != inv[f][:-1]]][cnt >= 6].tolist()
    seen, out = np.zeros((0, 4)), []
    for s in first:
        n, d = normal[s], float(normal[s] @ c[s])
        if area[s] == 0 or ((seen[:, :3] @ n > 1 - 1e-5) & (np.abs(seen[:, 3] - d) < tol)).any():
            continue
        seen = np.r_[seen, [[*n, d]]]
        on = np.abs(P @ n - d) < tol
        flat = on[T].all(1) & ((normal @ n > 0.98) | (area < 1e-9 * diag * diag))
        ids = np.flatnonzero(flat)
        if len(ids) < 6:
            continue
        w = np.flatnonzero(flat[L.a] & (L.b >= 0) & flat[L.b])
        new = np.full(len(T), -1)
        new[ids] = np.arange(len(ids))
        lab = _groups(new[L.a[w]], new[L.b[w]], len(ids))
        for g in np.flatnonzero(np.bincount(lab) >= 6):
            t = ids[lab == g]
            e = np.r_[T[t][:, [0, 1]], T[t][:, [1, 2]], T[t][:, [2, 0]]].astype(np.int64)
            fwd, back = e[:, 0] * L.n + e[:, 1], e[:, 1] * L.n + e[:, 0]
            rim = e[~np.isin(back, fwd)]
            nxt = dict(rim.tolist())
            if len(nxt) != len(rim):
                continue
            while nxt:
                a, b = nxt.popitem()
                loop = [a]
                while b != a and b in nxt:
                    loop.append(b)
                    b = nxt.pop(b)
                if b != a or len(loop) < 3:
                    continue
                q = P[loop]
                size = 0.5 * float(np.cross(q - q.mean(0), np.roll(q, -1, 0) - q.mean(0)).sum(0) @ n)
                if size >= 0:
                    continue                                          # 逆时针的是外圈
                i, j = np.array(loop, np.int64), np.roll(np.array(loop, np.int64), -1)
                wall = L.at(j * L.n + i)
                if (wall < 0).any() or (P[T[wall]] @ n - d).mean() >= 0:
                    continue                                          # 往外凸的是凸台，不是孔
                out.append((i, n, -size, int(L.at(i[:1] * L.n + j[:1])[0]), int(wall[0])))
    return out


def inside(m, angle=35.0):
    """零件里面的空腔：把平面上的孔口封起来，内壁单独取出来。返回 [(网格, [(中心, 法向, 直径)])]，体积大的在前。"""
    from .api import Mesh
    P, T = m.points, m.tris
    v = np.cross(P[T[:, 1]] - P[T[:, 0]], P[T[:, 2]] - P[T[:, 0]])
    ln = np.linalg.norm(v, axis=1)
    L = _Links(T, len(P))
    rings = _rings(m, L, v / np.maximum(ln, 1e-300)[:, None], ln / 2)
    ok = L.b >= 0
    shell = _groups(L.a[ok], L.b[ok], len(T))
    cut = np.concatenate([np.minimum(i * L.n + np.roll(i, -1), np.roll(i, -1) * L.n + i) for i, *_ in rings]) if rings else np.zeros(0, np.int64)
    ok &= ~np.isin(L.edge, cut)
    part = _groups(L.a[ok], L.b[ok], len(T))
    box = np.zeros((part.max() + 1, 2, 3))
    for g in range(len(box)):
        q = P[T[part == g]].reshape(-1, 3)
        box[g] = q.min(0), q.max(0)
    span = np.linalg.norm(box[:, 1] - box[:, 0], axis=1)
    home = np.zeros(len(box), int)
    home[part] = shell
    outer = {s: int(max(np.flatnonzero(home == s), key=lambda g: span[g])) for s in np.unique(home)}     # 每个壳最外面的那层
    up = np.arange(len(box))

    def root(g):
        while up[g] != g:
            g = up[g]
        return int(g)

    for _, _, _, a, b in rings:                                       # 内壁上的台阶（沉孔、孔板）不是管口，两边接起来
        a, b = part[a], part[b]
        if a != outer[home[a]] and b != outer[home[b]]:
            up[root(b)] = root(a)
    top = np.array([root(g) for g in range(len(box))])
    out = []
    for g in sorted(set(top.tolist()) - set(outer.values())):
        t = [T[top[part] == g][:, ::-1]]
        pts, caps, mouths = [P], 0, []
        for i, n, size, a, b in rings:
            if part[a] != outer[home[part[a]]] or top[part[b]] != g:
                continue
            c = P[i].mean(0)
            t.append(np.c_[np.full(len(i), len(P) + len(mouths)), np.roll(i, -1), i])
            pts.append(c[None])
            caps += len(i)
            mouths.append((c, n, 2 * np.sqrt(size / np.pi)))
        t, p = np.concatenate(t), np.concatenate(pts)
        if not mouths or health(p, t)[0]:
            continue
        use, inv = np.unique(t, return_inverse=True)
        p, t = p[use], inv.reshape(-1, 3)
        q = Mesh(p, t, m.label, segments(p, t, angle, np.arange(len(t)) >= len(t) - caps))
        if q.volume() > 0:
            out.append((q, mouths))
    return sorted(out, key=lambda x: -x[0].volume())
