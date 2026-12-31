"""读计算结果：网格、各时刻的场、派生量、积分。

  r = Result(算例文件夹)
  r.times                      保存了哪些时刻
  r.fields()                   有哪些场
  r.value("T", (x, y, z))      某一点的值（坐标用几何单位，如 mm）
  r.line("U", a, b)            沿直线取值
  r.mean("p", "inlet")         面平均；r.integral、r.max、r.min、r.force、r.flow、r.heat 类似
  r.history("outlet.T")        计算过程中的监测曲线
压力用相对压力（Pa），温度用摄氏度，应力用 MPa，位移用 mm。二维结果按每米厚度给，轴对称按整圈给。
"""
from __future__ import annotations

import math
import re
from functools import cached_property
from pathlib import Path

import numpy as np

from .. import config, spec as S
from ..config import SimError, from_yaml, read_json, write_json
from ..ccx import frd
from ..foam import files as FF
from . import quantities as Q
from .quantities import ALIAS, COMP, WALL

SIG = {"sxx": 0, "syy": 1, "szz": 2, "sxy": 3, "syz": 4, "szx": 5}
EPS = {"e" + k[1:]: i for k, i in SIG.items()}


# ---------------------------------------------------------------- 多面体网格 -> VTK 单元
def vtk_cells(M):
    """OpenFOAM 的面网格转成标准单元。返回 (类型 -> (n, k) 节点, 每类单元对应的原单元号, 需要加中心点的多面体单元号)。
    加密过渡处的多面体拆成以单元中心为顶点的金字塔和四面体。"""
    off, lab, own, nei = M["off"], M["lab"], M["owner"], M["neighbour"]
    nv = np.diff(off)
    nf, ni = len(own), len(nei)
    nc = int(max(own.max(), nei.max() if ni else 0)) + 1
    C = np.r_[own, nei]
    F = np.r_[np.arange(nf), np.arange(ni)]
    flip = np.r_[np.zeros(nf, bool), np.ones(ni, bool)]               # 对相邻单元来说面的朝向是反的
    s = nv[F]
    cnt = np.bincount(C, minlength=nc)
    tri, quad = np.bincount(C, s == 3, nc).astype(int), np.bincount(C, s == 4, nc).astype(int)
    kind = np.zeros(nc, int)
    kind[(cnt == 4) & (tri == 4)] = 10
    kind[(cnt == 5) & (tri == 4) & (quad == 1)] = 14
    kind[(cnt == 5) & (tri == 2) & (quad == 3)] = 13
    kind[(cnt == 6) & (quad == 6)] = 12
    out, cmap = {}, {}

    def rows(sel, size, first):
        """选中单元的各个面，按单元排好；first 指定哪种边数的面排最前。"""
        i = np.flatnonzero(sel[C])
        o = np.lexsort((s[i] != first, C[i]))
        i = i[o].reshape(-1, size)
        return F[i], flip[i]

    def verts(f, fl, n, outward):
        """f 的 n 个顶点，从单元外面看逆时针（outward）或顺时针。"""
        v = lab[off[f][:, None] + np.arange(n)]
        r = fl if outward else ~fl
        v[r] = v[r][:, ::-1]
        return v

    def other(base, f, n):
        """面 f 上不属于 base 的那个顶点（四面体、金字塔的顶点）。"""
        v = lab[off[f][:, None] + np.arange(n)]
        bad = (v[:, :, None] == base[:, None, :]).any(2)
        return v[np.arange(len(v)), np.argmin(bad, 1)]

    def lift(base, fs, n):
        """base 每个顶点沿侧边对应的另一头。fs：侧面 (m, k)，都是四边形。"""
        v = lab[off[fs][:, :, None] + np.arange(4)]                  # (m, k, 4)
        a, b = v.reshape(len(v), -1), np.roll(v, -1, 2).reshape(len(v), -1)
        ia, ib = (a[:, :, None] == base[:, None, :]).any(2), (b[:, :, None] == base[:, None, :]).any(2)
        res = np.empty_like(base)
        for j in range(n):
            x = base[:, j:j + 1]
            h1, h2 = (a == x) & ~ib, (b == x) & ~ia
            k1, k2 = h1.argmax(1), h2.argmax(1)
            r = np.arange(len(v))
            res[:, j] = np.where(h1[r, k1], b[r, k1], a[r, k2])
        return res
    for t, size, first, n in ((10, 4, 3, 3), (14, 5, 4, 4), (13, 5, 3, 3), (12, 6, 4, 4)):
        sel = kind == t
        if not sel.any():
            continue
        f, fl = rows(sel, size, first)
        base = verts(f[:, 0], fl[:, 0], n, t == 13)
        if t == 10:
            q = np.c_[base, other(base, f[:, 1], 3)]
        elif t == 14:
            q = np.c_[base, other(base, f[:, 1], 3)]
        elif t == 13:
            q = np.c_[base, lift(base, f[:, 2:], 3)]
        else:
            q = np.c_[base, lift(base, f[:, 1:], 4)]
        out[t], cmap[t] = q, np.flatnonzero(sel)
    poly = np.flatnonzero(kind == 0)
    if len(poly):
        rank = np.full(nc, -1)
        rank[poly] = np.arange(len(poly)) + len(M["points"])
        i = np.flatnonzero(kind[C] == 0)
        tet, tc, pyr, pc = [], [], [], []
        for n in np.unique(s[i]):
            j = i[s[i] == n]
            v = lab[off[F[j]][:, None] + np.arange(n)]
            r = ~flip[j]
            v[r] = v[r][:, ::-1]
            top = rank[C[j]]
            if n == 4:
                pyr.append(np.c_[v, top]), pc.append(C[j])
            else:
                if n > 3:                                             # 从编号最小的点开始分三角形，这样面两侧的分法一致
                    k0 = v.argmin(1)
                    v = v[np.arange(len(v))[:, None], (k0[:, None] + np.arange(n)) % n]
                for k in range(1, n - 1):
                    tet.append(np.c_[v[:, [0, k, k + 1]], top]), tc.append(C[j])
        for t, q, c in ((10, tet, tc), (14, pyr, pc)):
            if q:
                out[t] = np.concatenate([*([out[t]] if t in out else []), *q])
                cmap[t] = np.concatenate([*([cmap[t]] if t in cmap else []), *c])
    return out, cmap, poly


def geometry(M, P):
    """面心、面积矢量、单元中心、单元体积。"""
    from ..foam.case import face_geometry
    M = {**M, "points": P}
    fc, Sf = face_geometry(M, np.arange(len(M["owner"])))
    own, nei = M["owner"], M["neighbour"]
    nc, ni = count(M), len(nei)
    n = np.bincount(own, minlength=nc) + np.bincount(nei, minlength=nc)
    c0 = np.stack([(np.bincount(own, fc[:, k], nc) + np.bincount(nei, fc[:ni, k], nc)) / n for k in range(3)], 1)
    v1 = np.einsum("ij,ij->i", Sf, fc - c0[own]) / 3
    v2 = np.einsum("ij,ij->i", Sf[:ni], c0[nei] - fc[:ni]) / 3
    V = np.bincount(own, v1, nc) + np.bincount(nei, v2, nc)
    c = np.stack([(np.bincount(own, v1 * (0.75 * fc[:, k] + 0.25 * c0[own, k]), nc) + np.bincount(nei, v2 * (0.75 * fc[:ni, k] + 0.25 * c0[nei, k]), nc)) / np.where(np.abs(V) > 1e-300, V, 1) for k in range(3)], 1)
    return fc, Sf, c, V


def count(M):
    return int(max(M["owner"].max(), M["neighbour"].max() if len(M["neighbour"]) else 0)) + 1


class Mesh:
    """一套网格和由它算出来的东西。计算中加密或重划网格时，每换一次就有一套。"""

    def __init__(self, folder: Path, hide):
        self.folder, self.hide = folder, hide

    @cached_property
    def M(self):
        return FF.read_mesh(self.folder)

    @cached_property
    def patches(self):
        """参与显示和统计的边界（去掉二维的前后面）。"""
        return {n: q for n, q in self.M["patches"].items() if q["n"] and q["type"] not in self.hide}

    @cached_property
    def vtk(self):
        return vtk_cells(self.M)

    @cached_property
    def weights(self):
        """单元值 -> 节点值，边界面值 -> 边界节点值（壁面上的点取壁面的值）。"""
        from scipy.sparse import csr_matrix
        P = self.M["points"]
        fc, _, cc, _ = geometry(self.M, P)
        cells, cmap, poly = self.vtk
        n0 = len(P)
        I, J = [], []
        for t, q in cells.items():
            own = np.repeat(cmap[t], q.shape[1])
            I.append(q.ravel()), J.append(own)
        I, J = np.concatenate(I), np.concatenate(J)
        ok = I < n0
        I, J = I[ok], J[ok]
        w = 1 / np.maximum(np.linalg.norm(P[I] - cc[J], axis=1), 1e-30)
        W = csr_matrix((w, (I, J)), (n0, len(cc)))
        if len(poly):                                                 # 多面体拆开以后同一对会重复出现，权重取平均没有影响：按出现次数归一
            cnt = csr_matrix((np.ones(len(w)), (I, J)), W.shape)
            W.data /= cnt.data
        s = np.asarray(W.sum(1)).ravel()
        W = csr_matrix((W.data / np.repeat(np.maximum(s, 1e-300), np.diff(W.indptr)), W.indices, W.indptr), W.shape)
        off, lab = self.M["off"], self.M["lab"]
        ids = np.concatenate([np.arange(q["start"], q["start"] + q["n"]) for n, q in self.patches.items() if q["type"] not in ("symmetry", "symmetryPlane", "cyclicAMI", "cyclic")] or [np.zeros(0, int)])
        if len(ids):
            m = off[ids + 1] - off[ids]
            st = np.r_[0, np.cumsum(m)[:-1]]
            pos = np.arange(m.sum()) - np.repeat(st, m) + np.repeat(off[ids], m)
            v, f = lab[pos], np.repeat(np.arange(len(ids)), m)
            w = 1 / np.maximum(np.linalg.norm(P[v] - fc[ids][f], axis=1), 1e-30)
            B = csr_matrix((w, (v, f)), (n0, len(ids)))
            on = np.diff(B.indptr) > 0
            s = np.asarray(B.sum(1)).ravel()
            B = csr_matrix((B.data / np.repeat(np.maximum(s, 1e-300), np.diff(B.indptr)), B.indices, B.indptr), B.shape)
        else:
            B, on = None, np.zeros(n0, bool)
        return W, B, on, ids


def _bytes(v):
    return v.nbytes if isinstance(v, np.ndarray) else sum(_bytes(x) for x in v) if isinstance(v, (tuple, list)) else sum(_bytes(x) for x in v.values()) if isinstance(v, dict) else 0


class Part:
    """一个流体域或传热固体（OpenFOAM 结果）。内部单位：米、开尔文；取出来的量按 F 里写的单位。"""
    hide = ("empty", "wedge")

    def __init__(self, res: "Result", name: str, reg: str, kind: str):
        self.res, self.name, self.reg, self.kind = res, name, reg, kind
        self.fc = res.case
        self.mesh_dir = self.fc / "constant" / reg / "polyMesh"
        self.mat = res.spec["_mat"].get(name) or {}
        self._cache: dict = {}
        self._used = 0
        self._meshes: dict = {}
        self.mesh = self._mesh(self.mesh_dir)

    # ---- 网格
    def _mesh(self, folder):
        k = self._meshes
        if folder not in k:
            while len(k) >= 4:                                        # 每个时刻网格都不同时，只留最近几套
                k.pop(next(iter(k)))
            k[folder] = Mesh(folder, self.hide)
        else:
            k[folder] = k.pop(folder)
        return k[folder]

    M = property(lambda self: self.mesh.M)
    patches = property(lambda self: self.mesh.patches)
    _vtk = property(lambda self: self.mesh.vtk)
    _weights = property(lambda self: self.mesh.weights)
    cells = property(lambda self: count(self.mesh.M))

    @cached_property
    def _where(self):
        """每个时刻用哪个文件夹里的网格：{时刻: (连接关系, 点)}。"""
        out, topo, pts = {}, self.mesh_dir, self.mesh_dir
        for t in sorted({"0", *self.res.times}, key=float):
            d = self.fc / t / self.reg / "polyMesh"
            if FF.there(d / "faces"):
                topo = pts = d
            if FF.there(d / "points"):
                pts = d
            out[t] = (topo, pts)
        return out

    def use(self, t):
        """换到时刻 t 的网格，返回点所在的文件夹。"""
        if t is None or not self.res.moving:
            return self.mesh_dir
        a, b = self._where.get(str(t)) or (self.mesh_dir, self.mesh_dir)
        if a != self.mesh.folder:
            self.mesh = self._mesh(a)
        return b

    def pts(self, t=None):
        """网格点（米）。动网格每个时刻不一样。"""
        d = self.use(t)
        if d == self.mesh.folder:
            return self.M["points"]
        return self._keep(("pts", d), lambda: FF.read_list(b := FF.data(d / "points"), (q := FF._split(b))[1], q[0], "s", 3)[0])

    def _keep(self, key, make):
        """缓存算过的东西，总量超过 500 MB 时丢掉最早的。"""
        c = self._cache
        if key not in c:
            v = make()
            size = _bytes(v)
            while c and self._used + size > 5e8:
                self._used -= _bytes(c.pop(next(iter(c))))
            c[key] = v
            self._used += size
        return c[key]

    def geo(self, t=None):
        """面心、面积矢量、单元中心、单元体积。"""
        d = self.use(t)
        return self._keep(("geo", d), lambda: geometry(self.M, self.pts(t)))

    # ---- 场
    def file(self, f, t):
        return self.fc / str(t) / self.reg / f

    def raw(self, f, t):
        """原始场：(单元值, 所有边界面的值)。没写边界值的面取相邻单元的值。"""
        def make():
            self.use(t)
            p = self.file(f, t)
            nc, ni, nf = self.cells, len(self.M["neighbour"]), len(self.M["owner"])
            k = FF.ncol(FF.head(p)[0]) if FF.there(p) else 0
            if not k:                                                 # 这个时刻没有存这个场
                n = self.F[f].n if f in self.F else 1
                v = np.full((nc, n) if n > 1 else nc, np.nan)
                return v, v[self.M["owner"][ni:]]
            a, b = FF.read_field(p)
            a = np.array(a, float)
            if a.ndim == 1 and (k > 1 or len(a) != nc):               # 处处相同的场只写了一个值
                a = np.tile(a, (nc, 1)) if k > 1 else np.full(nc, a[0] if len(a) else 0.0)
            bv = a[self.M["owner"][ni:]].copy()
            for n, q in self.M["patches"].items():
                v = b.get(n)
                if not q["n"]:
                    continue
                i = slice(q["start"] - ni, q["start"] - ni + q["n"])
                if v is None:                                         # 文件里只写了类型，值要自己补：无滑移是零，滑移和对称面去掉法向分量
                    ty = getattr(b, "types", {}).get(n)
                    if k == 3 and ty == "noSlip":
                        bv[i] = 0.0
                    elif k == 3 and (ty in ("slip", "symmetry", "symmetryPlane", "basicSymmetry") or q["type"] in ("symmetry", "symmetryPlane")):
                        s = self.geo(t)[1][ni:][i]
                        s = s / np.maximum(np.linalg.norm(s, axis=1, keepdims=True), 1e-300)
                        bv[i] -= (bv[i] * s).sum(1, keepdims=True) * s
                    continue
                if v.ndim == a.ndim and len(v) == q["n"] and (k == 1 or v.shape[1] == k):
                    bv[i] = v
                elif v.ndim == 1 and len(v) == k:
                    bv[i] = v if k > 1 else v[0]
            return a, bv
        return self._keep((f, t), make)

    @cached_property
    def _saved(self):
        t = self.res.times[-1] if self.res.times else None
        d = self.fc / str(t) / self.reg
        return {p.name[:-3] if p.name.endswith(".gz") else p.name for p in d.iterdir() if p.is_file()} if t is not None and d.is_dir() else set()

    def has(self, f):
        return f in self._saved

    @cached_property
    def base(self):
        """这个部件自带的量：{名字: Qty}。"""
        return {k: v for k, v in Q.ALL.items() if v.ok(self)}

    @cached_property
    def F(self):
        """这个部件能看的量，加上自己写公式的。"""
        return {**self.base, **{k: v for k, v in self.res.custom.items() if v.ok(self)}}

    def available(self):
        return list(self.F)

    def _ref(self):
        """参考速度和密度（算压力系数用）。"""
        q = self.res.refs(self)
        return q["U"], q["rho"]

    def get(self, f, t):
        """场 f 在时刻 t：(单元值, 边界面值)。只有表面才有的量，单元值是 None。"""
        self.use(t)
        return self._keep(("d", f, t), lambda: self.F[f].fn(self, t))

    def wet(self, f, patch):
        """只有表面才有的量，在这个边界上有没有值。"""
        return self.M["patches"][patch]["type"] in WALL

    # ---- 给派生量用的
    def walls(self):
        return [n for n, q in self.M["patches"].items() if q["n"] and q["type"] in WALL]

    def _faces(self, names):
        return np.concatenate([np.arange(q["start"], q["start"] + q["n"]) for q in (self.M["patches"][n] for n in names)] or [np.zeros(0, int)])

    def distance(self, t):
        """每个单元、每个边界面到最近壁面的距离（米）。"""
        def make():
            import pyvista as pv
            fc, _, cc, _ = self.geo(t)
            ni, w = len(self.M["neighbour"]), self._faces(self.walls())
            off, lab = self.M["off"], self.M["lab"]
            m = off[w + 1] - off[w]
            st = np.r_[0, np.cumsum(m)[:-1]]
            k = np.arange(m.sum()) - np.repeat(st, m)
            v, f = lab[k + np.repeat(off[w], m)], np.repeat(np.arange(len(w)), m)
            i = np.flatnonzero((k >= 1) & (k + 1 < m[f]))
            L = max(float(np.ptp(self.pts(t), axis=0).max()), 1e-300)  # 按尺寸放大到 1，避免很小的模型丢精度
            s = pv.PolyData.from_regular_faces(self.pts(t) / L, np.c_[v[i - k[i]], v[i], v[i + 1]]).clean()
            d = np.abs(np.asarray(pv.PolyData(np.r_[cc, fc[ni:]] / L).compute_implicit_distance(s)["implicit_distance"])) * L
            a, b = d[: len(cc)], d[len(cc):].copy()
            b[w - ni] = 0
            return a, b
        return self._keep(("dist", self.use(t)), make)

    def first(self, t):
        """每个边界面到紧挨着它的单元中心的垂直距离（米）。"""
        fc, Sf, cc, _ = self.geo(t)
        ni = len(self.M["neighbour"])
        n = Sf[ni:] / np.maximum(np.linalg.norm(Sf[ni:], axis=1, keepdims=True), 1e-300)
        return np.abs(((fc[ni:] - cc[self.M["owner"][ni:]]) * n).sum(1))

    def phi(self, t):
        """面流量：(内部面, {边界: 值})。"""
        def make():
            a, b = FF.read_field(self.file("phi", t))
            a = np.array(a, float)
            return (a if len(a) == len(self.M["neighbour"]) else np.full(len(self.M["neighbour"]), a[0] if len(a) else 0.0)), b
        self.use(t)
        return self._keep(("phi", t), make)

    def front(self):
        """二维和轴对称网格正面那一侧的面号。"""
        def make():
            i = self._faces([n for n, q in self.M["patches"].items() if q["n"] and q["type"] in ("empty", "wedge")] or [n for n, q in self.M["patches"].items() if q["n"]])      # 有的固体区域没写 empty，就在全部外表面里找
            from ..foam.case import face_geometry
            S = face_geometry(self.M, i)[1]
            return i[S[:, 2] > 0.5 * np.linalg.norm(S, axis=1)]
        return self._keep(("front", self.mesh.folder), make)

    def front_points(self):
        """每个面有哪些点在正面上：(面号, 点号) 两列。"""
        def make():
            off, lab, i = self.M["off"], self.M["lab"], self.front()
            on = np.zeros(len(self.M["points"]), bool)
            m = off[i + 1] - off[i]
            st = np.r_[0, np.cumsum(m)[:-1]]
            on[lab[np.arange(m.sum()) - np.repeat(st, m) + np.repeat(off[i], m)]] = True
            f = np.repeat(np.arange(len(off) - 1), np.diff(off))
            k = on[lab]
            return f[k], lab[k]
        return self._keep(("frontp", self.mesh.folder), make)

    def stream(self, t):
        """二维流函数在各个网格点上的值（m²/s）：相邻两点之差就是两点之间穿过的流量。"""
        def make():
            from scipy.sparse import csr_matrix
            from scipy.sparse.csgraph import breadth_first_order, connected_components
            M, P = self.M, self.pts(t)
            a, b = self.phi(t)
            v = np.zeros(len(M["owner"]))
            v[: len(a)] = a
            for n, q in M["patches"].items():
                x = b.get(n)
                if x is not None and q["type"] not in ("empty", "wedge"):
                    v[q["start"]: q["start"] + q["n"]] = x if len(x) == q["n"] else x[0] if len(x) == 1 else 0
            f, k = self.front_points()
            m = np.bincount(f, minlength=len(v)) == 2                  # 侧面：正好两个点在正面上
            j = np.flatnonzero(m[f])
            e, g = k[j].reshape(-1, 2), f[j].reshape(-1, 2)[:, 0]
            S = self.geo(t)[1][g]
            d = P[e[:, 1]] - P[e[:, 0]]
            s = np.sign(d[:, 1] * S[:, 0] - d[:, 0] * S[:, 1])
            w = v[g] * s / float(np.ptp(M["points"][:, 2])) / (1.0 if self.res.mode in ("inc", "raw") else self.mat.get("rho", 1.0))
            n = len(P)
            A = csr_matrix((np.ones(2 * len(e)), (np.r_[e[:, 0], e[:, 1]], np.r_[e[:, 1], e[:, 0]])), (n, n))
            D = csr_matrix((np.r_[w, -w], (np.r_[e[:, 0], e[:, 1]], np.r_[e[:, 1], e[:, 0]])), (n, n))
            out = np.zeros(n)
            _, c = connected_components(A, directed=False)
            used = np.unique(k)
            for r in np.unique(c[used]):
                o, pre = breadth_first_order(A, int(used[c[used] == r][0]), directed=False)
                o = o[1:]
                step = np.asarray(D[pre[o], o]).ravel().tolist() if len(o) else []
                val = out.tolist() if len(o) > 1 else out
                for i, p, x in zip(o.tolist(), pre[o].tolist(), step):
                    val[i] = val[p] + x
                out = np.asarray(val, float)
            w = [n for n in self.walls()]                             # 以第一个壁面为零
            z = np.intersect1d(M["lab"][np.concatenate([np.arange(M["off"][i], M["off"][i + 1]) for i in self._faces(w[:1])[:1]] or [np.zeros(0, int)])], used)
            return out - (out[z[0]] if len(z) else out[used].min())
        self.use(t)
        return self._keep(("psi", t), make)

    def grad(self, f, t):
        """格林-高斯梯度。f = (单元值, 边界面值)，返回 (单元, 3, ...)。"""
        fc, Sf, cc, V = self.geo(t)
        own, nei = self.M["owner"], self.M["neighbour"]
        ni = len(nei)
        a, b = f
        d1, d2 = np.abs(np.einsum("ij,ij->i", Sf[:ni], fc[:ni] - cc[own[:ni]])), np.abs(np.einsum("ij,ij->i", Sf[:ni], cc[nei] - fc[:ni]))
        w = d2 / np.maximum(d1 + d2, 1e-300)
        two = a.ndim == 1
        a, b = (a[:, None], b[:, None]) if two else (a, b)
        vf = np.concatenate([w[:, None] * a[own[:ni]] + (1 - w)[:, None] * a[nei], b])
        out = np.empty((len(a), 3, a.shape[1]))
        for i in range(3):
            for j in range(a.shape[1]):
                x = Sf[:, i] * vf[:, j]
                out[:, i, j] = (np.bincount(own, x, len(a)) - np.bincount(nei, x[:ni], len(a))) / V
        return out[:, :, 0] if two else out

    # ---- 节点值和 VTK 网格
    def nodal(self, f, t):
        """节点值；网格里为多面体加的中心点排在最后。"""
        def make():
            a, b = self.get(f, t)
            W, B, on, ids = self._weights
            ni = len(self.M["neighbour"])
            if a is None:
                raise SimError(f"{self.F[f].label}只在壁面上有，请看表面")
            v = W @ a
            if B is not None:
                v[on] = (B @ b[ids - ni])[on]
            poly = self._vtk[2]
            return np.concatenate([v, a[poly]]) if len(poly) else v
        return self._keep(("n", f, t), make)

    def grid(self, t=None, fields=()):
        """pyvista 网格，坐标是几何单位，带节点上的场。"""
        import pyvista as pv

        def make():
            cells, cmap, poly = self._vtk
            P = self.pts(t)
            if len(poly):
                P = np.r_[P, self.geo(t)[2][poly]]
            g = pv.UnstructuredGrid({k: v for k, v in cells.items()}, P / self.res.scale)
            g.cell_data["cell"] = np.concatenate([cmap[k] for k in cells])
            return g
        g = self._keep(("grid", self.use(t)), make).copy(deep=False)
        for f in fields:
            g.point_data[f] = self.nodal(f, t)
        return g

    # ---- 面上的量
    def pick(self, patches=None):
        """名字 -> 实际的边界。允许写接口两侧的任何一种名字，也允许写部件名（表示它的全部壁面）。"""
        if patches is None:
            return [n for n, q in self.patches.items()]
        out = []
        for n in [patches] if isinstance(patches, str) else patches:
            if n in self.patches:
                out.append(n)
            else:
                a, _, b = n.partition("_to_")
                if b and f"{b}_to_{a}" in self.patches:
                    out.append(f"{b}_to_{a}")
                elif n == self.name:
                    out += [k for k in self.patches if k not in out]
                else:                                                 # 别的部件的名字：和它接触的面
                    out += [k for k in self.patches if "_to_" in k and n in k.split("_to_") and k not in out]
        return out

    def on(self, f, patches, t):
        """边界上的 (面心, 面积矢量, 值)。"""
        fc, Sf, _, _ = self.geo(t)
        ni = len(self.M["neighbour"])
        i = np.concatenate([np.arange(self.patches[n]["start"], self.patches[n]["start"] + self.patches[n]["n"]) for n in patches])
        return fc[i], Sf[i], self.get(f, t)[1][i - ni] if f else None

    def flux(self, patches, t):
        """质量流量（kg/s），流出为正。"""
        b = self.phi(t)[1]
        rho = self.mat.get("rho", 1.0) if self.res.mode == "inc" else 1.0
        return np.concatenate([b[n] if b.get(n) is not None and len(b[n]) == self.patches[n]["n"] else np.zeros(self.patches[n]["n"]) for n in patches]) * rho

    def flux_unit(self):
        return "kg/s"

    def through(self, patches, t, what="mass"):
        """每个边界面的质量流量（kg/s）或体积流量（m³/s），流出为正；算不出来是 None。"""
        same = what == ("mass" if self.flux_unit() == "kg/s" else "volume")
        if FF.there(self.file("phi", t)):
            if same:
                return self.flux(patches, t)
            if what == "volume" and self.res.mode == "inc" and self.mat.get("rho"):
                return self.flux(patches, t) / self.mat["rho"]
        if "U" not in self.available():
            return None
        _, s, v = self.on("U", patches, t)
        q = np.einsum("ij,ij->i", v, s)
        if what == "volume":
            return q
        rho = self.on("rho", patches, t)[2] if "rho" in self.available() else self.mat.get("rho")
        return None if rho is None else q * rho

    def surface(self, patches, f, t, flat=False):
        """边界的三角网格：(点, 三角形, 节点值, 轮廓线)。每个边界面单独插值，不同名字的面之间不抹平；flat 时每个小面一个颜色。"""
        P = self.pts(t)
        M = self.M
        ni = len(M["neighbour"])
        fc, Sf, _, _ = self.geo(t)
        out = []
        for n in patches:
            u, loc, off = self._keep(("pp", self.mesh.folder, n), lambda: FF.patch_points(M, n))
            q = M["patches"][n]
            m = np.diff(off)
            face = np.repeat(np.arange(len(m)), m)
            k = np.arange(len(loc)) - np.repeat(off[:-1], m)
            i = np.flatnonzero((k >= 1) & (k + 1 < m[face]))
            tri = np.c_[loc[i - k[i]], loc[i], loc[i + 1]]
            nx = np.where(k + 1 == m[face], np.arange(len(loc)) - k, np.arange(len(loc)) + 1)
            e = np.sort(np.c_[loc, loc[nx]], axis=1)
            _, a, c = np.unique(e, axis=0, return_index=True, return_counts=True)
            rim = e[a[c == 1]]
            ids = np.arange(q["start"], q["start"] + q["n"])
            A = np.linalg.norm(Sf[ids], axis=1)
            if flat and f:
                at = np.zeros(len(u), int)
                at[loc] = np.arange(len(loc))
                out.append({"name": n, "points": P[u][loc] / self.res.scale, "tris": np.c_[i - k[i], i, i + 1], "values": self.get(f, t)[1][ids - ni][face], "rim": at[rim], "normals": (Sf[ids] / np.maximum(A, 1e-300)[:, None])[face]})
                continue
            nor = np.stack([np.bincount(loc, Sf[ids][face, j], len(u)) for j in range(3)], 1)
            v = None
            if f:
                x = self.get(f, t)[1][ids - ni]
                w = np.bincount(loc, A[face], len(u))
                v = np.bincount(loc, (x * A)[face], len(u)) / w if x.ndim == 1 else np.stack([np.bincount(loc, (x[:, j] * A)[face], len(u)) / w for j in range(x.shape[1])], 1)
            out.append({"name": n, "points": P[u] / self.res.scale, "tris": tri, "values": v, "rim": rim, "normals": nor / np.maximum(np.linalg.norm(nor, axis=1, keepdims=True), 1e-300)})
        return out


SUB10 = np.array([[0, 4, 6, 7], [4, 1, 5, 8], [6, 5, 2, 9], [7, 8, 9, 3], [4, 8, 7, 6], [4, 8, 5, 6], [9, 7, 8, 6], [9, 5, 8, 6]])
SUBT6, SUBQ8 = np.array([[0, 3, 5], [3, 1, 4], [5, 4, 2], [3, 4, 5]]), np.array([[0, 4, 7], [4, 1, 5], [5, 2, 6], [6, 3, 7], [4, 5, 7], [5, 6, 7]])


class Struct:
    """固体的力学结果（CalculiX），节点值。"""
    kind, reg = "structure", ""

    def __init__(self, res: "Result"):
        self.res, self.name = res, "结构"
        d = config.npz(res.dir / "计算" / "structure.npz")
        self.d = {k: d[k] for k in d.files}
        if res.run.get("analysis") in ("modal", "buckling") and "U" in self.d:    # 振型的幅值没有物理意义：统一成最大位移为 1 个长度单位，应力和应变按同样的比例
            m = np.sqrt((self.d["U"][:, :, :3].astype(float) ** 2).sum(2)).max(1)
            for k in ("U", "S", "E"):
                if k in self.d:
                    self.d[k] = self.d[k] * (res.scale / np.maximum(m, 1e-300))[:, None, None]
        self.P = self.d["points"]
        self.T = self.d["frame_time"]
        self.bodies = [str(b) for b in self.d["bodies"]]
        self.cells = []
        for i, b in enumerate(self.bodies):
            for k in self.d:
                if k.startswith(f"cell_{i}_"):
                    self.cells.append((b, self.d[k]))
        self.two = res.info["dim"] != "3d"
        self.faces = {}
        for k, q in self.d.items():
            if k.startswith("face_"):
                _, ty, n = k.split("_", 2)
                self.faces.setdefault(n, []).append(q)
        self._cache, self._used = {}, 0
        self.patches = self.faces

    _keep = Part._keep

    @cached_property
    def base(self):
        """这个部件自带的量：{名字: Qty}。振型只有相对大小，名字里说明。"""
        an, out = self.res.run.get("analysis"), {}
        for f in self._list():
            v = Q.ALL[f]
            if an in ("modal", "buckling") and f != "T":
                v = v._replace(label="振型（归一化）", unit="") if f == "disp" else v._replace(label=v.label + f"（最大位移为 1 {self.res.unit} 时）")
            out[f] = v
        return out

    F = Part.F

    def available(self):
        return list(self.F)

    def _list(self):
        D, S3 = self.d, ("sxx", "syy", "szz", "sxy", "syz", "szx")
        an = self.res.run.get("analysis", "static")
        out = ["disp"] if "U" in D else []
        if "S" in D and an != "buckling":
            out += ["mises", "s1", "s2", "s3", *(["sf"] if self._yield() is not None and an not in ("modal", "harmonic") else []), "tresca", "tmax", "hyd", "triax", *S3[: 4 if self.two else 6]]
        if "PEEQ" in D and np.nanmax(D["PEEQ"]) > 0:
            out.append("peeq")
        if "E" in D and an != "buckling":
            out += ["exx", "eyy", "ezz", "exy", *([] if self.two else ["eyz", "ezx"]), "e1", "e3", "eeq"]
            if "S" in D and "peeq" not in out and "T" not in D:       # 有热应变或塑性时，应力乘应变不是弹性能
                out.append("sed")
        if "T" in D and np.ptp(D["T"]) > 1e-3:
            out.append("T")
        return out

    def _yield(self):
        """每个节点的屈服强度（Pa）；没有数据的部件是 NaN。"""
        def make():
            y = np.full(len(self.P), np.nan)
            for b, c in self.cells:
                v = (self.res.spec["_mat"].get(b) or {}).get("yield")
                if v:
                    n = np.unique(c)
                    y[n] = np.fmin(y[n], float(v))
            return y if np.isfinite(y).any() else None
        return self._keep("yield", make)

    def nodal(self, f, i):
        def make():
            D = self.d
            s = lambda: np.nan_to_num(D["S"][i].astype(float))
            if f == "disp":
                return D["U"][i].astype(float) * (1e3 if self.res.run.get("analysis") not in ("modal", "buckling") else 1 / self.res.scale)
            if f == "mises":
                return frd.mises(s()) / 1e6
            if f in ("s1", "s2", "s3"):
                return frd.principal(s())[:, int(f[1]) - 1] / 1e6
            if f in SIG:
                return s()[:, SIG[f]] / 1e6
            if f in ("tresca", "tmax"):
                p = frd.principal(s())
                return (p[:, 0] - p[:, 2]) / 1e6 / (1 if f == "tresca" else 2)
            if f == "hyd":
                return s()[:, :3].mean(1) / 1e6
            if f == "triax":
                x = s()
                return x[:, :3].mean(1) / np.maximum(frd.mises(x), 1.0)
            if f == "sf":
                return np.minimum(self._yield() / np.maximum(frd.mises(s()), 1.0), 100.0)
            e = lambda: np.nan_to_num(D["E"][i].astype(float))
            if f in EPS:
                return e()[:, EPS[f]]
            if f in ("e1", "e3"):
                return frd.principal(e())[:, int(f[1]) - 1]
            if f == "eeq":
                return frd.mises(e()) * 2 / 3
            if f == "sed":
                return 0.5 * (s() * e() * [1, 1, 1, 2, 2, 2]).sum(1)
            if f in self.res.custom:
                return self.res.custom[f].fn(self, i)[0]
            if f == "peeq":
                return np.nan_to_num(D["PEEQ"][i][:, 0].astype(float))
            if f == "T":
                return D["T"][i][:, 0].astype(float) - 273.15
            raise SimError(f"结构结果里没有 {f}。现有：{'、'.join(self.available())}")
        return self._keep((f, i), make)

    def grid(self, i=-1, fields=(), deform=0.0):
        """拆成线性单元的 pyvista 网格（二阶单元的中间节点也用上）。"""
        import pyvista as pv
        P = (self.P + deform * self.d["U"][i][:, :3]) / self.res.scale
        if self.two:
            tri = np.concatenate([c[:, SUBT6 if c.shape[1] == 6 else SUBQ8].reshape(-1, 3) for _, c in self.cells])
            g = pv.UnstructuredGrid({5: tri}, P)
            g.cell_data["body"] = np.concatenate([np.full(len(c) * (4 if c.shape[1] == 6 else 6), self.bodies.index(b)) for b, c in self.cells])
        else:
            tet = np.concatenate([(c[:, SUB10] if c.shape[1] == 10 else c[:, None, :4]).reshape(-1, 4) for _, c in self.cells])
            g = pv.UnstructuredGrid({10: tet}, P)
            g.cell_data["body"] = np.concatenate([np.full(len(c) * (8 if c.shape[1] == 10 else 1), self.bodies.index(b)) for b, c in self.cells])
        for f in fields:
            g.point_data[f] = self.nodal(f, i)
        return g

    def pick(self, patches=None):
        if patches is None:
            return list(self.faces)
        out = []
        for n in [patches] if isinstance(patches, str) else patches:
            a, _, b = n.partition("_to_")
            m = n if n in self.faces else f"{b}_to_{a}" if b and f"{b}_to_{a}" in self.faces else None
            if m:
                out.append(m)
            elif n in self.bodies:
                c = np.zeros(len(self.P), bool)
                for x, q in self.cells:
                    if x == n:
                        c[q] = True
                out += [k for k, v in self.faces.items() if all(c[q].all() for q in v)]
        return out

    def surface(self, patches, f, i, flat=False):
        out = []
        val = self.nodal(f, i) if f else None
        U = self.d["U"][i][:, :3] / self.res.scale if "U" in self.d else None
        if self.two:
            tri = {b: [] for b in self.bodies}
            for b, c in self.cells:
                tri[b].append(c[:, SUBT6 if c.shape[1] == 6 else SUBQ8].reshape(-1, 3))
            src = [(b, np.concatenate(t)) for b, t in tri.items() if t]
        else:
            src = [(n, np.concatenate([q[:, SUBT6].reshape(-1, 3) if q.shape[1] == 6 else q[:, :3] for q in self.faces[n]])) for n in patches]
        for n, t in src:
            u, inv = np.unique(t, return_inverse=True)
            q = inv.reshape(-1, 3)
            e = np.sort(np.r_[q[:, [0, 1]], q[:, [1, 2]], q[:, [2, 0]]], axis=1)
            _, a, c = np.unique(e, axis=0, return_index=True, return_counts=True)
            p = self.P[u] / self.res.scale
            w = np.cross(p[q[:, 1]] - p[q[:, 0]], p[q[:, 2]] - p[q[:, 0]])
            nn = np.stack([np.bincount(q.ravel(), np.repeat(w[:, j], 3), len(u)) for j in range(3)], 1)
            out.append({"name": n, "points": p, "tris": q, "values": None if val is None else val[u], "rim": e[a[c == 1]], "disp": None if U is None else U[u], "normals": nn / np.maximum(np.linalg.norm(nn, axis=1, keepdims=True), 1e-300)})
        return out

    def area(self, name):
        """每个表面三角形的面积和节点（积分用）。"""
        return None


class Fields(dict):
    """场的清单。print 时按组列出，每组一行。"""

    def __repr__(self):
        out = {}
        for k, v in self.items():
            out.setdefault(v["group"], []).append(f"{k} {v['label']}" + (f" [{v['unit']}]" if v["unit"] else "") + ("（矢量）" if v["vector"] else "（张量）" if v["parts_n"] > 3 else "") + ("（只在壁面上）" if v["surface"] else ""))
        return "\n".join(f"{g}：{'；'.join(out[g])}" for g in Q.GROUPS if g in out)


class Section(dict):
    """截面内力。print 时给一句话。"""

    def __repr__(self):
        g = lambda k: f"{self[k]:.4g}"
        return (f"截面积 {g('area')} {self['unit']}²，形心 {self['centroid']}；轴力 {g('N')} N（拉为正），剪力 {g('V')} N，弯矩 {g('M')} N·m，扭矩 {g('T')} N·m；"
                f"名义正应力 N/A = {g('axial')} MPa，加上弯曲后 {g('min')}～{g('max')} MPa；截面上最大米塞斯 {g('mises')} MPa")


CUSTOM, REFER = "自定义量.json", "参考值.json"


class Frame(int):
    """第几帧。普通的数字表示时刻（秒），要按序号取时用它。"""


def when(q: dict):
    """请求里的时刻：界面给第几帧（frame），AI 和脚本给时刻（time）。"""
    return Frame(q["frame"]) if q.get("frame") is not None else q.get("time")


class Result:
    notice = None                                                     # 分析脚本里用：有点落在模型外时提醒

    def __init__(self, case="."):
        self.dir = Path(case)
        kept = read_json(self.dir / "计算" / "设置.json") or {}       # 算这个结果时的设置和几何
        self.info = kept.get("info") or read_json(self.dir / "几何" / "faces.json")
        self.run = read_json(self.dir / "计算" / "run.json")
        if not self.info or not self.run:
            raise SimError("还没有计算结果，请先求解")
        now = from_yaml((self.dir / "case.yaml").read_text(encoding="utf-8")) or {}
        self.spec = S.normalize({**kept["case"], **{k: now[k] for k in ("title", "notes") if k in now}} if kept.get("case") else now, self.info)
        self.scale, self.unit, self.dim = self.info["scale"], self.info["unit"], self.info["dim"]
        self.moving = bool(self.run.get("moving"))
        self.physics, self.mode = self.spec["physics"], self.run.get("mode")
        self.foam: list[Part] = []
        c = self.case = self.dir / "计算" / (self.run.get("folder") or "")
        self.custom, self.given = {}, read_json(self.dir / REFER, {}) or {}
        if self.physics == "openfoam":
            from . import free
            self.times, self.foam = free.load(self)
        elif self.physics != "structure":
            from ..foam.solve import times
            self.times = times(c)
            kind = {b["name"]: b["kind"] for b in self.info["bodies"]}
            if (c / "constant" / "polyMesh" / "owner").exists():
                self.foam = [Part(self, next(n for n, k in kind.items() if k == "fluid"), "", "fluid")]
            else:
                self.foam = [Part(self, n, n, k) for n, k in kind.items() if (c / "constant" / n / "polyMesh" / "owner").exists()]
        self.struct = Struct(self) if (c / "structure.npz").exists() else None
        if self.physics == "structure":
            self.times = [f"{x:g}" for x in self.struct.T]
        self.parts = [*self.foam, *([self.struct] if self.struct else [])]
        for x in read_json(self.dir / CUSTOM, []) or []:
            try:
                self._add(**x)
            except SimError:                                          # 换了求解内容以后，以前写的公式可能用不上
                pass

    @cached_property
    def dt(self):
        """最后一步的时间步长（秒），稳态没有。"""
        if not self.run.get("transient") or not self.times:
            return None
        try:
            return float(re.search(r"deltaT\s+([^;\s]+)", (self.case / self.times[-1] / "uniform" / "time").read_text(encoding="utf-8", errors="replace"))[1])
        except (OSError, TypeError, ValueError):
            return None

    # ---- 参考值：算 Cp、Cf、换热系数、努塞尔数这些系数用，只影响怎么看结果
    def refs(self, p) -> dict:
        """流体 p 的参考速度 U（m/s）、密度 rho（kg/m³）、长度 L（几何单位）、温度 T（℃，没有就是 None）。"""
        a, T = (self.spec.get("_re") or {}).get(p.name) or {}, self.spec["reference"]["temperature"]
        return {"U": float(a.get("U") or 0), "rho": float(p.mat.get("rho") or 1.0), "L": float(f"{(a.get('L') or 0) / self.scale:.10g}"), "T": T - 273.15 if T else None, **self.given}

    def reference(self, **kw) -> dict:
        """看或改参考值：velocity（m/s）、density（kg/m³）、length（几何单位）、temperature（℃）。写 None 恢复自动，不写参数只看现在的值。"""
        name = {"velocity": "U", "density": "rho", "length": "L", "temperature": "T"}
        for k, v in kw.items():
            if k not in name:
                raise SimError(f"参考值没有 {k}，可以写 {'、'.join(name)}")
            if v is None:
                self.given.pop(name[k], None)
                continue
            v = S.num(v, k)
            if v <= (-273.15 if k == "temperature" else 0):
                raise SimError(f"参考值 {k} 要大于 {-273.15 if k == 'temperature' else 0}")
            self.given[name[k]] = v
        if kw:
            write_json(self.dir / REFER, self.given) if self.given else config.remove(self.dir / REFER)
            for p in self.parts:
                p.__dict__.pop("base", None)
                p.__dict__.pop("F", None)
                if hasattr(p, "_cache"):
                    p._cache.clear()
                    p._used = 0
        p = next((p for p in self.foam if p.kind == "fluid"), None)
        return {k: self.refs(p)[n] for k, n in name.items()} if p else {}

    # ---- 自己写公式的量
    def _add(self, name, expr, label="", unit=""):
        from . import expr as E
        self.custom[name] = E.quantity(self, name, expr, label, unit)
        for p in self.parts:
            p.__dict__.pop("F", None)

    def define(self, name, expr, label="", unit=""):
        """用公式定义一个新的量，之后和别的场一样用，界面里也能选。公式里写场名和函数，如 "0.5*rho*mag(U)**2"、"U.x/30"、"mag(grad(T))"。"""
        from . import expr as E
        E.check_name(self, name)
        self._add(name, expr, label or name, unit)
        E.save(self.dir / CUSTOM, name, expr, label or name, unit)
        return self.fields()[name]

    def undefine(self, name):
        """删掉自己定义的量。"""
        from . import expr as E
        if name not in self.custom:
            raise SimError(f"没有自定义的量 {name}")
        used = [k for k, q in self.custom.items() if name in getattr(q, "need", ())]
        if used:
            raise SimError(f"{'、'.join(used)} 用到了 {name}，先删掉它们")
        self.custom.pop(name)
        E.drop(self.dir / CUSTOM, name)
        for p in self.parts:
            p.__dict__.pop("F", None)

    # ---- 时刻
    def frames(self) -> list[dict]:
        """界面用的时刻列表：{label, value}。"""
        an = self.run.get("analysis")
        if an == "modal":
            f = self.run.get("frequencies") or []
            return [{"label": f"第 {i + 1} 阶　{f[i]:.4g} Hz" if i < len(f) else f"第 {i + 1} 阶", "value": f[i] if i < len(f) else 0} for i in range(len(self.struct.T))]
        if an == "buckling":
            f = self.run.get("buckling") or []
            return [{"label": f"第 {i + 1} 阶　载荷系数 {f[i]:.4g}" if i < len(f) else f"第 {i + 1} 阶", "value": f[i] if i < len(f) else 0} for i in range(len(self.struct.T))]
        if an == "harmonic":
            return [{"label": f"{t:.4g} Hz", "value": t} for t in self.struct.T]
        if self.physics == "structure":
            n = len(self.struct.T)
            return [{"label": f"{t:.4g} s" if an == "transient" else f"载荷 {t / self.struct.T[-1] * 100:.0f}%", "value": float(t)} for t in self.struct.T] if n > 1 else [{"label": "结果", "value": 1.0}]
        if self.physics == "openfoam":
            u = "" if not self.run.get("transient") else " °CA" if (self.case / "constant" / "engineGeometry").exists() else " s"
            return [{"label": (f"{float(t):.4g}" if self.run.get("transient") else f"第 {t} 步") + u, "value": float(t)} for t in self.times]
        if not self.run.get("transient"):
            return [{"label": "稳态", "value": float(self.times[-1])}] if self.times else []
        return [{"label": f"{float(t):.4g} s", "value": float(t)} for t in self.times]

    @property
    def timed(self) -> bool:
        """各帧是不是按时间（或频率、迭代步）排的；模态、屈曲、载荷步不是。"""
        return self.physics != "structure" or self.run.get("analysis") in ("transient", "harmonic")

    def _t(self, time):
        """时刻 -> 保存的帧。数字是时刻（秒），取最接近的一帧；Frame(i) 和负整数才是第几帧。模态、屈曲、载荷步没有时刻，整数就是第几帧。"""
        n = len(self.times)
        if not n:
            raise SimError("没有保存的结果")
        if time is None:
            if self.run.get("analysis") == "harmonic" and "amp" in self.struct.d:
                return Frame(np.argmax(self.struct.d["amp"]))         # 共振的那一帧
            return Frame(0 if self.run.get("analysis") in ("modal", "buckling") else n - 1)
        if isinstance(time, str):
            m = re.search(r"-?\d+\.?\d*(?:[eE][-+]?\d+)?", time)
            if not m:
                raise SimError(f"时刻 {time} 看不懂，写数字" + (f"。{time} 是面的名字：看一个面上的最大、最小、平均，用 r.report(场, [\"{time}\"])" if time in self.faces() else ""))
            time = float(m[0])
        if isinstance(time, Frame) or isinstance(time, (int, np.integer)) and (time < 0 or not self.timed):
            if not -n <= time < n:
                raise SimError(f"只有 {n} 帧结果，序号 0 到 {n - 1}")
            return Frame(int(time) % n)
        v = [float(x["value"]) for x in self.frames()]
        lo, hi, t = min(v), max(v), float(time)
        if not lo - 0.02 * (hi - lo) - 1e-12 <= t <= hi + 0.02 * (hi - lo) + 1e-12 and self.run.get("transient") and n > 1:
            raise SimError(f"保存的时刻是 {lo:g} 到 {hi:g} s，没有 {t:g} s")
        return Frame(int(np.argmin([abs(x - t) for x in v])))

    def key(self, part, i):
        """某个部件在第 i 帧用的钥匙：OpenFOAM 用时刻文件夹名，结构用序号。"""
        if part.kind != "structure":
            return self.times[i]
        if self.physics == "structure":
            return i
        return int(np.argmin(np.abs(part.T - float(self.times[i])))) if self.run.get("transient") else len(part.T) - 1

    # ---- 场
    def fields(self) -> dict:
        """{场名: {label, unit, vector, surface, group, comps, parts}}"""
        out = Fields()
        for p in self.parts:
            for f, v in p.F.items():
                o = out.setdefault(f, {"label": v.label, "unit": v.unit.replace("几何单位", self.unit), "vector": v.n == 3, "parts_n": v.n, "comps": list(COMP.get(v.n, ())), "surface": v.where == "s", "group": v.group, "signed": v.signed, "parts": []})
                o["parts"].append(p.name)
        return Fields(sorted(out.items(), key=lambda x: (Q.GROUPS.index(x[1]["group"]), Q.ORDER.get(x[0], -1))))

    @property
    def F(self):
        """{场名: Qty}，各部件的合在一起。"""
        out = {}
        for p in self.parts:
            for k, v in p.F.items():
                out.setdefault(k, v)
        return out

    def title(self, f, c=None):
        """场的中文名，带分量。"""
        v = self.F[f]
        return v.label + (f" {COMP[v.n][c]} 分量" if c is not None else "大小" if v.n > 1 else "")

    def faces(self) -> dict:
        """{面名: 所在部件}"""
        return {n: p.name for p in reversed(self.parts) for n in p.patches}

    def part(self, name=None, field=None):
        """按名字或场找部件。"""
        if name:
            for p in self.parts:
                if p.name == name or p.kind == "structure" and name in ("structure", *p.bodies):
                    return p
            raise SimError(f"没有部件 {name}。现有：{'、'.join(p.name for p in self.parts)}")
        ok = [p for p in self.parts if field is None or field in p.available()]
        if not ok:
            raise SimError(f"结果里没有 {field}。现有的场：{'、'.join(self.fields())}")
        return ok[0]

    def _alias(self, f):
        """常见的其他写法：Ux、U_x、U:x -> U.x；wallShearStress -> tau；大小写不同的名字。"""
        F, low = self.F, {k.lower(): k for k in self.F}

        def one(s):
            s = s.strip().lower()
            k = ALIAS.get(re.sub(r"[\s_-]", "", s))
            return k if k in F else low.get(s) or ("disp" if s == "u" and "disp" in F else None)      # 有限元软件里 U 是位移
        if k := one(f):
            return k
        m = re.fullmatch(r"(.+?)[.:_ \[]*(xx|xy|xz|yx|yy|yz|zx|zy|zz|x|y|z|mag|magnitude)\]?", f)
        if m and (k := m[1] if m[1] in F else one(m[1])) and F[k].n > 1:
            return k + ("" if m[2].startswith("mag") else "." + m[2])

    def _split(self, f):
        """"U.x" -> ("U", 0)；"U" -> ("U", None)；矢量和张量默认取大小。"""
        a, _, c = str(f).partition(".")
        F = self.F
        if str(f) in F:                                               # 多相算例的场名里本来就有点，如 alpha.water、U.air
            return str(f), None
        while a not in F and "." in c:
            b, _, c = c.partition(".")
            a = f"{a}.{b}"
        if a not in F and (g := self._alias(str(f))):
            return self._split(g)
        if a not in F:
            import difflib
            near = [k for k in difflib.get_close_matches(str(f), F, 4, 0.5)]
            raise SimError(f"结果里没有场 {f}。" + (f"相近的有 {'、'.join(f'{k}（{F[k].label}）' for k in near)}。" if near else "") + f"现有：{'、'.join(F)}")
        n = COMP.get(F[a].n, ())
        if c in ("", "mag"):
            return a, None
        if c not in n and F[a].n == 6 and c[::-1] in n:
            c = c[::-1]
        if c not in n:
            raise SimError(f"{f}：{F[a].label}" + (f"可以取分量 {'、'.join('.' + x for x in n)}" if n else "是标量，没有分量"))
        return a, n.index(c)

    @staticmethod
    def scalar(v, c):
        if v is None or v.ndim == 1:
            return v
        if c is not None:
            return v[:, c]
        return np.sqrt((v**2 * [1, 2, 2, 1, 2, 1]).sum(1)) if v.shape[1] == 6 else np.linalg.norm(v, axis=1)

    # ---- 点、线
    def _parts(self, f, part=None):
        a, c = self._split(f)
        ps = [self.part(part)] if part else [p for p in self.parts if a in p.available()]
        return a, c, ps

    def probe(self, f, pts, time=None, part=None):
        """若干点上的值（几何单位的坐标）。域外的点是 NaN。矢量场不带分量时返回大小。"""
        import pyvista as pv
        a, c, ps = self._parts(f, part)
        X = np.atleast_2d(np.asarray(pts, float))
        if X.shape[1] == 2:
            X = np.c_[X, np.zeros(len(X))]
        out = np.full(len(X), np.nan)
        i = self._t(time)
        for p in ps:
            if p.F[a].where == "s":
                raise SimError(f"{p.F[a].label}只在壁面上有，用 r.on(\"{a}\", 面名) 取")
            g = p.grid(self.key(p, i), [a])
            Y = X.copy()
            if self.dim != "3d":
                Y[:, 2] = (g.bounds[4] + g.bounds[5]) / 2
            q = pv.PolyData(Y).sample(g, tolerance=1e-6 * g.length, snap_to_closest_point=False)
            ok = np.asarray(q["vtkValidPointMask"]).astype(bool)
            v = self.scalar(np.asarray(q[a]), c)
            put = ok & np.isnan(out)
            out[put] = v[put]
            miss = np.flatnonzero(np.isnan(out))
            if len(miss):                                             # 正好落在边界上的点，因为舍入会算成在外面：取最近处的值
                e = np.ptp(np.array(self.info["bbox"]), axis=0)[: 3 if self.dim == "3d" else 2]
                j, near = g.find_closest_cell(Y[miss], return_closest_point=True)
                near = np.atleast_2d(near)
                hit = np.flatnonzero(np.linalg.norm(near - Y[miss], axis=1) < 2e-3 * e.min())
                if len(hit):
                    cc = np.array([g.get_cell(int(k)).center for k in np.atleast_1d(j)[hit]])
                    q = pv.PolyData(near[hit] + 0.01 * (cc - near[hit])).sample(g, tolerance=1e-6 * g.length, snap_to_closest_point=False)
                    v = np.where(np.asarray(q["vtkValidPointMask"]).astype(bool), self.scalar(np.asarray(q[a]), c), np.nan)
                    out[miss[hit]] = v
        if self.notice and np.isnan(out).any():
            self.notice(X[np.isnan(out)], len(X))
        return out

    def value(self, f, point, time=None, part=None):
        return float(self.probe(f, [point], time, part)[0])

    def line(self, f, a, b, n=200, time=None, part=None):
        """沿 a→b 取 n 个点。返回 (离 a 的距离, 值)，距离是几何单位。"""
        a, b = (np.r_[np.asarray(x, float), 0.0][:3] for x in (a, b))
        s = np.linspace(0, 1, n)
        return s * np.linalg.norm(b - a), self.probe(f, a + s[:, None] * (b - a), time, part)

    def section(self, at, normal="x", part=None, time=None) -> Section:
        """固体一个截面上的内力：对应力积分得到轴力、剪力、弯矩、扭矩和名义应力。
        at 是截面经过的点，取离它最近的那一块；只写一个数时是沿法向的位置，算整个切面。normal 写 "x"、"-z" 或矢量，力是法向一侧对另一侧的作用。"""
        p = self.struct
        if not p or "S" not in p.d:
            raise SimError("没有固体的应力结果，算不了截面内力")
        if self.dim == "axi":
            raise SimError("轴对称的结果不能算截面内力，用 r.line 沿截面取应力")
        if isinstance(normal, str):
            n = np.zeros(3)
            n["xyz".index(normal.strip().lower()[-1])] = -1.0 if normal.strip()[0] == "-" else 1.0
        else:
            n = np.r_[np.asarray(normal, float), 0.0][:3]
            n = n / np.linalg.norm(n)
        o = float(at) * np.abs(n) if np.ndim(at) == 0 else np.r_[np.asarray(at, float), 0.0][:3]
        S6 = [*SIG][: 4 if p.two else 6]
        g = p.grid(self.key(p, self._t(time)), [*S6, "mises"])
        if part:
            if part not in p.bodies:
                raise SimError(f"没有固体 {part}。现有：{'、'.join(p.bodies)}")
            g = g.extract_cells(np.flatnonzero(g.cell_data["body"] == p.bodies.index(part)))
        q = g.slice(normal=n, origin=o, generate_triangles=True)
        if q.n_cells and np.ndim(at):
            q = q.connectivity()
            j = q.point_data["RegionId"][np.linalg.norm(q.points - o, axis=1).argmin()]
            q = q.extract_cells(np.flatnonzero(q.cell_data["RegionId"] == j)).extract_surface(algorithm=None)
        if not q.n_cells:
            raise SimError("这个截面没有切到固体，检查位置和法向")
        X, k = q.points.astype(float) * self.scale, 2 if p.two else 3
        c = (q.lines if p.two else q.faces).reshape(-1, k + 1)[:, 1:]
        s = {f: np.asarray(q[f], float) * 1e6 for f in S6}
        z = np.zeros(len(X))
        xx, yy, zz, xy, yz, zx = (s.get(f, z) for f in SIG)
        t = np.stack([xx * n[0] + xy * n[1] + zx * n[2], xy * n[0] + yy * n[1] + yz * n[2], zx * n[0] + yz * n[1] + zz * n[2]], 1)
        if p.two:                                                     # 辛普森积分；三角形用三条边的中点
            w = np.linalg.norm(X[c[:, 1]] - X[c[:, 0]], axis=1) * float(self.run.get("thickness") or 1.0)
            at3 = lambda v: np.stack([v[c[:, 0]], (v[c[:, 0]] + v[c[:, 1]]) / 2, v[c[:, 1]]], 1)
            w = (w[:, None] * np.array([1, 4, 1]) / 6).ravel()
        else:
            w = np.linalg.norm(np.cross(X[c[:, 1]] - X[c[:, 0]], X[c[:, 2]] - X[c[:, 0]]), axis=1) / 2
            at3 = lambda v: np.stack([(v[c[:, a]] + v[c[:, b]]) / 2 for a, b in ((0, 1), (1, 2), (2, 0))], 1)
            w = np.repeat(w / 3, 3)
        Y, T = at3(X).reshape(-1, 3), at3(t).reshape(-1, 3)
        A = w.sum()
        o = (w[:, None] * Y).sum(0) / A
        F, M = (w[:, None] * T).sum(0), (w[:, None] * np.cross(Y - o, T)).sum(0)
        d, sn = Y - o, T @ n
        k = np.linalg.pinv((w[:, None] * d).T @ d, rcond=1e-9) @ ((w * sn) @ d)      # 和弯矩等效的线性分布
        lin = F @ n / A + (X - o) @ k
        r = lambda v: [float(f"{x:.5g}") + 0.0 for x in v]
        return Section(N=float(F @ n), V=float(np.linalg.norm(F - F @ n * n)), M=float(np.linalg.norm(M - M @ n * n)), T=float(M @ n), force=r(F), moment=r(M), area=float(A / self.scale**2), unit=self.unit, centroid=self.at(o),
                       axial=float(F @ n / A / 1e6), min=float(lin.min() / 1e6), max=float(lin.max() / 1e6), shear=float(np.linalg.norm(F - F @ n * n) / A / 1e6), mises=float(np.max(q["mises"])))

    # ---- 面积分
    def on(self, f, faces, time=None):
        """面上的分布：{"x": 面心坐标（几何单位）, "area": 面积 m², "normal": 法向, "value": 值}。矢量的 value 是大小，三个分量在 "vector" 里。"""
        a, c = self._split(f)
        more = lambda v: {"vector": v} if v.ndim == 2 and v.shape[1] == 3 and c is None else {}
        i = self._t(time)
        for p in self.foam:
            n = p.pick(faces)
            if n and a in p.available():
                x, s, v = p.on(a, n, self.times[i])
                return {"x": x / self.scale, "area": np.linalg.norm(s, axis=1) * self.per(p), "value": self.scalar(v, c), "normal": s / np.maximum(np.linalg.norm(s, axis=1, keepdims=True), 1e-300), **more(v)}
        if self.struct and self.struct.pick(faces) and not self.struct.two:
            q = self.struct.surface(self.struct.pick(faces), a, self.key(self.struct, i))
            X = np.concatenate([g["points"][g["tris"]] for g in q])
            V = np.concatenate([self.scalar(g["values"], c)[g["tris"]].mean(1) for g in q])
            w = np.cross(X[:, 1] - X[:, 0], X[:, 2] - X[:, 0])
            A = np.linalg.norm(w, axis=1)
            return {"x": X.mean(1), "area": A / 2 * self.scale**2, "value": V, "normal": w / np.maximum(A[:, None], 1e-300), **more(np.concatenate([g["values"][g["tris"]].mean(1) for g in q]))}
        raise SimError(f"没有找到面 {faces} 上的 {f}。现有的面：{'、'.join(self.faces())}")

    def per(self, p=None):
        """二维乘上它得到每米厚度的量，轴对称得到整圈。"""
        if self.dim == "3d":
            return 1.0
        return 2 * math.pi / self.info.get("wedge", math.radians(5)) if self.dim == "axi" else 1 / float(np.ptp((p or self.foam[0]).M["points"][:, 2]))

    def area(self, faces):
        return float(self.on(self._any(faces), faces)["area"].sum())

    def _any(self, faces):
        for p in self.parts:
            if p.pick(faces):
                return next(iter(p.F))
        raise SimError(f"没有面 {faces}。现有：{'、'.join(self.faces())}")

    def mean(self, f, faces=None, time=None, part=None):
        """面平均；不给面时是体积平均。"""
        if faces is None:
            return self.stats(f, time, part)["mean"]
        q = self.on(f, faces, time)
        return float((q["value"] * q["area"]).sum() / q["area"].sum())

    def integral(self, f, faces, time=None):
        q = self.on(f, faces, time)
        return float((q["value"] * q["area"]).sum())

    def stats(self, f, time=None, part=None):
        """整个部件（或全部部件）里的最大、最小、平均和位置。"""
        a, c, ps = self._parts(f, part)
        i = self._t(time)
        best = {"max": -math.inf, "min": math.inf}
        sv = sw = 0.0
        for p in ps:
            k = self.key(p, i)
            if p.kind == "structure":
                v, X = self.scalar(p.nodal(a, k), c), p.P
                if part and part in p.bodies:
                    m = np.unique(np.concatenate([q for b, q in p.cells if b == part]))
                    v, X = v[m], X[m]
                w = np.ones(len(v))
            else:
                x, b = p.get(a, k)
                fc, Sf, cc, V = p.geo(k)
                ni = len(p.M["neighbour"])
                keep = np.concatenate([np.arange(q["start"], q["start"] + q["n"]) for n, q in p.patches.items() if p.F[a].where == "v" or p.wet(a, n)] or [np.zeros(0, int)])
                v = np.r_[self.scalar(x, c) if x is not None else np.zeros(0), self.scalar(b, c)[keep - ni]]
                X = np.r_[cc if x is not None else np.zeros((0, 3)), fc[keep]]
                w = np.r_[V, np.zeros(len(keep))] if x is not None else np.linalg.norm(Sf[keep], axis=1)
            ok = np.isfinite(v)
            if not ok.any():
                continue
            v, X, w = v[ok], X[ok], w[ok]
            for n, j in (("max", v.argmax()), ("min", v.argmin())):
                if (v[j] > best["max"]) if n == "max" else (v[j] < best["min"]):
                    best[n] = float(v[j])
                    best[n + "_at"] = self.at(X[j])
                    best[n + "_part"] = p.name if p.kind != "structure" else next((b for b, q in p.cells if (np.linalg.norm(p.P[np.unique(q)] - X[j], axis=1) < 1e-12).any()), p.name)
            sv, sw = sv + float((v * w).sum()), sw + float(w.sum())
        best["mean"] = sv / sw if sw else float("nan")
        return best

    def at(self, x):
        """米 -> 几何单位的坐标，去掉没有意义的尾数。"""
        L = float(np.ptp(np.array(self.info["bbox"]), axis=0).max())
        return [float(f"{v:.5g}") + 0.0 if abs(v) > 1e-6 * L else 0.0 for v in (np.asarray(x) / self.scale)[: 3 if self.dim == "3d" else 2].tolist()]

    def max(self, f, faces=None, time=None, part=None):
        return float(np.nanmax(self.on(f, faces, time)["value"])) if faces else self.stats(f, time, part)["max"]

    def min(self, f, faces=None, time=None, part=None):
        return float(np.nanmin(self.on(f, faces, time)["value"])) if faces else self.stats(f, time, part)["min"]

    # ---- 流量、力、热量
    def flow(self, faces, time=None):
        """质量流量 kg/s，流进计算域为正。二维是每米厚度，轴对称是整圈。"""
        t = self.times[self._t(time)]
        for p in self.foam:
            n = p.pick(faces)
            if n and p.kind == "fluid":
                q = p.through(n, t)
                if q is None:
                    raise SimError("这个算例里没有密度，只能算体积流量：r.volume_flow(…)")
                return -float(q.sum()) * self.per(p)
        raise SimError(f"流体域上没有面 {faces}")

    def volume_flow(self, faces, time=None):
        """体积流量 m³/s，流进为正。"""
        t = self.times[self._t(time)]
        for p in self.foam:
            n = p.pick(faces)
            if n and p.kind == "fluid":
                q = p.through(n, t, "volume")
                if q is None:
                    raise SimError("结果里没有速度，算不了流量")
                return -float(q.sum()) * self.per(p)
        raise SimError(f"流体域上没有面 {faces}")

    def bulk(self, f, faces, time=None):
        """按质量流量加权的平均（出口混合温度这类）。"""
        a, c = self._split(f)
        t = self.times[self._t(time)]
        for p in self.foam:
            n = p.pick(faces)
            if n and p.kind == "fluid":
                m = p.through(n, t)
                m = np.abs(m if m is not None else p.through(n, t, "volume"))
                v = self.scalar(p.on(a, n, t)[2], c)
                return float((m * v).sum() / max(m.sum(), 1e-300))
        raise SimError(f"流体域上没有面 {faces}")

    def _own(self, what, fun):
        if self.physics == "openfoam":
            raise SimError(f"自由算例的{what}要用函数对象 {fun} 边算边取（写在 system/controlDict 的 functions 里，写法见 read_guide 的 functions），算完在监测曲线里：r.monitors()")

    def force(self, faces, time=None, center=None):
        """流体作用在这些壁面上的力（N）和力矩（N·m，对 center，几何单位）：{pressure, viscous, total, moment}。"""
        self._own("受力", "forces")
        t = self.times[self._t(time)]
        for p in self.foam:
            n = [x for x in p.pick(faces)]
            if n and p.kind == "fluid":
                x, s, v = p.on("p", n, t)
                fp = v[:, None] * s
                fv = p.on("tau", n, t)[2] * np.linalg.norm(s, axis=1)[:, None] if "tau" in p.available() else 0 * fp
                k = self.per(p)
                r = x - np.asarray(center if center is not None else [0, 0, 0], float) * self.scale
                return {"pressure": (fp.sum(0) * k).tolist(), "viscous": (fv.sum(0) * k).tolist(), "total": ((fp + fv).sum(0) * k).tolist(), "moment": (np.cross(r, fp + fv).sum(0) * k).tolist()}
        raise SimError(f"流体域上没有面 {faces}")

    def heat(self, faces, time=None, part=None):
        """通过这些面进入部件的热量（W）。壁面用热流积分，进出口用流体带进来的焓（以参考温度为零点）。"""
        self._own("壁面热量", "wallHeatFlux")
        t = self.times[self._t(time)]
        for p in [self.part(part)] if part else self.foam:
            n = p.pick(faces)
            if not n:
                continue
            q = 0.0
            for m in n:
                ty = (self.spec["boundaries"].get(m) or {}).get("type")
                if p.kind == "fluid" and ty in ("inlet", "outlet", "opening", "freestream"):
                    T = p.on("T", [m], t)[2] + 273.15 - self.spec["reference"]["temperature"]
                    q -= float((p.flux([m], t) * T).sum()) * p.mat["cp"]
                elif p.has("wallHeatFlux"):
                    _, s, v = p.on("q", [m], t)
                    q += float((v * np.linalg.norm(s, axis=1)).sum())
            return q * self.per(p)
        raise SimError(f"没有面 {faces}")

    # ---- 曲线和报表（plots.py）
    def xy(self, f, at, x=None, time=None, part=None, center=None, axis=None, bins=None):
        """f 沿线、沿面的分布，返回 {"x", "y", …}，可以直接交给 chart。at：面名、{"line": [a, b]}、{"arc": {…}}、{"slice": {"axis": "x", "at": 50}}；
        x：x y z、s（沿线长度）、r、angle、方向矢量或另一个量；bins=40 把散点分段取平均。"""
        from . import plots
        return plots.xy(self, f, at, x, time, part, center, axis, bins)

    def along(self, f, axis="x", n=40, weight="area", time=None, part=None):
        """垂直于 axis 切 n 个截面，每个截面取平均（weight 写 "mass" 是按质量流量加权）。"""
        from . import plots
        return plots.along(self, f, axis, n, weight, time, part)

    def histogram(self, f, at=None, bins=30, time=None, part=None):
        """f 的分布：每一段占体积（或面积）的百分比。"""
        from . import plots
        return plots.histogram(self, f, at, bins, time, part)

    def report(self, f, at=None, time=None, part=None):
        """积分报表：面积、面积平均、质量流量平均、最小、最大、标准差、积分、流量、均匀性；不写 at 时是每个部件的体积积分。print 出来是表，取数用 rep["outlet"]["mean"]。"""
        from . import plots
        return plots.report(self, f, at, time, part)

    def timeline(self, f, at=None, kind="mean", part=None):
        """用保存的各帧算 f 随时间的变化。at 是点、面、切面或 None（整个体积），kind 是 report 里的量（mean、max、integral…）。"""
        from . import plots
        return plots.timeline(self, f, at, kind, part)

    def spectrum(self, name, start=None, kind="amplitude"):
        """监测曲线的频谱，peaks 里是主要频率。start 之前的数据不用（默认去掉前三分之一）；kind 写 "psd" 是功率谱密度。也可以直接给 (t, v)。"""
        from . import plots
        return plots.spectrum(*(self.history(name) if isinstance(name, str) else name), start, kind)

    def projected(self, faces, axis="x"):
        """沿 axis 看过去的投影面积（m²），前后重叠的只算一次。"""
        from . import figures, plots
        return figures.silhouette(self, [faces] if isinstance(faces, str) else list(faces), plots.vec(axis))

    # ---- 颗粒
    def clouds(self) -> dict:
        """颗粒群：{名字: {"count": 个数, "fields": {量: {label, unit}}}}。"""
        if self.physics != "openfoam":
            return {}
        from . import free
        return free.clouds(self)

    def particles(self, name, time=None, fields=("d", "U")):
        """一群颗粒在某个时刻的位置（几何单位）和量：{"x": (n, 3), "d": ..., "U.x": ...}。"""
        from . import free
        return free.particles(self, name, self._t(time), fields)

    # ---- 监测曲线
    def monitors(self) -> dict:
        return (read_json(self.dir / "计算" / "history.json") or {}).get("monitors") or {}

    def histories(self) -> list:
        """有哪些监测曲线。"""
        return sorted(self.monitors())

    def history(self, name):
        h = self.monitors()
        if name not in h:
            raise SimError(f"没有监测量 {name}。现有：{'、'.join(h)}")
        a = np.array(h[name], float)
        return a[:, 0], a[:, 1]


def short(p: Path) -> str:
    return re.sub(r"[^\w.-]+", "_", p.name)
