"""叶片通道网格的公共部分，TurboGrid 和 AutoGrid5 都用：

  Row     一排叶片的原始数据（几何/blades.json），写成两个软件各自要的文件
  build   把软件划出来的各块网格拼成一张 OpenFOAM 的网格，按位置认出每个边界
  画面     叶片和流道、分块线、流面、叶片间网格、整个通道

长度：交给两个软件的文件都用米，读回来以后换回几何单位。转轴是 Z 轴。
"""
from __future__ import annotations

import math
import sys
from pathlib import Path

import numpy as np
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components
from scipy.spatial import cKDTree

from .. import config
from ..config import SimError, max_cells, read_json
from ..foam import runtime
from ..geometry import blades as B
from . import outside, trace

UNITS = (1.0, 1e-3, 1e-2, 1e-6, 0.0254, 0.3048, 1e3)                  # 网格文件的长度单位可能不是米，按大小认
OPP = {8: (1, 0, 4, 5, 2, 3), 6: (1, 0, -1, -1, -1)}                  # 每种单元里一个面对着哪个面（topology.FACES 的次序）


# ---------------------------------------------------------------- 一排叶片
class Row:
    def __init__(self, case, info, body):
        d = (read_json(Path(case) / "几何" / "blades.json") or {}).get(body)
        if not d:
            raise SimError(why(None))
        self.info, self.k, self.count, self.names, self.rpm = info, info["scale"], d["count"], d["names"], d.get("rpm")
        self.b = B.Blades(d["hub"], d["shroud"], [q["points"] for q in d["sections"]], d["count"], d["tip"], d["root"], d["label"])
        self.b.cuts = d.get("cuts") or {}                             # 轮毂、机匣上从哪里往外是不转的，单独一个边界
        self.ch, self.tip, self.root, self.pitch = self.b.ch, d["tip"], d["root"], 2 * math.pi / d["count"]
        self.skin = self.b._skin()

    def of(self, k) -> list:
        """轮毂（机匣）是哪几个边界：轮子上的，和外面不转的。"""
        return [self.names[x] for x in (k, f"{k}_in", f"{k}_out") if x in self.names]

    @property
    def edges(self):
        """前缘、尾缘是圆的还是削平的（两个尖角）：{"le": 1 或 2, "te": 1 或 2}。"""
        m = self.loops()[0][1]
        return {k: max(sum(1 for v in m.values() if v[:2] == k), 1) for k in ("le", "te")}

    def loops(self):
        """每个截面一圈点，从轮毂到机匣（两头各往外多伸一点）：[(点 (n, 3)，{第几个点: le1、le2、te1、te2})]。"""
        out = []
        for j in range(self.skin[0][0].shape[1]):
            P, sharp, le = [], [], None
            for G, _, at in self.skin:
                sharp.append(len(P))
                if at is not None:
                    le = len(P) + at
                P += G[:-1, j].tolist()
            P = np.array(P)
            t = self.ch.find(np.c_[P[:, 2], np.hypot(P[:, 0], P[:, 1])])[0]
            u = (t - t.min()) / np.ptp(t)
            front, back = [i for i in sharp if u[i] < 0.25], [i for i in sharp if u[i] > 0.75]
            front, back = front[:2] or [le if le is not None else int(u.argmin())], back[:2] or [int(u.argmax())]
            out.append((P, {**{i: f"le{k + 1}" for k, i in enumerate(front)}, **{i: f"te{k + 1}" for k, i in enumerate(back)}}))
        return out

    def sides(self):
        """每个截面分成两条从前缘到尾缘的线：[(一侧, 另一侧)]。前缘、尾缘是平的时取平面的中点。"""
        out = []
        for P, m in self.loops():
            n = len(P)
            ends = []
            for k in ("le", "te"):
                i = sorted(i for i, v in m.items() if v[:2] == k)
                ends.append((i[0], i[-1]) if len(i) < 2 or i[1] - i[0] <= n / 2 else (i[1], i[0]))
            (a0, a1), (b0, b1) = ends                                 # 顺着点的次序：a0→a1 是前缘的平面，b0→b1 是尾缘的平面
            run = lambda a, b: P[np.arange(a, b + 1 if b >= a else b + n + 1) % n]
            le, te = (P[a0] + P[a1]) / 2, (P[b0] + P[b1]) / 2
            put = lambda c: np.r_[[le] if a0 != a1 else np.zeros((0, 3)), c, [te] if b0 != b1 else np.zeros((0, 3))]
            out.append((put(run(a1, b0)), put(run(b1, a0)[::-1])))
        return out

    def middle(self, t):
        """叶中截面上中弧线的 θ，叶片前后按两头的值延长。"""
        if not hasattr(self, "_mid"):
            L = self.sides()
            zr, th = zip(*(B.polar(P) for P in L[len(L) // 2]))
            t0, u = [self.ch.find(q)[0] for q in zr], np.linspace(0, 1, 60)
            th = [th[0], th[1] - 2 * math.pi * round((th[1].mean() - th[0].mean()) / (2 * math.pi))]
            f = lambda v: np.mean([np.interp(u, np.linspace(0, 1, len(x)), x) for x in v], 0)
            self._mid = f(t0), f(th)
        x, y = self._mid
        o = np.argsort(x)
        return np.interp(t, x[o], y[o])

    # ---- 写给两个软件的文件
    def unit(self):
        """文件里用什么单位：数字不要太大也不要太小。返回 (名字, 1 个几何单位是多少)。"""
        big = float(max(np.abs(self.ch.shroud.p).max(), np.abs(self.ch.hub.p).max())) * self.k
        u, x = ("mm", 1e3) if big < 0.1 else ("cm", 1e2) if big < 10 else ("m", 1.0)
        return u, x * self.k

    def curves(self, work: Path) -> str:
        """TurboGrid 用的三个 .curve 文件：hub、shroud 每行一个点，从进口到出口；profile 是各个截面一圈的点，前缘、尾缘的点在第四列标出来。返回长度单位。"""
        u, k = self.unit()
        t = np.linspace(0, 1, 201)
        for n, q in (("hub", self.ch.hub(t)), ("shroud", self.ch.shroud(t))):
            (work / f"{n}.curve").write_text("".join(f"{r:.9g} 0 {z:.9g}\n" for z, r in q * k), encoding="ascii", newline="\n")
        out = []
        for i, (P, m) in enumerate(self.loops()):
            out.append(f"# Profile {i + 1}\n" + "".join("%.9g %.9g %.9g%s\n" % (*p, f" {m[j]}" if j in m else "") for j, p in enumerate((P * k).tolist())))
        (work / "profile.curve").write_text("\n".join(out), encoding="ascii", newline="\n")
        return u

    def geomturbo(self, path: Path):
        """AutoGrid5 用的 .geomTurbo 文件，单位米。"""
        t = np.linspace(0, 1, 201)
        curve = lambda n, q: f"""  NI_BEGIN basic_curve
    NAME {n}
    DISCRETISATION 10
    DATA_REDUCTION 0
    NI_BEGIN zrcurve
      ZR
      {len(q)}
""" + "".join(f"      {z:.10g} {r:.10g}\n" for z, r in q) + "    NI_END zrcurve\n  NI_END basic_curve\n"
        chan = lambda n: f"""  NI_BEGIN channel_curve {n}
    NAME {n}
    VERTEX CURVE_P {n} 0
    VERTEX CURVE_P {n} 1
  NI_END channel_curve {n}
"""
        gap = lambda n, g: f"""      NI_BEGIN {n}
        WIDTH_AT_LEADING_EDGE {g[0] * self.k:.10g}
        WIDTH_AT_TRAILING_EDGE {g[1] * self.k:.10g}
      NI_END {n}
""" if max(g) > 0 else ""
        side = lambda n, L: f"        {n}\n        SECTIONAL\n        {len(L)}\n" + "".join(f"        # section {i + 1}\n        XYZ\n        {len(P)}\n" + "".join("        %.10g %.10g %.10g\n" % tuple(p) for p in (P * self.k).tolist()) for i, P in enumerate(L))
        S = self.sides()
        a, b = [q[0] for q in S], [q[1] for q in S]
        path.write_text(f"""GEOMETRY TURBO
VERSION 5.3
UNITS Meters
UNITS-FACTOR 1
NI_BEGIN CHANNEL
{curve("hub", self.ch.hub(t) * self.k)}{curve("shroud", self.ch.shroud(t) * self.k)}{chan("hub")}{chan("shroud")}  NI_BEGIN channel_curve nozzle
    NAME nozzle
  NI_END channel_curve nozzle
NI_END CHANNEL
NI_BEGIN nirow
  NAME row 1
  TYPE normal
  PERIODICITY {self.count}
  GEOMETRY_PERIODICITY_NUMBER 1
  ROTATION_SPEED {self.rpm or 0:g}
  NI_BEGIN NINonAxiSurfaces hub
    NAME non axisymmetric hub
    REPETITION 0
  NI_END NINonAxiSurfaces hub
  NI_BEGIN NINonAxiSurfaces shroud
    NAME non axisymmetric shroud
    REPETITION 0
  NI_END NINonAxiSurfaces shroud
  NI_BEGIN NINonAxiSurfaces tip_gap
    NAME non axisymmetric tip gap
    REPETITION 0
  NI_END NINonAxiSurfaces tip_gap
  NI_BEGIN NIBlade
    NAME Main Blade
{gap("NITipGap", self.tip)}{gap("NIHubGap", self.root)}    NI_BEGIN nibladegeometry
      TYPE GEOMTURBO
      GEOMETRY_MODIFIED 0
      GEOMETRY TURBO VERSION 5
      blade_expansion_factor_hub 0.02
      blade_expansion_factor_shroud 0.02
      intersection_npts 10
      intersection_control 1
      data_reduction 0
      data_reduction_spacing_tolerance 1e-06
      data_reduction_angle_tolerance 90
      control_points_distribution 0 9 77 9 50 0.00622408226922942 0.119480980447523
      units 1
      number_of_blades {self.count}
{side("suction", a)}{side("pressure", b)}    NI_END nibladegeometry
    SOLID_BODY_CONFIGURATION 0
  NI_END NIBlade
NI_END nirow
NI_END GEOMTURBO
NI_BEGIN GEOMETRY
NI_END GEOMETRY
""", encoding="ascii", newline="\n")


def why(info, body=None, case=None) -> str:
    """这个部件不能用叶轮机械的软件划的原因；能划时返回空的。"""
    d = (info or {}).get("blades") or {}
    if not d.get(body) if body else not d:
        return "TurboGrid 和 AutoGrid5 只划叶轮机械的叶片通道。几何要用 blade_row(...) 建，或者导入 .geomTurbo、BladeGen 的 .inf"
    q = d[body] if body else next(iter(d.values()))
    return "只有一个叶片时一个通道就是整圈，这两个软件划不了" if q["count"] < 2 else ""


def density(info, spec, body, row: Row, layers, table):
    """网格有多密：(目标节点数, 叶片第一层的厚度（米）或 None, 用户写了的增长率或 None)。table: 三档精细程度各多少个节点。"""
    m = spec.get("mesh") or {}
    own = (m.get("bodies") or {}).get(body["name"], {})
    size, first, ratio = own.get("size") or m.get("size"), None, None
    if layers:
        g = next((g for g in layers["groups"] if row.names["blade"] in g["faces"]), None)
        first = g["first"] * row.k if g else None
        ratio = float(m["layers"]["ratio"]) if isinstance(m.get("layers"), dict) and m["layers"].get("ratio") else None
    want = table[own.get("quality") or m.get("quality", "medium")]
    if size:                                                          # 按边长折算：流道里面的，加上贴着壁面的几层
        area = {f["name"]: f["area"] for f in info["faces"] if body["name"] in f["bodies"]}
        want = body["volume"] / float(size) ** 3 + sum(g["n"] * area.get(n, 0) for g in (layers or {}).get("groups", []) for n in g["faces"]) / float(size) ** 2
    return float(np.clip(want, 2e4, 0.8 * max_cells())), first, ratio


def length(info, metres) -> str:
    """给人看的长度，用几何的单位。"""
    return f"{metres / info['scale']:.3g} {info['unit']}"


class Show(outside.Show):
    """TurboGrid、AutoGrid5 的一步步画面。软件干活的时候界面显示它自己的窗口；网格读回来以后，再把分块、流面这些中间步骤的画面补上。"""

    def __call__(self, w):
        if w[0] == "SKIP":                                            # 可有可无的设置，这个版本没有
            return self.say(f"{self.name}：这个版本的 {self.soft} 没有 {w[1]} 这个设置，跳过")
        super().__call__(w)

    def finish(self, case, info, spec, parts, row: Row, region, mesher, late: dict, cmd, file, more=None) -> dict:
        """parts: 网格文件里的各块。late: {界面上的步骤: 画面(图, 网格)}。cmd: 导出用的命令。more: 最后一步要多写的数字。返回写进 info.json 的内容。"""
        from . import plan as P_
        name, rec = self.name, self.rec
        M = build(parts, row, self.soft)
        facts = check(M, row, info, self.soft, self.say, name)
        pic = lambda f: (lambda p: f(p, case, M, row, name))
        rec.stage(self.rows[self.now][0], pic(between), dict(trace.kinds(M)))
        for k, f in late.items():
            rec.later(k, pic(f))
        rec.stage(WAY[mesher] + "-back", lambda p: whole(p, M, row), {**facts, **(more or {})}, cmd=cmd, files=[f"网格/{self.work.name}/{file}"])
        n = P_.adopt(case, info, spec, name, M, region)
        rec.wait()
        return {"cells": n, "mesher": mesher, "kind": "structured", "size": float((M["volume"].sum() / n) ** (1 / 3)), "finest": None, "layers": None}


WAY = {"turbogrid": "tg", "numeca": "ag"}


# ---------------------------------------------------------------- 读网格文件
def read_cgns(path: Path, job=None) -> list:
    """CGNS 文件里的各块：[{"grid": (ni, nj, nk, 3)} 或 {"points", "hex", "wedge", …}]。用 VTK 自带的 CGNS 库读，放在单独的进程里。"""
    out = path.with_suffix(".npz")
    out.unlink(missing_ok=True)
    here = Path(config.ascii_path(path.parent))
    code, tail = runtime.stream([sys.executable, "-X", "utf8", "-m", "sim.mesh.passage", str(here / path.name), str(here / out.name)], path.parent, runtime.python_env(), path.with_suffix(".read.log"), job=job)
    if not out.is_file():
        raise SimError(f"读不了 {path.name}：{tail.strip().splitlines()[-1][:300] if tail.strip() else f'退出码 {code}'}")
    d = config.npz(out)
    r = []
    for i in range(int(d["n"])):
        r.append({"name": str(d[f"name_{i}"]), **({"grid": d[f"grid_{i}"]} if f"grid_{i}" in d.files else {"points": d[f"points_{i}"], **{k: d[f"{k}_{i}"] for k in ("hex", "wedge", "pyramid", "tet") if f"{k}_{i}" in d.files}})})
    d.close()
    out.unlink(missing_ok=True)
    return r


def _cgns(src, out):
    from vtkmodules.util.numpy_support import vtk_to_numpy as arr
    from vtkmodules.vtkIOCGNSReader import vtkCGNSReader
    r = vtkCGNSReader()
    r.SetFileName(src)
    r.UpdateInformation()
    r.EnableAllBases()
    r.DisableAllPointArrays()
    r.DisableAllCellArrays()
    r.SetDoublePrecisionMesh(1)
    r.Update()
    got, seen = {}, []

    def walk(o, name=""):
        if o is None:
            return
        if o.IsA("vtkStructuredGrid"):
            n = [0, 0, 0]
            o.GetDimensions(n)
            if min(n) > 1:
                X = arr(o.GetPoints().GetData()).reshape(n[2], n[1], n[0], 3).transpose(2, 1, 0, 3)
                got[f"grid_{len(seen)}"] = X.astype(float)
                got[f"name_{len(seen)}"] = name
                seen.append(name)
        elif o.IsA("vtkUnstructuredGrid"):
            c = o.GetCells()
            off, lab, ty = arr(c.GetOffsetsArray()), arr(c.GetConnectivityArray()), arr(o.GetCellTypesArray()) if hasattr(o, "GetCellTypesArray") else arr(o.GetCellTypes())
            have = {}
            for t, k, n in ((12, "hex", 8), (13, "wedge", 6), (14, "pyramid", 5), (10, "tet", 4)):
                i = np.flatnonzero(ty == t)
                if len(i):
                    have[k] = lab[off[i][:, None] + np.arange(n)].astype(np.int64)
            if have:                                                  # 只有面的那几块是边界，不用
                got.update({f"{k}_{len(seen)}": v for k, v in have.items()})
                got[f"points_{len(seen)}"] = arr(o.GetPoints().GetData()).astype(float)
                got[f"name_{len(seen)}"] = name
                seen.append(name)
        elif o.IsA("vtkMultiBlockDataSet"):
            for i in range(o.GetNumberOfBlocks()):
                m = o.GetMetaData(i) if o.HasMetaData(i) else None
                walk(o.GetBlock(i), (m.Get(o.NAME()) if m and m.Has(o.NAME()) else "") or name)
        elif o.IsA("vtkPartitionedDataSetCollection"):
            for i in range(o.GetNumberOfPartitionedDataSets()):
                m = o.GetMetaData(i) if o.HasMetaData(i) else None
                walk(o.GetPartitionedDataSet(i), (m.Get(o.NAME()) if m and m.Has(o.NAME()) else "") or name)
        elif o.IsA("vtkPartitionedDataSet"):
            for i in range(o.GetNumberOfPartitions()):
                walk(o.GetPartition(i), name)
    walk(r.GetOutputDataObject(0))
    if not seen:
        raise SystemExit("文件里没有体网格")
    np.savez(out, n=len(seen), **got)


def read_plot3d(path: Path, bcs: Path | None = None) -> list:
    """PLOT3D 文本格式（多块、三维、没有 iblank）：先是块数，再是各块的 ni nj nk，然后每块依次是所有 x、y、z。"""
    t = np.array(path.read_text(encoding="ascii", errors="replace").split(), float)
    n = int(t[0])
    size = t[1:1 + 3 * n].astype(int).reshape(n, 3)
    if len(t) < 1 + 3 * n + 3 * int(size.prod(1).sum()):
        raise SimError(f"{path.name} 不完整：应该有 {int(size.prod(1).sum())} 个点")
    names = [q["name"] for q in read_bcs(bcs)] if bcs and bcs.is_file() else []
    at, out = 1 + 3 * n, []
    for i, (a, b, c) in enumerate(size):
        m = a * b * c
        X = t[at:at + 3 * m].reshape(3, c, b, a).transpose(3, 2, 1, 0)
        at += 3 * m
        out.append({"name": names[i] if len(names) == n else f"block {i + 1}", "grid": X})
    return out


def thin(parts, k):
    """结构化的各块每个方向隔 k 个点取一个。有的块点数不合适（取完以后边对不上）时返回 None。"""
    if any((n - 1) % k for q in parts for n in q["grid"].shape[:3]):
        return None
    return [{**q, "grid": q["grid"][::k, ::k, ::k]} for q in parts]


def read_bcs(path: Path) -> list:
    """NUMECA 的 .bcs 文件：每块的名字、大小、六个面上的边界 [(名字, 类型)]。只用来核对和显示。"""
    L = [x.strip() for x in path.read_text(encoding="latin-1").splitlines() if x.strip()]
    out, i = [], 1
    for _ in range(int(L[0].split()[1])):
        q = {"name": L[i].split()[0], "size": [int(x) for x in L[i + 1].split()[:3]], "faces": []}
        i += 3                                                        # 名字、大小、旋转周期
        for _ in range(6):
            n = int(L[i].split()[0])
            q["faces"].append([(x.split()[0], x.split()[1]) for x in L[i + 1:i + 1 + n]])
            i += 1 + n
        out.append(q)
    return out


# ---------------------------------------------------------------- 拼成一张网格
def _parts(parts):
    """各块 -> (点, [(单元种类, 连接表, 第几块)])。结构化的块变成六面体。"""
    X, C, at = [], [], 0
    for k, q in enumerate(parts):
        if "grid" in q:
            g = q["grid"]
            a, b, c = g.shape[:3]
            i, j, l = np.meshgrid(np.arange(a - 1), np.arange(b - 1), np.arange(c - 1), indexing="ij")
            f = lambda x, y, z: (x * b + y) * c + z
            C.append((8, np.stack([f(i, j, l), f(i + 1, j, l), f(i + 1, j + 1, l), f(i, j + 1, l), f(i, j, l + 1), f(i + 1, j, l + 1), f(i + 1, j + 1, l + 1), f(i, j + 1, l + 1)], -1).reshape(-1, 8) + at, k))
            p = g.reshape(-1, 3)
        else:
            p = q["points"]
            C += [(n, q[t] + at, k) for t, n in (("hex", 8), ("wedge", 6), ("pyramid", 5), ("tet", 4)) if t in q and len(q[t])]
        X.append(p)
        at += len(p)
    return np.concatenate(X), C


def _volume(X, n, c):
    """每个单元的体积（把每个面分成从面心出发的三角形）。"""
    from .topology import FACES
    v, o = np.zeros(len(c)), X[c].mean(1)
    for f in FACES[n]:
        q = X[c[:, [i for i in f if i >= 0]]] - o[:, None]
        m = q.mean(1)
        for i in range(q.shape[1]):
            v += np.einsum("ij,ij->i", np.cross(q[:, i], q[:, (i + 1) % q.shape[1]]), m)
    return v / 6


def build(parts, row: Row, soft: str) -> dict:
    """各块网格 -> {points（几何单位）, off, lab, owner, neighbour, patches, volume, stack}。soft: 软件的名字，写在出错信息里。
    边界不看软件起的名字，按位置认：在进口线上的是进口，贴着轮毂线的是轮毂……转一个叶片间距能对上的一对是周期面，剩下的是叶片。"""
    from .topology import FACES
    X, C = _parts(parts)
    if not C:
        raise SimError(f"{soft} 的网格文件里没有单元")
    used = np.unique(np.concatenate([c.ravel() for _, c, _ in C]))
    r = float(np.hypot(X[used, 0], X[used, 1]).max()) / float(row.ch.shroud(np.linspace(0, 1, 401))[:, 1].max() * row.k)
    f = next((u for u in UNITS if abs(r * u - 1) < 0.03), None)       # 文件里的 1 是多少米
    if f is None:
        raise SimError(f"{soft} 划出来的网格大小和几何对不上（最大半径是几何的 {r:.3g} 倍）")
    X = X * (f / row.k)
    big = float(np.abs(X[used]).max())
    # 各块接在一起的地方点是重复的，合成一个
    tol = 3e-7 * big
    rim = _rims(parts, X, C)
    pairs = cKDTree(X[rim]).query_pairs(tol, output_type="ndarray") if len(rim) else np.zeros((0, 2), int)
    new = np.arange(len(X))
    if len(pairs):
        n, lab = connected_components(coo_matrix((np.ones(len(pairs)), (pairs[:, 0], pairs[:, 1])), (len(rim), len(rim))), directed=False)
        first = np.full(n, -1)
        first[lab[::-1]] = rim[::-1]
        new[rim] = first[lab]
    u, inv = np.unique(new[used], return_inverse=True)
    at = np.full(len(X), -1)
    at[used] = inv.ravel()
    X = X[u]
    C = [(n, at[c], k) for n, c, k in C]
    vol = []
    for i, (n, c, k) in enumerate(C):                                 # 左手系的块翻过来，体积都要是正的
        v = _volume(X, n, c)
        if v.sum() < 0:
            c = c[:, {8: [4, 5, 6, 7, 0, 1, 2, 3], 6: [3, 4, 5, 0, 1, 2], 5: [0, 3, 2, 1, 4], 4: [0, 2, 1, 3]}[n]]
            C[i], v = (n, c, k), -v
        vol.append(v)
    # 每个单元的面，配对
    F, own, opp, base, at = [], [], [], 0, 0
    for n, c, _ in C:
        pad, m = np.c_[c, np.full(len(c), -1)], len(FACES[n])
        for j, q in enumerate(FACES[n]):
            F.append(pad[:, [i if i >= 0 else n for i in q]])
            own.append(np.arange(at, at + len(c)))
            o = OPP.get(n, (-1,) * m)[j]
            opp.append(np.full(len(c), -1) if o < 0 else base + o * len(c) + np.arange(len(c)))
        base += m * len(c)
        at += len(c)
    F, own, opp, vol = np.concatenate(F), np.concatenate(own), np.concatenate(opp), np.concatenate(vol)
    F, size = _tidy(F)
    K = np.sort(F, axis=1)
    order = np.lexsort((np.arange(len(K)), K[:, 3], K[:, 2], K[:, 1], K[:, 0]))
    order = order[size[order] > 2]                                    # 收成一条线、一个点的面不要
    k = K[order]
    same = np.flatnonzero((k[1:] == k[:-1]).all(1))
    if (np.diff(same) == 1).any():
        raise SimError(f"{soft} 的网格里有三个单元共用同一个面")
    a, b = order[same], order[same + 1]
    mate = np.full(len(F), -1)
    mate[a], mate[b] = b, a
    lo = np.where(own[a] < own[b], a, b)
    hi = mate[lo]
    lo = lo[np.lexsort((own[hi], own[lo]))]
    out = np.setdiff1d(order, np.r_[a, b], assume_unique=True)
    label, cap = _name(X, F, size, own, mate, out, row, soft)
    hub, names = out[label == 2], [row.names[k] for k in ("inlet", "outlet", "hub", "shroud", "blade", "per1", "per2")]
    for i, k in ((2, "hub"), (3, "shroud")):                          # 轮子以外不转的那一段另算一个边界
        q = np.flatnonzero(label == i)
        c = np.where(F[out[q]] >= 0, 1.0, 0.0)[..., None]
        c = (X[F[out[q]]] * c).sum(1) / c.sum(1)
        part = row.b.part(k, row.ch.find(np.c_[c[:, 2], np.hypot(c[:, 0], c[:, 1])])[0]) if len(row.of(k)) > 1 else np.array([])
        for x in sorted({*part} - {k}):
            label[q[part == x]] = len(names)
            names.append(row.names[x])
    rim = np.concatenate([(q := out[label == i])[np.argsort(own[q], kind="stable")] for i in range(len(names))])
    order = np.r_[lo, rim]
    n = size[order]
    lab = F[order]
    patches, at = {}, len(lo)
    for i, name in enumerate(names):
        c = int((label == i).sum())
        if name in patches:                                           # 用户把两个面起成了同一个名字
            raise SimError(f"边界名 {name} 重复了")
        patches[name] = {"type": "wall", "start": at, "n": c}
        at += c
    M = {"points": X, "off": np.r_[0, np.cumsum(n)], "lab": lab[lab >= 0], "owner": own[order], "neighbour": own[mate[lo]], "patches": patches, "volume": vol}
    M["stack"] = _stack(F, opp, mate, hub)
    M["tip"] = _stack(F, opp, mate, out[cap]) if cap.any() else []
    return M


def _rims(parts, X, C):
    """可能要和别的块合并的点：结构化的块只有表面上的点；一整块非结构化的网格点本来就没有重复。"""
    if len(parts) == 1 and "grid" not in parts[0]:
        return np.zeros(0, int)
    out, at = [], 0
    for q in parts:
        if "grid" in q:
            n = q["grid"].shape[:3]
            i = np.arange(n[0] * n[1] * n[2]).reshape(n)
            m = np.zeros(n, bool)
            m[[0, -1]] = m[:, [0, -1]] = m[:, :, [0, -1]] = True
            out.append(i[m] + at)
            at += i.size
        else:
            out.append(np.arange(len(q["points"])) + at)
            at += len(q["points"])
    return np.concatenate(out)


def _tidy(F):
    """去掉面里重复的点：四边形有一条边收成一个点时变成三角形。返回 (面, 每个面几个点)。"""
    F = F.copy()
    size = (F >= 0).sum(1)
    for w in (4, 3):
        i = np.flatnonzero(size == w)
        q = F[i, :w]
        dup = q == np.roll(q, -1, 1)
        bad = np.flatnonzero(dup.any(1))
        for r in bad:
            p = [int(v) for v, d in zip(q[r], dup[r]) if not d]
            p = p if len(set(p)) == len(p) and len(p) > 2 else p[:2]
            F[i[r]] = p + [-1] * (4 - len(p))
            size[i[r]] = len(p)
    return F, size


def _geom(X, F, size):
    """面的中心、面积矢量。"""
    P = X[np.where(F >= 0, F, F[:, :1])]
    c = P.sum(1) - (4 - size)[:, None] * P[:, 0]
    c /= size[:, None]
    q = P - c[:, None]
    S = sum(np.cross(q[:, i], q[:, (i + 1) % 4]) for i in range(4)) / 2
    return c, S


def _name(X, F, size, own, mate, out, row: Row, soft):
    """外表面上每个面是哪个边界：0 进口 1 出口 2 轮毂 3 机匣 4 叶片 5 低侧周期面 6 高侧周期面；再返回哪些面是叶尖的端面。"""
    c, S = _geom(X, F[out], size[out])
    area = np.linalg.norm(S, axis=1)
    r, th = np.hypot(c[:, 0], c[:, 1]), np.arctan2(c[:, 1], c[:, 0])
    m = np.c_[S[:, 2], S[:, 0] * np.cos(th) + S[:, 1] * np.sin(th)]    # 面积矢量在子午面上的部分
    t, s = row.ch.find(np.c_[c[:, 2], r])
    unit = lambda v: v / np.linalg.norm(v, axis=1, keepdims=True)
    up = (m * unit(row.ch.shroud(t) - row.ch.hub(t))).sum(1)          # 朝机匣的那一份
    on = (m * unit((1 - s)[:, None] * row.ch.hub.slope(t) + s[:, None] * row.ch.shroud.slope(t))).sum(1)      # 朝下游的那一份
    g, k = _sheets(F, size, own, mate, out)
    sum_ = lambda v: np.bincount(g, v, k)
    tot = sum_(area)
    up, on, mean = sum_(up) / tot, sum_(on) / tot, lambda v: sum_(v * area) / tot
    near = lambda v, x: mean((np.abs(v - x) < 0.02).astype(float)) > 0.9
    of = np.full(k, -1)
    of[(up < -0.6) & near(s, 0)] = 2
    of[(up > 0.6) & near(s, 1)] = 3
    of[(of < 0) & (on < -0.6) & near(t, 0)] = 0
    of[(of < 0) & (on > 0.6) & near(t, 1)] = 1
    cen = np.stack([mean(c[:, i]) for i in range(3)], 1)
    turn = lambda p, a: np.stack([p[..., 0] * math.cos(a) - p[..., 1] * math.sin(a), p[..., 0] * math.sin(a) + p[..., 1] * math.cos(a), p[..., 2]], -1)
    rest, pairs = np.flatnonzero(of < 0), []
    for i in rest:                                                    # 转一个叶片间距能和另一片对上的，是一对周期面
        for j in rest:
            if i != j and abs(tot[i] / tot[j] - 1) < 0.02 and np.linalg.norm(turn(cen[i], row.pitch) - cen[j]) < 0.01 * row.ch.span:
                pairs.append((i, j))
    if row.count == 2:                                                # 只有两个叶片时，往前转、往后转是一回事：看它在叶片的哪一边
        side = mean(np.sign(np.sin(th - row.middle(t))))
        pairs = [(i, j) for i, j in pairs if side[i] < side[j]]
    for i, j in pairs:
        of[i], of[j] = 5, 6
    of[of < 0] = 4
    label = of[g]
    if not pairs:                                                     # 周期面和别的面连在了一起：按每个面转过去以后能不能碰上另一个来认
        q = np.flatnonzero(label == 4)
        tree, w = cKDTree(c[q]), np.sqrt(area[q])
        hit = [tree.query(turn(c[q], a), distance_upper_bound=row.ch.span)[0] < 0.3 * w for a in (row.pitch, -row.pitch)]
        low, high = hit[0] & ~hit[1], hit[1] & ~hit[0]
        if low.sum() < 10 or high.sum() < 10:
            raise SimError(f"{soft} 的网格里没有找到成对的周期面（转 {360 / row.count:g}° 对不上）")
        label[q[low]], label[q[high]] = 5, 6
    skin = np.flatnonzero(of == 4)
    if any(abs(tot[i] / tot[j] - 1) < 0.02 and np.linalg.norm(cen[i] - cen[j]) < 1e-3 * row.ch.span and up[i] * up[j] < -0.3 for i in skin for j in skin if i < j):
        raise SimError(f"{soft} 在叶尖间隙里用了两边对不上的网格，现在还接不了")
    lost = [row.names[q] for i, q in enumerate(("inlet", "outlet", "hub", "shroud", "blade")) if not (label == i).any()]
    if lost:
        raise SimError(f"{soft} 的网格里没有找到边界 {'、'.join(lost)}")
    return label, (label == 4) & (up[g] < -0.6)


def _sheets(F, size, own, mate, out):
    """外表面分成一片一片：从一个面出发，穿过单元的侧面走到旁边的单元，那里同一层的面算同一片。
    这样分不看法向，贴着壁面的单元再薄也不会分错。返回 (每个面是第几片, 一共几片)。"""
    nc = int(own.max()) + 1
    near = np.zeros(nc, bool)
    near[own[out]] = True
    ids = np.flatnonzero(near[own] & (size > 2))
    a, b, h = [], [], []
    for w in (3, 4):
        k = ids[size[ids] == w]
        q = F[k, :w]
        a.append(q.ravel())
        b.append(np.roll(q, -1, 1).ravel())
        h.append(np.repeat(k, w))
    a, b, h = map(np.concatenate, (a, b, h))
    e = np.unique(np.minimum(a, b) * np.int64(F.max() + 1) + np.maximum(a, b), return_inverse=True)[1].ravel()
    ne = int(e.max()) + 1
    key = own[h] * np.int64(ne) + e                                   # 一个单元里，每条边正好夹在两个面中间
    o = np.argsort(key, kind="stable")
    q = key[o]
    i = np.flatnonzero((q[1:] == q[:-1]) & np.r_[True, q[1:-1] != q[:-2]] & np.r_[q[2:] != q[1:-1], True])
    x, y = o[i], o[i + 1]
    side, face, edge = np.r_[h[x], h[y]], np.r_[h[y], h[x]], np.r_[e[x], e[y]]      # 侧面 side 的边 edge 那头是 face
    outer = np.zeros(len(F), bool)
    outer[out] = True
    k = outer[face] & (mate[side] >= 0)
    side, face, edge = side[k], face[k], edge[k]
    key = np.minimum(side, mate[side]) * np.int64(ne) + edge
    o = np.argsort(key, kind="stable")
    i = np.flatnonzero(key[o][1:] == key[o][:-1])
    at = np.full(len(F), -1)
    at[out] = np.arange(len(out))
    n, g = connected_components(coo_matrix((np.ones(len(i)), (at[face[o[i]]], at[face[o[i + 1]]])), (len(out), len(out))), directed=False)
    return g, n


def _stack(F, opp, mate, start) -> list:
    """从轮毂上的面出发一层层往机匣走，返回每一层的面（点号，三角形最后是 -1）。"""
    out, h = [F[start]], start
    for _ in range(2000):
        up = opp[h]
        up = up[up >= 0]
        if not len(up):
            break
        out.append(F[up])
        h = mate[up]
        h = h[h >= 0]
        if not len(h):
            break
    return out


# ---------------------------------------------------------------- 画面
def geometry(p, case, row: Row, body):
    """叶片、轮毂、机匣，加上给软件的一圈圈叶型和相邻的两个叶片。"""
    P, T, F, E = trace.skin(case, row.info, body)
    ids = lambda n: [f["id"] for f in row.info["faces"] if f["name"] in row.of(n)]
    k = np.isin(F, ids("blade"))
    q, t = trace.few(P, T[k])
    p.add("叶片", "solid", q, tri=t)
    q, t = trace.few(P, T[np.isin(F, ids("hub"))])
    p.add("轮毂", "solid", q, tri=t)
    q, t = trace.few(P, T[k])
    for a in (-row.pitch, row.pitch):
        if row.count > 2 or a > 0:
            p.add("相邻的叶片", "ghost", np.c_[q[:, 0] * math.cos(a) - q[:, 1] * math.sin(a), q[:, 0] * math.sin(a) + q[:, 1] * math.cos(a), q[:, 2]], tri=t)
    q, t = trace.few(P, T[np.isin(F, ids("shroud"))])
    p.add("机匣", "ghost", q, tri=t)
    for s in row.b.sections:
        n = np.arange(len(s.P))
        p.add("叶型", "edge", s.P, line=np.c_[n, np.roll(n, -1)])
    mid = float(np.mean([s.th.mean() for s in row.b.sections]))
    for f in (row.ch.hub, row.ch.shroud):
        x = f(np.linspace(0, 1, 120))
        n = np.arange(len(x))
        p.add("轮毂线、机匣线", "edge", B.xyz(x, np.full(len(x), mid)), line=np.c_[n[:-1], n[1:]])
    p.merge()


def layer(p, M, i, name, look="wall"):
    """第 i 层的叶片间网格。"""
    for k in ("stack", "tip"):
        L = M[k]
        if not L:
            continue
        j = i if k == "stack" else i - (len(M["stack"]) - len(L))     # 叶尖间隙里的层从机匣往回数
        if not 0 <= j < len(L):
            continue
        q = L[j]
        p.plane(M["points"], [q[q[:, 3] >= 0], q[q[:, 3] < 0][:, :3]], name if k == "stack" else name + "（叶尖间隙）", look)


def some(M, n=3) -> list:
    """从轮毂到机匣挑几层来看：[(第几层, 叫法)]。"""
    m = len(M["stack"]) - 1
    if n == 3:
        return [(0, "轮毂"), (m // 2, "叶中"), (m, "机匣")]
    return [(round(m * k / (n - 1)), f"第 {round(m * k / (n - 1)) + 1} 层") for k in range(n)]


def ghosts(p, case, row, body, blade="solid"):
    """叶片，加上半透明的流道。"""
    P, T, F, E = trace.skin(case, row.info, body)
    k = np.isin(F, [f["id"] for f in row.info["faces"] if f["name"] == row.names["blade"]])
    q, t = trace.few(P, T[k])
    p.add("叶片", blade, q, tri=t)


def topology(p, case, M, row, body):
    """分块线：从网格里那些不是四条边相交的点出发，顺着网格线一直走，就是块和块的分界。"""
    ghosts(p, case, row, body)
    n = 0
    for i, name in some(M):
        q = M["stack"][i]
        e, odd = skeleton(q[q[:, 3] >= 0])
        n = max(n, odd)
        p.add(f"分块线：{name}", "edge", M["points"], line=e)
    p.facts.append(["不是四条边相交的点", f"每层 {n} 个"])


def skeleton(Q):
    """四边形网格的分块线。返回 (线段, 奇点的个数)。"""
    a, b = Q.ravel(), np.roll(Q, -1, 1).ravel()
    e = np.unique(np.sort(np.c_[a, b], axis=1), axis=0, return_counts=True)
    rim = set(e[0][e[1] == 1].ravel().tolist())                       # 边上的点
    num = np.bincount(Q.ravel())
    side = {}                                                         # 点 -> {一个邻点: 和它在同一个格子里的邻点}
    for q in Q.tolist():
        for i in range(4):
            v, x, y = q[i], q[i - 1], q[(i + 1) % 4]
            w = side.setdefault(v, {})
            w.setdefault(x, []).append(y)
            w.setdefault(y, []).append(x)
    odd = [int(v) for v in np.flatnonzero(num) if (v not in rim and num[v] != 4) or (v in rim and num[v] > 2)]
    done, out = set(), []
    for v in odd:
        for u in side[v]:
            a, b = v, u
            for _ in range(5000):
                if (a, b) in done:
                    break
                done.update(((a, b), (b, a)))
                out.append((a, b))
                w = side[b]
                if b in rim or len(w) != 4:
                    break
                c = next((x for x in w if x != a and x not in w[a]), None)
                if c is None:
                    break
                a, b = b, c
    for x, y in e[0][e[1] == 1].tolist():                             # 外圈也是块的边
        out.append((x, y))
    return np.array(out, int).reshape(-1, 2), sum(1 for v in odd if v not in rim)


def _all(M, row, k):
    """一组边界的全部面。"""
    return np.concatenate([np.arange(q["start"], q["start"] + q["n"]) for q in (M["patches"][n] for n in row.of(k) if n in M["patches"])])


def flows(p, case, M, row, body):
    """流面怎样从轮毂排到机匣：画周期面上的网格。"""
    ghosts(p, case, row, body)
    q = M["patches"][row.names["per1"]]
    p.faces(M, np.arange(q["start"], q["start"] + q["n"]), "流面在周期面上的位置", "wall")
    for k in ("hub", "shroud"):
        p.faces(M, _all(M, row, k), {"hub": "轮毂", "shroud": "机匣"}[k], "ghost")


def middle(p, case, M, row, body):
    """叶中截面那一层的叶片间网格，加粗的是分块线。"""
    ghosts(p, case, row, body)
    i = some(M)[1][0]
    q = M["stack"][i]
    layer(p, M, i, "叶中")
    p.add("分块线", "edge", M["points"], line=skeleton(q[q[:, 3] >= 0])[0])


def between(p, case, M, row, body):
    """叶片到叶片的网格：轮毂、叶中、机匣三层。"""
    ghosts(p, case, row, body)
    for i, name in some(M):
        layer(p, M, i, name)


def whole(p, M, row):
    """整个通道：先看轮毂和叶片上的网格，看整体时再加上其余的面。"""
    for k, name, look in (("hub", "轮毂", "wall"), ("blade", "叶片", "wall"), ("per1", "周期面", "rest"), ("shroud", "机匣", "rest"), ("inlet", "进口", "rest"), ("outlet", "出口", "rest")):
        p.faces(M, _all(M, row, k), name, look)


# ---------------------------------------------------------------- 核对
def check(M, row: Row, info, soft, say, name) -> dict:
    """体积、各个边界的面积和几何对一遍。周期面放在哪里由软件决定，不比。返回给最后一步显示的数字。"""
    from . import fluent
    v = M["volume"]
    whole_ = next(b["volume"] for b in info["bodies"] if b["name"] == name)
    off = float(v.sum() / whole_ - 1)
    if abs(off) > 0.05:
        raise SimError(f"{soft} 划出来的 {name} 体积和几何差 {abs(off) * 100:.0f}%：通道没有划全，或者叶片没有读对")
    if (v <= 0).any():
        say(f"{name}：有 {int((v <= 0).sum())} 个单元体积不是正的")
    have, want = fluent.areas(M), {}
    for f in info["faces"]:
        if name in f["bodies"]:
            want[f["name"]] = want.get(f["name"], 0) + f["area"]
    together(row.names, have, want)
    skip = {row.names["per1"], row.names["per2"]}
    wrong = {n: have.get(n, 0) / a - 1 for n, a in want.items() if n not in skip and abs(have.get(n, 0) / a - 1) > 0.25}
    if wrong:
        raise SimError(f"{soft} 划出来的 {name}，" + "、".join(f"边界 {n} 的面积比几何{'大' if x > 0 else '小'} {abs(x) * 100:.0f}%" for n, x in wrong.items()))
    return {"单元": trace.cells(M), "边界": len([1 for q in M["patches"].values() if q["n"]]), "从轮毂到机匣": f"{len(M['stack']) - 1} 层", "体积和几何相差": f"{abs(off) * 100:.2g}%"}


def together(names, *areas):
    """核对面积时，轮毂（机匣）轮子上的和外面不转的合在一起比：分界线落在网格线之间，单独比会差半格。"""
    for a in areas:
        for k in ("hub", "shroud"):
            for x in (names.get(f"{k}_in"), names.get(f"{k}_out")):
                if x in a:
                    a[names[k]] = a.get(names[k], 0) + a.pop(x)


def folder(case, name, tool) -> Path:
    import re
    work = Path(case) / "网格" / f"{tool}_{re.sub(r'[^A-Za-z0-9_-]', '_', name)}"
    config.remove(work)
    work.mkdir(parents=True)
    return work


if __name__ == "__main__":
    _cgns(sys.argv[1], sys.argv[2])
