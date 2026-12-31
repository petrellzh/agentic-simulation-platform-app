"""自由算例怎样一步步划出网格：每运行完一个程序，看网格变没变，变了就留一张画面。

算例自己写了哪几步，界面上就有哪几步，名字和说明用大白话写。画法和平台自己划网格时一样（mesh/trace.py）。
"""
from __future__ import annotations

import gzip
import re
from pathlib import Path

import numpy as np

from .. import config
from ..mesh import trace
from .files import read_mesh

SAY = {
    "surface": ("读入表面", "算例自带的表面文件（STL、OBJ）。后面的程序照着它划网格。"),
    "blocks": ("切成块", "blockMeshDict 里写好的块。粗线是块的边，每块里再排成整齐的六面体。"),
    "have": ("读入划好的网格", "这个算例自带网格，直接拿来用，不用再划。"),
    "blockMesh": ("块里排满六面体", "按每条边的段数和疏密，把每一块排成整齐的六面体。"),
    "PDRblockMesh": ("排满六面体", "按三个方向的分段，排成整齐的六面体网格。"),
    "surfaceFeatureExtract": ("找出棱边", "从表面文件里找出尖锐的棱边，划网格时会把这些边对准。"),
    "surfaceBooleanFeatures": ("找出两个表面相交的线", "两个表面相交的地方要有网格线对准。"),
    "refine": ("加密，切掉外面的方块", trace.WHY["refine"][1]), "snap": trace.WHY["snap"], "layers": trace.WHY["layers"],
    "snappyHexMesh": ("切割、贴合表面", "在背景网格上加密，切掉多余的单元，贴到表面上，需要时再长边界层。"),
    "snappyRefineMesh": ("沿表面加密", "靠近表面的单元一分为二。"),
    "extrudeMesh": ("拉伸网格", "把一个面上的网格沿一个方向一层层叠成体网格。"), "extrude2DMesh": ("拉成一格厚", "二维网格要有一格厚，OpenFOAM 才能读。"),
    "extrudeToRegionMesh": ("从面上长出一个区域", "从选好的面往外拉几层，成为一个单独的区域，比如液膜、薄板。"),
    "foamyHexMesh": ("生成六面体为主的网格", "在体里撒点，按点的分布生成接近六面体的多面体网格，再贴到表面。"), "foamyQuadMesh": ("生成四边形为主的网格", "在平面里撒点，生成四边形为主的网格。"),
    "cartesianMesh": ("生成笛卡尔六面体网格", "cfMesh 从表面文件出发：铺方块、贴到表面、长边界层。"), "cartesian2DMesh": ("生成二维笛卡尔网格", "cfMesh 从二维轮廓出发，铺方块、贴到边上、长边界层。"),
    "tetMesh": ("生成四面体网格", "cfMesh 从表面文件出发，填满四面体，壁面长棱柱层。"), "pMesh": ("生成多面体网格", "cfMesh 从表面文件出发，填满多面体，壁面长边界层。"),
    "generateBoundaryLayers": ("长边界层", trace.WHY["layers"][1]), "improveMeshQuality": ("改善形状", "挪动内部的点，把歪斜的单元扶正。"),
    "polyDualMesh": ("换成多面体", trace.WHY["poly"][1]), "refineMesh": ("加密", "把选中的单元再切开，网格更细。"), "refineHexMesh": ("加密六面体", "把选中的六面体一分为八。"), "refineWallLayer": ("加密贴壁的一层", "把贴着壁面的单元切薄。"),
    "topoSet": ("圈出要处理的单元", "按位置选出一批单元或面，后面的程序只处理这一批。网格本身不变。"), "setSet": ("圈出要处理的单元", "按位置选出一批单元或面。网格本身不变。"),
    "createPatch": ("重新分边界", "把一些面改分到新的边界里，或者把两个边界配成一对周期边界。"), "autoPatch": ("按夹角分边界", "相邻两个面夹角大的地方断开，分成几个边界。"),
    "createBaffles": ("插进薄板", "把体里的一批面变成没有厚度的隔板。"), "mergeOrSplitBaffles": ("合并或分开重叠的面", "处理体里两两重叠的面。"),
    "splitMeshRegions": ("分成几个区域", "按材料把一套网格分成流体、固体几个区域，各算各的，交界面上互相传热。"), "splitMesh": ("沿一个面分开", "把网格沿选好的面切开。"),
    "subsetMesh": ("只留下一部分", "只留选中的单元，其余的去掉。"), "mergeMeshes": ("合并两套网格", "把另一套网格加进来。"), "stitchMesh": ("把两块网格缝起来", "把两个贴在一起的边界合成内部的面。"),
    "mirrorMesh": ("镜像", "沿对称面翻出另一半。"), "transformPoints": ("移动、旋转或缩放", "整体改变位置、方向或大小，形状不变。"), "rotateMesh": ("旋转", "整体转一个角度。"), "scaleMesh": ("缩放", "整体放大或缩小。"),
    "moveMesh": ("挪动网格", "按设好的运动挪动网格点。"), "moveDynamicMesh": ("挪动网格", "按设好的运动挪动网格点，看网格会不会坏。"), "deformedGeom": ("按位移变形", "按给定的位移挪动网格点。"), "collapseEdges": ("去掉太短的边", "把太短的边收成一个点，去掉特别小的面。"),
    "combinePatchFaces": ("合并共面的面", "边界上在同一个平面里的小面合成一个。"), "checkMesh": ("检查一遍", "看每个单元的形状好不好，不改网格。"), "renumberMesh": ("重新编号", "换一种编号次序，算得更快。网格的样子不变。"), "flattenMesh": ("压平", "把二维网格的前后面压平。"), "makeFaMesh": ("生成面网格", "在选好的边界上生成二维的面网格，用来算液膜、薄壳。"),
}
USES = {"surfaceFeatureExtract", "snappyHexMesh", "foamyHexMesh", "foamyQuadMesh", "cartesianMesh", "cartesian2DMesh", "tetMesh", "pMesh", "surfaceBooleanFeatures", "surfaceTransformPoints", "surfaceOrient"}      # 要用表面文件的程序
OLD = "网格没有变，画面和上一步一样"


def title(prog):
    if prog.endswith("ToFoam"):
        return "转换外部网格", f"用 {prog} 把别的软件划好的网格转成 OpenFOAM 的格式。"
    return SAY.get(prog) or (f"运行 {prog}", "")


class Walk:
    def __init__(self, fc: Path, rec, todo, own, parse):
        """todo: 要运行的步骤；own: 平台自己做的那些（复制文件之类），不单独显示。"""
        self.fc, self.rec, self.on = fc, rec, rec.on
        if not self.on:
            return
        progs = [a[0] for _, a in map(parse, todo) if a[0] not in own]
        keys, self.snappy = [], {}
        for i, p in enumerate(progs):
            if p in USES and "surface" not in keys:
                keys.append("surface")
            if p == "blockMesh":
                keys.append("blocks")
            keys.append(p)
        keys = keys or ["have"]
        rec.start("", "OpenFOAM", [*keys, "check"], names={k: title(k) for k in keys})
        self.surface, self.was = "surface" in keys, self.stamp()

    def stamp(self):
        """所有网格文件的大小和修改时间：变了就说明网格改过。"""
        out = {}
        for p in self.fc.rglob("polyMesh"):
            if not any(x.startswith("processor") for x in p.parts):
                for n in ("points", "faces", "boundary", "owner"):
                    for q in (p / n, p / (n + ".gz")):
                        if q.is_file():
                            s = q.stat()
                            out[str(q)] = (s.st_mtime_ns, s.st_size)
        return out

    def before(self, cwd, a, step, d, log):
        """运行一个程序之前。返回要换成的参数（要不要让 snappyHexMesh 把每一步都留下来）和逐行回调。"""
        if not self.on:
            return a, None
        p, rel, self.left, self.phased = a[0], lambda q: f"计算/{q.relative_to(self.fc).as_posix()}", [], False
        if self.surface and p in USES:
            self.surface = False
            f = shapes(cwd)
            self.rec.stage("surface", lambda q: draw_shapes(q, f), {"表面文件": "、".join(x.name for x in f[:6]) + ("…" if len(f) > 6 else "")}, cmd="", files=[rel(x) for x in f[:6]]) if f else self.rec.skip("surface")
        dic = cwd / "system" / ("meshDict" if p in ("cartesianMesh", "cartesian2DMesh", "tetMesh", "pMesh") else p + "Dict")
        self.more = {"cmd": " ".join(a), "tool": p, "files": [*([rel(dic)] if dic.is_file() else []), rel(log)]}
        if p == "blockMesh":
            self.rec.begin("blocks", **self.more)
            return a, None
        self.left = phases = self._phases(cwd, a)
        if not phases:
            self.rec.begin(p, **self.more)
            return a, None
        # 每做完一步写一份网格：和平台自己用 snappyHexMesh 时一样，全部做完再归到 constant 里
        self.phased = True
        self.rec.swap(p, {k: SAY[k] for k in phases})
        self.rec.begin(phases[0], **self.more)
        n = {"n": 0}

        def line(s):
            if m := re.match(r"(?:Refined|Snapped|Layer) mesh : cells:(\d+)", s):
                n["n"] = int(m[1])
            elif s.startswith("Wrote mesh in") and self.left:
                k, *self.left = self.left
                Ms = None if trace.big(n["n"]) else [load(q) for q in current(cwd).values()]
                self.rec.stage(k, (lambda q: draw(q, Ms)) if Ms else None, {"单元": n["n"]}, **self.more)
                if self.left:
                    self.rec.begin(self.left[0], **self.more)
        return [x for x in a if x != "-overwrite"], line

    def _phases(self, cwd, a):
        if a[0] != "snappyHexMesh" or "-overwrite" not in a or "-region" in a or any(re.fullmatch(r"[\d.eE+-]+", q.name) and float(q.name) > 0 for q in cwd.glob("[0-9]*") if q.is_dir()):
            return []
        try:
            from . import dicts
            i = a.index("-dict") + 1 if "-dict" in a else 0
            d = dicts.parse((cwd / (a[i] if i else "system/snappyHexMeshDict")).read_text(encoding="utf-8", errors="replace"))
        except Exception:
            return []
        on = lambda k: str(d.get(k)).strip().lower() in ("true", "yes", "on", "1")
        out = [k for k, w in (("refine", "castellatedMesh"), ("snap", "snap"), ("layers", "addLayers")) if on(w)]
        return out if len(out) > 1 else []

    def after(self, cwd, a, job):
        """运行完了：网格变了就画出来。"""
        if not self.on:
            return
        p, now = a[0], self.stamp()
        new, self.was = now != self.was, now
        if p == "blockMesh":
            self._blocks(cwd, a, job)
        if self.phased:                                               # 画面在每一步写完时已经做了
            for k in self.left:
                self.rec.stage(k, None, note=OLD)
            return
        Ms, names = None, None
        if new:
            q = current(cwd)
            names = [r or "主区域" for r in q] if len(q) > 1 else None
            n = sum(x.stat().st_size for d in q.values() for x in d[0].glob("points*"))
            Ms = [load(d) for d in q.values()] if q and n < 0.03 * config.memory() * 1e9 else None
        nc = sum(trace.cells(M) for M in Ms) if Ms else 0
        self.rec.stage(p, (lambda q: (sides if p in ("createPatch", "autoPatch") else draw)(q, Ms, names)) if Ms else None, {"单元": nc, "区域": len(Ms) if Ms and len(Ms) > 1 else None, "边界": sum(1 for M in Ms for v in M["patches"].values() if v["n"]) if Ms else None}, note=None if new or p in ("surfaceFeatureExtract",) else OLD, **self.more)

    def _blocks(self, cwd, a, job):
        """块的边：让 blockMesh 另外把块写成一个文件。写不出来就跳过，不影响划网格。"""
        from . import runtime
        f = cwd / "blockTopology.obj"
        try:
            code, _ = runtime.run([*a, "-write-obj"], cwd, cwd / "log.blockMesh.块", job=job, check=False)
            P, E = lines(f.read_text(encoding="utf-8", errors="replace")) if not code else ([], [])
            nb = sum(1 for x in (cwd / "blockCentres.obj").read_text().splitlines() if x.startswith("v ")) if not code else 0
        except (OSError, ValueError, config.SimError):
            P, E, nb = [], [], 0
        for x in (f, cwd / "blockCentres.obj", cwd / "log.blockMesh.块"):
            config.remove(x)
        Ms = [load(q) for q in current(cwd).values()] if len(E) else []

        def build(p):
            k = room(p, Ms)
            p.add("块的边", "edge", P * k, line=E)
            for M in Ms:
                o = np.arange(len(M["neighbour"]), len(M["owner"]))
                p.faces({**M, "off": M["off"], "lab": M["lab"]}, o, "网格表面", "ghost", k)
        self.rec.stage("blocks", build if len(E) else None, {"块": nb}, **self.more)
        self.rec.begin("blockMesh", **self.more)


# ---------------------------------------------------------------- 读文件
def lines(t):
    """OBJ 里的点和线段。"""
    P = np.array([x.split()[1:4] for x in t.splitlines() if x.startswith("v ")], float).reshape(-1, 3)
    E = np.array([x.split()[1:3] for x in t.splitlines() if x.startswith("l ")], int).reshape(-1, 2) - 1
    return P, E


def current(fc: Path) -> dict:
    """现在的网格：{区域: [最新的文件夹, …更早的]}。有的程序把网格写在时间文件夹里，没有变的文件不重写。"""
    from .free import number, region_types
    t = sorted(((x, p) for p in fc.glob("[0-9]*") if p.is_dir() and (x := number(p.name, None)) is not None), reverse=True)
    out = {}
    for d in [*(p for _, p in t), fc / "constant"]:
        for q in [*d.glob("polyMesh"), *d.glob("*/polyMesh")]:
            out.setdefault("" if q.parent == d else q.parent.name, []).append(q)
    out = {r: v for r, v in out.items() if any((q / n).exists() for q in v for n in ("owner", "owner.gz"))}
    named = set(region_types(fc)) & set(out)
    return {r: v for r, v in out.items() if not (named and not r)}      # 分好区以后，没分区的那一份不用


def load(dirs):
    return read_mesh(dirs[0], dirs[1:])


def room(p, Ms):
    """按网格自己定单位和维数，返回换算系数。"""
    lo, hi = np.min([M["points"].min(0) for M in Ms], 0), np.max([M["points"].max(0) for M in Ms], 0)
    size = float((hi - lo).max())
    unit, k = ("m", 1.0) if size >= 1 else ("mm", 1e3)
    kinds = {q["type"] for M in Ms for q in M["patches"].values() if q["n"]}
    z = np.unique(np.round(np.concatenate([M["points"][:, 2] for M in Ms]) / max(hi[2] - lo[2], 1e-300), 6))
    p.info = {"unit": unit, "dim": "2d" if "empty" in kinds and len(z) == 2 else "axi" if "wedge" in kinds and "empty" not in kinds else "3d", "bbox": [(lo * k).tolist(), (hi * k).tolist()]}
    p.room = p.info["bbox"]
    return k


def draw(p, Ms, names=None):
    p.volume(*Ms, f=room(p, Ms), names=names)


def sides(p, Ms, names=None):
    """只改了边界的步骤：每个边界一种颜色。"""
    p.sides(*Ms, f=room(p, Ms))


def shapes(cwd: Path):
    """算例用的表面文件，最多取 40 个，太大的不读。"""
    out = [f for d in ("constant/triSurface", "constant/geometry", "geometry") for f in sorted((cwd / d).rglob("*")) if re.search(r"\.(stl|obj|stlb)(\.gz)?$", f.name, re.I) and f.stat().st_size < 1.5e8]
    return out[:40]


def draw_shapes(p, files):
    import tempfile
    import pyvista as pv
    P, lo, hi = [], np.full(3, np.inf), np.full(3, -np.inf)
    with tempfile.TemporaryDirectory(dir=config.tempdir()) as t:
        for f in files:
            g = f
            if f.suffix.lower() == ".gz":
                g = Path(t) / f.stem
                g.write_bytes(gzip.decompress(f.read_bytes()))
            m = pv.read(str(g), force_ext=".stl" if g.suffix.lower() == ".stlb" else None).triangulate().clean()
            if m.n_points:
                P.append((re.sub(r"\.(stl|obj|stlb)(\.gz)?$", "", f.name, flags=re.I), m))
                lo, hi = np.minimum(lo, m.points.min(0)), np.maximum(hi, m.points.max(0))
    if not P:
        return
    k = 1.0 if (hi - lo).max() >= 1 else 1e3
    p.info, p.room = {"unit": "m" if k == 1 else "mm", "dim": "3d"}, [(lo * k).tolist(), (hi * k).tolist()]
    for n, m in P:
        t = m.faces.reshape(-1, 4)[:, 1:] if len(m.faces) else np.zeros((0, 3), int)
        e = m.extract_feature_edges(30, boundary_edges=True, non_manifold_edges=False, manifold_edges=False)
        p.add(n, "solid", np.asarray(m.points, float) * k, tri=t[:: 1 + len(t) // trace.FACES])
        if e.n_points and e.n_cells < 60000:
            p.add("棱边", "edge", np.asarray(e.points, float) * k, line=e.lines.reshape(-1, 3)[:, 1:])
    p.merge()
