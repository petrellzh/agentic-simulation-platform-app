"""几何脚本里能用的函数。脚本用 CadQuery 建模，再用 fluid / solid / name 说明哪块是流体、哪块是固体、各个面叫什么。"""
from __future__ import annotations

import math
from dataclasses import dataclass, field
from pathlib import Path

import cadquery as cq
import numpy as np

UNITS = {"mm": 1e-3, "cm": 1e-2, "m": 1.0, "um": 1e-6, "inch": 0.0254, "in": 0.0254, "ft": 0.3048}


class GeometryError(Exception):
    pass


class Mesh:
    """导入的三角网格（STL、OBJ、PLY、3MF）。可以平移、旋转、缩放，可以从 CadQuery 实体里“减去”。"""

    def __init__(self, points, tris, label="", segments=None):
        self.points, self.tris, self.label = np.asarray(points, float), np.asarray(tris, int), label
        self.segments = segments                                      # 每个三角形属于哪一片

    def _new(self, pts):
        return Mesh(pts, self.tris, self.label, self.segments)

    def translate(self, v):
        return self._new(self.points + np.asarray(tuple(v), float))

    move = translate

    def scale(self, f):
        return self._new(self.points * np.asarray(f, float))

    def rotate(self, start, end, degrees):
        """绕 start→end 这根轴转。"""
        a, b = np.asarray(tuple(start), float), np.asarray(tuple(end), float)
        k = (b - a) / np.linalg.norm(b - a)
        t = math.radians(degrees)
        p = self.points - a
        return self._new(a + p * math.cos(t) + np.cross(k, p) * math.sin(t) + np.outer(p @ k, k) * (1 - math.cos(t)))

    @property
    def bounds(self):
        return self.points.min(0), self.points.max(0)

    @property
    def size(self):
        a, b = self.bounds
        return tuple(b - a)

    @property
    def center(self):
        a, b = self.bounds
        return tuple((a + b) / 2)

    def volume(self):
        p = self.points[self.tris]
        return float(np.einsum("ij,ij->i", p[:, 0], np.cross(p[:, 1], p[:, 2])).sum() / 6)


class Domain:
    """CAD 实体减去若干三角网格物体。"""

    def __init__(self, shape, holes):
        self.shape, self.holes = shape, list(holes)

    def cut(self, other):
        return Domain(self.shape, [*self.holes, other]) if isinstance(other, Mesh) else Domain(self.shape.cut(other), self.holes)

    __sub__ = cut


def _patch(cls):
    old_sub, old_cut = getattr(cls, "__sub__", None), cls.cut

    def cut(self, other, *a, **k):
        if isinstance(other, Mesh):
            return Domain(self, [other])
        if isinstance(other, (list, tuple)) and any(isinstance(o, Mesh) for o in other):
            out = self
            for o in other:
                out = out - o
            return out
        return old_cut(self, other, *a, **k)

    def sub(self, other):
        return cut(self, other) if isinstance(other, (Mesh, list, tuple)) or old_sub is None else old_sub(self, other)
    cls.cut, cls.__sub__ = cut, sub


_patch(cq.Workplane)


@dataclass
class Model:
    unit: str = "mm"
    dim: str = "3d"
    bodies: list = field(default_factory=list)                       # (名字, fluid/solid, 形状)
    rules: list = field(default_factory=list)
    params: dict = field(default_factory=dict)
    overrides: dict = field(default_factory=dict)
    folder: Path = Path(".")
    notes: list = field(default_factory=list)
    blades: list = field(default_factory=list)                       # 叶片排（blades.Blades），划网格的软件要用原始数据


M = Model()


def unit(u: str):
    """几何的长度单位：mm（默认）、cm、m、um、inch。"""
    if u not in UNITS:
        raise GeometryError(f"不认识的单位 {u}，可以用 {'、'.join(UNITS)}")
    M.unit = u


def dimension(d):
    """2：二维（在 XY 平面画，沿 Z 拉伸任意厚度）；"axi"：轴对称（X 是对称轴，画 Y≥0 的半个剖面，沿 Z 拉伸任意厚度）；3：三维（默认）。"""
    M.dim = {"2": "2d", "2d": "2d", "3": "3d", "3d": "3d", "axi": "axi", "axisymmetric": "axi"}.get(str(d).lower()) or _bad(f"dimension 只能是 2、3 或 'axi'，现在是 {d}")


def _bad(msg):
    raise GeometryError(msg)


def param(name: str, value: float, note: str = "", lo=None, hi=None):
    """可调参数。界面上能直接改，参数研究也用它。返回当前值。"""
    v = M.overrides.get(name, value)
    M.params[name] = {"value": v, "default": value, "note": note, "lo": lo, "hi": hi}
    return v


def _norm(shape, label):
    if isinstance(shape, dict) and "sections" in shape:               # load("叶片.geomTurbo") 直接当流体域用
        shape = blade_row(shape)
    if isinstance(shape, (Mesh, Domain)):
        return shape
    if isinstance(shape, cq.Assembly):
        shape = shape.toCompound()
    if isinstance(shape, cq.Workplane):
        vals = [v for v in shape.vals() if isinstance(v, cq.Shape)]
        shape = vals[0] if len(vals) == 1 else cq.Compound.makeCompound(vals) if vals else None
    if not isinstance(shape, cq.Shape) or not shape.Solids():
        _bad(f"“{label}”不是实体。需要传入 CadQuery 的实体（拉伸、旋转、布尔运算的结果）或 load() 读进来的文件")
    return shape


def _body(name_, kind, shape):
    name_ = _name_ok(name_)
    if any(b[0] == name_ for b in M.bodies):
        _bad(f"有两个部件都叫 {name_}，请换个名字")
    M.bodies.append((name_, kind, _norm(shape, name_) if not isinstance(shape, Domain) else Domain(_norm(shape.shape, name_), shape.holes)))


def _name_ok(s):
    import re
    if not re.fullmatch(r"[A-Za-z][A-Za-z0-9_]*", str(s)):
        _bad(f"名字“{s}”不能用：求解器只认英文字母开头的字母、数字、下划线")
    return str(s)


def fluid(name, shape):
    """声明流体域。固体不用自己减掉，平台会自动从流体里扣除所有 solid。"""
    _body(name, "fluid", shape)


def solid(name, shape):
    """声明固体（结构分析的零件、共轭传热的固体、流固耦合的弹性体）。"""
    _body(name, "solid", shape)


def name(label, *select, on=None, near=None, where=None, of=None, body=None, rest=False):
    """给面起名，边界条件按名字设置。先写的优先；name("wall", "rest") 表示其余没起名的面。
    select  CadQuery 选择器字符串，如 "<X"（X 最小的面）、">Z"、"|Z"（法向平行于 Z）、"%Cylinder"；可以写几个，取并集：name("side", ">Y", "<Y")
    on      贴在某个形状表面上的面，如 name("cylinder", on=cyl)
    near    离这个点最近的面，如 near=(10, 0, 5)，也可以给几个点
    where   函数，参数是面对象，有 center、normal、area、kind、radius、bbox，如 where=lambda f: f.center[0] > 5
    of      只在某个部件的表面里选"""
    sel = [x for q in select for x in (q if isinstance(q, (list, tuple)) else [q]) if x is not None]
    if any(not isinstance(x, str) for x in sel):                      # 直接给了形状：等同于 on
        on, sel = [x for x in sel if not isinstance(x, str)] + ([] if on is None else on if isinstance(on, (list, tuple)) else [on]), [x for x in sel if isinstance(x, str)]
    if rest or any(x in ("rest", "all", "*") for x in sel):
        sel = ["rest"]
    select, of = "rest" if sel == ["rest"] else sel or None, of or body
    if sum(x is not None for x in (select, on, near, where)) == 0:
        _bad(f'name("{label}") 没有说选哪些面，请给 select、on、near 或 where')
    M.rules.append({"label": _name_ok(label), "select": select, "on": on, "near": near, "where": where, "of": of})


def load(file, *, cap=False, repair=False, angle=35.0, unit=None, row=1):
    """读入文件夹里的几何文件。STEP、IGES、BREP 返回 CadQuery 对象（按文件自带单位换算成毫米）；STL、OBJ、PLY、3MF 返回三角网格（只有 3MF 自带单位，也换算成毫米）。
    cap=True 把三角网格上的开口封起来（例如血管、管道的两端），封口面会单独成片，可以再起名。
    repair=True 修补有破洞、自相交、几个零件互相穿插的三角网格，包成一个封闭表面；写成数字就是允许的偏差（几何单位）。
    叶片文件 .geomTurbo、BladeGen 的 .inf 返回一排叶片的数据，交给 blade_row；文件里有几排时用 row=2 选第二排。.curve 返回点。"""
    p = (M.folder / "输入" / file) if (M.folder / "输入" / file).exists() else (M.folder / file)
    if not p.exists():
        have = [f.name for f in (M.folder / "输入").glob("*")] if (M.folder / "输入").exists() else []
        _bad(f"找不到文件 {file}。这个算例里有：{'、'.join(have) or '（没有导入过文件）'}")
    ext = p.suffix.lower()
    if ext in (".step", ".stp"):
        return cq.importers.importStep(str(p))
    if ext in (".brep", ".brp"):
        return cq.importers.importBrep(str(p))
    if ext in (".iges", ".igs"):
        from OCP.IGESControl import IGESControl_Reader
        r = IGESControl_Reader()
        r.ReadFile(str(p))
        r.TransferRoots()
        return cq.Workplane(obj=cq.Shape.cast(r.OneShape()))
    if ext in (".stl", ".obj", ".ply", ".3mf"):
        from . import surface
        return surface.read(p, cap=cap, angle=angle, repair=repair)
    if ext in (".geomturbo", ".inf"):
        from . import bladefile
        return bladefile.read(p, UNITS[M.unit], row)
    if ext in (".curve", ".crv"):
        from . import bladefile
        g = [[tuple(q) for q in x.tolist()] for _, x in bladefile.groups(p)]
        return g[0] if len(g) == 1 else g or _bad(f"{file} 里没有读到点")
    _bad(f"还不支持 {ext} 文件。支持 STEP、IGES、BREP、STL、OBJ、PLY、3MF，叶片的 geomTurbo、inf、curve")


def openings(shape):
    """平面上的孔口：[(封口面, 中心, 朝外的法向, 等效直径)]。管口、螺栓孔都在里面。"""
    out, solids = [], shape.Solids()
    empty = lambda v: not any(q.isInside(v, 1e-7) for q in solids)
    for f in shape.Faces():
        if f.geomType() != "PLANE":
            continue
        for w in f.innerWires():
            try:
                cap = cq.Face.makeFromWires(w)
                n, c, d = f.normalAt(), cap.Center(), 2 * math.sqrt(cap.Area() / math.pi)
                real, seen = True, 0
                for t in (0.05, 0.3, 0.55, 0.8):                      # 紧挨着孔边、往孔里一点的地方，平面两侧都没有材料才是孔；有材料的是接在平面上的凸台或管子
                    q, u = w.positionAt(t), n.cross(w.tangentAt(t))
                    for g in (0.02 * d, -0.02 * d):
                        v = q + u * g
                        if cap.distance(cq.Vertex.makeVertex(*v.toTuple())) < 1e-6 * d:
                            seen += 1
                            real = real and empty(v + n * (0.006 * d)) and empty(v - n * (0.006 * d))
                            break
                if real and seen:
                    out.append((cap, c.toTuple(), n.toTuple(), d))
            except Exception:                                         # 不能单独封成一个平面的孔口跳过
                continue
    return out


def cavity(part, at=None):
    """零件里面的空腔，当流体域用：把管口按所在的平面封起来，取出里面的空间。at=(x, y, z) 指定要哪个腔（离这个点最近的），不写就取最大的。"""
    if isinstance(part, Mesh):
        return _cavity_mesh(part, at)
    from OCP.BOPAlgo import BOPAlgo_MakerVolume
    from OCP.TopTools import TopTools_ListOfShape
    s = _norm(part, "part")
    holes, solids = openings(s), s.Solids()
    if not solids:
        _bad("cavity 需要实体零件，这个文件里只有曲面")
    own = [(q.Volume(), q.BoundingBox().DiagonalLength) for q in solids]
    for _ in range(4):
        args = TopTools_ListOfShape()
        for f in [*s.Faces(), *(h[0] for h in holes)]:
            args.Append(f.wrapped)
        mk = BOPAlgo_MakerVolume()
        mk.SetArguments(args)
        mk.SetIntersect(True)
        mk.Perform()
        got = cq.Shape.cast(mk.Shape()).Solids() if not mk.HasErrors() else []
        got = [q for q in got if not any(abs(q.Volume() - v) < 1e-5 * v and abs(q.BoundingBox().DiagonalLength - d) < 1e-5 * d for v, d in own)]
        inner = []                                                    # 两侧都是空腔的不是管口，是孔里的台阶（沉孔、变径），不该封
        for h in holes:
            v, n = _on(h[0]), cq.Vector(*h[2])
            if all(any(q.isInside(v + n * g, 1e-7) for q in got) for g in (0.004 * h[3], -0.004 * h[3])):
                inner.append(h)
        if not inner:
            break
        holes = [h for h in holes if not any(h is q for q in inner)]
    if not got:
        _bad("没有找到里面的空腔。管口要在平面上并且是通的；如果零件由几块拼成、中间有缝，或者管口是斜的曲面，请用“填满的外形减去零件”的办法")
    got.sort(key=lambda q: -q.Volume())
    if at is not None:
        p = cq.Vertex.makeVertex(*map(float, at))
        got.sort(key=lambda q: 0.0 if q.isInside(cq.Vector(*map(float, at)), 1e-6) else q.distance(p))
    best, z = got[0], lambda x: 0.0 if abs(x) < 1e-9 * s.BoundingBox().DiagonalLength else x
    mine = [f"中心 ({', '.join(f'{z(x):.4g}' for x in c)})，直径 {d:.4g}，朝 {_dir(n)}" for cap, c, n, d in holes if best.isInside(_on(cap) - cq.Vector(*n) * (0.004 * d), 1e-7)]
    print(f"内腔体积 {best.Volume():.5g}，有 {len(mine)} 个开口" + ("：" + "；".join(mine) if mine else ""))
    if at is None and len(got) > 1 and got[1].Volume() > 0.15 * best.Volume():
        print(f"零件里共有 {len(got)} 个空腔，取了最大的。体积依次是 {'、'.join(f'{q.Volume():.4g}' for q in got[:6])}，要别的用 at=(x, y, z) 指定")
    return cq.Workplane(obj=best)


def _cavity_mesh(part, at):
    from . import surface
    got = surface.inside(part)
    if not got:
        _bad("没有找到里面的空腔。三角网格零件的管口要在平面上，管壁要有厚度。只有内壁、两端开口的表面请用 load(文件, cap=True)；其他情况用“填满的外形减去零件”的办法")
    if at is not None:
        import pyvista as pv
        p = np.asarray(tuple(at), float)
        one = pv.PolyData(p[None])
        got.sort(key=lambda g: 0.0 if one.select_interior_points(surface._poly(g[0].points, g[0].tris), check_surface=False)["selected_points"][0] else float(np.linalg.norm(g[0].points - p, axis=1).min()))
    (best, mouths), z = got[0], lambda x: 0.0 if abs(x) < 1e-6 * max(part.size) else x
    print(f"内腔体积 {best.volume():.5g}，有 {len(mouths)} 个开口：" + "；".join(f"中心 ({', '.join(f'{z(x):.4g}' for x in c)})，直径 {d:.4g}，朝 {_dir(n)}" for c, n, d in mouths))
    if at is None and len(got) > 1 and got[1][0].volume() > 0.15 * best.volume():
        print(f"零件里共有 {len(got)} 个空腔，取了最大的。体积依次是 {'、'.join(f'{g[0].volume():.4g}' for g in got[:6])}，要别的用 at=(x, y, z) 指定")
    return best


def _on(face):
    """面上的一个点（中心不在面上时取三角化后的某个三角形中心）。"""
    c = face.Center()
    if face.distance(cq.Vertex.makeVertex(*c.toTuple())) < 1e-6:
        return c
    v, t = face.tessellate(0.1 * math.sqrt(face.Area()))
    return (v[t[0][0]] + v[t[0][1]] + v[t[0][2]]) * (1 / 3)


def _dir(n):
    k = max(range(3), key=lambda i: abs(n[i]))
    return ("+" if n[k] > 0 else "-") + "XYZ"[k] if abs(n[k]) > 0.999 else f"({n[0]:.3g}, {n[1]:.3g}, {n[2]:.3g})"


def imprint(shape, tool):
    """把 tool 的轮廓印到 shape 表面，形状不变，只把面切开，这样同一个平面上可以分出不同名字的区域。
    tool 要稍微插进 shape 里，如芯片顶面上的热源区：imprint(chip, cq.Workplane("XY").box(5, 5, 0.1).translate((0, 0, 顶面高度)))"""
    a, b = _norm(shape, "shape"), _norm(tool, "tool")
    out = cq.Workplane(obj=a.cut(b)).union(cq.Workplane(obj=a.intersect(b)), clean=False)
    if abs(out.val().Volume() - a.Volume()) > 1e-6 * a.Volume():
        _bad("imprint 失败：两个形状没有正常相交，请让 tool 稍微插进 shape 里")
    return out


def naca(code="0012", chord=100.0, n=80, alpha=0.0, closed=True):
    """NACA 四位数翼型的轮廓点（前缘在原点，沿 X 方向），alpha 是攻角（度）。用法：cq.Workplane("XY").spline(naca("0012")).close().extrude(1)"""
    m, p, t = int(code[0]) / 100, int(code[1]) / 10, int(code[2:]) / 100
    x = (1 - np.cos(np.linspace(0, np.pi, n))) / 2
    yt = 5 * t * (0.2969 * np.sqrt(x) - 0.1260 * x - 0.3516 * x**2 + 0.2843 * x**3 - (0.1036 if closed else 0.1015) * x**4)
    yc = np.where(x < p, m / p**2 * (2 * p * x - x**2), m / (1 - p)**2 * (1 - 2 * p + 2 * p * x - x**2)) if p else 0 * x
    dy = np.where(x < p, 2 * m / p**2 * (p - x), 2 * m / (1 - p)**2 * (p - x)) if p else 0 * x
    th = np.arctan(dy)
    up = np.c_[x - yt * np.sin(th), yc + yt * np.cos(th)]
    lo = np.c_[x + yt * np.sin(th), yc - yt * np.cos(th)]
    pts = np.r_[up[::-1], lo[1:]] * chord                              # 尖尾缘时首尾是同一点，曲线自己合上
    a = -math.radians(alpha)
    return [tuple(q) for q in pts @ np.array([[math.cos(a), math.sin(a)], [-math.sin(a), math.cos(a)]])]


def blade_row(hub, shroud=None, sections=None, blades=None, tip=None, root=None, extend=None, wheel=None, names=None):
    """叶轮机械的一排叶片：返回一个叶片通道的流体域，接着写 fluid("air", ...)。转轴必须是 Z 轴。
    hub、shroud  轮毂线、机匣线，(z, r) 点，从进口到出口；叶片前后各留 0.5～1 倍弦长
    sections     叶型，从轮毂到机匣至少两个截面，每个是一圈 (x, y, z) 点。用 blade_section、blade_angles 生成，也可以自己给
    blades       叶片数；tip、root 是叶片和机匣、轮毂之间的间隙，写一个数或 (前缘, 尾缘)
    也可以直接用导入的叶片文件：blade_row(load("rotor.geomTurbo"), tip=0.3)
    extend=(1, 1.5)  通道只取叶片前后这么多倍的子午弦长（不够长时顺着延长）；不写就用整条线，文件里有几排叶片时取到相邻叶片中间
    wheel=(前, 后)   轮毂、机匣上，叶片前、后各有几倍子午弦长跟着叶片转，再往外单独成面 hub_in、shroud_in、hub_out、shroud_out（不转的壁面）；
                 None 是那一头不分。不写时，离心、向心叶轮在半径大的那一头紧挨着叶片分开，轴流不分；wheel=False 都不分
    各个面自动起名 inlet、outlet、hub、shroud、blade、per1、per2；names={"shroud": "casing"} 改名。
    per1、per2 是周期面：边界写 type: periodic、pair、axis: [0, 0, 1]、angle: 360/叶片数。"""
    from . import blades as B
    q = dict(hub) if isinstance(hub, dict) else {"hub": hub, "shroud": shroud, "sections": sections, "count": blades, "tip": 0, "root": 0, "rpm": None, "label": "Blade 1", "other": []}
    q.update({k: v for k, v in (("shroud", shroud), ("sections", sections), ("count", blades), ("tip", tip), ("root", root)) if v is not None})
    if any(q.get(k) is None for k in ("hub", "shroud", "sections", "count")):
        _bad("blade_row 要给 hub、shroud、sections、blades 四样，或者一个 load() 读进来的叶片文件")
    h, s = B.trim(q["hub"], q["shroud"], q["sections"], extend, q.get("other") or [])
    b = B.Blades(h, s, q["sections"], q["count"], q["tip"], q["root"], q.get("label") or "Blade 1", q.get("rpm"), wheel)
    w = b.solid()
    M.blades.append(b)
    M.notes.extend(b.notes)
    label = {**B.NAMES, **(names or {})}
    label.update({k: (names or {}).get(k) or f"{label[k.split('_')[0]]}_{k.split('_')[1]}" for k in b.cuts})
    if b.cuts:
        M.notes.append(f"叶片外面那一段流道，轮毂、机匣单独叫 {'、'.join(label[k] for k in b.cuts)}：它们是固定的壁面，不跟着转，不要写进 rotating 的 walls。想整段都跟着转就写 wheel=False")
    for k in ("inlet", "outlet", "hub", "shroud", *b.cuts, "per1", "per2", "blade"):
        M.rules.append({"label": _name_ok(label[k]), "select": None, "on": None, "near": None, "where": lambda f, k=k: b.which(f.p) == k, "of": None})
    b.names, b.volume = label, B.volume(w.val())
    M.notes.append(f"叶片通道：{b.count} 个叶片，取其中一个通道。{label['per1']} 绕 Z 轴转 {360 / b.count:g}° 就是 {label['per2']}，边界写 {label['per1']}: {{type: periodic, pair: {label['per2']}, axis: [0, 0, 1], angle: {360 / b.count:g}}}" + (f"；文件里的转速是 {b.rpm:g} rpm" if b.rpm else ""))
    return w


def blade_section(r, chord, stagger, camber=0.0, thickness=0.1, te=0.01, z=0.0, theta=0.0, shape=None, n=60):
    """轴流叶片在半径 r 处的叶型，返回一圈点。chord 弦长；stagger 安装角，从轴向量起（度），正的朝 +θ 方向；camber 折转角（度），圆弧中弧线：前缘角 = 安装角 + 折转角/2，尾缘角 = 安装角 - 折转角/2。
    thickness、te 是最大厚度、尾缘厚度占弦长的比例，厚度分布用 NACA 四位数的，也可以用 shape=[(x, 半厚), …] 自己给（都是占弦长的比例，x 从 0 到 1）。z、theta 是弦长中点的位置（积叠线）。"""
    x = (1 - np.cos(np.linspace(0, np.pi, n))) / 2
    h = np.interp(x, *np.array(shape, float).T) if shape is not None else 5 * thickness * (0.2969 * np.sqrt(x) - 0.1260 * x - 0.3516 * x**2 + 0.2843 * x**3 - 0.1036 * x**4)
    h = h + x * te / 2 if shape is None else h
    e, f = float(h[-1]), math.radians(camber)
    if abs(f) > 1e-6:
        R = 0.5 / math.sin(f / 2)
        a = np.arcsin(np.clip((0.5 - x) / R, -1, 1))
        y = np.sign(R) * np.sqrt(np.maximum(R * R - (x - 0.5) ** 2, 0)) - R * math.cos(f / 2)
    else:
        a, y = 0 * x, 0 * x
    up, lo = np.c_[x - h * np.sin(a), y + h * np.cos(a)], np.c_[x + h * np.sin(a), y - h * np.cos(a)]
    q = np.linspace(np.pi / 2, -np.pi / 2, 9)[1:-1] + a[-1]            # 圆尾缘
    end = np.c_[x[-1] + e * np.cos(q), y[-1] + e * np.sin(q)] if e > 1e-6 else np.zeros((0, 2))
    p = (np.concatenate([lo[1:], end[::-1], up[::-1]]) - [0.5, 0]) * chord / (1 + e)
    g = math.radians(stagger)
    zz, tt = z + p[:, 0] * math.cos(g) - p[:, 1] * math.sin(g), math.radians(theta) + (p[:, 0] * math.sin(g) + p[:, 1] * math.cos(g)) / r
    return [tuple(map(float, v)) for v in np.c_[r * np.cos(tt), r * np.sin(tt), zz]]


def blade_angles(hub, shroud, le, te, beta, thickness, stack=None, rake=0.0, spans=(0, 0.25, 0.5, 0.75, 1), n=60):
    """按叶片角生成叶型，离心、混流、轴流都能用，返回 sections。
    le、te     前缘、尾缘的位置 (轮毂处, 机匣处)：写 (z, r) 点，或者沿流道长度的比例，如 le=(0.25, 0.25)
    beta       叶片角（度），和子午方向的夹角，正的朝 +θ：一个列表 [前缘, …, 尾缘]，或 {0: 轮毂处的列表, 1: 机匣处的列表}
    thickness  叶片厚度（垂直叶片，几何单位）：一个数，或 (轮毂处, 机匣处)
    stack      "le" 前缘对齐在同一个角度，"te" 尾缘对齐；不写就对齐半径大的那一边（离心叶轮是尾缘，向心涡轮是前缘），那里流道窄，歪一点就很斜。
               rake 是对齐的那条边从轮毂到机匣再偏多少度"""
    from . import blades as B
    ch = B.Channel(hub, shroud)
    at = lambda v, j: float(v[j]) if np.isscalar(v[j]) else float(ch.find([tuple(v[j])])[0][0])
    if stack is None:
        r = [float(np.mean([ch.at(np.array([at(v, j)]), np.array([float(j)]))[0, 1] for j in (0, 1)])) for v in (le, te)]
        stack = "te" if r[1] > 1.1 * r[0] else "le"
    b = beta if isinstance(beta, dict) else {0: beta, 1: beta}
    b = {float(k): np.atleast_1d(np.asarray(v, float)) for k, v in b.items()}
    ks = sorted(b)
    th = thickness if isinstance(thickness, (list, tuple)) else (thickness, thickness)
    out = []
    for s in spans:
        t = np.linspace(at(le, 0) * (1 - s) + at(le, 1) * s, at(te, 0) * (1 - s) + at(te, 1) * s, 801)
        zr = ch.at(t, np.full(len(t), float(s)))
        m = np.r_[0, np.cumsum(np.linalg.norm(np.diff(zr, axis=0), axis=1))]
        ang = np.array([np.interp(m / m[-1], np.linspace(0, 1, len(b[k])) if len(b[k]) > 1 else [0], b[k]) for k in ks])
        ang = np.radians([np.interp(s, ks, c) for c in ang.T])
        g = np.tan(ang) / zr[:, 1]
        th0 = np.r_[0, np.cumsum((g[1:] + g[:-1]) / 2 * np.diff(m))]
        th0 = th0 - (th0[-1] if stack == "te" else 0) + math.radians(rake) * s
        L = np.r_[0, np.cumsum(np.diff(m) / np.cos((ang[1:] + ang[:-1]) / 2))]        # 沿叶片的长度
        T = th[0] * (1 - s) + th[1] * s
        if T <= 0 or T > 0.4 * L[-1]:
            _bad(f"叶片厚度 {T:g} 不对，叶片长 {L[-1]:.4g}")
        d = np.unique(np.r_[T * (1 - np.cos(np.linspace(0, np.pi / 2, 14))), np.linspace(T, L[-1] - T / 2, n), L[-1] - T / 2 * (1 - np.cos(np.linspace(0, np.pi / 2, 9)))])
        h = T / 2 * np.where(d < T, np.sqrt(np.maximum(1 - ((T - d) / T) ** 2, 0)), np.where(d > L[-1] - T / 2, np.sqrt(np.maximum(1 - ((d - L[-1] + T / 2) / (T / 2)) ** 2, 0)), 1))
        q = np.interp(d, L, m)
        f = lambda v: np.interp(q, m, v)
        side = []
        for k in (1, -1):
            mm = q - k * h * np.sin(f(ang))
            tt = np.interp(mm, m, t) + (mm - np.clip(mm, m[0], m[-1])) / ch.length
            p = ch.at(tt, np.full(len(tt), float(s)))
            side.append(B.xyz(p, f(th0) + k * h * np.cos(f(ang)) / p[:, 1]))
        out.append([tuple(map(float, v)) for v in np.concatenate([side[0][1:], side[1][::-1][1:]])])
    return out


def around(shape, up=None, down=None, side=None, flow="x", ref=None):
    """外流场的计算域：把物体包在长方体里（二维时是同样厚度的矩形，要先写 dimension(2)）。up、down、side 是上游、下游、侧面的距离，单位是物体特征尺寸 ref（默认取最大边长）的倍数；不写时三维是 5、10、5，二维是 10、20、15。返回 CadQuery 长方体。"""
    if isinstance(shape, Mesh):
        lo, hi = shape.bounds
    else:
        b = _norm(shape, "物体").BoundingBox()
        lo, hi = np.array([b.xmin, b.ymin, b.zmin]), np.array([b.xmax, b.ymax, b.zmax])
    L = ref or float((hi - lo).max())
    up, down, side = (q if v is None else v for v, q in zip((up, down, side), (5, 10, 5) if M.dim == "3d" else (20, 30, 20)))       # 二维的物体从前到后挡住整个厚度，影响传得远；远处单元很大，放大几乎不多花时间
    ax = "xyz".index(flow[-1])
    lo2, hi2 = lo - side * L, hi + side * L
    lo2[ax], hi2[ax] = lo[ax] - (down if flow.startswith("-") else up) * L, hi[ax] + (up if flow.startswith("-") else down) * L
    if M.dim != "3d":                                                 # 二维：厚度方向和物体一样，否则物体成了大盒子里的空洞
        lo2[2], hi2[2] = lo[2], hi[2]
    if M.dim == "axi":                                                # 轴对称：对称轴以下没有东西
        lo2[1] = 0.0
    s, c = hi2 - lo2, (hi2 + lo2) / 2
    return cq.Workplane("XY").box(*map(float, s)).translate(tuple(map(float, c)))


PUBLIC = dict(cq=cq, np=np, math=math, unit=unit, dimension=dimension, param=param, fluid=fluid, solid=solid, name=name, load=load, naca=naca, around=around, imprint=imprint, cavity=cavity, blade_row=blade_row, blade_section=blade_section, blade_angles=blade_angles)
