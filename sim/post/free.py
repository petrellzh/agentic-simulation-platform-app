"""自由算例（physics: openfoam）的结果：求解器存了什么场就读什么场，单位按文件里的量纲写。"""
from __future__ import annotations

import re
from functools import cached_property

import numpy as np

from ..config import read_json
from ..foam import files as FF
from . import quantities as Q
from .data import Part
from .quantities import COMP, WALL, Qty, cellwise, pair

# 场名（去掉相的后缀）: (中文名, 分组)
NAMES = {
    "p": ("压力", "压力"), "p_rgh": ("压力（去掉静水压）", "压力"), "ph_rgh": ("静水压部分", "压力"), "pd": ("动压部分", "压力"), "total(p)": ("总压", "压力"), "static(p)": ("静压", "压力"), "pa": ("伴随压力", "压力"), "pPrime2Mean": ("压力的脉动方差", "时间平均"),
    "U": ("速度", "速度"), "Ub": ("平均流速", "速度"), "Ua": ("伴随速度", "速度"), "Urel": ("相对速度", "速度"), "Uc": ("连续相速度", "速度"), "Ur": ("相对滑移速度", "速度"), "vorticity": ("涡量", "速度"), "Q": ("Q 准则", "速度"), "Lambda2": ("λ2 准则", "速度"), "Ma": ("马赫数", "速度"), "Co": ("库朗数", "网格"), "streamFunction": ("流函数", "速度"), "helicity": ("螺旋度", "速度"),
    "T": ("温度", "温度和热量"), "h": ("焓", "温度和热量"), "hs": ("显焓", "温度和热量"), "ha": ("绝对焓", "温度和热量"), "e": ("内能", "温度和热量"), "he": ("能量", "温度和热量"), "Qdot": ("放热率", "温度和热量"), "G": ("入射辐射", "温度和热量"), "qr": ("辐射热流", "壁面"), "IDefault": ("辐射强度", "温度和热量"), "a": ("吸收系数", "物性"), "dQ": ("放热量", "温度和热量"), "Tu": ("未燃气温度", "温度和热量"), "TSource": ("热源", "温度和热量"),
    "k": ("湍动能", "湍流"), "epsilon": ("耗散率 ε", "湍流"), "omega": ("比耗散率 ω", "湍流"), "nut": ("湍流黏度（运动）", "湍流"), "mut": ("湍流黏度（动力）", "湍流"), "nuTilda": ("修正湍流黏度 ν̃", "湍流"), "alphat": ("湍流热扩散率", "湍流"), "R": ("雷诺应力", "湍流"), "nuSgs": ("亚格子黏度", "湍流"), "v2": ("壁面法向脉动 v²", "湍流"), "f": ("椭圆松弛函数 f", "湍流"), "gammaInt": ("间歇因子 γ", "湍流"), "ReThetat": ("转捩雷诺数", "湍流"), "kt": ("湍动能", "湍流"), "kl": ("层流脉动动能", "湍流"), "nuEff": ("有效黏度（运动）", "湍流"), "turbulenceProperties:R": ("雷诺应力", "湍流"), "nuTildaa": ("伴随湍流黏度", "湍流"), "DESModelRegions": ("LES 区（1）和 RANS 区（0）", "湍流"),
    "yPlus": ("y+", "壁面"), "wallShearStress": ("壁面剪应力", "壁面"), "wallHeatFlux": ("壁面热流", "壁面"), "heatTransferCoeff": ("换热系数", "壁面"),
    "alpha": ("体积分数", "相"), "Theta": ("颗粒温度", "相"), "lambda": ("颗粒体积黏度", "相"), "d": ("粒径", "相"), "Yi": ("界面面积", "相"),
    "rho": ("密度", "物性"), "mu": ("动力黏度", "物性"), "nu": ("运动黏度", "物性"), "psi": ("压缩性 ψ", "物性"), "Cp": ("定压比热", "物性"), "kappa": ("导热系数", "物性"), "DT": ("扩散系数", "物性"), "thermo:rho": ("密度", "物性"), "thermo:mu": ("动力黏度", "物性"), "thermo:psi": ("压缩性 ψ", "物性"), "porosity": ("孔隙率", "物性"), "K": ("曲率", "其他"),
    "D": ("位移", "应变和变形"), "pointDisplacement": ("位移", "应变和变形"), "cellDisplacement": ("网格位移", "应变和变形"), "sigma": ("应力", "应力"), "sigmaEq": ("等效应力（米塞斯）", "应力"), "sigmaxx": ("应力 xx", "应力"), "sigmayy": ("应力 yy", "应力"), "sigmazz": ("应力 zz", "应力"), "sigmaxy": ("应力 xy", "应力"), "sigmaxz": ("应力 xz", "应力"), "sigmayz": ("应力 yz", "应力"), "cellMotionU": ("网格速度", "网格"),
    "b": ("反应进度 b（1 未燃，0 已燃）", "组分"), "ft": ("燃料混合分数", "组分"), "Xi": ("火焰褶皱因子 Ξ", "组分"), "Su": ("层流火焰速度", "组分"), "Ydefault": ("默认组分", "组分"), "s": ("标量浓度", "组分"), "C": ("浓度", "组分"), "tracer": ("示踪剂", "组分"), "aoa": ("空气龄", "组分"), "AoA": ("空气龄", "组分"),
    "B": ("磁感应强度", "其他"), "pB": ("磁压修正", "其他"), "phi": ("电势", "其他"), "V": ("电势", "其他"), "sigmaE": ("电导率", "物性"), "J": ("电流密度", "其他"), "H": ("磁场强度", "其他"), "rhoN": ("分子数密度", "其他"), "rhoM": ("质量密度", "物性"), "dsmcRhoN": ("模拟粒子数密度", "其他"), "internalE": ("内能密度", "其他"), "linearKE": ("动能密度", "其他"), "momentum": ("动量密度", "其他"), "fD": ("壁面受力", "壁面"), "q": ("热流", "温度和热量"), "iDof": ("内自由度", "其他"),
    "hf": ("液膜厚度", "其他"), "deltaf": ("液膜厚度", "其他"), "h0": ("底面高度", "其他"), "hTotal": ("水面高度", "其他"), "hU": ("水深乘流速", "其他"), "cellLevel": ("加密层级", "网格"), "pointLevel": ("加密层级", "网格"), "wallDistance": ("到壁面的距离", "网格"), "y": ("到壁面的距离", "网格"), "yWall": ("到壁面的距离", "网格"), "cellToRegion": ("区域编号", "网格"), "processorID": ("所在的核", "网格"), "zoneID": ("分区编号", "网格"), "cellTypes": ("重叠网格的单元类型", "网格"), "rDeltaT": ("局部时间步的倒数", "网格"), "age": ("空气龄", "其他"), "beta": ("设计变量 β", "其他"), "betav": ("体积孔隙率", "物性"),
}
ONLY = {"yPlus", "wallShearStress", "wallHeatFlux", "qr", "qin", "qem", "heatTransferCoeff", "fD", "Cf", "wallHeatFluxIncident"}
ATOM = {"H", "O", "N", "C", "S", "AR", "Ar", "He", "HE", "Cl", "F", "Si", "Na", "Ne", "K", "Ti", "Al", "Fe", "Zr", "B"}
HIDE = re.compile(r".*_0(_0)?|phi.*|meshPhi|ddt.*|.*Coeffs?\d*|Uf|rhoUf|nHatf|.*[:_]Internal|IDefault|ILambda.*|dxidXj.*")
UNITS = {(0, 1, -1): "m/s", (1, -1, -2): "Pa", (0, 2, -2): "m²/s²", (0, 2, -1): "m²/s", (0, 2, -3): "m²/s³", (0, 0, -1): "1/s", (1, -3, 0): "kg/m³", (1, -1, -1): "Pa·s", (1, 0, -3): "W/m²", (1, 1, -2): "N", (0, 3, -1): "m³/s", (1, 0, -1): "kg/s", (1, 2, -3): "W",
         (1, -1, -3): "W/m³", (0, 1, 0): "m", (0, 0, 1): "s", (0, 0, -2): "1/s²", (0, -1, 0): "1/m", (1, 0, -2): "N/m", (1, 1, -3): "W/m", (0, -2, 2): "s²/m²", (0, 1, -2): "m/s²", (0, 2, 0): "m²", (0, 3, 0): "m³", (1, 0, 0): "kg", (0, -3, 0): "1/m³", (1, -2, -1): "kg/(m²·s)", (1, -3, -1): "kg/(m³·s)"}
SUP = str.maketrans("-.0123456789", "⁻·⁰¹²³⁴⁵⁶⁷⁸⁹")
FREE = ("vorticity", "strain", "helicity", "Q", "lambda2", "angle", "psi", "Lt", "kRes", "URMS", "x", "y", "z", "vol", "size", "dist", "nonOrtho", "skew", "aspect")


def unit(d) -> str:
    """量纲的七个指数 -> 单位。"""
    k = tuple(int(x) if float(x).is_integer() else x for x in d)
    if not any(k):
        return ""
    if k == (0, 0, 0, 1, 0, 0, 0):
        return "K"
    if not any(k[3:]) and k[:3] in UNITS:
        return UNITS[k[:3]]
    if k[3] == -1 and not any(k[4:]):
        a = {(1, 1, -3): "W/(m·K)", (0, 2, -2): "J/(kg·K)", (1, 0, -3): "W/(m²·K)"}.get(k[:3])
        if a:
            return a
    if k[5] == 1 and k[:5] == (0, -2, 0, 0, 0):
        return "A/m²"
    if k[:3] == (1, 0, -2) and k[5] == -1:
        return "T"
    if k[:3] == (1, 2, -3) and k[5] == -1:
        return "V"
    return "·".join(n + ("" if x == 1 else f"{x:g}".translate(SUP)) for n, x in zip(("kg", "m", "s", "K", "mol", "A", "cd"), k) if x)


def species(name) -> bool:
    """像不像化学式：CH4、CO2、C7H16、N2。"""
    a = re.findall(r"[A-Z][a-z]?|\d+|\(\w+\)|.", name)
    return bool(re.fullmatch(r"[A-Z][A-Za-z0-9()]*", name)) and all(x in ATOM or x.isdigit() or x.startswith("(") for x in a) and name not in ("K", "B", "F", "C", "S")


def label(name, dims, n) -> tuple:
    """场名 -> (中文名, 分组)。认不出来的就用原名。"""
    name = re.sub(r"^(thermo|turbulenceProperties)_(?=[A-Za-z])", r"\1:", name)                # Windows 版用下划线代替冒号
    m = re.fullmatch(r"(.+?)(Mean|Prime2Mean)", name)
    if m and name not in NAMES:
        a, _ = label(m[1], dims, n)
        return a + ("的时间平均" if m[2] == "Mean" else "的脉动方差" if n == 1 else "的脉动相关"), "时间平均"
    if name in NAMES:
        a, g = NAMES[name]
        if a in ("压力", "压力（去掉静水压）", "伴随压力", "总压", "静压") and dims[0] == 0 and any(dims):
            a += "，除以密度"
        return a, g
    if name.startswith("alpha.") or name.startswith("alpha") and name[5:6].isdigit():
        return f"{name[6:] if name[5:6] == '.' else '第 ' + name[5:] + ' 相'} 的体积分数", "相"
    a, dot, b = name.partition(".")
    if dot and b:
        c, g = label(a, dims, n)
        return f"{c}（{b}）", g
    if not any(dims) and species(name):
        return f"{name} 的质量分数", "组分"
    for s, t in ((r"grad\((.+)\)", "{} 的梯度"), (r"mag\((.+)\)", "{} 的大小"), (r"div\((.+)\)", "{} 的散度")):
        m = re.fullmatch(s, name)
        if m:
            return t.format(m[1]), "其他"
    return name, "其他"


class FreePart(Part):
    def __init__(self, res, name, reg, kind):
        if res.dim == "3d":                                           # 不在 xy 平面上的二维算例按三维画，前后面要能看见
            self.hide = ()
        super().__init__(res, name, reg, kind)

    @cached_property
    def _saved(self):
        """{场名: (类名, 量纲)}。只看算出来的时刻；初始时刻里没用上的场不算。"""
        from ..foam.free import control, number
        out, T = {}, self.res.times
        if len(T) > 1 and float(T[0]) == number(control(self.fc, "startTime")):          # 不一定从 0 开始，发动机从 -180° 开始
            T = T[1:]
        for t in [x for x in T if x != "0"][-2:][::-1] or T[-1:]:
            d = self.fc / t / self.reg
            for p in sorted(d.iterdir()) if d.is_dir() else []:
                n = p.name[:-3] if p.name.endswith(".gz") else p.name
                if p.is_file() and n not in out:
                    c, k = FF.head(d / n)
                    if FF.ncol(c):
                        out[n] = (c, k)
        return out

    @cached_property
    def base(self):
        out = {}
        for f, (c, k) in self._saved.items():
            if not c.startswith("vol") or HIDE.fullmatch(f):
                continue
            n = FF.ncol(c)
            a, g = label(f, k, n)
            s = f.partition(".")[0] in ONLY or f.partition("(")[0] in ONLY
            out[f] = Qty(a, unit(k), n, "s" if s else "v", "壁面" if s else g, None, (lambda P, t, f=f: (None, P.raw(f, t)[1])) if s else (lambda P, t, f=f: P.raw(f, t)), g in ("压力",) or f[:1] == "p" and n == 1)
        for f, (_, c, k, _) in self._areas.items():
            if f not in self._saved and not HIDE.fullmatch(f):
                a = {"h": "液膜厚度", "hf": "液膜厚度", "Us": "表面速度", "Uf": "液膜速度", "ps": "液膜压力", "pf": "液膜压力", "Cs": "表面浓度", "Tf": "液膜温度"}.get(f.partition("_")[0], f)
                out[f] = Qty(a, unit(k), FF.ncol(c), "s", "壁面", None, lambda P, t, f=f: P._area(f, t), False)
        if self.kind == "fluid" or "U" in out:
            for f in FREE:
                v = Q.ALL[f]
                need = {"kRes": "UPrime2Mean", "URMS": "UPrime2Mean", "Lt": "k"}.get(f, "U")
                try:
                    if f not in out and (v.group == "网格" or need in out) and v.ok(self):
                        out[f] = v
                except (KeyError, TypeError):
                    pass
        else:
            out.update({f: Q.ALL[f] for f in ("x", "y", "z", "vol", "size", "nonOrtho", "skew", "aspect") if f not in out and Q.ALL[f].ok(self)})
        if self.kind == "fluid" and "phi" in self._saved and self.res.dt:
            out.setdefault("Co", Q.ALL["Co"]._replace(fn=courant))
        order = {k: i for i, k in enumerate(("U", "p", "p_rgh", "T"))}
        return dict(sorted(out.items(), key=lambda x: order.get(x[0], 9)))

    @cached_property
    def _areas(self):
        """表面上的场（液膜这类有限面积法的结果）：{场名: (相对路径, 类名, 量纲, 面号)}。"""
        out = {}
        for t in self.res.times[-1:]:
            top = self.fc / t / self.reg / "finite-area"
            for p in sorted(top.rglob("*")) if top.is_dir() else []:
                if not p.is_file() or p.parent.name == "uniform":
                    continue
                n = p.name[:-3] if p.name.endswith(".gz") else p.name
                c, k = FF.head(p.with_name(n))
                sub = p.parent.relative_to(top).as_posix()
                f = self.fc / "constant" / self.reg / "finite-area" / sub / "faMesh" / "faceLabels"
                if c.startswith("area") and FF.ncol(c) and FF.there(f):
                    out[n] = (f"finite-area/{sub}/{n}".replace("/./", "/"), c, k, self._keep(("fa", str(f)), lambda: FF.read_list(b := FF.data(f), (q := FF._split(b))[1], q[0], "l")[0]))
        return out

    def _area(self, f, t):
        """表面场铺到所有边界面上，没有液膜的地方是 NaN。"""
        rel, c, _, ids = self._areas[f]
        n, ni = FF.ncol(c), len(self.M["neighbour"])
        v = np.full((len(self.M["owner"]) - ni, n) if n > 1 else len(self.M["owner"]) - ni, np.nan)
        p = self.file(rel, t)
        if FF.there(p):
            a = np.asarray(FF.read_field(p)[0], float)
            a = np.broadcast_to(a, (len(ids), n) if n > 1 else (len(ids),)) if a.ndim == 1 and (n > 1 or len(a) == 1) else a
            v[ids - ni] = a
        return None, v

    def wet(self, f, patch):
        if f in self._areas and f"{f}" not in self._saved:
            q, ids = self.M["patches"][patch], self._areas[f][3]
            return bool(((ids >= q["start"]) & (ids < q["start"] + q["n"])).any())
        return super().wet(f, patch)

    def available(self):
        return list(self.F)

    def flux_unit(self):
        return "kg/s" if self._saved.get("phi", ("", (0,)))[1][0] == 1 else "m³/s"

    def flux(self, patches, t):
        b = self.phi(t)[1]
        n = lambda x: self.patches[x]["n"]
        return np.concatenate([b[k] if b.get(k) is not None and len(b[k]) == n(k) else np.full(n(k), b[k][0]) if b.get(k) is not None and len(b[k]) == 1 else np.zeros(n(k)) for k in patches])


def courant(P, t):
    a, b = P.phi(t)
    m = P.M
    f = np.zeros(len(m["owner"]))
    f[: len(a)] = np.abs(a)
    for n, w in m["patches"].items():
        v = b.get(n)
        if v is not None and len(v) in (1, w["n"]):
            f[w["start"]: w["start"] + w["n"]] = np.abs(v)
    s = np.bincount(m["owner"], f, P.cells) + np.bincount(m["neighbour"], f[: len(m["neighbour"])], P.cells)
    r = P.raw("rho", t)[0] if P.flux_unit() == "kg/s" and P.has("rho") else 1.0
    return cellwise(P, 0.5 * s / np.maximum(np.abs(P.geo(t)[3]) * r, 1e-300) * P.res.dt)


def load(r):
    """返回 (时刻, 部件)。"""
    from ..foam.solve import times
    c, regs = r.case, r.run.get("regions") or []
    t = times(c)
    zero = c / "0"
    if zero.is_dir() and any(FF.ncol(FF.head(p)[0]) for q in ([zero / x for x in regs] or [zero]) if q.is_dir() for p in q.iterdir() if p.is_file()) and (r.run.get("transient") or not t):
        t = ["0", *t]
    r.times = t
    b = {x.get("region", x["name"] if x["name"] in regs else ""): x for x in r.info["bodies"]}
    out = []
    for n in regs or [""]:
        if FF.there(c / "constant" / n / "polyMesh" / "owner"):
            x = b.get(n) or {}
            out.append(FreePart(r, x.get("name") or n or "流体", n, x.get("kind", "fluid")))
    return t, out


# ---------------------------------------------------------------- 颗粒
PARCEL = {"d": ("粒径", "m"), "U": ("颗粒速度", "m/s"), "T": ("颗粒温度", "K"), "rho": ("颗粒密度", "kg/m³"), "age": ("存在时间", "s"), "nParticle": ("每个计算颗粒代表的真实颗粒数", ""), "mass0": ("初始质量", "kg"), "active": ("是否在运动", ""), "typeId": ("种类", ""), "origId": ("编号", ""), "Ei": ("内能", "J"), "Cp": ("比热", "J/(kg·K)"), "stickingState": ("是否粘在壁上", ""), "alpha": ("颗粒体积分数", "")}


def _cloud_dirs(r, t):
    for reg in ["", *(r.run.get("regions") or [])]:
        d = r.case / t / reg / "lagrangian"
        for p in sorted(d.iterdir()) if d.is_dir() else []:
            if p.is_dir() and FF.there(p / "positions"):
                yield p


def clouds(r) -> dict:
    def make():
        out = {}
        for t in r.times[::-1][:3]:
            for d in _cloud_dirs(r, t):
                q = out.setdefault(d.name, {"fields": {}})
                for p in sorted(d.iterdir()):
                    n = p.name[:-3] if p.name.endswith(".gz") else p.name
                    c = FF.head(d / n)[0]
                    if c in ("scalarField", "vectorField", "labelField") and n not in q["fields"] and not n.startswith(("collisionRecords", "origProc")):
                        L, u = PARCEL.get(n, (n, ""))
                        q["fields"][n] = {"label": L, "unit": u, "vector": c == "vectorField"}
        for q in out.values():                                        # 常用的（粒径、速度、温度…）排前面
            q["fields"] = dict(sorted(q["fields"].items(), key=lambda x: list(PARCEL).index(x[0]) if x[0] in PARCEL else 99))
        return out
    if "_clouds" not in r.__dict__:
        r._clouds = make()
    return r._clouds


def positions(p):
    b = FF.data(p)
    h, i = FF._split(b)
    i = FF._skip(b, i)
    m = re.compile(rb"(\d+)\s*\(?").match(b, i)
    n = int(m[1]) if m else 0
    if not n:
        return np.zeros((0, 3))
    if not h["binary"]:
        a = np.array(b[m.end():b.rfind(b")")].replace(b"(", b" ").replace(b")", b" ").split(), float)
        return a.reshape(n, -1)[:, :3]
    i, s = b.index(b"(", m.end()), 4 if h["s4"] else 8              # 每条记录：( 三个坐标 单元号 ) 换行
    w = b.find(b")", i + 1 + 3 * s + (8 if h["l8"] else 4))
    step = b.find(b"(", w) - i if n > 1 else 0
    a = np.frombuffer(b, np.uint8, (n - 1) * step + 1 + 3 * s, i)
    k = np.arange(n)[:, None] * step + 1 + np.arange(3 * s)
    return np.frombuffer(a[k].tobytes(), "<f4" if s == 4 else "<f8").reshape(n, 3).astype(float)


def particles(r, name, i, fields) -> dict:
    d = next((p for p in _cloud_dirs(r, r.times[i]) if p.name == name), None)
    if d is None:
        return {"x": np.zeros((0, 3)), **{f: np.zeros(0) for f in fields}}
    X = positions(d / "positions")
    out = {"x": X / r.scale}
    for f in fields:
        a, _, c = f.partition(".")
        if not FF.there(d / a):
            out[f] = np.full(len(X), np.nan)
            continue
        b = FF.data(d / a)
        h, p = FF._split(b)
        v = FF.read_list(b, p, h, "l" if h["cls"] == "labelField" else "s", 3 if h["cls"] == "vectorField" else 1)[0]
        v = np.asarray(v, float)[: len(X)]
        out[f] = v if v.ndim == 1 else v[:, "xyz".index(c)] if c in ("x", "y", "z") else np.linalg.norm(v, axis=1)
    return out
