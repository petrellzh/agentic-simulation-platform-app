"""结果里能看的量：叫什么、单位、归在哪一组，以及怎么从求解器保存的场算出来。分组和内容参照 Fluent 的变量表。

每个量写一条 @q(...)。函数收到部件 P 和时刻 t，返回 (单元值, 边界面值)；只有表面才有的量单元值是 None。
P.raw 是求解器原样的场，P.get 是换算好单位的量，P.grad 是梯度，P.geo 是面心、面积矢量、单元中心、单元体积。
"""
from __future__ import annotations

import math
from collections import namedtuple

import numpy as np

from ..foam.options import MODELS

R_GAS = 8.314462618
GROUPS = ("压力", "速度", "温度和热量", "湍流", "壁面", "应力", "应变和变形", "相", "组分", "物性", "网格", "时间平均", "自定义", "其他")
WALL = ("wall", "mappedWall")
COMP = {3: ("x", "y", "z"), 6: ("xx", "xy", "xz", "yy", "yz", "zz"), 9: ("xx", "xy", "xz", "yx", "yy", "yz", "zx", "zy", "zz")}
Qty = namedtuple("Qty", "label unit n where group ok fn signed")
ALL: dict = {}
ALIAS = {                                                             # 其他软件和 OpenFOAM 里的叫法，全小写、去掉空格和连字符
    "pressure": "p", "staticpressure": "p", "absolutepressure": "pabs", "dynamicpressure": "pdyn", "totalpressure": "ptot", "ptotal": "ptot", "stagnationpressure": "ptot", "pressurecoefficient": "Cp",
    "velocity": "U", "velocitymagnitude": "U", "magu": "U", "ma": "Mach", "machnumber": "Mach", "streamfunction": "psi", "vorticitymagnitude": "vorticity", "strainrate": "strain", "shearrate": "strain", "qcriterion": "Q",
    "temperature": "T", "totaltemperature": "Ttot", "density": "rho", "viscosity": "mu", "conductivity": "kappa",
    "tke": "k", "turbulentkineticenergy": "k", "nuturb": "nut", "eddyviscosity": "nut", "turbulentviscosity": "mut", "effectiveviscosity": "muEff", "viscosityratio": "nutRatio", "turbulenceintensity": "TI", "turbulentintensity": "TI", "reynoldsstress": "R",
    "y+": "yPlus", "wallyplus": "yPlus", "y*": "yStar", "wallshearstress": "tau", "wss": "tau", "wallshear": "tau", "frictioncoefficient": "Cf", "skinfriction": "Cf", "skinfrictioncoefficient": "Cf", "frictionvelocity": "utau",
    "wallheatflux": "q", "heatflux": "q", "htc": "h", "heattransfercoefficient": "h", "nusselt": "Nu", "nusseltnumber": "Nu", "stanton": "St",
    "walldistance": "dist", "cellvolume": "vol", "courant": "Co", "courantnumber": "Co", "vonmises": "mises", "vonmisesstress": "mises", "stress": "mises", "displacement": "disp", "d": "disp", "safetyfactor": "sf"}


def q(name, label, unit, n, where, group, ok, signed=False):
    def deco(fn):
        ALL[name] = Qty(label, unit, n, where, group, ok, fn, signed)
        return fn
    return deco


def pair(fn, *a):
    """对单元值和边界面值各算一遍。"""
    return tuple(None if any(x[i] is None for x in a) else fn(*[x[i] for x in a]) for i in (0, 1))


def full(P, v):
    ni, nf = len(P.M["neighbour"]), len(P.M["owner"])
    return np.full(P.cells, float(v)), np.full(nf - ni, float(v))


def cellwise(P, a):
    """只有单元值的量，边界面取相邻单元的值。"""
    return a, a[P.M["owner"][len(P.M["neighbour"]):]]


# ---------------------------------------------------------------- 什么时候有
fluid = lambda P: P.kind == "fluid"
hot = lambda P: P.has("T")
comp = lambda P: fluid(P) and P.res.mode == "comp" and P.has("T")
turb = lambda P: fluid(P) and P.has("nut")
eddy = lambda P: turb(P) and P.has("k")
les = lambda P: turb(P) and (getattr(MODELS.get(str((P.res.spec.get("turbulence") or {}).get("model"))), "les", False) or P.res.physics == "openfoam" and P.has("UPrime2Mean"))
rate = lambda P: eddy(P) and (P.has("omega") or P.has("epsilon"))
ref = lambda P: fluid(P) and P._ref()[0] > 0
plane = lambda P: fluid(P) and P.res.dim == "2d"
flux = lambda P: P.has("wallHeatFlux")
always = lambda P: True


# ---------------------------------------------------------------- 物性
def rho(P, t):
    if P.has("rho"):
        return P.raw("rho", t)
    if P.res.mode == "comp" and P.has("T"):
        return pair(lambda p, T: p / (R_GAS / P.mat.get("W", 0.02896) * np.maximum(T, 1)), P.raw("p", t), P.raw("T", t))
    return full(P, P.mat.get("rho", 1.0))


def mu(P, t):
    if P.has("nu"):                                                   # 非牛顿流体：求解器存了每处的黏度
        return pair(lambda n, r: n * r, P.raw("nu", t), rho(P, t))
    m = P.mat
    if m.get("As") and P.res.mode == "comp" and P.has("T"):
        return pair(lambda T: m["As"] * np.sqrt(np.maximum(T, 1)) / (1 + m["Ts"] / np.maximum(T, 1)), P.raw("T", t))
    return full(P, m.get("mu", 0.0))


def conductivity(P, t):
    m = P.mat
    if P.kind == "fluid" and m.get("As") and P.res.mode == "comp" and P.has("T"):
        return pair(lambda x: x * m["k"] / m["mu"], mu(P, t))
    return full(P, m.get("k") or 0.0)


def gamma(P):
    c = P.mat.get("cp", 1005.0)
    return c / (c - R_GAS / P.mat.get("W", 0.02896))


q("rho", "密度", "kg/m³", 1, "v", "物性", fluid)(rho)
q("mu", "分子黏度（动力）", "Pa·s", 1, "v", "物性", fluid)(mu)
q("nu", "运动黏度", "m²/s", 1, "v", "物性", fluid)(lambda P, t: pair(lambda a, r: a / r, mu(P, t), rho(P, t)))
q("kappa", "导热系数", "W/(m·K)", 1, "v", "物性", lambda P: hot(P) and P.mat.get("k"))(conductivity)
q("cp", "定压比热", "J/(kg·K)", 1, "v", "物性", lambda P: hot(P) and P.mat.get("cp"))(lambda P, t: full(P, P.mat["cp"]))
q("Pr", "分子普朗特数", "", 1, "v", "物性", lambda P: fluid(P) and hot(P) and P.mat.get("k"))(lambda P, t: pair(lambda m, k: m * P.mat["cp"] / k, mu(P, t), conductivity(P, t)))


@q("a", "声速", "m/s", 1, "v", "物性", comp)
def _(P, t):
    return pair(lambda T: np.sqrt(gamma(P) * R_GAS / P.mat.get("W", 0.02896) * np.maximum(T, 1)), P.raw("T", t))


# ---------------------------------------------------------------- 压力
def absolute(P, t):
    pr = P.res.spec["reference"]["pressure"]
    return pair((lambda p: p * P.mat.get("rho", 1.0) + pr) if P.res.mode == "inc" else (lambda p: p), P.raw("p", t))


@q("p", "压力（相对）", "Pa", 1, "v", "压力", fluid, True)
def _(P, t):
    if P.res.mode == "inc":
        return pair(lambda p: p * P.mat.get("rho", 1.0), P.raw("p", t))
    return pair(lambda p: p - P.res.spec["reference"]["pressure"], P.raw("p", t))


q("pabs", "绝对压力", "Pa", 1, "v", "压力", fluid)(absolute)
q("pdyn", "动压", "Pa", 1, "v", "压力", fluid)(lambda P, t: pair(lambda u, r: 0.5 * r * (u**2).sum(1), P.raw("U", t), rho(P, t)))


@q("ptot", "总压（相对）", "Pa", 1, "v", "压力", fluid, True)
def _(P, t):
    if comp(P):
        pr, g = P.res.spec["reference"]["pressure"], gamma(P)
        return pair(lambda p, m: (p + pr) * (1 + (g - 1) / 2 * m**2) ** (g / (g - 1)) - pr, P.get("p", t), P.get("Mach", t))
    return pair(lambda p, d: p + d, P.get("p", t), P.get("pdyn", t))


def _over(P, x):
    U0, r0 = P._ref()
    return pair(lambda p: p / (0.5 * r0 * U0**2), x)


q("Cp", "压力系数", "", 1, "v", "压力", ref, True)(lambda P, t: _over(P, P.get("p", t)))
q("Cpt", "总压系数", "", 1, "v", "压力", ref, True)(lambda P, t: _over(P, P.get("ptot", t)))


# ---------------------------------------------------------------- 速度
def tensor(P, t):
    """速度梯度 G[i, j] = ∂U_j/∂x_i。"""
    return P._keep(("gradU", t), lambda: P.grad(P.raw("U", t), t))


def spin(G):
    return np.stack([G[:, 1, 2] - G[:, 2, 1], G[:, 2, 0] - G[:, 0, 2], G[:, 0, 1] - G[:, 1, 0]], 1)


def sym(G):
    return (G + G.transpose(0, 2, 1)) / 2


def shear(P, t):
    """应变率大小 √(2S:S)。"""
    return np.sqrt(2 * (sym(tensor(P, t)) ** 2).sum((1, 2)))


q("U", "速度", "m/s", 3, "v", "速度", fluid)(lambda P, t: P.raw("U", t))


@q("Mach", "马赫数", "", 1, "v", "速度", comp)
def _(P, t):
    return pair(lambda u, a: np.linalg.norm(u, axis=1) / a, P.raw("U", t), P.get("a", t))


@q("angle", "速度方向角", "°", 1, "v", "速度", plane, True)
def _(P, t):
    return pair(lambda u: np.degrees(np.arctan2(u[:, 1], u[:, 0])), P.raw("U", t))


@q("psi", "流函数", "m²/s", 1, "v", "速度", lambda P: plane(P) and P.has("phi"), True)
def _(P, t):
    v = P.stream(t)
    M = P.M
    f, k = P.front_points()
    n = len(M["owner"])
    ni = len(M["neighbour"])
    s, c = np.bincount(f, v[k], n), np.bincount(f, minlength=n)       # 每个面正面上的两个点的平均
    m = c > 0
    own = np.r_[M["owner"], M["neighbour"]]
    g = np.r_[np.arange(n), np.arange(ni)]
    g, own = g[m[g]], own[m[g]]
    w = np.where(m, s / np.maximum(c, 1), 0)
    a = np.bincount(own, w[g], P.cells) / np.maximum(np.bincount(own, minlength=P.cells), 1)
    b = np.where(m[ni:], w[ni:], a[M["owner"][ni:]])
    return a, b


def _spin(P, t):
    """绕第一个旋转区的轴分解速度：(径向, 切向, 轴向)。"""
    z = P.res.spec["rotating"][0]
    n, o = np.asarray(z["axis"], float), np.asarray(z["center"], float) * P.res.scale
    n = n / np.linalg.norm(n)

    def cut(u, x):
        d = x - o
        d = d - (d @ n)[:, None] * n
        e = d / np.maximum(np.linalg.norm(d, axis=1, keepdims=True), 1e-300)
        return np.stack([(u * e).sum(1), (u * np.cross(n, e)).sum(1), u @ n], 1)
    fc, _, cc, _ = P.geo(t)
    a, b = P.raw("U", t)
    return cut(a, cc), cut(b, fc[len(P.M["neighbour"]):])


spun = lambda P: fluid(P) and bool(P.res.spec.get("rotating")) and P.res.dim != "axi"
for _i, (_n, _l) in enumerate((("Ur", "径向速度（绕旋转轴）"), ("Ut", "切向速度（绕旋转轴）"), ("Ua", "轴向速度（沿旋转轴）"))):
    q(_n, _l, "m/s", 1, "v", "速度", spun, True)(lambda P, t, i=_i: pair(lambda v: v[:, i], P._keep(("spin", t), lambda: _spin(P, t))))
q("vorticity", "涡量", "1/s", 3, "v", "速度", fluid)(lambda P, t: cellwise(P, spin(tensor(P, t))))
q("strain", "应变率", "1/s", 1, "v", "速度", fluid)(lambda P, t: cellwise(P, shear(P, t)))
q("helicity", "螺旋度", "m/s²", 1, "v", "速度", lambda P: fluid(P) and P.res.dim == "3d", True)(lambda P, t: cellwise(P, (P.raw("U", t)[0] * spin(tensor(P, t))).sum(1)))


@q("Q", "Q 准则", "1/s²", 1, "v", "速度", fluid, True)
def _(P, t):
    G = tensor(P, t)
    return cellwise(P, 0.5 * ((spin(G) ** 2).sum(1) / 2 - (sym(G) ** 2).sum((1, 2))))


@q("lambda2", "λ2 准则（负值是涡核）", "1/s²", 1, "v", "速度", lambda P: fluid(P) and P.res.dim == "3d", True)
def _(P, t):
    G = tensor(P, t)
    S, W = sym(G), (G - G.transpose(0, 2, 1)) / 2
    return cellwise(P, np.linalg.eigvalsh(S @ S + W @ W)[:, 1])


# ---------------------------------------------------------------- 温度和热量
q("T", "温度", "℃", 1, "v", "温度和热量", hot)(lambda P, t: pair(lambda T: T - 273.15, P.raw("T", t)))
q("Ttot", "总温", "℃", 1, "v", "温度和热量", comp)(lambda P, t: pair(lambda T, m: T * (1 + (gamma(P) - 1) / 2 * m**2) - 273.15, P.raw("T", t), P.get("Mach", t)))
q("enthalpy", "焓（以参考温度为零点）", "J/kg", 1, "v", "温度和热量", lambda P: hot(P) and P.mat.get("cp"), True)(lambda P, t: pair(lambda T: P.mat["cp"] * (T - P.res.spec["reference"]["temperature"]), P.raw("T", t)))


@q("entropy", "熵（以参考状态为零点）", "J/(kg·K)", 1, "v", "温度和热量", comp, True)
def _(P, t):
    s, R = P.res.spec["reference"], R_GAS / P.mat.get("W", 0.02896)
    return pair(lambda T, p: P.mat["cp"] * np.log(np.maximum(T, 1) / s["temperature"]) - R * np.log(np.maximum(p, 1) / max(s["pressure"], 1.0)), P.raw("T", t), P.raw("p", t))


@q("qv", "导热热流密度", "W/m²", 3, "v", "温度和热量", lambda P: hot(P) and P.mat.get("k"))
def _(P, t):
    k = P.get("kappaEff", t)[0] if turb(P) else conductivity(P, t)[0]
    return cellwise(P, -k[:, None] * P.grad(P.raw("T", t), t))


# ---------------------------------------------------------------- 湍流
def omega(P, t):
    if P.has("omega"):
        return P.raw("omega", t)
    return pair(lambda e, k: e / (0.09 * np.maximum(k, 1e-30)), P.raw("epsilon", t), P.raw("k", t))


def epsilon(P, t):
    if P.has("epsilon"):
        return P.raw("epsilon", t)
    return pair(lambda w, k: 0.09 * w * k, P.raw("omega", t), P.raw("k", t))


q("k", "湍动能", "m²/s²", 1, "v", "湍流", lambda P: fluid(P) and P.has("k"))(lambda P, t: P.raw("k", t))
q("omega", "比耗散率 ω", "1/s", 1, "v", "湍流", rate)(omega)
q("epsilon", "耗散率 ε", "m²/s³", 1, "v", "湍流", rate)(epsilon)
q("nut", "湍流黏度（运动）", "m²/s", 1, "v", "湍流", turb)(lambda P, t: P.raw("nut", t))
q("mut", "湍流黏度（动力）", "Pa·s", 1, "v", "湍流", turb)(lambda P, t: pair(lambda n, r: n * r, P.raw("nut", t), rho(P, t)))
q("muEff", "有效黏度（分子 + 湍流）", "Pa·s", 1, "v", "湍流", turb)(lambda P, t: pair(lambda a, b: a + b, mu(P, t), P.get("mut", t)))
q("nutRatio", "湍流黏度比 μt/μ", "", 1, "v", "湍流", turb)(lambda P, t: pair(lambda a, b: a / np.maximum(b, 1e-300), P.get("mut", t), mu(P, t)))
q("TI", "湍流强度（对参考速度）", "%", 1, "v", "湍流", lambda P: eddy(P) and ref(P))(lambda P, t: pair(lambda k: 100 * np.sqrt(np.maximum(k, 0) * 2 / 3) / P._ref()[0], P.raw("k", t)))
q("Lt", "湍流长度尺度", "m", 1, "v", "湍流", rate)(lambda P, t: pair(lambda k, w: np.sqrt(np.maximum(k, 0)) / (0.09**0.25 * np.maximum(w, 1e-30)), P.raw("k", t), omega(P, t)))
q("Ret", "湍流雷诺数 k²/(νε)", "", 1, "v", "湍流", rate)(lambda P, t: pair(lambda k, e, n: k**2 / np.maximum(n * e, 1e-300), P.raw("k", t), epsilon(P, t), P.get("nu", t)))
q("Rey", "壁面距离雷诺数 √k·y/ν", "", 1, "v", "湍流", lambda P: eddy(P) and P.walls())(lambda P, t: pair(lambda k, y, n: np.sqrt(np.maximum(k, 0)) * y / n, P.raw("k", t), P.get("dist", t), P.get("nu", t)))
q("Gk", "湍动能生成率", "W/m³", 1, "v", "湍流", turb)(lambda P, t: cellwise(P, P.get("mut", t)[0] * shear(P, t) ** 2))


@q("R", "雷诺应力（除以密度）", "m²/s²", 6, "v", "湍流", lambda P: fluid(P) and P.has("R") or eddy(P))
def _(P, t):
    if P.has("R"):
        return P.raw("R", t)
    G, k, n = tensor(P, t), P.raw("k", t)[0], P.raw("nut", t)[0]
    S = sym(G)
    d = 2 / 3 * k + 2 / 3 * n * np.trace(G, axis1=1, axis2=2)
    a = np.stack([d * (i == j) - 2 * n * S[:, i, j] for i, j in ((0, 0), (0, 1), (0, 2), (1, 1), (1, 2), (2, 2))], 1)
    return cellwise(P, a)


@q("kappaEff", "有效导热系数（分子 + 湍流）", "W/(m·K)", 1, "v", "湍流", lambda P: turb(P) and hot(P) and P.mat.get("k"))
def _(P, t):
    c = P.mat["cp"]
    if P.has("alphat"):
        return pair(lambda k, a: k + c * a, conductivity(P, t), P.raw("alphat", t))
    pt = (P.res.spec.get("turbulence") or {}).get("prandtl", 0.85)
    return pair(lambda k, m: k + c * m / pt, conductivity(P, t), P.get("mut", t))


@q("eta", "柯尔莫哥洛夫尺度", "m", 1, "v", "湍流", rate)
def _(P, t):
    return pair(lambda n, e: (n**3 / np.maximum(e, 1e-30)) ** 0.25, P.get("nu", t), epsilon(P, t))


@q("kRes", "解析的湍动能（脉动速度）", "m²/s²", 1, "v", "时间平均", lambda P: fluid(P) and P.has("UPrime2Mean"))
def _(P, t):
    return pair(lambda r: (r[:, 0] + r[:, 3] + r[:, 5]) / 2, P.raw("UPrime2Mean", t))


@q("kRatio", "解析湍动能的占比（大涡模拟应大于 0.8）", "", 1, "v", "时间平均", lambda P: fluid(P) and P.has("UPrime2Mean") and P.has("k") and les(P))
def _(P, t):
    return pair(lambda a, b: a / np.maximum(a + b, 1e-30), P.get("kRes", t), P.raw("k", t))


# ---------------------------------------------------------------- 壁面
def _tau(P, t):                                                       # OpenFOAM 的符号是流体受到的力，这里换成壁面受到的力
    return None, -P.raw("wallShearStress", t)[1] * (P.mat.get("rho", 1.0) if P.res.mode == "inc" else 1.0)


stress = lambda P: P.has("wallShearStress")
q("yPlus", "y+", "", 1, "s", "壁面", lambda P: P.has("yPlus"))(lambda P, t: (None, P.raw("yPlus", t)[1]))
q("tau", "壁面剪应力", "Pa", 3, "s", "壁面", stress)(_tau)
q("Cf", "表面摩擦系数", "", 1, "s", "壁面", lambda P: stress(P) and ref(P))(lambda P, t: (None, np.linalg.norm(_tau(P, t)[1], axis=1) / (0.5 * P._ref()[1] * P._ref()[0] ** 2)))
q("utau", "摩擦速度", "m/s", 1, "s", "壁面", stress)(lambda P, t: (None, np.sqrt(np.linalg.norm(_tau(P, t)[1], axis=1) / rho(P, t)[1])))


@q("yStar", "y*", "", 1, "s", "壁面", lambda P: eddy(P) and P.walls())
def _(P, t):
    ni = len(P.M["neighbour"])
    o = P.M["owner"][ni:]
    return None, 0.09**0.25 * np.sqrt(np.maximum(P.raw("k", t)[0][o], 0)) * P.first(t) / P.get("nu", t)[0][o]


q("q", "壁面热流（进入为正）", "W/m²", 1, "s", "壁面", flux, True)(lambda P, t: (None, P.raw("wallHeatFlux", t)[1]))


film = lambda P: fluid(P) and flux(P) and P.res.refs(P)["T"] is not None


@q("h", "换热系数（以参考温度为准）", "W/(m²·K)", 1, "s", "壁面", film, True)
def _(P, t):
    d = P.raw("T", t)[1] - 273.15 - P.res.refs(P)["T"]
    w = P.raw("wallHeatFlux", t)[1]
    return None, np.where(np.abs(d) > 0.05, w / np.where(np.abs(d) > 0.05, d, 1), 0.0)


length = lambda P: P.res.refs(P)["L"] * P.res.scale
q("Nu", "努塞尔数（以参考长度为准）", "", 1, "s", "壁面", lambda P: film(P) and length(P) and P.mat.get("k"), True)(lambda P, t: (None, P.get("h", t)[1] * length(P) / P.mat["k"]))
q("St", "斯坦顿数", "", 1, "s", "壁面", lambda P: film(P) and ref(P) and P.mat.get("cp"), True)(lambda P, t: (None, P.get("h", t)[1] / (P._ref()[1] * P._ref()[0] * P.mat["cp"])))


# ---------------------------------------------------------------- 网格
for i, c in enumerate("xyz"):
    q(c, f"{c} 坐标", "几何单位", 1, "v", "网格", (lambda P: P.res.dim == "3d") if c == "z" else always, True)(lambda P, t, i=i: (P.geo(t)[2][:, i] / P.res.scale, P.geo(t)[0][len(P.M["neighbour"]):, i] / P.res.scale))


@q("vol", "单元体积", "m³", 1, "v", "网格", always)
def _(P, t):
    return cellwise(P, np.abs(P.geo(t)[3]))


@q("size", "单元尺寸", "几何单位", 1, "v", "网格", always)
def _(P, t):
    V = np.abs(P.geo(t)[3])
    if P.res.dim == "2d":
        return cellwise(P, np.sqrt(V / max(np.ptp(P.M["points"][:, 2]), 1e-300)) / P.res.scale)
    return cellwise(P, np.cbrt(V) / P.res.scale)


@q("dist", "到壁面的距离", "m", 1, "v", "网格", lambda P: fluid(P) and P.walls())
def _(P, t):
    return P.distance(t)


@q("nonOrtho", "网格非正交角", "°", 1, "v", "网格", always)
def _(P, t):
    fc, S, c, _ = P.geo(t)
    own, nei = P.M["owner"], P.M["neighbour"]
    ni = len(nei)
    d = c[nei] - c[own[:ni]]
    a = np.degrees(np.arccos(np.clip(np.einsum("ij,ij->i", d, S[:ni]) / np.maximum(np.linalg.norm(d, axis=1) * np.linalg.norm(S[:ni], axis=1), 1e-300), -1, 1)))
    out = np.zeros(P.cells)
    np.maximum.at(out, own[:ni], a), np.maximum.at(out, nei, a)
    return cellwise(P, out)


@q("skew", "网格扭曲度", "", 1, "v", "网格", always)
def _(P, t):
    fc, S, c, _ = P.geo(t)
    own, nei = P.M["owner"], P.M["neighbour"]
    ni = len(nei)
    d = c[nei] - c[own[:ni]]
    n = S[:ni]
    x = fc[:ni] - c[own[:ni]]
    s = np.einsum("ij,ij->i", n, x) / np.where(np.abs(np.einsum("ij,ij->i", n, d)) > 1e-300, np.einsum("ij,ij->i", n, d), 1e-300)
    a = np.linalg.norm(x - s[:, None] * d, axis=1) / np.maximum(np.linalg.norm(d, axis=1), 1e-300)
    out = np.zeros(P.cells)
    np.maximum.at(out, own[:ni], a), np.maximum.at(out, nei, a)
    return cellwise(P, out)


@q("aspect", "网格长宽比", "", 1, "v", "网格", always)
def _(P, t):
    _, S, _, V = P.geo(t)
    own, nei = P.M["owner"], P.M["neighbour"]
    hide = np.zeros(len(own), bool)
    if P.res.dim != "3d":                                             # 二维只看平面里的两个方向
        for b in P.M["patches"].values():
            if b["type"] in ("empty", "wedge"):
                hide[b["start"]: b["start"] + b["n"]] = True
    A = np.where(hide[:, None], 0, np.abs(S))
    s = np.stack([np.bincount(own, A[:, i], P.cells) + np.bincount(nei, A[: len(nei), i], P.cells) for i in range(3)], 1)
    s = np.sort(s, 1)
    r = s[:, 2] / np.maximum(s[:, 1 if P.res.dim != "3d" else 0], 1e-300)
    if P.res.dim == "3d":
        r = np.maximum(r, s.sum(1) / 6 / np.maximum(np.abs(V), 1e-300) ** (2 / 3))
    return cellwise(P, np.minimum(r, 1e6))


@q("Rec", "网格雷诺数", "", 1, "v", "网格", fluid)
def _(P, t):
    return pair(lambda u, d, n: np.linalg.norm(u, axis=1) * d * P.res.scale / np.maximum(n, 1e-300), P.raw("U", t), P.get("size", t), P.get("nu", t))


@q("Co", "库朗数", "", 1, "v", "网格", lambda P: fluid(P) and P.has("phi") and P.res.dt)
def _(P, t):
    a, b = P._keep(("phi", t), lambda: P.phi(t))
    m = P.M
    f = np.abs(np.r_[a, np.concatenate([b[n] if b.get(n) is not None and len(b[n]) == w["n"] else np.zeros(w["n"]) for n, w in m["patches"].items()] or [np.zeros(0)])])
    s = np.bincount(m["owner"], f, P.cells) + np.bincount(m["neighbour"], f[: len(m["neighbour"])], P.cells)
    r = rho(P, t)[0] if P.res.mode != "inc" else 1.0
    return cellwise(P, 0.5 * s / np.maximum(np.abs(P.geo(t)[3]) * r, 1e-300) * P.res.dt)


# ---------------------------------------------------------------- 时间平均（设置里写了 average_from 才有）
def _mean(name, f, label, unit, n, conv, signed=False):
    q(name, label, unit, n, "v", "时间平均", lambda P: P.has(f), signed)(lambda P, t: pair(lambda a: conv(P, a), P.raw(f, t)))


_k = lambda P: P.mat.get("rho", 1.0) if P.res.mode == "inc" else 1.0
_mean("UMean", "UMean", "平均速度", "m/s", 3, lambda P, a: a)
_mean("pMean", "pMean", "平均压力（相对）", "Pa", 1, lambda P, a: a * _k(P) if P.res.mode == "inc" else a - P.res.spec["reference"]["pressure"], True)
_mean("TMean", "TMean", "平均温度", "℃", 1, lambda P, a: a - 273.15)
_mean("URMS", "UPrime2Mean", "速度脉动均方根", "m/s", 1, lambda P, a: np.sqrt(np.maximum(a[:, 0] + a[:, 3] + a[:, 5], 0)))
_mean("pRMS", "pPrime2Mean", "压力脉动均方根", "Pa", 1, lambda P, a: np.sqrt(np.maximum(a, 0)) * _k(P))
_mean("UPrime2Mean", "UPrime2Mean", "解析的雷诺应力（除以密度）", "m²/s²", 6, lambda P, a: a)

# ---------------------------------------------------------------- 固体力学（由 Struct 自己算，这里只登记名字）
_no = lambda P: False
for _n, _l, _u, _w, _g, _s in (
        ("disp", "位移", "mm", 3, "应变和变形", False), ("mises", "米塞斯应力", "MPa", 1, "应力", False), ("s1", "第一主应力", "MPa", 1, "应力", True), ("s2", "第二主应力", "MPa", 1, "应力", True), ("s3", "第三主应力", "MPa", 1, "应力", True),
        ("tresca", "第三强度应力（s1 − s3）", "MPa", 1, "应力", False), ("tmax", "最大剪应力", "MPa", 1, "应力", False), ("hyd", "静水应力（平均正应力）", "MPa", 1, "应力", True), ("triax", "应力三轴度", "", 1, "应力", True), ("sf", "安全系数（对屈服）", "", 1, "应力", False),
        ("sxx", "应力 xx", "MPa", 1, "应力", True), ("syy", "应力 yy", "MPa", 1, "应力", True), ("szz", "应力 zz", "MPa", 1, "应力", True), ("sxy", "应力 xy", "MPa", 1, "应力", True), ("syz", "应力 yz", "MPa", 1, "应力", True), ("szx", "应力 zx", "MPa", 1, "应力", True),
        ("peeq", "等效塑性应变", "", 1, "应变和变形", False), ("exx", "应变 xx", "", 1, "应变和变形", True), ("eyy", "应变 yy", "", 1, "应变和变形", True), ("ezz", "应变 zz", "", 1, "应变和变形", True), ("exy", "剪应变 xy（张量分量）", "", 1, "应变和变形", True), ("eyz", "剪应变 yz（张量分量）", "", 1, "应变和变形", True),
        ("ezx", "剪应变 zx（张量分量）", "", 1, "应变和变形", True), ("e1", "第一主应变", "", 1, "应变和变形", True), ("e3", "第三主应变", "", 1, "应变和变形", True), ("eeq", "等效应变（米塞斯）", "", 1, "应变和变形", False), ("sed", "应变能密度", "J/m³", 1, "应变和变形", False)):
    q(_n, _l, _u, _w, "v", _g, _no, _s)(None)

FIELDS = {k: (v.label, v.unit, v.n, v.where) for k, v in ALL.items()}
ORDER = {k: i for i, k in enumerate(ALL)}
REFS = {"Cp": ["U", "rho"], "Cpt": ["U", "rho"], "Cf": ["U", "rho"], "TI": ["U"], "h": ["T"], "Nu": ["T", "L"], "St": ["U", "rho", "T"]}      # 算这些系数用到哪几个参考值
