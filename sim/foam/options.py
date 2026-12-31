"""求解设置里可以选的东西：湍流模型、数值格式、算法。界面的下拉框、给 AI 的说明、检查和写文件都用这一份。

写法参照 Fluent 的叫法，实际用的是 OpenFOAM v2512 里对应的实现。
"""
from __future__ import annotations

from collections import namedtuple

from ..config import SimError

# ---------------------------------------------------------------- 湍流模型
# fields：要解的量；wall：high 用壁面函数（y+ 30 以上），low 必须解析到壁面（y+ 约 1），any 都可以；inc：只有不可压版本
Model = namedtuple("Model", "label group about fields wall les inc")


def _m(label, group, about, fields, wall="any", les=False, inc=False):
    return Model(label, group, about, fields.split(), wall, les, inc)


RAS1, RAS2, LOW, TRANS, RSM, HYBRID, DES, LES_, DNS = "一方程", "两方程", "低雷诺数两方程", "转捩", "雷诺应力（RSM）", "尺度自适应", "分离涡（DES）", "大涡（LES）", "不用模型"
MODELS = {
    "laminar": _m("层流", DNS, "雷诺数低于转捩值的流动", ""),
    "DNS": _m("直接数值模拟（DNS）", DNS, "不加湍流模型，网格和时间步要细到能分辨最小的涡（y+ 小于 1，单元约为科尔莫戈罗夫尺度的几倍），必须三维瞬态，格式自动用中心差分", ""),
    "SpalartAllmaras": _m("Spalart–Allmaras", RAS1, "外流、机翼、附着流，算得快，分离区不准", "nuTilda"),
    "kEpsilon": _m("标准 k-ε", RAS2, "充分发展的内流，工程上最常用，分离和旋流不准", "k epsilon", "high"),
    "RNGkEpsilon": _m("RNG k-ε", RAS2, "有旋流、曲率的内流", "k epsilon", "high"),
    "realizableKE": _m("可实现 k-ε（Realizable）", RAS2, "射流、分离、旋流，比标准 k-ε 稳妥", "k epsilon", "high"),
    "ShihQuadraticKE": _m("Shih 二次非线性 k-ε", RAS2, "二次流、方管里的角涡", "k epsilon", "high", inc=True),
    "kOmega": _m("k-ω（Wilcox）", RAS2, "边界层、逆压梯度，对来流 ω 敏感", "k omega"),
    "kOmegaSST": _m("k-ω SST", RAS2, "默认。外流、内流、分离、传热都合适", "k omega"),
    "LaunderSharmaKE": _m("Launder–Sharma k-ε", LOW, "解析到壁面，低雷诺数和传热", "k epsilon", "low"),
    "LamBremhorstKE": _m("Lam–Bremhorst k-ε", LOW, "解析到壁面", "k epsilon", "low", inc=True),
    "LienLeschziner": _m("Lien–Leschziner k-ε", LOW, "解析到壁面，分离流", "k epsilon", "low", inc=True),
    "LienCubicKE": _m("Lien 三次非线性 k-ε", LOW, "解析到壁面，曲率和旋流", "k epsilon", "low", inc=True),
    "qZeta": _m("q-ζ", LOW, "解析到壁面，比 k-ε 容易收敛", "q zeta k epsilon", "low", inc=True),
    "kEpsilonPhitF": _m("k-ε-φt-f（v²-f 类）", LOW, "解析到壁面，分离、冲击射流和传热", "k epsilon phit f", "low"),
    "kOmegaSSTLM": _m("转捩 SST（γ-Reθ）", TRANS, "层流到湍流的转捩，叶片、翼型", "k omega ReThetat gammaInt", "low"),
    "kkLOmega": _m("转捩 k-kl-ω", TRANS, "旁路转捩，低湍流度来流", "kt kl omega", "low", inc=True),
    "LRR": _m("LRR 雷诺应力", RSM, "强旋流、二次流、各向异性，难收敛，先用 k-ε 的结果当初值更稳", "R epsilon", "high"),
    "SSG": _m("SSG 雷诺应力", RSM, "同上，压力应变项是二次的，旋流更好", "R epsilon", "high"),
    "EBRSM": _m("椭圆混合雷诺应力（EBRSM）", RSM, "解析到壁面的雷诺应力模型", "R epsilon f", "low", inc=True),
    "kOmegaSSTSAS": _m("SST-SAS", HYBRID, "分离区自动解析大涡，其余按 SST，适合钝体尾流", "k omega"),
    "SpalartAllmarasDES": _m("S-A DES", DES, "大范围分离，网格过密时会提前分离", "nuTilda", les=True),
    "SpalartAllmarasDDES": _m("S-A DDES", DES, "延迟分离涡，避免网格引起的提前分离", "nuTilda", les=True),
    "SpalartAllmarasIDDES": _m("S-A IDDES", DES, "边界层外层也能解析，网格要求更高", "nuTilda", les=True),
    "kOmegaSSTDES": _m("SST DES", DES, "大范围分离", "k omega", les=True),
    "kOmegaSSTDDES": _m("SST DDES", DES, "延迟分离涡，汽车、建筑、钝体绕流常用", "k omega", les=True),
    "kOmegaSSTIDDES": _m("SST IDDES", DES, "边界层外层也能解析", "k omega", les=True),
    "Smagorinsky": _m("Smagorinsky", LES_, "最基本的亚格子模型", "", les=True),
    "WALE": _m("WALE", LES_, "近壁行为正确，默认的大涡模型", "", les=True),
    "sigma": _m("σ 模型", LES_, "近壁和二维流动里亚格子粘度自动为零", "", les=True),
    "kEqn": _m("一方程亚格子", LES_, "解亚格子动能的输运方程", "k", les=True),
    "dynamicKEqn": _m("动态一方程亚格子", LES_, "系数随流场变化", "k", les=True),
    "dynamicLagrangian": _m("动态拉格朗日", LES_, "沿流线平均的动态系数，复杂几何", "flm fmm", les=True),
    "DeardorffDiffStress": _m("Deardorff 应力方程", LES_, "解亚格子应力的输运方程，计算量大", "R", les=True, inc=True),
}
ALIAS = {"sst": "kOmegaSST", "komega_sst": "kOmegaSST", "ke": "kEpsilon", "standardke": "kEpsilon", "rng": "RNGkEpsilon", "realizable": "realizableKE", "realizablekepsilon": "realizableKE", "sa": "SpalartAllmaras", "wilcox": "kOmega", "transition": "kOmegaSSTLM", "transitionsst": "kOmegaSSTLM", "gammaretheta": "kOmegaSSTLM", "v2f": "kEpsilonPhitF", "rsm": "SSG", "reynoldsstress": "SSG", "sas": "kOmegaSSTSAS",
         "les": "WALE", "des": "kOmegaSSTDDES", "ddes": "kOmegaSSTDDES", "iddes": "kOmegaSSTIDDES", "sades": "SpalartAllmarasDES", "saddes": "SpalartAllmarasDDES", "saiddes": "SpalartAllmarasIDDES", "none": "laminar", "directnumericalsimulation": "DNS"}
TURB = {**{k.lower(): k for k in MODELS}, **{k.replace("_", ""): v for k, v in ALIAS.items()}}
HIGHRE = {k for k, m in MODELS.items() if m.wall == "high"}           # 贴壁要用壁面函数，y+ 在 30 以上
LOWRE = {k for k, m in MODELS.items() if m.wall == "low"}             # 必须解析到壁面，y+ 在 1 左右
LES = {k for k, m in MODELS.items() if m.les}
WALLS = {
    "auto": ("自动", "网格细到 y+ 小于 4 时解析到壁面，否则用任何 y+ 都适用的 Spalding 壁面函数"),
    "low": ("解析到壁面", "不用壁面函数，要求 y+ 约 1，边界层 15 层以上"),
    "spalding": ("Spalding 统一壁面函数", "y+ 从 1 到 300 都能用"),
    "standard": ("标准壁面函数", "对数律，按 k 计算，要求 y+ 30 到 300"),
    "velocity": ("按速度的对数律", "不用 k，适合 Spalart–Allmaras 和大涡模拟"),
    "blended": ("Menter 混合壁面函数", "粘性底层和对数层平滑过渡"),
}
DELTAS = {"cubeRootVol": "单元体积的立方根", "maxDeltaxyz": "单元最长边", "maxDeltaxyzCubeRoot": "两者结合", "vanDriest": "加壁面衰减（van Driest）", "smooth": "光滑过渡", "DeltaOmegaTilde": "按涡量方向（分离剪切层更快失稳）", "IDDESDelta": "IDDES 专用"}
NUT = {"spalding": "nutUSpaldingWallFunction", "standard": "nutkWallFunction", "velocity": "nutUWallFunction", "blended": "nutUBlendedWallFunction", "low": "nutLowReWallFunction"}

# ---------------------------------------------------------------- 数值格式：名字 -> (说明, OpenFOAM 的写法)。{g} 换成梯度，V 结尾的写法只用于速度
CONV = {
    "upwind": ("一阶迎风（向后差分）", "upwind", "最稳，数值耗散大，发散时先用它"),
    "linearUpwind": ("二阶迎风", "linearUpwind {g}", "默认。精度和稳定兼顾"),
    "linear": ("二阶中心差分", "linear", "没有数值耗散，大涡和直接模拟用；网格粗时会振荡"),
    "limitedLinear": ("有界中心差分", "limitedLinear 1", "中心差分加限制器，不会越界"),
    "LUST": ("混合中心差分（LUST）", "LUST {g}", "四分之三中心差分加四分之一二阶迎风，大涡和分离涡默认"),
    "QUICK": ("QUICK（三阶）", "QUICK", "结构网格上精度高"),
    "MUSCL": ("MUSCL", "MUSCL", "有间断和陡梯度时"),
    "vanLeer": ("van Leer 限制器", "vanLeer", "TVD，有界"),
    "vanAlbada": ("van Albada 限制器", "vanAlbada", "TVD，光滑"),
    "Minmod": ("Minmod 限制器", "Minmod", "TVD，最耗散也最稳"),
    "SuperBee": ("SuperBee 限制器", "SuperBee", "TVD，间断最锐"),
    "UMIST": ("UMIST 限制器", "UMIST", "TVD，有界的 QUICK"),
    "OSPRE": ("OSPRE 限制器", "OSPRE", "TVD，光滑"),
    "Gamma": ("Gamma", "Gamma 1", "有界的中心差分和迎风混合"),
    "SFCD": ("自滤波中心差分（SFCD）", "SFCD", "滤掉格点振荡的中心差分"),
    "cubic": ("四阶中心差分", "cubic", "只在很均匀的网格上用，容易发散"),
    "filteredLinear2": ("滤波中心差分", "filteredLinear2 0.2 0.05", "只在出现格点振荡的地方加一点迎风"),
    "midPoint": ("中点插值", "midPoint", "不按距离加权的中心差分"),
    "downwind": ("一阶顺风（向前差分）", "downwind", "通常不稳定，只作对比用"),
}
VECTOR = {"limitedLinear": "limitedLinearV 1", "QUICK": "QUICKV", "MUSCL": "MUSCLV", "vanLeer": "vanLeerV", "vanAlbada": "vanAlbadaV", "Minmod": "MinmodV", "SuperBee": "SuperBeeV", "UMIST": "UMISTV", "OSPRE": "OSPREV", "Gamma": "GammaV 1", "SFCD": "SFCDV"}
TIME = {
    "steadyState": ("稳态", "steadyState", "不含时间项"),
    "Euler": ("一阶隐式（欧拉，向后差分）", "Euler", "最稳，时间上有耗散"),
    "backward": ("二阶隐式（向后差分）", "backward", "默认的瞬态格式"),
    "bounded": ("有界二阶隐式", "bounded backward", "标量不越界，可压缩流动用"),
    "CrankNicolson": ("Crank–Nicolson（二阶，中心差分）", "CrankNicolson 0.9", "耗散最小，0.9 是为了稳定留的余量"),
}
GRAD = {
    "gauss": ("格林-高斯，按单元（Green-Gauss Cell Based）", "Gauss linear", "默认，六面体为主的网格够用"),
    "node": ("格林-高斯，按节点（Green-Gauss Node Based）", "Gauss pointLinear", "歪斜的四面体网格更准，慢一些"),
    "leastSquares": ("最小二乘（Least Squares Cell Based）", "leastSquares", "多面体、四面体网格更准"),
    "leastSquaresPoint": ("最小二乘，用节点相邻的单元", "pointCellsLeastSquares", "用的邻居最多"),
    "fourth": ("四阶", "fourth", "只用于均匀结构网格"),
}
LIMITER = {
    "auto": ("自动", "湍流计算限制速度和湍流量的梯度，层流不限制"),
    "none": ("不限制", ""),
    "cell": ("按单元限制", "cellLimited {g} {c}"),
    "cellMD": ("按单元、分方向限制", "cellMDLimited {g} {c}"),
    "face": ("按面限制", "faceLimited {g} {c}"),
    "faceMD": ("按面、分方向限制", "faceMDLimited {g} {c}"),
    "venkatakrishnan": ("Venkatakrishnan", "cellLimited<Venkatakrishnan> {g} {c}"),
}
NORMAL = {
    "auto": ("自动", "", "按网格的非正交程度选"),
    "corrected": ("完全修正", "corrected", "非正交角 50° 以下"),
    "limited": ("限制修正 0.5", "limited corrected 0.5", "非正交角 50° 到 70°"),
    "limited33": ("限制修正 0.33", "limited corrected 0.33", "非正交角 70° 以上"),
    "uncorrected": ("不修正", "uncorrected", "最稳，非正交网格上只有一阶"),
    "orthogonal": ("按正交网格", "orthogonal", "只用于正交网格"),
}
ALGO = {
    "auto": ("自动", "稳态不可压用 SIMPLEC，可压缩用 SIMPLE；瞬态按时间步大小选 PISO 或 PIMPLE"),
    "simple": ("SIMPLE", "稳态，压力 0.3、速度 0.7 松弛"),
    "simplec": ("SIMPLEC", "稳态，压力不用松弛，收敛快；非正交角 70° 以上的网格上压力松弛用 0.3"),
    "piso": ("PISO", "瞬态，库朗数小于 1"),
    "pimple": ("PIMPLE", "瞬态，每步反复迭代，时间步可以大"),
}
SOLVER = {
    "pressure": ("压力基", "默认。不可压和一般可压缩流动，马赫数 0 到 1 左右"),
    "density": ("密度基", "激波、超音速、高超音速。中心迎风格式（Kurganov），稳态用当地时间步推进"),
}
FLUX = {"Kurganov": ("Kurganov–Noelle–Petrova", "默认，耗散较小"), "Tadmor": ("Kurganov–Tadmor", "更稳，耗散较大")}
TVD = ("upwind", "vanLeer", "vanAlbada", "Minmod", "SuperBee", "MUSCL", "UMIST", "OSPRE", "limitedLinear", "Gamma", "linear")     # 密度基求解器重构界面值可以用的
KEYS = {"convection": CONV, "turbulence_convection": CONV, "energy_convection": CONV, "gradient": GRAD, "limiter": LIMITER, "normal": NORMAL, "coupling": ALGO}


def _key(v):
    return str(v).lower().replace("-", "").replace("_", "").replace(" ", "")


WORDS = {**{k: {_key(n): n for n in d} for k, d in {"conv": CONV, "time": TIME, "grad": GRAD, "limiter": LIMITER, "normal": NORMAL, "algo": ALGO}.items()}}
for _a, _b in (("first", "upwind"), ("firstorder", "upwind"), ("firstorderupwind", "upwind"), ("second", "linearUpwind"), ("secondorder", "linearUpwind"), ("secondorderupwind", "linearUpwind"), ("central", "linear"), ("centraldifferencing", "linear"), ("boundedcentral", "limitedLinear"), ("boundedcentraldifferencing", "limitedLinear"), ("thirdordermuscl", "MUSCL")):
    WORDS["conv"][_a] = _b
for _a, _b in (("first", "Euler"), ("firstorderimplicit", "Euler"), ("second", "backward"), ("secondorderimplicit", "backward"), ("boundedbackward", "bounded"), ("boundedsecondorderimplicit", "bounded"), ("cn", "CrankNicolson"), ("steady", "steadyState")):
    WORDS["time"][_a] = _b
for _a, _b in (("gausslinear", "gauss"), ("greengausscellbased", "gauss"), ("cellbased", "gauss"), ("greengaussnodebased", "node"), ("nodebased", "node"), ("pointlinear", "node"), ("leastsquarescellbased", "leastSquares")):
    WORDS["grad"][_a] = _b


def _no(text):
    raise SimError(text)


def pick(kind, v, where):
    """把用户写的名字对上选项。OpenFOAM 的原样写法（带空格的，如 "limitedLinear 0.5"）也接受。"""
    if v is None:
        return None
    q = WORDS[kind].get(_key(v))
    if q:
        return q
    if kind in ("conv", "time", "grad", "normal") and " " in str(v).strip() and not set(str(v)) & set(";{}\"'#$\n"):
        return str(v).strip()
    raise SimError(f"{where} 不认识 {v}。可以选：{'、'.join(dict(conv=CONV, time=TIME, grad=GRAD, limiter=LIMITER, normal=NORMAL, algo=ALGO)[kind])}" + ("；也可以写 OpenFOAM 的原样写法，如 \"limitedLinear 0.5\"" if kind == "conv" else ""))


def conv(name, vector, g, bounded):
    """对流格式 -> fvSchemes 里的一行。"""
    if name not in CONV:                                              # 用户写的 OpenFOAM 原样写法
        t = name.replace("{g}", g)
        t = t[len("bounded "):] if t.startswith("bounded ") else t
        return bounded + (t if t.startswith("Gauss ") else f"Gauss {t}")
    return bounded + "Gauss " + (VECTOR.get(name) if vector and name in VECTOR else CONV[name][1].format(g=g))


def grad(name):
    return GRAD[name][1] if name in GRAD else name


def limited(kind, g, c=1):
    return g if kind in ("none", "auto") else LIMITER[kind][1].format(g=g, c=c)


def catalog() -> dict:
    """给界面用的清单。"""
    pair = lambda d: [[k, v[0], v[2] if len(v) > 2 else v[1]] for k, v in d.items()]
    return {"models": [[k, m.label, m.group, m.about + ("（只有不可压）" if m.inc else ""), {"high": "y+ 30 以上", "low": "y+ 约 1", "any": ""}[m.wall] if m.group != DNS else ""] for k, m in MODELS.items()],
            "walls": [[k, *v] for k, v in WALLS.items()], "deltas": [[k, v, ""] for k, v in DELTAS.items()], "conv": pair(CONV), "time": pair(TIME), "grad": pair(GRAD), "limiter": [[k, v[0], v[1] if k in ("auto",) else ""] for k, v in LIMITER.items()], "normal": pair(NORMAL), "algo": [[k, *v] for k, v in ALGO.items()],
            "solver": [[k, *v] for k, v in SOLVER.items()], "flux": [[k, *v] for k, v in FLUX.items()], "tvd": list(TVD), "meshers": meshers()}


def meshers() -> list:
    """三维流体能选的网格方法，这台电脑上没有的不列。"""
    from ..mesh import cf, plan
    out = []
    for k, (label, app, about, _) in plan.MESHERS.items():
        try:
            if k in cf.APP and not plan.has(k):
                continue
        except (SimError, OSError):
            pass
        out.append([k, label, f"{app}。{about}"])
    return out


def numerics(n: dict, transient: bool) -> dict:
    """检查 numerics 里选的格式和算法，名字统一成上面清单里的。"""
    n = dict(n)
    q = _key(n.get("solver") or "pressure").replace("based", "").replace("基", "")
    n["solver"] = {"pressure": "pressure", "压力": "pressure", "density": "density", "密度": "density"}.get(q)
    if not n["solver"]:
        raise SimError("numerics.solver 是 pressure（压力基）或 density（密度基）")
    if "ddt" in n:                                                    # 以前的写法
        n.setdefault("time_scheme", n["ddt"])
        n.pop("ddt")
    for k, kind in (("convection", "conv"), ("turbulence_convection", "conv"), ("energy_convection", "conv"), ("gradient", "grad"), ("limiter", "limiter"), ("normal", "normal"), ("algorithm", "algo"), ("time_scheme", "time")):
        if n.get(k) in (None, "", "auto"):
            n.pop(k, None)
        else:
            n[k] = pick(kind, n[k], f"numerics.{k}")
    if n["solver"] == "density":
        for k in ("time_scheme", "algorithm"):
            if n.pop(k, None):
                raise SimError(f"密度基求解器的时间推进是固定的（瞬态用显式欧拉，稳态用当地时间步），不要写 numerics.{k}")
        if n.get("convection") and n["convection"] not in TVD:
            raise SimError(f"密度基求解器的 numerics.convection 可以选：{'、'.join(TVD)}")
        n["flux"] = next((k for k in FLUX if _key(k) == _key(n.get("flux") or "Kurganov")), None) or _no(f"numerics.flux 可以是 {'、'.join(FLUX)}")
    elif n.pop("flux", None):
        raise SimError("numerics.flux 只用于密度基求解器（numerics.solver: density）")
    t, a = n.get("time_scheme"), n.get("algorithm")
    if t and (t == "steadyState") == transient:
        raise SimError("numerics.time_scheme：" + ("瞬态计算不能用 steadyState" if transient else f"稳态计算没有时间格式，{t} 只用于瞬态。要瞬态就写 time: {{end: ...}}"))
    if a and (a in ("piso", "pimple")) != transient:
        raise SimError(f"numerics.algorithm：{ALGO[a][0]} 只用于{'稳态' if transient else '瞬态'}计算")
    return n


RELAX = {"p": "压力", "u": "速度", "turbulence": "湍流量", "energy": "能量", "rho": "密度"}


def relax(v, num) -> dict:
    """松弛系数：一个数（只管速度）或者按量分别给。返回 {p, u, turbulence, energy, rho} 里给了的。"""
    if v in (None, ""):
        return {}
    if not isinstance(v, dict):
        v = {"u": v}
    out = {}
    for k, x in v.items():
        q = {"p": "p", "p_rgh": "p", "pressure": "p", "u": "u", "velocity": "u", "momentum": "u", "k": "turbulence", "omega": "turbulence", "epsilon": "turbulence", "nutilda": "turbulence", "turbulence": "turbulence", "h": "energy", "e": "energy", "t": "energy", "energy": "energy", "rho": "rho", "density": "rho"}.get(str(k).lower())
        if not q:
            raise SimError(f"numerics.relax 不认识 {k}。可以写：{'、'.join(RELAX)}")
        x = num(x, f"numerics.relax.{k}")
        if not 0 < x <= 1:
            raise SimError(f"numerics.relax.{k} 应该在 0 到 1 之间")
        out[q] = x
    return out


def guide() -> str:
    """接在专题 methods 后面的清单，直接由上面的表生成。"""
    L = ["## 可以选的名字", "湍流模型："]
    by = {}
    for k, m in MODELS.items():
        by.setdefault(m.group, []).append(f"{k}（{m.label}：{m.about}{'；只有不可压' if m.inc else ''}{'；' + {'high': 'y+ 30 以上', 'low': 'y+ 约 1'}[m.wall] if m.wall != 'any' else ''}）" if m.group in (RAS1, RAS2, TRANS, RSM, HYBRID) else k + ("（只有不可压）" if m.inc else ""))
    L += [f"- {g}：{'、'.join(v)}" for g, v in by.items()]
    names = lambda d: "、".join(f"{k}（{v[0]}）" for k, v in d.items() if k != "auto")
    L += [f"turbulence.wall：auto、{names(WALLS)}", f"turbulence.delta（大涡的滤波尺度）：{'、'.join(DELTAS)}", f"convection、turbulence_convection、energy_convection：{names(CONV)}；也可以写 OpenFOAM 原样写法，如 \"limitedLinear 0.5\"",
          f"gradient：{names(GRAD)}", f"limiter：{names(LIMITER)}", f"normal：{names(NORMAL)}", f"time_scheme：{names(TIME)}"]
    return "\n".join(L)
