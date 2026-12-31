"""把仿真设置写成 OpenFOAM 算例。

流动：simpleFoam / pimpleFoam（不可压）、rhoSimpleFoam / rhoPimpleFoam（可压）
传热：chtMultiRegionSimpleFoam / chtMultiRegionFoam，每个部件一个区域，接触面隐式耦合
"""
from __future__ import annotations

import math
from pathlib import Path

import numpy as np

from .. import config, spec as S
from ..config import SimError, read_json
from . import options, runtime
from .files import Raw, read_mesh, write_dict

CMU = 0.09
DIM = {"U": "[0 1 -1 0 0 0 0]", "p": "[1 -1 -2 0 0 0 0]", "pk": "[0 2 -2 0 0 0 0]", "T": "[0 0 0 1 0 0 0]", "k": "[0 2 -2 0 0 0 0]", "omega": "[0 0 -1 0 0 0 0]", "epsilon": "[0 2 -3 0 0 0 0]", "nut": "[0 2 -1 0 0 0 0]", "nuTilda": "[0 2 -1 0 0 0 0]", "alphat": "[1 -1 -1 0 0 0 0]", "ReThetat": "[0 0 0 0 0 0 0]", "gammaInt": "[0 0 0 0 0 0 0]", "R": "[0 2 -2 0 0 0 0]", "q": "[0 1 -1 0 0 0 0]", "zeta": "[0 1 -2 0 0 0 0]", "phit": "[0 0 0 0 0 0 0]", "f": "[0 0 -1 0 0 0 0]", "kt": "[0 2 -2 0 0 0 0]", "kl": "[0 2 -2 0 0 0 0]", "flm": "[0 4 -4 0 0 0 0]", "fmm": "[0 4 -4 0 0 0 0]", "G": "[1 0 -3 0 0 0 0]", "I": "[1 0 -3 0 0 0 0]", "pointDisplacement": "[0 1 0 0 0 0 0]"}


def tnames(T) -> str:
    """湍流量的名字，用在求解设置的正则里：常见的几个，加上这个模型特有的。"""
    own = [f for f in (T.fields()[:-1] if T is not None else []) if f not in ("k", "omega", "epsilon", "nuTilda")]
    return "|".join(["k", "omega", "epsilon", "nuTilda", *own])


def uni(v):
    return Raw("uniform " + ("(" + " ".join(f"{x:.10g}" for x in v) + ")" if isinstance(v, (list, tuple, np.ndarray)) else f"{v:.10g}") + ";")


def fun(v, scale=1.0, offset=0.0):
    """常数或随时间变化的量 -> OpenFOAM 的 Function1。"""
    if isinstance(v, dict):
        if "table" in v:
            return Raw("table (" + " ".join(f"({t:.10g} {x * scale + offset:.10g})" for t, x in v["table"]) + ");")
        q = v["sine"]
        return Raw(f"sine; {{0}}Coeffs {{ frequency {q['frequency']:.10g}; amplitude {q['amplitude'] * scale:.10g}; scale 1; level {q['mean'] * scale + offset:.10g}; t0 {-q['phase'] / (2 * math.pi * q['frequency']):.10g}; }}")
    return Raw(f"constant {v * scale + offset:.10g};")


def field(case, rel, dim, internal, bcs, cls="volScalarField"):
    out = {"dimensions": Raw(dim + ";"), "internalField": internal if isinstance(internal, Raw) else uni(internal), "boundaryField": {}}
    for n, b in bcs.items():
        out["boundaryField"][n] = {k: (Raw(str(v).replace("{0}", k)) if isinstance(v, Raw) else v) for k, v in b.items()}
    put(case, rel, out, cls)


class Region:
    """一个网格区域（部件）的信息：边界、面积、法向、设置。"""

    def __init__(self, case: Path, info, spec, body):
        from ..mesh import plan
        self.name, self.reg = body["name"], plan.region_dir(spec, body["name"])
        self.body, self.kind, self.spec, self.info = body, body["kind"], spec, info
        self.mat = spec["_mat"][self.name]
        self.M = read_mesh(case / "计算" / "constant" / self.reg / "polyMesh")
        self.patches = self.M["patches"]
        self.types = {n: p["type"] for n, p in self.patches.items()}
        self.bc = {}
        iface = {plan.interface_patch(info, spec, self.name, f)[0]: f for f in plan.interfaces(info) if self.name in f.split("_to_")}
        for n in self.patches:
            if n in iface:
                self.bc[n] = {"type": "interface", "other": n.split("_to_")[1], **{k: v for k, v in (spec["boundaries"].get(iface[n]) or {}).items() if k != "type"}}
            elif self.types[n] in ("empty", "wedge"):
                self.bc[n] = {"type": self.types[n]}
            else:
                self.bc[n] = spec["boundaries"].get(n, {"type": "wall"})
        self.geo = {n: self._geo(n) for n in self.patches}
        self.yplus = None                                             # 按第一层网格厚度估计的 y+
        L = (((read_json(case / "网格" / "info.json") or {}).get("bodies") or {}).get(self.name) or {}).get("layers") or {}
        if self.kind == "fluid" and L.get("groups") and plan.reference(spec, info, self.name)[0] > 0:
            self.yplus = max(g["first"] for g in L["groups"]) / plan.first_height(spec, body, info, 1.0)
        self.fraction = {n: (g["area"] / a if (a := S.area_of(info, n)) else 1.0) for n, g in self.geo.items()}

    def _geo(self, n):
        q, M = self.patches[n], self.M
        ids = np.arange(q["start"], q["start"] + q["n"])
        c, a = face_geometry(M, ids)
        A = np.linalg.norm(a, axis=1)
        s = a.sum(0)
        flat = np.linalg.norm(s) > 0.999 * A.sum()
        return {"area": float(A.sum()), "normal": s / max(np.linalg.norm(s), 1e-300), "flat": bool(flat), "center": (c * A[:, None]).sum(0) / max(A.sum(), 1e-300), "fc": c, "fa": A}

    def of(self, *types):
        return [n for n, b in self.bc.items() if b["type"] in types]


def face_geometry(M, ids):
    """面心和面积矢量（按 OpenFOAM 的办法：以平均点为顶点分成三角形）。"""
    off, lab, P = M["off"], M["lab"], M["points"]
    n = off[ids + 1] - off[ids]
    start = np.r_[0, np.cumsum(n)[:-1]]
    tot = int(n.sum())
    k = np.arange(tot) - np.repeat(start, n)
    v = P[lab[k + np.repeat(off[ids], n)]]
    w = v[np.where(k + 1 == np.repeat(n, n), np.arange(tot) - k, np.arange(tot) + 1)]
    f = np.repeat(np.arange(len(ids)), n)
    m = np.add.reduceat(v, start) / n[:, None]
    a = np.cross(v - m[f], w - m[f]) / 2
    S_ = np.add.reduceat(a, start)
    mag = np.linalg.norm(a, axis=1)
    c = np.add.reduceat((v + w + m[f]) / 3 * mag[:, None], start) / np.maximum(np.add.reduceat(mag, start), 1e-300)[:, None]
    return c, S_


def developed(R: Region, n, turbulent=False):
    """充分发展的速度分布（平均值为 1）：在入口面上解泊松方程，任何截面形状都适用。湍流取它的 1/7 次方。"""
    from scipy.sparse import coo_matrix
    from scipy.sparse.linalg import spsolve
    from .files import patch_points
    M = R.M
    pts, conn, off = patch_points(M, n)
    P = M["points"][pts]
    walls = [w for w in R.patches if R.bc[w]["type"] in ("wall", "interface") and not R.bc[w].get("slip")]
    on = np.zeros(len(M["points"]), bool)
    for w in walls:
        q = M["patches"][w]
        on[M["lab"][M["off"][q["start"]]:M["off"][q["start"] + q["n"]]]] = True
    fixed = on[pts]
    m = np.diff(off)
    if not fixed.any() or fixed.all():
        return np.ones(len(m))
    k = np.arange(len(conn)) - np.repeat(off[:-1], m)
    f = np.repeat(np.arange(len(m)), m)
    nxt = conn[np.where(k + 1 < m[f], np.arange(len(conn)) + 1, off[f])]
    T = np.c_[len(P) + f, conn, nxt]                                  # 从面的中心分三角形：面上有共线的顶点时也不会退化
    P = np.r_[P, np.add.reduceat(P[conn], off[:-1]) / m[:, None]]
    fixed = np.r_[fixed, np.zeros(len(m), bool)]
    p = P[T]
    e = [p[:, 2] - p[:, 1], p[:, 0] - p[:, 2], p[:, 1] - p[:, 0]]
    A = np.linalg.norm(np.cross(e[0], e[1]), axis=1) / 2
    ok = A > 1e-9 * A.max()                                           # 重合的顶点
    T, A, f, e = T[ok], A[ok], f[ok], [x[ok] for x in e]
    I, J, V = [], [], []
    for a in range(3):
        for b in range(3):
            I.append(T[:, a]); J.append(T[:, b]); V.append(np.einsum("ij,ij->i", e[a], e[b]) / (4 * A))
    K = coo_matrix((np.concatenate(V), (np.concatenate(I), np.concatenate(J))), shape=(len(P),) * 2).tocsr()
    b = np.bincount(T.ravel(), np.repeat(A / 3, 3), len(P))
    fr = np.flatnonzero(~fixed & (b > 0))
    u = np.zeros(len(P))
    u[fr] = np.maximum(spsolve(K[fr][:, fr].tocsc(), b[fr]), 0)
    if turbulent:
        u = (u / u.max()) ** (1 / 7)
    val = np.bincount(f, A * u[T].mean(1), len(m)) / np.bincount(f, A, len(m))     # 每个面上的平均
    w = R.geo[n]["fa"]
    return val / ((val * w).sum() / w.sum())


def vectors(vals):
    return Raw(f"nonuniform List<vector> {len(vals)}(" + " ".join(f"({v[0]:.8g} {v[1]:.8g} {v[2]:.8g})" for v in vals) + ");")


# ---------------------------------------------------------------- 湍流
class Turb:
    """湍流量的来流值和初值。"""

    def __init__(self, R: Region):
        s = R.spec
        self.model = s["turbulence"]["model"]
        self.on = self.model != "laminar"
        self.R, self.nu = R, R.mat["mu"] / R.mat["rho"]
        re = s["_re"].get(R.name) or {"U": 0, "L": 1}
        self.U = max(re["U"], 1e-3)
        self.L = re["L"]
        self.ext = S.is_external(R.info, s)
        self.les = self.model in S.LES
        self.wall = s["turbulence"].get("wall") or "auto"
        self.dns = bool(s["turbulence"].get("dns"))
        self.low = self.model not in S.HIGHRE and (self.wall == "low" or self.wall == "auto" and (R.yplus is not None and R.yplus <= 4 or self.model in S.LOWRE - {"kOmegaSSTLM"}))     # 网格细到能解析壁面，壁面上 k 取 0

    def values(self, U=None, t=None):
        t = t or {}
        U = max(abs(U if U is not None else self.U), 1e-6)
        I = t.get("intensity", 0.01 if self.ext else 0.05)
        k = t.get("k", max(1.5 * (U * I) ** 2, 1e-10))
        if "omega" in t:
            w = t["omega"]
        elif "epsilon" in t:
            w = t["epsilon"] / (CMU * k)
        elif "length" in t or not (self.ext or "viscosity_ratio" in t):
            w = math.sqrt(k) / (CMU**0.25 * t.get("length", 0.07 * self.L))
        else:
            w = k / (t.get("viscosity_ratio", 5.0) * self.nu)
        nut = k / w
        e = CMU * k * w
        return {"k": k, "omega": w, "epsilon": e, "nut": nut, "nuTilda": max(nut, 3 * self.nu) if not self.ext else 3 * self.nu, "I": I, "R": [2 / 3 * k, 0, 0, 2 / 3 * k, 0, 2 / 3 * k],
                "q": math.sqrt(k), "zeta": e / (2 * math.sqrt(k)), "phit": 0.66, "f": 1.0, "kt": k, "kl": 1e-12, "fmm": 1e-4 * U**4, "flm": 2.5e-6 * U**4}

    def fields(self):
        return [*options.MODELS[self.model].fields, "nut"] if self.on else []

    def cls(self, f):
        return "volSymmTensorField" if f == "R" else "volScalarField"

    def dim(self, f):
        return DIM["phit"] if f == "f" and self.model == "EBRSM" else DIM[f]


def turb_bc(T: Turb, f, n, b, U):
    ty = b["type"]
    v = T.values(U, b.get("turbulence"))
    v.update(ReThetat=1173.51 - 589.428 * v["I"] * 100 + 0.2196 / (v["I"] * 100) ** 2 if v["I"] * 100 <= 1.3 else 331.5 * (v["I"] * 100 - 0.5658) ** -0.671, gammaInt=1.0)
    if ty in ("empty", "wedge", "symmetry"):
        return {"type": ty}
    if ty == "periodic":
        return {"type": "cyclicAMI"}
    if f == "nut" and ty in ("inlet", "outlet", "opening", "freestream"):
        return {"type": "calculated", "value": uni(v["nut"])}
    if f in ("phit", "f") and ty in ("inlet", "outlet", "opening", "freestream"):
        return {"type": "zeroGradient"}
    if ty == "inlet":
        return {"type": "fixedValue", "value": uni(v[f])}
    if ty in ("outlet", "opening", "freestream"):
        return {"type": "inletOutlet", "inletValue": uni(v[f]), "value": uni(v[f])}
    if b.get("slip"):
        return {"type": "zeroGradient"} if f != "nut" else {"type": "calculated", "value": uni(0.0)}
    if f == "k":
        return {"type": "fixedValue", "value": uni(1e-12)} if T.low or T.les else {"type": "kqRWallFunction", "value": uni(v["k"])}
    if f == "omega" and T.model != "kkLOmega":
        return {"type": "omegaWallFunction", "value": uni(v["omega"])}
    if f == "epsilon" and T.model == "qZeta":                         # 由 q 和 ζ 换算出来的，不解方程
        return {"type": "zeroGradient"}
    if f == "epsilon":                                                # Launder–Sharma 解的是减掉壁面值以后的 ε，壁面上是 0；其余模型由贴壁单元按粘性底层给定
        return {"type": "fixedValue", "value": uni(1e-12)} if T.model == "LaunderSharmaKE" else {"type": "epsilonWallFunction", "lowReCorrection": True, "value": uni(v["epsilon"])}
    if f == "R":
        return {"type": "fixedValue", "value": uni([1e-12, 0, 0, 1e-12, 0, 1e-12])} if T.low or T.les else {"type": "kqRWallFunction", "value": uni(v["R"])}
    if f in ("nuTilda", "f", "q", "zeta", "kt", "kl", "flm"):
        return {"type": "fixedValue", "value": uni(0.0)}
    if f == "phit":
        return {"type": "fixedValue", "value": uni(1e-10)}
    if f == "omega" and T.model == "kkLOmega":
        return {"type": "zeroGradient"}
    if f == "nut":
        if b.get("roughness"):
            return {"type": "nutkRoughWallFunction", "Ks": uni(S.at(b["roughness"])), "Cs": uni(0.5), "value": uni(0.0)}
        w = "low" if T.model in ("kkLOmega", "EBRSM", "kEpsilonPhitF") and T.wall == "auto" else T.wall
        return {"type": options.NUT.get(w, "nutUSpaldingWallFunction"), "value": uni(0.0)}     # 默认的 Spalding 壁面函数任何 y+ 都适用
    return {"type": "zeroGradient"}


# ---------------------------------------------------------------- 流动边界
def speed(R: Region, n, b):
    """入口 / 出口的法向平均速度（可以随时间变化）。返回 (数值或随时间变化的量, 是否给定了流量)。"""
    A = S.area_of(R.info, n)
    if b.get("velocity") is not None:
        return b["velocity"]
    if b.get("flow") is not None:
        return _scale(b["flow"], 1 / A)
    if b.get("mass_flow") is not None:
        return _scale(b["mass_flow"], 1 / A / R.mat["rho"])
    return None


def _scale(v, f):
    if isinstance(v, dict):
        if "table" in v:
            return {"table": [[t, x * f] for t, x in v["table"]]}
        return {"sine": {**v["sine"], "mean": v["sine"]["mean"] * f, "amplitude": v["sine"]["amplitude"] * f}}
    return v * f


def u_bc(R: Region, n, b, T: Turb, transient, comp=False):
    ty, g = b["type"], R.geo[n]
    zero = uni([0, 0, 0])
    if ty in ("empty", "wedge", "symmetry"):
        return {"type": ty}
    if ty == "periodic":
        return {"type": "cyclicAMI"}
    if ty == "inlet":
        v = speed(R, n, b)
        if v is None:                                                 # 给压力的入口
            return {"type": "pressureInletOutletVelocity" if not b.get("direction") else "pressureDirectedInletOutletVelocity", **({"inletDirection": uni(b["direction"])} if b.get("direction") else {}), "value": zero}
        if comp and b.get("mass_flow") is not None:
            return {"type": "flowRateInletVelocity", "massFlowRate": fun(b["mass_flow"], R.fraction[n]), "rhoInlet": R.mat["rho"], "value": zero}
        if isinstance(v, list):
            return {"type": "fixedValue", "value": uni(v)}
        d = np.array(b["direction"]) / np.linalg.norm(b["direction"]) if b.get("direction") else -g["normal"]
        if b.get("direction"):                                        # 斜着进：保证法向流量
            v = _scale(v, 1 / max(abs(float(d @ g["normal"])), 1e-3))
        if b.get("profile") in ("developed", "parabolic"):
            shape = developed(R, n, T.on)
            if isinstance(v, dict):
                return {"type": "uniformFixedValue", "uniformValue": Raw("coded;")} if False else _table_profile(R, n, shape, d, v)
            return {"type": "fixedValue", "value": vectors(shape[:, None] * v * d)}
        if isinstance(v, dict):
            q = v["table"] if "table" in v else [[t, S.at(v, t)] for t in np.linspace(0, 1 / v["sine"]["frequency"], 41)]
            tb = " ".join(f"({t:.8g} ({x * d[0]:.8g} {x * d[1]:.8g} {x * d[2]:.8g}))" for t, x in q)
            return {"type": "uniformFixedValue", "uniformValue": Raw("tableCoeffs;") if False else Raw(f"{{ type table; outOfBounds {'repeat' if 'sine' in v else 'clamp'}; values ({tb}); }}"), "value": zero}
        if g["flat"] or b.get("direction"):
            return {"type": "fixedValue", "value": uni(v * d)}
        return {"type": "surfaceNormalFixedValue", "refValue": uni(-v), "value": zero}
    if ty == "outlet":
        v = speed(R, n, b)
        if v is not None:
            if comp and b.get("mass_flow") is not None:
                return {"type": "flowRateOutletVelocity", "massFlowRate": fun(b["mass_flow"], R.fraction[n]), "rhoOutlet": R.mat["rho"], "value": zero}
            return {"type": "flowRateOutletVelocity", "volumetricFlowRate": fun(_scale(v, g["area"])), "value": zero}
        return {"type": "inletOutlet", "inletValue": zero, "value": zero} if not b.get("backflow") else {"type": "pressureInletOutletVelocity", "value": zero}
    if ty == "freestream":
        return {"type": "freestreamVelocity", "freestreamValue": uni(b["velocity"]), "value": uni(b["velocity"])}
    if ty == "opening":
        return {"type": "pressureInletOutletVelocity", "value": zero}
    if ty == "interface" and R.spec["physics"] == "fsi" and transient:
        return {"type": "movingWallVelocity", "value": zero}
    if b.get("slip"):
        return {"type": "slip"}
    if b.get("rotate"):
        r = b["rotate"]
        return {"type": "rotatingWallVelocity", "origin": [x * R.info["scale"] for x in r["center"]], "axis": r["axis"], "omega": Raw(f"constant {r['rpm'] * 2 * math.pi / 60:.10g};"), "value": zero}
    if b.get("velocity") is not None:
        v = b["velocity"]
        if not isinstance(v, list):
            raise SimError(f"边界 {n}：运动壁面的 velocity 要写成向量，如 [1, 0, 0]")
        return {"type": "fixedValue", "value": uni(v)}
    for z in R.spec["rotating"]:                                      # 旋转区里的壁面跟着转
        if n in z["walls"]:
            return {"type": "rotatingWallVelocity", "origin": [x * R.info["scale"] for x in z["center"]], "axis": z["axis"], "omega": Raw(f"constant {z['rpm'] * 2 * math.pi / 60:.10g};"), "value": zero}
    return {"type": "noSlip"}


def _table_profile(R, n, shape, d, v):
    """随时间变化又有分布的入口：用 PatchFunction1 = 分布 × 时间函数。"""
    raise SimError(f"边界 {n}：随时间变化的入口目前只支持均匀分布，请去掉 profile")


def scoped(group, name):
    """物性模型里的场名。Windows 的文件名不能有冒号，所以 Windows 版 OpenFOAM 用下划线。"""
    try:
        return f"{group}{'_' if runtime.foam().kind == 'windows' else ':'}{name}"
    except SimError:
        return f"{group}:{name}"                                      # 还没有装求解器，只是看一下设置


def gamma(m):
    """比热比。"""
    return m["cp"] / (m["cp"] - 8.314462618 / m["W"]) if m.get("cp") and m.get("W") else 1.4


def p_bc(R: Region, n, b, mode, pref, rho):
    """mode: inc（运动压力）、comp（绝对压力 p）、prgh（浮升力压力）。pref 是参考绝对压力。"""
    ty = b["type"]
    if ty in ("empty", "wedge", "symmetry"):
        return {"type": ty}
    if ty == "periodic":
        return {"type": "cyclicAMI"}
    f, off = (1 / rho, 0.0) if mode == "inc" else (1.0, pref)
    grad = {"type": "fixedFluxPressure", "gradient": uni(0.0), "value": uni(off)} if mode == "prgh" else {"type": "zeroGradient"}
    if ty == "inlet":
        if b.get("total_pressure") is not None:
            v = b["total_pressure"]
            if mode == "prgh":
                return {"type": "prghTotalPressure", "p0": uni(S.at(v) + off), "value": uni(S.at(v) + off)}
            if isinstance(v, dict):
                return {"type": "uniformTotalPressure", "p0": fun(v, f, off), "value": uni(S.at(v) * f + off)}
            return {"type": "totalPressure", "p0": uni(v * f + off), "value": uni(v * f + off), **({"gamma": gamma(R.mat), "psi": scoped("thermo", "psi")} if mode == "comp" else {})}
        if b.get("pressure") is not None:
            return {"type": "prghPressure" if mode == "prgh" else "fixedValue", ("p" if mode == "prgh" else "value"): uni(S.at(b["pressure"]) * f + off), **({"value": uni(off)} if mode == "prgh" else {})}
        return grad
    if ty in ("outlet", "opening"):
        if ty == "outlet" and speed(R, n, b) is not None:
            return grad
        v = b.get("pressure", 0.0)
        if ty == "opening":
            if mode == "prgh":
                return {"type": "prghTotalPressure", "p0": uni(S.at(v) + off), "value": uni(S.at(v) + off)}
            return {"type": "totalPressure", "p0": uni(S.at(v) * f + off), "value": uni(S.at(v) * f + off), **({"gamma": gamma(R.mat), "psi": scoped("thermo", "psi")} if mode == "comp" else {})}
        if mode == "prgh":
            return {"type": "prghPressure", "p": uni(S.at(v) + off), "value": uni(S.at(v) + off)}
        if R.spec["numerics"]["solver"] == "density":                 # 没给出口压力就当作超音速出口；给了就用不反射的出口，气流变成超音速时也不会往回影响
            return {"type": "zeroGradient"} if b.get("pressure") is None else {"type": "waveTransmissive", "field": "p", "psi": scoped("thermo", "psi"), "gamma": gamma(R.mat), "fieldInf": S.at(v) + off, "lInf": 0.2 * float(np.max(np.ptp(np.array(R.info["bbox"]), axis=0))) * R.info["scale"], "value": uni(S.at(v) + off)}
        if b.get("average"):
            return {"type": "fixedMean", "meanValue": fun(v, f, off), "value": uni(S.at(v) * f + off)}
        if isinstance(v, dict):
            return {"type": "uniformFixedValue", "uniformValue": fun(v, f, off), "value": uni(S.at(v) * f + off)}
        return {"type": "fixedValue", "value": uni(v * f + off)}
    if ty == "freestream":
        return {"type": "freestreamPressure", **({"supersonic": True} if mode == "comp" and np.linalg.norm(b["velocity"]) > 340 else {}), "freestreamValue": uni(S.at(b.get("pressure", 0.0)) * f + off), "value": uni(S.at(b.get("pressure", 0.0)) * f + off)}
    return grad


def t_bc(R: Region, n, b, T0, useimp=True):
    ty = b["type"]
    how = "solidThermo" if R.kind == "solid" else "fluidThermo"
    v0 = uni(T0)
    if ty in ("empty", "wedge", "symmetry"):
        return {"type": ty}
    if ty == "periodic":
        return {"type": "cyclicAMI"}
    if ty in ("inlet",):
        v = b.get("temperature", T0)
        if R.spec["compressible"] and R.spec["physics"] == "flow" and b.get("total_pressure") is not None and not isinstance(v, dict):     # 给总压时，温度也是总温
            return {"type": "totalTemperature", "phi": "phi", "psi": scoped("thermo", "psi"), "gamma": gamma(R.mat), "T0": uni(v), "value": uni(v)}
        return {"type": "fixedValue", "value": uni(v)} if not isinstance(v, dict) else {"type": "uniformFixedValue", "uniformValue": fun(v), "value": v0}
    if ty in ("outlet", "opening", "freestream"):
        v = S.at(b.get("temperature", T0))
        return {"type": "inletOutlet", "inletValue": uni(v), "value": uni(v)}
    if ty == "interface":
        out = {"type": "compressible::turbulentTemperatureRadCoupledMixed", "Tnbr": "T", "kappaMethod": how, "qrNbr": "none", "qr": "none", "value": v0}
        if R.spec.get("radiation"):
            out["qr" if R.kind == "fluid" else "qrNbr"] = "qr"
        if useimp:
            out["useImplicit"] = True
        if b.get("contact_resistance"):
            out.update(thicknessLayers=[1e-3], kappaLayers=[1e-3 / S.at(b["contact_resistance"])])
        return out
    e = b.get("emissivity")
    q = {"type": "externalWallHeatFluxTemperature", "kappaMethod": how, "value": v0, **({"qr": "qr"} if R.spec.get("radiation") and R.kind == "fluid" else {})}
    if b.get("temperature") is not None:
        v = b["temperature"]
        return {"type": "fixedValue", "value": uni(v)} if not isinstance(v, dict) else {"type": "uniformFixedValue", "uniformValue": fun(v), "value": v0}
    if b.get("convection"):
        return {**q, "mode": "coefficient", "h": Raw(f"constant {b['convection']['h']:.8g};"), "Ta": Raw(f"constant {b['convection']['temperature']:.8g};"), **({"emissivity": e} if e and "qr" not in q else {})}
    if b.get("heat_flux") is not None:
        return {**q, "mode": "flux", "q": fun(b["heat_flux"])}
    if b.get("heat") is not None:
        return {**q, "mode": "power", "Q": fun(b["heat"], R.fraction[n])}
    if R.spec.get("radiation") and R.kind == "fluid":
        return {**q, "mode": "flux", "q": Raw("constant 0;")}
    return {"type": "zeroGradient"}


# ---------------------------------------------------------------- 数值格式
def ortho(case, name) -> float:
    """这个部件的网格里最大的非正交角。"""
    return (((read_json(case / "网格" / "info.json") or {}).get("quality") or {}).get(name) or {}).get("max_non_ortho") or 0


def grade(case, name):
    """网格质量决定修正方式：(非正交修正次数, 拉普拉斯格式)。"""
    return fix(ortho(case, name))


STEEP = "limited corrected 0.33"


def fix(m):
    """按最大非正交角选修正方式。"""
    return (0, "corrected") if m < 50 else (1, "limited corrected 0.5") if m < 70 else (2, STEEP)


def corrected(case, info) -> str:
    """流体网格用的修正方式，取最歪的那个部件。界面上显示用。"""
    return fix(max((ortho(case, b["name"]) for b in (info or {}).get("bodies") or [] if b["kind"] == "fluid"), default=0))[1]


def methods(spec, comp=None, corr="corrected", yes=None) -> dict:
    """实际采用的格式和算法：用户没选的按问题的类型给默认值。界面上显示的也是这个。"""
    n, tr, tb = spec["numerics"], spec["time"]["mode"] == "transient", spec.get("turbulence") or {}
    comp = spec["compressible"] if comp is None else comp
    first, model = str(n.get("order")) in ("first", "1"), tb.get("model", "laminar")
    les, dns, on = model in S.LES, bool(tb.get("dns")), model != "laminar"
    outer = int(n.get("outer", 1 if spec["time"].get("dt") is None and spec["time"].get("co", 1) <= 1 and not comp else 20)) if tr else 1
    if n.get("algorithm") == "piso":
        outer = 1
    elif n.get("algorithm") == "pimple" and outer == 1:
        outer = int(n.get("outer", 20))
    r = n.get("relax") or {}
    simple = n.get("algorithm") == "simple" or comp and n.get("algorithm") != "simplec"
    rsm, soft = on and options.MODELS[model].group == options.RSM, model == "EBRSM"     # 雷诺应力和动量方程耦合得紧，松弛要小
    u = r.get("u", (0.7 if simple else 0.9 if not on else 0.5 if soft else 0.7 if rsm else 0.8) if not tr else 0.9 if not on else 0.8)
    if n.get("solver") == "density":
        return {"solver": "density", "flux": n["flux"], "convection": n.get("convection") or ("upwind" if first else "vanLeer"), "turbulence_convection": n.get("turbulence_convection") or ("upwind" if first else "limitedLinear"),
                "gradient": n.get("gradient") or "gauss", "limiter": n.get("limiter") or ("cell" if on else "none"), "normal": n.get("normal") or corr, "time_scheme": "Euler" if tr else "localEuler"}
    # 网格很歪时压力要松弛：非正交修正是显式的，压力一步到位会来回晃，停不下来，甚至发散
    out = {"solver": "pressure", "convection": n.get("convection") or ("upwind" if first else "linear" if dns else "LUST" if les else "linearUpwind"),
           "turbulence_convection": n.get("turbulence_convection") or ("upwind" if first or rsm else "limitedLinear"),
           "energy_convection": n.get("energy_convection") or ("upwind" if first else "linear" if dns and not comp else "limitedLinear"),
           "gradient": n.get("gradient") or "gauss", "limiter": n.get("limiter") or ("cell" if on else "none"), "normal": n.get("normal") or corr,
           "time_scheme": n.get("time_scheme") or ("steadyState" if not tr else "Euler" if first or comp and not dns else "backward"),
           "algorithm": ("piso" if outer == 1 else "pimple") if tr else "simple" if simple else "simplec", "outer": outer,
           "correctors": int(n.get("correctors", 2 if outer > 1 else 3)) if tr else None,
           "relax": {"p": r.get("p", 0.3 if corr == STEEP or simple and not tr else 1.0), "u": u, "turbulence": r.get("turbulence", u if tr else min(u, 0.3 if soft else 0.5 if rsm else 0.7)), "energy": r.get("energy", u if tr else min(u, 0.7)), **({"rho": r.get("rho", 0.8 if tr else 0.1)} if comp else {})}}
    return out


def schemes(spec, corr, comp, transient, turb: Turb | None, h="h"):
    q = methods(spec, comp, corr)
    b = "" if transient else "bounded "
    g, k = options.grad(q["gradient"]), S.num(spec["numerics"].get("limiter_coeff", 1), "numerics.limiter_coeff")
    grads = ("U", *(turb.fields()[:-1] if turb is not None else []))
    gr = {f"grad({x})": options.limited(q["limiter"], g, f"{k:g}") for x in grads} if q["limiter"] != "none" else {}
    tc = lambda x, c, v=False: options.conv(c, v, f"grad({x})", b)
    visc = "div(((rho*nuEff)*dev2(T(grad(U)))))" if comp else "div((nuEff*dev2(T(grad(U)))))"
    d = {"default": "none", "div(phi,U)": tc("U", q["convection"], True), visc: "Gauss linear", "div(phiHbyA,p)": "Gauss linear", "div(phid,p)": b + "Gauss upwind", "div((phi|interpolate(rho)),p)": b + "Gauss upwind",
         **{f"div(phi,{x})": tc(x, q["turbulence_convection"]) for x in tnames(turb).split("|")}, **{f"div(phi,{x})": tc(x, q["energy_convection"]) for x in (h, "e", "T")},
         **({k: "Gauss linear" for k in (("div((rho*R))", f"div(((rho*({scoped('thermo', 'mu')}|rho))*dev2(T(grad(U)))))") if comp else ("div(R)", "div((nu*dev2(T(grad(U)))))"))} if turb is not None and "R" in turb.fields() else {}),
         **({"div(nonlinearStress)": "Gauss linear"} if turb is not None and turb.model in ("ShihQuadraticKE", "LienCubicKE") else {}),
         "div(phi,K)": b + "Gauss linear", "div(phi,Ekp)": b + "Gauss linear", "div(phiv,p)": "Gauss linear", "div(phiMRF,p)": "bounded Gauss linear", "div((phi|interpolate(rho)),K)": "Gauss linear", "div(Ji,Ii_h)": "bounded Gauss linearUpwind grad(Ii_h)", "div(div(phi,U))": "Gauss linear", "div(U)": "Gauss linear"}
    sn = options.NORMAL[q["normal"]][1] if q["normal"] in options.NORMAL else q["normal"]
    ddt = options.TIME[q["time_scheme"]][1] if q["time_scheme"] in options.TIME else q["time_scheme"]
    return {"ddtSchemes": {"default": ddt}, "gradSchemes": {"default": g, **gr},
            "divSchemes": d, "laplacianSchemes": {"default": f"Gauss linear {sn}"}, "interpolationSchemes": {"default": "linear"}, "snGradSchemes": {"default": sn}, "wallDist": {"method": "meshWave"}, "fluxRequired": {"default": "no", "p": Raw(";"), "p_rgh": Raw(";"), "Phi": Raw(";")}}


def density(spec, corr, transient, T: Turb):
    """密度基求解器 rhoCentralFoam 的格式和求解控制。稳态用当地时间步推进到不变为止。"""
    q = methods(spec, True, corr)
    g, k, b = options.grad(q["gradient"]), S.num(spec["numerics"].get("limiter_coeff", 1), "numerics.limiter_coeff"), "" if transient else "bounded "
    own = T.fields()[:-1]
    sn = options.NORMAL[q["normal"]][1] if q["normal"] in options.NORMAL else q["normal"]
    rec = lambda v: (options.VECTOR.get(q["convection"]) if v else None) or options.CONV[q["convection"]][1]
    sch = {"fluxScheme": q["flux"], "ddtSchemes": {"default": q["time_scheme"]}, "gradSchemes": {"default": g, **({f"grad({x})": options.limited(q["limiter"], g, f"{k:g}") for x in own} if q["limiter"] != "none" else {})},
           "divSchemes": {"default": "none", "div(tauMC)": "Gauss linear", **{f"div(phi,{x})": options.conv(q["turbulence_convection"], False, f"grad({x})", b) for x in tnames(T).split("|")}, **({"div((rho*R))": "Gauss linear"} if "R" in own else {})},
           "laplacianSchemes": {"default": f"Gauss linear {sn}"}, "interpolationSchemes": {"default": "linear", "reconstruct(rho)": rec(False), "reconstruct(U)": rec(True), "reconstruct(T)": rec(False)}, "snGradSchemes": {"default": sn}, "wallDist": {"method": "meshWave"}}
    it = {"solver": "smoothSolver", "smoother": "symGaussSeidel", "nSweeps": 2, "tolerance": 1e-9, "relTol": 0.01}
    return sch, {"solvers": {'"(rho|rhoU|rhoE)"': {"solver": "diagonal"}, "U": it, "e": {**it, "tolerance": 1e-10, "relTol": 0.01}, f'"({tnames(T)})"': {**it, "tolerance": 1e-10}}, **({} if transient else {"relaxationFactors": {"equations": {f'"({tnames(T)})"': 0.8}}})}


def merge(a: dict, b: dict):
    for k, v in b.items():
        a[k] = merge(dict(a[k]), v) if isinstance(v, dict) and isinstance(a.get(k), dict) else v
    return a


# ---------------------------------------------------------------- 主函数
def write(case: Path, info: dict, spec: dict) -> dict:
    """写出整个算例，返回运行计划。"""
    fc = case / "计算"
    phys = spec["physics"]
    regs = [Region(case, info, spec, b) for b in info["bodies"] if b["kind"] == "fluid" or phys == "heat"]
    for R in regs:                                                    # 只有一个部件时，监测量名字前不加部件名
        R.tag = f"{R.name}." if R.reg and len(regs) > 1 else ""
    import shutil
    for d in ("0", "postProcessing", "dynamicCode", "VTK"):
        config.remove(fc / d)
    for p in list(fc.glob("processor*")) + [p for p in fc.iterdir() if p.is_dir() and _is_time(p.name)]:
        config.remove(p)
    for p in fc.glob("log.*"):
        config.remove(p)
    config.remove(fc / "stop")
    plan = _heat(case, fc, info, spec, regs) if phys == "heat" else _flow(case, fc, info, spec, regs)
    ov = {k: v for k, v in spec["overrides"].items() if k != "ccx"}
    for rel, d in ov.items():
        _override(fc, rel, d)
    return plan


def _is_time(s):
    try:
        float(s)
        return True
    except ValueError:
        return False


_written: dict = {}


def put(fc, rel, d, cls="dictionary"):
    """写字典并记住内容，方便用户的覆盖项合并进来。"""
    _written[str(fc / rel)] = (d, cls)
    write_dict(fc, rel, d, cls)


def _override(fc, rel, d):
    key = str(fc / rel)
    if isinstance(d, str):
        write_dict(fc, rel, d)
    elif key in _written:
        a, cls = _written[key]
        write_dict(fc, rel, merge(dict(a), d), cls)
    else:
        write_dict(fc, rel, d)


def functions(regs, spec, info, mode, transient):
    """监测量：流量、压力、温度、受力、y+、热流。"""
    out = {"stopFile": {"type": "abort", "libs": ["utilityFunctionObjects"], "file": '"<case>/stop"', "action": "writeNow"}}
    s = info["scale"]
    every = {"executeControl": "timeStep", "executeInterval": 1, "writeControl": "timeStep", "writeInterval": 1, "log": False}
    atw = {"executeControl": "writeTime", "writeControl": "writeTime", "log": False}
    for R in regs:
        reg = {"region": R.reg} if R.reg else {}
        tag = R.tag
        if R.kind == "fluid":
            for n in R.of("inlet", "outlet", "opening", "freestream", "periodic"):
                out[f"{tag}{n}.flow"] = {"type": "surfaceFieldValue", "libs": ["fieldFunctionObjects"], **reg, **every, "writeFields": False, "regionType": "patch", "name": n, "operation": "sum", "fields": ["phi"]}
                out[f"{tag}{n}.p"] = {"type": "surfaceFieldValue", "libs": ["fieldFunctionObjects"], **reg, **every, "writeFields": False, "regionType": "patch", "name": n, "operation": "areaAverage", "fields": ["p"]}
                if mode != "inc":
                    out[f"{tag}{n}.T"] = {"type": "surfaceFieldValue", "libs": ["fieldFunctionObjects"], **reg, **every, "writeFields": False, "regionType": "patch", "name": n, "operation": "weightedAverage", "weightField": "phi", "fields": ["T"]}
            if spec["turbulence"]["model"] != "laminar" or spec["turbulence"].get("dns"):
                out[f"{tag}yPlus"] = {"type": "yPlus", "libs": ["fieldFunctionObjects"], **reg, **atw}
            out[f"{tag}wallShearStress"] = {"type": "wallShearStress", "libs": ["fieldFunctionObjects"], **reg, **atw}
            for i, f in enumerate(spec["monitor"].get("forces") or []):
                fs = [n for n in S._aslist(f["faces"])]
                pt = [n for n in R.patches if n in fs or any(R.bc[n]["type"] == "interface" and x.startswith(f"{R.name}_to_") and n == x for x in fs)]
                if pt:
                    out[f"{tag}{f.get('name', f'force{i}' if i else 'force')}"] = {"type": "forces", "libs": ["forces"], **reg, **every, "patches": pt, "rho": "rhoInf" if mode == "inc" else "rho", "rhoInf": R.mat["rho"], "pRef": 0 if mode == "inc" else spec["reference"]["pressure"], "CofR": [x * s for x in f.get("center", [0, 0, 0])]}
            if transient and spec["time"].get("average_from") is not None:
                out[f"{tag}average"] = {"type": "fieldAverage", "libs": ["fieldFunctionObjects"], **reg, "timeStart": S.num(spec["time"]["average_from"]), "writeControl": "writeTime", "restartOnRestart": False, "fields": Raw("(" + " ".join(f"{f} {{ mean on; prime2Mean {'on' if f in ('U', 'p') else 'off'}; base time; }}" for f in ["U", "p", *(["T"] if mode != "inc" else [])]) + ");")}
        if R.kind == "fluid" and (walls := [n for n in R.of("wall", "interface") if not R.bc[n].get("slip")]):
            out[f"{tag}wallForce"] = {"type": "forces", "libs": ["forces"], **reg, **every, "patches": walls, "rho": "rhoInf" if mode == "inc" else "rho", "rhoInf": R.mat["rho"], "pRef": 0 if mode == "inc" else spec["reference"]["pressure"], "CofR": [0, 0, 0]}
        if mode == "prgh":
            hot = [n for n, b in R.bc.items() if b["type"] == "wall" and any(b.get(k) is not None for k in ("temperature", "heat_flux", "heat", "convection")) or b["type"] == "interface" and R.kind == "fluid"]
            from . import warm
            k = 1 if transient or all(warm.wanted(r, spec) and warm.constant(r) for r in regs if r.kind == "fluid") else 5
            out[f"{tag}wallHeatFlux"] = {"type": "wallHeatFlux", "libs": ["fieldFunctionObjects"], **reg, "executeControl": "timeStep", "executeInterval": k, "writeControl": "writeTime", "log": False}
            for n in hot:
                out[f"{tag}{n}.Q"] = {"type": "surfaceFieldValue", "libs": ["fieldFunctionObjects"], **reg, "executeControl": "timeStep", "executeInterval": k, "writeControl": "timeStep", "writeInterval": k, "log": False, "writeFields": False, "regionType": "patch", "name": n, "operation": "areaIntegrate", "fields": ["wallHeatFlux"]}
            for op in ("max", "min", "volAverage"):
                out[f"{tag}T{op}"] = {"type": "volFieldValue", "libs": ["fieldFunctionObjects"], **reg, **every, "writeFields": False, "regionType": "all", "operation": op, "fields": ["T"]}
    pr = spec["monitor"].get("probes")
    if pr:
        for R in regs:
            z = R.geo[next(iter(R.patches))]["center"][2]
            at = " ".join(f"({p[0] * s:.9g} {p[1] * s:.9g} {p[2] * s if info['dim'] == '3d' else z:.9g})" for p in pr.values())
            out[R.tag + "probes"] = {"type": "probes", "libs": ["sampling"], **({"region": R.reg} if R.reg else {}), "writeControl": "timeStep", "writeInterval": 1, "fields": [*(["p", "U"] if R.kind == "fluid" else []), *(["T"] if mode != "inc" else [])], "probeLocations": Raw(f"({at});")}
    return out


def coefficients(R: Region, spec, whole_):
    """升阻力系数的参考量：[{name, drag, lift, qA, qAL}]。没给参考速度就取来流速度，没给面积就取迎风投影面积。"""
    out = []
    for f in spec["monitor"].get("forces") or []:
        pt = [n for n in R.patches if n in S._aslist(f["faces"]) or n in [f"{R.name}_to_{x}" for x in S._aslist(f["faces"])]]
        U = S.num(f["velocity"], "monitor.forces.velocity") if f.get("velocity") else (spec.get("_re") or {}).get(R.name, {}).get("U")
        if not pt or not U:
            continue
        d = np.array(f.get("drag", [1, 0, 0]), float)
        l = np.array(f.get("lift", [0, 1, 0] if abs(d[1]) < 0.9 * np.linalg.norm(d) else [1, 0, 0]), float)
        d, l = d / np.linalg.norm(d), l / np.linalg.norm(l)
        A = np.concatenate([face_geometry(R.M, np.arange(R.M["patches"][n]["start"], R.M["patches"][n]["start"] + R.M["patches"][n]["n"]))[1] for n in pt])
        area = S.num(f["area"], "monitor.forces.area") if f.get("area") else 0.5 * float(np.abs(A @ d).sum()) * whole_
        q = 0.5 * S.num(f.get("density", R.mat["rho"]), "monitor.forces.density") * U * U
        out.append({"name": R.tag + f["name"], "drag": d.tolist(), "lift": l.tolist(), "q": q, "area": area, "length": S.num(f["length"], "monitor.forces.length") if f.get("length") else None, "velocity": U})
    return out


def control(app, spec, transient, fns, dt0):
    t = spec["time"]
    c = {"application": app, "startFrom": "latestTime" if spec["physics"] == "fsi" and not transient else "startTime", "startTime": 0, "stopAt": "endTime"}
    if transient:
        c.update(endTime=t["end"], deltaT=t["dt"] or dt0, writeControl="adjustable", writeInterval=t["end"] / t["save"], adjustTimeStep=t["dt"] is None, maxCo=t["co"], maxAlphaCo=t["co"], maxDi=1e9 if spec["physics"] != "heat" else 50, maxDeltaT=t["end"] / t["save"], purgeWrite=0)
    else:
        n = spec["run"]["iterations"]
        k = max(1, n // 500)
        c.update(endTime=n // k * k, deltaT=1, writeControl="timeStep", writeInterval=n // k, purgeWrite=1)     # 最后一步一定存盘
    c.update(writeFormat="binary", writePrecision=10, writeCompression="off", timeFormat="general", timePrecision=8, runTimeModifiable=True, functions=fns)
    return c


def _cores(case, spec, cells):
    from ..config import cores
    want = spec["run"].get("cores")
    return max(1, min(int(want) if want and want != "auto" else max(1, int(cells / 6e3)), cores() if not want or want == "auto" else 256))


def _dt0(R, case, spec, U):
    h = ((read_json(case / "网格" / "info.json") or {}).get("bodies") or {}).get(R.name) or {}
    f = float(h.get("finest") or min([g["first"] for g in (h.get("layers") or {}).get("groups", [])] or [h.get("size", 1)])) * R.info["scale"]
    return max(min(0.2 * f / max(U, 1e-6), spec["time"].get("end", 1) / spec["time"].get("save", 1) / 5), spec["time"].get("end", 1) * 1e-9)


def _flow(case, fc, info, spec, regs):
    if len(regs) != 1:
        raise SimError(f"流动问题只能有一个流体域，现在有 {len(regs)} 个：{'、'.join(r.name for r in regs)}。隔开的几股流体请用 physics: heat，或把它们写成同一个 fluid")
    R = regs[0]
    tr = spec["time"]["mode"] == "transient"
    comp, dens = spec["compressible"], spec["numerics"]["solver"] == "density"
    T = Turb(R)
    rho, nu = R.mat["rho"], R.mat["mu"] / R.mat["rho"]
    pref, Tref = spec["reference"]["pressure"], spec["reference"]["temperature"]
    mode = "comp" if comp else "inc"
    U0 = [0.0, 0.0, 0.0]
    init = spec.get("initial") or {}
    for n in R.of("freestream"):
        U0 = R.bc[n]["velocity"]
    if (S.is_external(info, spec) or dens) and U0 == [0, 0, 0]:       # 超音速从静止开始会先产生很强的正激波，还可能停在错误的状态
        for n in R.of("inlet"):
            v = speed(R, n, R.bc[n])
            U0 = v if isinstance(v, list) else (-R.geo[n]["normal"] * S.at(v)).tolist() if v is not None else U0
    if init.get("velocity"):
        U0 = S.vec(init["velocity"], "initial.velocity")
    un = {n: float(np.linalg.norm(b["velocity"])) if isinstance(b.get("velocity"), list) else S.peak(v) if (v := speed(R, n, b)) is not None else None for n, b in R.bc.items() if b["type"] in ("inlet", "outlet", "freestream", "opening")}
    field(fc, "0/U", DIM["U"], uni(U0), {n: u_bc(R, n, b, T, tr, comp) for n, b in R.bc.items()}, "volVectorField")
    p0, Ti = pref if comp else 0.0, Tref
    if init.get("temperature") is not None:
        Ti = S.num(init["temperature"], "initial.temperature")
    if init.get("pressure") is not None and comp:
        p0 = pref + S.num(init["pressure"], "initial.pressure")
    if dens and U0 != [0, 0, 0]:                                      # 超音速外流：整个流场从来流状态开始，不会平白多出一道波
        far = next((R.bc[n] for n in R.of("freestream", "inlet") if R.bc[n].get("velocity") is not None), {})
        p0 = p0 if init.get("pressure") is not None else pref + S.at(far.get("pressure") or 0.0)
        Ti = Ti if init.get("temperature") is not None else S.at(far.get("temperature") or Tref)
    field(fc, "0/p", DIM["p"] if comp else DIM["pk"], p0, {n: p_bc(R, n, b, mode, pref, rho) for n, b in R.bc.items()})
    v0 = T.values()
    v0.update(ReThetat=200.0, gammaInt=1.0)
    for f in T.fields():
        field(fc, f"0/{f}", T.dim(f), uni(v0[f]), {n: turb_bc(T, f, n, b, un.get(n)) for n, b in R.bc.items()}, T.cls(f))
    if comp:
        field(fc, "0/T", DIM["T"], Ti, {n: t_bc(R, n, b, Tref) for n, b in R.bc.items()})
        field(fc, "0/alphat", DIM["alphat"], 0.0, {n: _alphat(b, T) for n, b in R.bc.items()})
        put(fc, "constant/thermophysicalProperties", gas_thermo(R.mat, spec, "hePsiThermo", "sensibleInternalEnergy" if dens else "sensibleEnthalpy"))
    else:
        put(fc, "constant/transportProperties", viscosity(R.mat, nu))
    put(fc, "constant/turbulenceProperties", turbulence(T))
    _zones(fc, R, spec, info)
    nc, corr = grade(case, R.name)
    ref = not any(p_fixes(R, n) for n in R.patches)
    app = ("rhoPimpleFoam" if tr else "rhoSimpleFoam") if comp else ("pimpleFoam" if tr else "simpleFoam")
    U = T.U
    if dens:
        app = "rhoCentralFoam"
        sch, sol = density(spec, corr, tr, T)
        c = math.sqrt(gamma(R.mat) * 8.314462618 / R.mat["W"] * Ti)
        ctl = control(app, spec, tr, functions(regs, spec, info, mode, tr), _dt0(R, case, spec, U + c))
        ctl.update(maxCo=min(spec["_co"] or (0.2 if tr else 0.4), 0.5), **({"maxDeltaT": 1e10} if not tr else {}))
    else:
        sch, sol, ctl = schemes(spec, corr, comp, tr, T), solution(spec, app, nc, corr, T, ref, pref if comp else 0.0, comp, tr), control(app, spec, tr, functions(regs, spec, info, mode, tr), _dt0(R, case, spec, U))
    put(fc, "system/fvSchemes", sch)
    put(fc, "system/fvSolution", sol)
    put(fc, "system/controlDict", ctl)
    cells = int(max(R.M["owner"].max(), R.M["neighbour"].max())) + 1
    least = int(4 * cells ** (1 / (3 if info["dim"] == "3d" else 2)) / ctl["maxCo"]) if dens and not tr else 0     # 当地时间步每步只前进零点几个单元，至少要让波走过几遍流场
    pot = not comp and bool(R.of("inlet", "freestream")) and spec["numerics"].get("potential_init", True) and any(un.get(n) for n in un)
    return {"app": app, "regions": [], "np": _cores(case, spec, cells), "cells": cells, "least": least, "potential": pot, "transient": tr, "mode": mode, "rho": rho, "dim": info["dim"], "whole": whole(info, R), "probes": list(spec["monitor"].get("probes") or {}), "coef": coefficients(R, spec, whole(info, R))}


def p_fixes(R, n):
    b = R.bc[n]
    return b["type"] in ("freestream", "opening") or b["type"] == "outlet" and speed(R, n, b) is None or b["type"] == "inlet" and (b.get("total_pressure") is not None or b.get("pressure") is not None)


def viscosity(m, nu):
    v = m.get("viscosity")
    if not v:
        return {"transportModel": "Newtonian", "nu": Raw(f"[0 2 -1 0 0 0 0] {nu:.10g};")}
    r = m["rho"]
    k = lambda x, d=0.0: S.num(v.get(x, d), f"viscosity.{x}")
    name = {"powerlaw": "powerLaw", "carreau": "BirdCarreau", "birdcarreau": "BirdCarreau", "herschelbulkley": "HerschelBulkley", "cross": "CrossPowerLaw", "casson": "Casson"}.get(str(v.get("model")).lower().replace("_", "").replace("-", ""))
    n0 = Raw(f"[0 2 -1 0 0 0 0] {k('nu0', 1.0):.8g};")
    q = {"powerLaw": {"nuMax": Raw(f"[0 2 -1 0 0 0 0] {k('nu0', 1.0):.8g};"), "nuMin": Raw(f"[0 2 -1 0 0 0 0] {k('nuinf', 1e-9):.8g};"), "k": Raw(f"[0 2 -1 0 0 0 0] {k('k') / r:.8g};"), "n": k("n", 1)},
         "BirdCarreau": {"nu0": n0, "nuInf": Raw(f"[0 2 -1 0 0 0 0] {k('nuinf'):.8g};"), "k": Raw(f"[0 0 1 0 0 0 0] {k('lambda'):.8g};"), "n": k("n", 1), "a": k("a", 2)},
         "HerschelBulkley": {"nu0": n0, "tau0": Raw(f"[0 2 -2 0 0 0 0] {k('tau0') / r:.8g};"), "k": Raw(f"[0 2 -1 0 0 0 0] {k('k') / r:.8g};"), "n": k("n", 1)},
         "CrossPowerLaw": {"nu0": n0, "nuInf": Raw(f"[0 2 -1 0 0 0 0] {k('nuinf'):.8g};"), "m": Raw(f"[0 0 1 0 0 0 0] {k('lambda'):.8g};"), "n": k("n", 1)}}.get(name)
    if not q:
        raise SimError("viscosity.model 可以是 powerLaw、BirdCarreau、HerschelBulkley、CrossPowerLaw")
    return {"transportModel": name, f"{name}Coeffs": q}


def turbulence(T: Turb):
    if not T.on:
        return {"simulationType": "laminar"}
    q, m = T.R.spec["turbulence"], T.model
    base = {"turbulence": True, "printCoeffs": False, **({f"{m}Coeffs": {k: S.num(v, f"turbulence.coeffs.{k}") if not isinstance(v, bool) else v for k, v in q["coeffs"].items()}} if q.get("coeffs") else {})}
    one = {"cubeRootVolCoeffs": {"deltaCoeff": 1}, "maxDeltaxyzCoeffs": {"deltaCoeff": 1}}
    if T.les:
        d = q.get("delta") or ("IDDESDelta" if "IDDES" in m else "maxDeltaxyz" if "DES" in m else "cubeRootVol")
        return {"simulationType": "LES", "LES": {"LESModel": m, **base, "delta": d, **one, "maxDeltaxyzCubeRootCoeffs": {}, "IDDESDeltaCoeffs": {"hmax": "maxDeltaxyzCubeRoot", "maxDeltaxyzCubeRootCoeffs": {}}, "DeltaOmegaTildeCoeffs": {"hmax": "maxDeltaxyzCubeRoot", "maxDeltaxyzCubeRootCoeffs": {}},
                                                 "vanDriestCoeffs": {"delta": "cubeRootVol", **one, "Aplus": 26, "Cdelta": 0.158}, "smoothCoeffs": {"delta": "cubeRootVol", **one, "maxDeltaRatio": 1.1}, **({"filter": q.get("filter") or "simple"} if m in ("dynamicKEqn", "dynamicLagrangian") else {})}}
    return {"simulationType": "RAS", "RAS": {"RASModel": m, **base, **({"delta": q.get("delta") or "cubeRootVol", **one} if m == "kOmegaSSTSAS" else {})}}


def gas_thermo(m, spec, kind, energy="sensibleEnthalpy"):
    var = kind == "hePsiThermo" and m.get("As")
    return {"thermoType": {"type": kind, "mixture": "pureMixture", "transport": "sutherland" if var else "const", "thermo": "hConst", "equationOfState": "perfectGas", "specie": "specie", "energy": energy},
            "mixture": {"specie": {"molWeight": m["W"] * 1000}, "thermodynamics": {"Cp": m.get("cp", 1006.0), "Hf": 0}, "transport": {"As": m["As"], "Ts": m["Ts"]} if var else {"mu": m["mu"], "Pr": m["mu"] * m.get("cp", 1006) / m.get("k", 0.026)}}}


def _alphat(b, T):
    ty = b["type"]
    if ty in ("empty", "wedge", "symmetry"):
        return {"type": ty}
    if ty == "periodic":
        return {"type": "cyclicAMI"}
    if ty in ("wall", "interface") and T.on and not b.get("slip"):
        return {"type": "compressible::alphatJayatillekeWallFunction", "Prt": T.R.spec["turbulence"].get("prandtl", 0.85), "value": uni(0.0)}
    return {"type": "calculated", "value": uni(0.0)}


def _mirror(info, R, k):
    """对称面上的镜面反射：[{对称面: 边界条件}, …]，每条射线一项。没有能处理的对称面就返回 []。
    OpenFOAM 把对称面当成零梯度，方向不对，整个单元只从对称面进光时方程还没有解。
    这里规定：射进来的方向，取镜像方向那条射线在贴着对称面的单元里的值。射线的编号和方向按 fvDOM 的排法。"""
    axes, solid = {}, info["dim"] == "3d"
    for q, b in R.bc.items():
        if b["type"] == "symmetry":
            n = [np.abs(f["normal"]) if f.get("normal") else np.zeros(3) for f in info["faces"] if f["name"] == q and R.name in f["bodies"]]
            if n and all(x.max() > 1 - 1e-6 for x in n):              # 只处理垂直于坐标轴的平面，其余保留零梯度
                axes[q] = sorted({int(x.argmax()) for x in n})
    out = []
    for i in range((4 * k * k if solid else 4 * k) if axes else 0):
        n, m = divmod(i, 4 * k)
        th, ph = (np.pi * (n + 0.5) / k if solid else np.pi / 2), np.pi * (m + 0.5) / (2 * k)
        d = (np.sin(th) * np.sin(ph), np.sin(th) * np.cos(ph), np.cos(th) if solid else 0.0)
        to = (4 * k * n + 4 * k - 1 - m, 4 * k * n + (2 * k - 1 - m) % (4 * k), 4 * k * (k - 1 - n) + m)
        out.append({q: {"type": "exprMixed", "patchType": "symmetry", "value": uni(0.0), "gradientExpr": Raw('"0";'), "fractionExpr": Raw('"neg(normal() & vector(%.10g, %.10g, %.10g))";' % d),
                        "valueExpr": Raw('"' + " + ".join(f"sqr(normal().{'xyz'[c]}())*internalField(ILambda_{to[c]}_0)" for c in ax) + '";')} for q, ax in axes.items()})
    return out


def _radiation(fc, R, spec, tr, info):
    """流体里的热辐射。fvDOM：离散坐标法，透明气体和吸收介质都能算；P1：只适合吸收较强的介质。"""
    n, rad = R.reg, spec["radiation"]
    if not rad:
        return {}
    if R.kind == "solid":
        put(fc, f"constant/{n}/radiationProperties", {"radiation": "off", "radiationModel": "none"})
        return {}
    a = S.num(rad.get("absorption", 0), "radiation.absorption")
    if info["dim"] == "axi" and rad["model"] == "fvDOM":
        raise SimError("轴对称算例的辐射只能用 P1，并且介质要有吸收系数（radiation: {model: P1, absorption: 数值}）。透明气体请用三维模型")
    if rad["model"] == "P1" and a <= 0:
        raise SimError("P1 辐射模型要求介质有吸收系数（radiation.absorption，单位 1/m）。透明气体请用 fvDOM")
    k = int(rad.get("rays", 4))
    d = {"radiation": "on", "radiationModel": rad["model"], "solverFreq": 1 if tr else 5, "absorptionEmissionModel": "constantAbsorptionEmission", "constantAbsorptionEmissionCoeffs": {"absorptivity": Raw(f"[0 -1 0 0 0 0 0] {a:.8g};"), "emissivity": Raw(f"[0 -1 0 0 0 0 0] {a:.8g};"), "E": Raw("[1 -1 -3 0 0 0 0] 0;")}, "scatterModel": "none", "sootModel": "none", "transmissivityModel": "none"}
    if rad["model"] == "fvDOM":
        d["fvDOMCoeffs"] = {"nPhi": k, "nTheta": k, "tolerance": 1e-3, "maxIter": 5}
    put(fc, f"constant/{n}/radiationProperties", d)

    def eps(q, b):
        if b["type"] not in ("wall", "interface"):
            return 1.0
        e = b.get("emissivity")
        if e is None and "_to_" in q:
            e = spec["bodies"].get(q.split("_to_")[1], {}).get("emissivity")
        return S.num(e, "emissivity") if e is not None else 0.9
    flat = ("empty", "wedge", "symmetry", "periodic")
    put(fc, f"constant/{n}/boundaryRadiationProperties", {q: {"type": "lookup", "emissivity": eps(q, b), "absorptivity": eps(q, b), "transmissivity": 0} for q, b in R.bc.items() if b["type"] not in flat})
    bc = lambda w: {q: ({"type": "cyclicAMI" if b["type"] == "periodic" else b["type"]} if b["type"] in flat else w) for q, b in R.bc.items()}
    if rad["model"] == "fvDOM":
        w = bc({"type": "greyDiffusiveRadiation", "value": uni(0.0)})
        field(fc, f"0/{n}/IDefault", "[1 0 -3 0 0 0 0]", 0.0, w)
        for i, q in enumerate(_mirror(info, R, k)):
            field(fc, f"0/{n}/ILambda_{i}_0", "[1 0 -3 0 0 0 0]", 0.0, {**w, **q})
        return {"Ii": {"solver": "smoothSolver", "smoother": "symGaussSeidel", "tolerance": 1e-8, "relTol": 0.01, "maxIter": 60}}    # 透明气体的方程没有对角优势，共轭梯度类的求解器会除以零
    field(fc, f"0/{n}/G", "[1 0 -3 0 0 0 0]", 0.0, bc({"type": "MarshakRadiation", "T": "T", "value": uni(0.0)}))
    return {"G": {"solver": "PBiCGStab", "preconditioner": "DILU", "tolerance": 1e-8, "relTol": 0.05}}


def _zones(fc, R, spec, info):
    """旋转区（MRF）和局部热源、体积力。"""
    s = info["scale"]
    acts, mrf, opt = [], {}, {}
    pre = f"constant/{R.reg}/" if R.reg else "constant/"

    def box(name, d):
        if d.get("box"):
            q = {"source": "boxToCell", "box": Raw("(" + " ".join(f"{x * s:.9g}" for x in d["box"][0]) + ") (" + " ".join(f"{x * s:.9g}" for x in d["box"][1]) + ");")}
        elif d.get("cylinder"):
            a, b, r = d["cylinder"]
            q = {"source": "cylinderToCell", "p1": [x * s for x in a], "p2": [x * s for x in b], "radius": float(r) * s}
        else:
            return None
        acts.extend([{"name": f"{name}Set", "type": "cellSet", "action": "new", **q}, {"name": name, "type": "cellZoneSet", "action": "new", "source": "setToCellZone", "set": f"{name}Set"}])
        return name
    lo, hi = (np.array(x, float) for x in info["bbox"])
    far = 10 * float(np.linalg.norm(hi - lo))                         # 整个区域都算：叶片通道的周期面由划网格的软件定，网格会伸到几何的外框以外
    every = {"box": [(lo - far).tolist(), (hi + far).tolist()]}
    for i, z in enumerate(spec["rotating"]):
        if z.get("body") and z["body"] != R.name or R.kind != "fluid":
            continue
        ax = np.array(z["axis"]) / np.linalg.norm(z["axis"])
        c = np.array(z["center"])
        if z.get("radius"):
            zone = box(f"rotating{i}", {"cylinder": [(c + ax * z["from"]).tolist(), (c + ax * z["to"]).tolist(), z["radius"]]})
        else:
            zone = box(f"rotating{i}", every)
        still = [n for n in R.patches if n not in z["walls"] and R.types[n] not in ("empty", "wedge")]      # 旋转区碰到的进出口、周期面也要写进来（OpenFOAM 不把 cyclicAMI 当成耦合面），否则那里的流量会被清零
        mrf[f"MRF{i}"] = {"cellZone": zone, "active": True, "nonRotatingPatches": still, "origin": (c * s).tolist(), "axis": ax.tolist(), "omega": Raw(f"constant {z['rpm'] * 2 * math.pi / 60:.10g};")}
    for i, q in enumerate(spec["sources"]):
        if q.get("body", R.name) != R.name:
            continue
        zone = box(q.get("name", f"source{i}"), q)
        where = {"selectionMode": "cellZone", "cellZone": zone} if zone else {"selectionMode": "all"}
        if q.get("heat") is not None:
            opt[f"heat{i}"] = {"type": "scalarSemiImplicitSource", "active": True, **where, "volumeMode": "absolute", "sources": {"h": {"explicit": fun(q["heat"], _slice(info, R)), "implicit": Raw("none;")}}}
        if q.get("porous"):
            opt[f"porous{i}"] = _porous(q["porous"], zone or box(f"porous{i}", every))
        if q.get("momentum"):
            opt[f"force{i}"] = {"type": "vectorSemiImplicitSource", "active": True, **where, "volumeMode": "specific", "sources": {"U": Raw("((" + " ".join(f"{x / (R.mat['rho'] if spec['physics'] != 'heat' and not spec['compressible'] else 1):.8g}" for x in q["momentum"]) + ") 0);")}}
    if spec["compressible"] and R.kind == "fluid" and spec["time"]["mode"] != "transient":     # 迭代初期会出现不合理的温度和速度，限幅防止发散；收敛后不起作用
        T = [spec["reference"]["temperature"]] + [S.peak(x["temperature"]) for x in spec["boundaries"].values() if x.get("temperature") is not None]
        opt["limitT"] = {"type": "limitTemperature", "active": True, "selectionMode": "all", "min": 0.25 * min(T), "max": 3 * max(T)}
        opt["limitU"] = {"type": "limitVelocity", "active": True, "selectionMode": "all", "max": 2.2 * 20.05 * math.sqrt(max(T))}
    if R.kind == "fluid" and spec["turbulence"]["model"] != "laminar":      # 头几步里偶尔有一两个扭曲单元的 ω 掉到零，湍流黏度跟着变成 1e15，整个流场就失控了。上限和 Fluent 默认的一样，是分子黏度的 1e5 倍，尺度很大时放宽；收敛后不起作用
        opt["limitNut"] = {"type": "limitTurbulenceViscosity", "active": True, "selectionMode": "all", "c": max(1e5, 0.1 * float(((spec.get("_re") or {}).get(R.name) or {}).get("Re") or 0))}
    if spec["physics"] == "heat":                                     # 只防发散：扭曲单元会让个别温度越过物理上的极限。限幅等于凭空加热或吸热，所以留出余量，正常情况下不起作用
        lo, hi = S.temperature_range(spec)
        if lo is not None or hi is not None:
            m = max(0.03 * (hi - lo), 0.05) if lo is not None and hi is not None else 1.0
            opt["range"] = {"type": "limitTemperature", "active": True, "selectionMode": "all", "min": max(lo - m, 1.0) if lo is not None else 1.0, "max": hi + m if hi is not None else 1e5}
    b = spec["bodies"].get(R.name) or {}
    if b.get("heat") is not None or b.get("heat_density") is not None:
        v = b.get("heat") if b.get("heat") is not None else b["heat_density"]
        opt["heat"] = {"type": "scalarSemiImplicitSource", "active": True, "selectionMode": "all", "volumeMode": "absolute" if b.get("heat") is not None else "specific", "sources": {"h": {"explicit": fun(v, _slice(info, R) if b.get("heat") is not None else 1), "implicit": Raw("none;")}}}
    if b.get("porous"):
        opt["porous"] = _porous(b["porous"], box("porous", every))
    if acts:
        put(fc, f"system/{R.reg + '/' if R.reg else ''}topoSetDict", {"actions": acts})
    else:
        config.remove(fc / f"system/{R.reg + '/' if R.reg else ''}topoSetDict")
    for name, d in (("MRFProperties", mrf), ("fvOptions", opt)):
        if d:
            put(fc, pre + name, d)
        else:
            config.remove(fc / (pre + name))


def _porous(p, zone):                                                # OpenFOAM 的多孔介质一定要写明单元区，整个区域也不例外
    d = S.vec(p["d"], "porous.d") if p.get("d") else [1 / S.num(p["permeability"])] * 3 if p.get("permeability") else [0, 0, 0]
    where = {"selectionMode": "cellZone", "cellZone": zone}
    return {"type": "explicitPorositySource", "active": True, **where, "explicitPorositySourceCoeffs": {"type": "DarcyForchheimer", **where, "DarcyForchheimerCoeffs": {"mu": scoped("thermo", "mu"), "d": d, "f": S.vec(p["f"], "porous.f") if p.get("f") else [0, 0, 0], "coordinateSystem": {"origin": [0, 0, 0], "rotation": {"type": "axes", "e1": [1, 0, 0], "e2": [0, 1, 0]}}}}}


def _slice(info, R):
    """二维、轴对称只算了一层：总功率按网格体积占真实体积的比例折算（二维按 1 米厚）。"""
    if info["dim"] == "3d":
        return 1.0
    if info["dim"] == "axi":
        return 5 / 360
    return float(np.ptp(R.M["points"][:, 2]))


def whole(info, R):
    """二维、轴对称只算了一层。监测量乘上这个数，就是每米厚度（二维）或整圈（轴对称）的值。"""
    return 1.0 if info["dim"] == "3d" else 72.0 if info["dim"] == "axi" else 1 / float(np.ptp(R.M["points"][:, 2]))


def solver(sym, tol, rel):
    return {"solver": "GAMG", "smoother": "DICGaussSeidel" if sym else "GaussSeidel", "tolerance": tol, "relTol": rel} if sym else {"solver": "PBiCGStab", "preconditioner": "DILU", "tolerance": tol, "relTol": rel}


def solution(spec, app, nc, corr, T, ref, pref, comp, tr):
    tol, q = spec["run"]["tolerance"], methods(spec, comp, corr)
    rx, rl = spec["numerics"].get("relax") or {}, q["relax"]
    nn = int(spec["numerics"].get("non_orthogonal", nc))
    TF = tnames(T)
    eq = f'"(U|h|e|{TF})"'
    s = {"p": solver(True, 1e-7 if not tr else 1e-6, 0.05 if not tr else 0.02), "Phi": solver(True, 1e-6, 0.01), eq: {"solver": "smoothSolver", "smoother": "symGaussSeidel", "tolerance": 1e-9 if not tr else 1e-7, "relTol": 0.05}}
    if comp:
        s["p"] = {"solver": "GAMG", "smoother": "GaussSeidel", "tolerance": 1e-8, "relTol": 0.05}
        s['"(rho|rhoFinal)"'] = {"solver": "PCG", "preconditioner": "DIC", "tolerance": 1e-8, "relTol": 0}
    if tr:
        s["pFinal"] = {**s["p"], "relTol": 0}
        s[eq[:-1] + 'Final"'] = {**s[eq], "relTol": 0}
        s["pcorr"] = {**solver(True, 1e-5, 0)}
        s["pcorrFinal"] = s["pcorr"]
        s["cellDisplacement"] = {"solver": "GAMG", "smoother": "GaussSeidel", "tolerance": 1e-8, "relTol": 0.001}
    out = {"solvers": s}
    r = {"pRefCell": 0, "pRefValue": pref} if ref else {}
    if tr:                                                            # 时间步自动（库朗数小于 1）用 PISO；时间步给定时可能很大，每步反复迭代到残差够小
        o = q["outer"]
        otol = float(spec["numerics"].get("outer_tolerance", 2e-4))
        out["PIMPLE"] = {"momentumPredictor": True, "nOuterCorrectors": o, "nCorrectors": q["correctors"], "nNonOrthogonalCorrectors": nn, **r}
        if o == 1:
            out["relaxationFactors"] = {"equations": {'".*"': 1}}
        else:
            out["PIMPLE"].update(consistent=not comp, **({"residualControl": {"p": {"tolerance": otol, "relTol": 0}, "U": {"tolerance": otol, "relTol": 0}}} if o > 3 else {}))
            out["relaxationFactors"] = {"fields": {"p": rl["p"] if "p" in rx or not comp else min(rl["p"], 0.7), "pFinal": 1, **({"rho": rl["rho"], "rhoFinal": 1} if comp else {})},
                                        "equations": {"U": rl["u"], f'"({TF})"': rl["turbulence"], '"(h|e)"': rl["energy"], f'"(U|h|e|{TF})Final"': 1}}
    else:
        rc = {"p": tol, "U": tol, f'"(h|e|{TF})"': tol}
        out["SIMPLE"] = {"consistent": q["algorithm"] == "simplec", "nNonOrthogonalCorrectors": nn, "residualControl": rc, **r, **({"rhoMinFactor": 0.1, "rhoMaxFactor": 4, "pMinFactor": 0.1, "pMaxFactor": 4, "transonic": False} if comp else {})}
        if comp:
            s['"(h|e)"'] = {"solver": "PBiCGStab", "preconditioner": "DILU", "tolerance": 1e-10, "relTol": 0.05}
        out["relaxationFactors"] = {"fields": {"p": rl["p"], **({"rho": rl["rho"]} if comp else {})}, "equations": {"U": rl["u"], f'"({TF})"': rl["turbulence"], '"(h|e)"': rl["energy"]}}
    out["potentialFlow"] = {"nNonOrthogonalCorrectors": max(nn * 3, 3), **({"PhiRefCell": 0, "PhiRefValue": 0} if ref else {})}
    return out


# ---------------------------------------------------------------- 传热（多区域）
def fluid_thermo(m, spec, buoy):
    """chtMultiRegion 的流体热物性：气体用不可压理想气体（密度只随温度变），液体用 Boussinesq 或常密度。"""
    if m["phase"] == "gas" and spec["compressible"]:
        return gas_thermo(m, spec, "heRhoThermo")
    T0, p0 = spec["reference"]["temperature"], spec["reference"]["pressure"]
    if m["phase"] == "gas" and m["name"] != "custom":
        eos, q = "incompressiblePerfectGas", {"pRef": p0}
    elif buoy and m.get("beta"):
        eos, q = "Boussinesq", {"rho0": m["rho"], "T0": T0, "beta": m["beta"]}
    else:
        eos, q = "rhoConst", {"rho": m["rho"]}
    return {"thermoType": {"type": "heRhoThermo", "mixture": "pureMixture", "transport": "const", "thermo": "hConst", "equationOfState": eos, "specie": "specie", "energy": "sensibleEnthalpy"},
            "mixture": {"specie": {"molWeight": m["W"] * 1000}, "equationOfState": q, "thermodynamics": {"Cp": m["cp"], "Hf": 0}, "transport": {"mu": m["mu"], "Pr": m["mu"] * m["cp"] / m["k"]}}}


def solid_thermo(m):
    return {"thermoType": {"type": "heSolidThermo", "mixture": "pureMixture", "transport": "constIso", "thermo": "hConst", "equationOfState": "rhoConst", "specie": "specie", "energy": "sensibleEnthalpy"},
            "mixture": {"specie": {"molWeight": 50}, "transport": {"kappa": m["k"]}, "thermodynamics": {"Hf": 0, "Cp": m["cp"]}, "equationOfState": {"rho": m["rho"] or 1000}}}


def _heat(case, fc, info, spec, regs):
    from . import warm
    tr = spec["time"]["mode"] == "transient"
    pref, Tref = spec["reference"]["pressure"], spec["reference"]["temperature"]
    g = spec["gravity"] or [0, 0, 0]
    buoy = bool(spec["gravity"])
    init = spec.get("initial") or {}
    T0 = S.num(init["temperature"], "initial.temperature") if init.get("temperature") is not None else Tref
    put(fc, "constant/regionProperties", {"regions": Raw("(" + " ".join(f"{k} ({' '.join(r.name for r in regs if r.kind == k)})" for k in ("fluid", "solid")) + ");")})
    put(fc, "constant/g", {"dimensions": Raw("[0 1 -2 0 0 0 0];"), "value": g}, "uniformDimensionedVectorField")
    cells = 0
    imp = spec["numerics"].get("coupling", "explicit") == "implicit"     # 隐式耦合要求接触面两侧在同一个核上，并行时常常不满足
    for R in regs:
        n = R.reg
        cells += int(max(R.M["owner"].max(), R.M["neighbour"].max())) + 1
        t0 = S.at(spec["bodies"].get(R.name, {}).get("temperature", T0))
        nc, corr = grade(case, R.name)
        field(fc, f"0/{n}/T", DIM["T"], t0, {q: t_bc(R, q, b, t0, imp) for q, b in R.bc.items()})
        pfix = {q: {"type": "calculated", "value": uni(pref)} if R.types[q] not in ("empty", "wedge", "symmetry", "cyclicAMI") else {"type": R.types[q]} for q in R.patches}
        field(fc, f"0/{n}/p", DIM["p"], pref, pfix)
        ray = _radiation(fc, R, spec, tr, info)
        if R.kind == "solid":
            put(fc, f"constant/{n}/thermophysicalProperties", solid_thermo(R.mat))
            q = spec["numerics"]                                      # 四面体网格上，格林-高斯梯度加限制修正会让导热温差偏小 5% 左右；最小二乘对线性分布没有误差
            sn = q.get("normal") or ("corrected" if ortho(case, R.name) < 70 else "limited")
            sn = options.NORMAL[sn][1] if sn in options.NORMAL else sn
            put(fc, f"system/{n}/fvSchemes", {"ddtSchemes": {"default": "Euler" if tr else "steadyState"}, "gradSchemes": {"default": options.grad(q.get("gradient") or "leastSquares")}, "divSchemes": {"default": "none"}, "laplacianSchemes": {"default": f"Gauss linear {sn}"}, "interpolationSchemes": {"default": "linear"}, "snGradSchemes": {"default": sn}})
            h = {"solver": "PCG", "preconditioner": "DIC", "tolerance": 1e-10, "relTol": 0.01}
            if imp and len(regs) > 1:
                h = {"solver": "PBiCGStab", "preconditioner": "DILU", "tolerance": 1e-10, "relTol": 0.01}
            put(fc, f"system/{n}/fvSolution", {"solvers": {"h": h, "hFinal": {**h, "relTol": 0}}, ("PIMPLE" if tr else "SIMPLE"): {"nNonOrthogonalCorrectors": max(nc, 1)}, "relaxationFactors": {"equations": {"h": 1, "hFinal": 1}}})
            _zones(fc, R, spec, info)
            continue
        T = Turb(R)
        un = {q: float(np.linalg.norm(b["velocity"])) if isinstance(b.get("velocity"), list) else S.peak(v) if (v := speed(R, q, b)) is not None else None for q, b in R.bc.items() if b["type"] in ("inlet", "outlet", "freestream", "opening")}
        field(fc, f"0/{n}/U", DIM["U"], uni([0, 0, 0]), {q: u_bc(R, q, b, T, tr, spec["compressible"]) for q, b in R.bc.items()}, "volVectorField")
        field(fc, f"0/{n}/p_rgh", DIM["p"], pref, {q: p_bc(R, q, b, "prgh", pref, R.mat["rho"]) for q, b in R.bc.items()})
        v0 = {**T.values(), "ReThetat": 200.0, "gammaInt": 1.0}
        for f in T.fields():
            field(fc, f"0/{n}/{f}", T.dim(f), uni(v0[f]), {q: turb_bc(T, f, q, b, un.get(q)) for q, b in R.bc.items()}, T.cls(f))
        field(fc, f"0/{n}/alphat", DIM["alphat"], 0.0, {q: _alphat(b, T) for q, b in R.bc.items()})
        put(fc, f"constant/{n}/thermophysicalProperties", fluid_thermo(R.mat, spec, buoy))
        put(fc, f"constant/{n}/turbulenceProperties", turbulence(T))
        put(fc, f"constant/{n}/g", {"dimensions": Raw("[0 1 -2 0 0 0 0];"), "value": g}, "uniformDimensionedVectorField")
        _zones(fc, R, spec, info)
        put(fc, f"system/{n}/fvSchemes", schemes(spec, corr, True, tr, T))
        ref = not any(p_fixes(R, q) for q in R.patches)
        r = {"pRefCell": 0, "pRefValue": pref} if ref else {}
        TF = tnames(T)
        eq = f'"(U|{TF})"'
        rx = spec["numerics"].get("relax") or {}
        s = {"p_rgh": {"solver": "GAMG", "smoother": "DICGaussSeidel", "tolerance": 1e-8, "relTol": 0.02, "maxIter": 30}, eq: {"solver": "PBiCGStab", "preconditioner": "DILU", "tolerance": 1e-10, "relTol": 0.05}, "h": {"solver": "PBiCGStab", "preconditioner": "DILU", "tolerance": 1e-10, "relTol": 0.01}, '"rho.*"': {"solver": "PCG", "preconditioner": "DIC", "tolerance": 1e-8, "relTol": 0}}
        nn = int(spec["numerics"].get("non_orthogonal", nc))
        if tr:
            s.update({"p_rghFinal": {**s["p_rgh"], "relTol": 0}, eq[:-1] + 'Final"': {**s[eq], "relTol": 0}, "hFinal": {**s["h"], "relTol": 0}})
            sol = {"solvers": s, "PIMPLE": {"momentumPredictor": True, "nCorrectors": 2, "nNonOrthogonalCorrectors": nn, **r}, "relaxationFactors": {"equations": {'".*"': 1}}}
        else:
            u = rx.get("u", 0.6 if not buoy else 0.4)
            sol = {"solvers": s, "SIMPLE": {"frozenFlow": warm.wanted(R, spec) and warm.constant(R), "momentumPredictor": True, "nNonOrthogonalCorrectors": nn, "rhoMin": 1e-3, "rhoMax": 1e5, **r}, "relaxationFactors": {"fields": {"p_rgh": rx.get("p", 0.5 if buoy else 1 - 0.8 * u), "rho": rx.get("rho", 1)}, "equations": {"U": u, "h": rx.get("energy", 1.0 if not buoy else 0.8), f'"({TF})"': rx.get("turbulence", 0.6)}}}
        if ray:
            sol["solvers"].update(ray)
            sol["relaxationFactors"].setdefault("equations", {}).update({'"(ILambda.*|G)"': 1.0})     # 写上 1，OpenFOAM 会保证对角占优
        put(fc, f"system/{n}/fvSolution", sol)
    first = [{**warm.write(case, fc, info, spec, R), "patches": {n: {"type": q["type"], "n": q["n"], "owner": R.M["owner"][q["start"]:q["start"] + q["n"]]} for n, q in R.patches.items()}} for R in regs if warm.wanted(R, spec)]
    fluids = [R for R in regs if R.kind == "fluid"]
    frozen = bool(fluids) and len(first) == len(fluids) and all(q["frozen"] for q in first)
    app = "chtMultiRegionFoam" if tr else "chtMultiRegionSimpleFoam"
    put(fc, "system/fvSchemes", {"ddtSchemes": {}, "gradSchemes": {}, "divSchemes": {}, "laplacianSchemes": {}, "interpolationSchemes": {}, "snGradSchemes": {}})
    loops = int(spec["numerics"].get("energy_loops", 5 if len(regs) > 1 else 0))     # 每步多解几遍能量方程，固体和流体的温度更快对上
    put(fc, "system/fvSolution", {"PIMPLE": {"nOuterCorrectors": int(spec["numerics"].get("outer", 1))}} if tr else {"SIMPLE": {"energyCoupling": {"iterations": loops}} if loops else {}})
    U = max([v["U"] for v in spec["_re"].values()] or [0])
    fl = next((r for r in regs if r.kind == "fluid"), regs[0])
    put(fc, "system/controlDict", control(app, spec, tr, functions(regs, spec, info, "prgh", tr), _dt0(fl, case, spec, U) if fl.kind == "fluid" else spec["time"].get("end", 1) / 500))
    return {"app": app, "regions": [r.name for r in regs], "np": _cores(case, spec, cells), "cells": cells, "potential": False, "transient": tr, "warm": first, "frozen": frozen, "mode": "prgh", "still": not buoy and not spec["rotating"] and not any(b["type"] in ("inlet", "outlet", "opening", "freestream") or b.get("velocity") is not None or b.get("rotate") for b in spec["boundaries"].values()) and not any("momentum" in q for q in spec["sources"]), "rho": fl.mat["rho"], "dim": info["dim"], "whole": whole(info, regs[0]), "probes": list(spec["monitor"].get("probes") or {}), "coef": [c for r in regs if r.kind == "fluid" for c in coefficients(r, spec, whole(info, r))]}
