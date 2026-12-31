"""仿真设置（case.yaml）的定义、补全和检查。写错时报出具体是哪一项、可以怎么写。

除了几何尺寸（跟几何脚本的单位走，默认毫米），其余全部是国际单位；也可以写带单位的字符串，如 "25 C"、"3 bar"、"12 L/min"。
"""
from __future__ import annotations

import difflib
import math
import re
from copy import deepcopy

import numpy as np

from . import materials
from .config import SimError
from .foam import options

G = 9.81
UNIT = {
    "k": 1, "pa": 1, "kpa": 1e3, "mpa": 1e6, "gpa": 1e9, "bar": 1e5, "mbar": 100, "atm": 101325, "psi": 6894.757, "mmh2o": 9.80665, "mmhg": 133.322, "torr": 133.322,
    "m/s": 1, "km/h": 1 / 3.6, "mm/s": 1e-3, "cm/s": 1e-2, "kn": 0.514444, "mph": 0.44704, "ft/s": 0.3048,
    "m3/s": 1, "m3/h": 1 / 3600, "m3/min": 1 / 60, "l/s": 1e-3, "l/min": 1e-3 / 60, "lpm": 1e-3 / 60, "ml/min": 1e-6 / 60, "ml/s": 1e-6, "cfm": 4.719474e-4, "l/h": 1e-3 / 3600,
    "kg/s": 1, "g/s": 1e-3, "kg/h": 1 / 3600, "kg/min": 1 / 60, "g/min": 1e-3 / 60,
    "w": 1, "kw": 1e3, "mw": 1e-3, "w/m2": 1, "w/cm2": 1e4, "kw/m2": 1e3, "w/m2k": 1, "w/m3": 1, "w/mk": 1,
    "n": 1, "knf": 1e3, "mn": 1e6, "kgf": 9.80665, "n/mm2": 1e6, "s": 1, "ms": 1e-3, "us": 1e-6, "min": 60, "h": 3600, "hz": 1, "rpm": 1, "rad/s": 60 / (2 * math.pi),
    "kg/m3": 1, "g/cm3": 1e3, "pas": 1, "cp": 1e-3, "mpas": 1e-3, "m2/s": 1, "%": 0.01, "g": 9.81, "m": 1, "mm": 1e-3, "um": 1e-6, "cm": 1e-2,
}


def num(v, where="", length=False):
    """数字或带单位的字符串 -> 数字。"""
    if isinstance(v, bool) or v is None:
        raise SimError(f"{where} 应该是数字，现在是 {v}")
    if isinstance(v, (int, float)):
        if not math.isfinite(v):
            raise SimError(f"{where} 不是有限的数")
        return float(v)
    s = str(v).strip()
    m = re.fullmatch(r"([-+]?[\d.]+(?:[eE][-+]?\d+)?)\s*(.*)", s)
    if not m:
        raise SimError(f"{where} 看不懂：{v!r}。写数字（国际单位）或带单位，如 \"25 C\"、\"3 bar\"、\"12 L/min\"")
    x, u = float(m[1]), m[2].strip()
    if not u:
        return x
    key = u.lower().replace("·", "").replace("*", "").replace("^", "").replace("²", "2").replace("³", "3").replace("(", "").replace(")", "").replace("°", "").replace("℃", "c").replace(" ", "").replace("deg", "")
    if key == "c":
        return x + 273.15
    if key == "f":
        return (x - 32) / 1.8 + 273.15
    if key == "kn" and u == "kN":
        return x * 1e3
    if key == "mw" and u.startswith("MW"):
        return x * 1e6
    if key == "mpa" and u.startswith("mP"):
        return x * 1e-3
    if key in UNIT:
        return x * UNIT[key]
    raise SimError(f"{where} 的单位“{u}”不认识")


def num3(v) -> str:
    """三位有效数字，给人看的写法：7630、1.2×10⁷。"""
    if not v:
        return "0"
    e = math.floor(math.log10(abs(v)))
    if -4 <= e < 6:
        return f"{round(v, 2 - e):g}"
    return f"{v / 10 ** e:.3g}×10" + str(e).translate(str.maketrans("-0123456789", "⁻⁰¹²³⁴⁵⁶⁷⁸⁹"))


def vec(v, where="", n=3):
    if isinstance(v, str):
        v = v.strip("()[] ").replace(",", " ").split()
    if not isinstance(v, (list, tuple)) or len(v) not in (n, 2):
        raise SimError(f"{where} 应该是 {n} 个数的列表，如 [0, 0, 1]")
    return [num(x, where) for x in v] + [0.0] * (n - len(v))


def _only(d, allowed, where):
    if not isinstance(d, dict):
        raise SimError(f"{where} 应该是一组键值，现在是 {d!r}")
    for k in d:
        if k not in allowed:
            near = difflib.get_close_matches(str(k), allowed, 1, 0.5)
            raise SimError(f"{where} 里不认识 {k}" + (f"，是不是想写 {near[0]}？" if near else "。") + f"可用：{'、'.join(allowed)}")


TOP = ["title", "physics", "time", "bodies", "materials", "boundaries", "gravity", "reference", "turbulence", "compressible", "radiation", "rotating", "sources", "initial", "mesh", "numerics", "run", "monitor", "structure", "fsi", "overrides", "notes"]
BC = {
    "inlet": ["velocity", "flow", "mass_flow", "mach", "total_pressure", "pressure", "direction", "profile", "temperature", "turbulence", "swirl"],
    "outlet": ["pressure", "flow", "mass_flow", "velocity", "temperature", "backflow", "average"],
    "freestream": ["velocity", "mach", "direction", "pressure", "temperature", "turbulence"],
    "opening": ["pressure", "temperature", "turbulence"],
    "wall": ["slip", "velocity", "rotate", "roughness", "temperature", "heat_flux", "heat", "convection", "emissivity", "contact_resistance", "adiabatic"],
    "symmetry": [],
    "periodic": ["pair", "offset", "axis", "center", "angle"],
    # 结构
    "fixed": ["x", "y", "z", "temperature"],
    "displacement": ["x", "y", "z", "table", "temperature"],
    "pressure": ["value", "table"],
    "force": ["value", "table", "point"],
    "traction": ["value", "table"],
    "gravity": [],
    "spring": ["stiffness"],
    "free": ["temperature"],
}
FLOW_BC, STRUCT_BC = {"inlet", "outlet", "freestream", "opening", "wall", "symmetry", "periodic"}, {"fixed", "displacement", "pressure", "force", "traction", "spring", "free", "symmetry", "wall"}
TURB, HIGHRE, LOWRE, LES = options.TURB, options.HIGHRE, options.LOWRE, options.LES

def is_density(s) -> bool:
    """选了密度基求解器。"""
    return isinstance(s.get("numerics"), dict) and options.numerics({"solver": s["numerics"].get("solver")}, False)["solver"] == "density"


def sound(m, T) -> float:
    """理想气体的声速。"""
    R = 8.314462618 / m["W"]
    return math.sqrt(m["cp"] / (m["cp"] - R) * R * T)


def names(info):
    """可以设边界的名字 -> 所属部件。"""
    out = {}
    for f in (info["faces"] if info["dim"] == "3d" else info["edges"]):
        if len(f["bodies"]) == 1 and f["name"] != "front_back":
            out.setdefault(f["name"], set()).update(f["bodies"])
    return out


def normalize(raw: dict, info: dict) -> dict:
    """检查并补全。返回可以直接用来生成求解器文件的设置；`_note` 里是自动做的决定和提醒。"""
    if not isinstance(raw, dict):
        raise SimError("设置应该是一组键值（YAML 或 JSON 对象）")
    if raw.get("physics") == "openfoam":                              # 直接用 OpenFOAM 文件写的算例
        from .foam import free
        return free.normalize(raw, None, info)
    s = {k: v for k, v in deepcopy(raw).items() if not str(k).startswith("_")}
    _only(s, TOP, "设置")
    note = []
    kinds = {b["name"]: b["kind"] for b in info["bodies"]}
    phys = s.get("physics")
    if phys is None:
        phys = "structure" if set(kinds.values()) == {"solid"} else "heat" if any("temperature" in (b or {}) or "heat" in str(b) for b in (s.get("boundaries") or {}).values()) else "flow"
    phys = {"flow": "flow", "heat": "heat", "cht": "heat", "thermal": "heat", "structure": "structure", "structural": "structure", "fsi": "fsi"}.get(str(phys).lower())
    if not phys:
        raise SimError("physics 只能是 flow（流场）、heat（传热，含共轭传热）、structure（结构）、fsi（流固耦合）")
    s["physics"] = phys
    if phys in ("flow", "fsi") and "fluid" not in kinds.values():
        raise SimError("几何里没有流体域（fluid），不能算流场")
    if phys in ("structure", "fsi") and "solid" not in kinds.values():
        raise SimError("几何里没有固体（solid），不能算结构")
    if info["dim"] == "axi" and phys == "fsi":
        raise SimError("轴对称的流固耦合还不支持，请用二维或三维")
    # 时间
    t = s.get("time", "steady")
    if isinstance(t, str):
        t = {"mode": t}
    _only(t, ["mode", "end", "dt", "co", "save", "average_from", "start_from"], "time")
    mode = t.get("mode") or ("transient" if "end" in t else "steady")
    s["_co"] = num(t["co"], "time.co") if t.get("co") is not None else None        # 用户自己给的库朗数
    if mode not in ("steady", "transient"):
        raise SimError("time 写 steady（稳态），或 {end: 结束时间, dt: 时间步, save: 保存多少帧}（瞬态）")
    if mode == "transient":
        if "end" not in t:
            raise SimError("瞬态需要 time.end（结束时间，秒）")
        t["end"] = num(t["end"], "time.end")
        t["dt"] = None if t.get("dt") in (None, "auto") else num(t["dt"], "time.dt")
        t["co"] = num(t.get("co", 0.8), "time.co")
        t["save"] = int(num(t.get("save", 40), "time.save"))
        if t["end"] <= 0 or t["save"] < 1:
            raise SimError("time.end 要大于 0，time.save 至少 1")
    t["mode"] = mode
    s["time"] = t
    # 参考状态
    ref = s.get("reference") or {}
    _only(ref, ["temperature", "pressure", "velocity", "length", "area", "density"], "reference")
    ref = {k: num(v, f"reference.{k}") for k, v in ref.items()}
    _metres(info, ref, "reference", note)
    bc_raw = s.get("boundaries") or {}
    temps = []
    for n, b in bc_raw.items():
        if isinstance(b, dict) and b.get("temperature") is not None and not isinstance(b["temperature"], dict):
            temps.append(num(b["temperature"], f"boundaries.{n}.temperature"))
    inlet_t = [num(b["temperature"], n) for n, b in bc_raw.items() if isinstance(b, dict) and b.get("type") in ("inlet", "freestream") and b.get("temperature") is not None and not isinstance(b["temperature"], dict)]
    ref.setdefault("temperature", sum(inlet_t) / len(inlet_t) if inlet_t else sum(temps) / len(temps) if temps else 298.15)
    ref.setdefault("pressure", 101325.0)
    s["reference"] = ref
    for T in temps:
        if not 1 < T < 6000:
            raise SimError(f"温度 {T:g} K 不合理。温度用开尔文，或写成 \"25 C\"")
    # 材料
    mats = s.get("materials") or {}
    _only(mats, list(mats), "materials")
    bodies = s.get("bodies") or {}
    s["_mat"], s["bodies"] = {}, {}
    for n in bodies:
        if n not in kinds:
            raise SimError(f"bodies 里的 {n} 不是几何里的部件。现有：{'、'.join(kinds)}")
    for n, k in kinds.items():
        b = bodies.get(n)
        b = {"material": b} if isinstance(b, str) else dict(b or {})
        own = {q: b.pop(q) for q in (FLUID_KEYS if k == "fluid" else SOLID_KEYS) if q in b}     # 物性直接写在部件下面也行
        if own:
            b["material"] = {**({"base": b["material"]} if isinstance(b.get("material"), str) else b.get("material") or {}), **own}
        _only(b, ["material", "heat", "heat_density", "temperature", "porous", "rotate", "acceleration", "emissivity"], f"bodies.{n}")
        used = phys in ("heat", "fsi") or (phys == "flow") == (k == "fluid")
        if "material" not in b:
            if not used:
                continue
            b["material"] = "air" if k == "fluid" else "aluminium"
            note.append(f"{n} 没有指定材料，先按{'空气' if k == 'fluid' else '铝合金 6061'}计算")
        s["_mat"][n] = _material(b["material"], k, mats, ref, n, phys)
        for q in ("heat", "heat_density", "temperature", "emissivity"):
            if q in b:
                b[q] = _value(b[q], f"bodies.{n}.{q}")
        if "porous" in b:
            b["porous"] = _porous(b["porous"], f"bodies.{n}.porous")
        s["bodies"][n] = b
    # 边界
    avail = names(info)
    s["boundaries"] = _boundaries(bc_raw, avail, kinds, phys, info, note, s)
    # 重力
    g = s.get("gravity")
    if g is True:
        g = [0, 0, -G] if info["dim"] == "3d" else [0, -G, 0]
        note.append(f"重力方向取 {'−Z' if info['dim'] == '3d' else '−Y'}")
    s["gravity"] = vec(g, "gravity") if g else None
    if s["gravity"] and info["dim"] == "axi" and abs(s["gravity"][1]) + abs(s["gravity"][2]) > 1e-9:
        raise SimError("轴对称问题的重力只能沿 X 轴（对称轴）")
    # 旋转区、热源
    s["rotating"] = [_rotating(r, i, kinds) for i, r in enumerate(_aslist(s.get("rotating")))]
    s["sources"] = [_source(r, i, kinds) for i, r in enumerate(_aslist(s.get("sources")))]
    s["compressible"] = bool(s.get("compressible", False))
    if is_density(s):
        if phys != "flow":
            raise SimError("密度基求解器（numerics.solver: density）只用于 physics: flow")
        bad = [n for n, k in kinds.items() if k == "fluid" and s["_mat"][n].get("phase") != "gas"]
        if bad:
            raise SimError(f"密度基求解器只能算气体，{'、'.join(bad)} 不是气体")
        s["compressible"] = True
    rad = s.get("radiation")
    if rad:
        rad = {"model": "fvDOM"} if rad is True else {"model": rad} if isinstance(rad, str) else dict(rad)
        _only(rad, ["model", "absorption", "rays"], "radiation")
        rad["model"] = {"fvdom": "fvDOM", "dom": "fvDOM", "p1": "P1"}.get(str(rad.get("model", "fvDOM")).lower()) or _err("radiation 只能是 fvDOM 或 P1")
    s["radiation"] = rad or None
    if phys != "structure":
        _turbulence(s, info, kinds, note)
        _drive(s, info, kinds)
        _sides(s, info, note)
        _sector(s, info, note)
        _turning(s, info, note)
    # 网格、数值、运行
    m = s.get("mesh") or {}
    m = {"quality": m} if isinstance(m, str) else m
    _only(m, ["quality", "size", "bodies", "refine", "layers", "mesher", "growth", "curvature", "quads", "structured", "divisions", "thickness", "wake", "sweep", "kind"], "mesh")
    m.setdefault("quality", "medium")
    if m["quality"] not in ("coarse", "medium", "fine"):
        raise SimError("mesh.quality 只能是 coarse、medium、fine")
    for r in m.get("refine") or []:
        _only(r, ["faces", "size", "level", "distance", "box", "cylinder", "body"], "mesh.refine 的一项")
        for f in _aslist(r.get("faces")):
            if f not in avail and not any(f == e["name"] for e in (info["faces"] if info["dim"] == "3d" else info["edges"])):
                raise SimError(f"mesh.refine 里的面 {f} 不存在。现有：{'、'.join(avail)}")
    if isinstance(m.get("layers"), dict):
        _only(m["layers"], ["n", "first", "ratio", "thickness", "y_plus", "faces"], "mesh.layers")
    for n in (m.get("bodies") or {}):
        if n not in kinds:
            raise SimError(f"mesh.bodies 里的 {n} 不是部件")
        _only(m["bodies"][n], ["size", "quality", "mesher"], f"mesh.bodies.{n}")
    s["mesh"] = m
    n = s.get("numerics") or {}
    _only(n, ["solver", "flux", "order", "convection", "turbulence_convection", "energy_convection", "gradient", "limiter", "limiter_coeff", "normal", "time_scheme", "algorithm", "relax", "outer", "correctors", "non_orthogonal", "outer_tolerance", "potential_init", "coupling", "energy_loops", "coupled_flow", "ddt"], "numerics")
    s["numerics"] = {"order": "second", **options.numerics(n, s["time"]["mode"] == "transient"), "relax": options.relax(n.get("relax"), num)}
    r = s.get("run") or {}
    _only(r, ["iterations", "tolerance", "cores", "time_limit", "monitor_tolerance"], "run")
    r.setdefault("iterations", 8000 if s["numerics"]["solver"] == "density" else 2000 if phys != "heat" else 2500)
    r["iterations"], r["tolerance"] = int(num(r["iterations"], "run.iterations")), num(r.get("tolerance", 1e-5 if info["dim"] == "3d" else 1e-6), "run.tolerance")
    s["run"] = r
    mo = s.get("monitor") or {}
    _only(mo, ["forces", "probes", "faces"], "monitor")
    if mo.get("forces"):
        fs = _aslist(mo["forces"])
        for f in fs:
            _only(f, ["faces", "drag", "lift", "area", "length", "velocity", "center", "density", "name"], "monitor.forces")
            for q in _aslist(f.get("faces")):
                if q not in {x["name"] for x in (info["faces"] if info["dim"] == "3d" else info["edges"])}:
                    raise SimError(f"monitor.forces 的面 {q} 不存在。现有：{'、'.join(avail)}")
            _metres(info, f, "monitor.forces", note)
        for i, f in enumerate(fs):
            f.setdefault("name", f"force{i}" if i else "force")
        mo["forces"] = fs
    if mo.get("probes"):
        pr = mo["probes"]
        if isinstance(pr, list):
            pr = {f"P{i + 1}": q for i, q in enumerate(pr if pr and isinstance(pr[0], (list, dict)) else [pr])}
        mo["probes"] = {str(k): vec([*q, 0] if len(q) == 2 else q, f"monitor.probes.{k}") for k, q in pr.items()}
    s["monitor"] = mo
    if phys in ("structure", "fsi"):
        s["structure"] = _structure(s.get("structure") or {}, s, kinds, note)
    elif s.get("structure"):
        raise SimError("structure 只用于 physics: structure 或 fsi")
    if phys == "fsi":
        f = s.get("fsi") or {}
        _only(f, ["mode", "relaxation", "tolerance", "iterations", "coupling_dt"], "fsi")
        f.setdefault("mode", "two-way")
        if f["mode"] not in ("one-way", "two-way"):
            raise SimError("fsi.mode 只能是 one-way（只把流体载荷传给固体）或 two-way（双向）")
        s["fsi"] = f
        _soft(s, info, note)
    ov = s.get("overrides") or {}
    for k in ov:
        if not re.fullmatch(r"(system|constant|0)/[\w/.]+|ccx", str(k)) or ".." in str(k):
            raise SimError(f"overrides 的键应该是求解器文件，如 system/fvSolution、constant/transportProperties、0/U，或 ccx；现在是 {k}")
    s["overrides"] = ov
    s["_note"], s["_dim"] = note, info["dim"]
    return s


def _metres(info, d, where, note):
    """参考长度、面积用米和平方米。几何多半是毫米，忘了换算会差一千倍，雷诺数和系数全错：比整个模型还大得多的，当成几何单位换算过来，并说明。"""
    c, three = info["scale"], info["dim"] == "3d"
    D = float(np.ptp(np.array(info["bbox"], float), axis=0).max()) * c
    for k, top, q, u in (("length", 10 * D, c, "m"), ("area", 100 * D * (D if three else max(D, 1.0)), c * c if three else c, "m²")):
        v = d.get(k)
        if c < 1 and isinstance(v, (int, float)) and v > top > 0:
            d[k] = v * q
            note.append(f"{where} 的 {k} 单位是 {u}，写的 {v:g} 比整个模型（{D:.3g} m）大得多，看来是按 {info['unit']} 写的，已经当成 {d[k]:g} {u}")


def _err(m):
    raise SimError(m)


def _aslist(v):
    return [] if v is None else list(v) if isinstance(v, (list, tuple)) else [v]


def _value(v, where):
    """常数，或随时间变化：{table: [[t, v], ...]}、{sine: {mean, amplitude, frequency}}。"""
    if isinstance(v, dict):
        if "table" in v:
            tb = [[num(a, where), num(b, where)] for a, b in v["table"]]
            if any(b[0] <= a[0] for a, b in zip(tb, tb[1:])):
                raise SimError(f"{where}.table 的时间要递增")
            return {"table": tb}
        if "sine" in v:
            q = v["sine"]
            _only(q, ["mean", "amplitude", "frequency", "phase"], where + ".sine")
            return {"sine": {"mean": num(q.get("mean", 0), where), "amplitude": num(q["amplitude"], where), "frequency": num(q["frequency"], where), "phase": num(q.get("phase", 0), where)}}
        raise SimError(f"{where} 随时间变化时写 {{table: [[时间, 值], ...]}} 或 {{sine: {{mean, amplitude, frequency}}}}")
    return num(v, where)


def at(v, t=0.0):
    """随时间变化的量在时刻 t 的值。"""
    if isinstance(v, dict):
        if "table" in v:
            a = np.array(v["table"], float)
            return float(np.interp(t, a[:, 0], a[:, 1]))
        q = v["sine"]
        return q["mean"] + q["amplitude"] * math.sin(2 * math.pi * q["frequency"] * t + q["phase"])
    return v


def span(v):
    """（可能随时间变化的）量的最小值和最大值。"""
    if isinstance(v, dict):
        if "table" in v:
            return min(b for _, b in v["table"]), max(b for _, b in v["table"])
        q = v["sine"]
        return q["mean"] - abs(q["amplitude"]), q["mean"] + abs(q["amplitude"])
    return v, v


def temperature_range(s):
    """传热问题里温度不可能超出的范围 (下限, 上限)：没有冷源时不会低于最低的边界温度，没有热源时不会高于最高的。没有限制的一侧是 None。"""
    T, Q = [s["reference"]["temperature"]], [0.0]
    for b in s["boundaries"].values():
        T += [x for v in (b.get("temperature"), (b.get("convection") or {}).get("temperature")) if v is not None for x in span(v)]
        Q += [x for k in ("heat", "heat_flux") if b.get(k) is not None for x in span(b[k])]
    for b in s["bodies"].values():
        T += list(span(b["temperature"])) if b.get("temperature") is not None else []
        Q += [x for k in ("heat", "heat_density") if b.get(k) is not None for x in span(b[k])]
    Q += [x for q in s["sources"] if q.get("heat") is not None for x in span(q["heat"])]
    if (s.get("initial") or {}).get("temperature") is not None:
        T.append(num(s["initial"]["temperature"], "initial.temperature"))
    return min(T) if min(Q) >= 0 else None, max(T) if max(Q) <= 0 else None


def peak(v):
    if isinstance(v, dict):
        return max(abs(b) for _, b in v["table"]) if "table" in v else abs(v["sine"]["mean"]) + abs(v["sine"]["amplitude"])
    return abs(v)


FLUID_KEYS = ["rho", "mu", "nu", "cp", "k", "beta", "W", "phase", "base", "viscosity", "label"]
SOLID_KEYS = ["rho", "cp", "k", "E", "nu", "alpha", "yield", "plastic", "base", "label", "hyperelastic", "damping"]


def _material(m, kind, mats, ref, body, phys):
    if isinstance(m, str) and m in mats:
        m = mats[m]
    if isinstance(m, str):
        got = materials.fluid(m, ref["temperature"], ref["pressure"]) if kind == "fluid" else materials.solid(m)
        if got:
            return got
        lib = [*materials.GAS, *materials.LIQUID] if kind == "fluid" else [*materials.SOLID]
        near = difflib.get_close_matches(m.lower(), lib, 3, 0.4)
        raise SimError(f"{body} 的材料 {m} 不在库里" + (f"，相近的有 {'、'.join(near)}" if near else "") + f"。库里有：{'、'.join(lib)}；也可以在 materials 里自己定义")
    if not isinstance(m, dict):
        raise SimError(f"{body} 的 material 写材料名，或直接给物性")
    keys = FLUID_KEYS if kind == "fluid" else SOLID_KEYS
    _only(m, keys, f"{body} 的材料")
    base = {}
    if m.get("base"):
        base = _material(m["base"], kind, {}, ref, body, phys)
    out = {"name": "custom", "label": "自定义", "phase": "liquid" if kind == "fluid" else "solid", **base}
    for k, v in m.items():
        if k in ("base",):
            continue
        out[k] = v if k in ("phase", "label", "plastic", "viscosity", "hyperelastic") else num(v, f"{body}.{k}")
    if kind == "fluid":
        if "nu" in m and "mu" not in m:
            if "rho" not in out:
                raise SimError(f"{body}：只给了运动粘度 nu，还需要密度 rho")
            out["mu"] = out.pop("nu") * out["rho"]
        need = ["rho", "mu"] + (["cp", "k"] if phys == "heat" else [])
        out.setdefault("beta", 0.0)
        out.setdefault("W", 0.02896 if out["phase"] == "gas" else 0.018)
        if out.get("viscosity"):
            _only(out["viscosity"], ["model", "k", "n", "nu0", "nuinf", "lambda", "a", "tau0"], f"{body}.viscosity")
    else:
        need = (["E", "nu"] if phys in ("structure", "fsi") else []) + (["k"] if phys == "heat" else [])
        out.setdefault("rho", 0.0)
        out.setdefault("cp", 500.0)
        for k in ("alpha", "yield", "E", "nu"):
            out.setdefault(k, None)
    miss = [k for k in need if out.get(k) is None]
    if miss:
        raise SimError(f"{body} 的材料缺少 {'、'.join(miss)}")
    if out.get("nu") is not None and kind == "solid" and not -1 < out["nu"] < 0.5:
        raise SimError(f"{body} 的泊松比 {out['nu']} 不合理，应该小于 0.5")
    for k in ("rho", "mu", "cp", "k", "E"):
        if out.get(k) is not None and (out[k] < 0 or out[k] == 0 and k != "rho"):
            raise SimError(f"{body} 的 {k} 应该大于 0")
    return out


def _facing(info, n, b, w):
    """周期边界的转角、平移有正有负：从这一面到配对的面是正的，两侧正好相反。按几何定符号，写反了、两侧写成一样的都改过来；对不上就说明。
    OpenFOAM 只有在两侧网格的面积几乎一样时才会自己改转角的符号，靠不住。"""
    def middle(name):
        q = [f for f in (info["faces"] if info["dim"] == "3d" else info["edges"]) if f["name"] == name]
        a, c = np.array([f.get("area") or f.get("length") or 0 for f in q], float), np.array([[*f["center"], 0, 0][:3] for f in q], float)
        return (a[:, None] * c).sum(0) / max(a.sum(), 1e-300)
    p, q = middle(n), middle(b["pair"])
    if b.get("axis") and b.get("angle"):
        k, o = np.array(b["axis"], float), np.array(b.get("center", [0, 0, 0]), float)
        k, a, d = k / np.linalg.norm(k), math.radians(abs(b["angle"])), p - o
        go = {s: o + d * math.cos(a) + np.cross(k, d) * math.sin(s * a) + k * np.dot(k, d) * (1 - math.cos(a)) for s in (1, -1)}
        key, what = "angle", f"绕 axis 转 {abs(b['angle']):g}°"
    elif b.get("offset"):
        go = {s: p + s * np.array(b["offset"], float) for s in (1, -1)}
        key, what = "offset", f"平移 {[round(x, 6) for x in b['offset']]}"
    else:
        return
    s = min(go, key=lambda x: np.linalg.norm(go[x] - q))
    off, L = np.linalg.norm(go[s] - q), max(np.linalg.norm(p - q), 1e-300)
    if off > 0.05 * L:
        raise SimError(f"{w}：{n} {what}以后，和 {b['pair']} 还差 {off:.3g}（两个面的中心相距 {L:.3g}）。检查 {'axis、center、angle' if key == 'angle' else 'offset'} 有没有写错")
    b[key] = s * abs(b["angle"]) if key == "angle" else [s * x for x in b["offset"]]


def _boundaries(raw, avail, kinds, phys, info, note, s):
    dens = is_density(s)
    out = {}
    if not isinstance(raw, dict):
        raise SimError("boundaries 应该是 面名: {type: ...} 的形式")
    everything = {f["name"] for f in (info["faces"] if info["dim"] == "3d" else info["edges"])}
    raw = dict(raw)
    for d in ((info.get("blades") or {}) if info["dim"] == "3d" else {}).values():      # 叶片通道的两侧：没写就是周期面，转轴没写就补上
        a, b = d["names"]["per1"], d["names"]["per2"]
        if a in avail and b in avail and a not in raw and b not in raw:
            raw[a] = "periodic"
            note.append(f"{a}、{b} 是叶片通道的两侧，自动设成周期边界")
        for n, m in ((a, b), (b, a)):
            q = {"type": raw[n]} if isinstance(raw.get(n), str) else raw.get(n)
            if isinstance(q, dict) and str(q.get("type", "")).lower() in ("periodic", "cyclic") and "offset" not in q:
                raw[n] = {"pair": m, "axis": [0, 0, 1], "center": [0, 0, 0], "angle": 360 / d["count"], **q}
    for n, b in list(raw.items()):                                    # 周期边界只写一侧就够
        if isinstance(b, dict) and str(b.get("type", "")).lower() in ("periodic", "cyclic") and b.get("pair") and b["pair"] not in raw:
            raw[b["pair"]] = {**b, "pair": n, **({"offset": [-num(x) for x in b["offset"]]} if b.get("offset") else {})}
    for n, b in raw.items():
        if n not in everything:
            near = difflib.get_close_matches(n, list(everything), 1, 0.5)
            raise SimError(f"边界 {n} 在几何里不存在" + (f"，是不是 {near[0]}？" if near else "。") + f"可设的面：{'、'.join(avail)}")
        b = {"type": b} if isinstance(b, str) else dict(b or {})
        loads = b.pop("loads", None)
        ty = str(b.pop("type", "wall")).lower()
        ty = {"velocity_inlet": "inlet", "mass_flow_inlet": "inlet", "pressure_inlet": "inlet", "pressure_outlet": "outlet", "farfield": "freestream", "far": "freestream", "no_slip": "wall", "noslip": "wall", "cyclic": "periodic", "symmetryplane": "symmetry", "roller": "symmetry", "support": "fixed", "load": "force", "slip": "slip"}.get(ty, ty)
        if ty == "slip":
            ty, b["slip"] = "wall", True
        if ty == "interface":                                         # 接触面，可以附带接触热阻
            ty = "wall"
        if ty not in BC:
            raise SimError(f"边界 {n} 的类型 {ty} 不认识。流体、传热用 {'、'.join(sorted(FLOW_BC))}；结构用 {'、'.join(sorted(STRUCT_BC))}")
        _only(b, BC[ty], f"边界 {n}（{ty}）")
        body = sorted(next((f["bodies"] for f in (info["faces"] if info["dim"] == "3d" else info["edges"]) if f["name"] == n)))
        kind = kinds[body[0]] if len(body) == 1 else "interface"
        if kind == "interface":
            if ty != "wall" or set(b) - {"contact_resistance", "velocity", "rotate"}:
                raise SimError(f"{n} 是两个部件的接触面，会自动耦合，只能设 contact_resistance（接触热阻 m²K/W）")
        elif kind == "fluid" and ty not in FLOW_BC:
            raise SimError(f"边界 {n} 在流体上，不能用 {ty}")
        elif kind == "solid" and phys == "heat" and ty not in ("wall", "symmetry", "periodic"):
            raise SimError(f"边界 {n} 在固体上，传热问题里用 wall 加 temperature、heat_flux、heat 或 convection")
        elif kind == "solid" and phys in ("structure", "fsi") and ty not in STRUCT_BC:
            raise SimError(f"边界 {n} 在固体上，结构问题里用 {'、'.join(sorted(STRUCT_BC))}")
        w = f"边界 {n}"
        for k in ("flow", "mass_flow", "total_pressure", "temperature", "heat_flux", "heat", "roughness", "emissivity", "contact_resistance", "stiffness", "swirl"):
            if k in b:
                b[k] = _value(b[k], f"{w}.{k}")
        if ty in ("inlet", "outlet", "freestream", "opening") and "pressure" in b:
            b["pressure"] = _value(b["pressure"], f"{w}.pressure")
        if "velocity" in b:
            v = b["velocity"]
            b["velocity"] = vec(v, f"{w}.velocity") if isinstance(v, (list, tuple)) else _value(v, f"{w}.velocity")
        if "direction" in b:
            b["direction"] = vec(b["direction"], f"{w}.direction")
        if "mach" in b:                                               # 用马赫数给来流速度，按静温算声速
            if "velocity" in b:
                raise SimError(f"{w}：velocity 和 mach 只能写一个")
            m = s["_mat"][body[0]]
            if m.get("phase") != "gas" or not m.get("cp"):
                raise SimError(f"{w}：mach 只用于气体")
            if b.get("total_pressure") is not None:
                raise SimError(f"{w}：给了总压就不用写 mach")
            v = num(b.pop("mach"), f"{w}.mach") * sound(m, at(b.get("temperature", s["reference"]["temperature"])))
            b["velocity"] = [v * x / math.hypot(*b["direction"]) for x in b["direction"]] if b.get("direction") else [v, 0.0, 0.0] if ty == "freestream" else v
            b.pop("direction", None)
        if ty == "inlet":
            q = [k for k in ("velocity", "flow", "mass_flow", "total_pressure", "pressure") if k in b]
            if dens and "velocity" in q:                              # 超音速入口：速度、静压、温度都要给
                c = sound(s["_mat"][body[0]], at(b.get("temperature", s["reference"]["temperature"])))
                if "pressure" not in q and (np.linalg.norm(b["velocity"]) if isinstance(b["velocity"], list) else abs(peak(b["velocity"]))) >= c:
                    b["pressure"] = 0.0
                    note.append(f"边界 {n} 是超音速入口，没有给静压，按参考压力（表压 0）算")
                q = [k for k in q if k != "pressure"]
            if len(q) != 1:
                raise SimError(f"{w}：入口要在 velocity（m/s）、flow（m³/s）、mass_flow（kg/s）、total_pressure（Pa，表压）、pressure（静压）里给一个，现在给了 {'、'.join(q) or '零个'}")
            if b.get("profile", "uniform") not in ("uniform", "developed", "parabolic"):
                raise SimError(f"{w}.profile 只能是 uniform（均匀）或 developed（充分发展）")
        if ty == "freestream" and "velocity" not in b:
            raise SimError(f"{w}：远场需要 velocity（向量，如 [30, 0, 0]）")
        if ty == "freestream" and not isinstance(b["velocity"], list):
            raise SimError(f"{w}：远场的 velocity 要写成向量，如 [{b['velocity']}, 0, 0]")
        if "turbulence" in b:
            _only(b["turbulence"], ["intensity", "length", "viscosity_ratio", "k", "omega", "epsilon"], f"{w}.turbulence")
            b["turbulence"] = {k: num(v, f"{w}.turbulence.{k}") for k, v in b["turbulence"].items()}
        if "convection" in b:
            _only(b["convection"], ["h", "temperature"], f"{w}.convection")
            b["convection"] = {"h": num(b["convection"].get("h"), f"{w}.convection.h"), "temperature": num(b["convection"].get("temperature", s["reference"]["temperature"]), f"{w}.convection.temperature")}
        if "rotate" in b:
            _only(b["rotate"], ["axis", "center", "rpm"], f"{w}.rotate")
            b["rotate"] = {"axis": vec(b["rotate"].get("axis", [0, 0, 1]), w), "center": vec(b["rotate"].get("center", [0, 0, 0]), w), "rpm": num(b["rotate"].get("rpm"), f"{w}.rotate.rpm")}
        th = [k for k in ("temperature", "heat_flux", "heat", "convection") if k in b]
        if ty == "wall" and len(th) > 1 and set(th) != {"convection", "heat_flux"}:
            raise SimError(f"{w}：{'、'.join(th)} 只能给一个")
        if ty == "periodic":
            if b.get("pair") not in avail:
                raise SimError(f"{w}：周期边界要用 pair 指定配对的面")
            for k in ("offset", "axis", "center"):
                if k in b:
                    b[k] = vec(b[k], f"{w}.{k}")
            if b.get("angle"):
                b["angle"] = num(b["angle"], f"{w}.angle")
            _facing(info, n, b, w)
        if ty in ("fixed",):
            dirs = [k for k in "xyz" if k in b]
            b = {k: v for k, v in b.items() if k not in "xyz"} | {"dirs": [k for k in dirs if b[k]] if dirs else ["x", "y", "z"]}
        if ty == "displacement":
            b["values"] = {k: num(b.pop(k), f"{w}.{k}") for k in "xyz" if k in b}
            if not b["values"]:
                raise SimError(f"{w}：强制位移要给 x、y、z 里的至少一个（几何单位）")
        if ty in ("pressure", "force", "traction"):
            if "value" not in b:
                raise SimError(f"{w}：{ty} 需要 value（{'Pa，压向表面为正' if ty == 'pressure' else 'N，三个分量的合力' if ty == 'force' else 'Pa，三个分量'}）")
            b["value"] = num(b["value"], w) if ty == "pressure" else vec(b["value"], w)
        if "table" in b and ty in ("pressure", "force", "traction", "displacement"):
            b["table"] = [[num(x, w), num(y, w)] for x, y in b["table"]]
        out[n] = {"type": ty, **b}
    if phys in ("flow", "heat", "fsi"):
        rest = [n for n, bs in avail.items() if n not in out and (phys != "flow" or any(kinds[b] == "fluid" for b in bs))]
        for n in rest:
            k = kinds[next(iter(avail[n]))]
            if k == "solid" and phys == "fsi":
                continue
            out[n] = {"type": "wall"}
        q = [n for n in rest if kinds[next(iter(avail[n]))] == "fluid"]
        if q:
            note.append(f"没有设置的面按{'绝热' if phys == 'heat' else ''}无滑移壁面处理：{'、'.join(q)}")
    return out


def _rotating(r, i, kinds):
    w = f"rotating[{i}]"
    _only(r, ["axis", "center", "rpm", "radius", "from", "to", "walls", "body"], w)
    out = {"axis": vec(r.get("axis", [0, 0, 1]), w), "center": vec(r.get("center", [0, 0, 0]), w), "rpm": num(r.get("rpm"), w + ".rpm")}
    if "radius" in r:
        out.update(radius=num(r["radius"], w + ".radius"), **{"from": num(r.get("from", -1e6), w), "to": num(r.get("to", 1e6), w)})
    out["walls"] = _aslist(r.get("walls"))
    out["body"] = r.get("body")
    return out


def _sector(s, info, note):
    """只取了一圈里的一份：流量写的是这一份的，很容易把整圈的流量直接写上去。"""
    if info["dim"] != "3d":
        return
    for body in (b["name"] for b in info["bodies"] if b["kind"] == "fluid"):
        mine = {f["name"] for f in info["faces"] if body in f["bodies"]}
        turn = next((abs(b["angle"]) for n, b in s["boundaries"].items() if n in mine and b["type"] == "periodic" and b.get("angle")), None)
        k = round(360 / turn) if turn else 0
        if k < 2 or abs(k * turn - 360) > 0.1:
            continue
        for n, b in s["boundaries"].items():
            for q, u in (("flow", "m³/s"), ("mass_flow", "kg/s")):
                if n in mine and b["type"] in ("inlet", "outlet") and isinstance(b.get(q), (int, float)):
                    note.append(f"只算一圈里的 1/{k}，{n} 的 {q}: {b[q]:g} 是这一份的流量，相当于整圈 {b[q] * k:.4g} {u}。如果 {b[q]:g} 本来是整圈的流量，要改成 {b[q] / k:.4g}")


def _turning(s, info, note):
    """叶片通道：按转速和进口流量算出气流相对前缘的方向，和叶片角度差得太多、反过来转却对得上时，提醒转向可能写反了。"""
    for body, d in (info.get("blades") or {}).items():
        q = d.get("lead")
        z = next((z for z in s["rotating"] if d["names"]["blade"] in z["walls"] and abs(z["axis"][2]) > 0.99 * float(np.linalg.norm(z["axis"]))), None)
        V = inlet_speed(s, info, body).get(d["names"]["inlet"])
        if not (q and z and V and z["rpm"]):
            continue
        u = z["rpm"] * 2 * math.pi / 60 * math.copysign(1, z["axis"][2]) * q["r"] * info["scale"]
        now, back = (math.degrees(math.atan2(w, V * q["ratio"])) - q["angle"] for w in (-u, u))
        if abs(now) > 30 and abs(back) < abs(now) - 20:
            note.append(f"注意：转向可能写反了。按现在的 rpm: {z['rpm']:g}，气流相对叶片前缘偏 {abs(now):.0f}°；写成 {-z['rpm']:g} 只偏 {abs(back):.0f}°。如果是涡轮的转子，也可能是进口没有写预旋")


def _porous(p, w):
    """多孔介质：d 粘性阻力系数 1/m²（渗透率的倒数），f 惯性阻力系数 1/m；写一个数表示各向同性。"""
    if not isinstance(p, dict):
        raise SimError(f"{w} 写成 {{d: 粘性阻力系数 1/m², f: 惯性阻力系数 1/m}} 或 {{permeability: 渗透率 m²}}")
    _only(p, ["d", "f", "permeability"], w)
    if not any(p.get(k) for k in ("d", "f", "permeability")):
        raise SimError(f"{w} 至少要给 d、f 或 permeability 中的一个")
    three = lambda v, k: [num(v, f"{w}.{k}")] * 3 if not isinstance(v, list) else vec(v, f"{w}.{k}")
    return {k: three(p[k], k) if k != "permeability" else num(p[k], f"{w}.{k}") for k in p}


def _source(r, i, kinds):
    w = f"sources[{i}]"
    _only(r, ["body", "box", "cylinder", "heat", "momentum", "porous", "name"], w)
    if r.get("body") and r["body"] not in kinds:
        raise SimError(f"{w}.body {r['body']} 不是部件")
    out = {k: r[k] for k in ("body", "box", "cylinder", "name") if r.get(k)}
    if "heat" in r:
        out["heat"] = _value(r["heat"], w + ".heat")
    if "momentum" in r:
        out["momentum"] = vec(r["momentum"], w + ".momentum")
    if r.get("porous"):
        out["porous"] = _porous(r["porous"], w + ".porous")
    if len(out) == len([k for k in ("body", "box", "cylinder", "name") if k in out]):
        raise SimError(f"{w} 没有写内容，可以是 heat（W）、momentum（N/m³）或 porous（多孔介质）")
    return out


def wetted(info, body, s=None):
    """流体域的水力直径 4V/A（米）和部件信息。给了设置就只算壁面，不算进出口和对称面。"""
    b = next(x for x in info["bodies"] if x["name"] == body)
    k = info["scale"]
    wall = lambda n: s is None or (s["boundaries"].get(n) or {}).get("type", "wall") in ("wall", "interface")
    if info["dim"] == "3d":
        A = sum(f["area"] for f in info["faces"] if body in f["bodies"] and wall(f["name"])) or b["area"]
        return 4 * b["volume"] / A * k, b
    es = [e for e in info["edges"] if body in e["bodies"]]
    A = b["volume"] / (b["bbox"][1][2] - b["bbox"][0][2])
    if info["dim"] == "axi":
        P = sum(2 * math.pi * e["center"][1] * e["length"] for e in es if wall(e["name"]))
        V = A * math.pi * (b["bbox"][0][1] + b["bbox"][1][1])
        return (4 * V / P if P else 2 * b["bbox"][1][1]) * k, b
    P = sum(e["length"] for e in es if wall(e["name"])) or sum(e["length"] for e in es)
    return 4 * A / P * k, b


def inlet_speed(s, info, body=None):
    """各入口的平均速度（m/s）。"""
    out = {}
    for n, b in s["boundaries"].items():
        if b["type"] not in ("inlet", "freestream", "outlet"):
            continue
        A = area_of(info, n)
        owner = next(iter(names(info)[n]))
        if body and owner != body:
            continue
        rho = s["_mat"][owner]["rho"]
        if b.get("velocity") is not None:
            out[n] = float(np.linalg.norm(b["velocity"])) if isinstance(b["velocity"], list) else peak(b["velocity"])
        elif b.get("flow") is not None and A:
            out[n] = peak(b["flow"]) / A
        elif b.get("mass_flow") is not None and A:
            out[n] = peak(b["mass_flow"]) / rho / A
        elif b.get("total_pressure") is not None:
            out[n] = math.sqrt(2 * peak(b["total_pressure"]) / rho)
        elif b["type"] == "inlet" and b.get("pressure") is not None:
            out[n] = math.sqrt(2 * peak(b["pressure"]) / rho)
    return out


def area_of(info, name):
    """面的总面积（m²）。二维按单位厚度 1 米，轴对称按整圈。"""
    s = info["scale"]
    if info["dim"] == "3d":
        return sum(f["area"] for f in info["faces"] if f["name"] == name) * s * s
    if info["dim"] == "2d":
        return sum(e["length"] for e in info["edges"] if e["name"] == name) * s
    return sum(2 * math.pi * e["center"][1] * e["length"] for e in info["edges"] if e["name"] == name) * s * s


def is_external(info, s):
    """外流：有远场边界，或者流体域里有一个远小于域的物体。"""
    if any(b["type"] == "freestream" for b in s["boundaries"].values()):
        return True
    return body_size(info, s) is not None and body_size(info, s)[1]


def body_size(info, s=None):
    """流体域内部物体的尺寸：返回 (包围盒, 是否外流)。没有内部物体返回 None。"""
    lo, hi = np.array(info["bbox"])
    ext = hi - lo
    n = 3 if info["dim"] == "3d" else 2
    tol = 1e-3 * ext[:n].max()
    inner = []
    for f in (info["faces"] if info["dim"] == "3d" else info["edges"]):
        if info["dim"] == "3d":
            a, b = np.array(f["bbox"])
            fl = any(x["kind"] == "fluid" and x["name"] in f["bodies"] for x in info["bodies"])
            flat = f["kind"] == "plane" and any(abs(a[k] - b[k]) < tol and (abs(a[k] - lo[k]) < tol or abs(b[k] - hi[k]) < tol) for k in range(3))
        else:
            a, b = np.array(f["bbox"])
            fl = any(x["kind"] == "fluid" and x["name"] in f["bodies"] for x in info["bodies"])
            flat = f["kind"] == "line" and any(abs(a[k] - b[k]) < tol and (abs(a[k] - lo[k]) < tol or abs(b[k] - hi[k]) < tol) for k in range(2))
        if fl and not flat:
            inner.append((a[:n], b[:n]))
    if not inner:
        return None
    a, b = np.min([i[0] for i in inner], 0), np.max([i[1] for i in inner], 0)
    if info["dim"] != "3d":
        a, b = np.maximum(a, lo[:n]), np.minimum(b, hi[:n])
    size = b - a
    return (a, b), bool((size < 0.34 * ext[:n]).sum() >= n - 1 and size.max() < 0.5 * ext[:n].max() and (size < 0.6 * ext[:n]).all())


def duct(s, info):
    """流体域四周大部分是无滑移壁面（风道、管道里放物体）时，返回按进口截面算的水力直径（米）；敞开的外流返回 None。"""
    lo, hi = np.array(info["bbox"])
    n = 3 if info["dim"] == "3d" else 2
    tol = 1e-3 * (hi - lo)[:n].max()
    wall = solid = 0.0
    for f in (info["faces"] if n == 3 else info["edges"]):
        a, b = np.array(f["bbox"])
        if not any(x["kind"] == "fluid" and x["name"] in f["bodies"] for x in info["bodies"]) or not any(abs(a[k] - b[k]) < tol and (abs(a[k] - lo[k]) < tol or abs(b[k] - hi[k]) < tol) for k in range(n)):
            continue
        q = s["boundaries"].get(f["name"]) or {"type": "wall"}
        if q["type"] in ("inlet", "outlet"):
            continue
        A = f["area"] if n == 3 else f["length"]
        wall += A
        solid += A if q["type"] in ("wall", "interface") and not q.get("slip") else 0
    into = next((f for f in (info["faces"] if n == 3 else info["edges"]) if (s["boundaries"].get(f["name"]) or {}).get("type") == "inlet"), None)
    if not into or solid < 0.5 * wall or not wall:
        return None
    d = np.sort(np.ptp(np.array(into["bbox"])[:, :n], axis=0))[::-1]
    return float((2 * d[0] * d[1] / (d[0] + d[1]) if n == 3 and d[1] > tol else 2 * d[0]) * info["scale"])


def turbulent_from(s, info):
    """外流从多大的雷诺数起按湍流算：(界限, 顺流方向的长度 m)。钝体两千左右尾流就是湍流，流线型的高得多，顺流的薄板更高。"""
    q = body_size(info, s)
    if not q:
        return 2e4, None
    n = 3 if info["dim"] == "3d" else 2
    size = (q[0][1] - q[0][0])[:n]
    v = next((np.abs(np.array(b["velocity"], float)[:n]) for b in s["boundaries"].values() if b["type"] in ("inlet", "freestream") and isinstance(b.get("velocity"), list)), None)
    if v is None or not v.any():
        f = next((f for f in (info["faces"] if n == 3 else info["edges"]) if (s["boundaries"].get(f["name"]) or {}).get("type") in ("inlet", "freestream")), None)
        v = -np.ptp(np.array(f["bbox"])[:, :n], axis=0) if f else np.eye(n)[0]          # 进口面最薄的方向就是流向
    k = int(np.argmax(v))
    r = np.delete(size, k).min() / max(size[k], 1e-12)                # 最薄处 / 顺流长度
    return 2000 if r > 1 / 3 else 3e5 if r < 0.05 else 2e4, float(size[k]) * info["scale"]


def reynolds(s, info, body):
    """估算雷诺数：返回 (Re, 特征速度, 特征长度, 说明)。"""
    m = s["_mat"][body]
    U = s["reference"].get("velocity") or max([*inlet_speed(s, info, body).values(), 0.0])
    for b in s["boundaries"].values():
        if b["type"] == "wall" and isinstance(b.get("velocity"), list):
            U = max(U, float(np.linalg.norm(b["velocity"])))
        if b.get("rotate"):
            U = max(U, abs(b["rotate"]["rpm"]) * 2 * math.pi / 60 * np.ptp(np.array(info["bbox"]), axis=0).max() / 2 * info["scale"])
    for r in s["rotating"]:
        R = r.get("radius") or max([d["lead"]["r"] for d in (info.get("blades") or {}).values() if d.get("lead")], default=0)      # 整个通道一起转时，取叶片中间的半径
        U = max(U, abs(r["rpm"]) * 2 * math.pi / 60 * R * info["scale"])
    ext = is_external(info, s)
    bs = body_size(info, s)
    if s["reference"].get("length"):
        L, what = s["reference"]["length"], "给定长度"
    elif ext and bs:
        L, what = float((bs[0][1] - bs[0][0]).max()) * info["scale"], "物体尺寸"
    else:
        L, what = wetted(info, body, s)[0], "水力直径"
    return m["rho"] * U * L / m["mu"], U, L, what


def _turbulence(s, info, kinds, note):
    t = s.get("turbulence", "auto")
    t = {"model": t} if isinstance(t, str) or t is None else dict(t)
    _only(t, ["model", "wall", "prandtl", "coeffs", "delta", "filter"], "turbulence")
    if t.get("wall") not in (None, "") and str(t["wall"]).lower() not in options.WALLS:
        raise SimError(f"turbulence.wall 可以是 {'、'.join(options.WALLS)}")
    t["wall"] = str(t.get("wall") or "auto").lower()
    if t.get("delta") and t["delta"] not in options.DELTAS:
        raise SimError(f"turbulence.delta 可以是 {'、'.join(options.DELTAS)}")
    if t.get("coeffs") is not None and not isinstance(t["coeffs"], dict):
        raise SimError("turbulence.coeffs 写成 {系数名: 数值}，如 {Cmu: 0.09}")
    fl = [n for n, k in kinds.items() if k == "fluid"]
    s["_re"] = {}
    for n in fl:
        Re, U, L, what = reynolds(s, info, n)
        s["_re"][n] = {"Re": Re, "U": U, "L": L, "what": what}
        if not U and (Ra := _rayleigh(s, info, [n])):                  # 自然对流：用浮升力速度估计壁面网格
            m = s["_mat"][n]
            s["_re"][n]["Ub"] = 0.3 * math.sqrt(Ra * m["mu"] * m["k"] / (m["rho"] ** 2 * m["cp"])) / L
    want = str(t.get("model") or "auto").replace("-", "").replace("_", "").replace(" ", "").lower()
    if want != "auto":
        if want not in TURB:
            raise SimError(f"湍流模型 {t['model']} 不认识。可用：auto、{'、'.join(options.MODELS)}")
        t["model"] = TURB[want]
        if (t["model"] in LES or t["model"] == "DNS") and s["time"]["mode"] != "transient":
            raise SimError(f"{t['model']} 需要瞬态计算（time: {{end: ...}}）")
        if options.MODELS[t["model"]].inc and (s["compressible"] or s["physics"] == "heat"):
            raise SimError(f"{t['model']} 只有不可压的版本，不能用于{'可压缩流动' if s['compressible'] else '传热'}。可以换 { {'ShihQuadraticKE': 'realizableKE', 'kkLOmega': 'kOmegaSSTLM', 'DeardorffDiffStress': 'dynamicLagrangian', 'EBRSM': 'SSG'}.get(t['model'], 'LaunderSharmaKE') }")
        if t["model"] in LES | {"DNS"} and info["dim"] != "3d":
            note.append(f"{t['model']} 要解析三维的涡，二维结果只能看趋势")
        if t["model"] == "DNS":                                       # 求解时就是不加模型的层流方程，只是格式不同
            t.update(model="laminar", dns=True)
            note.append("直接数值模拟不加湍流模型。网格和时间步要能分辨最小的涡：贴壁 y+ 小于 1，库朗数小于 0.5")
    else:
        Re = max([v["Re"] for v in s["_re"].values()] or [0])
        lim, along = turbulent_from(s, info) if is_external(info, s) else (2300, None)
        if lim > 2000 and along:                                      # 流线型物体看顺流方向的长度，不看展向
            Re = max((v["Re"] * along / v["L"] for v in s["_re"].values()), default=0)
        Ra = _rayleigh(s, info, fl)
        Dh = duct(s, info) if lim != 2300 and fl else None
        big = max((v["Re"] * Dh / v["L"] for v in s["_re"].values()), default=0) if Dh else 0        # 风道本身的雷诺数
        t["model"] = "kOmegaSST" if Re > lim or big > 2300 or Ra > 1e9 else "laminar"
        if fl:
            q = max(s["_re"].items(), key=lambda x: x[1]["Re"])[1]
            note.append("，".join(filter(None, [f"雷诺数约 {num3(q['Re'])}（速度 {q['U']:.3g} m/s，{q['what']} {q['L']:.3g} m）" if q["U"] > 0 else "", f"瑞利数约 {num3(Ra)}" if Ra else ""])) + f"，自动选{'层流' if t['model'] == 'laminar' else ' k-ω SST 湍流模型'}")
    s["turbulence"] = t


def _rayleigh(s, info, fl):
    if not s.get("gravity") or s["physics"] != "heat":
        return 0.0
    T = [at(b["temperature"]) for b in s["boundaries"].values() if b.get("temperature") is not None]
    dT = max(T) - min(T) if len(T) > 1 else 20.0
    out = 0
    for n in fl:
        m = s["_mat"][n]
        L = wetted(info, n)[0]
        out = max(out, np.linalg.norm(s["gravity"]) * m["beta"] * dT * L**3 * m["rho"] ** 2 * m["cp"] / (m["mu"] * m["k"]))
    return float(out)


def _sides(s, info, note):
    """二维外流的上下边界。自由来流离得太近时，升力会把来流压偏；对称边界不能配斜的来流；钝体挡住的比例太大时阻力偏大。"""
    q = body_size(info, s) if info["dim"] == "2d" else None
    if not q or not q[1]:
        return
    (a, b), B = q[0], s["boundaries"]
    lo, hi = np.array(info["bbox"], float)[:, :2]
    come = [n for n, x in B.items() if x["type"] in ("inlet", "freestream")]
    v = next((B[n]["velocity"] for n in come if isinstance(B[n].get("velocity"), list)), None)
    def out(f):                                                       # 一条边大致朝计算域外面的方向，长度就是边长
        p, r = np.array(f["bbox"], float)[:, :2], np.array(f["center"], float)[:2] - (lo + hi) / 2
        return (p[1] - p[0])[::-1] * np.sign(np.round(r / (hi - lo).max(), 3))
    d = np.array(v, float)[:2] if v else sum((out(f) for f in info["edges"] if f["name"] in come), np.zeros(2))
    if np.linalg.norm(d) < 1e-9:
        return
    d = np.abs(d / np.linalg.norm(d))
    i = int(d.argmax())
    j = 1 - i
    L, t, gap, tol = (b - a)[i], (b - a)[j], min(a[j] - lo[j], hi[j] - b[j]), 1e-3 * (hi - lo).max()
    side = {(x["type"], bool(x.get("slip"))) for f in info["edges"] if (x := B.get(f["name"])) and (abs(f["bbox"][0][j] - lo[j]) < tol or abs(f["bbox"][1][j] - hi[j]) < tol) and f["bbox"][1][i] - f["bbox"][0][i] > tol}
    shut = side and side <= {("symmetry", False), ("wall", True)}
    near = min(gap, a[i] - lo[i], hi[i] - b[i])                       # 四周的边界里离物体最近的那个
    if any(x in ("freestream", "opening", "outlet", "inlet") for x, _ in side) and L > 2 * t and gap < 30 * L:
        note.append(f"上下的远场离物体只有 {num3(gap / L)} 倍弦长，又让气流自由进出：物体有升力时来流会被压偏，升力偏小，阻力偏大（8 倍时阻力约多 25%）。" +
                    ("来流保持水平，把物体转到迎角，上下边界改成 symmetry；" if d[j] > 0.02 else "上下边界改成 symmetry；") + "或者把 side 加到 50 以上")
    elif shut and d[j] > 0.02:
        note.append("来流是斜的，上下边界却是 symmetry，气流会被扳平，迎角就没有了。来流保持水平，把物体转到迎角")
    elif shut and L > 2 * t and near < 15 * L and gap > 2 * L:         # 上下贴得很近的多半是一排物体里的一个，不提醒
        note.append(f"计算域的边界离物体最近只有 {num3(near / L)} 倍弦长。用翼型试过：10～15 倍时阻力偏大 3%～8%，入口 20、出口 30、上下 20 倍（around 的默认值）以后才不再变。外面都是大单元，放大几乎不多花时间，去掉 around 里的 up、down、side 就行")
    elif shut and L < 2 * t and t > 0.06 * (hi - lo)[j]:
        r = t / (hi - lo)[j]
        note.append(f"物体挡住了计算域高度的 {r * 100:.0f}%，阻力大约偏大 {70 * r:.0f}%。要更准就加大 side，让它降到 3% 以下")


def _soft(s, info, note):
    """迎风立着的悬臂薄片：按悬臂梁粗算会被吹弯多少。太软时提醒，免得白算。"""
    U = max([q["U"] for q in s["_re"].values()] or [0])
    ins = [n for n, b in s["boundaries"].items() if b["type"] in ("inlet", "freestream")]
    v = next((b["velocity"] for b in s["boundaries"].values() if b["type"] in ("inlet", "freestream") and isinstance(b.get("velocity"), list)), None)
    d = np.array(v, float) if v else sum((np.array(f["normal"], float) * f["area"] for f in info["faces"] if f["name"] in ins and f.get("normal")), np.zeros(3))
    if U <= 0 or np.linalg.norm(d) < 1e-9:
        return
    d = np.abs(d / np.linalg.norm(d))
    rho = max(s["_mat"][n]["rho"] for n in s["_re"])
    for b in info["bodies"]:
        m = s["_mat"].get(b["name"]) or {}
        fx = [f["bbox"] for f in info["faces"] if b["name"] in f["bodies"] and (s["boundaries"].get(f["name"]) or {}).get("type") == "fixed"]
        if b["kind"] != "solid" or not m.get("E") or not fx:
            continue
        lo, hi = np.array(b["bbox"], float)
        out = np.maximum(np.min([q[0] for q in fx], 0) - lo, hi - np.max([q[1] for q in fx], 0))
        if info["dim"] == "2d":
            out[2] = 0
        k = int(np.argmax(out))
        L, side = out[k] * info["scale"], b["area"] - (2 * b["volume"] / (hi - lo)[2] if info["dim"] == "2d" else 0)
        t = 2 * b["volume"] / max(side, 1e-30) * info["scale"]
        if L <= 5 * t or d[k] > 0.7:                                   # 不是细长片，或者顺着来流
            continue
        q = 0.5 * rho * U**2
        r = 1.3 * q * L**3 / (8 * m["E"] / (1 - m.get("nu", 0.3) ** 2) * t**3 / 12)
        if r > 0.1:
            note.append(f"{b['name']} 是迎风的薄片（伸出 {num3(L * 1000)} mm，厚约 {num3(t * 1000)} mm），按悬臂梁粗算，来流动压 {num3(q)} Pa 下的线性位移是自身长度的 {num3(r)} 倍" +
                        ("，实际会被吹倒或贴向下游，双向耦合很可能算不到平衡位置。先核对厚度、弹性模量和流速有没有写错，有疑问就问用户" if r > 1 else "，变形很大，要用 structure.nonlinear"))


def _drive(s, info, kinds):
    """流动要有驱动力，流量要有出口。"""
    b = s["boundaries"]
    fl = {n for n, k in kinds.items() if k == "fluid"}
    if not fl:
        return
    t = [x["type"] for x in b.values()]
    if "inlet" in t and not {"outlet", "freestream", "opening"} & set(t):
        raise SimError("有入口但没有出口。请把一个面设成 outlet（默认表压 0）")
    if "freestream" not in t and "inlet" not in t and "opening" not in t and "outlet" not in t:
        moving = any(x.get("velocity") is not None or x.get("rotate") for x in b.values()) or s["rotating"] or any("momentum" in q for q in s["sources"])
        if not moving and not (s["physics"] == "heat" and (s.get("gravity") or s.get("radiation"))):
            raise SimError("流体没有驱动力：没有入口、运动壁面、旋转区或体积力" + ("；如果是自然对流，请写 gravity: true" if s["physics"] == "heat" else ""))


def _structure(t, s, kinds, note):
    _only(t, ["analysis", "nonlinear", "modes", "steps", "temperature", "reference_temperature", "thermal_from", "plane", "damping", "frequency", "contact", "dt", "end", "thickness", "alpha", "prestress"], "structure")
    a = str(t.get("analysis", "static")).lower()
    a = {"static": "static", "modal": "modal", "frequency": "modal", "buckling": "buckling", "buckle": "buckling", "transient": "transient", "dynamic": "transient", "harmonic": "harmonic"}.get(a) or _err("structure.analysis 只能是 static（静力）、modal（模态）、buckling（屈曲）、transient（瞬态动力）、harmonic（谐响应）")
    t["analysis"] = a
    t.setdefault("nonlinear", s["physics"] == "fsi")
    t["modes"] = int(num(t.get("modes", 10), "structure.modes"))
    if t.get("plane", "strain") not in ("strain", "stress"):
        raise SimError("structure.plane 只能是 strain（平面应变）或 stress（平面应力）")
    t.setdefault("plane", "strain")
    if "temperature" in t:
        t["temperature"] = num(t["temperature"], "structure.temperature")
    t["reference_temperature"] = num(t.get("reference_temperature", s["reference"]["temperature"] if "temperature" not in t else 293.15), "structure.reference_temperature")
    held = any(b["type"] in ("fixed", "displacement", "symmetry", "spring") for n, b in s["boundaries"].items())
    if not held and a in ("static", "buckling", "transient"):
        raise SimError("结构没有约束，会整体移动。至少把一个面设成 fixed（固定）")
    if a == "harmonic" and not isinstance(t.get("frequency"), (list, tuple)):
        raise SimError("谐响应要写 structure.frequency: [起始 Hz, 终止 Hz]")
    if a in ("static", "harmonic") and s["physics"] == "structure":
        loaded = any(b["type"] in ("pressure", "force", "traction", "displacement") for b in s["boundaries"].values()) or s.get("gravity") or "temperature" in t or t.get("thermal_from") or any(b.get("rotate") or b.get("acceleration") for b in s["bodies"].values())
        if not loaded:
            raise SimError("结构没有载荷：给面加 force、pressure、traction，或设置 gravity、temperature")
    for n, k in kinds.items():
        if k == "solid" and a in ("modal", "transient", "harmonic") and not s["_mat"][n]["rho"]:
            raise SimError(f"{n} 缺少密度 rho，{a} 分析需要它")
    return t
