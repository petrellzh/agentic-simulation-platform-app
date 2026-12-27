"""标准算例验证：和理论解、公认的基准数据对比。

  python tests/validate.py            全部
  python tests/validate.py lame modal 指定几个
  python tests/validate.py -j1        一个一个跑（默认同时跑两个）
"""
from __future__ import annotations

import json
import math
import os
import shutil
import sys
import time
import traceback
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import numpy as np

from sim.config import read_json
from sim.pipeline import Case
from sim.post.data import Result
from sim.post.summary import summary

OUT = Path(os.environ.get("SIM_VALIDATE") or Path(__file__).resolve().parent / "验证结果")
CASES = {}


def case(label, script, spec, group="结构"):
    def deco(f):
        CASES[f.__name__] = dict(label=label, script=script, spec=spec, check=f, group=group)
        return f
    return deco


def solid(c):
    return np.load(c.dir / "计算" / "structure.npz")


def mises(s):
    from sim.ccx.frd import mises as m
    return m(s)


STEEL = {"rho": 7850, "E": 206e9, "nu": 0.3, "alpha": 12e-6}
BEAM = 'solid("beam", cq.Workplane("XY").box(200, 10, 10, centered=(False, True, True)))\nname("root", "<X")\nname("tip", ">X")\nname("side", "rest")\n'
E, I, A, L = 206e9, 1e-2**4 / 12, 1e-4, 0.2


@case("悬臂梁挠度", BEAM, {"bodies": {"beam": STEEL}, "boundaries": {"root": "fixed", "tip": {"type": "force", "value": [0, 0, -100]}}})
def beam(c):
    U = solid(c)["U"][-1]
    return [("端部挠度 mm", -U[:, 2].min() * 1e3, 1e3 * (100 * L**3 / 3 / E / I + 100 * L / (5 / 6 * E / 2.6 * A)), 0.01)]


@case("带孔板应力集中（平面应力，四分之一模型）", 'dimension(2)\nw = cq.Workplane("XY").rect(100, 50, centered=False).extrude(1)\nh = cq.Workplane("XY").circle(5).extrude(1)\nsolid("plate", w.cut(h))\nname("symx", "<X")\nname("symy", "<Y")\nname("pull", ">X")\nname("free", "rest")\n',
      {"bodies": {"plate": STEEL}, "structure": {"plane": "stress"}, "boundaries": {"symx": "symmetry", "symy": "symmetry", "pull": {"type": "traction", "value": [100e6, 0, 0]}}})
def hole(c):
    S = solid(c)["S"][-1]
    return [("孔边最大应力 MPa", S[:, 0].max() / 1e6, 100 * (2 + 0.9**3) / 0.9, 0.02)]


@case("厚壁圆筒内压（轴对称，拉美公式）", 'dimension("axi")\nsolid("tube", cq.Workplane("XY").rect(10, 10, centered=False).extrude(1).translate((0, 10, 0)))\nname("left", "<X")\nname("right", ">X")\nname("inner", "<Y")\nname("outer", ">Y")\n',
      {"bodies": {"tube": STEEL}, "boundaries": {"left": "symmetry", "right": "symmetry", "inner": {"type": "pressure", "value": 100e6}}})
def lame(c):
    d = solid(c)
    P, S, U = d["points"], d["S"][-1], d["U"][-1]
    i = np.abs(P[:, 1] - 0.01) < 1e-9
    k = 100e6 * 0.01**2 / (0.02**2 - 0.01**2)
    return [("内壁环向应力 MPa", S[i, 2].mean() / 1e6, k * (1 + 4) / 1e6, 0.02), ("内壁径向位移 μm", U[i, 1].mean() * 1e6, 1.3 / E * k * (0.4 * 0.01 + 0.02**2 / 0.01) * 1e6, 0.01)]


@case("轴对称圆管受轴向力", 'dimension("axi")\nsolid("tube", cq.Workplane("XY").rect(40, 5, centered=False).extrude(1).translate((0, 10, 0)))\nname("left", "<X")\nname("right", ">X")\n',
      {"bodies": {"tube": STEEL}, "boundaries": {"left": "symmetry", "right": {"type": "force", "value": [10000, 0, 0]}}})
def tube(c):
    return [("轴向应力 MPa", np.median(solid(c)["S"][-1][:, 0]) / 1e6, 10000 / (math.pi * (0.015**2 - 0.01**2)) / 1e6, 0.01)]


@case("悬臂梁固有频率", BEAM, {"bodies": {"beam": STEEL}, "structure": {"analysis": "modal", "modes": 6}, "boundaries": {"root": "fixed"}})
def modal(c):
    f = c.run_info["frequencies"]
    w = [1.8751**2, 4.6941**2]
    r = [x / 2 / math.pi * math.sqrt(E * I / (7850 * A * L**4)) for x in w]
    return [("一阶弯曲 Hz", f[0], r[0], 0.01), ("二阶弯曲 Hz", f[2], r[1], 0.02)]


@case("两端约束杆的热应力", BEAM, {"bodies": {"beam": STEEL}, "structure": {"temperature": "120 C", "reference_temperature": "20 C"}, "boundaries": {"root": {"type": "fixed", "x": True}, "tip": {"type": "fixed", "x": True}, "side": {"type": "spring", "stiffness": 1.0}}})
def thermal(c):
    return [("轴向应力 MPa", solid(c)["S"][-1][:, 0].mean() / 1e6, -206e9 * 12e-6 * 100 / 1e6, 0.005)]


@case("压杆屈曲（欧拉公式）", BEAM, {"bodies": {"beam": STEEL}, "structure": {"analysis": "buckling"}, "boundaries": {"root": "fixed", "tip": {"type": "force", "value": [-1000, 0, 0]}}})
def buckling(c):
    return [("临界载荷 kN", c.run_info["buckling"][0], math.pi**2 * E * I / 4 / L**2 / 1e3, 0.01)]


@case("悬臂梁突加载荷（瞬态动力）", BEAM, {"bodies": {"beam": STEEL}, "time": {"end": 0.005, "dt": 5e-5, "save": 100}, "structure": {"analysis": "transient", "alpha": 0.0}, "mesh": {"quality": "coarse"}, "boundaries": {"root": "fixed", "tip": {"type": "force", "value": [0, 0, -10]}}})
def transient(c):
    d = solid(c)
    i = np.argmax(d["points"][:, 0])
    u = -d["U"][:, i, 2]
    t = d["frame_time"]
    st = 10 * L**3 / 3 / E / I
    w = [x * x * math.sqrt(E * I / (7850 * A * L**4)) for x in (1.8751, 4.6941, 7.8548, 10.9955)]     # 理论解：前四阶振型叠加
    x = np.linspace(0, 0.75 * 2 * math.pi / w[0], 4000)
    y = sum(12 / k**4 * (1 - np.cos(q * x)) for k, q in zip((1.8751, 4.6941, 7.8548, 10.9955), w))
    k = np.argmax(u[t < x[-1]])
    return [("最大挠度 / 静挠度", u.max() / st, y.max(), 0.02), ("第一次到最大的时间 ms", t[k] * 1e3, x[np.argmax(y)] * 1e3, 0.03)]


@case("悬臂梁共振（谐响应，阻尼比 2%）", BEAM, {"bodies": {"beam": STEEL}, "structure": {"analysis": "harmonic", "frequency": [150, 260], "damping": 0.02}, "boundaries": {"root": "fixed", "tip": {"type": "force", "value": [0, 0, -10]}}})
def harmonic(c):
    u = np.array(read_json(c.dir / "计算" / "history.json")["monitors"]["max.D"])
    m, w = 7850 * A * L, 1.8751**2 * math.sqrt(E * I / (7850 * A * L**4))
    return [("共振振幅 mm", u[:, 1].max() * 1e3, 4 * 10 / m / w**2 / (2 * 0.02) * 1e3, 0.02), ("共振频率 Hz", u[u[:, 1].argmax(), 0], w / 2 / math.pi, 0.01)]


@case("受拉悬臂梁的固有频率（预应力模态）", BEAM, {"bodies": {"beam": STEEL}, "structure": {"analysis": "modal", "modes": 6}, "boundaries": {"root": "fixed", "tip": {"type": "force", "value": [20000, 0, 0]}}})
def tension(c):
    n, h = 40, L / 40                                                 # 参考值：一维梁单元，弯曲刚度加轴力的几何刚度
    kb = E * I / h**3 * np.array([[12, 6 * h, -12, 6 * h], [6 * h, 4 * h * h, -6 * h, 2 * h * h], [-12, -6 * h, 12, -6 * h], [6 * h, 2 * h * h, -6 * h, 4 * h * h]])
    kg = 20000 / 30 / h * np.array([[36, 3 * h, -36, 3 * h], [3 * h, 4 * h * h, -3 * h, -h * h], [-36, -3 * h, 36, -3 * h], [3 * h, -h * h, -3 * h, 4 * h * h]])
    mm = 7850 * A * h / 420 * np.array([[156, 22 * h, 54, -13 * h], [22 * h, 4 * h * h, 13 * h, -3 * h * h], [54, 13 * h, 156, -22 * h], [-13 * h, -3 * h * h, -22 * h, 4 * h * h]])
    K, M = np.zeros((2 * n + 2,) * 2), np.zeros((2 * n + 2,) * 2)
    for i in range(n):
        s = slice(2 * i, 2 * i + 4)
        K[s, s] += kb + kg
        M[s, s] += mm
    w = np.sort(np.linalg.eigvals(np.linalg.solve(M[2:, 2:], K[2:, 2:])).real)
    return [("一阶弯曲 Hz", c.run_info["frequencies"][0], math.sqrt(w[0]) / 2 / math.pi, 0.01)]


@case("橡胶块拉长一倍（新胡克材料，八分之一模型）", """solid("rubber", cq.Workplane("XY").box(50, 5, 5, centered=False))
name("symx", "<X")
name("symy", "<Y")
name("symz", "<Z")
name("pull", ">X")
""", {"bodies": {"rubber": {"rho": 1100, "E": 3e6, "nu": 0.499, "hyperelastic": {"C10": 0.5e6, "D1": 2e-9}}}, "structure": {"nonlinear": True}, "boundaries": {"symx": "symmetry", "symy": "symmetry", "symz": "symmetry", "pull": {"type": "displacement", "x": 50}}})
def rubber(c):
    F = {q["set"]: q["F"] for q in c.run_info["reactions"]}           # 后写的是最后一步
    return [("拉力 N", abs(F["pull"][0]), 2 * 0.5e6 * (2 - 1 / 4) * 25e-6, 0.01)]


@case("拉杆塑性（线性强化）", BEAM, {"bodies": {"beam": {**STEEL, "plastic": [[200e6, 0], [300e6, 0.05]]}}, "structure": {"steps": 5}, "mesh": {"quality": "coarse"}, "boundaries": {"root": {"type": "fixed", "x": True}, "tip": {"type": "displacement", "x": 2.0}, "side": {"type": "spring", "stiffness": 1.0}}})
def plastic(c):
    d = solid(c)
    e = math.log(1.01)                                                # 真应变 = 弹性 + 塑性
    s = (200e6 + 2e9 * e) / (1 + 2e9 / E)
    return [("真应力 MPa", np.median(d["S"][-1][:, 0]) / 1e6, s / 1e6, 0.01), ("塑性应变", float(np.median(d["PEEQ"][-1])), e - s / E, 0.03)]


# ---------------------------------------------------------------- 流场
def mon(c, k, whole=False):
    v = read_json(c.dir / "计算" / "history.json")["monitors"][k]
    return np.array(v) if whole else v[-1][1]


def wall(c, field, patch, region=""):
    """边界上的面心、面积矢量和场值（最后一个时刻）。"""
    from sim.foam import case as FC
    from sim.foam import solve as FS
    from sim.foam.files import read_field, read_mesh
    fc = c.dir / "计算"
    M = read_mesh(fc / "constant" / region / "polyMesh")
    q = M["patches"][patch]
    ids = np.arange(q["start"], q["start"] + q["n"])
    x, A = FC.face_geometry(M, ids)
    v0, vb = read_field(fc / FS.times(fc)[-1] / region / field)
    v = vb.get(patch)
    if v is not None and len(v) == 1:                                 # 整个面同一个值时只存一个数
        v = np.repeat(v, len(ids), 0)
    return x, A, v if v is not None and len(v) == q["n"] else (v0[M["owner"][ids]] if len(v0) > 1 else np.repeat(v0, len(ids), 0))


def cylinder(length=2.2, um=0.2):
    return f"""dimension(2)
unit("m")
fluid("fluid", cq.Workplane("XY").rect({length}, 0.41, centered=False).extrude(0.1).cut(cq.Workplane("XY").center(0.2, 0.2).circle(0.05).extrude(0.1)))
name("inlet", "<X")
name("outlet", ">X")
name("walls", "<Y or >Y")
name("cylinder", "rest")
"""


def cylinder_spec(um, **k):
    return {"physics": "flow", "bodies": {"fluid": {"rho": 1, "mu": 0.001}}, "boundaries": {"inlet": {"type": "inlet", "velocity": um, "profile": "developed"}, "outlet": "outlet"}, "turbulence": "laminar",
            "monitor": {"forces": [{"name": "cyl", "faces": ["cylinder"], "drag": [1, 0, 0], "lift": [0, 1, 0], "velocity": um, "length": 0.1, "area": 0.1}], "probes": {"front": [0.1499, 0.2, 0], "back": [0.2501, 0.2, 0]}}, **k}


@case("Schäfer–Turek 圆柱绕流 2D-1（Re=20，定常）", cylinder(), cylinder_spec(0.2, mesh={"quality": "fine"}), "流场")
def cyl20(c):
    return [("阻力系数", mon(c, "cyl.Cd"), 5.5795, 0.01), ("升力系数", mon(c, "cyl.Cl"), 0.0106, "±0.008"), ("前后压差 Pa", mon(c, "front.p") - mon(c, "back.p"), 0.1175, 0.02)]


@case("Schäfer–Turek 圆柱绕流 2D-2（Re=100，涡脱落）", cylinder(1.6), cylinder_spec(1.0, time={"mode": "transient", "end": 5.0, "dt": 0.004, "save": 5}), "流场")
def cyl100(c):
    d, l = mon(c, "cyl.Cd", True), mon(c, "cyl.Cl", True)
    w = l[:, 0] > 3.5
    t, y = l[w].T
    up = np.flatnonzero((y[:-1] < 0) & (y[1:] >= 0))
    z = t[up] - y[up] * (t[up + 1] - t[up]) / (y[up + 1] - y[up])
    return [("最大阻力系数", d[d[:, 0] > 3.5, 1].max(), 3.23, 0.02), ("最大升力系数", y.max(), 1.0, 0.06), ("斯特劳哈尔数", 0.1 / np.diff(z).mean(), 0.300, 0.02)]


@case("圆管层流：压降和充分发展的努塞尔数", """dimension("axi")
unit("mm")
fluid("air", cq.Workplane("XY").rect(400, 5, centered=False).extrude(1))
name("inlet", "<X")
name("outlet", ">X")
name("wall", ">Y")
""", {"physics": "heat", "bodies": {"air": {"rho": 1.2, "mu": 1.8e-5, "cp": 1000, "k": 0.025}}, "boundaries": {"inlet": {"type": "inlet", "velocity": 0.3, "temperature": 300, "profile": "developed"}, "outlet": "outlet", "wall": {"type": "wall", "heat_flux": 20}}, "turbulence": "laminar"}, "传热")
def pipe(c):
    x, A, T = wall(c, "T", "wall", "air")
    i = np.argsort(x[:, 0])
    k = np.searchsorted(x[i, 0], 0.35)
    Tw, X = T[i][k], x[i, 0][k]
    bulk = 300 + 20 * np.pi * 0.01 * X / (1.2 * 0.3 * np.pi * 0.005**2 * 1000)
    dp = 32 * 1.8e-5 * 0.3 * 0.4 / 0.01**2                               # 进出口速度分布一样，总压损失应该等于静压降
    loss = next(k["value"] for k in summary(Result(c.dir))["key"] if k["label"] == "总压损失")
    return [("压降 Pa", mon(c, "inlet.p") - mon(c, "outlet.p"), dp, 0.03), ("总压损失 Pa", loss, dp, 0.03), ("努塞尔数", 20 * 0.01 / (Tw - bulk) / 0.025, 4.364, 0.02), ("壁面吸热 W", mon(c, "wall.Q"), 20 * np.pi * 0.01 * 0.4, 0.01)]


PIPE = """dimension("axi")
unit("mm")
fluid("water", cq.Workplane("XY").rect(3000, 25, centered=False).extrude(1))
name("inlet", "<X")
name("outlet", ">X")
name("wall", ">Y")
"""
PIPE_SET = {"physics": "flow", "bodies": {"water": {"rho": 1000, "mu": 0.001}}, "boundaries": {"inlet": {"type": "inlet", "velocity": 2.0, "profile": "developed"}, "outlet": "outlet"},
            "monitor": {"probes": {"a": [1800, 5, 0], "b": [2800, 5, 0]}}, "run": {"iterations": 4000}}


@case("光滑圆管湍流摩擦系数（Re=1e5，k-ω SST）", PIPE, {**PIPE_SET, "turbulence": "kOmegaSST"}, "流场")
def pipe_turb(c):
    return [("沿程阻力系数", (mon(c, "a.p") - mon(c, "b.p")) / 1.0 * 0.05 / (0.5 * 1000 * 4), 0.01799, 0.05)]


@case("光滑圆管湍流摩擦系数（Re=1e5，realizable k-ε 配壁面函数）", PIPE, {**PIPE_SET, "turbulence": "realizableKE"}, "流场")
def pipe_ke(c):
    return pipe_turb(c)


def cavity(Ra):
    L, dT, T0, nu, al = 0.05, 10.0, 300.0, 1.5e-5, 1.5e-5 / 0.71
    beta = Ra * nu * al / (9.81 * dT * L**3)
    return """dimension(2)
unit("m")
fluid("air", cq.Workplane("XY").rect(0.05, 0.05, centered=False).extrude(0.01))
name("hot", "<X")
name("cold", ">X")
name("ends", "rest")
""", {"physics": "heat", "bodies": {"air": {"rho": 1.2, "mu": 1.2 * nu, "cp": 1000, "k": 1.2 * 1000 * al, "beta": beta}}, "gravity": [0, -9.81, 0], "reference": {"temperature": T0}, "boundaries": {"hot": {"type": "wall", "temperature": T0 + dT / 2}, "cold": {"type": "wall", "temperature": T0 - dT / 2}}, "turbulence": "laminar"}, 1.2 * 1000 * al * dT


@case("方腔自然对流（de Vahl Davis，Ra=1e5）", *cavity(1e5)[:2], "传热")
def cavity5(c):
    return [("平均努塞尔数", mon(c, "hot.Q") / cavity(1e5)[2], 4.519, 0.02)]


@case("方腔自然对流（de Vahl Davis，Ra=1e6）", *cavity(1e6)[:2], "传热")
def cavity6(c):
    return [("平均努塞尔数", mon(c, "hot.Q") / cavity(1e6)[2], 8.800, 0.03)]


@case("复合平壁导热（两种材料、接触热阻、对流）", """dimension(2)
unit("mm")
solid("steel", cq.Workplane("XY").rect(10, 10, centered=False).extrude(1))
solid("plastic", cq.Workplane("XY", origin=(10, 0, 0)).rect(5, 10, centered=False).extrude(1))
name("hot", "<X")
name("cold", ">X")
name("sides", "rest")
""", {"physics": "heat", "bodies": {"steel": {"k": 40, "rho": 7800, "cp": 460}, "plastic": {"k": 0.5, "rho": 1200, "cp": 1500}}, "boundaries": {"hot": {"type": "wall", "temperature": 400}, "cold": {"type": "wall", "convection": {"h": 50, "temperature": 300}}, "steel_to_plastic": {"contact_resistance": 1e-3}}}, "传热")
def slab(c):
    q = 100 / (0.01 / 40 + 1e-3 + 0.005 / 0.5 + 1 / 50)
    return [("热流 W/m", mon(c, "steel.hot.Q"), q * 0.01, 0.005), ("外表面温度 K", wall(c, "T", "cold", "plastic")[2].mean(), 300 + q / 50, 0.001)]


@case("球壳导热（三维，四面体网格）", """unit("mm")
solid("shell", cq.Workplane("XY").sphere(30).cut(cq.Workplane("XY").sphere(10)))
name("inner", where=lambda f: f.radius < 20)
name("outer", "rest")
""", {"physics": "heat", "bodies": {"shell": {"k": 20, "rho": 7800, "cp": 500}}, "boundaries": {"inner": {"type": "wall", "heat_flux": 10000}, "outer": {"type": "wall", "temperature": 300}}, "mesh": {"size": 1.8}}, "传热")
def shell(c):
    x, A, T = wall(c, "T", "inner", "shell")
    a = np.linalg.norm(A, axis=1)
    return [("内外壁温差 K", (T * a).sum() / a.sum() - 300, 1e4 * 0.01**2 / 20 * (1 / 0.01 - 1 / 0.03), 0.01)]


@case("两层平壁导热（三维，两边网格不对齐）", """unit("mm")
solid("steel", cq.Workplane("XY").box(10, 20, 20, centered=False))
solid("plastic", cq.Workplane("XY", origin=(10, 0, 0)).box(5, 20, 20, centered=False))
name("hot", "<X")
name("cold", ">X")
name("sides", "rest")
""", {"physics": "heat", "bodies": {"steel": {"k": 40, "rho": 7800, "cp": 460}, "plastic": {"k": 0.5, "rho": 1200, "cp": 1500}}, "boundaries": {"hot": {"type": "wall", "heat_flux": 10000}, "cold": {"type": "wall", "temperature": 300}}}, "传热")
def joint(c):
    x, A, T = wall(c, "T", "hot", "steel")
    a = np.linalg.norm(A, axis=1)
    return [("内外壁温差 K", (T * a).sum() / a.sum() - 300, 1e4 * (0.01 / 40 + 0.005 / 0.5), 0.002), ("传出的热量 W", -mon(c, "plastic.cold.Q"), 1e4 * 4e-4, 0.002)]


@case("平行平板间的辐射换热（发射率 0.8 和 0.5）", """dimension(2)
unit("mm")
fluid("gap", cq.Workplane("XY").rect(50, 50, centered=False).extrude(1))
name("hot", "<X")
name("cold", ">X")
name("sides", "rest")
""", {"physics": "heat", "bodies": {"gap": {"rho": 1.0, "mu": 1.8e-5, "cp": 1000, "k": 0.03}}, "radiation": True, "boundaries": {"hot": {"type": "wall", "temperature": 800, "emissivity": 0.8}, "cold": {"type": "wall", "temperature": 400, "emissivity": 0.5}, "sides": "symmetry"}, "turbulence": "laminar"}, "传热")
def plates(c):
    x, A, q = wall(c, "qr", "hot", "gap")
    return [("辐射热流 W/m²", abs(q).mean(), 5.670e-8 * (800**4 - 400**4) / (1 / 0.8 + 1 / 0.5 - 1), 0.02), ("总热流 W/m", mon(c, "hot.Q"), (5.670e-8 * (800**4 - 400**4) / (1 / 0.8 + 1 / 0.5 - 1) + 0.03 * 400 / 0.05) * 0.05, 0.02)]


COLD = {"type": "wall", "temperature": 300, "emissivity": 1}


@case("方腔黑体辐射的角系数（交叉线法，只算对称的一半）", """dimension(2)
unit("mm")
fluid("gas", cq.Workplane("XY").rect(50, 100, centered=False).extrude(1))
name("hot", "<Y")
name("top", ">Y")
name("side", "<X")
name("mid", ">X")
""", {"physics": "heat", "bodies": {"gas": {"rho": 1.0, "mu": 1.8e-5, "cp": 1000, "k": 0.03}}, "radiation": True, "boundaries": {"hot": {**COLD, "temperature": 1000}, "top": COLD, "side": COLD, "mid": "symmetry"}, "turbulence": "laminar", "mesh": {"size": 2.5}}, "传热")
def cavity_rad(c):
    def share(q):
        x, A, v = wall(c, "qr", q, "gas")
        a = np.linalg.norm(A, axis=1)
        return abs((v * a).sum() / a.sum()) / (5.670e-8 * (1000**4 - 300**4))
    return [("热面发出的份额", share("hot"), 1.0, 0.005), ("到对面墙的份额", share("top"), 2**0.5 - 1, 0.01), ("到侧墙的份额", share("side"), 1 - 2**-0.5, 0.01)]


@case("平板的瞬态导热（中心温度）", """dimension(2)
unit("mm")
solid("plate", cq.Workplane("XY").rect(20, 5, centered=False).extrude(1))
name("a", "<X")
name("b", ">X")
name("sides", "rest")
""", {"physics": "heat", "bodies": {"plate": {"k": 20, "rho": 8000, "cp": 500, "temperature": 300}}, "boundaries": {"a": {"type": "wall", "temperature": 400}, "b": {"type": "wall", "temperature": 400}}, "time": {"mode": "transient", "end": 8.0, "dt": 0.05}, "monitor": {"probes": {"mid": [10, 2.5, 0]}}}, "传热")
def quench(c):
    Fo = 20 / 8000 / 500 * 8 / 0.01**2
    return [("中心温度 K", mon(c, "mid.T"), 400 - 100 * 4 / np.pi * (np.exp(-np.pi**2 / 4 * Fo) - np.exp(-9 * np.pi**2 / 4 * Fo) / 3), 0.002)]


RING = """dimension(2)
unit("mm")
fluid("oil", cq.Workplane("XY").circle(20).circle(10).extrude(1))
name("inner", on=cq.Workplane("XY").circle(10).extrude(1))
name("outer", "rest")
"""
COUETTE = 4 * np.pi * 0.1 * 100 * np.pi / 30 * 0.01**2 * 0.02**2 / (0.02**2 - 0.01**2)


@case("同心圆筒旋转流的力矩（内筒转）", RING, {"physics": "flow", "bodies": {"oil": {"rho": 900, "mu": 0.1}}, "boundaries": {"inner": {"type": "wall", "rotate": {"axis": [0, 0, 1], "center": [0, 0, 0], "rpm": 100}}}, "monitor": {"forces": [{"name": "in", "faces": ["inner"], "center": [0, 0, 0]}]}, "turbulence": "laminar"}, "流场")
def couette(c):
    return [("力矩 N·m/m", abs(mon(c, "in.Mz")), COUETTE, 0.01)]


@case("同心圆筒旋转流的力矩（旋转坐标系 MRF）", RING, {"physics": "flow", "bodies": {"oil": {"rho": 900, "mu": 0.1}}, "boundaries": {}, "rotating": [{"body": "oil", "axis": [0, 0, 1], "center": [0, 0, 0], "rpm": 100, "walls": ["inner"]}], "monitor": {"forces": [{"name": "in", "faces": ["inner"], "center": [0, 0, 0]}]}, "turbulence": "laminar"}, "流场")
def mrf(c):
    return [("力矩 N·m/m", abs(mon(c, "in.Mz")), COUETTE, 0.02)]


SLOT = """dimension(2)
unit("mm")
fluid("f", cq.Workplane("XY").rect({L}, 10, centered=False).extrude(1))
name("inlet", "<X")
name("outlet", ">X")
name("walls", "rest")
"""


@case("幂律流体平板间流动压降（n=0.6）", SLOT.format(L=200), {"physics": "flow", "bodies": {"f": {"rho": 1000, "mu": 0.1, "viscosity": {"model": "powerLaw", "k": 0.5, "n": 0.6, "nu0": 1.0, "nuinf": 1e-7}}}, "boundaries": {"inlet": {"type": "inlet", "velocity": 0.05}, "outlet": "outlet"}, "turbulence": "laminar", "monitor": {"probes": {"a": [80, 5, 0], "b": [180, 5, 0]}}}, "流场")
def powerlaw(c):
    n, K, h, U = 0.6, 0.5, 0.005, 0.05
    return [("压力梯度 Pa/m", (mon(c, "a.p") - mon(c, "b.p")) / 0.1, K / h * ((2 * n + 1) / n * U / h) ** n, 0.02)]


@case("多孔介质压降（达西–福希海默）", """dimension(2)
unit("mm")
fluid("air", cq.Workplane("XY").rect(250, 20, centered=False).extrude(1))
name("inlet", "<X")
name("outlet", ">X")
name("walls", "rest")
""", {"physics": "flow", "bodies": {"air": {"rho": 1.2, "mu": 1.8e-5}}, "sources": [{"box": [[100, -1, -9], [150, 21, 9]], "porous": {"d": 5e7, "f": 200}}], "mesh": {"divisions": {"walls": 100}}, "boundaries": {"inlet": {"type": "inlet", "velocity": 1.0}, "outlet": "outlet", "walls": {"type": "wall", "slip": True}}, "turbulence": "laminar"}, "流场")
def porous(c):
    return [("压降 Pa", mon(c, "inlet.p") - mon(c, "outlet.p"), (1.8e-5 * 5e7 + 0.5 * 1.2 * 200) * 0.05, 0.03)]


@case("周期平板流（体积力驱动）", SLOT.format(L=20), {"physics": "flow", "bodies": {"f": {"rho": 1000, "mu": 0.1}}, "boundaries": {"inlet": {"type": "periodic", "pair": "outlet"}}, "sources": [{"body": "f", "momentum": [120, 0, 0]}], "turbulence": "laminar"}, "流场")
def periodic(c):
    return [("平均速度 m/s", abs(mon(c, "outlet.flow")) / 1000 / 0.01, 120 * 0.01**2 / 12 / 0.1, 0.01)]


NOZZLE = """dimension("axi")
unit("mm")
x = np.linspace(0, 100, 41)
r = 20 - 10 * (3 * (x / 100) ** 2 - 2 * (x / 100) ** 3)
w = cq.Workplane("XY").moveTo(0, 0).lineTo(0, 20).spline([(float(a), float(b)) for a, b in zip(x[1:], r[1:])], tangents=[(1, 0), (1, 0)], includeCurrent=True).lineTo(100, 0).close().extrude(1)
fluid("air", w)
name("inlet", "<X")
name("outlet", ">X")
name("wall", ">Y")
"""


@case("收缩喷管可压缩流量（等熵，出口马赫数 0.57）", NOZZLE, {"physics": "flow", "compressible": True, "bodies": {"air": "air"}, "reference": {"pressure": 160000, "temperature": 300}, "boundaries": {"inlet": {"type": "inlet", "total_pressure": 40000, "temperature": 300}, "outlet": {"type": "outlet", "pressure": 0}, "wall": {"type": "wall", "slip": True}}, "turbulence": "laminar"}, "流场")
def nozzle(c):
    g, R, p0, T0 = 1.4, 287.05, 2e5, 300.0
    M = math.sqrt(2 / (g - 1) * ((p0 / 1.6e5) ** ((g - 1) / g) - 1))
    T = T0 / (1 + (g - 1) / 2 * M * M)
    return [("质量流量 g/s", abs(mon(c, "outlet.flow")) * 1e3, 1.6e5 / R / T * M * math.sqrt(g * R * T) * math.pi * 0.01**2 * 1e3, 0.02)]


@case("旋转圆盘的离心应力", 'dimension("axi")\nunit("mm")\nsolid("disk", cq.Workplane("XY").rect(5, 100, centered=False).extrude(1))\nname("mid", "<X")\nname("other", "rest")\n', {"physics": "structure", "bodies": {"disk": {"rho": 7850, "E": 206e9, "nu": 0.3, "rotate": {"axis": [1, 0, 0], "center": [0, 0, 0], "rpm": 6000}}}, "boundaries": {"mid": "symmetry"}}, "结构")
def disk(c):
    d = solid(c)
    i = np.argmin(np.hypot(d["points"][:, 0] - 0.0025, d["points"][:, 1]))
    return [("中心应力 MPa", mises(d["S"][-1])[i] / 1e6, 3.3 / 8 * 7850 * (6000 * np.pi / 30) ** 2 * 0.1**2 / 1e6, 0.02)]


TUREK = """dimension(2)
unit("m")
ch = cq.Workplane("XY").rect(2.5, 0.41, centered=False).extrude(0.1)
cyl = cq.Workplane("XY").center(0.2, 0.2).circle(0.05).extrude(0.1)
flag = cq.Workplane("XY", origin=(0, 0.19, 0)).rect(0.4, 0.02, centered=False).extrude(0.1).translate((0.2, 0, 0)).cut(cyl)
fluid("water", ch.cut(cyl))
solid("flag", flag)
name("inlet", "<X", of="water")
name("outlet", ">X", of="water")
name("root", on=cyl, of="flag")
name("cylinder", on=cyl, of="water")
name("walls", "rest", of="water")
"""


@case("Turek–Hron FSI1（稳态双向流固耦合）", TUREK, {"physics": "fsi", "bodies": {"water": {"rho": 1000, "mu": 1.0}, "flag": {"rho": 1000, "E": 1.4e6, "nu": 0.4}}, "boundaries": {"inlet": {"type": "inlet", "velocity": 0.2, "profile": "developed"}, "outlet": "outlet", "root": "fixed"}, "mesh": {"quality": "fine"}, "fsi": {"tolerance": 1e-3}}, "流固耦合")
def fsi1(c):
    d = solid(c)
    P, U = d["points"], d["U"][-1]
    i = np.argmin(np.hypot(P[:, 0] - 0.6, P[:, 1] - 0.2))
    F = 0.0
    for q in ("cylinder", "water_to_flag"):
        x, A, w = wall(c, "wallShearStress", q)
        p = wall(c, "p", q)[2]
        F += 1000 * (p * A[:, 0] - w[:, 0] * np.linalg.norm(A, axis=1)).sum() / 0.05
    return [("端点水平位移 mm", U[i, 0] * 1e3, 0.0227, 0.05), ("端点竖直位移 mm", U[i, 1] * 1e3, 0.8209, 0.10), ("阻力 N/m", F, 14.295, 0.02)]


def one(name):
    k = CASES[name]
    c = Case(OUT / name)
    t = time.time()
    try:
        if not os.environ.get("SIM_KEEP"):
            shutil.rmtree(c.dir, ignore_errors=True)
            c.dir.mkdir(parents=True)
            c.geometry(k["script"])
            c.setup(k["spec"])
            c.run()
        rows = [(q, float(v), float(r), tol, bool(abs(v - r) <= (float(tol[1:]) if isinstance(tol, str) else tol * abs(r) if r else tol))) for q, v, r, tol in k["check"](c)]
        i = c.run_info or {}
        return name, rows, None, time.time() - t, i.get("cells")
    except Exception as e:
        return name, [], f"{type(e).__name__}: {e}\n{traceback.format_exc()[-900:]}", time.time() - t, None


def main():
    want = [a for a in sys.argv[1:] if not a.startswith("-")] or list(CASES)
    if q := next((a[7:] for a in sys.argv if a.startswith("--part=")), ""):      # --part=0/4：分成 4 份，只跑第 1 份
        i, k = map(int, q.split("/"))
        want = want[i::k]
    n = int(next((a[2:] for a in sys.argv if a.startswith("-j")), 2))
    OUT.mkdir(parents=True, exist_ok=True)
    out, bad = [], 0
    with ProcessPoolExecutor(n) as ex:
        for name, rows, err, t, cells in ex.map(one, want):
            print(f"\n{CASES[name]['label']}（{name}，{t:.0f} 秒，{cells or '-'} 个单元）")
            if err:
                bad += 1
                print("  失败：" + err)
            for q, v, r, tol, ok in rows:
                bad += not ok
                print(f"  {'通过' if ok else '超差'}  {q}: {v:.5g}  参考 {r:.5g}  偏差 {(v - r) / abs(r) * 100 if r else v:+.2f}{'%' if r else ''}（允许 {tol if isinstance(tol, str) else f'{tol * 100:g}%'}）", flush=True)
            out.append({"name": name, "label": CASES[name]["label"], "group": CASES[name]["group"], "rows": rows, "error": err, "seconds": t, "cells": cells})
    old = {x["name"]: x for x in read_json(OUT / "结果.json", []) or []}
    old.update({x["name"]: x for x in out})
    (OUT / "结果.json").write_text(json.dumps(list(old.values()), ensure_ascii=False, indent=1), encoding="utf-8")
    print(f"\n{'全部通过' if not bad else f'{bad} 项没有通过'}")
    sys.exit(bool(bad))


if __name__ == "__main__":
    main()
