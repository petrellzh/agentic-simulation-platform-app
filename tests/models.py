"""求解设置里能选的每种湍流模型、数值格式、壁面函数和算法都算一个小算例，确认能跑通、结果在合理范围。

  python tests/models.py                    全部
  python tests/models.py kEpsilon duct      指定模型，或 duct（三维方形风道）、格式、壁面函数、高速
  python tests/models.py --part 0/4         分成 4 份，只跑第 0 份      --jobs 2  同时跑几个

  后台阶（二维）  稳态模型：不可压看入口到出口的压力恢复，可压缩和 k-ω SST 比
  小台阶（三维）  大涡模拟、分离涡模拟：几个时间步，看压力是不是正常
  方形风道（三维）摩擦系数和布拉修斯公式比
  高速  马赫 2 的气流过 10° 斜坡，密度基求解器，激波后的压力和斜激波理论比
  格式  低雷诺数后台阶（层流），换一种格式，压力恢复和默认设置比，差别不超过一成
"""
from __future__ import annotations

import argparse
import json
import math
import os
import shutil
import sys
import tempfile
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from sim import spec as S
from sim.config import read_json
from sim.pipeline import Case

STEP = """dimension(2)
unit("mm")
fluid("air", cq.Workplane("XY").polyline([(-40,10),(0,10),(0,0),(200,0),(200,40),(-40,40)]).close().extrude(1))
name("inlet", "<X")
name("outlet", ">X")
name("wall", "rest")
"""
STEP3 = """unit("mm")
fluid("air", cq.Workplane("XY").polyline([(-20,10),(0,10),(0,0),(80,0),(80,30),(-20,30)]).close().extrude(20))
name("inlet", "<X")
name("outlet", ">X")
name("side1", "<Z")
name("side2", ">Z")
name("wall", "rest")
"""
DUCT = """unit("mm")
fluid("air", cq.Workplane("XY").box(400, 40, 40, centered=(False, True, True)))
name("inlet", "<X")
name("outlet", ">X")
name("wall", "rest")
"""
WEDGE = """dimension(2)
unit("mm")
a = math.radians(10)
fluid("air", cq.Workplane("XY").polyline([(-200,0),(0,0),(800,800*math.tan(a)),(800,800),(-200,800)]).close().extrude(1))
name("inlet", "<X")
name("outlet", ">X")
name("top", ">Y")
name("wall", "rest")
"""
from sim.foam import options as O
from sim.foam.options import MODELS
RAS = [m for m in MODELS if m not in S.LES | {"laminar", "DNS"}]


def flow(model, U, **k):
    return {"physics": "flow", "bodies": {"air": {"material": "air"}}, "turbulence": model, "run": {"cores": 1, "iterations": 400}, "mesh": {"size": 2.0},
            "boundaries": {"inlet": {"type": "inlet", "velocity": U}, "outlet": "outlet", "wall": "wall"}, **k}


def todo():
    out = {}
    for m in RAS:
        out[m, "不可压"] = STEP, flow(m, 10), (-25, -8)
        if not MODELS[m].inc:
            out[m, "可压缩"] = STEP, flow(m, 80, compressible=True), (-1700, -450)
    for m in [*sorted(S.LES), "DNS"]:
        for how, U, k, lim in (("不可压", 10, {}, (-60, 0)), ("可压缩", 80, {"compressible": True}, (-12000, 0 if m != "DNS" else 12000))):     # 直接模拟没有数值耗散，起动时的声波还在来回传
            if m in MODELS and MODELS[m].inc and k:
                continue
            s = flow(m, U, time={"end": 0.05 / U, "save": 2}, **k)
            s["mesh"] = {"size": 2.5, "layers": False}
            s["boundaries"].update(side1="symmetry", side2="symmetry")
            out[m, how] = STEP3, s, lim
    slow = lambda n, **k: {**flow("laminar", 0.1), "run": {"cores": 1, "iterations": 300}, "numerics": n, **k}
    tr = {"time": {"end": 1.5, "save": 2, "dt": 0.005}}
    lim = (0.0036, 0.0044)                                            # 默认设置（二阶迎风）的结果是 0.0040 Pa
    for k, names in (("convection", O.CONV), ("gradient", O.GRAD), ("limiter", O.LIMITER), ("normal", O.NORMAL)):
        for v in names:
            if v != "downwind":
                out["格式", f"{k} {v}"] = STEP, slow({k: v}), lim
    for v in ("simple", "simplec"):
        out["格式", f"algorithm {v}"] = STEP, slow({"algorithm": v}), lim
    for v in O.TIME:
        if v != "steadyState":
            out["格式", f"time_scheme {v}"] = STEP, slow({"time_scheme": v}, **tr), lim
    for v in ("piso", "pimple"):
        out["格式", f"algorithm {v}"] = STEP, slow({"algorithm": v}, **(tr if v == "pimple" else {"time": {"end": 1.5, "save": 2}})), lim
    for v in O.WALLS:
        q = flow("kOmegaSST", 10)
        q["turbulence"], q["mesh"] = {"model": "kOmegaSST", "wall": v}, {"size": 2, "layers": False}
        out["壁面函数", v] = STEP, q, (-25, -8)
    U2, slip = 2 * math.sqrt(1.4 * 287.05 * 288.15), {"type": "wall", "slip": True}
    fast = lambda n=None, **k: {"physics": "flow", "bodies": {"air": {"material": "air"}}, "turbulence": "laminar", "numerics": {"solver": "density", **(n or {})}, "reference": {"temperature": 288.15}, "mesh": {"size": 20, "layers": False}, "run": {"cores": 1},
                                "boundaries": {"inlet": {"type": "inlet", "velocity": U2, "pressure": 0, "temperature": 288.15}, "outlet": "outlet", "wall": slip, "top": slip}, **k}
    for v in O.FLUX:
        out["高速", f"通量 {v}"] = WEDGE, fast({"flux": v}), (0.985, 1.015)
    out["高速", "瞬态"] = WEDGE, fast(time={"end": 0.006, "save": 2}), (0.985, 1.015)
    out["高速", "kOmegaSST"] = WEDGE, {**fast(turbulence="kOmegaSST", mesh={"size": 20}), "boundaries": {**fast()["boundaries"], "wall": "wall"}}, (0.98, 1.05)
    for m, U in (("kOmegaSST", 10), ("realizableKE", 40), ("kEpsilon", 80)):
        s = flow(m, U, monitor={"probes": {"a": [200, 0, 0], "b": [380, 0, 0]}})
        s["mesh"] = {"size": 5}
        s["bodies"]["air"] = {"rho": 1.2, "mu": 1.8e-5}
        s["boundaries"]["inlet"]["profile"] = "developed"
        out["duct", f"{m} {U} m/s"] = DUCT, s, (0.85, 1.15)
    return out


def one(key):
    script, spec, (lo, hi) = todo()[key]
    d, t = Path(tempfile.mkdtemp(prefix="simmodels-")), time.time()
    try:
        c = Case(d / "算例")
        c.dir.mkdir()
        c.geometry(script)
        c.setup(json.loads(json.dumps(spec)))
        c.run()
        if key[0] == "高速":
            from sim.post.data import Result
            v = (float(Result(c.dir).probe("p", [[500, 120, 0]])[0]) + 101325) / 101325 / 1.7066
            return key, lo <= v <= hi, f"激波后的压力 / 理论值 {v:.4f}（应在 {lo:g} 到 {hi:g}）", time.time() - t
        mon = {k: v[-1][1] for k, v in read_json(c.dir / "计算" / "history.json")["monitors"].items() if v}
        if key[0] == "duct":
            U = spec["boundaries"]["inlet"]["velocity"]
            v = (mon["a.p"] - mon["b.p"]) / 0.18 * 0.04 / (0.6 * U * U) / (0.316 * (U * 0.04 / 1.5e-5) ** -0.25)
            what = "摩擦系数 / 布拉修斯公式"
        else:
            v, what = mon["inlet.p"] - mon["outlet.p"], "入口减出口的压力 Pa"
        return key, math.isfinite(v) and lo <= v <= hi, f"{what} {v:.4g}（应在 {lo:g} 到 {hi:g}）", time.time() - t
    except Exception as e:
        return key, False, f"{type(e).__name__}: {str(e)[:500]}", time.time() - t
    finally:
        shutil.rmtree(d, ignore_errors=True)


def main():
    a = argparse.ArgumentParser()
    a.add_argument("names", nargs="*")
    a.add_argument("--part", default="0/1")
    a.add_argument("--jobs", type=int, default=max(1, min(4, os.cpu_count() or 2)))
    a = a.parse_args()
    i, n = map(int, a.part.split("/"))
    keys = [k for k in todo() if not a.names or k[0] in a.names][i::n]
    bad = 0
    with ProcessPoolExecutor(a.jobs) as ex:
        for key, ok, text, t in ex.map(one, keys):
            bad += not ok
            print("通过" if ok else "失败", *key, text, f"{t:.0f} 秒", flush=True)
    print(f"\n{len(keys)} 个，{'全部通过' if not bad else f'{bad} 个没有通过'}")
    sys.exit(bool(bad))


if __name__ == "__main__":
    main()
