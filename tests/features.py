"""在装好的软件上检查：每种网格方法、修补破损的 STL、官方算例、语音识别、取线画曲线。每项都很小，全部跑完几分钟。

  python tests/features.py              全部
  python tests/features.py 网格 语音    只做几类（网格、散热器、修补、算例、语音）
  python tests/features.py --part 0/2   分成 2 份，只跑第 0 份      --jobs 2  同时跑几个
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
import wave
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import numpy as np

from sim.pipeline import Case

PIPE = """unit("mm")
fluid("water", cq.Workplane("YZ").circle(10).extrude(200))
name("inlet", "<X")
name("outlet", ">X")
name("wall", "rest")
"""
# 芯片上面放散热器：薄的块挨着疏密不同的块，结构化网格最容易在这里翻转
SINK = """unit("mm")
chip = cq.Workplane("XY").box(20, 20, 2, centered=(True, True, False))
sink = cq.Workplane("XY").box(60, 60, 5, centered=(True, True, False)).translate((0, 0, 2))
for i in range(9):
    sink = sink.union(cq.Workplane("XY").box(60, 1.5, 24, centered=(True, True, False)).translate((0, -29.25 + i * 7.3125, 7)))
fluid("air", cq.Workplane("XY").box(220, 80, 52, centered=(True, True, False)).translate((50, 0, 0)))
solid("sink", sink)
solid("chip", chip)
name("inlet", "<X", of="air")
name("outlet", ">X", of="air")
name("duct", rest=True)
"""
HEAT = {"physics": "heat", "bodies": {"air": {"material": "air"}, "sink": {"material": "aluminium"}, "chip": {"material": "silicon", "heat": 30}},
        "boundaries": {"inlet": {"type": "inlet", "velocity": 4, "temperature": 300}, "outlet": "outlet", "duct": "wall"}}
FLOW = {"physics": "flow", "bodies": {"water": {"material": {"rho": 1000, "mu": 0.001}}}, "turbulence": "laminar",
        "boundaries": {"inlet": {"type": "inlet", "velocity": 0.02, "profile": "developed"}, "outlet": "outlet"}, "run": {"iterations": 400}}
# 网格方法: (压降和理论值最多差多少, 用这种方法时应该占多数的单元)
MESH = {"snappy": (.03, "hex"), "cartesian": (.03, "hex"), "poly": (.05, "poly"), "tet": (.05, "tet"), "sweep": (.03, "hex"), "blocks": (.03, "hex"), "gmsh": (.10, None)}
# 求解程序各不相同的官方算例，每个只算几步
CASES = {
    "multiphase/interFoam/laminar/damBreak/damBreak": "溃坝，两种流体",
    "multiphase/icoReactingMultiphaseInterFoam/evaporationMultiComponent": "蒸发",
    "multiphase/cavitatingFoam/RAS/throttle": "空化",
    "multiphase/twoPhaseEulerFoam/laminar/bubbleColumn": "气泡塔，欧拉双流体",
    "lagrangian/sprayFoam/aachenBomb": "燃油喷雾",
    "lagrangian/icoUncoupledKinematicParcelFoam/hopper/hopperEmptying": "料斗里的颗粒，接着另一个算例算",
    "combustion/reactingFoam/laminar/counterFlowFlame2D": "对冲火焰",
    "combustion/chemFoam/h2": "氢气的化学反应",
    "compressible/rhoCentralFoam/shockTube": "激波管",
    "heatTransfer/buoyantBoussinesqSimpleFoam/hotRoom": "房间里的热对流",
    "incompressible/pimpleFoam/laminar/mixerVesselAMI2D/mixerVesselAMI2D": "搅拌槽，滑移网格",
    "electromagnetics/mhdFoam/hartmann": "磁流体",
    "discreteMethods/dsmcFoam/freeSpacePeriodic": "稀薄气体",
    "stressAnalysis/solidDisplacementFoam/plateHole": "带孔板受拉",
    "basic/laplacianFoam/flange": "法兰导热",
    "financial/financialFoam/europeanCall": "期权定价",
}
SAY, HEARD = "语音.wav", ("湍流模型", "大涡模拟", "0.001秒", "10个周期")


def mesh(how, d):
    from sim.config import read_json
    from sim.post.data import Result
    lim, kind = MESH[how]
    c = Case(d)
    c.geometry(PIPE)
    c.setup({**json.loads(json.dumps(FLOW)), "mesh": {"quality": "coarse", "mesher": how}})
    c.run()
    m = read_json(d / "网格" / "info.json")
    q = next(iter(m["quality"].values()))
    r = Result(d)
    dp = (r.mean("p", "inlet") - r.mean("p", "outlet")) / (8 * .001 * .2 * .02 / .01 ** 2)
    x, u = r.xy("U.x", {"line": [[100, 0, 0], [100, 9, 0]]})          # 充分发展的层流：抛物线
    err = float(np.nanmax(np.abs(np.asarray(u) / .04 - (1 - (np.asarray(x) * .009 / max(np.nanmax(x), 1e-30) / .01) ** 2)))) if len(x) > 5 else 9
    most = max(("hex", "tet", "poly", "prism"), key=lambda k: q[k] or 0)
    ok = abs(dp - 1) <= lim and err <= .06 and (kind is None or most == kind)
    return ok, f"{m['cells']} 个单元，{most} 为主，压降 / 理论值 {dp:.4f}，速度分布最多差 {err:.1%}"


def stack(how, d):
    """芯片加散热器：中、粗两种疏密都要划得成，单元不翻转，每个边界的面积和几何一致；粗的再算几步，三个部件之间接得上。"""
    from sim.config import read_json
    from sim.post.data import Result
    c, out, ok = Case(d), [], True
    c.geometry(SINK)
    for q, most in ("medium", 1.5e6), ("coarse", 6e5):
        c.setup({**json.loads(json.dumps(HEAT)), "mesh": {"quality": q, "mesher": how, "kind": "structured"}, "run": {"iterations": 5}})
        c.mesh()
        m = read_json(d / "网格" / "info.json")
        w = max(x["max_non_ortho"] or 0 for x in m["quality"].values())
        ok &= m["cells"] <= most and w <= 50 and all(x["ok"] and not x["tet"] and not x["poly"] for x in m["quality"].values()) and m["quality"]["air"]["cells"] > 1e5
        out.append(f"{m['cells']} 个单元，最大非正交角 {w:.0f}°")
    c.solve()
    T = Result(d).mean("T", part="chip")
    return ok and 27 < T < 1500, "；".join(out) + f"；算 5 步，芯片 {T:.1f} ℃"


def repair(_, d):
    """两个互相穿过的盒子，删掉一些三角形、翻转一些：修好以后体积要对。"""
    import cadquery as cq
    a, b = cq.Workplane("XY").box(40, 30, 20), cq.Workplane("XY").box(20, 20, 40).translate((5, 3, 8))
    want = a.union(b).val().Volume()
    V, F = [], []
    for s in (a, b):
        v, t = s.val().tessellate(.1)
        F += [[i + len(V) for i in q] for q in t]
        V += [(p.x, p.y, p.z) for p in v]
    V, F = np.array(V), np.array(F)
    for _ in range(3):                                                # 每个三角形分成四个，破口才小
        P = V[F]
        m = (P + np.roll(P, -1, 1)) / 2
        F = np.arange(len(P) * 12).reshape(-1, 3)
        V = np.stack([P[:, 0], m[:, 0], m[:, 2], m[:, 0], P[:, 1], m[:, 1], m[:, 2], m[:, 1], P[:, 2], m[:, 0], m[:, 1], m[:, 2]], 1).reshape(-1, 3)
    keep = np.random.default_rng(1).random(len(F)) > .01
    F = F[keep]
    F[::50] = F[::50, ::-1]
    (d / "输入").mkdir()
    P = V[F].astype("<f4")
    rec = np.zeros(len(P), np.dtype([("n", "<f4", 3), ("v", "<f4", (3, 3)), ("a", "<u2")]))
    rec["v"] = P
    (d / "输入" / "坏的.stl").write_bytes(b"\0" * 80 + np.uint32(len(P)).tobytes() + rec.tobytes())
    i = Case(d).geometry('unit("mm")\nfluid("air", load("坏的.stl", repair=True))\nname("wall", "rest")\n')
    v = i["bodies"][0]["volume"]
    v = v * 1e9 if v < 1 else v
    return abs(v / want - 1) < .03, f"去掉 {len(keep) - keep.sum()} 个三角形、两块互相穿过，修好后的体积 / 原来的 {v / want:.4f}"


def official(w, d, n=5, job=None, coarse=1):
    from sim.foam import dicts, free
    from sim.post.data import Result
    q = free.start(d, w)
    if coarse != 1:
        free.refine(d, coarse)
    main = free.main_solver(q["steps"])[1]
    for c in (d / "算例").rglob("system/controlDict"):                # 只算几步；先算的那一段多算一点，后面要用它存下来的数据
        m = n if (d / "算例" / main) == c.parent.parent else max(n, 120)
        t = c.read_text(encoding="utf-8", errors="replace")
        k = dicts.parse(t)
        a, dt, b = (free.number(k.get(x), y) for x, y in (("startTime", 0), ("deltaT", 1e-3), ("endTime", 0)))
        if a + m * dt < b:
            for x, y in (("endTime", a + m * dt), ("writeControl", "timeStep"), ("writeInterval", m), ("purgeWrite", 0)):
                t = dicts.put(t, x, y)
            c.write_text(t, encoding="utf-8", newline="\n")
    c = Case(d)
    c.setup({"physics": "openfoam", "title": CASES.get(w, w.split("/")[-1]), "tutorial": q["tutorial"], "steps": q["steps"]})
    c.mesh(job=job)
    x = c.solve(job=job)
    r = Result(d)
    F = r.fields()
    bad = [f for f in F if not F[f]["surface"] and not math.isfinite(r.stats(f)["max"])]
    return bool(F) and not bad, f"{x['app']} 算了 {x['steps']} 步，{x['cells']} 个单元，{len(F)} 个物理量" + (f"，没有数值的：{bad}" if bad else "")


def speak(_, d):
    from sim import voice
    with wave.open(str(Path(__file__).with_name(SAY))) as w:
        a = np.frombuffer(w.readframes(w.getnframes()), "<i2").astype(np.float32) / 32768
    t0 = time.time()
    voice.load()
    t1 = time.time()
    t = voice.hear(a, True)["text"]
    t2 = time.time()
    fixed = voice.tidy(voice.digits(voice.fix("流苦偶合用团流模型")))
    return all(x in t for x in HEARD) and "流固耦合" in fixed and "湍流模型" in fixed, f"听到“{t}”，载入 {t1 - t0:.1f} 秒，识别 {len(a) / 16000:.1f} 秒的话用了 {t2 - t1:.2f} 秒"


def todo():
    return [*(("网格", k) for k in MESH), ("散热器", "blocks"), ("修补", "stl"), ("语音", "wav"), *(("算例", k) for k in CASES)]


def one(key):
    kind, name = key
    d, t = Path(tempfile.mkdtemp(prefix="simfeatures-")), time.time()
    try:
        ok, text = {"网格": mesh, "散热器": stack, "修补": repair, "算例": official, "语音": speak}[kind](name, d)
        return key, bool(ok), text, time.time() - t
    except Exception as e:
        return key, False, f"{type(e).__name__}: {str(e)[:700]}", time.time() - t
    finally:
        shutil.rmtree(d, ignore_errors=True)


def main():
    a = argparse.ArgumentParser()
    a.add_argument("names", nargs="*")
    a.add_argument("--part", default="0/1")
    a.add_argument("--jobs", type=int, default=2)
    a = a.parse_args()
    i, n = map(int, a.part.split("/"))
    keys = [k for k in todo() if not a.names or k[0] in a.names or any(x in k[1] for x in a.names)][i::n]
    bad = 0
    with ProcessPoolExecutor(min(a.jobs, os.cpu_count() or 1)) as ex:
        for key, ok, text, t in ex.map(one, keys):
            bad += not ok
            print("通过" if ok else "失败", *key, CASES.get(key[1], ""), text, f"{t:.0f} 秒", flush=True)
    print(f"\n{len(keys)} 个，{'全部通过' if not bad else f'{bad} 个没有通过'}")
    sys.exit(bool(bad))


if __name__ == "__main__":
    main()
