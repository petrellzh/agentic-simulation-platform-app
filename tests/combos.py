"""把各种设置搭配起来各算几步：多孔介质、局部热源、体积力、旋转区，配上稳态、瞬态、可压缩、传热、共轭传热、二维。用来发现只有凑在一起才出的错。

  python tests/combos.py                 全部，几分钟
  python tests/combos.py --part 0/2      分成 2 份，只跑第 0 份      --jobs 2  同时跑几个
"""
from __future__ import annotations

import argparse
import math
import shutil
import sys
import tempfile
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from sim.pipeline import Case

ENDS = 'name("inlet", "<X"); name("outlet", ">X"); name("wall", "rest")\n'
DUCT = 'unit("mm")\nfluid("air", cq.Workplane("XY").box(100, 20, 20))\n' + ENDS
BLOCK = 'unit("mm")\nfluid("air", cq.Workplane("XY").box(100, 20, 20))\nsolid("block", cq.Workplane("XY").box(20, 20, 5).translate((0, 0, -12.5)))\n' + ENDS
FLAT = 'unit("mm")\ndimension(2)\nfluid("air", cq.Workplane("XY").box(100, 20, 1))\n' + ENDS
TANK = 'unit("mm")\nw = cq.Workplane("XY").circle(8).extrude(6).translate((0, 0, 7))\nfluid("water", cq.Workplane("XY").circle(20).extrude(20).cut(w))\nname("rotor", on=w); name("wall", rest=True)\n'
AIR, ALU = {"material": "air"}, {"material": "aluminium"}
BOX, THIN = [[-10, -9, -9], [10, 9, 9]], [[-10, -5, 0], [10, 5, 1]]
FOAM = {"d": 1e6, "f": 10}
SOON = {"end": 0.004, "dt": 0.0004, "save": 5}
SPIN = {"axis": [1, 0, 0], "center": [0, 0, 0], "rpm": 600, "radius": 8, "from": -10, "to": 10, "walls": []}
STIR = [{"axis": [0, 0, 1], "center": [0, 0, 0], "rpm": 300, "walls": ["rotor"]}]


def duct(v=1, **k):
    return {"inlet": {"type": "inlet", "velocity": v, **k}, "outlet": "outlet", "wall": "wall"}


def flow(geo=DUCT, air=AIR, v=1, **k):
    return geo, {"physics": "flow", "bodies": {"air": air}, "boundaries": duct(v), **k}


def heat(geo=DUCT, air=AIR, block=None, **k):
    return geo, {"physics": "heat", "bodies": {"air": air, **({"block": block} if block else {})}, "boundaries": duct(temperature=300), **k}


def tank(**k):
    return TANK, {"bodies": {"water": {"material": "water"}}, "rotating": STIR, **k}


CASES = {
    "流场，整个区域多孔": flow(air={**AIR, "porous": FOAM}),
    "流场，局部多孔": flow(sources=[{"box": BOX, "porous": FOAM}]),
    "流场，体积力": flow(sources=[{"box": BOX, "momentum": [5, 0, 0]}]),
    "流场，圆柱形区域的体积力": flow(sources=[{"cylinder": [[-10, 0, 0], [10, 0, 0], 6], "momentum": [5, 0, 0]}]),
    "流场，旋转区": flow(rotating=[SPIN]),
    "可压缩，局部多孔": flow(v=100, compressible=True, sources=[{"box": BOX, "porous": FOAM}]),
    "可压缩，旋转区": flow(v=100, compressible=True, rotating=[SPIN]),
    "可压缩，体积力": flow(v=100, compressible=True, sources=[{"box": BOX, "momentum": [50, 0, 0]}]),
    "瞬态，多孔": flow(time=SOON, sources=[{"box": BOX, "porous": FOAM}]),
    "瞬态，旋转区": flow(time=SOON, rotating=[SPIN]),
    "瞬态可压缩，多孔": flow(v=60, compressible=True, time={"end": 2e-4, "dt": 2e-5, "save": 3}, sources=[{"box": BOX, "porous": FOAM}]),
    "传热，整个区域多孔": heat(air={**AIR, "porous": FOAM}),
    "传热，局部热源": heat(sources=[{"box": BOX, "heat": 0.05}]),
    "传热，热源加多孔加体积力": heat(sources=[{"box": BOX, "heat": 0.05, "porous": FOAM, "momentum": [2, 0, 0]}]),
    "传热，旋转区": heat(rotating=[SPIN]),
    "传热，重力加热源": heat(gravity=True, sources=[{"box": BOX, "heat": 0.05}]),
    "瞬态传热，热源": heat(time=SOON, sources=[{"box": BOX, "heat": 0.05}]),
    "共轭传热，固体发热，流体多孔": heat(BLOCK, block={**ALU, "heat": 1}, sources=[{"body": "air", "box": BOX, "porous": FOAM}]),
    "共轭传热，固体里的局部热源": heat(BLOCK, block=ALU, sources=[{"body": "block", "box": [[-5, -5, -15], [5, 5, -10]], "heat": 1}]),
    "共轭传热，旋转区": heat(BLOCK, block={**ALU, "heat": 1}, rotating=[{**SPIN, "body": "air"}]),
    "共轭传热，辐射加重力": heat(BLOCK, block={**ALU, "heat": 1}, radiation=True, gravity=True),
    "瞬态共轭传热": heat(BLOCK, block={**ALU, "heat": 1}, time=SOON),
    "二维传热，热源": heat(FLAT, sources=[{"box": THIN, "heat": 5}]),
    "二维流场，多孔": flow(FLAT, sources=[{"box": THIN, "porous": FOAM}]),
    "搅拌罐": tank(physics="flow", boundaries={"rotor": "wall", "wall": "wall"}),
    "搅拌罐，传热": tank(physics="heat", boundaries={"rotor": {"type": "wall", "temperature": 320}, "wall": {"type": "wall", "temperature": 300}}),
}


def one(name):
    from sim.post.data import Result
    geo, s = CASES[name]
    d, t = Path(tempfile.mkdtemp(prefix="搭配 ")), time.time()
    try:
        c = Case(d)
        c.geometry(geo)
        c.setup({"mesh": {"quality": "coarse"}, "run": {"iterations": 40}, **s})
        n = c.mesh()["cells"]
        x = c.solve()
        r = Result(d)
        F = r.fields()
        bad = [f for f in F if not F[f]["surface"] and not math.isfinite(r.stats(f)["max"])]
        ok, say = bool(F) and not bad, f"{x['app']}，{n} 个单元，{x['steps']} 步" + (f"，没有数值的：{bad}" if bad else "")
    except Exception as e:
        ok, say = False, f"{type(e).__name__}: {str(e)[:500]}".replace("\n", " ")
    finally:
        shutil.rmtree(d, ignore_errors=True)
    return name, ok, say, time.time() - t


if __name__ == "__main__":
    a = argparse.ArgumentParser()
    a.add_argument("names", nargs="*")
    a.add_argument("--part", default="0/1")
    a.add_argument("--jobs", type=int, default=1)
    a = a.parse_args()
    i, n = map(int, a.part.split("/"))
    todo, bad = [k for k in CASES if not a.names or k in a.names][i::n], []
    with ProcessPoolExecutor(a.jobs) as p:
        for name, ok, say, s in p.map(one, todo):
            print(f"{'通过' if ok else '不通过'} {name}  {say} {s:.0f} 秒", flush=True)
            bad += [] if ok else [name]
    print(f"\n{len(todo)} 种搭配，" + (f"{len(bad)} 种不通过：{'、'.join(bad)}" if bad else "全部通过"))
    sys.exit(bool(bad))
