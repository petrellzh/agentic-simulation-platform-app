"""叶片通道的检查：建几何、写和读叶片文件、用 TurboGrid 和 NUMECA AutoGrid5 划网格、求解。用的是测试替身，不是真的软件。

  软件自带的python tests/blades.py [另一个有 tkinter、numpy、scipy、vtk 的 python]     后一个用来运行替身；不写就不开窗口
"""
import json
import os
import re
import shutil
import subprocess
import sys
import tempfile
import threading
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE.parent)]
import numpy as np                                                    # noqa: E402
import yaml                                                           # noqa: E402

from sim import config                                                # noqa: E402
from sim.config import SimError, read_json                            # noqa: E402
from sim.foam import runtime                                          # noqa: E402
from sim.foam.case import write                                       # noqa: E402
from sim.foam.files import read_mesh                                  # noqa: E402
from sim.mesh import choose, find, passage, trace, trial              # noqa: E402
from sim.mesh.fluent import _area                                     # noqa: E402
from sim.pipeline import Case                                         # noqa: E402
from sim.post.data import Result                                      # noqa: E402
from sim.post.summary import summary                                  # noqa: E402

NAME = {"turbogrid": "TurboGrid", "numeca": "AutoGrid5"}
TOP, bad = Path(tempfile.mkdtemp(prefix="叶片 测试 ")), []
WINDOW = len(sys.argv) > 1
SET = {"physics": "flow", "bodies": {"air": {"material": "air"}}, "boundaries": {"inlet": {"type": "inlet", "velocity": 20}, "outlet": {"type": "outlet"}}, "rotating": [{"axis": [0, 0, 1], "center": [0, 0, 0], "rpm": -1100, "walls": ["hub", "blade"]}]}


def check(ok, what):
    print("通过  " if ok else "没通过", what, flush=True)
    if not ok:
        bad.append(what)


def fake(key, to=TOP / "装的 软件"):
    d = {"turbogrid": "turbogrid", "numeca": "autogrid"}[key]
    r = subprocess.run([sys.argv[1] if WINDOW else sys.executable, "-c", "import sys; sys.path[:0] = sys.argv[1:4]; import emulator; print(emulator.fake(sys.argv[4]))", str(HERE / d), str(HERE / "turbo"), str(HERE.parent), str(to)], capture_output=True, text=True, encoding="utf-8", env={**os.environ, "PYTHONUTF8": "1"})
    if r.returncode:
        raise SystemExit(r.stdout + r.stderr)
    return Path(r.stdout.strip())


def case(name, tool=None, quality="coarse", **more):
    c = Case(TOP / name)
    shutil.copytree(TOP / "几何", c.dir, dirs_exist_ok=True)
    c.setup({**SET, **more, "mesh": {"quality": quality, **({"mesher": tool} if tool else {})}})
    return c


def files():
    """几何，写成 .geomTurbo 再读回来。"""
    c = Case(TOP / "几何")
    a = c.geometry(trial.BLADE)["bodies"][0]["volume"]
    info = read_json(c.dir / "几何" / "faces.json")
    row = passage.Row(c.dir, info, "air")
    d = Case(TOP / "读回来")
    (d.dir / "输入").mkdir(parents=True)
    row.geomturbo(d.dir / "输入" / "fan.geomTurbo")
    b = d.geometry('unit("mm")\nfluid("air", blade_row(load("fan.geomTurbo")))\n')["bodies"][0]["volume"]
    check(abs(b / a - 1) < 2e-3, f"叶片文件写出去再读回来，通道体积差 {(b / a - 1) * 100:+.3f}%")
    c.setup({**SET, "mesh": {"quality": "coarse"}})
    p = c.spec()["boundaries"]["per1"]
    check(p["type"] == "periodic" and p["pair"] == "per2" and abs(p["angle"] - 20) < 1e-9, "两侧的周期面自动设好")
    turn = lambda **q: {"type": "periodic", "axis": [0, 0, 1], **q}
    for what, per in (("都写成正的", {"per1": turn(pair="per2", angle=20), "per2": turn(pair="per1", angle=20)}), ("写反", {"per1": turn(pair="per2", angle=-20)})):
        c.setup({**SET, "boundaries": {**SET["boundaries"], **per}})
        a = [c.spec()["boundaries"][n]["angle"] for n in ("per1", "per2")]
        check(a == [20, -20], f"周期面两侧的转角{what}，自动改成一正一负")
    try:
        c.setup({**SET, "boundaries": {**SET["boundaries"], "per1": turn(pair="per2", angle=24)}})
        check(False, "周期面的转角写错了，没有拒绝")
    except SimError as e:
        check("还差" in str(e), "周期面的转角写错时：说明了差多少")


def shapes():
    """离心叶轮：说明里的例子、机匣线在进口弯得急的、出口流道要延长的，每组面都要认得出来，叶轮外面不转的轮毂、机匣要单独分开。绕得太多的要说明原因。"""
    guide = (HERE.parent / "guides" / "geometry.md").read_text(encoding="utf-8")
    text = next(x for x in re.findall(r"```python\n(.*?)```", guide, re.S) if "blade_angles(" in x)
    lines = """hub = [(-60, 15), (0, 15), (8, 16), (16, 19), (24, 26), (31, 37), (36, 51), (39, 66), (41, 80), (41, 88), (41, 160)]
shroud = [(-60, 40), (0, 40), (3, 42), (7, 47), (12, 54), (17, 63), (22, 73), (26, 84), (29, 92), (29, 160)]
"""
    row = """sections = blade_angles(hub, shroud, le=((24, 26), (0, 40)), te=((41, 100), (29, 100)), beta={0: %s, 1: %s}, thickness=3)
fluid("water", blade_row(hub, shroud, sections, blades=6, tip=0.5%s))
"""
    flat = ("[-52, -55, -56]", "[-60, -62, -62]")
    short = """hub = [(-60, 14), (0, 14), (18, 22), (30, 48), (30, 100)]
shroud = [(-60, 40), (0, 40), (10, 56), (15, 86), (18, 100)]
"""
    for name, code in (("说明里的例子", text if "unit(" in text else 'unit("mm")\n' + text), ("进口弯得急的机匣", 'unit("mm")\n' + lines + row % (*flat, "")), ("收口的流道，延长出口", 'unit("mm")\n' + short + (row % ("[-36, -46, -60]", "[-54, -54, -62]", ", extend=(0.5, 0.8)")).replace("(24, 26)", "(0, 14)").replace("(41, 100)", "(30, 95)").replace("(29, 100)", "(17, 95)"))):
        g = Case(TOP / "叶轮").geometry(code)
        got = {x["name"] for x in g["faces"]} if isinstance(g["faces"][0], dict) else set(g["faces"])
        want = {"inlet", "outlet", "hub", "shroud", "blade", "per1", "per2", "hub_out", "shroud_out"}
        check(got == want, f"离心叶轮（{name}）：九组面都认出来了" + ("" if got == want else f"，得到的是 {sorted(got)}"))
    try:
        Case(TOP / "叶轮").geometry('unit("mm")\n' + lines + row % ("[-75, -75, -75]", "[-78, -78, -78]", ""))
        check(False, "绕得太多的叶片没有拒绝")
    except SimError as e:
        check("绕得太多" in str(e), "绕得太多的叶片：说明了原因")


def impeller():
    """机匣不动、有叶尖间隙的离心叶轮，用平台自带的工具划：间隙要划通；转起来以后，周期面和机匣上不能多出假的流量。"""
    c = Case(TOP / "开式叶轮")
    c.geometry("""unit("mm")
hub = [(-50, 14), (0, 14), (10, 17), (20, 25), (29, 40), (34, 60), (36, 80), (36, 135)]
shroud = [(-50, 36), (0, 36), (6, 41), (12, 51), (18, 64), (22, 78), (24, 90), (24, 135)]
sections = blade_angles(hub, shroud, le=((2, 14.2), (1, 36.5)), te=((36, 90), (24, 90)), beta={0: [-34, -40, -46], 1: [-56, -59, -61]}, thickness=3)
fluid("water", blade_row(hub, shroud, sections, blades=7, tip=0.6))
""")
    c.setup({"physics": "flow", "bodies": {"water": {"material": "water"}}, "boundaries": {"inlet": {"type": "inlet", "flow": 0.0015}, "outlet": {"type": "outlet"}},
             "rotating": [{"axis": [0, 0, 1], "center": [0, 0, 0], "rpm": 1450, "walls": ["hub", "blade"]}], "mesh": {"mesher": "snappy", "quality": "coarse"}})
    t, m = time.time(), c.mesh()
    q = m["quality"]["water"]
    check(q["usable"] and "堵住" not in str(q.get("amiss")), f"开式叶轮：叶尖间隙划通了，{m['cells']} 个单元，{time.time() - t:.0f} 秒，最大不正交 {q['max_non_ortho']:.0f}°")
    M = read_mesh(c.dir / "计算" / "constant" / "polyMesh")
    turn = {}
    for n, p in M["patches"].items():
        o = M["off"][p["start"]:p["start"] + p["n"] + 1]
        C, S = _area(M["points"], o - o[0], M["lab"][o[0]:o[-1]])
        turn[n] = float((np.cross([0, 0, 1], C) * S).sum())
    a = abs(turn["per1"])
    both = {"两侧周期面": (turn["per1"] + turn["per2"]) / a, "机匣": turn["shroud"] / a, "叶轮外面固定的轮毂和机匣": (abs(turn["hub_out"]) + abs(turn["shroud_out"])) / a}
    check(max(map(abs, both.values())) < 3e-4, "开式叶轮：跟着转时多出来的流量，" + "，".join(f"{k} {v:+.4%}" for k, v in both.items()))
    write(c.dir, c.info, c.spec())
    still = re.search(r"nonRotatingPatches\s*\(([^)]*)\)", (c.dir / "计算" / "constant" / "MRFProperties").read_text(encoding="utf-8"))[1].split()
    check({"shroud", "hub_out", "shroud_out"} <= set(still) and not {"hub", "blade"} & set(still), f"开式叶轮：不转的边界是 {'、'.join(still)}")


def programs():
    found = {x["key"]: x for x in find.scan(True)}
    for k in NAME:
        x = found[k]
        check(x["found"] and x["usable"], f"扫描到 {x['name']}，能用")
    o = choose.options(case("选工具"))
    check(o["pick"]["tool"] == "turbogrid", "叶片通道推荐用 TurboGrid")
    check(all(t["ok"] and t["kinds"]["structured"]["ok"] and not t["kinds"]["unstructured"]["ok"] for t in o["tools"] if t["key"] in NAME), "弹窗里两款都能选，只能选结构化")


def windows(key, show):
    """正常划、没有许可证、中途停止；有窗口时再试关掉窗口。"""
    config.save_settings(mesher_window=show)
    n = NAME[key]
    r = trial.run(lambda t: None, key)
    for i in r["items"]:
        check(i["ok"], f"{n} 试一下：{i['text']}（{i['seconds']} 秒）")

    def fails(env, words, what):
        os.environ.update(env)
        try:
            case(f"{n} {what}", key).mesh()
            check(False, f"{n} {what}：应该报错")
        except SimError as e:
            check(all(w in str(e) for w in words), f"{n} {what}：{str(e).splitlines()[0]}")
        finally:
            for k in env:
                os.environ.pop(k)
    fails({"EMU_LICENSE": "fail"}, ("许可证",), "没有许可证")
    if show:
        fails({"EMU_CLOSE": "topology" if key == "turbogrid" else "b2b"}, ("关掉",), "窗口被关掉")
        os.environ["EMU_BAD"] = "mesh" if key == "turbogrid" else "3d"
        try:
            c, told = case(f"{n} 窗口出错", key), []
            m = c.mesh(told.append)
            S = trace.load(c.dir)
            back = [s for s in S if s["state"] == "fail"]
            check(m["quality"]["air"]["usable"] and len(back) == 1 and "改在后台" in back[0]["note"] and any("改在后台" in x for x in told), f"{n} 开着窗口时出错，改在后台从头做完：{' → '.join(s['title'] + ('（没有做成）' if s in back else '') for s in S)}")
        finally:
            os.environ.pop("EMU_BAD")
    if key == "turbogrid":
        os.environ["EMU_WAIT"] = "300"
        c, job, t = case(f"{n} 停止", key), runtime.Job(), time.time()
        threading.Timer(4, job.stop).start()
        try:
            c.mesh(None, job)
            check(False, "停止以后不应该继续")
        except runtime.Stopped:
            check(time.time() - t < 30, f"{n} 启动以后点停止：{time.time() - t:.0f} 秒停下")
        finally:
            os.environ.pop("EMU_WAIT")


def solve(key):
    """划网格、求解。流量守恒；流体转动量的变化等于壁面受的扭矩（角动量守恒），和用哪种网格无关。"""
    n, t = NAME.get(key, "snappyHexMesh"), time.time()
    c = case(f"{n} 求解", key, run={"iterations": 500 if key else 400})
    m = c.mesh()
    a = time.time()
    S = trace.load(c.dir)
    check(all(s["state"] in ("done", "skip") for s in S) and all(s["file"] for s in S if s["state"] == "done" and s["key"] not in ("tg-start", "ag-start")) and not (c.dir / "网格" / "过程.log").exists(), f"{n}：{len(S)} 步都有画面")
    c.solve()
    r = Result(c.dir)
    rho = r.spec["_mat"]["air"]["rho"]
    qi, qo = r.flow("inlet"), r.flow("outlet")
    check(abs(qi + qo) < 5e-3 * qi, f"{n}：进口 {qi:.5f} kg/s，出口 {qo:.5f} kg/s")

    def spin(face):
        u, v, w = (r.on(f"U.{k}", face) for k in "xyz")
        x, k = u["x"] * r.scale, np.abs(u["normal"][:, 2])
        return float((rho * (x[:, 0] * v["value"] - x[:, 1] * u["value"]) * np.abs(w["value"]) * k * u["area"]).sum())
    walls = [x for x in ("hub", "blade", "shroud")]
    M, L = r.force(walls)["moment"][2], spin("outlet") - spin("inlet")
    check(abs(M + L) < 0.06 * abs(L), f"{n}：壁面受的扭矩 {M * 1000:.4g} mN·m，流体转动量的变化 {L * 1000:.4g} mN·m，差 {(-M / L - 1) * 100:+.1f}%（{m['cells']} 个单元，划 {a - t:.0f} 秒，算 {time.time() - a:.0f} 秒）")
    z, q, N = r.spec["rotating"][0], {k["label"]: k["value"] for k in summary(r)["key"]}, round(360 / abs(r.spec["boundaries"]["per1"]["angle"]))
    P = N * z["rpm"] * np.pi / 30 * (L + r.force(["shroud"])["moment"][2])      # 流体转动量的变化，一部分来自不转的机匣
    check(abs(q["轴功率"] - P) < 0.05 * abs(P) and ("效率" not in q or 0 < q["效率"] < 100), f"{n}：结果摘要里整圈 {N} 份的轴功率 {q['轴功率']:.4g} W，按流体的转动量算是 {P:.4g} W" + (f"，效率 {q['效率']:.0f}%" if "效率" in q else ""))
    return L


def steep(key):
    """叶片扭得厉害，网格里有非正交角 80° 以上的单元：也要算得稳，不能一直晃。"""
    n, t, E = NAME[key], time.time(), HERE.parent / "examples" / "fan"
    c = Case(TOP / f"{n} 很歪的网格")
    c.geometry((E / "geometry.py").read_text(encoding="utf-8"), {"turn": -4})
    c.setup({**yaml.safe_load((E / "case.yaml").read_text(encoding="utf-8")), "mesh": {"quality": "coarse", "mesher": key}})
    q, r = c.mesh()["quality"]["air"], c.solve()
    v = np.array([x[1] for x in read_json(c.dir / "计算" / "history.json")["monitors"]["wallForce.Mz"]])[-60:]
    check(q["max_non_ortho"] > 80 and r["converged"] and np.ptp(v) < 0.01 * abs(v.mean()), f"{n}：最大不正交 {q['max_non_ortho']:.0f}° 的网格，{r['steps']} 步算稳，叶片扭矩 {v.mean() * 1000:.4g} mN·m，最后 60 步只变 {np.ptp(v) / abs(v.mean()):.2%}（{time.time() - t:.0f} 秒）")
    return float(v.mean())


if __name__ == "__main__":
    old = config.settings().get("mesher_window")
    try:
        files()
        shapes()
        impeller()
        os.environ["SIM_FIND_ROOTS"] = os.pathsep.join({str(fake(k).parent) for k in NAME})
        programs()
        for k in NAME:
            windows(k, WINDOW)
        config.save_settings(mesher_window=False)
        L = {k: solve(k) for k in (None, *NAME)}
        a, b, d = L.values()
        check(max(a, b, d, key=abs) / min(a, b, d, key=abs) < 1.25, "三种网格算出的转动量：" + "、".join(f"{x * 1000:.4g}" for x in (a, b, d)) + " mN·m")
        a, b = (steep(k) for k in NAME)
        check(abs(a / b - 1) < 0.05, f"很歪的网格：两款软件的网格算出的扭矩差 {abs(a / b - 1):.1%}")
        if os.name == "nt" and WINDOW:                                # 放到标准位置：接着在装好的软件里跑示例时要用
            fake("turbogrid", os.environ["ProgramFiles"])
            fake("numeca", os.environ["SystemDrive"] + os.sep)
    finally:
        config.save_settings(mesher_window=old)
        shutil.rmtree(TOP, ignore_errors=True)
    print("没通过的：", len(bad), *bad, sep="\n  ")
    sys.exit(bool(bad))
