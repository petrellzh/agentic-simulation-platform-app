"""启动和看住商业划网格软件的那一段（sim/mesh/outside.py）：各种出错的情况都走一遍。用一个很小的假程序，十几秒做完。

  软件自带的python tests/outside.py
"""
import os
import shutil
import sys
import tempfile
import threading
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE.parent)]
from sim.config import SimError                                       # noqa: E402
from sim.foam import runtime                                          # noqa: E402
from sim.mesh import outside, trace                                   # noqa: E402

# 假程序：照“开着窗口时做什么 | 在后台做什么”一条条做。写一行进度，或者 !动作
PROGRAM = '''import os, signal, subprocess, sys, time
show = os.environ["SIM_WINDOW"] == "1"
for x in sys.argv[1].split("|")[0 if show else -1].split(";"):
    x = x.strip()
    if x.startswith("!sleep"):
        time.sleep(float(x.split()[1]))
    elif x.startswith("!say"):
        print(x[5:], flush=True)
    elif x.startswith("!exit"):
        os._exit(int(x.split()[1]))
    elif x == "!crash":
        os._exit(-1073741819) if os.name == "nt" else os.kill(os.getpid(), signal.SIGSEGV)
    elif x.startswith("!file"):
        open(x.split()[1], "w").close()
    elif x == "!leave":                                               # 启动程序先退出，真正的软件接着做
        subprocess.Popen([sys.executable, sys.argv[0], "!sleep 1;AT start;PID x;AT geometry;!sleep 1;AT mesh;DONE"], stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        os._exit(0)
    elif x:
        with open("progress.txt", "a") as f:
            f.write(x.replace("PID x", f"PID {os.getpid()}") + "\\n")
'''
STEPS, bad = {"start": "启动", "geometry": "读入几何", "mesh": "生成网格"}, []
GOOD = "AT start; PID x; AT geometry; AT mesh; DONE"
TOP = Path(tempfile.mkdtemp(prefix="划网格 测试 "))
outside.window, outside.STAY, outside.SLOW, outside.GRACE, outside.WAIT, outside.QUIET = (lambda: True), 1.5, 1.5, 2, 1, 3


def check(ok, what):
    print("通过  " if ok else "没通过", what, flush=True)
    if not ok:
        bad.append(what)


def go(what, plan, stop=None):
    """返回 (报错或者空, 说过的话, 时间轴上的步骤, 用了多久, 工作文件夹)。"""
    case = TOP / what
    work = case / "网格" / "x"
    work.mkdir(parents=True)
    (work / "program.py").write_text(PROGRAM, encoding="utf-8")
    said, job, t = [], runtime.Job(), time.time()
    rec = trace.Recorder(case, {}, said.append)
    rec.start("air", "x", ["icem-start", "icem-geometry", "icem-hexa"])
    see = outside.Show(rec, "air", "某软件", STEPS, {"start": ("icem-start", None, {}), "geometry": ("icem-geometry", None, {}), "mesh": ("icem-hexa", None, {})}, work, ("开窗口", "后台"), ())
    if stop:
        threading.Timer(stop, job.stop).start()
    try:
        outside.run({"name": "某软件", "version": "1"}, lambda show: [sys.executable, "program.py", plan], work, str(work), dict(os.environ), rec, job, "air", STEPS, see)
        see.end()
        err = ""
    except (SimError, runtime.Stopped) as e:
        err = str(e) or type(e).__name__
        rec.fail(err)
    rec.close()
    return err, said, trace.load(case), time.time() - t, work


def again(what, plan, note=""):
    """开着窗口没有做成，应该改在后台做完。"""
    err, said, S, t, work = go(what, plan)
    back = [s for s in S if s["state"] == "fail"]
    ok = not err and any("改在后台" in x for x in said) and S[-1]["state"] == "done" and S[-1]["run"] == 2 and len(back) == 1 and note in back[0]["note"]
    check(ok and (work / "window-progress.txt").is_file() and not (work / "half.msh").exists(), f"{what}：改在后台从头做完（{t:.0f} 秒）" + ("" if ok else f" {err} {said} {[(s['title'], s['state']) for s in S]}"))


def fails(what, plan, *words, once=True, **k):
    """应该停下来说清楚，不再做一遍。"""
    err, said, S, t, _ = go(what, plan, **k)
    check(bool(err) and all(w in err for w in words) and once != any("改在后台" in x and "就把" not in x for x in said), f"{what}：{(err or '没有报错').splitlines()[0]}（{t:.0f} 秒）")


def main():
    err, said, S, t, _ = go("正常", GOOD)
    check(not err and [s["state"] for s in S] == ["done"] * 3 and len({s["run"] for s in S}) == 1, f"正常做完，{len(S)} 步")
    err, said, S, t, _ = go("打不开窗口", "!say cannot open display; !exit 1 | " + GOOD)
    check(not err and any("没有打开成功" in x for x in said) and [s["state"] for s in S] == ["done"] * 3, "窗口没有打开：改在后台做完，时间轴上只有一遍")
    for what, plan in (("窗口开着，脚本一直没有开始做", "!say license checked out; !sleep 60"), ("启动程序打印了一句就退出，软件没有露面", "!say starting; !exit 0"), ("脚本没有开始做，用户把窗口关掉", "!sleep 1.5; !exit 0")):
        err, said, S, t, _ = go(what, f"{plan} | {GOOD}")
        ok = not err and any("改在后台做" in x and "就把" not in x for x in said) and [s["state"] for s in S] == ["done"] * 3
        check(ok, f"{what}：改在后台做完（{t:.0f} 秒）" + ("" if ok else f" {err} {said} {[(s['title'], s['state']) for s in S]}"))
    fails("窗口里停在许可证的报错上", f"!say ERROR: no license available; !sleep 60 | {GOOD}", "许可证")
    again("报告有一步没做成", f"AT start; PID x; AT geometry; !file half.msh; FAILED geometry bad argument; !exit 0 | {GOOD}", "bad argument")
    again("没做成以后停在那里不退出", f"AT start; PID x; AT mesh; FAILED mesh stuck; !sleep 60 | {GOOD}", "stuck")
    again("崩溃", f"AT start; PID x; AT mesh; !crash | {GOOD}")
    again("退出前打印了错误", f"AT start; PID x; AT mesh; !say Fatal error: no OpenGL; !exit 0 | {GOOD}", "OpenGL")
    again("卡住以后用户把窗口关掉", f"AT start; PID x; AT mesh; !sleep 3; !exit 0 | {GOOD}")
    fails("用户关掉窗口", f"AT start; PID x; AT mesh; !exit 0 | {GOOD}", "被关掉", "生成网格")
    fails("没有许可证", f"!say LICENSE MANAGER ERROR: could not check out a license; !exit 1 | {GOOD}", "许可证")
    fails("划到一半才发现没有许可证", f"AT start; PID x; AT mesh; !say License call failed for feature MESH; FAILED mesh x; !exit 0 | {GOOD}", "许可证")
    again("日志里顺便提到许可证", f"!say license checked out; AT start; PID x; AT mesh; FAILED mesh bad edge; !exit 0 | {GOOD}", "bad edge")
    fails("两遍都没做成", "AT start; PID x; AT mesh; FAILED mesh first; !exit 0 | AT start; PID x; AT mesh; FAILED mesh second; !exit 0", "second", "生成网格", once=False)
    fails("点了停止", f"AT start; PID x; AT mesh; !sleep 60 | {GOOD}", stop=1)
    err, said, S, t, _ = go("启动程序什么都没做", f"!exit 0 | {GOOD}")
    check(not err and any("没有打开成功" in x for x in said), f"启动程序不声不响地退出，软件没有露面：改在后台做完（{t:.0f} 秒）")
    err, said, S, t, _ = go("做完以后不退出", GOOD + "; !sleep 60")
    check(not err and t < 20, f"做完以后没有自己退出：替它关掉（{t:.0f} 秒）")
    err, said, S, t, _ = go("启动程序先退出", "!leave")
    check(not err and [s["state"] for s in S] == ["done"] * 3 and len({s["run"] for s in S}) == 1, f"启动程序先退出，软件接着做：等到它做完（{t:.0f} 秒）")


if __name__ == "__main__":
    try:
        main()
    finally:
        shutil.rmtree(TOP, ignore_errors=True)
    print("没通过的：", len(bad), *bad, sep="\n  ")
    sys.exit(bool(bad))
