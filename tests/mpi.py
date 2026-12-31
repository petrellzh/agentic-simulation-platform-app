"""Windows 的并行程序（MS-MPI）偶尔自己断开时，软件怎么处理：没开始就重来，算完了就当算完，中途断了就说清楚。

用法：python tests/mpi.py        在 Windows 上还会真的启动一次并行计算，并检查留下的求解进程关得掉
"""
from __future__ import annotations

import os
import shutil
import subprocess
import sys
import tempfile
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from sim.config import WIN, SimError  # noqa: E402
from sim.foam import runtime  # noqa: E402

LOST = ["ERROR: Failed to post close command error 1726", "ERROR: unable to tear down the job tree. exiting..."]      # MS-MPI 的原话
HEAD = ["Build  : v2512", "Exec   : simpleFoam -parallel", "Time = 1", "ExecutionTime = 1 s"]
bad = []


def check(ok, what):
    print("通过  " if ok else "没通过", what, flush=True)
    if not ok:
        bad.append(what)


def fake(d: Path, env: dict, plays, real=None):
    """假的 mpiexec：第几次运行就照 plays 里的第几份说话；plays 用完以后交给真的 mpiexec（没有就正常结束）。"""
    shutil.rmtree(d, ignore_errors=True)
    d.mkdir(parents=True)
    me = d / "mpi.py"
    me.write_text(f"""import subprocess, sys
from pathlib import Path
n = Path(r"{d / 'n'}"); k = int(n.read_text()) if n.exists() else 0; n.write_text(str(k + 1))
plays = {plays!r}
if k < len(plays):
    print("\\n".join(plays[k][0]), flush=True); sys.exit(plays[k][1])
sys.exit(subprocess.run([r"{real}", *sys.argv[1:]]).returncode if {bool(real)} else print("Exec   : ok\\nFinalising parallel run") or 0)
""", encoding="utf-8")
    exe = d / ("mpiexec.bat" if WIN else "mpiexec")
    exe.write_text('@"%FAKE_PY%" "%FAKE_ME%" %*\r\n' if WIN else '#!/bin/sh\nexec "$FAKE_PY" "$FAKE_ME" "$@"\n', encoding="utf-8", newline="")      # 批处理文件里不能写中文路径，放进环境变量
    exe.chmod(0o755)
    env.update(FAKE_PY=sys.executable, FAKE_ME=str(me), PYTHONUTF8="1")
    return d


def tried(d):
    return int((d / "n").read_text())


def talk(top: Path):
    """四种断法，不需要真的求解器。"""
    keep, mine = runtime.foam, runtime.Foam("windows", top, {**os.environ, "PATH": str(top / "bin") + os.pathsep + os.environ["PATH"]})
    runtime.foam = lambda *a, **k: mine
    try:
        for name, plays, code, times, say in (
                ("启动时断开一次，自动重来", [(LOST, 255)], 0, 2, ""),
                ("一直启动不了，试三次以后说清楚", [(LOST, 255)] * 5, 1, 3, "MS-MPI"),
                ("算完了，只是收尾时断开，当作算完", [([*HEAD, "End", "Finalising parallel run", *LOST], 255)], 0, 1, ""),
                ("中途断开，不重来，说清楚", [([*HEAD, *LOST], 255)], 1, 1, "MS-MPI"),
                ("算例自己的错误，不重来", [(["--> FOAM FATAL ERROR: ", "Unknown patch", "    From somewhere"], 1)], 1, 1, "Unknown patch")):
            d = fake(top / "bin", mine.env, plays)
            try:
                got, text = runtime.run(["simpleFoam"], top, np=2)
            except SimError as e:
                got, text = 1, str(e)
            check(got == code and tried(d) == times and say in text, f"{name}（运行了 {tried(d)} 次）" + (f"：{text[:90]}" if code else ""))
    finally:
        runtime.foam = keep


def left():
    """父进程已经不在的求解进程要关掉，父进程还在的不能动。"""
    exe = Path(os.environ["SystemRoot"]) / "System32" / "ping.exe"
    count = lambda: int(subprocess.run(["powershell", "-NoProfile", "-Command", "@(Get-CimInstance Win32_Process | Where-Object { $_.Name -eq 'ping.exe' }).Count"], capture_output=True, text=True).stdout.strip() or 0)
    n = count()
    mine = subprocess.Popen([str(exe), "-n", "90", "127.0.0.1"], stdout=subprocess.DEVNULL)
    subprocess.run(["cmd", "/c", "start", "/b", str(exe), "-n", "91", "127.0.0.1"], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    time.sleep(1)
    a = count() - n
    runtime.orphans("ping")
    time.sleep(1)
    b = count() - n
    check(a == 2 and b == 1 and mine.poll() is None, f"关掉没有人管的求解进程，别的不动（原来 {a} 个，剩 {b} 个）")
    mine.kill()


def real(top: Path):
    """真的 MS-MPI：第一次假装断开，第二次真的并行算。"""
    from sim.pipeline import Case
    fo = runtime.foam()
    d = fake(top / "real", fo.env, [(LOST, 255)], fo.which("mpiexec"))
    path = fo.env["PATH"]
    c = Case(top / "圆管")
    c.geometry('unit("mm")\nfluid("w", cq.Workplane("YZ").circle(5).extrude(60))\nname("inlet","<X"); name("outlet",">X"); name("wall","rest")')
    c.setup({"physics": "flow", "bodies": {"w": {"rho": 1000, "mu": 0.001}}, "boundaries": {"inlet": {"type": "inlet", "velocity": 0.05}, "outlet": "outlet"}, "turbulence": "laminar", "mesh": {"quality": "coarse", "mesher": "blocks"}, "run": {"iterations": 20, "cores": 2}})
    c.mesh()
    fo.env["PATH"] = str(d) + os.pathsep + path
    try:
        c.solve()
    finally:
        fo.env["PATH"] = path
    log = next((c.dir / "计算").glob("log.simpleFoam")).read_text(encoding="utf-8", errors="replace")
    check(tried(d) >= 2 and "nProcs : 2" in log and "Finalising parallel run" in log, f"真的 MS-MPI：断开一次以后重来，2 个核算完（运行了 {tried(d)} 次）")


if __name__ == "__main__":
    top = Path(tempfile.mkdtemp(prefix="mpi "))
    try:
        talk(top)
        if WIN:
            left()
            real(top)
    finally:
        shutil.rmtree(top, ignore_errors=True)
    print("全部通过" if not bad else f"{len(bad)} 个没有通过")
    sys.exit(bool(bad))
