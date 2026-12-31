"""在真正的 Windows 上检查 ICEM CFD 这条路：扫描、启动、许可证报错、中途停止、两种网格、导入 OpenFOAM 求解。用的是测试替身，不是 ICEM CFD。

  软件自带的python.exe tests/icem/windows.py 另一个有tkinter和numpy的python.exe
"""
import os
import shutil
import subprocess
import sys
import tempfile
import threading
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE.parents[1])]
from sim import config
from sim.config import SimError
from sim.foam import runtime
from sim.mesh import find, trace, trial
from sim.pipeline import Case

bad = []
TOP = Path(tempfile.mkdtemp(prefix="icem 测试 "))


def check(ok, what):
    print("通过  " if ok else "没通过", what, flush=True)
    if not ok:
        bad.append(what)


def fake(folder, version):
    """用另一个 Python 建替身，它建的 .bat 就用那个 Python 来运行。"""
    r = subprocess.run([sys.argv[1], str(HERE / "emulator.py"), "fake", folder, version], capture_output=True, text=True, encoding="utf-8", env={**os.environ, "PYTHONUTF8": "1"})
    if r.returncode:
        raise SystemExit(r.stderr)
    return Path(r.stdout.strip())


def seen(key="icem"):
    t = time.time()
    x = next(x for x in find.scan(True) if x["key"] == key)
    print(f"       扫描用了 {time.time() - t:.1f} 秒：", x["found"], x["version"], x["path"] or x["why"], flush=True)
    return x


def scan():
    for k in list(os.environ):
        if k.startswith(("AWP_ROOT", "ICEMCFD_ROOT", "SIM_FIND")):
            os.environ.pop(k)
    check(not any(x["found"] for x in find.scan(True)), "没有装的时候，三款都显示没有找到")
    disk = Path(os.environ.get("SystemDrive", "C:") + "\\")
    a = fake(str(disk / "软件 备份" / "工程软件"), "v221")                    # 用户自己起名的文件夹
    x = seen()
    check(x["usable"] and Path(x["root"]) == a and x["version"] == "2022 R1", "在自己起名的文件夹里也能找到")
    b = fake(str(disk / "zz1" / "zz2" / "zz3" / "zz4" / "zz5"), "v232")     # 太深，靠注册表
    import winreg
    key = r"SOFTWARE\Microsoft\Windows\CurrentVersion\Uninstall\SimTestAnsys"
    with winreg.CreateKey(winreg.HKEY_CURRENT_USER, key) as k:
        winreg.SetValueEx(k, "DisplayName", 0, winreg.REG_SZ, "ANSYS 2023 R2 (test)")
        winreg.SetValueEx(k, "InstallLocation", 0, winreg.REG_SZ, str(b.parent))
    try:
        x = seen()
        check(Path(x["root"]) == b and len(x["all"]) == 2, "靠注册表找到藏得很深的，装了两个版本时用新的")
    finally:
        winreg.DeleteKey(winreg.HKEY_CURRENT_USER, key)
    igg = disk / "yy1" / "yy2" / "yy3" / "yy4" / "NUMECA" / "fine171" / "bin64" / "iggx86_64.exe"      # 靠开始菜单的快捷方式
    igg.parent.mkdir(parents=True)
    igg.write_bytes(b"")
    lnk = Path(os.environ["ProgramData"]) / "Microsoft" / "Windows" / "Start Menu" / "Programs" / "NUMECA software" / "IGG.lnk"      # 英文系统存快捷方式时不认中文路径，用公共的开始菜单
    lnk.parent.mkdir(parents=True, exist_ok=True)
    subprocess.run(["powershell", "-NoProfile", "-Command", f"$s=(New-Object -ComObject WScript.Shell).CreateShortcut('{lnk}'); $s.TargetPath='{igg}'; $s.Save()"], check=True)
    x = seen("numeca")
    check(x["found"] and x["usable"] and Path(x["path"]) == igg, "靠开始菜单的快捷方式找到 NUMECA")
    check(find.right("icem", str(b.parent)) and find.right("icem", str(b / "icemcfd" / "win64_amd" / "bin" / "icemcfd.bat")) and not find.right("icem", str(disk / "Windows")), "指定位置：给上层文件夹、启动程序都行，给错了能认出来")
    shutil.rmtree(lnk.parent)
    for d in ("软件 备份", "zz1", "yy1"):
        shutil.rmtree(disk / d)
    os.environ["AWP_ROOT252"] = str(fake(str(TOP / "env (x86)"), "v252"))
    x = seen()
    check(x["usable"] and x["version"] == "2025 R2", "靠环境变量 AWP_ROOT252 找到，路径里有括号、空格和中文")
    os.environ.pop("AWP_ROOT252")


def small(name, kind):
    c = Case(TOP / name)
    c.geometry(trial.SHAPE)
    c.setup({**trial.SET, "mesh": {"quality": "coarse", "size": 4, "mesher": "icem", "kind": kind}})
    return c


def route():
    std = fake(os.environ["ProgramFiles"], "v252")                      # 标准安装位置
    x = seen()
    check(Path(x["root"]) == std and x["usable"], "标准安装位置能找到")
    r = trial.run(lambda t: print("      ", t, flush=True))
    for i in r["items"]:
        check(i["ok"], f"试一下，{i['name']}：{i['text']}（{i['seconds']} 秒）")
    os.environ["EMU_LICENSE"] = "fail"
    try:
        small("许可证", "structured").mesh()
        check(False, "没有许可证时应该报错")
    except SimError as e:
        check("许可证" in str(e), "没有许可证时说清楚：" + str(e).splitlines()[0])
    finally:
        os.environ.pop("EMU_LICENSE")
    os.environ["EMU_BAD"] = "edges"
    try:
        c, told = small("窗口出错", "structured"), []
        m = c.mesh(told.append)
        back = [s for s in trace.load(c.dir) if s["state"] == "fail"]
        check(m["quality"]["air"]["usable"] and len(back) == 1 and "改在后台" in back[0]["note"], f"开着窗口时出错，改在后台从头做完：{back[0]['title'] if back else '没有留下记录'}，{m['cells']} 个单元")
    finally:
        os.environ.pop("EMU_BAD")
    os.environ["EMU_WAIT"] = "300"
    c, job, t = small("停止", "structured"), runtime.Job(), time.time()
    threading.Timer(4, job.stop).start()
    try:
        c.mesh(None, job)
        check(False, "停止以后不应该继续")
    except runtime.Stopped:
        left = subprocess.run(["powershell", "-NoProfile", "-Command", "(Get-CimInstance Win32_Process | Where-Object { $_.CommandLine -like '*emulator.py*' -and $_.Name -ne 'powershell.exe' }).Count"], capture_output=True, text=True).stdout.strip()
        check(time.time() - t < 30 and left in ("", "0"), f"启动以后点停止：{time.time() - t:.0f} 秒停下，后台没有留下它的进程（{left or 0}）")
    finally:
        os.environ.pop("EMU_WAIT")
    # 圆管层流：两种网格都导进 OpenFOAM 算，和泊肃叶公式比。这时用装在中文文件夹里的那一份
    far = fake(str(Path(os.environ.get("SystemDrive", "C:") + "\\") / "软件 备份" / "工程软件"), "v221")
    config.save_settings(meshers={"icem": str(far)})
    check(Path(seen()["root"]) == far, "指定位置以后用指定的那一份，路径里有中文和空格")
    for kind in ("structured", "unstructured"):
        c = Case(TOP / f"圆管 {kind}")
        c.geometry('unit("mm")\nfluid("w", cq.Workplane("YZ").circle(5).extrude(100))\nname("inlet","<X"); name("outlet",">X"); name("wall","rest")')
        c.setup({"physics": "flow", "bodies": {"w": {"rho": 1000, "mu": 0.001}}, "boundaries": {"inlet": {"type": "inlet", "velocity": 0.05, "profile": "developed"}, "outlet": "outlet"}, "turbulence": "laminar", "mesh": {"quality": "coarse", "mesher": "icem", "kind": kind}})
        t = time.time()
        m = c.mesh()
        a = time.time()
        c.solve()
        M = config.read_json(c.dir / "计算" / "history.json")["monitors"]
        last = lambda k: M[k][-1][1] if isinstance(M[k][-1], list) else M[k]
        d = (last("inlet.p") - last("outlet.p")) / 1.6 - 1
        check(abs(d) < 0.02, f"圆管层流，{kind}：{m['cells']} 个单元，压降和泊肃叶公式差 {d * 100:+.2f}%（划 {a - t:.0f} 秒，算 {time.time() - a:.0f} 秒）")


if __name__ == "__main__":
    config.save_settings(meshers={})
    try:
        if os.name == "nt":
            scan()
            route()
        else:
            raise SystemExit("只在 Windows 上用")
    finally:
        shutil.rmtree(TOP, ignore_errors=True)
    print("没通过的：", len(bad), *bad, sep="\n  ")
    sys.exit(bool(bad))
