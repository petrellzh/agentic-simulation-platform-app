"""组装 Windows 版并做成安装程序。在 Linux、Mac、Windows 上都能运行，不需要管理员权限。

用法：python 打包/win.py --cache 放下载文件的文件夹 --out 输出文件夹 [--only 步骤…] [--secrets 文件]
需要：Python 3.12、Node.js、7z、makensis（NSIS 3）、zstd。先在 web 文件夹里运行 npm ci && npm run build。
原料的地址和校验值在 原料.json 里，Python 包的版本在 requirements.txt 里；下载过的不会重复下载。
"""
from __future__ import annotations

import hashlib
import shutil
import subprocess
import sys
import tarfile
import zipfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))
import common  # noqa: E402
import verify_win  # noqa: E402
from common import EXE, HERE, ID, NAME, ROOT, VERSION, copy, fetch, program, run  # noqa: E402

RAW = common.RAW["win"]
SETUP = f"{NAME.replace(' ', '-')}-{VERSION}-win-x64-setup.exe"
DLLS = {"calculix": ["ccx.exe"], "arpack": ["libarpack.dll"], "libblas": ["libblas.dll"], "liblapack": ["liblapack.dll"], "libopenblas": ["openblas.dll"], "libgcc": ["libgcc_s_seh-1.dll", "libquadmath-0.dll"], "libgfortran5": ["libgfortran-5.dll"],
        "libgomp": ["libgomp-1.dll"], "libwinpthread": ["libwinpthread-1.dll"], "msmpi": ["mpiexec.exe", "smpd.exe", "msmpi.dll"], "vc14_runtime": ["msvcp140.dll", "vcruntime140.dll", "vcruntime140_1.dll"],
        "mesa-llvmpipe": ["opengl32.dll", "libgallium_wgl.dll"], "spirv-tools": ["SPIRV-Tools.dll"], "zstd": ["zstd.dll"], "libzlib": ["zlib.dll"]}
SEVEN = next((x for x in ("7zz", "7z", "7za") if shutil.which(x)), "7z")


def conda(q, cache, to, lic):
    common.conda(q, cache, to, lic, {k: {n: n for n in v} for k, v in DLLS.items()})


def shell_app(cache: Path, app: Path):
    """Electron 外壳：改名字、图标、版本信息，去掉用不到的语言。"""
    shutil.rmtree(app, ignore_errors=True)
    app.mkdir(parents=True)
    with zipfile.ZipFile(fetch(RAW["electron"], cache)) as z:
        z.extractall(app)
    lic = app / "resources" / "licenses" / "Electron"
    lic.mkdir(parents=True)
    for n in ("LICENSE", "LICENSES.chromium.html"):
        shutil.move(app / n, lic / n)
    for q in (app / "resources" / "default_app.asar", app / "version"):
        q.unlink(missing_ok=True)
    for q in (app / "locales").iterdir():
        if q.stem not in ("en-US", "zh-CN", "zh-TW"):
            q.unlink()
    node = app.parent / "node"
    if not (node / "node_modules" / "resedit").exists():
        run("npm", "install", "--silent", "--no-audit", "--no-fund", "--prefix", node, "resedit@3.1.1", shell=False)
    shutil.copyfile(HERE / "exe.mjs", node / "exe.mjs")               # 放在 node_modules 旁边才找得到依赖
    run("node", node / "exe.mjs", app / "electron.exe", app / f"{EXE}.exe", ROOT / "assets" / "icon.ico", NAME, VERSION, ID)
    (app / "electron.exe").unlink()
    copy(ROOT / "desktop", app / "resources" / "app")


def python(cache: Path, r: Path):
    """独立的 Python 和依赖。"""
    p = r / "python"
    shutil.rmtree(p, ignore_errors=True)
    with tarfile.open(fetch(RAW["python"], cache)) as t:
        t.extractall(r, filter="data")
    for n in ("tcl", "include", "libs", "Scripts", "Lib/test", "Lib/idlelib", "Lib/tkinter", "Lib/turtledemo", "Lib/ensurepip", "Lib/lib2to3", "Lib/site-packages"):
        shutil.rmtree(p / n, ignore_errors=True)
    for q in [p / "Lib" / "turtle.py", *(p / "DLLs").glob("t*8*.dll"), p / "DLLs" / "_tkinter.pyd", *(p / "DLLs").glob("_test*.pyd")]:
        q.unlink(missing_ok=True)
    wheels, site = cache / "wheels", p / "Lib" / "site-packages"
    common.wheels(wheels, ROOT / "requirements.txt", site, ["--platform", "win_amd64"])
    common.gmsh(wheels, p)
    for n in ("bin", "lib", "share", "include", "etc", "man", "Scripts", "tests"):
        shutil.rmtree(site / n, ignore_errors=True)
    for q in [d for d in site.rglob("*") if d.is_dir() and d.name in ("tests", "test", "__pycache__") and d.parent.name not in ("numpy", "_core") and "testing" not in str(d)]:
        shutil.rmtree(q, ignore_errors=True)
    ca = site / "casadi"                                              # 只用它自带的优化器。开发文件和商业求解器的插件用不上
    for n in ("include", "cmake", "pkgconfig"):
        shutil.rmtree(ca / n, ignore_errors=True)
    for q in ca.iterdir():
        if q.suffix in (".lib", ".a", ".la", ".exe") or any(k in q.name for k in ("mosek", "xpress", "ma27", "ccopt", "conopt", "knitro", "madnlp", "snopt", "matlab_ipc", "gurobi", "cplex", "worhp")):
            q.unlink()
    for q in [*site.glob("numba/np/ufunc/omppool*"), *site.glob("numba/np/ufunc/tbbpool*"), *site.glob("nlopt/nloptjni*")]:
        q.unlink()
    for q in [RAW["vcruntime"], *RAW["mesa"]]:                        # 全新的 Windows 没有 VC++ 运行库；虚拟机、远程桌面没有合格的显卡驱动，出图用软件渲染
        conda(q, cache, p, r / "licenses")


def solvers(cache: Path, r: Path):
    d, lic = r / "solvers", r / "licenses"
    shutil.rmtree(d, ignore_errors=True)
    tmp = r.parent.parent / "foam"
    shutil.rmtree(tmp, ignore_errors=True)
    where = "msys64/home/ofuser/OpenFOAM/OpenFOAM-v2512"
    run(SEVEN, "x", "-y", "-bd", f"-o{tmp}", fetch(RAW["openfoam"], cache), "msys64.7z", stdout=subprocess.DEVNULL)
    run(SEVEN, "x", "-y", "-bd", f"-o{tmp}", tmp / "msys64.7z", *(f"{where}/{n}" for n in ("COPYING", "META-INFO", "README.md", "etc", "platforms", "tutorials")), stdout=subprocess.DEVNULL)
    foam = d / "OpenFOAM-v2512"
    d.mkdir(parents=True)
    shutil.move(tmp / where, foam)
    shutil.rmtree(tmp)
    common.tutorials(foam)
    common.voice(cache, d / "voice")
    for q in RAW["ccx"]:
        conda(q, cache, d / "ccx" / "bin", lic)
    for q in RAW["msmpi"]:
        conda(q, cache, d / "msmpi", lic)
    shutil.copy2(r / "python" / "vcruntime140.dll", d / "ccx" / "bin" / "vcruntime140.dll")
    shutil.copy2(d / "msmpi" / "msmpi.dll", next((foam / "platforms").glob("win64*")) / "bin" / "msmpi.dll")      # 单核运行也要用到


def licenses(r: Path):
    copy(ROOT / "licenses", r / "licenses")


def compiled(r: Path):
    """预先编译成字节码，第一次打开就不用等几千个文件编译。"""
    dirs = [r / "python" / "Lib", r / "sim" / "sim", r / "sim" / "server"]
    run(sys.executable, "-m", "compileall", "-q", "-f", "-j", "0", "--invalidation-mode", "unchecked-hash", "-s", r, "-p", "", *dirs, stdout=subprocess.DEVNULL)
    base = len(str(r.parent)) + 1
    for d in dirs:
        for q in d.rglob("*.pyc"):
            if len(str(q)) - base > 175:
                q.unlink()


def installer(cache: Path, app: Path, out: Path):
    """先压成 7z，再套上安装界面。"""
    files = [f for f in app.rglob("*") if f.is_file()]
    size = sum(f.stat().st_size for f in files)
    pack, plug = out / "app.7z", out / "nsis7z"
    pack.unlink(missing_ok=True)
    run(SEVEN, "a", "-t7z", "-mx=7", "-md=64m", "-ms=on", "-bd", pack, ".", cwd=app, stdout=subprocess.DEVNULL)
    shutil.rmtree(plug, ignore_errors=True)
    run(SEVEN, "x", "-y", "-bd", f"-o{plug}", fetch(RAW["nsis7z"], cache), stdout=subprocess.DEVNULL)
    dll = next(q for q in plug.rglob("nsis7z.dll") if "x86-unicode" in str(q))
    names = out / "files.nsh"
    names.write_text("".join(f'  RMDir /r "$INSTDIR\\{q.name}"\n' if q.is_dir() else f'  Delete "$INSTDIR\\{q.name}"\n' for q in sorted(app.iterdir())), encoding="utf-8")
    d = {"LIST": names, "NAME": NAME, "EXE": EXE, "ID": ID, "VERSION": VERSION, "PACK": pack, "ICON": ROOT / "assets" / "icon.ico", "PLUGIN": dll.parent, "SIZE": size // 1024, "GB": f"{size / 1e9:.1f}", "COUNT": len(files), "OUT": out / SETUP}
    run("makensis", "-V2", "-INPUTCHARSET", "UTF8", *(f"-D{k}={v}" for k, v in d.items()), HERE / "win.nsi")
    pack.unlink()
    names.unlink()
    shutil.rmtree(plug)
    f = out / SETUP
    print(f"{f}\n{f.stat().st_size / 1e6:.0f} MB，装好后 {size / 1e6:.0f} MB\nsha256 {hashlib.sha256(f.read_bytes()).hexdigest()}")


def steps(cache: Path, out: Path, words: list) -> dict:
    app = out / EXE
    r = app / "resources"

    def check():
        if not verify_win.main(app, words):
            raise SystemExit("检查没有通过")
    return {"shell": lambda: shell_app(cache, app), "program": lambda: program(r), "python": lambda: python(cache, r), "solvers": lambda: solvers(cache, r), "licenses": lambda: licenses(r), "compiled": lambda: compiled(r), "check": check,
            "installer": lambda: installer(cache, app, out)}


if __name__ == "__main__":
    common.go("组装 Windows 版并做成安装程序。", steps)
