"""组装 Mac 版并压缩成 zip。要在 Mac 上运行（用系统自带的 hdiutil、codesign、ditto），不需要开发者账号。

用法：python3.12 打包/mac.py --cache 放下载文件的文件夹 --out 输出文件夹 [--only 步骤…] [--secrets 文件]
需要：Python 3.12、Node.js、zstd。先在 web 文件夹里运行 npm ci && npm run build。
原料的地址和校验值在 原料.json 里，Python 包的版本在 requirements.txt 里；下载过的不会重复下载。
结果里自带 Python、OpenFOAM、CalculiX、Gmsh，目标电脑不需要再装任何东西。
"""
from __future__ import annotations

import os
import plistlib
import shutil
import subprocess
import sys
import tarfile
import zipfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))
import common  # noqa: E402
import overset  # noqa: E402
import signature  # noqa: E402
import verify  # noqa: E402
from common import EXE, HERE, ID, NAME, ROOT, VERSION, copy, fetch, program, run  # noqa: E402

RAW = common.RAW["mac"]
LANGS = {"en", "zh_CN", "zh_TW"}
CCX = {"calculix": {"ccx": "bin/ccx"}, "arpack": {"libarpack.2.dylib": "lib/libarpack.2.dylib"}, "libopenblas": {"libopenblas.0.dylib": "lib/libblas.3.dylib"}, "libgcc": {"libgcc_s.1.1.dylib": "lib/libgcc_s.1.1.dylib", "libquadmath.0.dylib": "lib/libquadmath.0.dylib"},
       "libgfortran5": {"libgfortran.5.dylib": "lib/libgfortran.5.dylib"}, "llvm-openmp": {"libomp.dylib": "lib/libomp.dylib"}}


def shell_app(cache: Path, app: Path):
    """Electron 外壳：改名字、图标、标识，去掉用不到的语言。"""
    tmp = app.parent / "electron"
    for q in (tmp, app):
        shutil.rmtree(q, ignore_errors=True)
    tmp.mkdir(parents=True)
    run("ditto", "-x", "-k", fetch(RAW["electron"], cache), tmp)
    shutil.move(tmp / "Electron.app", app)
    c = app / "Contents"
    (c / "MacOS" / "Electron").rename(c / "MacOS" / EXE)
    p = plistlib.loads((c / "Info.plist").read_bytes())
    p.update(CFBundleName=NAME, CFBundleDisplayName=NAME, CFBundleExecutable=EXE, CFBundleIdentifier=ID, CFBundleIconFile="icon.icns", CFBundleShortVersionString=VERSION, CFBundleVersion=VERSION,
             CFBundleDevelopmentRegion="zh_CN", LSMinimumSystemVersion="14.0", LSApplicationCategoryType="public.app-category.graphics-design", NSHumanReadableCopyright="计算由 OpenFOAM、CalculiX、Gmsh 完成", LSArchitecturePriority=["arm64"], LSRequiresNativeExecution=True)
    for k in ("CFBundleIconName", "ElectronAsarIntegrity", "NSCameraUsageDescription", "NSBluetoothAlwaysUsageDescription", "NSBluetoothPeripheralUsageDescription", "NSAudioCaptureUsageDescription"):
        p.pop(k, None)
    p["NSMicrophoneUsageDescription"] = "语音输入时用麦克风听你说话。声音只在这台电脑上转成文字，不会上传。"        # 没有这一条，一用麦克风系统就会关掉软件
    (c / "Info.plist").write_bytes(plistlib.dumps(p))
    for h in (c / "Frameworks").glob("Electron Helper*.app"):
        f = h / "Contents" / "Info.plist"
        q = plistlib.loads(f.read_bytes())
        kind = h.stem.replace("Electron Helper", "").strip(" ()")
        q.update(CFBundleExecutable=h.stem, CFBundleName=f"{NAME} Helper" + (f" ({kind})" if kind else ""), CFBundleDisplayName=f"{NAME} Helper", CFBundleIdentifier=f"{ID}.helper" + (f".{kind.lower()}" if kind else ""))
        f.write_bytes(plistlib.dumps(q))
    r = c / "Resources"
    for n in ("default_app.asar", "electron.icns", "Assets.car"):
        (r / n).unlink(missing_ok=True)
    for d in [*r.glob("*.lproj"), *(c / "Frameworks" / "Electron Framework.framework" / "Versions" / "A" / "Resources").glob("*.lproj")]:
        if d.stem not in LANGS:
            shutil.rmtree(d)
    shutil.copyfile(ROOT / "assets" / "icon.icns", r / "icon.icns")
    copy(ROOT / "desktop", r / "app")
    lic = r / "licenses" / "Electron"
    lic.mkdir(parents=True)
    for n in ("LICENSE", "LICENSES.chromium.html"):
        shutil.move(tmp / n, lic / n)
    shutil.rmtree(tmp)


def python(cache: Path, r: Path):
    """独立的 Python 和依赖。"""
    p = r / "python"
    shutil.rmtree(p, ignore_errors=True)
    with tarfile.open(fetch(RAW["python"], cache)) as t:
        t.extractall(r, filter="tar")
    lib = p / "lib" / "python3.12"
    for n in ("test", "idlelib", "tkinter", "turtledemo", "ensurepip", "lib2to3", "turtle.py"):
        q = lib / n
        shutil.rmtree(q) if q.is_dir() else q.unlink(missing_ok=True)
    for q in [*(p / "lib").glob("tcl*"), *(p / "lib").glob("tk*"), *(p / "lib").glob("itcl*"), *(p / "lib").glob("thread*"), *(p / "lib").glob("Tix*"), *(p / "lib").glob("libtcl*"), *(p / "lib").glob("libtk*"), *(lib / "lib-dynload").glob("_tkinter*"), p / "share", p / "include"]:
        shutil.rmtree(q) if q.is_dir() and not q.is_symlink() else q.unlink(missing_ok=True)
    site, tmp = lib / "site-packages", r.parent.parent.parent / "site"
    shutil.rmtree(tmp, ignore_errors=True)
    shutil.rmtree(site)
    common.wheels(cache / "wheels", HERE / "requirements-mac.txt", tmp, ["--platform", "macosx_14_0_arm64"])
    common.gmsh(cache / "wheels", p / "lib")
    for n in ("bin", "lib", "share", "include", "etc", "man"):
        shutil.rmtree(tmp / n, ignore_errors=True)
    shutil.move(tmp, site)
    for q in [d for d in site.rglob("*") if d.is_dir() and d.name in ("tests", "test", "__pycache__") and d.parent.name not in ("numpy", "_core") and "testing" not in str(d)]:
        shutil.rmtree(q, ignore_errors=True)
    ca = site / "casadi"                                              # 只用它自带的优化器。商业求解器的插件没有对应的库，留着也加载不了
    for k in ("mosek", "xpress", "ma27", "ccopt", "conopt", "knitro", "madnlp", "snopt", "matlab_ipc", "gurobi", "cplex"):
        for q in ca.glob(f"libcasadi*{k}*"):
            q.unlink()
    for q in [*ca.glob("libmatlab_ipc*"), *site.glob("numba/np/ufunc/omppool*"), *p.rglob(".DS_Store")]:
        q.unlink()
    for q in ca.glob("*.dylib"):                                      # 带版本号和不带版本号的是同一个文件
        for o in ca.glob(q.name[:-6] + ".*.dylib"):
            if not o.is_symlink() and not q.is_symlink() and o.read_bytes() == q.read_bytes():
                q.unlink()
                q.symlink_to(o.name)
                break
    for q in (p / "bin").iterdir():                                   # 只留解释器
        if not q.name.startswith("python3"):
            q.unlink()
        elif "config" in q.name:
            q.unlink()


def solvers(cache: Path, r: Path):
    d = r / "solvers"
    shutil.rmtree(d, ignore_errors=True)
    tmp = r.parent.parent.parent / "foam"
    shutil.rmtree(tmp, ignore_errors=True)
    tmp.mkdir()
    with zipfile.ZipFile(fetch(RAW["openfoam"], cache)) as z:
        dmg = z.extract(next(n for n in z.namelist() if n.endswith(".dmg")), tmp)
    vol, foam = tmp / "vol", d / "OpenFOAM-v2512"
    vol.mkdir()
    run("hdiutil", "attach", "-quiet", "-nobrowse", "-readonly", "-mountpoint", vol, dmg)
    try:
        for n in ("platforms", "etc", "tutorials", "META-INFO", "env/lib", "env/etc", "env/share/openmpi", "env/share/pmix", "env/share/prte", "env/share/hwloc", "env/conda-meta"):
            copy(vol / n, foam / n)
        (foam / "env" / "bin").mkdir()
        for n in ("COPYING", "README.md", *(f"env/bin/{x}" for x in ("mpirun", "prterun", "prted", "prte", "prte_info", "ompi_info"))):
            shutil.copy2(vol / n, foam / n, follow_symlinks=False)
    finally:
        run("hdiutil", "detach", "-quiet", "-force", vol)
    shutil.rmtree(tmp)
    with tarfile.open(HERE / "cfmesh-mac-arm64.tar.xz") as t:         # 这份 OpenFOAM 没有带 cfMesh，用 cfmesh_mac.sh 编译好的补上
        t.extractall(next((foam / "platforms").glob("darwin64*")), filter="data")
    trim(foam)
    common.tutorials(foam)
    common.voice(cache, d / "voice")
    for q in RAW["ccx"]:
        common.conda(q, cache, d / "ccx", r / "licenses", CCX)
    (d / "ccx" / "lib" / "liblapack.3.dylib").symlink_to("libblas.3.dylib")      # 两个名字，同一个库
    for q in d.rglob("*"):                                            # 有的文件在映像里是只读的，用户删软件时会多问一次
        if not q.is_symlink():
            q.chmod(q.stat().st_mode | 0o200)
    lib = next((foam / "platforms").glob("darwin64*")) / "lib" / "liboverset.dylib"
    overset.fix(lib)                                                  # 改正重叠网格库里的越界写入，内容变了要重新签名
    run("codesign", "--force", "--sign", "-", lib)


def trim(foam: Path):
    """env 里是整套 conda 环境，只留下求解器用得到的库。"""
    env, main = foam / "env", next((foam / "platforms").glob("darwin64*"))
    todo = [f for d in (main, env / "bin", *(env / "lib" / n for n in ("openmpi", "pmix", "prte", "hwloc"))) if d.exists() for f in d.rglob("*") if f.is_file()]
    need = set()
    while todo:
        f = todo.pop().resolve()
        if f in need:
            continue
        need.add(f)
        b = f.read_bytes()
        for cpu, base, size in signature.slices(b):
            if cpu != signature.ARM64:
                continue
            q = signature.inspect(b, base, size, False)
            for dep, _ in q["deps"]:
                if dep.startswith(verify.SYSTEM):
                    continue
                where = [x.replace("@loader_path", str(f.parent)).replace("@executable_path", str(main / "bin")) for x in ([dep.replace("@rpath", y) for y in (*q["rpaths"], str(env / "lib"), str(main / "lib"))] if dep.startswith("@rpath") else [dep])]
                got = next((x for x in where if os.path.exists(x)), None)
                if got:
                    todo.append(Path(got))
    for f in sorted((env / "lib").rglob("*"), reverse=True):
        if f.is_dir() and not f.is_symlink():
            if not any(f.iterdir()):
                f.rmdir()
        elif (f.resolve() not in need and f.parent.name not in ("openmpi", "pmix")) or f.suffix in (".a", ".la", ".pc", ".cmake", ".mod"):
            f.unlink()
    for f in main.rglob("*.o"):
        f.unlink()


def licenses(r: Path):
    copy(ROOT / "licenses", r / "licenses")
    for n in ("cfmesh_mac.sh", "overset.py"):                         # 编译和改动 GPL 程序用的脚本，说明.md 里提到
        shutil.copy2(HERE / n, r / "licenses" / n)


def compiled(r: Path):
    """预先编译成字节码：应用包里不能写文件（会破坏签名），不预编译的话每次启动都要重新编译几千个文件。"""
    run(sys.executable, "-m", "compileall", "-q", "-f", "-j", "0", "--invalidation-mode", "unchecked-hash", "-s", r, "-p", "", r / "python" / "lib" / "python3.12", r / "sim" / "sim", r / "sim" / "server", stdout=subprocess.DEVNULL)


def sign(app: Path):
    """没有开发者账号，用临时签名：苹果芯片的 Mac 不运行没有签名的程序。求解器和 Python 库自带有效签名（改过的 liboverset 已经重新签过），只登记，不改动。"""
    run("xattr", "-cr", app)
    run("codesign", "--force", "--deep", "--sign", "-", app)
    run("codesign", "--verify", "--deep", "--strict", app)


def pack(app: Path, out: Path):
    f = out / f"{NAME.replace(' ', '-')}-{VERSION}-mac-arm64.zip"
    f.unlink(missing_ok=True)
    run("ditto", "-c", "-k", "--norsrc", "--noextattr", "--noqtn", "--keepParent", app, f)
    size = sum(q.stat().st_size for q in app.rglob("*") if q.is_file() and not q.is_symlink())
    print(f"{f}\n{f.stat().st_size / 1e6:.0f} MB，解压后 {size / 1e6:.0f} MB")


def steps(cache: Path, out: Path, words: list) -> dict:
    app = out / f"{NAME}.app"
    r = app / "Contents" / "Resources"

    def check():
        if not verify.main(app, words):
            raise SystemExit("检查没有通过")
    return {"shell": lambda: shell_app(cache, app), "program": lambda: program(r), "python": lambda: python(cache, r), "solvers": lambda: solvers(cache, r), "licenses": lambda: licenses(r), "compiled": lambda: compiled(r),
            "sign": lambda: sign(app), "check": check, "zip": lambda: pack(app, out)}


if __name__ == "__main__":
    common.go("组装 Mac 版并压缩成 zip。", steps)
