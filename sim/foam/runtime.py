"""找到 OpenFOAM、CalculiX、Gmsh，并在各个系统上用同一种方式调用它们。

OpenFOAM 的几种来源：
  mac      平台自带的 Mac 版文件夹（从 gerlero/openfoam-app 取出的程序和库），放在任何位置都能用
  app      Mac 上另外装的 OpenFOAM-v2512.app（里面是一个只读磁盘映像，用之前要挂载）
  windows  Windows 原生版（OpenCFD 用 MinGW 编译的），平台自带，不需要 WSL 或 Docker
  linux    系统里安装的 openfoam2512，或 RUNTIME 里的一份
  docker   opencfd/openfoam-default 镜像，作为备用
"""
from __future__ import annotations

import os
import re
import shutil
import signal
import subprocess
import threading
import time
from pathlib import Path

from .. import config
from ..config import MAC, RUNTIME, WIN, SimError

IMAGE = "opencfd/openfoam-default:2512"


class Stopped(Exception):
    """用户按了停止。"""


def _run(cmd, **k):
    return subprocess.run(cmd, capture_output=True, stdin=subprocess.DEVNULL, creationflags=_NOWIN, **k)


_NOWIN = 0x08000000 if WIN else 0                                     # Windows 上不弹黑窗口


# ---------------------------------------------------------------- 找 OpenFOAM
def _candidates():
    c = os.environ.get("SIM_FOAM") or config.settings().get("foam")
    if c:
        yield Path(c) if not str(c).startswith("docker") else str(c)
    for pat in ("OpenFOAM-v*.app", "OpenFOAM*", "openfoam*"):
        yield from sorted(RUNTIME.glob(pat), reverse=True)
    if MAC:
        for d in (Path("/Applications"), Path.home() / "Applications"):
            yield from sorted(d.glob("OpenFOAM-v*.app"), reverse=True)
    elif WIN:
        for d in (Path(os.environ.get("APPDATA", "C:/")) / "Keysight-OpenCFD/OpenFOAM", Path(os.environ.get("APPDATA", "C:/")) / "ESI-OpenCFD/OpenFOAM", Path("C:/Program Files/Keysight-OpenCFD/OpenFOAM"), Path("C:/Program Files/ESI-OpenCFD/OpenFOAM")):
            yield from sorted(d.glob("v*"), reverse=True)
    else:
        for pat in ("/usr/lib/openfoam/openfoam*", "/opt/openfoam*", "/opt/OpenFOAM/OpenFOAM-v*"):
            yield from sorted(Path("/").glob(pat[1:]), reverse=True)
    if os.environ.get("WM_PROJECT_DIR"):
        yield Path(os.environ["WM_PROJECT_DIR"])


def _project_dir(p: Path):
    """从安装位置找到真正的 OpenFOAM 目录（里面有 etc/controlDict 和 platforms）。"""
    for q in (p, *p.glob("OpenFOAM-v*"), *p.glob("msys64/home/ofuser/OpenFOAM/OpenFOAM-v*"), *p.glob("home/ofuser/OpenFOAM/OpenFOAM-v*")):
        if (q / "etc" / "controlDict").exists() and (q / "platforms").exists():
            return q
    return None


class Foam:
    """一套可用的 OpenFOAM。"""

    def __init__(self, kind, root, env, prefix=(), version="", mpi=True):
        self.kind, self.root, self.env, self.prefix, self.version, self.mpi = kind, root, env, list(prefix), version, mpi
        self._lib = None

    def argv(self, args, np=1, cwd=None):
        args = list(map(str, args))
        if np > 1:
            if self.kind == "windows":
                return [self.which("mpiexec"), "-n", str(np), self.which(args[0]) or args[0], "-parallel", *args[1:]]
            args = ([*(["mpirun", "--oversubscribe", "--bind-to", "none", "-np", str(np), *(["/usr/bin/env", f"PWD={cwd}"] if cwd and self.kind != "docker" else [])]), args[0], "-parallel", *args[1:]])     # mpirun 会把各进程的 PWD 换成真实路径（可能带空格，OpenFOAM 不认），这里换回链接的路径
        if self.kind == "docker":
            return [*self.prefix, "-w", "/case", "-v", f"{cwd}:/case", self.root, "/bin/bash", "-c", 'source /usr/lib/openfoam/openfoam*/etc/bashrc; exec "$@"', "foam", *args]
        if self.prefix:
            return [*self.prefix, *args]
        return [self.which(args[0]) or args[0], *args[1:]]

    def which(self, name):
        if self.kind == "docker":
            return name
        return shutil.which(name, path=self.env.get("PATH", ""))

    def tutorials(self) -> Path | None:
        """官方算例所在的文件夹，或随软件带的 tutorials.zip。"""
        for t in (self.env.get("SIM_TUTORIALS"), Path(self.root) / "tutorials.zip" if self.kind != "docker" else None, self.env.get("FOAM_TUTORIALS"), Path(self.root) / "tutorials" if self.kind != "docker" else None):
            if t and Path(t).exists():
                return Path(t)
        return None

    def library(self):
        """官方算例库，读过一次就留着。"""
        from .tutorials import Tutorials
        t = self.tutorials()
        if not t:
            raise SimError("这套 OpenFOAM 没有带官方算例")
        if not self._lib or self._lib.src != t:
            self._lib = Tutorials(t)
        return self._lib

    def info(self):
        return {"kind": self.kind, "version": self.version, "root": str(self.root), "mpi": self.mpi}


_foam: Foam | None = None
_lock = threading.RLock()


def foam(refresh=False) -> Foam:
    """返回可用的 OpenFOAM，找不到时抛出说明。结果会缓存；Mac 上磁盘映像被推出时会重新挂载。"""
    global _foam
    with _lock:
        if _foam and not refresh and (_foam.kind == "docker" or Path(_foam.env.get("WM_PROJECT_DIR", _foam.root)).exists() or _foam.prefix):
            return _foam
        tried = []
        if os.environ.get("SIM_FOAM_WRAP"):                           # 开发机：在隔离环境里运行
            env = dict(x.split("=", 1) for x in Path(os.environ["SIM_FOAM_ENV"]).read_text().split("\0") if "=" in x)
            _foam = Foam("linux", env["WM_PROJECT_DIR"], {**env, "SIM_TUTORIALS": os.environ.get("SIM_TUTORIALS", "")}, [os.environ["SIM_FOAM_WRAP"]], env["WM_PROJECT_VERSION"])
            return _foam
        for c in _candidates():
            try:
                f = _docker(str(c)) if str(c).startswith("docker") else _open(Path(c))
                if f:
                    _foam = f
                    return f
            except (OSError, subprocess.SubprocessError, SimError) as e:
                tried.append(f"{c}：{str(e)[:300]}")
        if shutil.which("docker"):
            try:
                _foam = _docker(IMAGE)
                if _foam:
                    return _foam
            except (OSError, subprocess.SubprocessError, SimError) as e:
                tried.append(f"Docker：{str(e)[:300]}")
        raise SimError("没有找到可用的 OpenFOAM。" + ("试过：" + "；".join(tried) if tried else "") + "。可以在“设置 → 求解器”里指定安装位置")


def _open(p: Path):
    if p.suffix == ".app":
        return _mac_app(p)
    root = _project_dir(p)
    if root is None:
        return None
    if WIN:
        return _windows(root)
    if MAC and any((root / "platforms").glob("darwin64*")):
        return _mac(root)
    env = _bash_env(["bash", "-c", f'source "{root}/etc/bashrc" >/dev/null 2>&1; env -0'])
    return Foam("linux", root, env, version=env.get("WM_PROJECT_VERSION", ""), mpi=bool(shutil.which("mpirun", path=env.get("PATH", ""))))


def _bash_env(cmd, extra=None):
    r = _run(cmd, timeout=120, env={**_clean_env(), **(extra or {})})
    env = dict(x.split("=", 1) for x in r.stdout.decode(errors="replace").split("\0") if "=" in x)
    if "WM_PROJECT_DIR" not in env:
        raise SimError(f"载入环境失败：{r.stderr.decode(errors='replace')[-300:]}")
    return env


def _clean_env():
    drop = ("PYTHON", "WM_", "FOAM_", "CONDA", "VIRTUAL_ENV", "DYLD_", "LD_", "SIM_")
    return {k: v for k, v in os.environ.items() if not k.startswith(drop)}


def _mac(root: Path):
    """平台自带的 Mac 版。库的相对位置写在程序里，不需要 DYLD_ 变量；MPI 要告诉它搬到了哪里。"""
    root = Path(config.ascii_path(root))                              # 应用名是中文，放的位置也可能带空格
    plat, e, env = next((root / "platforms").glob("darwin64*")), root / "env", _clean_env()
    for d in (plat / "bin", e / "bin"):
        for f in d.glob("*"):
            if not os.access(f, os.X_OK):                             # 解压工具没有保留可执行权限时补上
                f.chmod(0o755)
    api = re.search(r"api=(\d+)", p.read_text(errors="replace")) if (p := root / "META-INFO" / "api-info").exists() else None
    v = api[1] if api else (re.search(r"v(\d{4})", root.name) or ["", "2512"])[1]
    env.update(WM_PROJECT="OpenFOAM", WM_PROJECT_VERSION=f"v{v}", WM_PROJECT_DIR=str(root), WM_OPTIONS=plat.name, WM_ARCH="darwin64", WM_COMPILER="Clang", WM_COMPILER_TYPE="system", WM_COMPILE_OPTION="Opt",
               WM_PRECISION_OPTION="DP", WM_LABEL_SIZE="32", WM_LABEL_OPTION="Int32", WM_MPLIB="OPENMPI", FOAM_MPI="openmpi", FOAM_API=v, FOAM_ETC=str(root / "etc"), FOAM_APPBIN=str(plat / "bin"), FOAM_LIBBIN=str(plat / "lib"), FOAM_LD_LIBRARY_PATH=os.pathsep.join(map(str, (plat / "lib", plat / "lib" / "openmpi", e / "lib"))),
               FOAM_TUTORIALS=str(root / "tutorials"), WM_PROJECT_USER_DIR=str(config.DATA / ".openfoam"), PATH=os.pathsep.join([str(plat / "bin"), str(e / "bin"), env.get("PATH", "/usr/bin:/bin:/usr/sbin:/sbin")]))
    for k in ("OPAL_PREFIX", "PRTE_PREFIX", "PMIX_PREFIX", "PMIX_INSTALL_PREFIX"):
        env[k] = str(e)
    env.update(OMPI_MCA_btl="self,sm", OMPI_MCA_pml="ob1", TMPDIR="/tmp")   # 并行只在本机，用共享内存；临时文件夹名太长会让 MPI 启动失败
    return Foam("mac", root, env, version=f"v{v}", mpi=(e / "bin" / "mpirun").exists())


def _mac_app(app: Path):
    tool = app / "Contents/Resources/etc/openfoam"
    if not tool.exists():
        return None
    for f in (tool, app / "Contents/Resources/volume"):
        if not os.access(f, os.X_OK):
            os.chmod(f, 0o755)
    r = _run([str(app / "Contents/Resources/volume"), "mount"], timeout=300)
    if r.returncode:
        raise SimError("OpenFOAM 的磁盘映像挂载失败：" + (r.stderr or r.stdout).decode(errors="replace")[-300:])
    env = _bash_env([str(tool), "env", "-0"])
    return Foam("app", env["WM_PROJECT_DIR"], env, version=env.get("WM_PROJECT_VERSION", ""), mpi=bool(shutil.which("mpirun", path=env.get("PATH", ""))))


def _windows(root: Path):
    """Windows 版。程序和库都在 platforms/win64…/bin 里；并行用自带的 MS-MPI，没有才用系统里装的。"""
    root = Path(config.ascii_path(root))                              # 用户名可能是中文，安装位置可能带空格
    plat, env = next((root / "platforms").glob("win64*")), _clean_env()
    base = env.pop("Path", env.get("PATH", ""))
    own = RUNTIME / "msmpi" / "mpiexec.exe"
    mpi = Path(config.ascii_path(own.parent)) if own.exists() else next((Path(q).parent for q in (shutil.which("mpiexec"), "C:/Program Files/Microsoft MPI/Bin/mpiexec.exe") if q and Path(q).exists()), None)
    third = [str(p) for p in (*root.glob(f"ThirdParty/platforms/{plat.name}/lib*"), *root.parent.glob(f"ThirdParty-*/platforms/{plat.name}/lib*"))]
    api = re.search(r"api=(\d+)", p.read_text(errors="replace")) if (p := root / "META-INFO" / "api-info").exists() else None
    v = api[1] if api else (re.search(r"v(\d{4})", root.name) or ["", "2512"])[1]
    env.update(WM_PROJECT="OpenFOAM", WM_PROJECT_VERSION=f"v{v}", WM_PROJECT_DIR=str(root), WM_OPTIONS=plat.name, WM_ARCH="win64", WM_COMPILER="Mingw", WM_COMPILER_TYPE="system", WM_COMPILE_OPTION="Opt", WM_PRECISION_OPTION="DP", WM_LABEL_SIZE="32", WM_LABEL_OPTION="Int32", WM_MPLIB="MSMPI",
               FOAM_MPI="msmpi", FOAM_API=v, FOAM_ETC=str(root / "etc"), FOAM_APPBIN=str(plat / "bin"), FOAM_LIBBIN=str(plat / "lib"), FOAM_TUTORIALS=str(root / "tutorials"), WM_THIRD_PARTY_DIR=str(root / "ThirdParty"), WM_PROJECT_USER_DIR=str(config.DATA / ".openfoam"), HOME=str(root.parent),
               MSMPI_DISABLE_SOCK="1", MSMPI_DISABLE_ND="1",          # 并行只在本机，用共享内存，免得防火墙弹窗口
               PATH=os.pathsep.join([str(plat / "bin"), str(plat / "lib"), str(plat / "lib" / ("msmpi" if mpi else "dummy")), str(plat / "lib" / "mpi"), *third, *([str(mpi)] if mpi else []), base]))
    dll = shutil.which("msmpi.dll", path=env["PATH"]) or any((q / "msmpi.dll").exists() for q in (plat / "bin", *([mpi] if mpi else []), Path(os.environ.get("SystemRoot", "C:/Windows"), "System32")))
    return Foam("windows", root, env, version=f"v{v}", mpi=bool(mpi and dll))


def _docker(spec):
    image = spec.split(":", 1)[1] if spec.startswith("docker:") else IMAGE
    d = shutil.which("docker")
    if not d or _run([d, "image", "inspect", image], timeout=30).returncode:
        return None
    user = [] if WIN else ["--user", f"{os.getuid()}:{os.getgid()}", "-e", "HOME=/tmp"]
    return Foam("docker", image, _clean_env(), [d, "run", "--rm", "-i", *user], version="v2512")


# ---------------------------------------------------------------- 其他程序
def ccx():
    """CalculiX 的命令和环境。"""
    exe = "ccx.exe" if WIN else "ccx"
    c = os.environ.get("SIM_CCX") or config.settings().get("ccx")
    for p in ([Path(c)] if c else []) + [RUNTIME / "ccx" / "bin" / exe, RUNTIME / "ccx" / "Library" / "bin" / exe, RUNTIME / "ccx" / exe]:
        if p.exists():
            env = _clean_env()
            if WIN:
                env["PATH"] = str(p.parent) + os.pathsep + env.get("PATH", env.get("Path", ""))
            elif os.environ.get("SIM_CCX_LIB"):
                env["LD_LIBRARY_PATH"] = os.environ["SIM_CCX_LIB"]
            return str(p), env
    w = shutil.which("ccx") or shutil.which("ccx_2.22") or shutil.which("ccx_2.21")
    if w:
        return w, _clean_env()
    raise SimError("没有找到 CalculiX（ccx）。可以在“设置 → 求解器”里指定 ccx 的位置")


def python_env():
    """子进程 Python（几何、Gmsh、后处理）的环境。"""
    env = {**_clean_env(), "PYTHONPATH": str(config.ROOT), "PYTHONIOENCODING": "utf-8", "PYTHONUTF8": "1", "PYTHONDONTWRITEBYTECODE": "1", "MPLBACKEND": "Agg", "VTK_DEFAULT_OPENGL_WINDOW": os.environ.get("VTK_DEFAULT_OPENGL_WINDOW", "")}
    if not env["VTK_DEFAULT_OPENGL_WINDOW"]:
        env.pop("VTK_DEFAULT_OPENGL_WINDOW")
    for k in ("SIM_HOME", "SIM_DATA", "SIM_PORTABLE", "SIM_RUNTIME", "SIM_GMSH", "SIM_FONT", "SIM_VOICE", "SIM_VOICE_BOOST"):
        if os.environ.get(k):
            env[k] = os.environ[k]
    if os.environ.get("SIM_GMSH_LIB"):
        env["LD_LIBRARY_PATH"] = os.environ["SIM_GMSH_LIB"]
    return env


# ---------------------------------------------------------------- 运行并看输出
class Job:
    """正在运行的一条命令。stop() 会连同它启动的并行进程一起结束。"""

    def __init__(self):
        self.proc, self.stopped, self._lock = None, False, threading.Lock()

    def stop(self):
        self.stopped = True
        with self._lock:
            kill_tree(self.proc)

    def check(self):
        if self.stopped:
            raise Stopped("已停止")


def kill_tree(p, now=False):
    if p is None or p.poll() is not None:
        return
    try:
        if WIN:
            _run(["taskkill", "/F", "/T", "/PID", str(p.pid)], timeout=20)
            return
        kids = _family(p.pid)                                         # mpirun 会把各个求解进程放进单独的进程组，要逐个找出来
        if not now:
            os.killpg(p.pid, signal.SIGTERM)
            for _ in range(30):
                if p.poll() is not None:
                    break
                time.sleep(0.1)
        for k in [*kids, p.pid]:
            try:
                os.kill(k, 0 if k == p.pid and p.returncode is not None else signal.SIGKILL)
            except OSError:
                pass
    except (OSError, subprocess.SubprocessError):
        pass


def _family(pid) -> list[int]:
    """pid 启动的所有下级进程。"""
    out = _run(["ps", "-axo", "pid=,ppid="], timeout=10).stdout.decode().split()
    up, got = {}, []
    for a, b in zip(out[::2], out[1::2]):
        up.setdefault(int(b), []).append(int(a))
    todo = [pid]
    while todo:
        got += (new := up.get(todo.pop(), []))
        todo += new
    return got


def stream(cmd, cwd: Path, env: dict, log: Path | None = None, on_line=None, job: Job | None = None, timeout=None) -> tuple[int, str]:
    """运行命令，把输出写进日志并逐行回调。返回 (退出码, 最后 200 行)。"""
    job = job or Job()
    job.check()
    tail: list[str] = []
    f = open(log, "w", encoding="utf-8", newline="\n") if log else None
    t0, low, p = time.time(), threading.Event(), None

    def watch():
        """看住内存：快用完时只停掉这一步，不让整台电脑卡死。"""
        n = 0
        while p.poll() is None:
            time.sleep(0.6)
            n = n + 1 if config.choking() else 0
            if n >= (8 if config.MAC else 3):
                low.set()
                return kill_tree(p, True)
    try:
        with job._lock:
            p = job.proc = subprocess.Popen(cmd, cwd=str(cwd), env=env, stdin=subprocess.DEVNULL, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, start_new_session=not WIN, creationflags=_NOWIN)
        guard = threading.Timer(timeout, kill_tree, [p]) if timeout else None
        if guard:
            guard.daemon = True
            guard.start()
        threading.Thread(target=watch, daemon=True).start()
        for raw in p.stdout:
            line = raw.decode("utf-8", errors="replace").rstrip("\r\n")
            if f:
                f.write(line + "\n")
            tail.append(line)
            if len(tail) > 400:
                del tail[:200]
            if on_line:
                on_line(line)
        code = p.wait()
        if guard:
            guard.cancel()
            if timeout and time.time() - t0 >= timeout and code:
                tail.append(f"超过 {timeout:.0f} 秒没有完成，已结束")
    except BaseException:                                             # 处理输出的函数主动叫停，或者出了错：不能把程序留在后台
        kill_tree(p)
        raise
    finally:
        if f:
            f.close()
        with job._lock:
            job.proc = None
    job.check()
    if low.is_set():
        raise SimError(f"内存快用完了（这台电脑共 {config.memory():.0f} GB），这一步已经停掉，免得整台电脑卡死。把网格放粗、缩小计算范围或者利用对称只算一部分再试；也可以先关掉别的占内存的程序")
    return code, "\n".join(tail[-200:])


def run(args, case: Path, log=None, np=1, on_line=None, job=None, timeout=None, check=True, sub="", threads=1):
    """在算例目录里运行一个 OpenFOAM 程序。sub：在哪个子文件夹里（程序会用 ../ 找旁边的文件，所以链接要指向上一层）。"""
    fo = foam()
    if np > 1 and not fo.mpi:
        np = 1
    cwd = config.ascii_path(case) + (f"/{sub}" if sub else "")
    env = {**fo.env, "PWD": cwd, "FOAM_SIGFPE": os.environ.get("FOAM_SIGFPE") or ("false" if fo.kind in ("app", "mac", "windows") else ""), "OMP_NUM_THREADS": str(threads), "OMPI_MCA_rmaps_base_oversubscribe": "1"}
    if not env["FOAM_SIGFPE"]:
        env.pop("FOAM_SIGFPE")
    log = case / sub / f"log.{Path(args[0]).name}" if log is None else log
    for left in (2, 1, 0):
        code, tail = stream(fo.argv(args, np, cwd), Path(cwd), env, log, on_line, job, timeout)
        if not code or np == 1 or fo.kind != "windows" or not (how := broken(tail)):
            break
        if how == "算完":
            code = 0
        if how != "没开始" or not left:
            break
        orphans(args[0])
        time.sleep(2)
    if check and code:
        raise SimError(explain(args[0], tail, code))
    return code, tail


def broken(tail) -> str:
    """Windows 的并行程序（MS-MPI）偶尔自己断开，和计算无关。断在哪里：没开始（求解程序一个字都没有输出，可以重来）、算完（只是收尾时断了）、中途；不是这种情况返回空。"""
    if not re.search(r"^(ERROR|Aborting): .*(error 17\d\d\b|tear down the job tree|smpd)", tail, re.M):
        return ""
    if "Finalising parallel run" in tail:
        return "算完"
    return "没开始" if not re.search(r"OpenFOAM|Exec +:|^Time = |ExecutionTime", tail, re.M) and len(tail.splitlines()) < 30 else "中途"


def orphans(app):
    """MS-MPI 断开以后，可能留下没有人管的求解进程，再启动之前先关掉。只关父进程已经不在的，别的项目正在算的不动。"""
    name = Path(str(app)).name.removesuffix(".exe") + ".exe"
    cmd = f"$p=Get-CimInstance Win32_Process; $live=@{{}}; $p|%{{$live[$_.ProcessId]=1}}; $p|?{{$_.Name -eq '{name}' -and -not $live[$_.ParentProcessId]}}|%{{Stop-Process -Id $_.ProcessId -Force -ErrorAction SilentlyContinue}}"
    try:
        _run(["powershell", "-NoProfile", "-NonInteractive", "-Command", cmd], timeout=30)
    except (OSError, subprocess.SubprocessError):
        pass


def explain(app, tail, code):
    """从输出里取出 OpenFOAM 的报错正文。"""
    if "No space left on device" in tail or config.full():
        return f"{app} 没有做完：" + (config.full() or "磁盘满了，文件写不进去。清理出一些空间，或者删掉不用的项目，再接着做")
    m = re.search(r"-->\s*FOAM (?:FATAL|parsing)[^\n]*\n(.*?)(?:\n\s*From |\nFOAM (?:exiting|aborting|parallel)|\Z)", tail, re.S)
    if m:
        body = " ".join(re.sub(r"^\[\d+\]", "", x).strip() for x in m[0].splitlines() if x.strip())
        if re.search(r"'[-+]?(nan|inf)'", body):                      # 已经算出非数了，它才在读写的时候报“不是数字”
            return f"{app} 发散了（算出了非数）。常见原因：网格太差、时间步太大、边界条件不合理"
        return f"{app} 出错：{body[:900]}"
    if "Floating point exception" in tail or "sigFpe" in tail or code in (-8, 136) or config.WIN and code & 0xFFFFFFFF in (0xC000008E, 0xC0000090, 0xC0000091):
        return f"{app} 发散了（出现非法的浮点数）。常见原因：网格太差、时间步太大、边界条件不合理"
    if "not enough slots" in tail or "mpirun" in tail and "error" in tail.lower() and len(tail) < 3000:
        return f"并行启动失败：{tail[-500:]}"
    if "bad_alloc" in tail:
        return f"{app} 的内存不够（这台电脑共 {config.memory():.0f} GB）。把网格放粗、缩小计算范围，或者先关掉别的占内存的程序再试"
    if broken(tail):
        return f"{app} 没有算下去：Windows 的并行程序（MS-MPI）断开了，和这个算例的设置无关。再算一次；还是这样，就把“使用核数”改成 1，或者重新启动电脑"
    if why := crash(code):
        return f"{app} {why}"
    last = [x for x in tail.splitlines() if x.strip()][-8:]
    return f"{app} 没有正常结束（退出码 {code}）：" + " | ".join(last)[-700:]


def crash(code) -> str:
    """程序被系统关掉或者崩溃时没有文字，只有一个代码。"""
    if not config.WIN:
        return {9: f"被系统关掉了，多半是内存不够（这台电脑共 {config.memory():.0f} GB）。把网格放粗、缩小计算范围，或者先关掉别的占内存的程序再试", 11: "崩溃了（访问了无效的内存）。常见原因：网格太差，或者内存不够"}.get(code - 128 if code > 128 else -code, "")
    return {0xC0000135: "没有启动：缺少程序库。安装文件可能不完整，或者被杀毒软件删掉了一部分，请重新安装", 0xC000007B: "没有启动：程序库的版本不对。请重新安装", 0xC0000142: "没有启动：程序库初始化失败。重启电脑再试，仍然不行就重新安装",
            0xC0000005: "崩溃了（访问了无效的内存）。常见原因：网格太差，或者内存不够", 0xC0000017: "内存不够", 0xC00000FD: "崩溃了（栈溢出）。把网格放粗再试", 0xC0000409: "崩溃了（程序内部检查没有通过）"}.get(code & 0xFFFFFFFF, "")
