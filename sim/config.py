"""路径、设置和工具函数。所有文件位置都从这里取。"""
from __future__ import annotations

import errno
import json
import os
import platform
import re
import shutil
import sys
import tempfile
import threading
import time
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parent.parent                       # 程序所在文件夹
HOME = Path(os.environ.get("SIM_HOME") or (ROOT.parent if os.environ.get("SIM_PORTABLE") else ROOT))
DATA = Path(os.environ.get("SIM_DATA") or HOME / "项目")
WIN, MAC = os.name == "nt", sys.platform == "darwin"
ARCH = "win" if WIN else ("mac-arm64" if platform.machine() == "arm64" else "mac-x64") if MAC else "linux"
RUNTIME = Path(os.environ["SIM_RUNTIME"]) if os.environ.get("SIM_RUNTIME") else next((p for p in (HOME / "runtime" / ARCH, HOME / "runtime") if p.is_dir()), HOME / "runtime")

_lock = threading.RLock()


class SimError(Exception):
    """给用户看的错误，写清楚哪里不对、怎么改。"""


def settings_file() -> Path:
    return DATA / ".设置.json"


def settings() -> dict:
    try:
        return json.loads(_patient(settings_file().read_text, "utf-8"))
    except (OSError, ValueError):
        return {}


def save_settings(**kw) -> dict:
    with _lock:
        f = settings_file()
        try:
            old = json.loads(_patient(f.read_text, "utf-8"))          # 读不出来时宁可报错，不能把已有的设置写没了
        except (FileNotFoundError, ValueError):
            old = {}
        s = {**old, **kw}
        f.parent.mkdir(parents=True, exist_ok=True)
        tmp = f.with_name(f.name + ".tmp")
        tmp.unlink(missing_ok=True)
        with os.fdopen(os.open(tmp, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600), "w", encoding="utf-8") as h:     # 里面有大模型密钥，从一开始就只让本人读
            h.write(json.dumps(s, ensure_ascii=False, indent=1))
        replace(tmp, f)
        return s


def _patient(f, *a):
    """Windows 不让替换或删除正被打开的文件（别的线程在读，杀毒软件在扫描），等一会儿再试。"""
    for i in range(60 if WIN else 1):
        try:
            return f(*a)
        except PermissionError:
            if not WIN or i == 59:
                raise
            time.sleep(0.05)


def replace(a: Path, b: Path):
    _patient(os.replace, a, b)


def remove(p: Path):
    """删掉文件或文件夹，不存在也没关系。"""
    p = Path(p)
    if p.is_dir() and not p.is_symlink():
        for i in range(60 if WIN else 1):
            shutil.rmtree(p, ignore_errors=True)
            if not p.exists() or not WIN:
                break
            time.sleep(0.05)
    elif p.exists() or p.is_symlink():
        _patient(os.unlink, p)


def full(e=None, where=None) -> str:
    """磁盘满了时给用户看的说明；不是这个原因就返回空。e 是出的错，不给就看剩余空间。"""
    try:
        d = shutil.disk_usage(where or DATA)
    except OSError:
        return ""
    if getattr(e, "errno", None) == errno.ENOSPC or getattr(e, "winerror", None) in (39, 112) or e is None and d.free < min(5e7, 0.01 * d.total):
        return "磁盘满了" + (f"（只剩 {d.free / 1e6:.0f} MB）" if d.free < 1e9 else "") + "，文件写不进去。清理出一些空间，或者删掉不用的项目，再接着做"
    return ""


def log_error(name: str, text: str):
    """把程序内部的错误记进日志。日志写不进去也不能再出错，否则用户连出了什么错都看不到。"""
    try:
        f = DATA / ".日志" / name
        f.parent.mkdir(parents=True, exist_ok=True)
        with open(f, "a", encoding="utf-8") as h:
            h.write(f"\n{time.strftime('%F %T')} {text}\n")
    except OSError:
        pass


def npz(p: Path):
    """读数组文件。内容先读进内存，不占着文件，否则 Windows 上没法重新生成。"""
    import io

    import numpy as np
    return np.load(io.BytesIO(p.read_bytes()))


def write_text(path: Path, text: str):
    """先写临时文件再改名，中途断电也不会留下半个文件。换行统一用 \\n，Windows 上写给求解器的文件也一样。"""
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_text(text, encoding="utf-8", newline="\n")
    replace(tmp, path)


def read_json(path: Path, default=None):
    try:
        return json.loads(_patient(path.read_text, "utf-8"))
    except (OSError, ValueError):
        return default


def write_json(path: Path, obj):
    write_text(path, json.dumps(obj, ensure_ascii=False, indent=1, default=float))


class _Dumper(yaml.SafeDumper):
    pass


_Dumper.add_representer(list, lambda d, v: d.represent_sequence("tag:yaml.org,2002:seq", v, flow_style=all(not isinstance(x, (dict, list)) for x in v)))
_Dumper.add_representer(float, lambda d, v: d.represent_scalar("tag:yaml.org,2002:float", f"{v:.10g}" if ("." in f"{v:.10g}" or "e" in f"{v:.10g}" or "n" in f"{v:.10g}") else f"{v:.10g}.0"))


def to_yaml(obj) -> str:
    return yaml.dump(obj, Dumper=_Dumper, allow_unicode=True, sort_keys=False, width=140)


class _Loader(yaml.SafeLoader):
    """YAML 1.1 把 1e5 当文字，这里改成数字。"""


_Loader.add_implicit_resolver("tag:yaml.org,2002:float", re.compile(r"^[-+]?(\d+\.?\d*|\.\d+)([eE][-+]?\d+)$|^[-+]?(\d+\.\d*|\.\d+)$|^[-+]?\.(inf|nan)$", re.X), list("-+0123456789."))


def from_yaml(text: str):
    return yaml.load(text, Loader=_Loader)


def ascii_path(p: Path) -> str:
    """求解器不接受带空格的路径（有的也不认中文），这时通过临时文件夹里的链接去访问。"""
    s = str(p.resolve())
    if re.fullmatch(r"[A-Za-z0-9_./:\\+-]+", s):
        return s
    import hashlib
    name = hashlib.sha1(s.encode()).hexdigest()[:12]
    if WIN:
        return _junction(s, name)
    base = Path(os.environ.get("SIM_LINKS") or f"/tmp/sim-links-{os.getuid()}")
    base.mkdir(mode=0o700, parents=True, exist_ok=True)
    if base.is_symlink() or base.stat().st_uid != os.getuid():
        raise SimError(f"临时文件夹 {base} 不属于当前用户，请删掉它再试")
    link = base / name
    if not link.exists():
        if link.is_symlink():
            link.unlink()
        link.symlink_to(s)
    return str(link)


def _junction(s: str, name: str) -> str:
    """Windows 上用目录联接，不需要管理员权限。放在路径里没有中文和空格的公共位置，每个用户一个文件夹。"""
    import _winapi
    import hashlib
    who = "SimLinks-" + hashlib.sha1(str(Path.home()).encode()).hexdigest()[:8]
    same = lambda a: os.path.normcase(os.path.realpath(a)) == os.path.normcase(s)
    for root in (os.environ.get("SIM_LINKS"), os.environ.get("ProgramData", "C:\\ProgramData"), os.environ.get("PUBLIC", "C:\\Users\\Public"), os.environ.get("SystemDrive", "C:") + "\\"):
        if not root or not re.fullmatch(r"[A-Za-z0-9_.:\\/-]+", root):
            continue
        link = Path(root) / who / name
        try:
            link.parent.mkdir(parents=True, exist_ok=True)
            if os.path.lexists(link) and not same(link):              # 原来的文件夹已经不在了，或者被改到了别处
                os.rmdir(link)
            if not os.path.lexists(link):
                for q in link.parent.iterdir():                       # 顺手清掉指向的文件夹已经删除的旧链接
                    if not os.path.exists(q):
                        os.rmdir(q)
                _winapi.CreateJunction(s, str(link))
            if same(link):
                return str(link)
        except OSError:
            continue
    raise SimError(f"求解器不能使用这个位置：{s}。路径里有中文或空格，又不能建立链接（多半是网络盘或移动硬盘）。请在设置里把项目保存位置换到本机硬盘上")


def drop_links():
    """删掉 _junction 建立的全部链接（只删链接，不动它指向的文件夹）。卸载时调用。"""
    import hashlib
    who = "SimLinks-" + hashlib.sha1(str(Path.home()).encode()).hexdigest()[:8]
    for root in (os.environ.get("ProgramData", "C:\\ProgramData"), os.environ.get("PUBLIC", "C:\\Users\\Public"), os.environ.get("SystemDrive", "C:") + "\\"):
        d = Path(root) / who
        for q in [*(d.iterdir() if d.is_dir() else ()), d]:
            try:
                os.rmdir(q)
            except OSError:
                pass


def _win_cores() -> int:
    """Windows 的物理核数。有性能核和能效核时：性能核够 6 个就只用性能核，不够就一起用，最多 8 个。"""
    import ctypes
    k, n = ctypes.windll.kernel32, ctypes.c_ulong(0)
    k.GetLogicalProcessorInformationEx(0, None, ctypes.byref(n))
    b = (ctypes.c_ubyte * n.value)()
    if not n.value or not k.GetLogicalProcessorInformationEx(0, b, ctypes.byref(n)):
        return 0
    b, i, kind = bytes(b), 0, []
    while i + 10 <= n.value:
        kind.append(b[i + 9])                                         # 每个物理核一条记录，第 10 个字节是效率等级，越大越快
        i += int.from_bytes(b[i + 4:i + 8], "little") or n.value
    fast = kind.count(max(kind))
    return fast if fast == len(kind) or fast >= 6 else min(len(kind), 8)


def cores() -> int:
    """求解用几个核：用户指定的，或者按物理核数估计。给界面和系统留一个：并行的几个进程每一步都要互相等，
    有一个被别的程序挤下去，全都跟着停，小算例会慢十几倍。核不多、但还有超线程或小核的，那些就够界面用了。"""
    if k := os.environ.get("SIM_CORES") or settings().get("cores"):
        return max(1, min(int(k), os.cpu_count() or 1))
    n = os.cpu_count() or 2
    try:
        if MAC:
            import subprocess
            n = int(subprocess.run(["sysctl", "-n", "hw.perflevel0.physicalcpu"], capture_output=True, text=True).stdout or n)
        elif WIN:
            n = _win_cores() or max(1, n // 2)
        else:
            n = len({tuple(re.findall(r"^(?:physical id|core id)\s*: (\d+)", b, re.M)) for b in Path("/proc/cpuinfo").read_text().split("\n\n") if "core id" in b}) or n
    except (OSError, ValueError, AttributeError):
        pass
    return max(1, min(n, os.cpu_count() or n) - (1 if n > 4 or 2 < n and n >= (os.cpu_count() or n) else 0))


def tempdir() -> Path:
    return Path(tempfile.gettempdir())


def max_cells() -> int:
    """这台电脑适合算的单元数上限：每 100 万单元约占 2 GB 内存，给系统和界面留 4 GB。"""
    return int(max(memory() - 4, 2) / 2 * 1e6)


def choking() -> bool:
    """内存是不是快用完了（再用下去整台电脑都会卡死，别的程序会被系统关掉）。"""
    try:
        if MAC:                                                       # 系统自己的内存压力等级：1 正常，2 偏紧，4 告急
            import ctypes
            v, n = ctypes.c_int(0), ctypes.c_size_t(4)
            return ctypes.CDLL(None).sysctlbyname(b"kern.memorystatus_vm_pressure_level", ctypes.byref(v), ctypes.byref(n), None, ctypes.c_size_t(0)) == 0 and v.value >= 4
        if WIN:
            total, free = _win_memory()
            return free < 0.05 * total
        q = dict(x.split(":") for x in Path("/proc/meminfo").read_text().splitlines())
        return int(q["MemAvailable"].split()[0]) < 0.06 * int(q["MemTotal"].split()[0])
    except (OSError, ValueError, KeyError, AttributeError):
        return False


def _win_memory():
    """Windows 的物理内存：总量、还能用的（字节）。"""
    import ctypes

    class M(ctypes.Structure):
        _fields_ = [("n", ctypes.c_ulong), ("load", ctypes.c_ulong), *[(k, ctypes.c_ulonglong) for k in ("total", "avail", "a", "b", "c", "d", "e")]]
    m = M()
    m.n = ctypes.sizeof(m)
    if not ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(m)):
        raise OSError("读不到内存信息")
    return m.total, m.avail


def memory() -> float:
    """电脑内存总量（GB）。"""
    try:
        if WIN:
            return _win_memory()[0] / 2**30
        return os.sysconf("SC_PAGE_SIZE") * os.sysconf("SC_PHYS_PAGES") / 2**30
    except (OSError, ValueError, AttributeError):
        return 8.0


def quiet() -> dict:
    """启动后台进程的参数：Windows 上不弹黑窗口。"""
    return {"creationflags": 0x08000000} if WIN else {}
