"""扫描这台电脑里装了哪些商业划网格软件：ICEM CFD、TurboGrid、NUMECA AutoGrid5。

只看文件在不在，不启动它们，也不改任何东西。按这个顺序找：
  用户在设置里指定的位置 → 环境变量 → 注册表（Windows）→ 开始菜单的快捷方式（Windows）→ PATH → 各个硬盘上常见的安装文件夹
"""
from __future__ import annotations

import os
import re
import shutil
import string
import threading
import time
from pathlib import Path

from .. import config
from ..config import MAC, WIN

# 名字: (界面上的叫法, 厂商, 从哪一版起能用；空的就是都能用)
PROGRAMS = {
    "icem": ("ICEM CFD", "Ansys", ""),
    "turbogrid": ("TurboGrid", "Ansys", "2023 R2"),
    "numeca": ("NUMECA AutoGrid5", "Cadence（原 NUMECA）", ""),
}
EXAMPLE = {"icem": r"D:\ANSYS Inc\v231", "turbogrid": r"D:\ANSYS Inc\v231", "numeca": r"C:\NUMECA_SOFTWARE\fine171"} if WIN else {"icem": "/usr/ansys_inc/v231", "turbogrid": "/usr/ansys_inc/v231", "numeca": "/opt/numeca/fine171"}
SKIP = {"windows", "$recycle.bin", "system volume information", "recovery", "perflogs", "winsxs", "node_modules", "proc", "sys", "dev", "run", "snap", "boot"}
_lock, _seen = threading.Lock(), None


def release(root: Path) -> str:
    """版本文件夹的名字换成版本号：v231 -> 2023 R1，fine171 -> 17.1。"""
    n = root.name.lower()
    if m := re.fullmatch(r"v(\d\d)(\d)", n):
        return f"20{m[1]} R{m[2]}"
    if m := re.match(r"fine\D*(\d{1,2})(\d)(?!\d)", n) or re.match(r"(?:fine|fidelity)\D*(\d+)(?:\D(\d+))?", n):
        return ".".join(filter(None, m.groups()))
    return ""


def _order(root: Path) -> list:
    """比新旧用：版本号里的数字。"""
    return [int(x) for x in re.findall(r"\d+", release(root) or root.name)]


def _file(*names):
    return next((p for p in map(Path, names) if p.is_file()), None)


def icem_exe(root: Path):
    """Ansys 的某个版本文件夹（…/v231）里的 ICEM CFD 启动程序。"""
    d = root / "icemcfd"
    return _file(d / "win64_amd" / "bin" / "icemcfd.bat", d / "win64_amd" / "bin" / "icemcfd.exe") if WIN else _file(d / "linux64_amd" / "bin" / "icemcfd", d / "linux64" / "bin" / "icemcfd")


def turbogrid_exe(root: Path):
    return _file(root / "TurboGrid" / "bin" / ("cfxtg.exe" if WIN else "cfxtg"))


def numeca_exe(root: Path):
    """NUMECA 的某个版本文件夹（…/fine171）里的 IGG/AutoGrid5。"""
    for b in ("bin64", "bin", "."):
        if p := _file(*((root / b / n for n in ("iggx86_64.exe", "igg.exe")) if WIN else (root / b / n for n in ("igg", "iggx86_64")))):
            return p


def _env() -> dict:
    """环境变量。Windows 上再读一遍注册表：软件装好以后没有重新登录时，进程里的环境变量是旧的。Windows 的变量名不分大小写，这里统一成大写。"""
    env = {k.upper() if WIN else k: v for k, v in os.environ.items()}
    if WIN:
        import winreg
        for hive, key in ((winreg.HKEY_LOCAL_MACHINE, r"SYSTEM\CurrentControlSet\Control\Session Manager\Environment"), (winreg.HKEY_CURRENT_USER, "Environment")):
            try:
                with winreg.OpenKey(hive, key) as k:
                    for i in range(winreg.QueryInfoKey(k)[1]):
                        n, v, _ = winreg.EnumValue(k, i)
                        if isinstance(v, str):
                            env.setdefault(n.upper(), os.path.expandvars(v))
            except OSError:
                pass
    return env


def _from_env(env):
    """环境变量里提到的安装位置。"""
    for k, v in env.items():
        if not v or len(v) > 400:
            continue
        if re.fullmatch(r"(AWP_ROOT|ICEMCFD_ROOT|ANSYS)\d{3}(_DIR)?", k, re.I):
            yield Path(v)
        elif re.fullmatch(r"(NUMECA|FINE|IGG|AUTOGRID|FIDELITY)\w*", k, re.I) and re.match(r"([A-Za-z]:)?[\\/]", v):
            yield Path(v)


def _from_registry():
    """Windows“已安装的程序”里登记的位置。"""
    import winreg
    for hive, flag in ((winreg.HKEY_LOCAL_MACHINE, winreg.KEY_WOW64_64KEY), (winreg.HKEY_LOCAL_MACHINE, winreg.KEY_WOW64_32KEY), (winreg.HKEY_CURRENT_USER, 0)):
        try:
            with winreg.OpenKey(hive, r"SOFTWARE\Microsoft\Windows\CurrentVersion\Uninstall", 0, winreg.KEY_READ | flag) as k:
                for i in range(winreg.QueryInfoKey(k)[0]):
                    try:
                        with winreg.OpenKey(k, winreg.EnumKey(k, i)) as q:
                            get = lambda n: str(winreg.QueryValueEx(q, n)[0]) if n in names else ""
                            names = {winreg.EnumValue(q, j)[0] for j in range(winreg.QueryInfoKey(q)[1])}
                            if re.search(r"ansys|icem|turbogrid|numeca|autogrid|fine/turbo|cadence fidelity", get("DisplayName") + get("Publisher"), re.I):
                                for n in ("InstallLocation", "DisplayIcon", "UninstallString"):
                                    if m := re.search(r"[A-Za-z]:\\[^\"*?<>|]+", get(n)):
                                        yield Path(m[0].rstrip("\\").split(",")[0])
                    except OSError:
                        continue
        except OSError:
            continue


def _from_menu(env):
    """开始菜单的快捷方式里写着程序的完整路径。装在少见的文件夹里时靠它。"""
    for base in (env.get("PROGRAMDATA"), env.get("APPDATA")):
        if not base:
            continue
        for p in (Path(base) / "Microsoft" / "Windows" / "Start Menu" / "Programs").rglob("*.lnk"):
            if not re.search(r"icem|turbogrid|autogrid|\bigg\b|numeca|fine|fidelity|ansys", str(p), re.I):
                continue
            try:
                b = p.read_bytes()[:20000]
            except OSError:
                continue
            for t in (b.decode("mbcs", "ignore"), b.decode("utf-16-le", "ignore"), b[1:].decode("utf-16-le", "ignore")):
                for m in re.finditer(r"[A-Za-z]:\\[^\0\"*?<>|]{4,240}", t):
                    yield Path(m[0])


def drives():
    """本机的硬盘（不碰网络盘和光驱，它们可能很慢）。"""
    if not WIN:
        return [Path("/")]
    import ctypes
    k = ctypes.windll.kernel32
    mask = k.GetLogicalDrives()
    return [Path(f"{c}:\\") for i, c in enumerate(string.ascii_uppercase) if mask >> i & 1 and k.GetDriveTypeW(f"{c}:\\") == 3]


def _dirs(p: Path):
    try:
        with os.scandir(p) as it:
            return [Path(e.path) for e in it if e.name.lower() not in SKIP and not e.name.startswith(".") and e.is_dir(follow_symlinks=False)]
    except OSError:
        return []


def _from_disks(limit=6.0):
    """各个硬盘上常见的安装文件夹：先看固定的几个，再在前三层里按名字找。最多找 limit 秒。"""
    end = time.time() + limit
    if WIN:
        fixed = [d / x for d in drives() for x in ("Program Files/ANSYS Inc", "Program Files (x86)/ANSYS Inc", "ANSYS Inc", "ANSYS", "NUMECA_SOFTWARE", "NUMECA", "ProgramData/NUMECA", "Program Files/NUMECA", "Program Files/Cadence")]
    else:
        fixed = [Path(x) for x in ("/ansys_inc", "/usr/ansys_inc", "/opt/ansys_inc", "/opt/ansys", "/usr/local/ansys_inc", "/apps/ansys_inc", "/usr/numeca", "/opt/numeca", "/opt/numeca_software", "/usr/local/numeca", "/opt/cadence")] + [Path.home() / x for x in ("ansys_inc", "numeca", "numeca_software")]
    for p in fixed:
        if p.is_dir():
            yield p
    if WIN:                                                           # 用户自己起名的文件夹，如 D:\软件\ANSYS Inc、E:\Program files\仿真\ANSYS Inc2021R1
        level = drives()
        for _ in range(3):
            nxt = []
            for p in level:
                if time.time() > end:
                    return
                for q in _dirs(p):
                    if re.search(r"ansys|numeca|^fine\d|fidelity", q.name, re.I):
                        yield q
                    else:
                        nxt.append(q)
            level = nxt


def _clues():
    """所有线索。哪一种找法出了错都跳过，不能因为找不到商业软件就划不了网格。"""
    env = {}
    ways = [lambda: env.update(_env()) or (), lambda: (Path(x) for x in filter(None, os.environ.get("SIM_FIND_ROOTS", "").split(os.pathsep))), lambda: _from_env(env),
            *((_from_registry, lambda: _from_menu(env)) if WIN else ()),
            lambda: (Path(w).resolve() for w in map(shutil.which, ("icemcfd", "cfxtg", "igg")) if w), _from_disks]
    for f in ways:
        try:
            yield from f()
        except Exception:                                             # noqa: BLE001
            continue


def _roots(p: Path):
    """一个线索（文件或文件夹）对应的可能的版本文件夹：它自己、上面几层、下面两层里叫 v231、fine171 的。"""
    up = [p, *p.parents][:8]
    for q in up:
        if re.fullmatch(r"v\d{3}", q.name, re.I) or re.match(r"fine\w*\d|fidelity", q.name, re.I):
            yield q
    if p.is_dir():
        for a in _dirs(p):
            if re.fullmatch(r"v\d{3}", a.name, re.I) or re.match(r"fine\w*\d|fidelity", a.name, re.I):
                yield a
            elif re.search(r"ansys|numeca", a.name, re.I):
                yield from (b for b in _dirs(a) if re.fullmatch(r"v\d{3}", b.name, re.I) or re.match(r"fine\w*\d", b.name, re.I))
        yield p


def _own(key, given: str):
    """用户自己指定的位置：可以是程序本身、它所在的文件夹、版本文件夹，或者 ANSYS Inc 文件夹。"""
    p = Path(given.strip().strip('"'))
    if not p.exists():
        return None
    exe = {"icem": icem_exe, "turbogrid": turbogrid_exe, "numeca": numeca_exe}[key]
    if p.is_file():
        for q in p.parents:
            if e := exe(q):
                return q, e
        return (p.parent, p) if key != "icem" else None
    every = {str(q): (q, e) for q in [*_roots(p), *p.parents] if (e := exe(q))}
    return max(every.values(), key=lambda x: _order(x[0]), default=None)      # 指定的是上层文件夹时，用里面最新的版本


def right(key, given: str) -> bool:
    """用户指定的位置里有没有这个软件。"""
    try:
        return bool(_own(key, given))
    except OSError:
        return False


def scan(refresh=False) -> list:
    """[{key, name, vendor, found, version, path, root, usable, why, all}]。结果记在内存里，refresh 时重新找。"""
    global _seen
    with _lock:
        given = config.settings().get("meshers") or {}
        if _seen and not refresh and _seen[0] == given:
            return [dict(x) for x in _seen[1]]
        got = {k: {} for k in PROGRAMS}                               # 程序: {版本文件夹: 启动程序}
        exe = {"icem": icem_exe, "turbogrid": turbogrid_exe, "numeca": numeca_exe}
        own = {}
        if not MAC or os.environ.get("SIM_FIND_ROOTS"):
            tried = set()
            for c in _clues():
                try:
                    for r in _roots(c):
                        k = os.path.normcase(str(r))
                        if k in tried:
                            continue
                        tried.add(k)
                        for n, f in exe.items():
                            if e := f(r):
                                got[n][str(r)] = e
                except OSError:
                    continue
        for n, p in given.items():
            if n in PROGRAMS and p and (r := _own(n, p)):
                own[n] = (str(r[0]), r[1])
        out = []
        for n, (name, vendor, since) in PROGRAMS.items():
            every = sorted(got[n].items(), key=lambda x: _order(Path(x[0])), reverse=True)      # 装了几个版本时用最新的
            r = own.get(n) or (every[0] if every else None)
            ver = release(Path(r[0])) if r else ""
            old = bool(r and since and ver and ver < since)
            why = f"装的是 {ver}，还不能导出通用的 CGNS 网格，要用 {since} 或更新的版本" if old else "" if r else f"指定的位置里没有找到 {name}：{given[n]}" if given.get(n) else f"{name} 没有 Mac 版，要在装了它的 Windows 或 Linux 电脑上用" if MAC else "这台电脑里没有找到"
            out.append({"key": n, "name": name, "vendor": vendor, "found": bool(r), "usable": bool(r) and not old, "version": ver, "path": str(r[1]) if r else "", "root": r[0] if r else "", "why": why, "given": given.get(n) or "", "all": [{"root": a, "version": release(Path(a))} for a, _ in every]})
        _seen = (given, out)
        return [dict(x) for x in out]


def get(key) -> dict:
    return next(x for x in scan() if x["key"] == key)
