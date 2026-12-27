"""检查组装好的 Windows 版：每个程序和库是不是 64 位、依赖的库在不在、路径会不会太长、有没有带进不该有的文字。不需要 Windows。

用法：python 打包/verify_win.py 文件夹 [不能出现的文字所在的文件]
"""
from __future__ import annotations

import re
import struct
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

# 全新安装的 Windows 10、11 里就有的库。VC++ 运行库（msvcp140、vcruntime140 等）不在里面，必须自带
SYSTEM = set("""advapi32 avicap32 avifil32 avrt authz bcrypt bcryptprimitives cabinet cfgmgr32 comctl32 comdlg32 credui crypt32 cryptbase cryptui d2d1 d3d11 d3d12 d3d9 d3dcompiler_47 dbghelp dcomp dhcpcsvc dnsapi dsound dwmapi dwrite dxgi dxva2 fwpuclnt
 gdi32 gdiplus glu32 hid imm32 iphlpapi kernel32 kernelbase mf mfplat mfreadwrite mmdevapi mpr msacm32 msimg32 msvcrt msvfw32 mswsock ncrypt netapi32 normaliz ntdll odbc32 ole32 oleacc oleaut32 opengl32 powrprof propsys psapi rpcrt4 rstrtmgr
 secur32 setupapi shcore shell32 shlwapi sspicli ucrtbase uiautomationcore urlmon user32 userenv usp10 uxtheme version wevtapi winhttp wininet winmm winspool.drv wintrust winusb wldap32 ws2_32 wsock32 wtsapi32 xinput1_4 xmllite combase wer dxcore pdh msi ntdsapi""".split())
OK = re.compile(r"(api|ext)-ms-win-.*")
LONG = 180                                                             # 相对路径最长多少个字符。Windows 的完整路径不能超过 259，安装位置要占去七八十个


def read(p: Path):
    """架构、导入的库（带函数名）、延迟导入的库、导出转发到的库。不是程序文件时返回 None。"""
    b = p.read_bytes()
    if b[:2] != b"MZ" or len(b) < 0x100:
        return None
    o = struct.unpack_from("<I", b, 0x3C)[0]
    if b[o:o + 4] != b"PE\0\0":
        return None
    mach, n = struct.unpack_from("<HH", b, o + 4)
    size, opt = struct.unpack_from("<H", b, o + 20)[0], o + 24
    wide = struct.unpack_from("<H", b, opt)[0] == 0x20B
    dirs = opt + (112 if wide else 96)
    secs = [struct.unpack_from("<IIII", b, opt + size + 40 * i + 8) for i in range(n)]

    def off(rva):
        return next((rva - va + ro for vs, va, rs, ro in secs if va <= rva < va + max(vs, rs)), None)

    def text(rva):
        a = off(rva)
        return b[a:b.index(b"\0", a)].decode("latin1")

    def table(k, step, name):
        rva, out = struct.unpack_from("<I", b, dirs + 8 * k)[0], []
        a = off(rva) if rva else None
        while a is not None and (r := struct.unpack_from("<I", b, a + name)[0]):
            out.append(text(r).lower())
            a += step
        return out
    fwd, (rva, length) = set(), struct.unpack_from("<II", b, dirs)
    if rva and (a := off(rva)) is not None:
        count, funcs = struct.unpack_from("<I", b, a + 20)[0], off(struct.unpack_from("<I", b, a + 28)[0])
        for i in range(count if funcs else 0):
            r = struct.unpack_from("<I", b, funcs + 4 * i)[0]
            if rva <= r < rva + length:                               # 只是转发到另一个库里的同名函数
                fwd.add(re.sub(r"(\.dll)?$", ".dll", text(r).rpartition(".")[0].lower(), count=1))
    return {0x8664: "x64", 0x14C: "x86", 0xAA64: "arm64"}.get(mach, hex(mach)), table(1, 20, 12), table(13, 32, 4), sorted(fwd)


def main(root: Path, secrets=()):
    files = [p for p in root.rglob("*") if p.is_file()]
    bad, pe, name = [], {}, lambda p: str(p.relative_to(root))
    cand = [p for p in files if p.suffix.lower() in (".exe", ".dll", ".pyd", ".node", ".drv", ".sys", ".com")]
    with ProcessPoolExecutor() as ex:
        for p, r in zip(cand, ex.map(read, cand, chunksize=16)):
            if r is None:
                bad.append(f"{name(p)}：不是有效的程序文件")
            else:
                pe[p] = r
    # 能从哪些文件夹找到库：自己的文件夹、程序所在的文件夹，Python 包还会加上自己的 *.libs 和同一个包里的文件夹
    where: dict[str, list[Path]] = {}
    for p in pe:
        where.setdefault(p.name.lower(), []).append(p)

    def group(p: Path):
        s = p.relative_to(root).as_posix()
        for k in ("resources/solvers/OpenFOAM", "resources/solvers/ccx", "resources/solvers/msmpi", "resources/python"):
            if k in s or s.startswith(k.partition("/")[2]):
                return k
        return "外壳"
    miss: dict[str, list[str]] = {}
    for p, (arch, deps, delay, fwd) in pe.items():
        if arch != "x64" and not (arch == "x86" and "distlib" in str(p)):
            bad.append(f"{name(p)}：是 {arch}，不是 64 位")
        for d in {*deps, *fwd}:
            stem = d.rsplit(".dll", 1)[0]
            if stem in SYSTEM or OK.fullmatch(d):
                continue
            near = [q for q in where.get(d, []) if group(q) == group(p) or (group(p).endswith("OpenFOAM") and group(q).endswith("msmpi"))]
            if not near:
                miss.setdefault(d, []).append(name(p))
            elif group(p) == "resources/python" and not any(q.parent in (p.parent, *p.parents) or q.parent.name == "python" or q.parent.name.endswith(".libs") or _top(q) == _top(p) for q in near):
                miss.setdefault(d + "（在别的包里，不一定找得到）", []).append(name(p))
    for d, who in sorted(miss.items()):
        bad.append(f"缺少 {d}：{len(who)} 个文件要用，例如 {'、'.join(who[:3])}")
    r = root / "resources"
    for k in ("python/python.exe", "solvers/OpenFOAM-v2512/platforms/*/bin/chtMultiRegionSimpleFoam.exe", "solvers/OpenFOAM-v2512/platforms/*/bin/cartesianMesh.exe", "solvers/OpenFOAM-v2512/tutorials.zip", "solvers/ccx/bin/ccx.exe", "solvers/voice/encoder*.onnx", "solvers/voice/bpe.vocab", "solvers/voice/vad.onnx",
              "python/Lib/site-packages/sherpa_onnx/lib/_sherpa_onnx*.pyd", "python/Lib/site-packages/wildmeshing/_core*.pyd", "sim/sim/voice_words.txt", "sim/web/dist/mic.js", "sim/web/dist/index.html", "app/main.js"):
        if not any(r.glob(k)):
            bad.append(f"缺少 {k}")
    long = sorted((name(p) for p in files), key=len)[-1]
    if len(long) > LONG:
        bad.append(f"路径太长（{len(long)}）：{long}")
    odd = [name(p) for p in files if re.search(r'[<>:"|?*\\]', p.relative_to(root).as_posix()) or re.search(r"(?i)(^|/)(con|prn|aux|nul|com\d|lpt\d)(\.|/|$)", p.relative_to(root).as_posix())]
    low: dict[str, str] = {}
    for p in files:
        k = name(p).lower()
        if k in low:
            odd.append(f"{name(p)} 和 {low[k]} 只有大小写不同")
        low[k] = name(p)
    bad += [f"Windows 上不能用的文件名：{x}" for x in odd[:20]]
    if secrets:
        with ProcessPoolExecutor() as ex:
            for hit in ex.map(_search, [(p, secrets) for p in files], chunksize=64):
                bad += [f"{name(hit[0])}：含有不能公开的文字（第 {i + 1} 条）" for i in hit[1]]
    print(f"{len(files)} 个文件，{sum(p.stat().st_size for p in files) / 1e6:.0f} MB；其中程序和库 {len(pe)} 个，全部 64 位；最长的相对路径 {len(long)} 个字符" if not bad else f"{len(files)} 个文件，{len(pe)} 个程序和库，{len(bad)} 个问题")
    for x in bad[:60]:
        print("  " + x)
    return not bad


def _top(p: Path):
    s = p.as_posix().partition("/site-packages/")[2]
    return s.split("/")[0] if s else p


def _search(a):
    p, secrets = a
    b = p.read_bytes()
    return p, [i for i, s in enumerate(secrets) if s in b or s.decode().encode("utf-16-le") in b]


if __name__ == "__main__":
    words = [x.strip().encode() for x in Path(sys.argv[2]).read_text(encoding="utf-8").splitlines() if x.strip()] if len(sys.argv) > 2 else []
    sys.exit(not main(Path(sys.argv[1]).resolve(), words))
