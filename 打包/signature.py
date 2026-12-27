"""核对 Mac 程序文件自带的签名：苹果芯片的 Mac 只运行签名和内容一致的程序，改动过一个字节就会被系统直接终止。"""
from __future__ import annotations

import hashlib
import struct
import sys
from pathlib import Path

THIN, FAT, FAT64, ARM64 = 0xFEEDFACF, 0xCAFEBABE, 0xCAFEBABF, 0x0100000C


def slices(b: bytes):
    """(CPU 类型, 起点, 长度)：通用二进制里有好几份。不是 Mach-O 时什么都不返回。"""
    if len(b) < 32:
        return
    if struct.unpack("<I", b[:4])[0] == THIN:
        yield struct.unpack("<I", b[4:8])[0], 0, len(b)
        return
    m, n = struct.unpack(">II", b[:8])
    if m in (FAT, FAT64) and n < 20:                                  # Java 的 class 文件也是这个开头，但“个数”很大
        w = 20 if m == FAT else 32
        for i in range(n):
            cpu, _, off, size = struct.unpack(">IIII" if m == FAT else ">IIQQ", b[8 + i * w:8 + i * w + (16 if m == FAT else 24)])
            yield cpu, off, size


def inspect(b: bytes, base: int, size: int, full=True) -> dict:
    s = b[base:base + size]
    kind, ncmds = struct.unpack("<I", s[12:16])[0], struct.unpack("<I", s[16:20])[0]
    p, sig, deps, rpaths, need = 32, None, [], [], None
    for _ in range(ncmds):
        cmd, n = struct.unpack("<II", s[p:p + 8])
        if cmd == 0x1D:
            sig = struct.unpack("<II", s[p + 8:p + 16])
        elif cmd in (0x0C, 0x80000018, 0x8000001F, 0x80000023):       # 普通、弱、再导出、向上
            o = struct.unpack("<I", s[p + 8:p + 12])[0]
            deps.append((s[p + o:p + n].split(b"\0")[0].decode(), cmd == 0x80000018))
        elif cmd == 0x8000001C:
            o = struct.unpack("<I", s[p + 8:p + 12])[0]
            rpaths.append(s[p + o:p + n].split(b"\0")[0].decode())
        elif cmd == 0x32:
            v = struct.unpack("<I", s[p + 12:p + 16])[0]
            need = (v >> 16, (v >> 8) & 255)
        elif cmd == 0x24:
            v = struct.unpack("<I", s[p + 8:p + 12])[0]
            need = (v >> 16, (v >> 8) & 255)
        p += n
    return {"kind": kind, "deps": deps, "rpaths": rpaths, "min": need, "signature": check(s, sig) if full else ""}


def check(s: bytes, sig) -> str:
    """签名没问题时返回空字符串，否则说明问题。"""
    if not sig:
        return "没有签名"
    q = s[sig[0]:sig[0] + sig[1]]
    if len(q) < 12 or struct.unpack(">I", q[:4])[0] != 0xFADE0CC0:
        return "签名格式不对"
    n, found = struct.unpack(">I", q[8:12])[0], False
    for i in range(n):
        slot, off = struct.unpack(">II", q[12 + i * 8:20 + i * 8])
        if struct.unpack(">I", q[off:off + 4])[0] != 0xFADE0C02:
            continue
        found = True
        c = q[off:]
        _, _, ver, _, hoff, _, _, slots, limit, hs, ht, _, page = struct.unpack(">IIIIIIIIIBBBB", c[:40])
        if ver >= 0x20300 and (big := struct.unpack(">Q", c[56:64])[0]):
            limit = big
        f, size = {1: hashlib.sha1, 2: hashlib.sha256, 3: hashlib.sha256, 4: hashlib.sha384}[ht], 1 << page if page else limit
        if limit != sig[0]:
            return f"签名只覆盖 {limit} 字节，文件有 {sig[0]} 字节"
        for k in range(slots):
            if f(s[k * size:min((k + 1) * size, limit)]).digest()[:hs] != c[hoff + k * hs:hoff + (k + 1) * hs]:
                return f"第 {k} 页和签名对不上（共 {slots} 页）"
    return "" if found else "签名里没有内容摘要"


def scan(root: Path):
    for f in sorted(root.rglob("*")):
        if f.is_symlink() or not f.is_file():
            continue
        with f.open("rb") as h:
            head = h.read(8)
        if len(head) < 8 or (struct.unpack("<I", head[:4])[0] != THIN and struct.unpack(">I", head[:4])[0] not in (FAT, FAT64)):
            continue
        b = f.read_bytes()
        got = {cpu: (o, n) for cpu, o, n in slices(b)}
        if got:
            yield f, got, (inspect(b, *got[ARM64]) if ARM64 in got else None)


if __name__ == "__main__":
    n = bad = 0
    for f, cpus, r in scan(Path(sys.argv[1])):
        n += 1
        w = "没有苹果芯片的版本" if r is None else r["signature"]
        if w:
            bad += 1
            print(f.relative_to(sys.argv[1]), "：", w)
    print(f"共 {n} 个程序文件，{bad} 个有问题")
    sys.exit(bool(bad))
