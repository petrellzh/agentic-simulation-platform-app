"""改正 Mac 版 OpenFOAM v2512 重叠网格库里的一处越界写入。用法：python 打包/overset.py liboverset.dylib

源码 inverseDistanceCellCellStencil.C 第 2493 行、cellVolumeWeightCellCellStencil.C 第 661 行写的是 count(3, …)：统计每种单元有多少个，
只留了 3 格，但是单元有 5 种（cellCellStencil.H 的 cellType）。出现第 5 种（porous，找不到供体的单元）时会写到后面的内存里。
Linux 和 Windows 分配内存时多留了几个字节，碰巧没事；Mac 上会改坏旁边的内存，程序随后崩溃，例如官方算例 overPimpleDyMFoam/rotatingSquare。
这里把两处的 3 改成 5，等于把源码改成 count(5, …) 再编译。改完要重新签名。
"""
from __future__ import annotations

import struct
import sys
from pathlib import Path

NAME = b"__ZN4Foam15cellCellStencil5countEiRKNS_5UListIiEE"
THREE, FIVE = 0x52800060, 0x528000A0                                  # mov w0, #3 和 mov w0, #5


def places(b: bytes) -> list:
    """调用 count(3, …) 的地方：mov w0, #3 在文件里的位置。只认苹果芯片的单架构文件。"""
    if struct.unpack("<II", b[:8]) != (0xFEEDFACF, 0x0100000C):
        raise SystemExit("不是苹果芯片的程序文件")
    p, text, sym = 32, None, None
    for _ in range(struct.unpack("<I", b[16:20])[0]):
        cmd, n = struct.unpack("<II", b[p:p + 8])
        if cmd == 0x19:
            for i in range(struct.unpack("<I", b[p + 64:p + 68])[0]):
                q = p + 72 + 80 * i
                if b[q:q + 16].rstrip(b"\0") == b"__text":
                    text = (*struct.unpack("<QQ", b[q + 32:q + 48]), struct.unpack("<I", b[q + 48:q + 52])[0])
        elif cmd == 2:
            sym = struct.unpack("<IIII", b[p + 8:p + 24])
        p += n
    where = None
    for i in range(sym[1]):
        s, kind, _, _, a = struct.unpack("<IBBHQ", b[sym[0] + 16 * i:sym[0] + 16 * i + 16])
        if not kind & 0xE0 and a and b[sym[2] + s:sym[2] + s + len(NAME) + 1] == NAME + b"\0":
            where = a
    if where is None:
        raise SystemExit("没有找到 cellCellStencil::count")
    out, (addr, size, off) = [], text
    W = struct.unpack(f"<{size // 4}I", b[off:off + size // 4 * 4])
    for k, w in enumerate(W):
        if w >> 26 == 0x25 and addr + 4 * (k + (w & 0x3FFFFFF) - ((w >> 25 & 1) << 26)) == where:      # bl count
            j = next((j for j in range(k - 1, max(k - 9, -1), -1) if W[j] & 0xFFE0001F == 0x52800000), None)      # 前面最近的 mov w0, #n
            if j is not None and W[j] == THREE:
                out.append(off + 4 * j)
    return out


def fix(f: Path) -> int:
    b = bytearray(f.read_bytes())
    at = places(bytes(b))
    if len(at) != 2:
        raise SystemExit(f"liboverset 里应该有两处要改，找到 {len(at)} 处。OpenFOAM 换版本以后，先看源码里还有没有 count(3, …)")
    for p in at:
        b[p:p + 4] = struct.pack("<I", FIVE)
    f.write_bytes(b)
    return len(at)


if __name__ == "__main__":
    print("改了", fix(Path(sys.argv[1])), "处")
