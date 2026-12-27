"""把数组打包成一个二进制文件，给网页里的三维视图用。格式：4 字节头长 + JSON 头 + 各数组（4 字节对齐）。"""
from __future__ import annotations

import json
import struct

import numpy as np


def pack(meta: dict, arrays: dict) -> bytes:
    """arrays: 名字 -> numpy 数组。浮点一律转 float32，整数转 uint32。"""
    head, body, at = dict(meta), [], 0
    head["arrays"] = {}
    for k, a in arrays.items():
        a = np.ascontiguousarray(a)
        a = a.astype("<f4") if a.dtype.kind == "f" else a.astype("<u4")
        b = a.tobytes()
        head["arrays"][k] = {"t": "f" if a.dtype.kind == "f" else "u", "o": at, "n": int(a.size), "s": list(a.shape)}
        body.append(b)
        at += len(b)
    h = json.dumps(head, ensure_ascii=False, default=float).encode()
    h += b" " * (-(len(h) + 4) % 4)
    return struct.pack("<I", len(h)) + h + b"".join(body)


def unpack(b: bytes):
    n = struct.unpack("<I", b[:4])[0]
    head = json.loads(b[4:4 + n])
    return head, {k: np.frombuffer(b, "<f4" if a["t"] == "f" else "<u4", a["n"], 4 + n + a["o"]).reshape(a["s"]) for k, a in head["arrays"].items()}
