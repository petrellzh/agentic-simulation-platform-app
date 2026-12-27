"""读 CalculiX 的结果文件：.frd（各时刻的节点场）和 .dat（合力、频率、屈曲系数）。"""
from __future__ import annotations

import re
from pathlib import Path

import numpy as np

NAMES = {"DISP": "U", "STRESS": "S", "TOSTRAIN": "E", "MESTRAIN": "EM", "NDTEMP": "T", "FORC": "RF", "PE": "PEEQ", "ERROR": "ERR", "DISPI": "Ui", "STRESSI": "Si"}


def read(path: Path) -> dict:
    """返回 {"nodes": 编号, "points": 坐标, "steps": [{"time", "kind", "U": (n,3), "S": (n,6) ...}]}。"""
    b = path.read_bytes()
    nodes, pts, steps = None, None, []
    i, n = 0, len(b)
    head = None
    while i < n:
        j = b.find(b"\n", i)
        if j < 0:
            break
        line = b[i:j]
        key = line[:5]
        if key == b"    2":                                           # 节点坐标
            num = int(line[24:36])
            nodes, pts, i = _block(b, j + 1, num, 3)
            continue
        if key == b"  100":                                           # 一个结果块的头：步号、时间、点数、类型
            f = line.decode("latin1")
            head = {"time": float(f[12:24]), "num": int(f[24:36]), "kind": int(f[56:58].strip() or 0), "step": int(f[58:63].strip() or 0)}
            i = j + 1
            name = b[i:b.find(b"\n", i)].decode("latin1")
            name = name[5:13].strip()
            i = b.find(b"\n", i) + 1
            comp = []
            while b[i:i + 3] == b" -5":
                q = b[i:b.find(b"\n", i)].decode("latin1")
                if q[5:13].strip() != "ALL":
                    comp.append(q[5:13].strip())
                i = b.find(b"\n", i) + 1
            ids, v, i = _block(b, i, head["num"], len(comp))
            if not steps or steps[-1]["step"] != head["step"] or steps[-1]["time"] != head["time"] or NAMES.get(name, name) in steps[-1]:
                steps.append({"time": head["time"], "step": head["step"], "kind": head["kind"]})
            if nodes is not None and len(ids) != len(nodes):
                full = np.full((len(nodes), v.shape[1]), np.nan)
                full[np.searchsorted(nodes, ids)] = v
                v = full
            steps[-1][NAMES.get(name, name)] = v
            continue
        i = j + 1
    return {"nodes": nodes, "points": pts, "steps": steps}


def _block(b, i, num, nc):
    """num 个节点、每个 nc 个分量的 ASCII 块（超过 6 个分量会折行，这里用不到）。"""
    w = 13 + 12 * nc
    line = b.find(b"\n", i) - i + 1
    a = np.frombuffer(b, "S1", line * num, i).reshape(num, line)
    ids = a[:, 3:13].copy().view("S10").ravel().astype(int)
    v = a[:, 13:w].copy().view("S12").reshape(num, nc)
    try:
        x = v.astype(float)
    except ValueError:                                                # 个别数写成 1.0-100 这种省略 E 的形式
        x = np.array([[_f(q) for q in r] for r in v])
    return ids, x, i + line * num


def _f(q):
    s = q.decode()
    try:
        return float(s)
    except ValueError:
        m = re.fullmatch(r"\s*([-+]?[\d.]+)([-+]\d+)", s)
        return float(f"{m[1]}e{m[2]}") if m else float("nan")


def read_dat(path: Path) -> dict:
    """反力合计、固有频率、屈曲系数。"""
    out = {"forces": [], "modes": [], "buckling": []}
    if not path.exists():
        return out
    t = path.read_text("latin1")
    for m in re.finditer(r"total force \(fx,fy,fz\) for set N_(\S+) and time\s+([\d.E+-]+)\s+([-\d.E+]+)\s+([-\d.E+]+)\s+([-\d.E+]+)", t):
        out["forces"].append({"set": m[1].lower(), "time": float(m[2]), "F": [float(m[k]) for k in (3, 4, 5)]})
    m = re.search(r"E I G E N V A L U E   O U T P U T(.*?)(?:P A R T I C I P|\Z)", t, re.S)
    if m:
        for r in re.finditer(r"^\s+(\d+)\s+([-\d.E+]+)\s+([-\d.E+]+)\s+([-\d.E+]+)\s+([-\d.E+]+)\s*$", m[1], re.M):
            out["modes"].append(float(r[4]))
    m = re.search(r"B U C K L I N G   F A C T O R   O U T P U T(.*?)\Z", t, re.S)
    if m:
        for r in re.finditer(r"^\s+(\d+)\s+([-\d.E+]+)\s*$", m[1], re.M):
            out["buckling"].append(float(r[2]))
    return out


def mises(s):
    return np.sqrt(0.5 * ((s[:, 0] - s[:, 1]) ** 2 + (s[:, 1] - s[:, 2]) ** 2 + (s[:, 2] - s[:, 0]) ** 2) + 3 * (s[:, 3] ** 2 + s[:, 4] ** 2 + s[:, 5] ** 2))


def principal(s):
    """三个主应力，从大到小。分量顺序 xx, yy, zz, xy, yz, zx。"""
    m = np.empty((len(s), 3, 3))
    m[:, 0, 0], m[:, 1, 1], m[:, 2, 2] = s[:, 0], s[:, 1], s[:, 2]
    m[:, 0, 1] = m[:, 1, 0] = s[:, 3]
    m[:, 1, 2] = m[:, 2, 1] = s[:, 4]
    m[:, 0, 2] = m[:, 2, 0] = s[:, 5]
    return np.linalg.eigvalsh(np.nan_to_num(m))[:, ::-1]
