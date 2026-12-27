"""强制对流传热：先把流场单独算到收敛，再带着它算温度，比流动和传热一起迭代快得多。

密度不随温度变时流场不受传热影响，后面直接冻结；气体密度随温度变化时，只拿它当初场继续迭代。
"""
from __future__ import annotations

import copy
import re
import shutil
from pathlib import Path

import numpy as np

from .. import config, spec as S
from . import case as C
from .files import Raw, read_field, write_dict


def wanted(R: "C.Region", spec) -> bool:
    if R.kind != "fluid" or spec["time"]["mode"] == "transient" or spec["gravity"] or spec["compressible"] or spec["numerics"].get("coupled_flow"):
        return False
    return bool(R.of("inlet", "outlet", "opening", "freestream", "periodic")) or any(b.get("velocity") is not None or b.get("rotate") for b in R.bc.values()) or bool(spec["rotating"])


def constant(R) -> bool:
    return not (R.mat["phase"] == "gas" and R.mat["name"] != "custom")


def write(case: Path, fc: Path, info, spec, R) -> dict:
    """写只算流动的子算例，返回它的运行计划。"""
    sub = fc / "流场" / R.name
    config.remove(sub)
    src, dst = fc / "constant" / R.reg / "polyMesh", sub / "constant" / "polyMesh"
    dst.mkdir(parents=True)
    for f in ("points", "faces", "owner", "neighbour", "boundary"):
        shutil.copyfile(src / f, dst / f)
    t = (dst / "boundary").read_text(encoding="utf-8")
    t = re.sub(r"\bmappedWall\b", "wall", t)
    (dst / "boundary").write_text(re.sub(r"(?m)^\s*(sample\w+|offset\w*|transform)\s[^;]*;\n", "", t) if "cyclicAMI" not in t else re.sub(r"(?m)^\s*sample\w+\s[^;]*;\n", "", t), encoding="utf-8", newline="\n")
    if (src / "sets").exists():
        shutil.copytree(src / "sets", dst / "sets")
    fc_ = [f for f in spec["monitor"].get("forces") or []]
    s2 = {**spec, "physics": "flow", "radiation": None, "overrides": {}, "monitor": {"forces": fc_}, "sources": [{k: v for k, v in q.items() if k != "heat"} for q in spec["sources"] if ("momentum" in q or "porous" in q)],
          "bodies": {R.name: {k: v for k, v in (spec["bodies"].get(R.name) or {}).items() if k not in ("heat", "heat_density", "temperature")}}}
    q = copy.copy(R)
    q.reg, q.tag, q.spec = "", "", s2
    p = C._flow(case, sub, info, s2, [q])
    return {**p, "folder": str(sub), "name": R.name, "spec": s2, "target": R.reg, "frozen": constant(R), "pref": spec["reference"]["pressure"]}


def carry(fc: Path, p: dict, t: str):
    """把算好的流场写成传热算例的初场。"""
    src, dst = Path(p["folder"]) / t, fc / "0" / p["target"]
    rho = p["rho"]
    vec = lambda a: Raw(f"nonuniform List<vector>\n{len(a)}\n(\n" + "\n".join(f"({x:.9g} {y:.9g} {z:.9g})" for x, y, z in a) + "\n);")
    sca = lambda a: Raw(f"nonuniform List<scalar>\n{len(a)}\n(\n" + "\n".join(f"{x:.9g}" for x in a) + "\n);")
    for f in dst.iterdir():
        k = 1.0, 0.0
        if f.name == "p_rgh":
            (a, b), k = read_field(src / "p"), (rho, p["pref"])
        elif f.name in ("U", "k", "omega", "epsilon", "nut", "nuTilda", "ReThetat", "gammaInt") and (src / f.name).exists():
            a, b = read_field(src / f.name)
        else:
            continue
        if a.ndim != (2 if f.name == "U" else 1) or len(a) == 1:
            continue
        txt = f.read_text(encoding="utf-8")
        i = txt.index("internalField")
        j = txt.index(";", i) + 1
        head, tail = txt[:i] + "internalField   " + (vec(a) if f.name == "U" else sca(a * k[0] + k[1])).__str__(), txt[j:]
        for n, q in p["patches"].items():                             # 流场冻结时边界上的值不再更新，出口的速度会一直是初始的零
            v = b.get(n)
            if v is None:
                continue
            v = v if f.name == "U" else v * k[0] + k[1]
            if v.ndim == (2 if f.name == "U" else 1) and len(v) == q["n"]:
                v = vec(v) if f.name == "U" else sca(v)
            elif v.size == (3 if f.name == "U" else 1):
                v = "uniform " + (f"({' '.join(f'{x:.9g}' for x in v)})" if f.name == "U" else f"{float(v[0]):.9g}")
            else:
                continue
            tail = re.sub(rf'(\n\s*"?{re.escape(n)}"?\s*\{{[^{{}}]*?\n\s*value\s+)(?:non)?uniform\b[^;]*;', lambda m: f"{m[1]}{v};", tail, count=1)
        f.write_text(head + tail, encoding="utf-8", newline="\n")
    a, b = read_field(src / "p")
    bc = {}
    for n, q in p["patches"].items():                                 # 流场冻结时压力不再更新，边界值也要写全
        if q["type"] in ("empty", "wedge", "symmetry", "symmetryPlane", "cyclicAMI"):
            bc[n] = {"type": q["type"]}
        else:
            v = b.get(n)
            v = a[q["owner"]] if v is None or len(v) != q["n"] else v
            bc[n] = {"type": "calculated", "value": sca(v * rho + p["pref"])}
    write_dict(fc, f"0/{p['target']}/p", {"dimensions": Raw("[1 -1 -2 0 0 0 0];"), "internalField": sca(a * rho + p["pref"]), "boundaryField": bc}, "volScalarField")
    if (src / "phi").exists():                                        # 质量流量也带过去，保证每个单元严格守恒
        a, b = read_field(src / "phi")
        bc = {}
        for n, q in p["patches"].items():
            v = b.get(n)
            if q["type"] in ("empty",):
                bc[n] = {"type": "empty", "value": Raw("nonuniform List<scalar> 0();")}
            else:
                v = np.zeros(q["n"]) if v is None or len(v) != q["n"] else v
                bc[n] = {"type": q["type"] if q["type"] in ("wedge", "symmetry", "symmetryPlane", "cyclicAMI") else "calculated", "value": sca(v * rho) if q["n"] else Raw("nonuniform List<scalar> 0();")}
        write_dict(fc, f"0/{p['target']}/phi", {"dimensions": Raw("[1 0 -1 0 0 0 0];"), "oriented": "oriented", "internalField": sca(a * rho), "boundaryField": bc}, "surfaceScalarField")
