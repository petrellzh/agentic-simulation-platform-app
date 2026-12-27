"""把结果导出成别的软件能打开的文件。"""
from __future__ import annotations

import csv
import re
import shutil
from pathlib import Path

import numpy as np

from .. import config
from ..config import SimError, read_json
from .data import Result, short
from .quantities import COMP, WALL

KINDS = {"vtk": "ParaView 文件（.vtu）", "csv": "关键数字、监测量、表面上的数据（.csv）", "step": "几何（.step）", "stl": "几何表面（.stl）", "case": "求解器算例文件夹"}


def export(r: Result, to: Path, what, time=None, fields=None):
    """返回写出的文件列表。what：vtk、csv、step、stl、case 的列表。"""
    to.mkdir(parents=True, exist_ok=True)
    out, i = [], r._t(time)
    for w in what:
        if w == "vtk":
            for p in r.parts:
                k = r.key(p, i)
                fs = [f for f, v in p.F.items() if v.where == "v" and (fields is None or f in fields)]
                g = p.grid(k, fs).copy()
                if hasattr(g, "cell_data"):
                    for c in list(g.point_data.keys()):
                        if c.startswith("_"):
                            del g.point_data[c]
                f = to / f"{'structure' if p.kind == 'structure' else p.name}.vtu"
                g.save(str(f))
                out.append(f)
        elif w == "csv":
            out += sheets(r, to, time)
            out += solid(r, to, i, fields) if r.struct else []
            for p in r.foam:
                n = [k for k, q in p.patches.items() if q["type"] in (*WALL, "patch")]
                for k in n:
                    fs = [f for f, v in p.F.items() if v.where == "s" or f in (fields or ("p", "T", "U"))]
                    t = r.times[i]
                    x, s, _ = p.on(None, [k], t)
                    cols, data = [*(f"{a} {r.unit}" for a in "xyz"), "面积 m²"], [*(x / r.scale).T, np.linalg.norm(s, axis=1) * r.per(p)]
                    for f in fs:
                        v = p.on(f, [k], t)[2]
                        if v is None or p.F[f].where == "s" and not p.wet(f, k):
                            continue
                        c = _heads(p.F[f], v)
                        cols += c
                        data += [v] if v.ndim == 1 else list(v.T)
                    out.append(_csv(to / f"{short(Path(k))}.csv", cols, [[f"{v:.6g}" for v in q] for q in np.array(data).T]))
        elif w == "step":
            f = r.dir / "几何" / "model.step"
            if not f.exists():
                raise SimError("这个几何是三角网格导入的，没有 STEP 文件，可以导出 STL")
            out.append(Path(shutil.copy2(f, to / "geometry.step")))
        elif w == "stl":
            out.append(stl(r.dir, to / "geometry.stl"))
        elif w == "case":
            shutil.copytree(r.dir / "计算", to / "solver_case", dirs_exist_ok=True, ignore=shutil.ignore_patterns("processor*"))
            out.append(to / "solver_case")
        else:
            raise SimError(f"不认识的导出类型 {w}，可以用 {'、'.join(KINDS)}")
    return out


def _csv(f: Path, head, rows) -> Path:
    with f.open("w", encoding="utf-8-sig", newline="") as h:          # 带标记，Excel 打开中文不乱码
        w = csv.writer(h, lineterminator="\n")
        w.writerow(head)
        w.writerows(rows)
    return f


def _heads(q, v) -> list:
    """一个量的列名：名字、分量、单位。"""
    c = COMP.get(v.shape[1], range(1, v.shape[1] + 1)) if v.ndim > 1 and v.shape[1] > 1 else ("",)
    return [q.label + (f" {a}" if a != "" else "") + (f" {q.unit}" if q.unit else "") for a in c]


def sheets(r: Result, to: Path, time=None) -> list:
    """关键数字、汇总表、监测量和残差的变化过程。"""
    from . import curves
    from .summary import summary
    s, out = summary(r, time), []
    if s["key"]:
        out.append(_csv(to / "关键数字.csv", ["名称", "数值", "单位", "说明"], [[k["label"], k["value"] if isinstance(k["value"], str) else f"{k['value']:.6g}", k["unit"], k["note"]] for k in s["key"]]))
    for t in s["tables"]:
        out.append(_csv(to / f"{re.sub(r'[^\w（）()+-]+', ' ', t['title']).strip()}.csv", t["columns"], t["rows"]))
    h, first = read_json(r.dir / "计算" / "history.json") or {}, "时间 s" if r.run.get("transient") or r.run.get("analysis") == "transient" else "步数"
    for name, d in (("监测量", h.get("monitors") or {}), ("残差", h.get("residuals") or {})):
        cols, T = [], {}
        for k, v in d.items():
            if not len(v):
                continue
            label, unit, show = curves.name(k, r.physics) if name == "监测量" else (k, "", float)
            for t, y in v:
                T.setdefault(t, {})[len(cols)] = f"{show(y):.6g}"
            cols.append(label + (f" {unit}" if unit else ""))
        if cols:
            out.append(_csv(to / f"{name}.csv", [first, *cols], [[f"{t:.10g}", *(T[t].get(j, "") for j in range(len(cols)))] for t in sorted(T)]))
    return out


def solid(r: Result, to: Path, i, fields=None) -> list:
    """固体每个面上（二维是每个部件）各节点的坐标、位移、应力。"""
    s, out = r.struct, []
    k, fs = r.key(s, i), [f for f in s.available() if not fields or f in fields]
    for n in s.bodies if s.two else s.faces:
        cols, data = [], []
        for f in fs:
            q = next(x for x in s.surface(None if s.two else [n], f, k) if x["name"] == n)
            if not cols:
                cols, data = [f"{a} {r.unit}" for a in "xyz"], [*q["points"].T]
            v = q["values"]
            cols += _heads(s.F[f], v)
            data += [v] if v.ndim == 1 else list(v.T)
        if cols:
            out.append(_csv(to / f"{'结构_' if r.foam else ''}{short(Path(n))}.csv", cols, [[f"{x:.6g}" for x in q] for q in np.array(data).T]))
    return out


def stl(case: Path, f: Path):
    """按面名分块写 STL，别的划网格软件能直接认出边界名。"""
    d, info = config.npz(case / "几何" / "surface.npz"), read_json(case / "几何" / "faces.json")
    P, T, F = d["points"], d["tris"], d["face"]
    names = np.array([x["name"] for x in info["faces"]])
    with f.open("w", encoding="ascii", errors="replace", newline="\n") as h:
        for n in dict.fromkeys(names):
            q = P[T[np.isin(F, np.flatnonzero(names == n))]]
            w = np.cross(q[:, 1] - q[:, 0], q[:, 2] - q[:, 0])
            w /= np.maximum(np.linalg.norm(w, axis=1, keepdims=True), 1e-300)
            h.write(f"solid {n}\n")
            for a, t in zip(w, q):
                h.write("facet normal %g %g %g\nouter loop\n" % tuple(a) + "".join("vertex %.9g %.9g %.9g\n" % tuple(v) for v in t) + "endloop\nendfacet\n")
            h.write(f"endsolid {n}\n")
    return f
