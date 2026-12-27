"""运行 CalculiX，监测进度，整理结果。"""
from __future__ import annotations

import math
import re
import time
from pathlib import Path

import numpy as np

from .. import config
from ..config import SimError, write_json
from ..foam import runtime
from . import case as C
from . import frd

NAME = "structure"


def run_ccx(folder: Path, name=NAME, job=None, on_line=None):
    """在 folder 里算 name.inp。"""
    exe, env = runtime.ccx()
    big = (folder / f"{name}.inp").stat().st_size                     # 小模型用多个线程不会更快，只会白占处理器
    n = str(1 if big < 3e5 else min(config.cores(), 2) if big < 2e6 else config.cores())
    env = {**env, "OMP_NUM_THREADS": n, "CCX_NPROC_STIFFNESS": n, "CCX_NPROC_RESULTS": n, "CCX_NPROC_EQUATION_SOLVER": n, "NUMBER_OF_CPUS": n}
    cwd = config.ascii_path(folder)
    for x in (".frd", ".dat", ".sta", ".cvg"):
        config.remove(folder / (name + x))
    code, tail = runtime.stream([exe, name], Path(cwd), env, folder / f"log.{name}", on_line, job)
    if code or "*ERROR" in tail or not (folder / f"{name}.frd").exists():
        raise SimError(explain(tail, code, folder / f"log.{name}"))
    return tail


def explain(tail, code, log=None):
    t = tail
    if log and Path(log).exists():
        t = Path(log).read_text("utf-8", "replace")
    e = [x.strip() for x in re.findall(r"\*ERROR[^\n]*(?:\n[^\n*]+){0,2}", t)]
    if "zero pivot" in t or "singular" in t.lower() or "insufficient virtual memory" not in t and "matrix found to be singular" in t:
        return "CalculiX 出错：刚度矩阵奇异，多半是约束不够，部件还能整体移动或转动"
    if "divergence" in t.lower() or "increment size smaller than minimum" in t or "best solution and residuals" in t:
        return "CalculiX 没有收敛。可以增加 structure.steps（分更多载荷步），检查载荷是否超过材料承载能力，或者加密网格" + (f"。{e[0][:300]}" if e else "")
    if code in (-9, 137) or "malloc" in t or "insufficient virtual memory" in t.lower():
        return "CalculiX 内存不够。请用更粗的网格（mesh.quality: coarse）或更大内存的电脑"
    if not e and (why := runtime.crash(code)):
        return "CalculiX " + why
    return "CalculiX 出错：" + (" ".join(e)[:600] if e else t[-600:])


def solve(case: Path, info: dict, spec: dict, emit=None, say=None, job=None) -> dict:
    emit, say = emit or (lambda d: None), say or (lambda s: None)
    fc = case / "计算"
    fc.mkdir(exist_ok=True)
    t = spec["structure"]
    m = C.Mesh(case, info)
    T = None
    if t.get("thermal_from"):
        from ..post import transfer
        T = transfer.temperature(case, t["thermal_from"], m.points)
        say(f"读入温度场：{T.min() - 273.15:.1f} 到 {T.max() - 273.15:.1f} ℃")
    plan = C.write(case, info, spec, fc / f"{NAME}.inp", temperature=T, mesh=m)
    kind = {"static": "静力", "modal": "模态", "buckling": "屈曲", "transient": "瞬态动力", "harmonic": "谐响应"}[plan["analysis"]]
    say(f"CalculiX {kind}分析{'（非线性）' if plan['nonlinear'] and plan['analysis'] == 'static' else ''}，{plan['nodes']} 个节点，{plan['dof']} 个自由度")
    st = {"inc": 0, "it": 0, "time": 0.0, "last": 0.0, "force": []}
    t0 = time.time()
    end = plan.get("end", 1.0)

    def line(s):
        if m1 := re.search(r"increment (\d+)", s):
            st["inc"] = int(m1[1])
        elif m1 := re.search(r"iteration (\d+)", s):
            st["it"] = int(m1[1])
        elif m1 := re.search(r"actual total time=\s*([\d.E+-]+)", s):
            st["time"] = float(m1[1])
        elif m1 := re.search(r"largest residual force=\s*([\d.E+-]+)", s):
            st["force"].append(float(m1[1]))
        else:
            return
        if time.time() - st["last"] > 0.7:
            st["last"] = time.time()
            emit({"time": st["time"], "step": st["inc"], "end": end, "progress": min(st["time"] / end, 1.0), "residuals": {"force": st["force"][-1]} if st["force"] else {}, "monitors": {}, "elapsed": time.time() - t0, "final": False})
    run_ccx(fc, job=job, on_line=line)
    if plan["analysis"] == "harmonic":
        natural = sweep(fc, plan, t["modes"], say, job, line)
    say("读取结果")
    r = frd.read(fc / f"{NAME}.frd")
    d = frd.read_dat(fc / f"{NAME}.dat")
    if not r["steps"]:
        raise SimError("CalculiX 没有写出结果：" + (fc / f"log.{NAME}").read_text("utf-8", "replace")[-500:])
    if plan["analysis"] == "harmonic":
        d["modes"] = natural
        for s in r["steps"]:
            combine(s)
    save(fc / "structure.npz", m, r, plan, info)
    if h := curves(m, r, plan, spec, info):
        write_json(fc / "history.json", h)
    res = {"app": "CalculiX", "analysis": plan["analysis"], "nonlinear": plan["nonlinear"], "cells": plan["elements"], "nodes": plan["nodes"], "dof": plan["dof"], "cores": config.cores(), "elapsed": time.time() - t0, "converged": True, "reason": "求解完成", "transient": plan["analysis"] == "transient", "mode": "structure",
           "frames": [{"time": s["time"], "step": s["step"]} for s in r["steps"]], "reactions": d["forces"], "frequencies": d["modes"], "buckling": d["buckling"], "thickness": plan["thickness"], "prestress": plan.get("prestress", False)}
    write_json(fc / "run.json", res)
    emit({"time": end, "step": st["inc"], "end": end, "progress": 1.0, "residuals": {}, "monitors": {}, "elapsed": time.time() - t0, "final": True})
    return res


def sweep(fc, plan, k, say, job, line):
    """谐响应的第二步：用已经求好的模态扫频。取的阶数要盖过频段上限的 1.5 倍，不够就多求几阶。返回固有频率。"""
    f0, f1 = plan["frequency"]
    for _ in range(4):
        w = frd.read_dat(fc / f"{NAME}.dat")["modes"]
        if not w or max(w) >= 1.5 * f1 or len(w) < k or k >= 160:
            break
        k *= 2
        say(f"前 {len(w)} 阶只到 {max(w):.4g} Hz，改取 {k} 阶")
        (fc / f"{NAME}.inp").write_text(plan["_modal"](k), encoding="utf-8")
        run_ccx(fc, job=job, on_line=line)
    k = len(w) or k
    n = min(plan["points"], max(20, int(2.5e6 / max(plan["nodes"], 1))))     # 结果文件不要太大
    n = max(4, round(n / (sum(f0 < x < f1 for x in w) + 1)))
    say(f"扫频 {f0:.4g}～{f1:.4g} Hz，用前 {k} 阶模态")
    (fc / f"{NAME}.inp").write_text(plan["_sweep"](k, n), encoding="utf-8")
    run_ccx(fc, job=job, on_line=line)
    config.remove(fc / f"{NAME}.eig")
    return w


def combine(s):
    """谐响应的实部和虚部：记下每个节点的振幅，场取总位移最大的那一刻（同一相位，应力和位移对得上）。"""
    a, b = (np.nan_to_num(s[k].astype(float)) if k in s else np.zeros_like(s["U"], float) for k in ("U", "Ui"))
    p, q, c = (a * a).sum(1), (b * b).sum(1), (a * b).sum(1)
    s["amp"] = np.sqrt((p + q) / 2 + np.sqrt(((p - q) / 2) ** 2 + c**2))
    s["ampc"] = np.hypot(a, b)
    f = 0.5 * math.atan2(2 * c.sum(), p.sum() - q.sum())
    for k in ("U", "S"):
        if k in s and k + "i" in s:
            s[k] = s[k] * math.cos(f) + s.pop(k + "i") * math.sin(f)
    if s["U"].size and np.nansum(s["U"][np.nanargmax(s["amp"])]) < 0:       # 正负号没有意义，让最大处朝正向，各频率之间连贯
        for k in ("U", "S"):
            if k in s:
                s[k] = -s[k]


def curves(m, r, plan, spec, info):
    """随时间、频率或载荷变化的曲线：最大位移、最大应力、监测点的位移。界面、报告和摘要都从 history.json 读。"""
    fr, an = [s for s in r["steps"] if "U" in s], plan["analysis"]
    if an in ("modal", "buckling") or len(fr) < 2:
        return None
    x, k = {"transient": (("时间", "s"), 1.0), "harmonic": (("频率", "Hz"), 1.0)}.get(an, (("载荷", "%"), 100 / fr[-1]["time"]))
    n, ids = len(m.points), r["nodes"]
    mag = lambda s: s["amp"] if "amp" in s else np.linalg.norm(np.nan_to_num(s["U"][:, :3]), axis=1)
    M = {"max.D": [[s["time"] * k, float(mag(s).max())] for s in fr]}
    if all("S" in s for s in fr):
        M["max.S"] = [[s["time"] * k, float(frd.mises(np.nan_to_num(s["S"])).max())] for s in fr]
    row = {int(v): i for i, v in enumerate(ids)}
    two = info["dim"] != "3d"
    for name, p in (spec["monitor"].get("probes") or {}).items():
        d = np.linalg.norm((m.points - np.array(p, float) * info["scale"])[:, : 2 if two else 3], axis=1)
        i = row.get(int(d.argmin()) + 1)
        if i is None:
            continue
        ax = [1, 0] if m.swap else [0, 1] if two else [0, 1, 2]
        M[f"{name}.D"] = [[s["time"] * k, float(mag(s)[i])] for s in fr]
        for c, j in zip("xyz", ax):
            M[f"{name}.D{c}"] = [[s["time"] * k, float((s["ampc"] if "ampc" in s else s["U"])[i, j])] for s in fr]
    return {"x": {"label": x[0], "unit": x[1]}, "monitors": M}


def save(path, m, r, plan, info):
    """结果存成 npz：节点场按时刻堆叠。"""
    n = len(m.points)
    ids = r["nodes"] - 1
    keep = ids < n
    D = {"points": m.points, "times": np.array([s["time"] for s in r["steps"]])}
    for i, c in enumerate(m.cells):
        D[f"cell_{i}_{c['type']}"] = c["nodes"]
    D["bodies"] = np.array([c["body"] for c in m.cells])
    for k, (nm, fs) in enumerate(m.faces.items()):
        for ty, q in fs:
            key = f"face_{ty}_{nm}"
            D[key] = np.concatenate([D[key], q]) if key in D else q
    fr = [s for s in r["steps"] if "U" in s]
    for f in ("U", "S", "E", "T", "RF", "PEEQ", "ERR"):
        q = [s[f] for s in fr if f in s]
        if len(q) == len(fr):
            a = np.zeros((len(q), n, q[0].shape[1]), np.float32)
            for i, x in enumerate(q):
                if m.swap and f in ("U", "RF", "S", "E"):             # 轴对称：换回 X 是轴、Y 是半径
                    x = x[:, [1, 0, 2, 3, 5, 4][:x.shape[1]]]
                a[i, ids[keep]] = x[keep]
            D[f] = a
    D["frame_time"] = np.array([s["time"] for s in fr])
    if all("amp" in s for s in fr):
        D["amp"] = np.array([s["amp"].max() for s in fr])
    np.savez(path, **D)
