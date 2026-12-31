"""运行 OpenFOAM：并行分区、启动、监测残差和物理量、判断收敛、合并结果。"""
from __future__ import annotations

import math
import re
import time
from collections import defaultdict
from pathlib import Path

import numpy as np

from .. import config, spec as S
from ..config import SimError, read_json, write_json
from . import case as C
from . import runtime
from .files import write_dict

RES = re.compile(r"Solving for (\S+), Initial residual = ([\d.eE+-]+|nan|-nan), Final residual = ([\d.eE+-]+|nan|-nan), No Iterations (\d+)")


class Diverged(SimError):
    """流场发散。流固耦合遇到时会退一步重来。"""


class Watch:
    """边算边读：残差来自屏幕输出，监测量来自 postProcessing 里的表格。"""

    def __init__(self, fc: Path, plan: dict, spec: dict, emit):
        self.fc, self.plan, self.spec, self.emit = fc, plan, spec, emit
        self.t, self.step, self.region = 0.0, 0, ""
        self.res, self.cur = defaultdict(list), {}
        self.mon, self.pos = defaultdict(list), {}
        self.last, self.t0, self.co, self.dt = 0.0, time.time(), None, None
        self.bad, self.first = 0, []
        e = next(iter((spec.get("_re") or {}).values()), None) or {}
        self.rate = max(float(e.get("U") or 0), float(e.get("Ub") or 0)) / max(float(e.get("L") or 0), 1e-12) if e.get("L") else 0.0      # 速度除以尺寸，用来衡量连续性误差大不大
        self.fluids = {b for b, m in spec["_mat"].items() if m.get("phase") in ("gas", "liquid")}
        self.k = plan.get("whole", 1.0)
        self.rho = plan["rho"] if plan["mode"] == "inc" else 1.0      # 不可压求解器里的 p 是压力除以密度，换回帕

    def line(self, s: str):
        if s.startswith("Time = "):
            try:
                self.t = float(s[7:].rstrip("s "))
            except ValueError:
                return
            self.step += 1
            self.region = ""
        elif s.startswith("Solving for ") and "region" in s:
            self.region = s.split()[-1]
        elif s.startswith("diagonal:"):                               # 显式推进的量没有残差
            return
        elif m := RES.search(s):
            if m[1] == "Uz" and self.plan.get("dim") == "axi":        # 轴对称里的周向分量恒为零，它的残差没有意义
                return
            k = (self.region + "." if self.region else "") + m[1]
            v = float(m[2])
            if math.isnan(v):
                self.bad += 1
            self.cur.setdefault(k, v)                                 # 每步只记第一次的初始残差
        elif s.startswith("Courant Number") or "Courant Number mean" in s:
            m = re.search(r"max: ([\d.eE+-]+)", s)
            self.co = float(m[1]) if m else None
        elif s.startswith("time step continuity errors"):             # 正常时越来越小；一路涨到离谱就是发散了
            m = re.search(r"sum local = ([^\s,]+)", s)
            v = float(m[1]) if m and re.fullmatch(r"-?[\d.]+(e[+-]?\d+)?|-?nan|-?inf", m[1]) else 0.0
            if self.rate and not v < 1e8 * self.rate * (self.dt or 1.0):      # 开头几步就失控：不能把离谱的数当成正常大小记下来。大到这个地步，连着两步就能断定
                self.bad += 2
            elif len(self.first) < 10:
                self.first.append(v if math.isfinite(v) else 0.0)
            elif not v < 1e5 * max(max(self.first), 1e-3 * self.rate * (self.dt or 1.0), 1e-12):
                self.bad += 1
        elif s.startswith("deltaT = "):
            self.dt = float(s[9:])
        elif s.startswith("ExecutionTime"):
            for k, v in self.cur.items():
                self.res[k].append((self.t, v))
            self.cur = {}
            if time.time() - self.last > 0.7:
                self.flush()

    def flush(self, final=False):
        self.last = time.time()
        self.read()
        end = self.spec["time"]["end"] if self.plan["transient"] else self.spec["run"]["iterations"]
        self.emit({"time": self.t, "step": self.step, "end": end, "progress": min(self.t / end, 1.0) if end else 0, "residuals": {k: v[-1][1] for k, v in self.res.items() if v}, "monitors": {k: v[-1][1] for k, v in self.mon.items() if v}, "co": self.co, "dt": self.dt, "elapsed": time.time() - self.t0, "final": final})

    def read(self):
        for f in self.fc.glob("postProcessing/**/*.dat"):
            rel = f.relative_to(self.fc / "postProcessing")
            name = rel.parts[0] if not self.plan["regions"] or rel.parts[0] not in self.plan["regions"] else rel.parts[1]
            self._table(f, name)
        for f in self.fc.glob("postProcessing/**/[pTU]"):
            if f.is_file() and any(q.endswith("probes") for q in f.parts):
                self._table(f, f"probe.{f.name}")
        for c in self.plan.get("coef") or []:                         # 升阻力系数
            n = c["name"]
            F = [self.mon.get(f"{n}.F{a}") for a in "xyz"]
            if not F[0]:
                continue
            for i in range(len(self.mon.get(f"{n}.Cd", [])), min(len(q) for q in F if q)):
                v = [q[i][1] if q else 0.0 for q in F]
                self.mon[f"{n}.Cd"].append((F[0][i][0], sum(a * b for a, b in zip(v, c["drag"])) / (c["q"] * c["area"])))
                self.mon[f"{n}.Cl"].append((F[0][i][0], sum(a * b for a, b in zip(v, c["lift"])) / (c["q"] * c["area"])))

    def _table(self, f, name):
        try:
            with open(f, "rb") as h:
                h.seek(self.pos.get(f, 0))
                b = h.read()
        except OSError:
            return
        n = b.rfind(b"\n") + 1
        self.pos[f] = self.pos.get(f, 0) + n
        kind = f.stem
        for ln in b[:n].decode("latin1").splitlines():
            if ln.startswith("#") or not ln.strip():
                continue
            v = ln.replace("(", " ").replace(")", " ").split()
            try:
                x = [float(q) for q in v]
            except ValueError:
                continue
            if kind == "force" or kind == "forces":
                axi = self.plan.get("dim") == "axi"                   # 轴对称只有轴向合力有意义
                for i, a in enumerate("x" if axi else "xy" if self.plan.get("dim") == "2d" else "xyz"):
                    self.mon[f"{name}.F{a}"].append((x[0], x[1 + i] * self.k))
                    if len(x) >= 10:
                        self.mon[f"{name}.Fp{a}"].append((x[0], x[4 + i] * self.k))
            elif kind == "moment":
                if self.plan.get("dim") != "axi":
                    for i, a in enumerate("xyz"):
                        if self.plan.get("dim") == "3d" or a == "z":
                            self.mon[f"{name}.M{a}"].append((x[0], x[1 + i] * self.k))
            elif kind.startswith(("yPlus", "wallShearStress", "wallHeatFlux")):
                continue
            elif name.startswith("probe."):
                f_, P = name[6:], self.plan.get("probes") or []
                y = [float(np.linalg.norm(x[1 + 3 * i:4 + 3 * i])) for i in range((len(x) - 1) // 3)] if f_ == "U" else x[1:]
                for i, q in enumerate(y):
                    if abs(q) < 1e100:                                # 不在这个区域里的点是一个极大的数
                        self.mon[f"{P[i] if i < len(P) else f'P{i + 1}'}.{f_}"].append((x[0], q * (self.rho if f_ == "p" else 1.0)))
            else:
                self.mon[name].append((x[0], x[-1] * (self.k * self.rho if name.endswith(".flow") else self.k if name.endswith(".Q") else self.rho if name.endswith(".p") else 1.0)))

    # ---- 稳态是否已经不变了
    def settled(self):
        """稳态是否算够了。返回 (是否, (波动最大的监测量, 相对波动))。

        两种情况算够：最近一段里各监测量都不变了；或者围绕平均值小幅波动、平均值不再变（有分离涡的流动常见）。
        """
        n = max(10 if self.plan.get("frozen") else 40, min(self.step // 4, 200))      # 只看最近几步会上当：温度的误差像波一样顺着流动往下游传，经过波峰时看起来也不变
        self.wobble = False
        if self.plan["transient"] or self.step < max(2.5 * n, self.plan.get("least") or 0):
            return False, None
        t1, t0 = self.t - n, self.t - 2 * n
        W, V = {}, {}
        for k, v in self.mon.items():
            g = k.rsplit(".", 1)[-1]
            if g[0] == "M" or g.startswith("Fp") or g == "Tmin" or g == "Tmax" and k.split(".")[0] in self.fluids:
                continue                                              # 力矩、流体里的单点极值不参与判断
            if self.spec["physics"] == "heat" and "wallForce" in k:
                continue                                              # 传热问题看温度、热流、流量和压降
            a = [x[1] for x in v if x[0] > t1]
            b = [x[1] for x in v if t0 < x[0] <= t1]
            if len(a) >= 5 and len(b) >= 3:
                W[k], V[k] = np.array(a), np.array(b)
        if not W:
            return False, None
        big = {}
        fam = lambda k: ("F", k.rsplit(".", 1)[0]) if ".F" in k else ("T", "") if ".T" in k or k[0] == "T" else ("Q", "") if k.endswith(".Q") else (k.rsplit(".", 1)[-1], k.split(".")[0] if len(self.plan["regions"]) else "")
        for k, a in W.items():
            f = fam(k)
            big[f] = max(big.get(f, 0.0), float(abs(a - self._pref()).max() if f[0] == "p" else abs(a).max()))
        T = [a for k, a in W.items() if fam(k)[0] == "T"]
        if T:
            big[("T", "")] = max(max(a.max() for a in T) - min(a.min() for a in T), 0.1)
        keys = [k for k in W if big[fam(k)] > 1e-15]
        osc = {k: float(np.ptp(W[k])) / big[fam(k)] for k in keys}
        drift = {k: abs(float(W[k].mean() - V[k].mean())) / big[fam(k)] for k in keys}
        worst = max(osc.items(), key=lambda x: x[1], default=("", 1.0))
        tol = float(self.spec["run"].get("monitor_tolerance", 5e-4))
        r = [v[-1][1] for k, v in self.res.items() if v and k.rsplit(".", 1)[-1] in ("p", "p_rgh")]
        rough = bool(r) and max(r) > 0.05 and not self.plan.get("still") and not self.plan.get("frozen")
        if worst[1] < tol and not rough:
            return True, worst
        self.wobble = not rough and self.step >= 200 and worst[1] < 0.1 and max(drift.values()) < 2 * tol and all(np.ptp(W[k]) <= 1.3 * np.ptp(V[k]) or osc[k] < tol for k in keys)
        self.window = 2 * n
        if not self.wobble and self.step >= 800 and worst[1] < 0.15 and not self.plan.get("frozen") and (not r or max(r) < 0.25):
            # 摆动不规则时，前后两个长窗口的平均值相差不到摆幅的六分之一（且不到 1%）、摆幅也不再长大，就算统计上稳定了
            m, ok = min(self.step // 3, 600), True
            for k in keys:
                a, b = (np.array([x[1] for x in self.mon[k] if self.t - (i + 1) * m < x[0] <= self.t - i * m]) for i in (0, 1))
                if len(a) < 10 or len(b) < 10:
                    ok = False
                    break
                p, s = float(np.ptp(b)), big[fam(k)]
                if abs(a.mean() - b.mean()) > max(2 * tol * s, min(0.01 * s, p / 6)) or np.ptp(a) > max(1.3 * p, tol * s):
                    ok = False
                    break
            self.wobble, self.window = ok, m if ok else self.window
        return self.wobble, worst

    def _pref(self):
        return self.spec["reference"]["pressure"] if self.plan["mode"] != "inc" else 0.0

    def history(self):
        thin = lambda v: v if len(v) <= 1500 else [v[i] for i in np.unique(np.linspace(0, len(v) - 1, 1500).astype(int))]
        return {"residuals": {k: thin(v) for k, v in self.res.items()}, "monitors": {k: thin(v) for k, v in self.mon.items()}}


def tidy(fc: Path, keep: int):
    """辐射算例在每个时刻都存下每条射线的强度，几十个场，很快就占满磁盘，后处理又用不到。只留最后几个时刻的，接着算的时候要用。"""
    for d in [fc, *fc.glob("processor*")]:
        for t in times(d)[:-keep]:
            for f in (d / t).glob("*/ILambda_*"):
                config.remove(f)


def launch(case: Path, spec: dict, plan: dict, emit=None, say=None, job=None, start=0.0, folder=None) -> dict:
    """运行写好的算例：分区、初始化、求解、合并。start 不为 0 时从那个时刻接着算。"""
    emit, say, job = emit or (lambda d: None), say or (lambda s: None), job or runtime.Job()
    fc = Path(folder) if folder else case / "计算"
    np_ = plan["np"] if runtime.foam().mpi else 1
    regs = plan["regions"]
    ar = ["-allRegions"] if regs else []
    config.remove(fc / "stop")
    if np_ > 1:
        for r in ["", *regs]:
            write_dict(fc, f"system/{r + '/' if r else ''}decomposeParDict", {"numberOfSubdomains": np_, "method": "scotch"})
        runtime.run(["decomposePar", *ar, "-force", *(["-latestTime"] if start else [])], fc, job=job)
    if plan["potential"] and not start:
        runtime.run(["potentialFoam", "-initialiseUBCs"], fc, np=np_, job=job, check=False)
    w = Watch(fc, plan, spec, emit)
    state, rays = {"reason": ""}, plan["transient"] and spec.get("radiation")

    def line(s):
        w.line(s)
        if s.startswith("ExecutionTime"):
            if rays and w.step % 20 == 0:
                tidy(fc, 2)
            if w.bad > 3:
                state["reason"] = "发散"
                job.stop()
            elif not plan["transient"] and w.step % (5 if plan.get("frozen") else 20) == 0:
                w.read()
                ok, _ = w.settled()
                if ok and not state["reason"]:
                    state["reason"] = "监测量围绕平均值小幅波动" if w.wobble else "监测量稳定"
                    (fc / "stop").write_text("")
            lim = spec["run"].get("time_limit")
            if lim and time.time() - w.t0 > float(lim) and not state["reason"]:
                state["reason"] = "到达时间上限"
                (fc / "stop").write_text("")
        elif "solution converged in" in s:
            state["reason"] = "残差达到要求"
    try:
        code, tail = runtime.run([plan["app"]], fc, np=np_, on_line=line, job=job, check=False)
    except runtime.Stopped:
        w.flush(True)
        write_json(fc / "history.json", w.history())
        if state["reason"] == "发散":
            raise Diverged(f"计算发散了（停在{f' t = {w.t:g} s' if plan['transient'] else f'第 {w.t:g} 步'}）。可以减小松弛系数或时间步，检查网格质量和边界条件") from None
        raise
    w.flush(True)
    write_json(fc / "history.json", w.history())
    if rays:
        tidy(fc, 1)
    if code:
        last = "、".join(f"{k} {v[-1][1]:.2g}" for k, v in list(w.res.items())[:6] if v and v[-1][1] == v[-1][1])
        why = runtime.explain(plan["app"], tail, code)
        raise (Diverged if "发散" in why else SimError)(why + (f"（停在 {'t=' if plan['transient'] else '第 '}{w.t:g}{' s' if plan['transient'] else ' 步'}{'，残差 ' + last if last else ''}）" if w.step else ""))
    if np_ > 1:
        say("合并各核的结果")
        runtime.run(["reconstructPar", *ar, *([] if plan["transient"] else ["-latestTime"])], fc, job=job)
        for p in fc.glob("processor*"):
            config.remove(p)
    stable, worst = w.settled()
    config.remove(fc / "stop")
    return {"app": plan["app"], "cells": plan["cells"], "cores": np_, "steps": w.step, "time": w.t, "elapsed": time.time() - w.t0, "transient": plan["transient"], "mode": plan["mode"], "rho": plan["rho"], "regions": regs,
            "reason": state["reason"] or ("算到结束时间" if plan["transient"] else "达到最大迭代数"), "converged": True if plan["transient"] else bool(state["reason"].startswith("监测量") or state["reason"] == "残差达到要求" or stable),
            "residuals": {k: v[-1][1] for k, v in w.res.items() if v}, "drift": {"name": worst[0], "change": float(worst[1])} if worst else None, "window": getattr(w, "window", None), "monitors": {k: v[-1][1] for k, v in w.mon.items() if v}}


def check_mesh(case):
    q = (read_json(case / "网格" / "info.json") or {}).get("quality") or {}
    bad = [f"{k}：{'；'.join(v.get('problems') or ['网格不可用'])}" for k, v in q.items() if not v.get("usable", True)]
    if bad:
        raise SimError("网格质量太差，不能计算。" + "　".join(bad))


def prepare(case, info, spec, job=None):
    """写算例文件，划分需要的单元区。"""
    check_mesh(case)
    plan = C.write(case, info, spec)
    fc = case / "计算"
    for r in plan["regions"] or [""]:
        if (fc / "system" / r / "topoSetDict").exists():
            runtime.run(["topoSet", *(["-region", r] if r else [])], fc, fc / f"log.topoSet{'.' + r if r else ''}", job=job)
    return plan


def solve(case: Path, info: dict, spec: dict, emit=None, say=None, job=None) -> dict:
    """写算例、运行、合并。返回运行情况。"""
    plan = prepare(case, info, spec, job)
    say, emit = say or (lambda s: None), emit or (lambda d: None)
    par = lambda p: f"{p['app']}，{p['cells']} 个单元" + (f"，{p['np']} 核并行" if p["np"] > 1 and runtime.foam().mpi else "")
    t0, flow = time.time(), {"flow_steps": 0, "flow_work": 0, "flow_elapsed": 0.0}
    for p in plan.get("warm") or []:                                  # 强制对流：先把流场算好
        from . import warm
        if (Path(p["folder"]) / "system" / "topoSetDict").exists():
            runtime.run(["topoSet"], Path(p["folder"]), job=job)
        say(f"先算{' ' + p['name'] + ' 的' if len(plan['warm']) > 1 else ''}流场：{par(p)}")
        r = launch(case, p["spec"], p, lambda d: emit({**d, "stage": "流场", "final": False}), say, job, folder=p["folder"])
        flow = {"flow_steps": flow["flow_steps"] + r["steps"], "flow_work": flow["flow_work"] + r["steps"] * r["cells"], "flow_elapsed": flow["flow_elapsed"] + r["elapsed"]}
        warm.carry(case / "计算", p, times(Path(p["folder"]))[-1])
        config.remove(p["folder"])
    if plan.get("warm"):
        say(("流场不受温度影响，固定下来算传热：" if plan["frozen"] else "再把流动和传热一起算：") + par(plan))
    else:
        say(par(plan))
    res = launch(case, spec, plan, emit, say, job)
    if flow["flow_steps"]:
        res.update(flow, frozen=plan["frozen"], elapsed=time.time() - t0)
    write_json(case / "计算" / "run.json", res)
    return res


def times(fc: Path):
    """已保存的时刻（字符串，按大小排）。"""
    return sorted((p.name for p in fc.iterdir() if p.is_dir() and C._is_time(p.name) and p.name != "0"), key=float) if fc.exists() else []
