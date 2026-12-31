"""流固耦合：OpenFOAM 算流体，CalculiX 算固体，这里负责来回传力和位移。

单向：流场算完，把压力和剪切力加到固体上。
双向稳态：流场 → 力 → 变形 → 流体网格跟着动 → 再算流场，直到变形不变。
双向瞬态：每个时间步里反复迭代到界面位移收敛（强耦合），再走下一步。
"""
from __future__ import annotations

import math
import re
import shutil
import time
from pathlib import Path

import numpy as np

from .. import config, spec as S
from ..ccx import case as CC
from ..ccx import frd
from ..ccx import solve as CS
from ..config import SimError, write_json
from ..foam import case as FC
from ..foam import runtime
from ..foam import solve as FS
from ..foam.files import Raw, read_field, read_list, read_mesh, write_dict, write_points, _split
from .couple import IQN, Surface
from .morph import Morph, quality

tn = lambda t: f"{t:.8g}"


class Fluid:
    """流体一侧：给界面位移，算一段，拿回界面上的力。"""

    def __init__(self, case: Path, info, spec, job, say):
        self.case, self.fc, self.info, self.spec, self.job, self.say = case, case / "计算", info, spec, job, say
        self.plan = FS.prepare(case, info, spec, job)
        self.tr = self.plan["transient"]
        self.M = read_mesh(self.fc / "constant" / "polyMesh")
        self.X = self.M["points"].copy()
        self.names = [n for n in self.M["patches"] if "_to_" in n]
        if not self.names:
            raise SimError("流体和固体没有接触面，不能耦合")
        off, lab = self.M["off"], self.M["lab"]
        self.pts = np.unique(np.concatenate([lab[off[p["start"]]:off[p["start"] + p["n"]]] for p in self._patches()]))
        self.faces = np.concatenate([np.arange(p["start"], p["start"] + p["n"]) for p in self._patches()])
        self.c0, _ = FC.face_geometry(self.M, self.faces)
        self.t = 1.0 if info["dim"] == "3d" else float(np.ptp(self.X[:, 2]))
        self.rho = self.plan["rho"]
        self.np = 1
        self.corr = FC.grade(case, next(b["name"] for b in info["bodies"] if b["kind"] == "fluid"))[1]

    def _patches(self):
        return [self.M["patches"][n] for n in self.names]

    def still(self):
        """不动的边界（二维的前后面除外）。"""
        return [n for n, q in self.M["patches"].items() if n not in self.names and q["type"] not in ("empty", "processor") and q["n"]]

    def motion(self, folder: Path):
        """瞬态的动网格设置：界面按给定位移走，其余边界不动，内部网格用拉普拉斯方程平滑过渡，贴壁薄层再修正一次。"""
        rest = self.still()
        write_dict(folder, "constant/dynamicMeshDict", {"dynamicFvMesh": "dynamicMotionSolverFvMesh", "motionSolverLibs": Raw("(fvMotionSolvers);"), "motionSolver": "displacementLaplacian", "displacementLaplacianCoeffs": {"diffusivity": Raw(f"quadratic inverseDistance ({' '.join(self.names)});"), **({"interpolation": Raw(f"patchCorrected (({' '.join(self.names)}) ({' '.join(rest)}));")} if rest else {})}})
        self.displace(folder, "0", np.zeros((len(self.pts), 3)))

    def average(self):
        """稳态耦合：每轮后半段的压力和剪切力取平均，写进 pMean、wallShearStressMean。"""
        p = self.fc / "system" / "controlDict"
        t = p.read_text(encoding="utf-8")
        t = re.sub(r"(wallShearStress\s*\{[^}]*?executeControl\s+)writeTime;", r"\1timeStep;", t, count=1)
        i = t.rindex("}")
        one = "{ mean on; prime2Mean off; base time; }"
        p.write_text(t[:i] + f"""    interfaceMean
    {{
        type            fieldAverage;
        libs            (fieldFunctionObjects);
        executeControl  timeStep;
        writeControl    writeTime;
        restartOnRestart yes;
        timeStart       0;
        log             no;
        fields          ( p {one} wallShearStress {one} );
    }}
}}
""", encoding="utf-8", newline="\n")

    def suit(self, angle):
        """网格变形后换成适合它的离散格式：沿用原始网格的格式，变形大了会发散。"""
        (nc, corr), old = FC.fix(angle), self.corr
        if corr == old:
            return
        self.corr = corr
        relax = (r"(relaxationFactors\s*\{\s*fields\s*\{\s*p\s+)[\d.]+;", f"{FC.methods(self.spec, corr=corr)['relax']['p']:g}")
        for f, r in (("fvSchemes", ((r"(laplacianSchemes\s*\{[^}]*?default\s+Gauss linear )" + re.escape(old) + ";", corr), (r"(snGradSchemes\s*\{[^}]*?default\s+)" + re.escape(old) + ";", corr))),
                     ("fvSolution", (*(() if "non_orthogonal" in self.spec["numerics"] else ((r"(SIMPLE\s*\{[^}]*?nNonOrthogonalCorrectors\s+)\d+;", str(nc)),)), relax))):
            p = self.fc / "system" / f
            t = p.read_text(encoding="utf-8")
            for a, b in r:
                t = re.sub(a, lambda m, b=b: m[1] + b + ";", t, count=1)
            p.write_text(t, encoding="utf-8", newline="\n")

    def displace(self, folder: Path, t, disp):
        """把界面位移（相对初始网格，与 self.pts 对应）写进时刻 t 的 pointDisplacement。并行时写到各分区。"""
        G = np.zeros((len(self.X), 3))
        G[self.pts] = disp
        parts = [(folder, self.M, np.arange(len(self.X)))] if self.np == 1 else [(folder / f"processor{i}", m, pa) for i, (_, pa, m) in enumerate(self.parts())]
        for d, m, pa in parts:
            bc = {'"proc.*"': {"type": "processor", "value": Raw("uniform (0 0 0);")}} if self.np > 1 else {}
            for n, q in m["patches"].items():
                ty = q["type"]
                if ty == "processor":
                    continue
                if n in self.names and q["n"]:
                    lab = m["lab"][m["off"][q["start"]]:m["off"][q["start"] + q["n"]]]
                    u, k = np.unique(lab, return_index=True)          # OpenFOAM 按首次出现的顺序给边界点编号
                    v = G[pa[u[np.argsort(k)]]]
                    bc[n] = {"type": "fixedValue", "value": Raw(f"nonuniform List<vector>\n{len(v)}\n(\n" + "\n".join(f"({x:.12g} {y:.12g} {z:.12g})" for x, y, z in v) + "\n);")}
                else:
                    bc[n] = {"type": ty} if ty in ("empty", "wedge", "symmetry", "symmetryPlane", "cyclicAMI") else {"type": "fixedValue", "value": Raw("uniform (0 0 0);")}
            write_dict(d, f"{t}/pointDisplacement", {"dimensions": Raw("[0 1 0 0 0 0 0];"), "internalField": Raw("uniform (0 0 0);"), "boundaryField": bc}, "pointVectorField")

    def parts(self):
        """各分区的网格和编号对应：[(面编号, 点编号, 网格)]。"""
        if not hasattr(self, "pm"):
            self.pm = []
            for i in range(self.np):
                d = self.fc / f"processor{i}" / "constant" / "polyMesh"
                self.pm.append((_labels(d / "faceProcAddressing"), _labels(d / "pointProcAddressing"), read_mesh(d)))
            self.gi = np.full(len(self.M["owner"]), -1)
            self.gi[self.faces] = np.arange(len(self.faces))
        return self.pm

    def load(self, folder: Path, points):
        """界面各面上流体对固体的力（N，整个三维网格厚度），和面心。"""
        p, w = np.zeros(len(self.faces)), np.zeros((len(self.faces), 3))
        k = 0
        m = "Mean" if (folder / "pMean").exists() else ""             # 有平均场就用平均场：尾流来回摆时，最后一步的瞬时力不可靠
        pi, pb = read_field(folder / f"p{m}")
        wb = read_field(folder / f"wallShearStress{m}")[1] if (folder / f"wallShearStress{m}").exists() else {}
        for n in self.names:
            q = self.M["patches"][n]
            s = slice(k, k + q["n"])
            v = pb.get(n)
            if v is None or v.shape[0] != q["n"]:
                v = (pi if pi.shape[0] > 1 else np.full(int(self.M["owner"].max()) + 1, pi[0]))[self.M["owner"][q["start"]:q["start"] + q["n"]]]
            p[s] = v
            if wb.get(n) is not None and wb[n].ndim == 2:
                w[s] = wb[n]
            k += q["n"]
        c, A = FC.face_geometry({**self.M, "points": points}, self.faces)
        r = 1.0 if self.plan["mode"] == "comp" else self.rho
        pr = self.spec["reference"]["pressure"] if self.plan["mode"] == "comp" else 0.0
        return r * ((p - pr)[:, None] * A - w * np.linalg.norm(A, axis=1)[:, None]) / self.t, c


class Solid:
    """固体一侧：给节点力，算位移。"""

    def __init__(self, case: Path, info, spec):
        self.m = CC.Mesh(case, info)
        self.dir = case / "计算" / "固体"
        config.remove(self.dir)
        self.dir.mkdir(parents=True)
        self.spec, self.info = spec, info
        self.st = spec["structure"]
        self.nl = bool(self.st.get("nonlinear"))
        self.plan = CC.write(case, info, {**spec, "structure": {**self.st, "analysis": "static"}}, None, mesh=self.m)
        self.head, self.loads = self.plan["_head"], self.plan["_loads"]
        self.two = ", OUTPUT=2D" if info["dim"] != "3d" else ""
        self.dofs = 3 if info["dim"] == "3d" else 2
        self.k = CC.thickness(info, spec) if info["dim"] == "2d" else 1.0

    def force(self, F):
        i, j = np.nonzero(np.abs(F[:, :self.dofs]) > 0)
        return "*CLOAD, OP=NEW\n" + "\n".join(f"{a + 1}, {b + 1}, {F[a, b] * self.k:.10g}" for a, b in zip(i, j)) + "\n" if len(i) else ""

    def out(self, full):
        return f"*NODE FILE{self.two}\nU" + ("\n*EL FILE" + self.two + "\nS, E" if full else "") + "\n"

    def run(self, name, deck, job):
        with open(self.dir / f"{name}.inp", "w", encoding="utf-8", newline="\n") as f:
            f.write(deck)
        CS.run_ccx(self.dir, name, job)
        r = frd.read(self.dir / f"{name}.frd")
        s = r["steps"][-1]
        n = len(self.m.points)
        ids = r["nodes"] - 1
        out = {}
        for k in ("U", "S", "E"):
            if k in s:
                a = np.zeros((n, s[k].shape[1]))
                a[ids[ids < n]] = s[k][ids < n]
                out[k] = a
        return out

    def static(self, F, job, full=False):
        ge = ", NLGEOM, INC=2000\n*STATIC\n0.5, 1.0, 1e-8, 1.0\n" if self.nl else "\n*STATIC\n"
        return self.run("static", self.head + "*STEP" + ge + self.force(F) + self.loads + "\n" + self.out(full) + "*END STEP\n", job)

    def dynamic(self, n, dt, F, job, full=False):
        """第 n 个时间步（从 1 开始）。从上一步的重启文件接着算，同一步可以反复算。"""
        name = "step"
        a = self.st.get("alpha", -0.05)
        d = ("" if n == 1 else f"*RESTART, READ, STEP={n - 1}\n") + (self.head if n == 1 else "")
        if n > 1:
            shutil.copyfile(self.dir / "last.rout", self.dir / f"{name}.rin")
        d += f"*STEP{', NLGEOM' if self.nl else ''}, INC=1000\n*DYNAMIC, DIRECT, ALPHA={a}\n{dt:.10g}, {dt:.10g}\n" + self.force(F) + (self.loads + "\n" if n == 1 else "") + "*RESTART, WRITE, FREQUENCY=1\n" + self.out(full) + "*END STEP\n"
        return self.run(name, d, job)

    def accept(self):
        shutil.move(self.dir / "step.rout", self.dir / "last.rout")


def check(surface, X, what):
    g = surface.gap
    L = np.ptp(X, axis=0).max()
    if g > 0.05 * max(L, 1e-12):
        raise SimError(f"流体和固体的界面对不上（{what}最大相差 {g:.3g} m）")


def solve(case: Path, info: dict, spec: dict, emit=None, say=None, job=None) -> dict:
    emit, say, job = emit or (lambda d: None), say or (lambda s: None), job or runtime.Job()
    t0 = time.time()
    f = spec["fsi"]
    tr = spec["time"]["mode"] == "transient"
    if f["mode"] == "one-way":
        res = _oneway(case, info, spec, emit, say, job)
    elif tr:
        res = _transient(case, info, spec, emit, say, job)
    else:
        res = _steady(case, info, spec, emit, say, job)
    res.update(elapsed=time.time() - t0, app="OpenFOAM + CalculiX", coupling=f["mode"])
    write_json(case / "计算" / "run.json", res)
    return res


def _save(case, solid, frames, times, extra=None):
    """固体结果存成和结构分析一样的格式。"""
    m = solid.m
    D = {"points": m.points, "frame_time": np.array(times, float), "times": np.array(times, float), "bodies": np.array([c["body"] for c in m.cells])}
    for i, c in enumerate(m.cells):
        D[f"cell_{i}_{c['type']}"] = c["nodes"]
    for nm, fs in m.faces.items():
        for ty, q in fs:
            key = f"face_{ty}_{nm}"
            D[key] = np.concatenate([D[key], q]) if key in D else q
    for k in ("U", "S", "E"):
        if all(k in x for x in frames):
            D[k] = np.array([x[k] for x in frames], np.float32)
    np.savez(case / "计算" / "structure.npz", **D)


def _oneway(case, info, spec, emit, say, job):
    say("先算流场")
    r = FS.solve(case, info, spec, emit, say, job)
    hist = (case / "计算" / "history.json").read_text(encoding="utf-8")
    fl = Fluid.__new__(Fluid)                                         # 流场已经算好，只借用读力的部分
    fl.fc, fl.info, fl.spec = case / "计算", info, spec
    fl.M = read_mesh(fl.fc / "constant" / "polyMesh")
    fl.names = [n for n in fl.M["patches"] if "_to_" in n]
    fl.faces = np.concatenate([np.arange(p["start"], p["start"] + p["n"]) for p in fl._patches()])
    fl.t = 1.0 if info["dim"] == "3d" else float(np.ptp(fl.M["points"][:, 2]))
    fl.plan, fl.rho = {"mode": r["mode"]}, r["rho"]
    so = Solid(case, info, spec)
    su = Surface(so.m, fl.names)
    ts = FS.times(fl.fc)
    frames, H = [], None
    for t in (ts if r["transient"] else ts[-1:]):
        F, c = fl.load(fl.fc / t, fl.M["points"])
        if H is None:
            H = su.weights(c)
            check(su, c, "面心")
        say(f"把流体载荷加到固体上：合力 {np.round(F.sum(0), 6).tolist()} N{'（每米厚度）' if info['dim'] == '2d' else ''}" + (f"，t = {t} s" if r["transient"] else ""))
        frames.append(so.static(H.T @ F, job, full=True))
    _save(case, so, frames, [float(t) if r["transient"] else 1.0 for t in (ts if r["transient"] else ts[-1:])])
    (case / "计算" / "history.json").write_text(hist, encoding="utf-8")
    return {**r, "mode": r["mode"], "structure": {"elements": so.m.count, "nodes": len(so.m.points)}, "load": F.sum(0).tolist()}


def _monitors(H, t, F, U, so, pr):
    """记下这一刻的合力和位移。位移的名字以 D 开头，和流场里的速度 U 分开。pr 是固体上的监测点；没指定时跟踪位移最大的点。"""
    ax = "xyz" if so.info["dim"] == "3d" else "xy"
    for a, v in zip(ax, F.sum(0)):
        H.setdefault(f"interface.F{a}", []).append((t, float(v)))
    i = H.setdefault("_tip", int(np.argmax(np.linalg.norm(U, axis=1))))
    for n, w in (pr or {"tip": {i: 1.0}}).items():
        d = sum(U[j] * v for j, v in w.items())
        for k, a in enumerate(ax):
            H.setdefault(f"{n}.D{a}", []).append((t, float(d[k])))
    H.setdefault("max.D", []).append((t, float(np.linalg.norm(U, axis=1).max())))


SIMPLEX = {(2, 3): [(0, 1, 2)], (2, 4): [(0, 1, 2), (0, 2, 3)], (3, 4): [(0, 1, 2, 3)], (3, 6): [(0, 1, 2, 3), (1, 2, 3, 4), (2, 3, 4, 5)], (3, 8): [(0, 1, 3, 4), (1, 2, 3, 6), (1, 3, 4, 6), (1, 4, 5, 6), (3, 4, 6, 7)]}


def _probes(so, spec):
    """监测点分给固体还是流体。落在固体里的记位移，返回 {名字: {节点: 权重}}；其余的留给流场。"""
    pr, mine, k = spec["monitor"].get("probes") or {}, {}, 3 if so.info["dim"] == "3d" else 2
    for name, p in pr.items():
        p = np.array(p, float)[:k] * so.info["scale"]
        for c in so.m.cells:
            for q in SIMPLEX[k, CC.CORNERS[c["type"]]]:
                n = c["nodes"][:, list(q)]
                T = so.m.points[n][:, :, :k]
                A = np.swapaxes(T[:, 1:] - T[:, :1], 1, 2)
                good = np.abs(np.linalg.det(A)) > 0
                w = np.full((len(n), k), -1.0)
                w[good] = np.linalg.solve(A[good], (p - T[good, 0])[:, :, None])[:, :, 0]
                w = np.column_stack([1 - w.sum(1), w])
                i = int(w.min(1).argmax())
                if w[i].min() > -0.02 and w[i].min() > mine.get(name, (-1,))[0]:
                    mine[name] = float(w[i].min()), {int(j): float(v) for j, v in zip(n[i], w[i])}
    if mine:
        spec = {**spec, "monitor": {**spec["monitor"], "probes": {n: p for n, p in pr.items() if n not in mine}}}
    return spec, {n: w for n, (_, w) in mine.items()}


def _transient(case, info, spec, emit, say, job):
    tm = spec["time"]
    dt = S.num(spec["fsi"].get("coupling_dt") or tm["dt"] or tm["end"] / 200, "time.dt")
    N = int(round(tm["end"] / dt))
    every = max(1, round(N / tm["save"]))
    tol, kmax = S.num(spec["fsi"].get("tolerance", 1e-3)), int(spec["fsi"].get("iterations", 20))
    spec = {**spec, "numerics": {**spec["numerics"], "ddt": "Euler", "outer": spec["numerics"].get("outer", 20)}}
    so = Solid(case, info, spec)
    spec, pr = _probes(so, spec)
    fl = Fluid(case, info, spec, job, say)
    fc = fl.fc
    fl.motion(fc)
    su = Surface(so.m, fl.names)
    Hf = su.weights(fl.c0)
    check(su, fl.c0, "面心")
    Hp = su.weights(fl.X[fl.pts])
    nodes = su.nodes
    cells = fl.plan["cells"]
    fl.np = FC._cores(case, spec, cells) if runtime.foam().mpi else 1
    fn = {"wallShearStress": {"type": "wallShearStress", "libs": ["fieldFunctionObjects"], "executeControl": "writeTime", "writeControl": "writeTime", "log": False, "patches": fl.names}}
    ctl = lambda a, b: write_dict(fc, "system/controlDict", {"application": "pimpleFoam", "startFrom": "startTime", "startTime": Raw(tn(a) + ";"), "stopAt": "endTime", "endTime": Raw(tn(b) + ";"), "deltaT": dt, "writeControl": "timeStep", "writeInterval": 1, "purgeWrite": 0, "writeFormat": "binary", "writePrecision": 12, "timeFormat": "general", "timePrecision": 8, "runTimeModifiable": False, "adjustTimeStep": False, "maxCo": 1e3, "functions": fn})
    ctl(0, dt)
    say(f"双向耦合：流体 {cells} 个单元{f'（{fl.np} 核）' if fl.np > 1 else ''}，固体 {so.m.count} 个单元，{N} 个时间步，每步 {dt:g} s")
    if fl.np > 1:
        write_dict(fc, "system/decomposeParDict", {"numberOfSubdomains": fl.np, "method": "scotch"})
        runtime.run(["decomposePar", "-force"], fc, job=job)
    if fl.plan["potential"] and spec["numerics"].get("potential_init", True) and not any(isinstance(b.get("velocity"), dict) for b in spec["boundaries"].values()):
        runtime.run(["potentialFoam", "-initialiseUBCs"], fc, np=fl.np, job=job, check=False)
    n0 = len(so.m.points)
    past = [np.zeros((n0, 3))] * 3                                    # 前三步的位移
    qn = IQN(float(spec["fsi"].get("relaxation", 0.4)))
    H, res, frames, ft = {}, {}, [{"U": np.zeros((n0, 3)), "S": np.zeros((n0, 6)), "E": np.zeros((n0, 6))}], [0.0]
    began, its, last = time.time(), [], 0.0
    lim = spec["run"].get("time_limit")
    scale = 1e-12
    for n in range(1, N + 1):
        a, b = (n - 1) * dt, n * dt
        x = (past[0] if n == 1 else 2 * past[0] - past[1] if n == 2 else 2.5 * past[0] - 2 * past[1] + 0.5 * past[2])[nodes].ravel()
        ctl(a, b)
        ok = False
        for k in range(kmax):
            U = np.zeros((n0, 3))
            U[nodes] = x.reshape(-1, 3)
            fl.displace(fc, tn(a), Hp @ U)
            for d in [fc] + list(fc.glob("processor*")):
                config.remove(d / tn(b))
            code, tail = runtime.run(["pimpleFoam"], fc, np=fl.np, job=job, check=False)
            if code:
                raise SimError(runtime.explain("pimpleFoam", tail, code) + f"（t = {b:g} s，第 {k + 1} 次耦合迭代）。可以减小 time.dt")
            F, pts = _read_step(fl, tn(b))
            if not np.isfinite(F).all():
                raise SimError(f"流场在 t = {b:g} s 发散了。可以减小 time.dt 或检查网格")
            r = so.dynamic(n, dt, Hf.T @ F, job)
            y = r["U"][nodes].ravel()
            scale = max(scale, np.linalg.norm(y) / math.sqrt(len(y)))
            err = np.linalg.norm(y - x) / math.sqrt(len(y)) / scale
            res.setdefault("coupling", []).append((b, float(max(err, 1e-16))))
            if err < tol:
                ok = True
                break
            x = qn.next(x, y)
            job.check()
        its.append(k + 1)
        if ok and k == 0:                                            # 一次就收敛，也记一下
            qn.r.append(y - x), qn.y.append(y)
        qn.done()
        if not ok:
            say(f"t = {b:g} s：{kmax} 次迭代后界面还差 {err:.2g}，接着往下算")
        if n % every == 0 or n == N:                                  # 存这一帧，顺便算应力
            r = so.dynamic(n, dt, Hf.T @ F, job, full=True)
            frames.append(r)
            ft.append(b)
        so.accept()
        past = [r["U"], past[0], past[1]]
        _monitors(H, b, F, r["U"], so, pr)
        for d in [fc] + list(fc.glob("processor*")):                  # 不需要的中间时刻删掉
            if (n - 1) % every and n > 1:
                config.remove(d / tn(a))
        if time.time() - last > 0.7 or n == N:
            last = time.time()
            emit({"time": b, "step": n, "end": tm["end"], "progress": n / N, "residuals": {"coupling": res["coupling"][-1][1]}, "monitors": {q: v[-1][1] for q, v in H.items() if q[0] != "_"}, "iterations": k + 1, "elapsed": time.time() - began, "final": n == N})
            write_json(fc / "history.json", {"residuals": res, "monitors": {q: v for q, v in H.items() if q[0] != "_"}})
        if lim and time.time() - began > float(lim):
            say("到达时间上限，停在这里")
            break
    if fl.np > 1:
        say("合并各核的结果")
        runtime.run(["reconstructPar", "-newTimes"], fc, job=job)
        for d in fc.glob("processor*"):
            config.remove(d)
    _save(case, so, frames, ft)
    write_json(fc / "history.json", {"residuals": res, "monitors": {q: v for q, v in H.items() if q[0] != "_"}})
    for f in so.dir.glob("*"):
        config.remove(f)
    return {"cells": cells, "cores": fl.np, "steps": n, "time": b, "transient": True, "moving": True, "mode": fl.plan["mode"], "rho": fl.rho, "regions": [], "converged": True, "reason": "算到结束时间" if n == N else "到达时间上限", "iterations_per_step": float(np.mean(its)), "structure": {"elements": so.m.count, "nodes": n0}, "tip_node": H["_tip"], "dt": dt}


def _read_step(fl: Fluid, t):
    """读这个时刻界面上的力和网格点（并行时从各核的文件夹里拼起来）。"""
    fc = fl.fc
    if fl.np == 1:
        pts = _points(fc / t / "polyMesh" / "points") if (fc / t / "polyMesh" / "points").exists() else fl.X
        F, _ = fl.load(fc / t, pts)
        return F, pts
    P, p, w = fl.X.copy(), np.zeros(len(fl.faces)), np.zeros((len(fl.faces), 3))
    for i, (fa, pa, m) in enumerate(fl.parts()):
        d = fc / f"processor{i}" / t
        if (d / "polyMesh" / "points").exists():
            P[pa] = _points(d / "polyMesh" / "points")
        pi, pb = read_field(d / "p")
        wb = read_field(d / "wallShearStress")[1]
        for n in fl.names:
            q = m["patches"].get(n)
            if not q or not q["n"]:
                continue
            j = fl.gi[np.abs(fa[q["start"]:q["start"] + q["n"]]) - 1]
            v = pb.get(n)
            p[j] = v if v is not None and len(v) == q["n"] else pi[m["owner"][q["start"]:q["start"] + q["n"]]]
            if wb.get(n) is not None and wb[n].ndim == 2:
                w[j] = wb[n]
    _, A = FC.face_geometry({**fl.M, "points": P}, fl.faces)
    r = 1.0 if fl.plan["mode"] == "comp" else fl.rho
    return r * (p[:, None] * A - w * np.linalg.norm(A, axis=1)[:, None]) / fl.t, P


def _points(path):
    b = path.read_bytes()
    h, p = _split(b)
    return np.array(read_list(b, p, h, "s", 3)[0])


def _labels(path):
    b = path.read_bytes()
    h, p = _split(b)
    return np.array(read_list(b, p, h, "l")[0])


def _steady(case, info, spec, emit, say, job):
    """双向稳态：流场和变形交替求解，直到变形不再变化。

    迭代的未知量是作用在固体上的载荷 L，形状由固体求解器算出来：x = S(L)。流场在形状 x 上给出新的载荷 G，要找 G = L。
    不直接在位移之间插值，因为大转动时位移按比例缩放以后不再是真实的弯曲形状（等于把板变短了）；载荷可以随意组合，算出来的形状总是合理的。"""
    tol, kmax = S.num(spec["fsi"].get("tolerance", 5e-3)), int(spec["fsi"].get("iterations", 25))
    so = Solid(case, info, spec)
    spec, pr = _probes(so, spec)
    fl = Fluid(case, info, spec, job, say)
    fl.average()
    fc = fl.fc
    su = Surface(so.m, fl.names)
    Hf, Hp = su.weights(fl.c0), su.weights(fl.X[fl.pts])
    nodes, n0 = su.nodes, len(so.m.points)
    say(f"双向耦合（稳态）：流体 {fl.plan['cells']} 个单元，固体 {so.m.count} 个单元")
    size, most = float(np.ptp(so.m.points[nodes], axis=0).max()), lambda v: float(np.linalg.norm(v.reshape(-1, 3), axis=1).max())
    bent = lambda v: f"{most(v) * 1000:.3g} mm（自身长度的 {most(v) / size:.0%}）"
    loose = {**spec, "run": {**spec["run"], "monitor_tolerance": max(2e-3, float(spec["run"].get("monitor_tolerance", 0)))}}
    poly, X, V0 = fc / "constant" / "polyMesh", fl.X, quality(fl.M, fl.X)[2]
    morph = lambda P: Morph(fl.M, fl.names, fl.still(), info["dim"] == "2d", P)
    shape = lambda f: so.static(Hf.T @ f, job)["U"][nodes].ravel()

    def move(b):
        """界面位移是 b 时的流体网格和它的最大非正交角。先从原始网格一次变形；质量不好再从形状最接近的几个旧网格接着变形。都不行返回 None。"""
        full = lambda v: Hp @ np.bincount(np.repeat(nodes, 3) * 3 + np.tile(range(3), len(nodes)), v, n0 * 3).reshape(-1, 3)
        best = None
        for a, P, r0, mo in [past[0], *sorted(past[1:], key=lambda q: most(b - q[0]) + (0 if q[2] > 0.1 else size))[:2]]:
            Q = mo(full(b) - full(a))
            r, g, _ = quality(fl.M, Q, V0)
            if g < 86 and r > 0.01 and (best is None or r > best[1]):
                best = Q, r, g
            if best and best[1] > 0.3:
                break
        return best

    def reach(dL, lim, end=None):
        """从现在的载荷往 dL 走，走多远时形状的变化不超过 lim。end：走完全程时的形状（已经算过就传进来）。返回 (比例, 形状)。"""
        lo, hi, a, e, best, last = 0.0, None, 1.0, 0.6, None, None    # 变形随载荷大致按 a^e 增长，据此估计该走多少
        for _ in range(8):
            z = end if a == 1.0 else None
            if z is None:
                try:
                    z = shape(L + a * dL)
                except SimError:                                      # 载荷太大，固体自己都算不出来：少走一些
                    z = None
            d = most(z - x) if z is not None and np.isfinite(z).all() else None
            if d is not None and d <= lim:
                best, lo = (a, z), a
                if a == 1.0 or d > 0.55 * lim:
                    break
            else:
                hi = a
            if d and last and last[1] and abs(math.log(d / last[1])) > 0.05:
                e = min(max(math.log(d / last[1]) / math.log(a / last[0]), 0.2), 1.5)
            last = (a, d)
            b = a * (0.8 * lim / d) ** (1 / e) if d else 0.3 * a
            a = min(max(b, lo + 0.1 * (hi - lo) if lo else 0.004 * hi), hi - 0.1 * (hi - lo)) if hi else min(b, 1.0)
        return best

    soft = lambda why: SimError(f"结构变形太大，{why}。在当前载荷下固体还想弯到 {bent(y)}。这个结构对这样的流速来说太软：先核对厚度、弹性模量和流速；没有写错的话，可以降低流速、加厚或换更硬的材料，"
                                "或者用 fsi.mode: one-way 只看未变形时的受力，也可以改成瞬态双向（time.mode: transient）看它从直立被吹弯的过程")
    L, x, y = np.zeros((len(fl.faces), 3)), np.zeros(len(nodes) * 3), np.zeros(len(nodes) * 3)
    past, was, H, res = [(x, X, 1.0, morph(X))], [], {}, {}           # past：用过的形状 (界面位移, 网格, 最小体积比, 变形器)
    began, start, ok, lim, near = time.time(), 0.0, "", 0.15 * size, False   # lim：一次最多走多远；near：已经走到平衡位置附近
    side, wide, dL, r, ready = {}, [], None, None, None
    for k in range(kmax):
        while True:
            if k:
                g = None
                while g is None:
                    if (to := ready if isinstance(ready, tuple) else reach(dL, lim, ready)) is None:
                        raise soft(f"固体在这样的载荷下算不出稳定的形状：弯到 {bent(x)}以后就走不下去了")
                    ready = None
                    if (g := move(to[1])) is None:
                        lim = 0.5 * min(lim, most(to[1] - x))
                        if lim < 0.01 * size:
                            raise soft(f"流体网格跟不上：弯到 {bent(x)}时网格就要翻转了")
                write_points(poly, g[0])
                fl.suit(g[2])
            job.check()
            more = spec["run"]["iterations"] if k == 0 else min(spec["run"]["iterations"], 1200 if near else 400)       # 离得远时不必算准
            t = (fc / "system" / "controlDict").read_text(encoding="utf-8")
            for q, v in (("endTime", f"{start + more:g}"), ("writeControl", "runTime"), ("writeInterval", more)):  # 最后一步一定存盘
                t = re.sub(rf"(?m)^{q}\s+[^;]+;", f"{q} {v};", t, count=1)
            t = re.sub(r"(timeStart\s+)[^;]+;", rf"\g<1>{start + (more // 2 if k == 0 else 150):g};", t, count=1)
            (fc / "system" / "controlDict").write_text(t, encoding="utf-8", newline="\n")
            config.remove(fc / "postProcessing")
            tick = [0.0]

            def flow(d, k=k):                                         # 让用户看到流场算到哪了
                if time.time() - tick[0] > 1.5:
                    tick[0] = time.time()
                    say(f"第 {k + 1} 次耦合：流场算到第 {d.get('step', 0):g} 步")

            try:
                r = FS.launch(case, loose if k else spec, fl.plan, flow, None, job, start)
                G, _ = fl.load(fc / tn(r["time"]), g[0] if k else X)
                for n in ("pMean", "wallShearStressMean"):
                    config.remove(fc / tn(r["time"]) / n)
                if not np.isfinite(G).all():
                    raise FS.Diverged("流场发散了，壁面上的力变成了非数")
                break
            except FS.Diverged as e:
                if not k:
                    raise
                for d in fc.glob("processor*"):
                    config.remove(d)
                for d in FS.times(fc):
                    if d != tn(start):
                        config.remove(fc / d)
                say(f"第 {k + 1} 次耦合：弯到 {bent(to[1])}时流场发散，退回一半再算")
                lim = 0.5 * min(lim, most(to[1] - x))
                if lim < 0.02 * size:
                    raise soft(f"弯到 {bent(x)}以后，流场在变形后的网格上算不下去（{e}）") from None
        if k:
            step = most(to[1] - x)
            L, x, X = L + to[0] * dL, to[1], g[0]
            past.append((x, X, g[1], morph(X)))
        for d in FS.times(fc):                                        # 只留最新的流场
            if d != tn(r["time"]):
                config.remove(fc / d)
        start = r["time"]
        try:
            s = so.static(Hf.T @ G, job)
            y = s["U"][nodes].ravel()
        except SimError:                                              # 离平衡还远时，载荷可能大得固体算不出来；先用原来的形状记录
            y = np.full_like(x, np.inf)
            s = so.static(Hf.T @ L, job)
        err = float(np.linalg.norm(y - x) / max(np.linalg.norm(y), 1e-30)) if np.isfinite(y).all() else 1.0
        res.setdefault("coupling", []).append((k + 1, err))
        _monitors(H, k + 1, G, s["U"], so, pr)
        for q, v in r["monitors"].items():                            # 流场的监测量（总受力、压降等）也按耦合次数记下来
            if ".M" not in q and ".Fp" not in q:
                H.setdefault(q, []).append((k + 1, v))
        mon = {q: v for q, v in H.items() if q[0] != "_"}
        emit({"time": k + 1, "step": k + 1, "end": kmax, "progress": min(1.0, max(k / kmax, math.log(max(err, 1e-9)) / math.log(tol) if err < 1 else 0)), "residuals": {"coupling": err}, "monitors": {q: v[-1][1] for q, v in mon.items()}})
        write_json(fc / "history.json", {"residuals": res, "monitors": mon})
        say(f"第 {k + 1} 次耦合：网格弯到 {bent(x)}，" + (f"固体在这时的载荷下是 {most(y) * 1000:.3g} mm，相差 {err * 100:.2g}%" if np.isfinite(y).all() else "这时的载荷大得固体撑不住，继续让它弯"))
        if err < tol:
            ok = "界面位移收敛"
            break
        was.append((L.ravel(), G.ravel(), x))
        goal, ready, want = G.ravel(), y if np.isfinite(y).all() else None, most(y) - most(x)      # 离平衡位置还远时，朝着现在的载荷一步步走
        # 结构越软，力随变形降得越快，直接迭代会在平衡位置两边来回跳。记住两边最近的点（还想再弯的、已经弯过头的），平衡位置夹在它们中间。
        side[want > 0] = (most(x), *was[-1][:2], want if np.isfinite(want) else size)
        if len(side) == 2 and side[True][0] >= side[False][0]:        # 载荷分布变了，两边的次序反了：旧的一边作废
            side.pop(want <= 0)
        if k and (len(side) == 2 or to[0] == 1):
            near = True
            if len(side) == 2:
                (pa, La, Ga, sa), (pb, Lb, Gb, sb) = side[True], side[False]
                wide.append(pb - pa)
                slow = len(wide) > 2 and wide[-1] > 0.5 * wide[-3]
                v = 0.5 if slow else min(max(sa / (sa - sb), 0.15), 0.85)
                ra, rb, mid = Ga - La, Gb - Lb, La + v * (Lb - La)
                w = (ra - rb) / max(np.linalg.norm(ra - rb), 1e-300)
                rest = (1 - v) * ra + v * rb
                rest = rest - (rest @ w) * w                          # 两边插值以后剩下的是载荷分布的差别，换成流场最新给的分布
                for c in (mid + rest, mid + 0.5 * rest, mid):         # 依次试，弯曲幅度落在两边之间的才用
                    z = shape(c.reshape(-1, 3))
                    goal, ready = c, z
                    if pa + 0.02 * (pb - pa) < most(z) < pb - 0.02 * (pb - pa):
                        break
            else:
                q = IQN(1.0)                                          # 准牛顿只用离现在不远的几个状态，太远的已经不是一条直线了
                for u in [u for u in was[:-1] if most(u[2] - x) < 0.25 * size][-6:] + was[-1:]:
                    aim = q.next(u[0], u[1])
                try:
                    z = shape(aim.reshape(-1, 3))
                    if (most(z) - most(x)) * want > 0:
                        goal, ready = aim, z
                except SimError:
                    pass
        dL = goal.reshape(-1, 3) - L
        if near and k > 2:                                            # 准牛顿估计的下一步就是现在离平衡位置还有多远，比“相差”更能说明准不准
            ready = reach(dL, lim, ready)
            if ready and ready[0] == 1.0 and most(ready[1] - x) < tol * most(x) and step < 5 * tol * most(x):
                ok = "界面位移收敛"
                break
    F = L if k else G
    s = so.static(Hf.T @ F, job, full=True)
    _save(case, so, [s], [1.0])
    for q in list(H):                                                 # 最后一次记录换成最终状态的
        if q == "max.D" or q.partition(".")[2] in ("Dx", "Dy", "Dz") or q.startswith("interface.F"):
            H[q].pop()
    _monitors(H, k + 1, F, s["U"], so, pr)
    write_json(fc / "history.json", {"residuals": res, "monitors": {q: v for q, v in H.items() if q[0] != "_"}})
    for f in so.dir.glob("*"):
        config.remove(f)
    return {"cells": fl.plan["cells"], "cores": 1, "steps": k + 1, "time": start, "transient": False, "moving": True, "mode": fl.plan["mode"], "rho": fl.rho, "regions": [], "converged": bool(ok), "reason": ok or f"达到最大耦合次数，界面位移还差 {err * 100:.2g}%", "structure": {"elements": so.m.count, "nodes": n0}, "load": F.sum(0).tolist(), "tip_node": H["_tip"]}
