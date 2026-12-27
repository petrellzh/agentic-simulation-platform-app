"""自由算例的设置页：把 OpenFOAM 文件里常改的项目挑出来，按 Fluent 的习惯分组，改了直接写回原文件。"""
from __future__ import annotations

import re
from pathlib import Path

from ..config import ROOT, SimError
from . import dicts, free, options

FILE = {"controlDict": "时间和输出", "fvSchemes": "数值格式", "fvSolution": "求解控制"}
NAMES = {
    "startTime": ("开始时间", "s"), "endTime": ("结束时间", "s"), "deltaT": ("时间步", "s"), "writeInterval": ("保存间隔", ""), "writeControl": ("按什么保存", ""), "adjustTimeStep": ("自动调整时间步", ""), "maxCo": ("库朗数上限", ""), "maxAlphaCo": ("界面处库朗数上限", ""),
    "maxDi": ("扩散数上限", ""), "maxDeltaT": ("时间步上限", "s"), "nu": ("运动粘度", "m²/s"), "mu": ("动力粘度", "Pa·s"), "rho": ("密度", "kg/m³"), "sigma": ("表面张力或电导率", ""), "Pr": ("普朗特数", ""), "Prt": ("湍流普朗特数", ""), "Cp": ("定压比热", "J/(kg·K)"), "Cv": ("定容比热", "J/(kg·K)"),
    "molWeight": ("摩尔质量", "g/mol"), "Hf": ("生成焓", "J/kg"), "kappa": ("导热系数", "W/(m·K)"), "beta": ("热膨胀系数", "1/K"), "TRef": ("参考温度", "K"), "g.value": ("重力加速度", "m/s²"), "omega": ("转速", "rad/s"), "DT": ("扩散系数", "m²/s"), "E": ("弹性模量", "Pa"),
    "nOuterCorrectors": ("每步外迭代次数", ""), "nCorrectors": ("压力修正次数", ""), "nNonOrthogonalCorrectors": ("非正交修正次数", ""), "momentumPredictor": ("先解动量方程", ""), "nAlphaCorr": ("相分数修正次数", ""), "nAlphaSubCycles": ("相分数子循环次数", ""), "cAlpha": ("界面压缩系数", ""),
    "consistent": ("SIMPLEC", ""), "pRefCell": ("参考压力单元", ""), "pRefValue": ("参考压力", ""), "transonic": ("跨音速修正", ""),
}
TIME = [["steadyState", "稳态"], ["Euler", "一阶隐式（欧拉，向后差分）"], ["backward", "二阶隐式（向后差分）"], ["bounded backward", "有界二阶隐式"], ["CrankNicolson 0.9", "Crank–Nicolson 0.9"], ["CrankNicolson 1", "Crank–Nicolson（二阶，中心差分）"], ["localEuler", "当地时间步（稳态推进）"]]
GRAD = [["Gauss linear", "格林-高斯，按单元"], ["Gauss pointLinear", "格林-高斯，按节点"], ["leastSquares", "最小二乘"], ["pointCellsLeastSquares", "最小二乘，用节点相邻的单元"], ["cellLimited Gauss linear 1", "格林-高斯，按单元限制"], ["cellLimited leastSquares 1", "最小二乘，按单元限制"], ["fourth", "四阶"]]
SN = [["corrected", "完全修正"], ["limited corrected 0.5", "限制修正 0.5"], ["limited corrected 0.33", "限制修正 0.33"], ["uncorrected", "不修正"], ["orthogonal", "按正交网格"]]
RAS = {"SpalartAllmaras": "nuTilda", "kEpsilon": "k epsilon", "RNGkEpsilon": "k epsilon", "realizableKE": "k epsilon", "ShihQuadraticKE": "k epsilon", "kOmega": "k omega", "kOmegaSST": "k omega", "kOmega2006": "k omega", "LaunderSharmaKE": "k epsilon", "LamBremhorstKE": "k epsilon", "LienLeschziner": "k epsilon",
       "LienCubicKE": "k epsilon", "qZeta": "q zeta", "kEpsilonPhitF": "k epsilon phit f", "kOmegaSSTLM": "k omega ReThetat gammaInt", "kkLOmega": "kt kl omega", "LRR": "R epsilon", "SSG": "R epsilon", "EBRSM": "R epsilon f", "kOmegaSSTSAS": "k omega"}
LES = {k: " ".join(m.fields) for k, m in options.MODELS.items() if m.les}
_about: dict = {}


def about(app) -> str:
    """求解程序是算什么的，取自给 AI 的清单。"""
    if not _about:
        try:
            t = (ROOT / "guides" / "solvers.md").read_text(encoding="utf-8")
        except OSError:
            return ""
        for ln in t.splitlines():
            if ln.startswith("- "):
                for part in ln[2:].split("；"):
                    m = re.match(r"((?:\w*Foam(?: ※)?(?:、|\s*))+)(.*)", part.strip())
                    if m:
                        for k in re.findall(r"\w*Foam", m[1]):
                            _about.setdefault(k, re.sub(r"（(?=\w+Foam）)\w+Foam）$", "", m[2]).strip())
    return _about.get(app or "", "")


def _read(p: Path):
    try:
        return dicts.parse(p.read_text(encoding="utf-8", errors="replace"))
    except (OSError, SimError):
        return None


def _num(v):
    """值里最后的数字，前面的量纲原样留着：'[0 2 -1 0 0 0 0] 1e-06' -> ('[0 2 -1 0 0 0 0] ', '1e-06')"""
    m = re.fullmatch(r"((?:\w+\s+)?(?:\[[^\]]*\]\s*)?)([-+]?(?:\d+\.?\d*|\.\d+)(?:[eE][-+]?\d+)?)", v.strip())
    return (m[1], m[2]) if m else None


def _row(f, k, v, name=None, opts=None):
    base = k.rsplit(".", 1)[-1]
    n, u = name if isinstance(name, tuple) else (name, "") if name else NAMES.get(k) or NAMES.get(base) or (k, "")
    r = {"f": f, "k": k, "n": n, "u": u, "v": v.strip()}
    if opts:
        r["o"] = opts if any(o[0] == r["v"] for o in opts) else [[r["v"], r["v"]], *opts]
    elif v.strip() in ("yes", "no", "on", "off", "true", "false"):
        r["b"] = True
    elif q := _num(v):
        r["pre"], r["v"], r["num"] = q[0], q[1], True
    return r


def _leaves(d, pre="", depth=0):
    for k, v in d.items():
        if k.startswith("#") or k == "FoamFile":
            continue
        if isinstance(v, dict):
            if depth < 4:
                yield from _leaves(v, f"{pre}{k}.", depth + 1)
        elif isinstance(v, str):
            yield pre + k, v


def quick(case: Path, raw: dict) -> list:
    """常改的设置：[{t: 标题, rows: [...]}]。"""
    fs, (app, folder) = free.files(case), free.main_solver(raw.get("steps") or [])
    pre, out = folder + "/" if folder else "", []
    f = pre + "system/controlDict"
    d = _read(fs[f]) if f in fs else None
    if d:
        adj = str(d.get("adjustTimeStep", "no")).strip() in ("yes", "on", "true")
        rows = [_row(f, k, d[k]) for k in ("startTime", "endTime", "deltaT", "adjustTimeStep", "maxCo", "maxAlphaCo", "maxDi", "maxDeltaT", "writeControl", "writeInterval") if isinstance(d.get(k), str) and (adj or not k.startswith("max"))]
        for r in rows:
            if r["k"] == "writeInterval":
                r["u"] = "步" if str(d.get("writeControl")).strip() == "timeStep" else "s"
            if r["k"] == "writeControl":
                r["o"] = [["timeStep", "每隔几步"], ["runTime", "每隔一段时间"], ["adjustable", "每隔一段时间（时间步对齐）"], ["adjustableRunTime", "每隔一段时间（时间步对齐）"], ["cpuTime", "每隔一段机时"], ["onEnd", "只在结束时"]]
        out.append({"t": "时间和输出", "rows": rows})
    # 湍流模型：每个区域、每个相各有一份
    start = {k.rsplit("/", 1)[-1].removesuffix(".gz") for k in fs if re.search(r"(^|/)0(\.\w+)?/", k)}
    for f in sorted(k for k in fs if re.search(r"(^|/)constant/(.*/)?(turbulenceProperties|momentumTransport)(\.\w+)?$", k)):
        d = _read(fs[f])
        if not d or not isinstance(d.get("simulationType"), str):
            continue
        ty = d["simulationType"].strip()
        phase = "." + f.rsplit("/", 1)[-1].split(".", 1)[1] if "." in f.rsplit("/", 1)[-1] else ""
        where = f.split("constant/", 1)[1].rpartition("/")[0] or phase[1:]
        sub = d.get(ty) if isinstance(d.get(ty), dict) else {}
        key = next((k for k in (f"{ty}Model", "model", "RASModel", "LESModel") if k in sub), None)
        now = str(sub.get(key, "")).strip() if key else ""
        miss = lambda need: [x for x in need.split() if x + phase not in start and x not in start]
        L = [["laminar", "层流", "不用模型", ""]]
        for table, kind in ((RAS, "RAS"), (LES, "LES")):
            for m, need in table.items():
                q = options.MODELS.get(m)
                L.append([f"{kind}/{m}", q.label if q else m, q.group if q else "两方程", "、".join(miss(need))])
        v = ty if ty == "laminar" or not now else f"{ty}/{now}"
        if not any(x[0] == v for x in L):
            L.insert(0, [v, now or ty, "当前", ""])
        rows = [{"f": f, "k": "model", "n": f"湍流模型{'（' + where + '）' if where else ''}", "u": "", "v": v, "turb": L, "key": key or f"{ty}Model"}]
        for k, x in _leaves(sub):
            if k not in (key, "turbulence", "printCoeffs") and _num(x):
                rows.append(_row(f, f"{ty}.{k}", x, k))
        if isinstance(sub.get("delta"), str):
            rows.append(_row(f, f"{ty}.delta", sub["delta"], "滤波尺度", [[k, k] for k in options.DELTAS]))
        old = next((g for g in out if g["t"] == "湍流"), None)
        old["rows"].extend(rows) if old else out.append({"t": "湍流", "rows": rows})
    # 物性
    rows = []
    for f, p in fs.items():
        if re.search(r"(^|/)constant/", f) and "polyMesh" not in f and "triSurface" not in f and not re.search(r"turbulenceProperties|momentumTransport|dynamicMesh|\.(stl|obj|gz|csv|dat|vtk|m4)$", f, re.I) and p.stat().st_size < 60000 and free.is_text(p):
            d, tag = _read(p), f.split("constant/", 1)[1]
            for k, v in _leaves(d or {}):
                if len(rows) < 90 and (_num(v) or tag == "g" and k == "value" or re.fullmatch(r"\[[^\]]*\]\s*\([^)]*\)", v.strip())):
                    base = k.rsplit(".", 1)[-1]
                    n = NAMES.get("g.value") if tag == "g" and k == "value" else (NAMES[base][0] + (f"（{k.rsplit('.', 1)[0]}）" if "." in k else ""), NAMES[base][1]) if base in NAMES else (k, "")
                    rows.append({**_row(f, k, v, n), "g": tag})
    if rows:
        out.append({"t": "物性和常数", "rows": rows})
    # 数值格式
    for f in sorted(k for k in fs if re.search(r"(^|/)system/(.*/)?fvSchemes$", k) and k.startswith(pre)):
        d = _read(fs[f])
        if not d:
            continue
        rows, reg = [], f.split("system/", 1)[1].rpartition("/")[0]
        for sec, name, opts in (("ddtSchemes", "时间格式", TIME), ("gradSchemes", "梯度", GRAD), ("divSchemes", "对流", None), ("laplacianSchemes", "扩散", None), ("interpolationSchemes", "插值", None), ("snGradSchemes", "法向梯度", SN)):
            for k, v in (d.get(sec) or {}).items() if isinstance(d.get(sec), dict) else ():
                if isinstance(v, str) and not k.startswith("#") and not (sec == "divSchemes" and k == "default" and v.strip() == "none"):
                    rows.append({**_row(f, f"{sec}.{k}", v, name if k == "default" else k, opts), "g": name, "list": sec if not opts else ""})
        if rows:
            out.append({"t": "数值格式" + (f"（{reg}）" if reg else ""), "rows": rows})
    # 求解控制
    for f in sorted(k for k in fs if re.search(r"(^|/)system/(.*/)?fvSolution$", k) and k.startswith(pre)):
        d = _read(fs[f])
        if not d:
            continue
        rows, reg = [], f.split("system/", 1)[1].rpartition("/")[0]
        for sec, v in d.items():
            if sec in ("FoamFile",) or not isinstance(v, dict):
                continue
            if sec == "solvers":
                for q, s in v.items():
                    if isinstance(s, dict):
                        for k in ("solver", "tolerance", "relTol", "nAlphaCorr", "nAlphaSubCycles", "cAlpha", "MULESCorr"):
                            if isinstance(s.get(k), str):
                                rows.append({**_row(f, f"solvers.{q}.{k}", s[k], {"solver": "线性求解器", "tolerance": "绝对误差", "relTol": "相对误差"}.get(k)), "g": f"方程 {q}"})
            else:
                for k, x in _leaves(v):
                    if _num(x) or x.strip() in ("yes", "no", "on", "off", "true", "false"):
                        rows.append({**_row(f, f"{sec}.{k}", x, NAMES.get(k) or (k.replace("fields.", "").replace("equations.", "") if sec == "relaxationFactors" else k)), "g": {"relaxationFactors": "松弛系数"}.get(sec, sec)})
        if rows:
            out.append({"t": "求解控制" + (f"（{reg}）" if reg else ""), "rows": rows})
    return out


def boundary(case: Path, raw: dict) -> list:
    """边界条件一览：每个区域一张表，行是边界，列是场。"""
    fs, mesh = free.files(case), free.patches(case)
    by: dict = {}
    for f, p in fs.items():
        m = re.search(r"(?:^|/)(0(?:\.orig)?)/(?:([\w.-]+)/)?([\w.]+)$", f)
        if not m or not free.is_text(p) or p.stat().st_size > 3_000_000:
            continue
        reg = m[2] or ""
        t = by.setdefault((f[: m.start(1)], reg), {})
        if m[3] not in t or m[1] == "0":                              # 0 和 0.orig 都有时以 0 为准
            t[m[3]] = f
    out = []
    for (where, reg), fields in by.items():
        cols, names, data = [], [], {}
        for n, f in sorted(fields.items(), key=lambda x: ({"U": 0, "p": 1, "p_rgh": 1, "T": 2}.get(x[0], 5 if not x[0].startswith("alpha") else 3), x[0])):
            d = _read(fs[f])
            b = d.get("boundaryField") if d else None
            if not isinstance(b, dict):
                continue
            cols.append([n, f, str(d.get("internalField") or "")[:40]])
            data[n] = b
            names += [k for k in b if not k.startswith("#") and re.fullmatch(r"[\w.:-]+", k) and k not in names]
        have = mesh.get(reg) or (next(iter(mesh.values())) if len(mesh) == 1 and not reg else {})
        names = [*have, *(k for k in names if k not in have)] if have else names or list(dict.fromkeys(k for b in data.values() for k in b if not k.startswith("#")))
        rows = []
        for n in names[:80]:
            cell = {}
            for c, b in data.items():
                v = b.get(n)
                if v is None:
                    for k in reversed([k for k in b if not k.startswith("#")]):
                        try:
                            if re.fullmatch(k.strip('"'), n):
                                v = b[k]
                                break
                        except re.error:
                            pass
                if isinstance(v, dict):
                    x = next((str(v[k]).strip() for k in ("value", "inletValue", "uniformValue", "p0", "flowRate", "volumetricFlowRate", "massFlowRate", "refValue", "gradient") if isinstance(v.get(k), str)), "")
                    cell[c] = [str(v.get("type") or "").strip(), x[:48]]
            rows.append([n, have.get(n, ""), cell])
        if cols and rows:
            out.append({"name": "/".join(x for x in (where.strip("/"), reg) if x), "cols": cols, "rows": rows})
    return out


def overview(case: Path, raw: dict) -> dict:
    fs, (app, folder) = free.files(case), free.main_solver(raw.get("steps") or [])
    return {"app": app, "about": about(app), "folder": folder, "tutorial": raw.get("tutorial"), "steps": raw.get("steps") or [], "groups": quick(case, raw), "bc": boundary(case, raw),
            "files": [{"path": k, "size": p.stat().st_size, "text": free.is_text(p)} for k, p in list(fs.items())[:400]], "more": max(len(fs) - 400, 0), "lists": {"divSchemes": sorted({f"Gauss {v[1].replace('{g}', 'grad(U)')}" for v in options.CONV.values()} | {"Gauss upwind", "Gauss linearUpwind grad(U)", "bounded Gauss upwind", "bounded Gauss linearUpwind grad(U)", "Gauss limitedLinearV 1", "Gauss vanLeer"}),
            "laplacianSchemes": ["Gauss linear corrected", "Gauss linear limited corrected 0.5", "Gauss linear limited corrected 0.33", "Gauss linear uncorrected", "Gauss linear orthogonal", "Gauss harmonic corrected"], "interpolationSchemes": ["linear", "vanLeer", "vanLeerV", "limitedLinear 1", "cubic", "midPoint"]}}
