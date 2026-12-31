"""把结果整理成几张表和若干提醒，给界面、报告和 AI 用。所有数字都来自求解器的结果。"""
from __future__ import annotations

import math

import numpy as np

from .. import spec as S
from ..config import read_json
from . import curves
from .data import Result

AXES = "xyz"


def num(v, n=4):
    if v is None or isinstance(v, float) and not math.isfinite(v):
        return "—"
    if isinstance(v, str):
        return v
    if v == 0:
        return "0"
    a = abs(v)
    s = f"{v:.{n}g}" if 1e-3 <= a < 1e6 else f"{v:.{n - 1}e}"
    return f"{v:.0f}" if "e" in s and 1 <= a < 1e6 else s             # 50812 不写成 5.081e+04


def table(title, columns, rows, note=None):
    return {"title": title, "columns": columns, "rows": rows, **({"note": note} if note else {})}


def oscillation(t, v):
    """一段监测曲线的统计：均值、波动、主频（峰值频率用抛物线细化）。"""
    t, v = np.asarray(t, float), np.asarray(v, float)
    out = {"mean": float(np.trapezoid(v, t) / (t[-1] - t[0])) if t[-1] > t[0] else float(v.mean()), "min": float(v.min()), "max": float(v.max()), "std": float(v.std())}
    if len(v) >= 32 and np.ptp(v) > 1e-6 * max(abs(out["mean"]), 1e-300) and np.ptp(v) > 0:
        n = min(4096, max(256, len(v)))
        u = np.linspace(t[0], t[-1], n)
        w = np.interp(u, t, v)
        w = (w - np.polyval(np.polyfit(u, w, 1), u)) * np.hanning(n)
        F = np.abs(np.fft.rfft(w, 4 * n))
        k = int(F[4:].argmax()) + 4                                   # 至少一个完整周期
        if 0 < k < len(F) - 1 and F[k] > 4 * np.median(F):
            a, b, c = np.log(np.maximum(F[k - 1:k + 2], 1e-300))
            d = 0.5 * (a - c) / (a - 2 * b + c) if a - 2 * b + c else 0
            f = (k + d) / (4 * (u[-1] - u[0]) * n / (n - 1))
            if f * (t[-1] - t[0]) > 2.5:
                out["frequency"] = float(f)
    return out


def summary(r: Result, time=None) -> dict:
    """{key: [关键数字], tables: [...], warnings: [...], facts: {...}}"""
    out = {"physics": r.physics, "key": [], "tables": [], "warnings": [], "time": r.frames()[r._t(time)]["label"] if r.times else ""}
    _run(r, out)
    if r.physics == "openfoam":
        _free(r, out, time)
    elif r.foam:
        fl = [p for p in r.foam if p.kind == "fluid"]
        rise = {p.name: _flow(r, p, out, time) for p in fl}
        _rotor(r, out, time, rise)
        if r.physics == "heat":
            _heat(r, out, time)
        if fl:
            _yplus(r, fl, out, time)
        _forces(r, out, time)
    if r.struct:
        _structure(r, out, time)
    if r.run.get("transient") or r.run.get("mode") != "structure":
        _monitors(r, out)
        _wobble(r, out)
    return out


def _key(out, label, value, unit="", note=""):
    out["key"].append({"label": label, "value": value if isinstance(value, str) else float(value), "text": num(value), "unit": unit, "note": note})


def _run(r, out):
    x = r.run
    rows = [["求解器", x["app"]], ["单元数", f"{x['cells']:,}"]]
    if x.get("tutorial"):
        rows.insert(1, ["参照的官方算例", x["tutorial"]])
    if x.get("dof"):
        rows.append(["自由度", f"{x['dof']:,}"])
    if x.get("structure"):
        rows.append(["固体单元数", f"{x['structure']['elements']:,}"])
    if x.get("steps"):
        rows.append(["迭代步数" if not x.get("transient") else "时间步数", f"{x['steps']:,}" + (f"（流场 {x['flow_steps']:,}）" if x.get("flow_steps") else "")])
    rows += [["用时", f"{x['elapsed']:.1f} s（{x.get('cores', 1)} 核）"], ["结束原因", x["reason"]]]
    for q in (r.spec.get("_re") or {}).values() if r.physics != "structure" else []:
        if q.get("Re"):
            rows.append(["雷诺数", f"{q['Re']:.3g}（{q['what']} {q['L']:.4g} m，速度 {q['U']:.4g} m/s）"])
    t = (r.spec.get("turbulence") or {}).get("model")
    if t and r.physics != "structure" and any(b["kind"] == "fluid" for b in r.info["bodies"]):
        rows.append(["流动模型", "层流" if t == "laminar" else t])
    if r.physics == "openfoam" and x.get("residuals"):
        rows.append(["最后的残差", "，".join(f"{k} {num(v, 2)}" for k, v in list(x["residuals"].items())[:8])])
    out["tables"].append(table("计算情况", ["项目", "值"], rows))
    out["warnings"] += [n for n in [*(x.get("notes") or []), x.get("note")] if n]
    if not x.get("converged"):
        d = x.get("drift")
        out["warnings"].append(f"还没有收敛（{x['reason']}）" + (f"，变化最大的是 {d['name']}，最近一段里还在变 {d['change'] * 100:.2g}%" if d else "") + "。数值只能参考，可以" + ("把 system/controlDict 的 endTime 调大" if r.physics == "openfoam" else "增加 run.iterations ") + "再算")
    elif "波动" in x.get("reason", ""):
        d = x.get("drift")
        how = f"（{d['name']} 约 {d['change'] * 100:.2g}%）" if d else ""
        out["warnings"].append(f"温度在平均值附近小幅摆动{how}，来自对流格式里的限制器，流场是固定的，不是流动不稳定。幅度就是这么大，一般不用管；想看网格再细时变不变，可以做网格对比" if x.get("frozen") else "结果围绕平均值小幅波动" + how + "，说明流动有轻微的不稳定（如分离涡）。云图和上面的数字是最后一步的，平均值看“监测量的平均值和波动”表。需要准确的时均值或波动频率时，改用瞬态计算")


def _free(r, out, time):
    """自由算例：各个场的范围、进出口流量、壁面上的量。"""
    from .auto import main_fields
    t = r.times[r._t(time)]
    many = len(r.foam) > 1
    first = main_fields(r)
    order = {k: i for i, k in enumerate(first)}
    for f in first[:3]:
        s, v = r.stats(f, time), r.F[f]
        if math.isfinite(s["max"]):
            _key(out, ("最大 " if v.label[:1].isascii() else "最大") + v.label, s["max"], v.unit, (f"在 {s['max_part']}，" if many else "") + f"位置 {s['max_at']} {r.unit}")
    for p in r.foam:
        rows, wall = [], []
        for f, v in sorted(p.F.items(), key=lambda x: order.get(x[0], 99)):
            if v.group in ("网格", "自定义") and f != "Co" or len(rows) > 15:
                continue
            s = r.stats(f, time, p.name)
            if not math.isfinite(s["max"]):
                continue
            u = v.unit.replace("几何单位", r.unit)
            (wall if v.where == "s" else rows).append([f, v.label + ("大小" if v.n > 1 else ""), u, num(s["min"]), num(s["max"]), num(s["mean"]), str(s["max_at"])])
        tag = f"（{p.name}）" if many else ""
        cols = ["场", "含义", "单位", "最小", "最大", "平均", f"最大处 {r.unit}"]
        if rows:
            out["tables"].append(table("各个量的范围" + tag, cols, rows, ("数值和单位就是求解器文件里的。" + ("压力是除以密度以后的，乘以密度才是帕。" if any(q[2] == "m²/s²" and q[0] in ("p", "p_rgh") for q in rows) else "")) if p is r.foam[0] else None))
        if wall:
            out["tables"].append(table("表面上的量" + tag, cols, wall))
        if p.kind == "fluid" and p.has("phi"):
            rows, U = [], p.flux_unit()
            for n, q in p.patches.items():
                if q["type"] in ("empty", "wedge", "wall", "mappedWall", "symmetry", "symmetryPlane"):
                    continue
                m = -float(p.flux([n], t).sum()) * r.per(p)
                vals = [num(r.mean(f, [n], time)) for f in ("p", "p_rgh", "T") if f in p.F and p.F[f].where == "v"]
                rows.append([n, q["type"], num(m), *vals])
            if rows:
                out["tables"].append(table("边界流量" + tag, ["边界", "类型", f"流入 {U}", *[f"平均 {f} {p.F[f].unit}" for f in ("p", "p_rgh", "T") if f in p.F and p.F[f].where == "v"]], rows, "流进计算域为正。" + {"2d": "二维按每米厚度。", "axi": "轴对称按整圈。"}.get(r.dim, "")))
    for n, q in r.clouds().items():
        x = r.particles(n, time, [f for f in ("d", "U", "T") if f in q["fields"]])
        rows = [[f, q["fields"][f]["label"], q["fields"][f]["unit"], num(float(np.nanmin(v))), num(float(np.nanmax(v))), num(float(np.nanmean(v)))] for f, v in x.items() if f != "x" and len(v) and np.isfinite(v).any()]
        out["tables"].append(table(f"颗粒 {n}（{len(x['x'])} 个）", ["量", "含义", "单位", "最小", "最大", "平均"], rows))


def _io(r, p):
    b = r.spec["boundaries"]
    return [n for n in p.patches if (b.get(n) or {}).get("type") in ("inlet", "outlet", "opening", "freestream")]


RISE = {"压降（静压）": "静压升高", "总压损失": "总压升高"}


def _flow(r, p, out, time):
    """一个流体域的流速、流量和压降。返回 (质量流量, 总压升高)。"""
    io, b, T = _io(r, p), r.spec["boundaries"], "T" in p.available()
    many = len([q for q in r.foam if q.kind == "fluid"]) > 1
    s = r.stats("U", time, p.name)
    _key(out, "最大流速" + (f"（{p.name}）" if many else ""), s["max"], "m/s", f"位置 {s['max_at']} {r.unit}")
    if not io:
        return
    rows, m_in, m_out, P = [], 0.0, 0.0, {"inlet": [], "outlet": []}
    rho = p.mat.get("rho", 1.0)
    for n in io:
        m = r.flow([n], time)
        m_in, m_out = m_in + max(m, 0), m_out + max(-m, 0)
        ps, pt = r.mean("p", [n], time), r.bulk("ptot", [n], time)
        ty = b[n]["type"]
        if ty in P:
            P[ty].append((abs(m), ps, pt))
        rows.append([n, {"inlet": "入口", "outlet": "出口", "opening": "开放", "freestream": "远场"}[ty], num(m), num(m / rho) if r.run["mode"] != "comp" else "—", num(ps), num(pt), *([num(r.bulk("T", [n], time))] if T else [])])
    out["tables"].append(table("进出口" + (f"（{p.name}）" if many else ""), ["边界", "类型", "质量流量 kg/s", "体积流量 m³/s", "平均静压 Pa", "平均总压 Pa", *(["混合温度 ℃"] if T else [])], rows, "流进为正。" + {"2d": "二维：每米厚度。", "axi": "轴对称：整圈。"}.get(r.dim, "")))
    if m_in and abs(m_in - m_out) > 5e-3 * m_in and not r.run.get("transient"):
        pair = [n for n in p.patches if (b.get(n) or {}).get("type") == "periodic"]
        still = [n for n in p.patches if (b.get(n) or {}).get("type") == "wall"] if r.spec.get("rotating") else []
        leak = {k: r.flow(v, time) if v else 0.0 for k, v in (("pair", pair), ("still", still))}      # 周期面从一侧出去的应该正好从另一侧进来；壁面不应该有流量
        k = max(leak, key=lambda x: abs(leak[x]))
        out["warnings"].append(f"进出口流量相差 {abs(m_in - m_out) / m_in * 100:.2g}%，" + ("还没有充分收敛" if abs(leak[k]) < 0.5 * abs(m_in - m_out) else
                               (f"差在周期面上：{'、'.join(pair)} 两侧的网格对不严" if k == "pair" else f"差在不转的壁面上：{'、'.join(n for n in still if abs(r.flow([n], time)) > 0.2 * abs(leak[k]))} 和别的面相接的棱边，网格没有贴准")
                               + "，多算几步也不会变好。把它们划细一点（mesh.refine 里给这几个面写更小的 size），或者 mesh.quality 提高一档"))
    if P["inlet"] and P["outlet"]:
        w = lambda q, k: sum(x[0] * x[k] for x in q) / max(sum(x[0] for x in q), 1e-300)
        for k, (down, up) in enumerate(RISE.items(), 1):               # 泵和风扇：出口的压力比进口高
            d = w(P["inlet"], k) - w(P["outlet"], k)
            _key(out, *((up, -d) if d < 0 and r.spec.get("rotating") else (down, d)), "Pa")
    if r.run["mode"] == "comp":
        s = r.stats("Mach", time, p.name)
        _key(out, "最大马赫数", s["max"])
    else:
        c = 343.0 if p.mat.get("phase") == "gas" else 1480.0
        if s["max"] > 0.3 * c and p.mat.get("phase") == "gas":
            out["warnings"].append(f"最大流速 {s['max']:.0f} m/s，马赫数超过 0.3，空气的压缩性不能忽略，建议设 compressible: true")
    return (m_in, w(P["outlet"], 2) - w(P["inlet"], 2)) if P["inlet"] and P["outlet"] else None


def _rotor(r, out, time, rise):
    """转动的壁面：轴扭矩、轴功率；有进出口时再给效率，液体给扬程。只算一圈里的一份时，换算到整圈。"""
    b, rows = r.spec["boundaries"], []
    todo = [(z["walls"], z) for z in r.spec["rotating"]] + [([n], q["rotate"]) for n, q in b.items() if q.get("rotate")]
    n = max((round(360 / abs(q["angle"])) for q in b.values() if q["type"] == "periodic" and q.get("angle")), default=1)
    if r.dim != "3d":
        return
    for walls, z in todo:
        p = next((p for p in r.foam if p.kind == "fluid" and p.pick(walls)), None) if walls else None
        w = z["rpm"] * math.pi / 30
        if not p or not w:
            continue
        a = np.asarray(z["axis"], float)
        P = -w * float(np.dot(r.force(walls, time, z["center"])["moment"], a / np.linalg.norm(a)))      # 正：轴带动流体；负：流体推着轴转
        rows.append(["、".join(walls), num(z["rpm"]), *([num(P / abs(w))] if n > 1 else []), num(n * P / abs(w)), num(n * P)])
        if len(todo) > 1 or r.run.get("transient"):
            continue
        all_ = f"整圈，{n} 份" if n > 1 else ""
        _key(out, "轴扭矩", n * P / abs(w), "N·m", all_)
        _key(out, "轴功率", n * P, "W", all_)
        m, d = rise.get(p.name) or (0, 0)
        if r.run["mode"] == "comp" or not m * d * P > 0:
            continue
        if d > 0 and p.mat.get("phase") == "liquid":
            _key(out, "扬程", d / p.mat["rho"] / 9.80665, "m", "按进出口的总压")
        e = m * d / p.mat["rho"] / P
        e = e if d > 0 else 1 / e
        _key(out, "效率", 100 * e, "%", "总压对应的功率和轴功率的比")
        if e > 1:
            out["warnings"].append("算出的效率超过了 100%，这不可能：多半是还没有算收敛，或者转动的壁面没有写全（rotating 的 walls）")
    if rows:
        out["tables"].append(table("转动的部件", ["转动的面", "转速 r/min", *(["算的这一份，扭矩 N·m"] if n > 1 else []), "轴扭矩 N·m", "轴功率 W"], rows,
                                   "正值是轴带动流体，负值是流体推着轴转。" + (f"算的是一圈里的一份，轴扭矩和轴功率已经换算到整圈（{n} 份）。" if n > 1 else "")))


def _heat(r, out, time):
    t = r.times[r._t(time)]
    tr = r.run.get("transient")
    b, rows, tot, src = r.spec["boundaries"], [], 0.0, 0.0
    many = len(r.foam) > 1
    hot = None
    rt = []
    for p in r.foam:
        s = r.stats("T", time, p.name)
        rt.append([p.name, num(s["max"]), num(s["min"]), num(s["mean"]), str(s["max_at"])])
        if hot is None or s["max"] > hot[1]["max"]:
            hot = (p, s)
        for n in p.patches:
            ty = (b.get(n) or {}).get("type")
            if "_to_" in n or ty in ("symmetry", "periodic"):
                continue
            q = r.heat([n], time, p.name)
            tot += q
            A = float(np.linalg.norm(p.on(None, [n], t)[1], axis=1).sum()) * r.per(p)
            if abs(q) > 1e-12:
                rows.append([n, p.name, num(q), num(q / A), num(r.mean("T", [n], time))])
        c = r.spec["bodies"].get(p.name) or {}
        k = r.dim != "3d"
        if c.get("heat") is not None:
            src += S.at(c["heat"], float(t) if tr else 0.0)
        if c.get("heat_density") is not None:
            src += S.at(c["heat_density"], float(t) if tr else 0.0) * float(p.geo(t)[3].sum()) * r.per(p)
    src += sum(S.at(q["heat"], float(t) if tr else 0.0) for q in r.spec["sources"] if q.get("heat") is not None)
    out["tables"].append(table("各部件温度", ["部件", "最高 ℃", "最低 ℃", "平均 ℃", f"最高点位置 {r.unit}"], rt))
    _key(out, "最高温度", hot[1]["max"], "℃", f"在 {hot[0].name}，位置 {hot[1]['max_at']} {r.unit}")
    if rows:
        out["tables"].append(table("热量收支", ["边界", "部件", "进入的热量 W", "平均热流 W/m²", "平均温度 ℃"], rows, "热量进入部件为正；进出口按流体带入的焓计算。" + {"2d": "二维：每米厚度。", "axi": "轴对称：整圈。"}.get(r.dim, "")))
    # 接触面
    rows, seen = [], set()
    T0 = r.spec["reference"]["temperature"] - 273.15
    for p in sorted(r.foam, key=lambda p: p.kind == "fluid"):
        for n in p.patches:
            k = frozenset(n.split("_to_"))
            if "_to_" not in n or k in seen:
                continue
            seen.add(k)
            other = next((q for q in r.foam if q is not p and q.pick([n])), None)
            q1 = r.heat([n], time, p.name)
            q2 = -r.heat([n], time, other.name) if other else q1
            A, Tw = r.area([n]), r.mean("T", [n], time)
            wet = other is not None and "fluid" in (p.kind, other.kind)
            rows.append([n, num(-q1), num(A), num(Tw), num(-q1 / A / (Tw - T0)) if wet and abs(Tw - T0) > 0.05 else "—"])
            if abs(q1 - q2) > 0.02 * max(abs(q1), abs(q2)) and max(abs(q1), abs(q2)) > 1e-3 * max(abs(src), abs(tot), 1e-9):
                out["warnings"].append(f"接触面 {n} 两侧的热量相差 {abs(q1 - q2) / max(abs(q1), abs(q2)) * 100:.2g}%（{num(-q1)} W 和 {num(-q2)} W），界面附近的网格偏粗")
    if rows:
        out["tables"].append(table("部件之间的传热", ["接触面", "传热量 W", "面积 m²", "平均温度 ℃", "平均换热系数 W/(m²·K)"], rows, f"方向是从前一个部件到后一个。换热系数以 {T0:.4g} ℃ 为流体参考温度。"))
    scale = max(abs(src), *(abs(r.heat([n], time, p.name)) for p in r.foam for n in p.patches if "_to_" not in n and (b.get(n) or {}).get("type") not in ("symmetry", "periodic")), 1e-12)
    if not tr:
        err = abs(tot + src) / scale
        out["balance"] = {"boundaries": tot, "sources": src, "error": err}
        if src:
            _key(out, "总发热量", src, "W")
        _key(out, "热量收支误差", f"{err * 100:.2g}%", "", "各边界进入的热量加内部发热，稳态时应为零")
        if err > 0.03:
            out["warnings"].append(f"热量收支差 {err * 100:.2g}%，还没有完全收敛或网格偏粗，温度的可信度有限")
        inl = [n for p in r.foam for n in _io(r, p) if b[n]["type"] == "inlet"]
        if inl and src > 0 and hot[1]["max"] > T0 + 0.1:
            _key(out, "热阻（最高温度对来流）", (hot[1]["max"] - T0) / src, "K/W")
    lo, hi = S.temperature_range(r.spec)
    s = r.stats("T", time)
    if lo is not None and s["min"] < lo - 273.15 - 1 or hi is not None and s["max"] > hi - 273.15 + 1:
        out["warnings"].append("个别单元的温度超出了物理上可能的范围，建议加密网格或检查网格质量")


def _yplus(r, fl, out, time):
    rows = []
    m = r.spec["turbulence"]["model"]
    for p in fl:
        if "yPlus" not in p.available():
            continue
        s = r.stats("yPlus", time, p.name)
        rows.append([p.name, num(s["min"]), num(s["mean"]), num(s["max"])])
        if m in ("laminar", *S.LES):
            continue
        if m in S.HIGHRE and s["mean"] < 15:
            out["warnings"].append(f"{p.name} 的壁面 y+ 平均只有 {s['mean']:.1f}。{m} 要配壁面函数（y+ 在 30 以上），网格这么细时摩擦和换热会明显算错。请改用 kOmegaSST，或者写 mesh.layers: {{y_plus: 40}}")
        elif m in S.LOWRE and s["mean"] > 5:
            out["warnings"].append(f"{p.name} 的壁面 y+ 平均 {s['mean']:.1f}。{m} 要求网格解析到壁面（y+ 在 1 左右），否则结果不可靠。请写 mesh.layers: {{y_plus: 1}}，或者改用 kOmegaSST")
        elif 4 < s["mean"] < 25:
            out["warnings"].append(f"{p.name} 的壁面 y+ 平均 {s['mean']:.1f}，落在缓冲层，摩擦和换热的误差可能到 5%～10%。要更准，用 mesh.layers: {{y_plus: 1}} 解析到壁面，或 {{y_plus: 40}} 用壁面函数")
        elif s["mean"] > 300:
            out["warnings"].append(f"{p.name} 的壁面 y+ 平均 {s['mean']:.0f}，太大了，壁面附近网格需要加密")
    if rows:
        out["tables"].append(table("壁面 y+", ["部件", "最小", "平均", "最大"], rows))


def _forces(r, out, time):
    b, rows = r.spec["boundaries"], []
    fs = r.spec["monitor"].get("forces") or []
    todo = [(f["name"], S._aslist(f["faces"]), f) for f in fs]
    if not todo and r.physics in ("flow", "fsi"):
        for p in r.foam:
            if p.kind == "fluid":
                todo += [(n, [n], {}) for n in p.patches if ("_to_" in n or (b.get(n) or {"type": "wall"})["type"] == "wall") and not (b.get(n) or {}).get("slip")]
    for name, faces, f in todo[:12]:
        try:
            q = r.force(faces, time, f.get("center"))
        except Exception:
            continue
        k = 3 if r.dim == "3d" else 2 if r.dim == "2d" else 1
        rows.append([name, *(num(x) for x in q["total"][:k]), *(num(x) for x in q["pressure"][:k]), *(num(x) for x in q["viscous"][:k]), *([num(q["moment"][2])] if r.dim == "2d" else [num(x) for x in q["moment"]] if r.dim == "3d" and fs else [])])
        if f and not r.run.get("transient"):
            for c in coefficient(r, name):
                _key(out, *c)
    if rows:
        k = AXES[:3 if r.dim == "3d" else 2 if r.dim == "2d" else 1]
        cols = [f"{w} {a} N" for w in ("合力", "压力部分", "摩擦部分") for a in k]
        out["tables"].append(table("流体对壁面的作用力", ["面", *cols, *(["力矩 z N·m"] if r.dim == "2d" else [f"力矩 {a} N·m" for a in k] if r.dim == "3d" and fs else [])], rows, {"2d": "每米厚度。", "axi": "整圈，只有轴向分量。"}.get(r.dim)))


def coefficient(r, name):
    """监测曲线里最后的升阻力系数。"""
    h, out = r.monitors(), []
    for k, L in (("Cd", "阻力系数"), ("Cl", "升力系数")):
        q = next((v for n, v in h.items() if n.endswith(f"{name}.{k}")), None)
        if q:
            n = max(1, len(q) // 10)
            out.append((f"{L} {k}" + (f"（{name}）" if len(r.spec["monitor"].get("forces") or []) > 1 else ""), float(np.mean([x[1] for x in q[-n:]]))))
    return out


def _structure(r, out, time):
    x, st = r.run, r.struct
    an = x.get("analysis", "static")
    if an == "modal":
        f = x.get("frequencies") or []
        out["tables"].append(table("固有频率", ["阶次", "频率 Hz"], [[str(i + 1), num(v, 5)] for i, v in enumerate(f)], "振型只表示形状，幅值没有物理意义。"))
        if f:
            _key(out, "第一阶固有频率", f[0], "Hz")
        return
    if an == "buckling":
        f = x.get("buckling") or []
        out["tables"].append(table("屈曲载荷系数", ["阶次", "系数"], [[str(i + 1), num(v, 5)] for i, v in enumerate(f)], "临界载荷 = 系数 × 所加载荷。"))
        if f:
            pos = [v for v in f if v > 0]
            _key(out, "一阶屈曲系数", pos[0] if pos else f[0], "", "临界载荷是所加载荷的这么多倍")
            if pos and pos[0] < 1:
                out["warnings"].append("屈曲系数小于 1，所加载荷已经超过临界载荷，结构会失稳")
        return
    h = r.monitors()
    u, m = r.stats("disp", time, "结构"), r.stats("mises", time, "结构")
    if an == "harmonic":
        q, f = np.array(h.get("max.D") or [[0, 0]], float), x.get("frequencies") or []
        i = int(q[:, 1].argmax())
        _key(out, "最大振幅", q[i, 1] * 1e3, "mm", f"在 {num(q[i, 0], 5)} Hz，位置 {u['max_at']} {r.unit}")
        _key(out, "共振时的最大米塞斯应力", m["max"], "MPa", f"位置 {m['max_at']} {r.unit}")
        if i in (0, len(q) - 1):
            out["warnings"].append("振幅最大处在频段的端点，共振峰可能在算的频段以外，把 frequency 的范围放宽再算")
        out["tables"].append(table("固有频率", ["阶次", "频率 Hz"], [[str(k + 1), num(v, 5)] for k, v in enumerate(f)]))
        k = [j for j in range(1, len(q) - 1) if q[j, 1] >= q[j - 1, 1] and q[j, 1] > q[j + 1, 1] and q[j, 1] > 0.02 * q[i, 1]]
        out["tables"].append(table("共振峰", ["频率 Hz", "振幅 mm"], [[num(q[j, 0], 5), num(q[j, 1] * 1e3)] for j in k], f"阻尼比 {num(float(r.spec['structure'].get('damping', 0.02)))}。"))
        return
    if an == "transient" and "max.D" in h:
        for k, L, unit, z in (("max.D", "全过程最大位移", "mm", 1e3), ("max.S", "全过程最大米塞斯应力", "MPa", 1e-6)):
            if k in h:
                t, v = max(h[k], key=lambda q: q[1])
                _key(out, L, v * z, unit, f"出现在 {num(t)} s")
    e = "结束时" if an == "transient" else ""
    _key(out, e + "最大位移", u["max"], "mm", f"在 {u['max_part']}，位置 {u['max_at']} {r.unit}")
    _key(out, e + "最大米塞斯应力", m["max"], "MPa", f"在 {m['max_part']}，位置 {m['max_at']} {r.unit}")
    if (q := _away(r, st, r.key(st, r._t(time)))) is not None:
        _key(out, "离开约束面后的最大应力", q[0], "MPa", f"不算紧挨约束面的两层单元（那里受约束影响，应力会随网格加密变大），位置 {q[1]} {r.unit}")
    rows = []
    for b in st.bodies:
        s, d = r.stats("mises", time, b), r.stats("disp", time, b)
        y = (r.spec["_mat"].get(b) or {}).get("yield")
        rows.append([b, num(s["max"]), num(d["max"]), num(y / 1e6) if y else "—", num(y / 1e6 / s["max"]) if y and s["max"] > 0 else "—"])
        if y and s["max"] * 1e6 > y and not (r.spec["_mat"][b].get("plastic")):
            out["warnings"].append(f"{b} 的最大应力 {s['max']:.4g} MPa 超过屈服强度 {y / 1e6:.4g} MPa，线弹性结果不再可靠。需要的话给材料加上塑性（plastic）")
    if len({*st.bodies}) < len(st.bodies):
        rows = [q for i, q in enumerate(rows) if q[0] not in [z[0] for z in rows[:i]]]
    out["tables"].append(table("应力和变形", ["部件", "最大米塞斯应力 MPa", "最大位移 mm", "屈服强度 MPa", "安全系数"], rows))
    if "sf" in st.available():
        s = r.stats("sf", time, "结构")
        _key(out, "最小安全系数", s["min"], "", "屈服强度 / 最大米塞斯应力")
    if "ERR" in st.d and an == "static":
        i = r.key(st, r._t(time))
        e = np.nan_to_num(st.d["ERR"][i][:, 0])
        j = int(np.argmax(st.nodal("mises", i)))
        if e[j] > 15:
            out["warnings"].append(f"最大应力处的网格误差估计有 {e[j]:.0f}%。如果那里是尖角或约束边缘，应力会随网格加密一直变大（奇异），不能直接采用；否则请加密这里的网格")
    F = [f for f in x.get("reactions") or []]
    if F:
        last = {}
        for f in F:
            last[f["set"]] = f
        big = max(abs(v) for f in last.values() for v in f["F"]) or 1.0
        clean = lambda q: [num(float(v) if abs(v) > 1e-7 * big else 0.0) for v in q]
        rows = [[k, *clean(f["F"])] for k, f in last.items()]
        tot = np.sum([f["F"] for f in last.values()], axis=0)
        if len(rows) > 1:
            rows.append(["合计", *clean(tot)])
        out["tables"].append(table("支座反力", ["约束面", "x N", "y N", "z N"], rows))


def _away(r, st, i):
    """最大应力如果紧挨着约束面，另外给出离开两层单元以后的最大值。返回 (MPa, 位置)，不需要时返回 None。"""
    fix = [n for n in st.faces if (r.spec["boundaries"].get(n) or {}).get("type") in ("fixed", "displacement")]
    if not fix or r.run.get("analysis", "static") not in ("static", "transient"):
        return None
    near = np.zeros(len(st.P), bool)
    for n in fix:
        for q in st.faces[n]:
            near[q] = True
    for _ in range(2):
        grow = near.copy()
        for _, c in st.cells:
            grow[c[near[c].any(1)]] = True
        near = grow
    v = st.nodal("mises", i)
    if not near[int(np.nanargmax(v))] or near.all():
        return None
    k = int(np.nanargmax(np.where(near, -1.0, v)))
    return float(v[k]), r.at(st.P[k])


def _monitors(r, out):
    h = r.monitors()
    if not h:
        return
    tr = r.run.get("transient") or r.run.get("analysis") == "transient"
    t0 = r.spec["time"].get("average_from")
    rows = []
    for k, v in h.items():
        if ".M" in k or ".Fp" in k or k.startswith("wallForce.") or len(v) < 2 or "(f)" in k or "(r)" in k or len(rows) >= 30:
            continue
        a = np.array(v, float)
        if tr:
            s = float(S.num(t0, "time.average_from")) if t0 is not None else a[0, 0] + 0.5 * (a[-1, 0] - a[0, 0])
            a = a[a[:, 0] >= s]
            if len(a) < 2:
                continue
            label, unit, show = curves.name(k, r.physics)
            q = oscillation(a[:, 0], np.array([show(y) for y in a[:, 1]]))
            if q["max"] - q["min"] <= 1e-9 * max(abs(q["mean"]), 1e-12):
                continue
            f = q.get("frequency")
            rows.append([label + (f" {unit}" if unit else ""), num(q["mean"]), num(q["min"]), num(q["max"]), num(q["std"]), num(f) if f else "—"])
            if f and k.endswith(".Cl"):
                e = next(iter((r.spec.get("_re") or {}).values()), {})
                L = next((x["length"] for x in r.spec["monitor"].get("forces") or [] if x.get("length") and k.startswith(x["name"])), None) or e.get("L")
                U = e.get("U")
                _key(out, "脱涡频率", f, "Hz")
                if L and U:
                    _key(out, "斯特劳哈尔数", f * float(S.num(L, "length")) / U, "", f"按长度 {num(float(S.num(L, 'length')))} m、速度 {num(U)} m/s")
            if k.endswith((".Cd", ".Cl")):
                _key(out, f"{label} 平均", q["mean"], "", f"波动范围 {num(q['min'])} 到 {num(q['max'])}")
    if rows:
        out["tables"].append(table("监测量统计", ["监测量", "平均", "最小", "最大", "标准差", "主频 Hz"], rows, "统计时段：" + (f"从 t = {t0} s 开始" if t0 is not None else "后一半时间") + "。"))


def _wobble(r, out):
    """稳态计算没有完全停在一个值上时，给出最后一段的平均值和波动范围。"""
    x = r.run
    n = int(x.get("window") or 0)
    if x.get("transient") or n < 20 or not ("波动" in x.get("reason", "") or x.get("converged") is False):
        return
    rows = []
    for k, v in r.monitors().items():
        a = np.array(v, float)
        if ".M" in k or ".Fp" in k or k.startswith("wallForce.") or ".wallForce." in k or len(a) < 10:
            continue
        label, unit, show = curves.name(k, r.physics)
        a = np.array([show(y) for y in a[a[:, 0] > a[-1, 0] - n, 1]])
        if len(a) < 5 or np.ptp(a) <= 1e-3 * max(abs(a.mean()), 1e-12):
            continue
        rows.append([label + (f" {unit}" if unit else ""), num(a.mean()), num(a.min()), num(a.max())])
    if rows:
        out["tables"].append(table("监测量的平均值和波动", ["监测量", "平均", "最小", "最大"], rows, f"最后 {n} 步。"))


def text(s: dict) -> str:
    """给 AI 看的纯文本。"""
    L = ["结果" + (f"（{s['time']}）" if s["time"] and s["time"] != "结果" else "")]
    if s["key"]:
        L.append("关键数字：")
        L += [f"- {k['label']}：{k['text']} {k['unit']}".rstrip() + (f"（{k['note']}）" if k["note"] else "") for k in s["key"]]
    for t in s["tables"]:
        L.append(f"\n{t['title']}" + (f"（{t['note']}）" if t.get("note") else ""))
        L.append(" | ".join(t["columns"]))
        L += [" | ".join(map(str, q)) for q in t["rows"]]
    if s["warnings"]:
        L.append("\n提醒：")
        L += [f"- {w}" for w in s["warnings"]]
    return "\n".join(L)


def mesh_quality(case) -> dict:
    return (read_json(case / "网格" / "info.json") or {}).get("quality") or {}
