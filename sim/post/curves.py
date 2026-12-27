"""把求解过程的残差和监测量整理成曲线。报告和界面共用。"""
from __future__ import annotations

import re

SHOW = {"Ux": "x 速度", "Uy": "y 速度", "Uz": "z 速度", "p": "压力", "p_rgh": "压力", "k": "湍动能", "omega": "ω", "epsilon": "ε", "nuTilda": "湍流粘度", "h": "能量", "e": "能量", "T": "温度"}
C = 273.15


def charts(h: dict, transient=False, physics="flow", full=False) -> list[dict]:
    """h: {residuals: {名字: [[x, y]]}, monitors: {…}}。full 为 False 时只给最要紧的几条（报告用）。"""
    M = {k: v for k, v in (h.get("monitors") or {}).items() if len(v) > 1}
    ax = h.get("x") or ({"label": "时间", "unit": "s"} if transient else {"label": "迭代步"})
    regions = {k.split(".")[0] for k in M if k.count(".") > 1 or k.split(".")[-1] in ("Tmax", "Tmin", "TvolAverage") and "." in k}
    if physics == "openfoam":
        return _free(M, h, ax, transient, full)
    groups: dict = {}

    def put(key, title, unit, name, pts, f=None):
        groups.setdefault(key, {"title": title, "unit": unit, "s": []})["s"].append((name, [[x, f(y) if f else y] for x, y in pts]))
    for k, v in M.items():
        a, _, s = k.rpartition(".")
        if len(regions) == 1 and a.split(".")[0] in regions:
            a = a.partition(".")[2]
        if s in ("Cd", "Cl", "Cm"):
            put("coef", "升阻力系数", "", f"{a} {s}" if len({q.rpartition('.')[0] for q in M if q.endswith('.Cd')}) > 1 else s, v)
        elif s == "Tmax":
            put("tmax", "最高温度", "℃", a or "最高温度", v, lambda y: y - C)
        elif s == "T":
            put("t", "温度", "℃", a, v, lambda y: y - C)
        elif full and s == "TvolAverage":
            put("tm", "平均温度", "℃", a or "平均温度", v, lambda y: y - C)
        elif s == "Q" and full:
            put("q", "热流量（流进为正）", "W", a, v)
        elif s == "flow" and full:
            put("flow", "质量流量", "kg/s", a, v, abs)
        elif s == "p" and full:
            put("p", "压力", "Pa", a, v)
        elif s in ("D", "Dx", "Dy", "Dz"):
            put("disp", "振幅" if ax["label"] == "频率" else "位移", "mm", "最大处" if a == "max" else f"{_point(a)} {s[1:]}".strip(), v, lambda y: y * 1e3)
        elif s == "S":
            put("stress", "最大米塞斯应力", "MPa", "最大米塞斯应力", v, lambda y: y / 1e6)
        elif s in ("Fx", "Fy", "Fz") and full:
            put("f:" + a, _force(a), "N", {"Fx": "x 方向", "Fy": "y 方向", "Fz": "z 方向"}[s], v)
        elif s == "U" and full:
            put("u", "监测点速度", "m/s", a, v)
    g = groups.get("p")
    if g and all(abs(y) > 5e4 for _, p in g["s"] for _, y in p[-1:]):     # 绝对压力减去大气压，否则看不出变化
        g["title"], g["s"] = "压力（减去 101325 Pa）", [(n, [[x, y - 101325] for x, y in p]) for n, p in g["s"]]
    if any(k.startswith("f:") and not k.endswith("wallForce") for k in groups):      # 已经单独监测了物体受力，就不重复画全部壁面的合力
        groups = {k: v for k, v in groups.items() if not (k.startswith("f:") and k.endswith("wallForce"))}
    order = ["coef", "tmax", "t", "disp", "stress", "q", "u", "tm", "f", "p", "flow"]
    out = []
    for _, q in sorted(groups.items(), key=lambda kv: order.index(kv[0].split(":")[0])):
        top = max((abs(y) for _, p in q["s"] for _, y in p[len(p) // 4:]), default=0)
        ss = [(n, p) for n, p in q["s"] if not q["title"].endswith("受力") or max(abs(y) for _, y in p) > 1e-9 * top and top > 1e-12]
        if ss:
            out.append({"title": q["title"], "kind": "line", "x": ax, "y": {"label": q["title"].split("（")[0], "unit": q["unit"]}, "series": [_ser(n, p) for n, p in ss[:8]], "note": "只画前 8 个。" if len(ss) > 8 else ""})
    if q := _residuals(h, ax) if full or not transient else None:
        out.insert(len(out) if transient else 0, q)
    return out


def _residuals(h, ax):
    R = {k: v for k, v in (h.get("residuals") or {}).items() if len(v) > 1}
    if R:
        one = len({k.partition(".")[0] for k in R if "." in k}) < 2
        return {"title": "残差", "kind": "line", "x": ax, "y": {"label": "归一化残差", "log": True}, "series": [_ser((lambda a, b: SHOW.get(b, b) if one or not a else f"{a} {SHOW.get(b, b)}")(*k.rpartition(".")[::2]), v) for k, v in list(R.items())[:8]], "note": "只画前 8 个量。" if len(R) > 8 else ""}
    return None


OPS = {"volIntegrate": "体积分", "weightedVolIntegrate": "加权体积分", "volAverage": "体积平均", "weightedVolAverage": "加权体积平均", "areaIntegrate": "面积分", "weightedAreaIntegrate": "加权面积分", "areaAverage": "面平均", "weightedAreaAverage": "加权面平均", "sum": "总和", "weightedSum": "加权和", "sumMag": "绝对值之和",
       "average": "平均", "weightedAverage": "加权平均", "min": "最小", "max": "最大", "CoV": "变异系数", "uniformity": "均匀度", "absUniformity": "均匀度"}


def _split(k):
    """“组.曲线”从最后一个点分开，括号里的点（alpha.water）不算。"""
    n = 0
    for i in range(len(k) - 1, -1, -1):
        n += (k[i] == ")") - (k[i] == "(")
        if k[i] == "." and n == 0:
            return k[:i], k[i + 1:]
    return "", k


def _named(s):
    """volIntegrate(alpha.water) -> alpha.water 的体积分"""
    m = re.fullmatch(r"(?:(\S+) )?(\w+)\((.+)\)", s)
    return f"{m[1] + ' ' if m[1] else ''}{m[3]} 的{OPS[m[2]]}" if m and m[2] in OPS else s


FO = {"Fx": "x", "Fy": "y", "Fz": "z", "Mx": "x", "My": "y", "Mz": "z"}


def _free(M, h, ax, transient, full):
    """自由算例：函数对象写出的表，名字里最后一个点前面相同的画在一张图里。"""
    g: dict = {}
    for k, v in M.items():
        a, s = _split(k)
        if s in FO:
            g.setdefault((a, "受力，N" if s[0] == "F" else "力矩，N·m"), []).append((FO[s] + " 方向", v))
        elif "(f)" not in s and "(r)" not in s:
            g.setdefault((a, ""), []).append((_named(s), v))
    out = []
    for (a, t), ss in g.items():
        ss = [(n, p) for n, p in ss if max(abs(y) for _, y in p) > 1e-9 * max(abs(y) for _, q in ss for _, y in q)] or ss[:1]
        out.append({"title": (f"{a}：{ss[0][0]}" if len(ss) == 1 and not t and a and ss[0][0] not in (a, "") else f"{a} {t.partition('，')[0]}".strip()) or "监测量", "kind": "line", "x": ax, "y": {"label": t.partition("，")[0] or a, "unit": t.partition("，")[2]}, "series": [_ser(n, p) for n, p in ss[:8]], "note": "只画前 8 个。" if len(ss) > 8 else ""})
    q = _residuals(h, ax)
    return ([q] if q and not transient else []) + (out if full else out[:8]) + ([q] if q and transient and full else [])


_point = lambda a: "变形最大处" if a == "tip" else a
_force = lambda a: "壁面受力" if a.split(".")[-1] == "wallForce" else "界面受力" if a == "interface" else f"{a} 受力"


def name(k: str, physics="") -> tuple:
    """监测量的内部名字 → (显示的名字, 单位, 换算到显示单位)。表格和给 AI 的文字用。"""
    a, _, s = k.rpartition(".")
    same = lambda y: y
    if physics == "openfoam":
        return (f"{a} {'受力' if s[0] == 'F' else '力矩'} {s[1]}", "N" if s[0] == "F" else "N·m", same) if s in FO else (f"{a} {s}".strip(), "", same)
    if s in ("Cd", "Cl", "Cm"):
        return f"{a} {s}".strip(), "", same
    if s[:1] == "T" and s in ("T", "Tmax", "Tmin", "TvolAverage"):
        return f"{a} {({'T': '温度', 'Tmax': '最高温度', 'Tmin': '最低温度', 'TvolAverage': '平均温度'})[s]}".strip(), "℃", lambda y: y - C
    if s == "S":
        return "最大米塞斯应力", "MPa", lambda y: y / 1e6
    if s[:1] == "D" and len(s) < 3:
        return "最大位移" if a == "max" else f"{_point(a)} {s[1:]} 位移", "mm", lambda y: y * 1e3
    if s[:1] == "F" and s[-1] in "xyz":
        return f"{_force(a)} {s[-1]}{ {'p': '（压力部分）', 'v': '（黏性部分）'}.get(s[1], '')}", "N", same
    if s in ("Mx", "My", "Mz"):
        return f"{_force(a).replace('受力', '')}绕 {s[1]} 轴力矩", "N·m", same
    return {"Q": (f"{a} 热流量", "W", same), "flow": (f"{a} 质量流量", "kg/s", same), "p": (f"{a} 压力", "Pa", same), "U": (f"{a} 流速", "m/s", same)}.get(s, (k, "", same))


def _ser(n, p):
    k = max(1, len(p) // 1200)
    q = p[::k] + ([p[-1]] if (len(p) - 1) % k else [])
    return {"name": n, "x": [x for x, _ in q], "y": [y for _, y in q]}
