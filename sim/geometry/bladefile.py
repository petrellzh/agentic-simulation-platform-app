"""读叶片文件：NUMECA 的 .geomTurbo；BladeGen 导出的 .inf（连同它指定的 hub、shroud、profile 三个曲线文件）；单独的 .curve 曲线文件。
长度换算成几何单位，转轴统一成 Z 轴。"""
from __future__ import annotations

import re
from pathlib import Path

import numpy as np

EXT = (".geomturbo", ".inf", ".curve", ".crv")
LENGTH = {"meters": 1.0, "meter": 1.0, "m": 1.0, "millimeters": 1e-3, "millimeter": 1e-3, "mm": 1e-3, "centimeters": 1e-2, "centimeter": 1e-2, "cm": 1e-2, "inches": 0.0254, "inch": 0.0254, "in": 0.0254, "feet": 0.3048, "foot": 0.3048, "ft": 0.3048, "um": 1e-6, "microns": 1e-6}


def _bad(msg):
    from .api import GeometryError
    raise GeometryError(msg)


def _text(path: Path) -> list[str]:
    b = path.read_bytes()
    if b"\0" in b[:4000]:
        _bad(f"{path.name} 是二进制文件，不是文本格式的叶片文件")
    return b.decode("utf-8", "replace").replace("\r\n", "\n").replace("\r", "\n").split("\n")


def groups(path: Path) -> list[tuple[str, np.ndarray]]:
    """曲线文件：每行三个（或两个）数，空行或 # 开头的行分段。返回 [(标题, 点)]。"""
    out, title, rows = [], "", []
    for x in [*_text(path), "#"]:
        x = x.strip()
        if not x or x[0] in "#!":
            if rows:
                out.append((title, np.array(rows, float)))
                rows, title = [], ""
            title = x.lstrip("#! ").strip() or title
            continue
        try:
            v = [float(q) for q in re.split(r"[\s,;]+", x.strip(",;"))]
        except ValueError:
            continue
        if len(v) >= 2 and (not rows or len(rows[0]) == len(v[:3])):
            rows.append(v[:3])
    return out


def read(path: Path, unit: float, row=1) -> dict:
    """unit：一个几何单位是多少米。返回 hub、shroud、sections、count、tip、root、rpm、label、rows（文件里所有叶片排的名字）。"""
    ext = path.suffix.lower()
    if ext in (".geomturbo", ".inf"):
        try:
            return _turbo(path, unit, row) if ext == ".geomturbo" else _inf(path, unit)
        except (ValueError, IndexError, KeyError, TypeError, ZeroDivisionError) as e:
            return _bad(f"{path.name} 的内容不完整或者格式不对，读不下去（{type(e).__name__}: {str(e)[:120]}）")
    return _bad(f"{path.name} 不是叶片文件，支持 .geomTurbo 和 BladeGen 的 .inf")


# ---------------------------------------------------------------- BladeGen
def _inf(path, unit):
    q = {}
    for x in _text(path):
        if ":" in x and not x.lstrip().startswith("!"):
            a, b = x.split(":", 1)
            q[a.strip().lower()] = b.strip()

    def data(key, what):
        f = q.get(key)
        if not f:
            _bad(f"{path.name} 里没有写 {what} 的文件名（{key}）")
        f = f.replace("\\", "/").rsplit("/", 1)[-1]
        hit = next((p for p in path.parent.iterdir() if p.name.lower() == f.lower()), None)
        if hit is None:
            _bad(f"{path.name} 要用到 {f}（{what}），请把它一起导入")
        g = groups(hit)
        if not g:
            _bad(f"{f} 里没有读到点")
        return g
    if int(float(q.get("number of blades per set", 1))) > 1:
        _bad("这个文件带分流叶片（每组不止一个叶片），现在还只支持一个通道里有一个叶片")
    try:
        count = int(float(q["number of blade sets"]))
    except (KeyError, ValueError):
        _bad(f"{path.name} 里没有叶片数（Number of Blade Sets）")
    u = LENGTH.get(q.get("geometry units", "mm").lower())
    if u is None:
        _bad(f"{path.name} 里的长度单位“{q['geometry units']}”不认识")
    k, ax = u / unit, q.get("axis of rotation", "Z").strip().upper()[:1]
    turn = {"X": [1, 2, 0], "Y": [2, 0, 1]}.get(ax, [0, 1, 2])        # 轮换坐标，左右手不变，转轴变成 Z
    fix = lambda p: (p[:, turn] if p.shape[1] == 3 else p) * k
    hub, shr, sec = data("hub data file", "轮毂线"), data("shroud data file", "机匣线"), data("profile data file", "叶型")
    sec = [fix(p) for _, p in sec if p.shape[1] == 3 and len(p) >= 8]
    return {"hub": fix(np.concatenate([p for _, p in hub])), "shroud": fix(np.concatenate([p for _, p in shr])), "sections": sec, "count": count, "tip": 0, "root": 0, "rpm": None, "label": path.stem, "rows": [path.stem], "other": []}


# ---------------------------------------------------------------- geomTurbo
class Node:
    def __init__(self, name):
        self.name, self.lines, self.kids = name, [], []

    def find(self, name):
        return [k for k in self.kids if k.name.lower() == name or k.name.lower().startswith(name + " ")]

    def value(self, key, default=None):
        for x in self.lines:
            w = x.split(None, 1)
            if w[0].lower() == key and len(w) > 1:
                return w[1].strip()
        return default

    def number(self, key, default=0.0):
        try:
            return float(self.value(key, default))
        except (TypeError, ValueError):
            return default


def _tree(lines):
    root = Node("")
    at = [root]
    for x in lines:
        x = x.strip()
        if not x:
            continue
        w = x.split(None, 1)
        if w[0].upper() == "NI_BEGIN":
            n = Node(re.sub(r"\s+", " ", w[1].strip()) if len(w) > 1 else "")
            at[-1].kids.append(n)
            at.append(n)
        elif w[0].upper() == "NI_END":
            if len(at) > 1:
                at.pop()
        else:
            at[-1].lines.append(x)
    return root


def _points(lines, i):
    """从第 i 行（点的个数）开始读一段点，返回 (点, 下一行)。"""
    n = int(float(lines[i].split()[0]))
    return np.array([[float(v) for v in x.split()[:3]] for x in lines[i + 1:i + 1 + n]], float), i + 1 + n


def _xyz(kind, p):
    """不同写法的坐标 → (x, y, z)。"""
    kind = kind.upper()
    if kind == "XYZ":
        return p
    z, r, t = {"ZRTH": (0, 1, 2), "RTHZ": (2, 0, 1), "ZRT": (0, 1, 2), "RTZ": (2, 0, 1)}[kind]
    return np.c_[p[:, r] * np.cos(p[:, t]), p[:, r] * np.sin(p[:, t]), p[:, z]]


def _turbo(path, unit, row):
    T = _tree(_text(path))
    top = T
    if not T.find("channel"):
        top = next((k for k in T.kids if k.find("channel")), None)
        if top is None:
            _bad(f"{path.name} 里没有找到流道（CHANNEL），不像是 geomTurbo 文件")
    name, f = str(T.value("units", "Meters")).lower(), T.number("units-factor", 1.0)
    k = LENGTH.get(name) or (f if 0 < f < 1 else 1 / f if f > 0 else 1.0)
    k /= unit
    ch = top.find("channel")[0]
    curves = {}
    for b in ch.find("basic_curve"):
        for z in b.kids:
            for i, x in enumerate(z.lines):
                if (w := x.split()[0].upper()) in ("ZR", "XYZ"):      # 后面可能还跟着 polyline 之类的词
                    p, _ = _points(z.lines, i + 1)
                    curves[b.value("name", "").strip().lower()] = p if w == "XYZ" else p[:, :2]

    def line(which):
        out = []
        c = next(iter(ch.find("channel_curve " + which)), None)
        at = [(w[2].lower(), float(w[3])) for w in (x.split() for x in (c.lines if c else [])) if len(w) >= 4 and w[0].upper() == "VERTEX"]
        for (a, x), (b, y) in zip(at, at[1:]):
            if a == b and a in curves and x != y:
                p = curves[a]
                p = p if p.shape[1] == 2 else np.c_[p[:, 2], np.hypot(p[:, 0], p[:, 1])]
                s = np.r_[0, np.cumsum(np.linalg.norm(np.diff(p, axis=0), axis=1))]
                s /= s[-1]
                q = np.unique(np.r_[min(x, y), s[(s > min(x, y)) & (s < max(x, y))], max(x, y)])
                q = np.c_[np.interp(q, s, p[:, 0]), np.interp(q, s, p[:, 1])]
                out.append(q if y > x else q[::-1])
        if not out and which in curves:
            out = [curves[which]]
        if not out:
            _bad(f"{path.name} 里没有找到 {which} 的曲线")
        return np.concatenate(out) * k
    rows = top.find("nirow")
    if not rows:
        _bad(f"{path.name} 里没有叶片排（nirow）")
    names = [r.value("name", f"row {i + 1}") for i, r in enumerate(rows)]
    if not 1 <= int(row) <= len(rows):
        _bad(f"{path.name} 里有 {len(rows)} 排叶片（{'、'.join(names)}），row 要在 1～{len(rows)} 之间")
    r = rows[int(row) - 1]

    def loops(r):
        bl = r.find("niblade")
        g = bl[0].find("nibladegeometry") if bl else []
        if not g:
            return None, bl
        if (g[0].value("type") or "").upper() == "CAD":
            return "CAD", bl
        side, got, i, L = None, {}, 0, g[0].lines
        while i < len(L):
            w = L[i].split()
            if w[0].lower() in ("suction", "pressure"):
                side = got.setdefault(w[0].lower(), [])
            elif w[0].upper() in ("XYZ", "ZRTH", "RTHZ", "ZRT", "RTZ") and side is not None:
                p, i = _points(L, i + 1)
                side.append(_xyz(w[0], p) * (k if w[0].upper() == "XYZ" else 1))
                continue
            i += 1
        a, b = got.get("suction", []), got.get("pressure", [])
        return [np.r_[p, q[::-1]] for p, q in zip(a, b)] if a and len(a) == len(b) else None, bl
    sec, bl = loops(r)
    if sec == "CAD":
        _bad(f"{path.name} 里的叶片是用 CAD 曲面写的，这里只能读一圈圈截面（SECTIONAL）写的。可以在 AutoGrid5 里把叶片另存成截面形式的 geomTurbo，或者把叶片导出成 STEP 再导入")
    if not sec:
        _bad(f"{path.name} 的 {names[int(row) - 1]} 里没有读到叶型（吸力面、压力面要各有同样多的截面）")
    if len(bl) > 1:
        _bad(f"{names[int(row) - 1]} 带分流叶片，现在还只支持一个通道里有一个叶片")

    def gap(tag):
        g = next((q for q in (*bl[0].kids, *r.kids) if q.name.lower() == tag), None)
        w = [g.number("width_at_leading_edge") * k, g.number("width_at_trailing_edge") * k] if g else [0, 0]
        return w if max(w) > 0 else 0
    other = [q for j, x in enumerate(rows) if j != int(row) - 1 for q in [loops(x)[0]] if q and q != "CAD"]
    other = [q for sec_ in other for q in sec_]
    count = int(r.number("periodicity", 0))
    if count < 1:
        _bad(f"{path.name} 里没有写叶片数（PERIODICITY）")
    v = r.number("rotation_speed", 0.0)
    return {"hub": line("hub"), "shroud": line("shroud"), "sections": sec, "count": count, "tip": gap("nitipgap"), "root": gap("nihubgap"), "rpm": v or None, "label": names[int(row) - 1], "rows": names, "other": other}
