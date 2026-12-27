"""自己写公式算新的量，相当于 Fluent 的 Custom Field Functions。

公式里可以写：场名（U、p、T、rho…）和分量（U.x），坐标 x y z（几何单位），数字和 pi，加减乘除、乘方 **、比较，
函数 mag sqrt exp log log10 sin cos tan asin acos atan atan2 abs min max sign where(条件, 是, 否) dot cross vec(a, b, c) grad div curl。
"""
from __future__ import annotations

import ast
import difflib
import math
import re

import numpy as np

from ..config import SimError, read_json, write_json
from . import quantities as Q

CONST = {"pi": math.pi, "e": math.e}
norm = lambda a: a if np.ndim(a) < 2 else np.linalg.norm(a, axis=1)
FUN = {"mag": norm, "sqrt": lambda a: np.sqrt(np.maximum(a, 0)), "exp": np.exp, "log": lambda a: np.log(np.maximum(a, 1e-300)), "log10": lambda a: np.log10(np.maximum(a, 1e-300)), "sin": np.sin, "cos": np.cos, "tan": np.tan,
       "asin": lambda a: np.arcsin(np.clip(a, -1, 1)), "acos": lambda a: np.arccos(np.clip(a, -1, 1)), "atan": np.arctan, "atan2": np.arctan2, "abs": np.abs, "sign": np.sign, "min": np.minimum, "max": np.maximum,
       "where": lambda c, a, b: np.where(c, a, b), "dot": lambda a, b: (a * b).sum(1), "cross": np.cross, "vec": lambda a, b, c: np.stack(np.broadcast_arrays(*np.atleast_1d(a, b, c)), 1)}
DIFF = ("grad", "div", "curl")
OPS = {ast.Add: np.add, ast.Sub: np.subtract, ast.Mult: np.multiply, ast.Div: lambda a, b: np.divide(a, np.where(np.asarray(b) == 0, np.nan, b)), ast.Pow: np.power, ast.Mod: np.mod}
CMP = {ast.Lt: np.less, ast.LtE: np.less_equal, ast.Gt: np.greater, ast.GtE: np.greater_equal, ast.Eq: np.equal, ast.NotEq: np.not_equal}


def names(tree) -> set:
    """公式里用到的场名（带分量的只留前面）。"""
    skip = {id(n.func) for n in ast.walk(tree) if isinstance(n, ast.Call)}
    return {n.id for n in ast.walk(tree) if isinstance(n, ast.Name) and id(n) not in skip and n.id not in CONST}


def parse(expr: str):
    s = str(expr).replace("^", "**").replace("×", "*").replace("÷", "/").replace("（", "(").replace("）", ")").replace("，", ",")
    try:
        t = ast.parse(s.strip(), mode="eval")
    except SyntaxError as e:
        raise SimError(f"公式 {expr} 写得不对：第 {e.offset} 个字符附近看不懂") from None
    for n in ast.walk(t):
        if isinstance(n, ast.Call):
            if not isinstance(n.func, ast.Name) or n.func.id not in FUN and n.func.id not in DIFF or n.keywords:
                raise SimError(f"公式里不能用 {ast.unparse(n.func)}(…)。可用的函数：{'、'.join([*FUN, *DIFF])}")
        elif not isinstance(n, (ast.Expression, ast.BinOp, ast.UnaryOp, ast.Compare, ast.BoolOp, ast.IfExp, ast.Name, ast.Attribute, ast.Constant, ast.Load, ast.operator, ast.unaryop, ast.cmpop, ast.boolop)):
            raise SimError(f"公式里不能写 {type(n).__name__}，只能写场名、数字、加减乘除、比较和函数")
        elif isinstance(n, ast.Constant) and not isinstance(n.value, (int, float)):
            raise SimError("公式里的常数只能是数字")
        elif isinstance(n, ast.BinOp) and type(n.op) not in OPS:
            raise SimError("公式里只能用 + - * / ** %")
    return t


def run(tree, P, t):
    """对部件 P 在时刻 t 求值，返回一串数组：流体和传热是 (单元值, 边界面值)，结构是 (节点值,)。"""
    foam = P.kind != "structure"
    k = 2 if foam else 1

    def each(fn, *a):
        return tuple(fn(*[x[i] if isinstance(x, tuple) else x for x in a]) for i in range(k))

    def fit(fn):
        def go(a, b):                                                 # 标量乘矢量：标量补一维
            if np.ndim(a) == 2 and np.ndim(b) == 1:
                b = np.asarray(b)[:, None]
            elif np.ndim(b) == 2 and np.ndim(a) == 1:
                a = np.asarray(a)[:, None]
            return fn(a, b)
        return go

    def field(n):
        if n in CONST:
            return CONST[n]
        if n in P.F:
            if not foam:
                return (P.nodal(n, t),)
            a, b = P.get(n, t)
            return (np.full(P.cells, np.nan) if a is None else a, b)
        if not foam and n in "xyz":
            return (P.P[:, "xyz".index(n)] / P.res.scale,)
        near = difflib.get_close_matches(n, P.F, 3, 0.5)
        raise SimError(f"公式里的 {n} 不是现有的场" + (f"，相近的有 {'、'.join(near)}" if near else ""))

    wide = lambda v: any(np.ndim(x) == 2 for x in (v if isinstance(v, tuple) else (v,)))      # 是不是矢量或张量

    def ev(n):
        if isinstance(n, ast.Expression):
            return ev(n.body)
        if isinstance(n, ast.Constant):
            return float(n.value)
        if isinstance(n, ast.Name):
            return field(n.id)
        if isinstance(n, ast.Attribute):
            s = ast.unparse(n)
            if s in P.F:
                return field(s)
            v, c = ev(n.value), n.attr
            m = next((np.shape(x)[1] for x in (v if isinstance(v, tuple) else (v,)) if np.ndim(x) == 2), 0)
            if c not in Q.COMP.get(m, ()):
                raise SimError(f"公式里的 {s}：没有分量 {c}")
            return each(lambda a: a[:, Q.COMP[m].index(c)], v)
        if isinstance(n, ast.BinOp):
            a, b = ev(n.left), ev(n.right)
            if wide(b) and not isinstance(n.op, (ast.Add, ast.Sub)) and (wide(a) or not isinstance(n.op, ast.Mult)) or wide(a) and isinstance(n.op, (ast.Pow, ast.Mod)):
                raise SimError(f"公式里的 {ast.unparse(n)}：矢量不能这样乘除或乘方。取大小用 mag(…)，点积用 dot(a, b)，叉积用 cross(a, b)，分量写 U.x")
            return each(fit(OPS[type(n.op)]), a, b)
        if isinstance(n, ast.UnaryOp):
            v = ev(n.operand)
            return each(np.negative if isinstance(n.op, ast.USub) else np.logical_not if isinstance(n.op, ast.Not) else (lambda a: a), v)
        if isinstance(n, ast.Compare):
            out, a = None, ev(n.left)
            for op, b in zip(n.ops, n.comparators):
                b = ev(b)
                r = each(CMP[type(op)], a, b)
                out, a = r if out is None else each(np.logical_and, out, r), b
            return out
        if isinstance(n, ast.BoolOp):
            out = ev(n.values[0])
            for b in n.values[1:]:
                out = each(np.logical_and if isinstance(n.op, ast.And) else np.logical_or, out, ev(b))
            return out
        if isinstance(n, ast.IfExp):
            return each(FUN["where"], ev(n.test), ev(n.body), ev(n.orelse))
        if n.func.id in DIFF:
            if not foam:
                raise SimError("结构的结果里不能用 grad、div、curl")
            v = ev(n.args[0])
            if not isinstance(v, tuple):
                raise SimError(f"{n.func.id}(…) 里要写一个场")
            G = P.grad(v, t)
            if n.func.id == "grad":
                if G.ndim != 2:
                    raise SimError("grad(…) 只能对标量用，矢量请取分量，如 grad(U.x)")
                g = G
            elif G.ndim != 3:
                raise SimError(f"{n.func.id}(…) 只能对矢量用")
            else:
                g = np.trace(G, axis1=1, axis2=2) if n.func.id == "div" else Q.spin(G)
            return Q.cellwise(P, g)
        a = [ev(x) for x in n.args]
        f = FUN[n.func.id]
        try:
            if n.func.id in ("min", "max") and len(a) > 1:
                out = a[0]
                for b in a[1:]:
                    out = each(f, out, b)
                return out
            return each(f, *a)
        except (TypeError, ValueError, IndexError) as e:
            raise SimError(f"公式里的 {ast.unparse(n)} 算不了：参数个数或种类不对") from e
    with np.errstate(all="ignore"):
        v = ev(tree)
    N = [P.cells, len(P.M["owner"]) - len(P.M["neighbour"])] if foam else [len(P.P)]
    v = v if isinstance(v, tuple) else (v,) * k
    out = tuple(np.full(m, float(a)) if np.ndim(a) == 0 else np.array(np.broadcast_to(a, (m, *np.shape(a)[1:])), float) if np.shape(a)[0] == 1 else np.asarray(a, float) for a, m in zip(v, N))
    if out[0].ndim == 2 and out[0].shape[1] not in Q.COMP:
        raise SimError("公式的结果既不是标量也不是矢量")
    return out


def quantity(res, name, expr, label="", unit=""):
    """把公式变成一个 Qty，用法和内置的量一样。"""
    tree = parse(expr)
    need = names(tree)

    def uses(n, seen=()):                                             # 顺着引用找，不允许绕回自己
        if n == name or n in seen:
            raise SimError(f"公式 {name} 绕回来引用了自己")
        q = res.custom.get(n)
        for m in getattr(q, "need", ()) if q else ():
            uses(m, (*seen, n))
    for n in need:
        uses(n)

    def has(P, n):
        return n in P.base or n in res.custom and res.custom[n].ok(P) or P.kind == "structure" and n in "xyz" or any(k.startswith(n + ".") for k in P.base)

    def ok(P):
        return all(has(P, n) for n in need)
    hit = [p for p in res.parts if ok(p)]
    if not hit:
        have = {k for p in res.parts for k in p.base} | set(res.custom)
        miss = [n for n in need if not any(has(p, n) for p in res.parts)]
        near = [x for n in miss for x in difflib.get_close_matches(n, have, 2, 0.5)]
        raise SimError(f"公式 {expr} 里的 {'、'.join(miss) or '这几个场'} 不在结果里" + (f"，相近的有 {'、'.join(near)}" if near else ""))
    p = hit[0]
    where = {**p.base, **res.custom}
    only = any(where[n].where == "s" for n in need if n in where)     # 用到了只有壁面才有的量，结果也只有壁面有
    v = run(tree, p, res.key(p, len(res.times) - 1))[-1 if only else 0]
    n = 1 if v.ndim == 1 else v.shape[1]
    signed = n == 1 and bool(np.isfinite(v).any()) and float(np.nanmin(v)) < 0

    def fn(P, t):
        v = run(tree, P, t)
        return (None, v[1]) if only and P.kind != "structure" else v
    return Custom(label or name, unit, n, "s" if only else "v", "自定义", ok, fn, signed, need)


class Custom(Q.Qty):
    """多记一样：公式里用到了哪些量。"""

    def __new__(cls, *a):
        q = super().__new__(cls, *a[:-1])
        q.need = a[-1]
        return q


def check_name(res, name):
    if not re.fullmatch(r"[^\W\d]\w{0,30}", str(name)):
        raise SimError("新的量的名字用字母、汉字、数字和下划线，不能以数字开头")
    if name in FUN or name in DIFF or name in CONST or name in "xyz":
        raise SimError(f"{name} 是公式里的函数或坐标，换一个名字")
    if any(name in p.base for p in res.parts):
        raise SimError(f"已经有叫 {name} 的场，换一个名字")


def save(f, name, expr, label, unit):
    q = [x for x in read_json(f, []) or [] if x.get("name") != name]
    write_json(f, [*q, {"name": name, "expr": str(expr), "label": label, "unit": unit}])


def drop(f, name):
    write_json(f, [x for x in read_json(f, []) or [] if x.get("name") != name])


def formulas(f) -> dict:
    """{名字: 公式}。"""
    return {x["name"]: x["expr"] for x in read_json(f, []) or []}
