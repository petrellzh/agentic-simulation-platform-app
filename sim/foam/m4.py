"""一个小的 m4 宏处理器：官方算例的 blockMeshDict.m4 用它展开，Windows 和 Mac 不用另装 m4。
支持 define、changequote、changecom、incr、eval、ifelse、dnl、include 以外常用的几个，以及 esyscmd(perl -e 'print (算式)') 这种算数写法。"""
from __future__ import annotations

import ast
import math
import operator
import re

from ..config import SimError

OPS = {ast.Add: operator.add, ast.Sub: operator.sub, ast.Mult: operator.mul, ast.Div: operator.truediv, ast.Mod: operator.mod, ast.Pow: operator.pow, ast.USub: operator.neg, ast.UAdd: operator.pos, ast.FloorDiv: operator.floordiv}
FUN = {k: getattr(math, k) for k in ("sin", "cos", "tan", "atan2", "sqrt", "exp", "log", "atan", "asin", "acos", "floor", "ceil")} | {"deg2rad": math.radians, "rad2deg": math.degrees, "abs": abs, "int": int, "pow": pow, "min": min, "max": max}


def calc(text: str):
    """只算四则运算和常用函数，不执行任何别的代码。"""
    def ev(n):
        if isinstance(n, ast.Constant) and isinstance(n.value, (int, float)):
            return n.value
        if isinstance(n, ast.BinOp) and type(n.op) in OPS:
            return OPS[type(n.op)](ev(n.left), ev(n.right))
        if isinstance(n, ast.UnaryOp) and type(n.op) in OPS:
            return OPS[type(n.op)](ev(n.operand))
        if isinstance(n, ast.Call) and isinstance(n.func, ast.Name) and n.func.id in FUN:
            return FUN[n.func.id](*map(ev, n.args))
        if isinstance(n, ast.Name) and n.id == "pi":
            return math.pi
        raise SimError(f"算式里有不支持的写法：{text[:120]}")
    try:
        return ev(ast.parse(text.strip().replace("^", "**"), mode="eval").body)
    except (SyntaxError, ZeroDivisionError, ValueError, OverflowError) as e:
        raise SimError(f"算式算不出来：{text[:120]}（{e}）") from None


NAME = re.compile(r"[A-Za-z_]\w*")


def expand(text: str) -> str:
    macros = {}
    quote, com = ["`", "'"], "#"
    out, src, budget = [], text, 0
    i = 0

    def args(s, i):
        """读括号里的参数（i 指向左括号），逐个展开引号以外的宏。"""
        got, cur, depth, i = [], "", 1, i + 1
        while i < len(s):
            if s.startswith(quote[0], i):
                j, n = i + len(quote[0]), 1
                a = j
                while j < len(s) and n:
                    if s.startswith(quote[1], j):
                        n -= 1
                        j += len(quote[1])
                    elif s.startswith(quote[0], j):
                        n += 1
                        j += len(quote[0])
                    else:
                        j += 1
                cur += s[a:j - len(quote[1])]
                i = j
                continue
            c = s[i]
            m = NAME.match(s, i)
            if m:
                w = m[0]
                r = call(w, s, m.end())
                if r is not None:
                    v, e = r
                    s = s[:i] + v + s[e:]                             # 展开的结果要再看一遍
                    continue
                cur += w
                i = m.end()
                continue
            if c == "(":
                depth += 1
            elif c == ")":
                depth -= 1
                if not depth:
                    return [*got, cur], s, i + 1
            elif c == "," and depth == 1:
                got.append(cur)
                cur, i = "", i + 1
                while i < len(s) and s[i].isspace():
                    i += 1
                continue
            cur += c
            i += 1
        raise SimError("m4 模板里的括号没有配对")

    def call(w, s, e):
        """是宏就返回 (展开的文字, 结束位置)，不是返回 None。结束位置按原来的 s 算。"""
        nonlocal budget, com
        if w not in macros and w not in ("define", "changequote", "changecom", "incr", "decr", "eval", "ifelse", "dnl", "esyscmd", "undefine", "format", "len"):
            return None
        budget += 1
        if budget > 400000:
            raise SimError("m4 模板展开得没有尽头，宏可能在调用自己")
        a, after = [], e
        if e < len(s) and s[e] == "(":
            tail = len(s)
            a, t, after = args(s, e)
            after = tail - (len(t) - after)
        elif w in ("define", "incr", "decr", "eval", "ifelse", "esyscmd", "undefine", "format", "len"):
            return None
        g = lambda k: a[k] if k < len(a) else ""
        if w == "dnl":
            j = s.find("\n", e)
            return "", len(s) if j < 0 else j + 1
        if w == "define":
            macros[g(0).strip()] = g(1)
            return "", after
        if w == "undefine":
            macros.pop(g(0).strip(), None)
            return "", after
        if w == "changequote":
            quote[:] = [g(0).strip() or "`", g(1).strip() or "'"]
            return "", after
        if w == "changecom":
            com = g(0).strip()
            return "", after
        if w in ("incr", "decr"):
            return str(int(g(0)) + (1 if w == "incr" else -1)), after
        if w == "eval":
            return str(int(calc(g(0)))), after
        if w == "len":
            return str(len(g(0))), after
        if w == "format":
            return g(0) % tuple(float(x) if re.search(r"[.e]", x) else int(x) for x in a[1:]), after
        if w == "ifelse":
            q = a
            while len(q) >= 3:
                if q[0] == q[1]:
                    return q[2], after
                q = q[3:]
            return q[0] if q else "", after
        if w == "esyscmd":
            m = re.search(r"printf?\s*\(?(.*?)\)?\s*;?\s*'?\s*$", g(0), re.S)
            x = m[1] if m else g(0)
            v = calc(x if x.count("(") == x.count(")") else x + ")" if x.count("(") > x.count(")") else "(" + x)
            return f"{v:.15g}", after
        body = macros[w]
        if a or "$" in body:
            body = re.sub(r"\$([\d#*@])", lambda m: w if m[1] == "0" else str(len(a)) if m[1] == "#" else ",".join(a) if m[1] in "*@" else g(int(m[1]) - 1), body)
        return body, after

    while i < len(src):
        if com and src.startswith(com, i):                            # 注释原样保留
            j = src.find("\n", i)
            j = len(src) if j < 0 else j
            out.append(src[i:j])
            i = j
            continue
        if src.startswith(quote[0], i):
            j, n = i + len(quote[0]), 1
            a = j
            while j < len(src) and n:
                if src.startswith(quote[1], j):
                    n -= 1
                    j += len(quote[1])
                elif src.startswith(quote[0], j):
                    n += 1
                    j += len(quote[0])
                else:
                    j += 1
            out.append(src[a:j - len(quote[1])])
            i = j
            continue
        m = NAME.match(src, i)
        if m and (i == 0 or not (src[i - 1].isalnum() or src[i - 1] == "_")):
            r = call(m[0], src, m.end())
            if r is not None:
                src, i = r[0] + src[r[1]:], 0
                continue
            out.append(m[0])
            i = m.end()
            continue
        out.append(src[i])
        i += 1
    return "".join(out)
