"""按文字处理 OpenFOAM 字典：读成 Python 字典，或者只改其中一项、别的地方（注释、排版、#include）原样不动。"""
from __future__ import annotations

import re

from ..config import SimError
from .files import dump, fmt

WORD = re.compile(r'"(?:[^"\\]|\\.)*"|[^\s;{}()"]+(?:\([^\s;{}"]*\))*')


def blank(t: str) -> str:
    """注释换成等长的空白，位置不变。字符串里的 // 不算注释。"""
    return re.sub(r'"(?:[^"\\\n]|\\.)*"|//[^\n]*|/\*.*?\*/', lambda m: m[0] if m[0][0] == '"' else re.sub(r"[^\n]", " ", m[0]), t, flags=re.S)


def _close(t, i):
    """从 i 处的左括号找到配对的右括号。"""
    n, q = 0, None
    for m in re.compile(r'"(?:[^"\\]|\\.)*"|#\{.*?#\}|[{}()]', re.S).finditer(t, i):
        c = m[0]
        if len(c) > 1:
            continue
        n += 1 if c in "{(" else -1
        if n == 0:
            return m.start()
    raise SimError("括号没有配对")


def items(t, a=0, b=None):
    """逐项读一层字典。每项：{key, start, end, body: (起, 止) 或 None, value: (起, 止) 或 None}。t 要先用 blank 去掉注释。"""
    b, p, out = len(t) if b is None else b, a, []
    while True:
        while p < b and (t[p].isspace() or t[p] == ";"):
            p += 1
        if p >= b:
            return out
        if t[p] in "({":                                              # 没有名字的列表（如 regions 文件）
            e = _close(t, p) + 1
            out.append({"key": "", "start": p, "end": e, "body": None, "value": (p, e)})
            p = e
            continue
        m = WORD.match(t, p)
        if not m:
            raise SimError(f"字典里有多余的 {t[p]!r}：{t[max(p - 40, 0):p + 20]!r}")
        k, q = m[0], m.end()
        if k.startswith("#") and not k.startswith(("#calc", "#eval")):       # #include 这类指令：到行尾
            e = t.find("\n", q)
            e = b if e < 0 else min(e, b)
            if k in ("#ifeq", "#if", "#else", "#endif", "#{") or "#{" in t[q:e]:
                e = t.find("#}", q) + 2 if "#{" in t[q:e] and k not in ("#ifeq", "#if") else e
            out.append({"key": k, "start": p, "end": e, "body": None, "value": (q, e)})
            p = e
            continue
        while q < b and t[q].isspace():
            q += 1
        if q < b and t[q] == "{":
            e = _close(t, q)
            out.append({"key": k.strip('"'), "start": p, "end": e + 1, "body": (q + 1, e), "value": None})
            p = e + 1
            continue
        e = q
        while e < b and t[e] != ";":
            if t[e] in "({":
                e = _close(t, e) + 1
            elif t[e] == '"':
                e = WORD.match(t, e).end() if WORD.match(t, e) else e + 1
            elif t.startswith("#{", e):
                e = t.find("#}", e) + 2
            else:
                e += 1
        out.append({"key": k.strip('"'), "start": p, "end": min(e + 1, b), "body": None, "value": (q, e)})
        p = e + 1


def parse(text: str, keep=False) -> dict:
    """整个文件读成嵌套的字典，值都是原文。重名的子字典合并；指令写成 {"#include": [...]}。keep：同名的值不顶掉前面的小节。"""
    t = blank(text)

    def level(a, b):
        d = {}
        for x in items(t, a, b):
            if x["body"]:
                old = d.get(x["key"])
                new = level(*x["body"])
                d[x["key"]] = {**old, **new} if isinstance(old, dict) else new
            elif x["key"].startswith("#"):
                d.setdefault(x["key"], []).append(t[slice(*x["value"])].strip().strip('"'))
            elif not (keep and isinstance(d.get(x["key"]), dict)):
                d[x["key"]] = " ".join(t[slice(*x["value"])].split())
        return d
    d = level(0, len(t))
    d.pop("FoamFile", None)
    return d


def find(d: dict, path: str, default=None):
    """d 里按 a.b.c 找值。名字里本来就有点（alpha.water）也认得。"""
    if path in d:
        return d[path]
    for i in range(len(path) - 1, 0, -1):
        if path[i] == "." and isinstance(d.get(path[:i]), dict):
            v = find(d[path[:i]], path[i + 1:])
            if v is not None:
                return v
    return default


def value(v) -> str:
    """Python 的值写成字典里的文字。"""
    return v.strip().rstrip(";") if isinstance(v, str) else fmt(v)


def put(text: str, path: str, v) -> str:
    """改掉（或加上）一项。path 用点分层，v 是文字、数、列表、字典；None 表示删掉。"""
    t = blank(text)
    a, b, rest = 0, len(t), path
    while True:
        xs = [x for x in items(t, a, b) if not x["key"].startswith("#")]
        hit = [x for x in xs if x["key"] == rest]
        if hit:
            x = hit[-1]
            if v is None:
                return text[:x["start"]] + text[x["end"]:].lstrip(" ")
            if isinstance(v, dict) and x["body"]:
                for k, q in v.items():
                    text = put(text, f"{path}.{k}", q)
                return text
            if isinstance(v, dict):
                return text[:x["start"]] + _entry(rest, v, _indent(text, x["start"])) + text[x["end"]:]
            if x["body"]:
                return text[:x["start"]] + _entry(rest, v, _indent(text, x["start"])) + text[x["end"]:]
            return text[:x["value"][0]] + value(v) + text[x["value"][1]:]
        subs = sorted((x for x in reversed(xs) if x["body"] and rest.startswith(x["key"] + ".")), key=lambda x: -len(x["key"]))
        sub = next((x for x in subs if _has(t, *x["body"], rest[len(x["key"]) + 1:])), subs[0] if subs else None)      # 同名的小节写了几次时 OpenFOAM 会合并，后面的算数
        if sub:
            a, b, rest = *sub["body"], rest[len(sub["key"]) + 1:]
            continue
        if v is None:
            return text
        ks = rest.split(".") if not re.search(r"\.(water|air|oil|gas|liquid|steam|particles|solid|solids|sludge|other|vapour|mercury|orig)\b", rest) else [rest]
        for k in reversed(ks[1:]):
            v = {k: v}
        pad = _indent(text, xs[-1]["start"]) if xs else (_indent(text, a) + "    " if a else "")
        new = _entry(ks[0], v, pad)
        if b == len(t):
            m = re.search(r"\n// \*+ //\s*$", text)                    # 文件末尾的星号线前面
            i = m.start() if m else len(text.rstrip())
            return text[:i].rstrip() + "\n\n" + pad + new + "\n" + text[i:]
        i = len(text[:b].rstrip())
        return text[:i] + "\n" + pad + new + "\n" + pad[:-4] + text[b:]


def _has(t, a, b, rest):
    return any(x["key"] == rest or x["body"] and rest.startswith(x["key"] + ".") and _has(t, *x["body"], rest[len(x["key"]) + 1:]) for x in items(t, a, b))


def _indent(text, i):
    j = text.rfind("\n", 0, i) + 1
    return re.match(r"[ \t]*", text[j:])[0] if not text[j:i].strip() else ""


def _entry(k, v, pad):
    k = f'"{k}"' if re.search(r"[|*()\s,]", k) and not re.fullmatch(r"[\w]+\([\w,.&*:|]+\)", k) else k
    if isinstance(v, dict):
        return f"{k}\n{pad}{{\n" + "".join(pad + x + "\n" for x in dump(v, 1).splitlines()) + pad + "}"
    return f"{k:<15} {value(v)};"


def plain(text: str) -> str:
    """去掉文件头和注释的正文，给模型看，省篇幅。"""
    t = re.sub(r'"(?:[^"\\\n]|\\.)*"|//[^\n]*|/\*.*?\*/', lambda m: m[0] if m[0][0] == '"' else "", text, flags=re.S)
    t = re.sub(r"FoamFile\s*\{[^}]*\}", "", t, count=1)
    return re.sub(r"\n\s*\n+", "\n", re.sub(r"[ \t]+(?=\n)", "", re.sub(r"(?<=\S)[ \t]{2,}", " ", t))).strip() + "\n"


def compact(text: str, width=112) -> str:
    """正文再压紧：短的小节和数字列表并成一行，省篇幅。只用来看，不能当文件用。"""
    t = "\n".join(re.sub(r"\s+", " ", x).strip() if False else re.match(r"\s*", x)[0][::4 if x.startswith("    ") else 1] + x.strip() for x in plain(text).splitlines())
    one = lambda s: re.sub(r"\s+", " ", s).strip()

    def block(m):
        s = f"{m[1]}{one(m[2])} {{ {one(m[3])} }}" if one(m[3]) else f"{m[1]}{one(m[2])} {{}}"
        return s if len(s) <= width else m[0]
    for _ in range(3):
        n = re.sub(r"(?m)^([ \t]*)([^\s{}();][^\n{};]*)\n[ \t]*\{([^{}#]*)\}", block, t)
        if n == t:
            break
        t = n
    out = []
    for x in t.splitlines():                                          # 一串只有数字和括号的行合并
        s = x.strip()
        num = bool(re.fullmatch(r"[\d\s().eE+-]+", s)) and s not in ("(", ")")
        if num and out and out[-1][1] and len(out[-1][0]) + len(s) < width:
            out[-1][0] += " " + s
        else:
            out.append([x, num])
    return "\n".join(x for x, _ in out)
