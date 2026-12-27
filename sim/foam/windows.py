"""Windows 版 OpenFOAM 和别的系统不一样的几处。算例放进运行文件夹时在这里改写，算例本身不动。

- 文件名不能有冒号，场名 thermo:rho 在那里叫 thermo_rho。有些边界条件默认去找 thermo:psi、thermo:mu，要写明新名字。
- 没有 Unix 的信号，writeNowSignal 会报错。
- 10 的负 6 次方算出来比 1e-6 大一点点，snappyHexMesh 就嫌 mergeTolerance 太小。
- changeDictionary 按名字的规律（".*"、边界的分组）找边界时会崩溃，所以先换成一个个具体的名字。
"""
from __future__ import annotations

import re
from pathlib import Path

from . import dicts

PSI = "waveTransmissive|supersonicFreestream|totalTemperature|inletOutletTotalTemperature|fixedRho|smoluchowskiJumpT|maxwellSlipU"
MU = "smoluchowskiJumpT|maxwellSlipU|humidityTemperatureCoupledMixed|DarcyForchheimer|interRegionExplicitPorositySource"


def plain(t: bytes) -> bytes:
    """thermo:rho -> thermo_rho。表达式里的 fn:名字(…)、网址、${变量:-默认值} 不动。"""
    return re.sub(rb"(?<![\w:/$\\])(?!fn:)([A-Za-z_]\w*):(?=[A-Za-z_])", rb"\1_", t)


def _block(t, i):
    """位置 i 所在的那一层花括号里的文字。"""
    a, n = i, 0
    while a > 0 and n >= 0:
        a -= 1
        n += (t[a:a + 1] == b"}") - (t[a:a + 1] == b"{")
    b, n = i, 0
    while b < len(t) and n >= 0:
        n += (t[b:b + 1] == b"{") - (t[b:b + 1] == b"}")
        b += 1
    return t[a:b]


def named(t: bytes) -> bytes:
    """没有写明 psi、mu 叫什么的地方，写上 Windows 版里的名字。"""
    for key, types in (("psi", PSI), ("mu", MU)):
        def add(m, key=key):
            has = re.search(rb"(^|[\s;{])" + key.encode() + rb"\s+[^\s;]", _block(t, m.end()))
            return m[0] if has else m[0] + f" {key} thermo_{key};".encode()
        t = re.sub(rf"(?m)^[^/\n]*?\b(?:type\s+(?:{types})\s*;|(?:{types})Coeffs\s*\{{)".encode(), add, t)
    return t


def ready(fc: Path):
    """求解之前再看一遍各个场：有的前处理程序会重写边界条件，把补上的名字丢掉。"""
    for d in fc.glob("[0-9]*"):
        for p in d.rglob("*") if d.is_dir() else ():
            if p.is_file() and p.suffix != ".gz" and "polyMesh" not in p.parts:
                t = p.read_bytes()
                if re.search(rf"\btype\s+(?:{PSI}|{MU})\s*;".encode(), t) and (new := named(t)) != t:
                    p.write_bytes(new)


def adapt(name: str, t: bytes) -> bytes:
    t = named(plain(t))
    t = re.sub(rb"\b((?:writeNow|stopAtWriteNow)Signal\s+)\d+", rb"\1-1", t)
    if name.startswith("snappyHexMeshDict"):
        t = re.sub(rb"(?m)^(\s*mergeTolerance\s+)([\d.eE+-]+)", lambda m: m[1] + f"{float(m[2]) * 1.0001:.6g}".encode(), t)
    return t


def _option(a, k):
    return a[a.index(k) + 1] if k in a[:-1] else None


def literal(cwd: Path, a: list) -> list:
    """把 changeDictionary 要用的字典改成只有具体名字的，返回新的参数。规则和原程序一样：写明名字的优先；其余的按先后一条条盖上去。"""
    from .files import data
    if a[0] != "changeDictionary" or "-literalRE" in a:
        return a
    reg, sub = _option(a, "-region") or "", _option(a, "-subDict")
    f = cwd / (_option(a, "-dict") or f"system/{reg}/changeDictionaryDict")
    f = f / "changeDictionaryDict" if f.is_dir() else f
    when = _option(a, "-instance") or ("constant" if "-constant" in a else _option(a, "-time") or "0")
    bound = next((p for d in (when, "constant") if (p := cwd / d / reg / "polyMesh" / "boundary").exists() or p.with_name("boundary.gz").exists()), None)
    if not f.is_file() or bound is None:
        return a
    groups, patches = {}, []
    b = data(bound).decode("latin1")
    for m in re.finditer(r"([^\s{}();]+)\s*\{([^{}]*)\}", dicts.blank(b)):
        if m[1] == "FoamFile":
            continue
        patches.append(m[1])
        g = re.search(r"\binGroups\s+[^;(]*\(([^)]*)\)", m[2])
        for x in g[1].split() if g and "-disablePatchGroups" not in a else ():
            groups.setdefault(x, []).append(m[1])
    src = f.read_text(encoding="utf-8", errors="replace")
    t, cut = dicts.blank(src), []

    def names(field):
        """场文件里写明了哪些边界。"""
        p = cwd / when / reg / field
        if p.exists() or p.with_name(p.name + ".gz").exists():
            s = data(p)
            i = s.find(b"boundaryField")
            if i >= 0 and not re.search(rb"format\s+binary", s[:2000]):
                q = dicts.blank(s[i:].decode("latin1"))
                x = dicts.items(q)[0]
                return [y["key"] for y in dicts.items(q, *x["body"]) if y["body"] and q[y["start"]] != '"']
        return patches

    def expand(a, b, keys):
        E = [x for x in dicts.items(t, a, b) if x["body"]]
        many = [x for x in E if t[x["start"]] == '"' or x["key"] in groups and x["key"] not in keys]
        if not many:
            return
        rest = [k for k in keys if k not in {x["key"] for x in E if x not in many}]
        new = []
        for k in rest:
            for x in many:
                if re.fullmatch(x["key"], k) if t[x["start"]] == '"' else k in groups[x["key"]]:
                    new.append(f"{k}\n{{{src[slice(*x['body'])]}}}\n")
        for x in many:
            cut.append((x["start"], x["end"], ""))
        cut.append((b, b, "\n" + "".join(new)))

    top = [x for x in dicts.items(t) if x["body"] and x["key"] != "FoamFile"]
    if sub:
        top = [y for x in top if x["key"] == sub for y in dicts.items(t, *x["body"]) if y["body"]]
    for x in top:
        if x["key"] == "boundary":
            expand(*x["body"], patches)
        else:
            for y in dicts.items(t, *x["body"]):
                if y["key"] == "boundaryField" and y["body"]:
                    expand(*y["body"], names(x["key"]))
    for i, j, s in sorted(cut, reverse=True):
        src = src[:i] + s + src[j:]
    f.write_text(src, encoding="utf-8", newline="\n")
    return [*a, "-literalRE"]
