"""OpenFOAM 文件的读写：字典、网格（polyMesh）、场。不依赖 OpenFOAM 本身。"""
from __future__ import annotations

import re
from pathlib import Path

import numpy as np

from .. import config

HEAD = """/*--------------------------------*- C++ -*----------------------------------*\\
| 由 Agentic Simulation Platform 生成。可以修改；重新生成设置时会被覆盖。     |
\\*---------------------------------------------------------------------------*/
FoamFile
{{
    version     2.0;
    format      {fmt};{arch}
    class       {cls};
    location    "{loc}";
    object      {obj};
}}

"""


class Raw(str):
    """原样写进字典的一段文字。"""


def fmt(v) -> str:
    if isinstance(v, bool):
        return "yes" if v else "no"
    if isinstance(v, (int, np.integer)):
        return str(int(v))
    if isinstance(v, (float, np.floating)):
        return f"{float(v):.10g}"
    if isinstance(v, (list, tuple, np.ndarray)):
        return "(" + " ".join(fmt(x) for x in v) + ")"
    return str(v)


def dump(d: dict, ind=0) -> str:
    """Python 字典 -> OpenFOAM 字典。键里有特殊字符时自动加引号。值为 None 的键不写。"""
    out, pad = [], "    " * ind
    for k, v in d.items():
        k = str(k)
        key = k if re.fullmatch(r"[A-Za-z_#$][\w:.#$<>+-]*", k) else ('"' + k.strip('"') + '"' if re.search(r"[|*()\s,]", k) and not re.fullmatch(r"[\w]+\([\w,.&*:]+\)", k) else k)
        if v is None:
            continue
        if isinstance(v, dict):
            out.append(f"{pad}{key}\n{pad}{{\n{dump(v, ind + 1)}{pad}}}\n")
        elif isinstance(v, Raw):
            out.append(f"{pad}{key} {v}\n" if k else f"{pad}{v}\n")
        elif isinstance(v, list) and v and isinstance(v[0], dict):
            out.append(f"{pad}{key}\n{pad}(\n" + "".join(f"{pad}    {{\n{dump(x, ind + 2)}{pad}    }}\n" for x in v) + f"{pad});\n")
        else:
            out.append(f"{pad}{key:<15} {fmt(v)};\n")
    return "".join(out)


def write_dict(case: Path, rel: str, d, cls="dictionary"):
    p = case / rel
    p.parent.mkdir(parents=True, exist_ok=True)
    body = d if isinstance(d, str) else dump(d)
    p.write_text(HEAD.format(fmt="ascii", arch="", cls=cls, loc=str(Path(rel).parent).replace("\\", "/"), obj=p.name) + body, encoding="utf-8", newline="\n")
    return p


# ---------------------------------------------------------------- 二进制列表
ARCH = '\n    arch        "LSB;label=32;scalar=64";'


def _open(path: Path, cls, loc):
    f = open(path, "wb")
    f.write(HEAD.format(fmt="binary", arch=ARCH, cls=cls, loc=loc, obj=path.name).encode())
    return f


def _list(f, a):
    f.write(f"\n{len(a)}\n(".encode())
    f.write(np.ascontiguousarray(a).tobytes())
    f.write(b")\n")


def write_points(folder: Path, points, loc="constant/polyMesh"):
    with _open(folder / "points", "vectorField", loc) as f:
        _list(f, np.asarray(points, "<f8"))


def write_polymesh(folder: Path, points, faces, owner, neighbour, patches, cell_zones=None, face_zones=None):
    """faces: (n, 4) 整数数组，三角形第 4 列是 -1；或 (offsets, labels)。patches: [(名字, 类型, 起始, 数量, 其他键)]。"""
    folder.mkdir(parents=True, exist_ok=True)
    loc = "constant/polyMesh"
    if isinstance(faces, tuple):
        off, lab = faces
    else:
        ok = faces >= 0
        off = np.r_[0, np.cumsum(ok.sum(1))]
        lab = faces[ok]
    with _open(folder / "points", "vectorField", loc) as f:
        _list(f, np.asarray(points, "<f8"))
    with _open(folder / "faces", "faceCompactList", loc) as f:
        _list(f, np.asarray(off, "<i4"))
        _list(f, np.asarray(lab, "<i4"))
    note = f'\n    note        "nPoints:{len(points)}  nCells:{int(max(owner.max(), neighbour.max() if len(neighbour) else 0)) + 1}  nFaces:{len(owner)}  nInternalFaces:{len(neighbour)}";'
    for n, a in (("owner", owner), ("neighbour", neighbour)):
        with open(folder / n, "wb") as f:
            f.write(HEAD.format(fmt="binary", arch=ARCH + note, cls="labelList", loc=loc, obj=n).encode())
            _list(f, np.asarray(a, "<i4"))
    b = "".join(f"    {n}\n    {{\n        type            {t};\n" + "".join(f"        {k:<15} {fmt(v)};\n" for k, v in ex.items()) + f"        nFaces          {c};\n        startFace       {s};\n    }}\n" for n, t, s, c, ex in patches)
    (folder / "boundary").write_text(HEAD.format(fmt="ascii", arch="", cls="polyBoundaryMesh", loc=loc, obj="boundary") + f"{len(patches)}\n(\n{b})\n", encoding="utf-8", newline="\n")
    for name in ("cellZones", "faceZones", "pointZones"):
        config.remove(folder / name)
    if cell_zones:
        t = "".join(f"{n}\n{{\n    type cellZone;\ncellLabels      List<label>\n{len(c)}\n(\n" + "\n".join(map(str, c.tolist())) + "\n)\n;\n}\n" for n, c in cell_zones.items())
        (folder / "cellZones").write_text(HEAD.format(fmt="ascii", arch="", cls="regIOobject", loc=loc, obj="cellZones") + f"{len(cell_zones)}\n(\n{t})\n", encoding="utf-8", newline="\n")


# ---------------------------------------------------------------- 读
def _split(b: bytes):
    """去掉文件头，返回 (头信息, 正文起点)。"""
    i = b.find(b"FoamFile")
    j = b.find(b"}", i) + 1
    h = b[i:j].decode("latin1")
    return {"binary": "binary" in (re.search(r"format\s+(\w+)", h) or ["", ""])[1], "l8": "label=64" in h, "s4": "scalar=32" in h, "cls": re.search(r"class\s+([\w<>:]+)", h)[1]}, j


def _skip(b, p):
    while True:
        while p < len(b) and b[p:p + 1].isspace():
            p += 1
        if b[p:p + 2] == b"//":
            p = b.find(b"\n", p)
        elif b[p:p + 2] == b"/*":
            p = b.find(b"*/", p) + 2
        else:
            return p


def read_list(b, p, h, kind, ncol=1):
    """从位置 p 读一个列表，返回 (数组, 新位置)。kind: 'l' 标签，'s' 实数。"""
    p = _skip(b, p)
    m = re.compile(rb"(\d+)\s*([({])").match(b, p)
    if not m:
        z = re.compile(rb"0\s*[;\n]").match(b, p)                     # 空列表（某个分区里没有这个面）
        if z:
            return np.zeros((0, ncol) if ncol > 1 else 0, int if kind == "l" else float), z.end() - 1
        raise ValueError("不是列表")
    n, p = int(m[1]), m.end()
    if h["binary"] and m[2] == b"(":
        t = np.dtype("<i8" if h["l8"] else "<i4") if kind == "l" else np.dtype("<f4" if h["s4"] else "<f8")
        size = n * ncol * t.itemsize
        a = np.frombuffer(b, t, n * ncol, p)
        p += size
        return (a.reshape(n, ncol) if ncol > 1 else a), _skip(b, p) + 1
    if m[2] == b"{":
        e = b.find(b"}", p)
    elif ncol == 1 or n == 0:
        e = b.find(b")", p)
    else:                                                             # 矢量各有括号，整个列表在连着的两个右括号处结束；可能全写在一行
        e = re.compile(rb"\)\s*\)").search(b, p).end() - 1
    txt = b[p:e].replace(b"(", b" ").replace(b")", b" ")
    a = np.array(txt.split(), float)
    if m[2] == b"{":
        a = np.tile(a, n)
    a = a.reshape(-1, ncol)[:n] if ncol > 1 else a[:n]
    if kind == "l":
        a = a.astype(int)
    return a, _skip(b, e) + 1


def data(p: Path) -> bytes:
    """文件内容；求解时开了压缩的，自动解开。"""
    if p.exists():
        return p.read_bytes()
    import gzip
    return gzip.decompress(p.with_name(p.name + ".gz").read_bytes())


def there(p: Path) -> bool:
    return p.exists() or p.with_name(p.name + ".gz").exists()


def points(folder: Path, older=()):
    b = data(_latest(folder, older, "points"))
    h, p = _split(b)
    return read_list(b, p, h, "s", 3)[0]


def _latest(folder: Path, older, name) -> Path:
    """某个文件最近一次写在哪里：没有变过的文件不会重写，要到前面的文件夹里找。"""
    return next((d / name for d in (folder, *older) if there(d / name)), folder / name)


def read_mesh(folder: Path, older=()):
    """读 polyMesh：points、面（offsets, labels）、owner、neighbour、patches。older: 缺的文件依次到这些文件夹里找。"""
    pts = points(folder, older)
    b = data(_latest(folder, older, "faces"))
    h, p = _split(b)
    if h["cls"] == "faceCompactList":
        off, p = read_list(b, p, h, "l")
        lab, _ = read_list(b, p, h, "l")
    elif h["binary"]:                                                 # 逐个写的二进制面（cfMesh）：点数（编号…）
        w, m = 8 if h["l8"] else 4, re.compile(rb"\s*(\d+)\s*\(").match(b, _skip(b, p))
        ln, at, p, one = [], [], m.end(), re.compile(rb"\s*(\d+)\s*\(")
        for _ in range(int(m[1])):
            m = one.match(b, p)
            ln.append(int(m[1]))
            at.append(m.end())
            p = m.end() + ln[-1] * w + 1
        off = np.r_[0, np.cumsum(ln)]
        i = np.repeat(np.array(at) - off[:-1] * w, ln)[:, None] + np.arange(off[-1])[:, None] * w + np.arange(w)
        lab = np.frombuffer(np.frombuffer(b, np.uint8)[i].tobytes(), "<i8" if h["l8"] else "<i4")
    else:
        rows = re.findall(rb"\d+\s*\(([\d\s]+)\)", b[p:])         # 超过 10 个点的面会分行写
        ln = [len(r.split()) for r in rows]
        off, lab = np.r_[0, np.cumsum(ln)], np.array(b" ".join(rows).split(), int)
    res = []
    for n in ("owner", "neighbour"):
        b = data(_latest(folder, older, n))
        h, p = _split(b)
        res.append(read_list(b, p, h, "l")[0])
    res[1] = res[1][res[1] >= 0]                                      # cfMesh 给边界上的面也写了邻居：-1
    return {"points": np.array(pts), "off": np.array(off), "lab": np.array(lab), "owner": np.array(res[0]), "neighbour": np.array(res[1]), "patches": read_boundary(_latest(folder, older, "boundary"))}


def read_boundary(path: Path):
    t = data(path).decode("latin1")
    t = t[t.find("}") + 1:]
    out = {}
    for m in re.finditer(r"([\w.:-]+)\s*\{([^{}]*)\}", t):
        d = dict(re.findall(r"(\w+)\s+([^;]+);", m[2]))
        if "startFace" in d:
            out[m[1]] = {"type": d["type"].strip(), "start": int(d["startFace"]), "n": int(d["nFaces"])}
    return out


def patch_points(mesh, name):
    """某个边界的点，顺序和 OpenFOAM 的 patch.meshPoints() 一致；同时返回面（用局部点号）。"""
    q = mesh["patches"][name]
    a, b = mesh["off"][q["start"]], mesh["off"][q["start"] + q["n"]]
    lab = mesh["lab"][a:b]
    u, first, inv = np.unique(lab, return_index=True, return_inverse=True)
    order = np.argsort(first)
    rank = np.empty_like(order)
    rank[order] = np.arange(len(order))
    return u[order], rank[inv], mesh["off"][q["start"]:q["start"] + q["n"] + 1] - a


NCOL = {"Scalar": 1, "Vector": 3, "SymmTensor": 6, "Tensor": 9, "SphericalTensor": 1}


def ncol(cls: str) -> int:
    """场的类名 -> 每个值几个分量；不是场就返回 0。"""
    m = re.fullmatch(r"(?:vol|surface|point|area|edge)(Scalar|Vector|SymmTensor|Tensor|SphericalTensor)Field(?:::Internal)?", cls)
    return NCOL[m[1]] if m else 0


def head(path: Path) -> tuple:
    """只看文件开头：(类名, 量纲的七个指数)。"""
    import gzip
    q = path if path.exists() else path.with_name(path.name + ".gz")
    with (gzip.open(q) if q.suffix == ".gz" else open(q, "rb")) as f:
        b = f.read(3000)
    m, d = re.search(rb"class\s+([\w<>:]+)", b), re.search(rb"dimensions\s*\[([^\]]*)\]", b)
    try:
        v = [float(x) for x in d[1].split()] if d else []
    except ValueError:
        v = []
    return (m[1].decode() if m else ""), tuple([*v, *[0.0] * 7][:7])


_MARK = re.compile(rb'List<(\w+)>\s*(\d+)\s*\(|"[^"\n]*"|[(){};]')
_SIZE = {b"scalar": 1, b"vector": 3, b"symmTensor": 6, b"tensor": 9, b"sphericalTensor": 1}


def _pass(b, p, h):
    """跳过字典里一个键的值，返回它后面的位置。值里可以有括号、小字典和二进制列表。"""
    depth = 0
    while True:
        m = _MARK.search(b, p)
        if not m:
            return len(b)
        p, c = m.end(), m[0]
        if m[1]:
            if h["binary"] and (m[1] in _SIZE or m[1] == b"label"):
                p += int(m[2]) * ((8 if h["l8"] else 4) if m[1] == b"label" else _SIZE[m[1]] * (4 if h["s4"] else 8)) + 1
            else:
                depth += 1
        elif c in (b"(", b"{"):
            depth += 1
        elif c in (b")", b"}"):
            depth -= 1
            if depth < 0:
                return m.start()
        elif c == b";" and depth <= 0:
            return p


def macros(path: Path, b: bytes) -> bytes:
    """手写的初始场里常有 #include 和 $名字，换成实际的值；认不出的原样留着。"""
    from . import dicts
    t = b.decode("utf-8", "replace")
    for _ in range(3):
        t = re.sub(r'^[ \t]*#include(?:IfPresent)?\s+"([^"$<]+)"', lambda m: (lambda f: re.sub(r"FoamFile\s*\{[^}]*\}", "", f.read_text(encoding="utf-8", errors="replace"), count=1) if f.is_file() else "")(path.parent / m[1]), t, flags=re.M)
    for _ in range(4):
        try:
            d = dicts.parse(t, keep=True)
        except config.SimError:
            break
        n = lambda m: (lambda v: v if isinstance(v, str) else m[0])(dicts.find(d, (m[1] or m[2]).strip(":/.").replace("/", ".")))
        u = re.sub(r"\$\{([\w.:/]+)\}|\$([\w:/.][\w./:]*)", n, dicts.blank(t))
        if u == t:
            break
        t = u
    return t.encode()


class Bounds(dict):
    """{边界: 值或 None}，types 里是每个边界的类型。"""

    def __init__(self):
        super().__init__()
        self.types = {}


def read_field(path: Path):
    """读一个场：返回 (内部值, {边界: 值或 None})。uniform 返回形状 (ncol,) 的一维数组。"""
    b = data(path)
    if len(b) < 2e6 and re.search(rb"\$[\w{:/.]|#include", b) and not re.search(rb"format\s+binary", b[:2000]):
        b = macros(path, b)
    h, p = _split(b)
    n = ncol(h["cls"])
    if not n:
        raise ValueError(f"{path.name} 不是场（{h['cls']}）")

    def value(p):
        p = _skip(b, p)
        if b[p:p + 7] == b"uniform":
            e = b.find(b";", p)
            try:
                return np.array(b[p + 7:e].replace(b"(", b" ").replace(b")", b" ").split(), float), e
            except ValueError:                                        # 没能展开的 $名字
                return None, e
        m = re.compile(rb"nonuniform\s*(?:List<\w+>)?\s*").match(b, p)
        return read_list(b, m.end(), h, "s", n)
    k = re.compile(rb"\b(?:internalField|value|field)\s+(?=uniform|nonuniform)").search(b, p)
    inner, p = value(k.end()) if k else (None, p)
    if inner is None:
        raise ValueError(f"{path.name} 的 internalField 看不懂")
    out = Bounds()
    q = b.find(b"boundaryField", p)
    if q < 0:
        return inner, out
    q = b.find(b"{", q) + 1
    name, key = re.compile(rb'"?([^\s{}"]+)"?\s*\{'), re.compile(rb"([^\s;{}]+)\s*")
    while True:
        q = _skip(b, q)
        m = name.match(b, q)
        if not m:
            break
        q = m.end()
        val = None
        depth = 1
        while depth:
            q = _skip(b, q)
            if b[q:q + 1] == b"}":
                depth -= 1
                q += 1
                continue
            if b[q:q + 1] in (b";", b"{"):
                depth += b[q:q + 1] == b"{"
                q += 1
                continue
            k = key.match(b, q)
            if not k:
                return inner, out
            q = k.end()
            if b[q:q + 1] == b"{":
                depth += 1
                q += 1
            elif k[1] == b"value" and depth == 1 and re.match(rb"nonuniform|uniform", b[q:q + 10]):
                val, q = value(q)
                q = b.find(b";", q) + 1
            elif k[1] == b"type" and depth == 1 and (e := b.find(b";", q)) > 0:
                out.types[m[1].decode()] = b[q:e].strip().decode("utf-8", "replace")
                q = e + 1
            else:
                q = _pass(b, q, h)
        out[m[1].decode()] = val
    return inner, out
