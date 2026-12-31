"""自由算例：照官方算例的写法直接写 OpenFOAM 文件，能运行随软件带的任何一个求解程序。

算例文件夹里
  case.yaml   physics: openfoam，title、tutorial（参照的官方算例）、steps（依次运行的程序）、cores、time_limit
  算例/       可以改的 OpenFOAM 文件：system、constant、0 或 0.orig；要合并进来的别的网格放在子文件夹里
  计算/       每次运行时从 算例/ 复制过去，在这里运行
  网格/       划完网格时的状态：起点/（场和字典）、清单.json（当时各文件的指纹）、info.json

步骤写成一串命令，如 ["restore0", "blockMesh", "setFields", "interFoam"]。“子文件夹: 命令”表示在子文件夹里运行。
到最后一个划网格的程序为止算“网格”，其余算“求解”，这样只改求解设置时不用重划网格。
"""
from __future__ import annotations

import difflib
import fnmatch
import hashlib
import json
import posixpath
import re
import shlex
import shutil
import time
from pathlib import Path

import numpy as np

from .. import config
from ..config import SimError, read_json, write_json, write_text
from . import dicts, m4, runtime, windows
from . import tutorials as TU
from .files import points, read_boundary, read_mesh, there
from .solve import Watch, times

SRC = "算例"
KEYS = {"physics", "title", "tutorial", "steps", "cores", "time_limit", "notes"}
OWN = {"restore0", "cp", "mv", "rm", "mkdir", "sed", "m4", "gunzip", "createZeroDirectory", "remove0DirFields", "cleanTimeDirectories"}      # 不是 OpenFOAM 程序，由平台自己做
MESH = {"blockMesh", "snappyHexMesh", "snappyRefineMesh", "extrudeMesh", "extrude2DMesh", "extrudeToRegionMesh", "foamyHexMesh", "foamyQuadMesh", "PDRblockMesh", "PDRMesh", "cartesianMesh", "cartesian2DMesh", "tetMesh", "pMesh", "generateBoundaryLayers", "improveMeshQuality", "improveSymmetryPlanes",
        "polyDualMesh", "foamToTetDualMesh", "refineMesh", "refineHexMesh", "refineWallLayer", "applyBoundaryLayer", "collapseEdges", "combinePatchFaces", "mirrorMesh", "mergeMeshes", "stitchMesh", "createBaffles", "mergeOrSplitBaffles", "createPatch", "autoPatch", "splitMesh", "splitMeshRegions", "splitCells",
        "subsetMesh", "renumberMesh", "transformPoints", "rotateMesh", "scaleMesh", "moveMesh", "makeFaMesh", "attachMesh", "deformedGeom", "flattenMesh", "zipUpMesh", "removeFaces", "modifyMesh", "singleCellMesh", "orientFaceZone", "selectCells", "surfaceFeatureExtract", "surfaceBooleanFeatures"}
FIELDY = {"createPatch", "createBaffles", "mergeOrSplitBaffles", "splitMeshRegions", "subsetMesh", "mirrorMesh", "mergeMeshes", "stitchMesh", "extrudeToRegionMesh", "splitMesh", "renumberMesh", "collapseEdges", "refineMesh"}      # 会连带改动 0/ 里的场
SOLVE_ONLY = ("controlDict*", "fvSchemes*", "fvSolution*", "fvOptions*", "faSchemes*", "faSolution*", "faOptions*", "decomposeParDict*", "setFieldsDict*", "setAlphaFieldDict*", "setExpr*", "mapFieldsDict*", "changeDictionaryDict*", "optimisationDict*")
LONG = {"moveDynamicMesh", "foamyHexMesh"}
AFTER = {"foamToVTK", "foamToEnsight", "foamToSurface", "foamDataToFluent", "foamMeshToFluent", "postChannel", "noise", "postProcess", "particleTracks", "steadyParticleTracks", "foamFormatConvert", "engineSwirl", "cumulativeDisplacement", "temporalInterpolate", "wallFunctionTable", "pdfPlot"}


def is_solver(p):
    return p in LONG or bool(re.fullmatch(r"\w+Foam", p)) and not p.endswith("ToFoam")


# ---------------------------------------------------------------- 步骤
def parse(step: str):
    """"子文件夹: 程序 参数" -> (子文件夹, [程序, 参数...])。"""
    m = re.match(r"^\s*(?:([\w./-]+):\s+)?(.*\S)\s*$", str(step), re.S)
    if not m:
        raise SimError("steps 里有空的一步")
    try:
        a = shlex.split(m[2])
    except ValueError:
        raise SimError(f"步骤写得不对，引号没有配对：{step}") from None
    d = (m[1] or "").strip("/").removeprefix("./")
    return "" if d == "." else d, a


def prog(a):
    """这一步是哪个程序；求解程序带 -postProcess 时只是后处理，不算求解。"""
    return "postProcess" if "-postProcess" in a else a[0]


def split(steps):
    """分成 (网格步骤, 求解步骤)。"""
    p = [prog(parse(s)[1]) for s in steps]
    first = next((i for i, x in enumerate(p) if is_solver(x) and x not in ("potentialFoam", "overPotentialFoam", *LONG)), next((i for i, x in enumerate(p) if is_solver(x) and x != "foamyHexMesh"), len(p)))
    last = max((i for i, x in enumerate(p[:first]) if x in MESH or x.endswith("ToFoam") and x != "chemkinToFoam" or "-createBlockMesh" in steps[i]), default=-1)
    while last + 1 < first and p[last + 1] == "topoSet" and "setsToZones" in p[last + 1:first]:      # 分区跟着网格走
        last += 1
    while -1 < last < first - 1 and p[last + 1] in ("rm", "mv", "cp") and "polyMesh" in steps[last + 1]:      # 把划好的网格挪到该在的地方
        last += 1
    return steps[: last + 1], steps[last + 1:]


def main_solver(steps):
    """主要的求解程序和它所在的文件夹：最后一个求解程序。foamyHexMesh 只划网格，不算。"""
    r = [(d, a) for d, a in map(parse, steps) if is_solver(prog(a)) and a[0] != "foamyHexMesh"]
    r = [x for x in r if x[1][0] not in ("potentialFoam", "overPotentialFoam")] or r
    return (r[-1][1][0], r[-1][0]) if r else (None, next((d for d, a in map(parse, reversed(steps)) if a[0] in MESH), "") if steps else "")


# ---------------------------------------------------------------- 文件
def files(case: Path) -> dict:
    """算例/ 里的全部文件：{相对路径: 路径}"""
    r = case / SRC
    return {p.relative_to(r).as_posix(): p for p in sorted(r.rglob("*")) if p.is_file()} if r.exists() else {}


def is_text(p: Path) -> bool:
    if p.suffix in (".gz", ".stl", ".STL", ".obj", ".vtk", ".msh", ".dat") and p.stat().st_size > 60000 or p.suffix == ".gz":
        return False
    with open(p, "rb") as f:
        return b"\0" not in f.read(4096)


def inside(case: Path, rel: str) -> Path:
    """算例/ 里的一个路径，不许跑到外面去。"""
    rel = str(rel).replace("\\", "/").strip().removeprefix("./").removeprefix(SRC + "/").lstrip("/")
    root = (case / SRC).resolve()
    q = (root / rel).resolve()
    if q != root and root not in q.parents or not rel:
        raise SimError(f"文件路径不对：{rel or '空'}。写相对算例文件夹的路径，如 system/controlDict")
    return root / rel


def sha(p: Path) -> str:
    return hashlib.sha1(p.read_bytes()).hexdigest()[:16]


_sums: dict = {}


def sums(case: Path) -> dict:
    """各文件内容的指纹。没改过的文件不重复读。"""
    out = {}
    for k, p in files(case).items():
        s = p.stat()
        key = (str(p), s.st_size, s.st_mtime_ns)
        if key not in _sums:
            if len(_sums) > 20000:
                _sums.clear()
            _sums[key] = sha(p)
        out[k] = _sums[key]
    return out


def for_mesh(rel: str, steps) -> bool:
    """这个文件改了以后要不要重划网格。"""
    top, _, rest = rel.partition("/")
    if re.fullmatch(r"0(\.\w+)?", top):
        progs = [parse(s)[1][0] for s in steps]
        return "restore0" in progs and any(p in FIELDY for p in progs[progs.index("restore0"):])
    if top == "system":
        n = rel.rsplit("/", 1)[-1]
        return not any(fnmatch.fnmatch(n, q) for q in SOLVE_ONLY) and ("Dict" in n or "mesh" in n.lower() or "block" in n.lower())
    if top == "constant":
        return bool(re.match(r"(polyMesh|triSurface|geometry|extendedFeatureEdgeMesh|faMesh)", rest)) or "/polyMesh/" in rest or rest.endswith(("Dict.m4", "blockMeshDict"))
    return not rel.startswith(("All", "README", "log.")) and "/" in rel


def mesh_key(case: Path, raw: dict):
    steps, _ = split(raw.get("steps") or [])
    h = hashlib.sha1(json.dumps(steps, ensure_ascii=False).encode())
    for k, v in sums(case).items():
        if for_mesh(k, steps):
            h.update(f"{k}={v}\n".encode())
    return h.hexdigest()[:16]


def solve_key(case: Path, raw: dict):
    return hashlib.sha1(json.dumps([raw.get("steps"), sums(case)], ensure_ascii=False, sort_keys=True).encode()).hexdigest()[:16]


# ---------------------------------------------------------------- 开始一个算例、改文件
def start(case: Path, src: str) -> dict:
    """新开一个自由算例。src 是官方算例的路径，或 "empty"。返回 {steps, odd, notes, tutorial}。"""
    config.remove(case / SRC)
    root = case / SRC
    root.mkdir(parents=True)
    if src in ("empty", "空", ""):
        for d in ("system", "constant", "0"):
            (root / d).mkdir()
        return {"steps": [], "odd": [], "notes": [], "tutorial": None}
    t = runtime.foam().library()
    where = t.resolve(src)
    return {**TU.begin(t, where, root), "tutorial": where}


def adopt(src, to, job=None) -> dict:
    """把 src 这个方案（平台自己写的流动或传热算例，网格已经划好）变成 to 这个自由算例，接着换求解程序或改字典。"""
    from .solve import prepare
    info, spec = src.info, src.spec()
    if spec["physics"] not in ("flow", "heat"):
        raise SimError("只有流场和传热的方案能这样接着改")
    if src.status()["mesh"] != "ok":
        raise SimError("当前方案还没有划好的网格，先用 mesh 划网格")
    tmp = to.dir / "接着改"
    config.remove(tmp)
    try:
        for d in ("几何", "网格"):
            shutil.copytree(src.dir / d, tmp / d)
        fc = src.dir / "计算" / "constant"
        for p in [*fc.glob("polyMesh"), *fc.glob("*/polyMesh")]:
            shutil.copytree(p, tmp / "计算" / "constant" / p.relative_to(fc))
        plan = prepare(tmp, info, spec, job)
        config.remove(to.dir / SRC)
        for d in ("system", "constant", "0"):
            if (tmp / "计算" / d).exists():
                shutil.copytree(tmp / "计算" / d, to.dir / SRC / d)
    finally:
        config.remove(tmp)
    return {"steps": [plan["app"]], "odd": [], "notes": [f"网格沿用方案 {src.name} 的，边界名字不变，长度单位已经是米"], "tutorial": None}


def describe(case: Path, raw: dict, room: int = 6500) -> str:
    """自由算例的样子：步骤、文件清单和主要文件的内容。"""
    fs = files(case)
    app, folder = main_solver(raw.get("steps") or [])
    L = [f"步骤：{'　→　'.join(raw.get('steps') or []) or '还没有写'}"]
    if folder:
        L.append(f"主算例在子文件夹 {folder}/ 里，其余文件夹是它要用的别的网格")
    pre = folder + "/" if folder else ""
    size = lambda n: f"{n} B" if n < 1024 else f"{n / 1024:.0f} KB" if n < 1048576 else f"{n / 1048576:.1f} MB"

    def order(k):
        a = k.removeprefix(pre) if k.startswith(pre) else "zz"
        n = a.rsplit("/", 1)[-1]
        return (["controlDict", "blockMeshDict", "blockMeshDict.m4"].index(n) if n in ("controlDict", "blockMeshDict", "blockMeshDict.m4") else 3 if a.startswith("constant") else 4 if re.match(r"0(\.orig)?/", a) else 5 if n in ("setFieldsDict", "topoSetDict", "createPatchDict", "snappyHexMeshDict") else 6 if n == "fvSolution" else 7 if n == "fvSchemes" else 8, k)
    text = [k for k in sorted(fs, key=order) if is_text(fs[k]) and "polyMesh/" not in k and not re.search(r"\.(stl|STL|obj|vtk|msh|eMesh|csv|dat|gz)$", k) and not k.endswith("decomposeParDict")]
    shown, body, left = [], [], room
    for k in text:
        b = dicts.compact(fs[k].read_text(encoding="utf-8", errors="replace"))
        if len(b) + len(k) + 8 <= left and len(b) < max(2600, room // 3):
            body.append(f"== {k}\n{b}")
            shown.append(k)
            left -= len(b) + len(k) + 8
    rest = [f"{k}（{size(p.stat().st_size)}）" for k, p in fs.items() if k not in shown and "polyMesh/" not in k]
    mesh = sorted({k.split("polyMesh/")[0] + "polyMesh" for k in fs if "polyMesh/" in k})
    if mesh:
        L.append("已有网格：" + "、".join(mesh))
    L.append("下面是主要文件的内容（去掉了文件头和注释，排版压紧了）。" + (f"没有列出内容的：{'、'.join(rest[:60])}" + (f" 等 {len(rest)} 个" if len(rest) > 60 else "") + f"。要看就用 files 读 {SRC}/ 加上路径。" if rest else ""))
    return "\n".join([*L, *body])


def patches(case: Path) -> dict:
    """划好的网格里有哪些边界：{区域: {名字: 类型}}。"""
    r = read_json(case / "几何" / "faces.json") or {}
    out = {}
    for f in r.get("faces") or []:
        for b in f.get("bodies") or [""]:
            out.setdefault(b, {})[f["name"]] = f.get("type") or ""
    return out


def estimate(case: Path, raw: dict, cells: int) -> float | None:
    """要推进多少“单元·步”；时间步长会自己变的估不出来。"""
    app, folder = main_solver(raw.get("steps") or [])
    f = case / SRC / folder / "system" / "controlDict"
    try:
        d = dicts.parse(f.read_text(encoding="utf-8", errors="replace"))
        a, b, dt = (float(d.get(k, v)) for k, v in (("startTime", 0), ("endTime", "x"), ("deltaT", "x")))
    except (OSError, SimError, ValueError, TypeError):
        return None
    if str(d.get("adjustTimeStep", "no")).lower() in ("yes", "on", "true") or dt <= 0:
        return None
    return cells * (b - a) / dt


def near(t: str, a: str) -> str:
    """文件里和要找的文字最像的一段，没有像的就是空。"""
    L, q = t.splitlines(), [x.strip() for x in a.strip().splitlines()]
    n = len(q)
    got = [(difflib.SequenceMatcher(None, [x.strip() for x in L[i: i + n]], q, False).ratio() if n > 1 else difflib.SequenceMatcher(None, L[i].strip(), q[0], False).ratio(), -i) for i in range(max(len(L) - n + 1, 1))] if L and n else []
    r, i = max(got, default=(0, 0))
    return "\n".join(L[-i: -i + min(n, 40)]) if r > 0.45 else ""


def change(case: Path, new: dict | None = None, edits: list | None = None, put: dict | None = None):
    """改文件。new: {路径: 全文，None 表示删除}；edits: [{file, find, replace}]；put: {路径: {条目: 值}}。有一处不对就全部不改。"""
    old = {}
    for k in [*(new or {}), *((e.get("file") or "") for e in edits or []), *(put or {})]:
        p = inside(case, k)
        for q in [p] if not re.search(r"[*?]", p.name) else p.parent.glob(p.name):
            old[q] = q.read_bytes() if q.is_file() else None if not q.exists() else ...
    try:
        return _change(case, new, edits, put)
    except SimError as e:
        for q, b in old.items():
            if isinstance(b, bytes):
                q.parent.mkdir(parents=True, exist_ok=True)
                q.write_bytes(b)
            elif b is None and q.is_file():
                q.unlink()
        if len(new or {}) + len(edits or []) + len(put or {}) > 1:
            raise SimError(f"{e}\n这次的改动全部没有生效，改正后整个重写一遍") from None
        raise


def _change(case, new, edits, put):
    done = []
    for k, v in (new or {}).items():
        p = inside(case, k)
        if v is None:
            hit = [p] if p.exists() else sorted(p.parent.glob(p.name)) if re.search(r"[*?]", p.name) else []
            if not hit:
                raise SimError(f"没有文件 {k}，删不了")
            for q in hit:
                config.remove(q)
        else:
            if p.is_dir():
                raise SimError(f"{k} 是文件夹，不能写成文件")
            if isinstance(v, str) and re.match(r"\s*tutorial:\s*\S+\s*$", v):        # 直接取官方算例里的一个文件
                v, lib = v.split(":", 1)[1].strip().strip("/"), runtime.foam().library()
                v = v.removeprefix("tutorials/")
                if v not in lib.files:
                    raise SimError(f"官方算例里没有文件 {v}")
                p.parent.mkdir(parents=True, exist_ok=True)
                p.write_bytes(lib.read(v))
            elif isinstance(v, str) and (m := re.match(r"\s*输入[:：/]\s*([^\n]+?)\s*$", v)):          # 用户导入的文件
                src = next((q for q in (case / "输入" / m[1], case.parent.parent / "输入" / m[1]) if q.is_file() and "输入" in q.resolve().parts), None)
                if not src:
                    raise SimError(f"没有导入的文件 {m[1]}")
                p.parent.mkdir(parents=True, exist_ok=True)
                shutil.copy2(src, p)
            else:
                write_text(p, header(v if isinstance(v, str) else dicts_text(v), k))
        done.append(k)
    for e in edits or []:
        p = inside(case, e.get("file") or "")
        if not p.is_file():
            raise SimError(f"没有文件 {e.get('file')}")
        t, a = p.read_text(encoding="utf-8", errors="replace"), e.get("find") or ""
        n = t.count(a) if a else 0
        if not n and a.strip():                                       # 只差空格和换行也算找到
            m = list(re.finditer(r"\s*".join(map(re.escape, re.findall(r"[^\s{}();]+|[{}();]", a))), t))
            if len(m) == 1 or m and e.get("all"):
                for x in reversed(m):
                    t = t[:x.start()] + str(e.get("replace") or "").strip() + t[x.end():]
                write_text(p, t)
                done.append(e["file"])
                continue
            n = len(m)
        if n != 1 and not (n > 1 and e.get("all")):
            raise SimError(f"{e['file']} 里" + ("没有找到要替换的文字" if not n else f"有 {n} 处相同的文字，写长一点让它只对应一处，或者加 all: true 全部替换") + f"：{a[:80]!r}" + (f"\n那里现在是：\n{x}" if not n and (x := near(t, a)) else ""))
        write_text(p, t.replace(a, str(e.get("replace") or "")))
        done.append(e["file"])
    added = []
    for k, d in (put or {}).items():
        p = inside(case, k)
        if not p.is_file():
            raise SimError(f"没有文件 {k}，先用 files 写出来")
        if not isinstance(d, dict):
            raise SimError("set 的写法：{文件: {条目: 值}}，条目用点分层，如 {\"system/controlDict\": {\"endTime\": 5}}")
        t = p.read_text(encoding="utf-8", errors="replace")
        for n, v in d.items():
            n = n.replace("/", ".") if "/" in n and "(" not in n else n
            old = dicts.find(dicts.parse(t), n) if v is not None else ""
            t = dicts.put(t, n, keep(old, v))
            if old is None:
                added.append(f"{k} 的 {n}")
        write_text(p, t)
        done.append(k)
    return list(dict.fromkeys(done)), added


def keep(old, v):
    """只给了数时，原来写在数前面的量纲或 uniform 留着：[0 2 -1 0 0 0 0] 1e-6、uniform (0 0 0)。原来是列表（如 blocks），新写的漏了外面的括号就补上。"""
    if isinstance(old, str) and isinstance(v, str) and re.fullmatch(r"\(.*\)", old.strip(), re.S) and dicts._close(old.strip(), 0) == len(old.strip()) - 1 and re.match(r"[A-Za-z\d.+-]", v.strip()) and not re.match(r"\d+\s*[({]|List<|\w*uniform\b", v.strip()):
        return f"({v.strip().rstrip(';')})"
    if not isinstance(old, str) or isinstance(v, bool) or not isinstance(v, (int, float, list, tuple)):
        return v
    m = re.fullmatch(r"((?:uniform\s+|constant\s+)?(?:\w+\s+)?(?:\[[^\]]*\]\s*)?)(\([^()]*\)|[-+]?(?:\d+\.?\d*|\.\d+)(?:[eE][-+]?\d+)?)", old.strip())
    return v if not m or not m[1].strip() or isinstance(v, (int, float)) == m[2].startswith("(") else m[1] + dicts.value(v)


def apply(case: Path, raw: dict, changes: dict) -> dict:
    """方案对比用：changes 里写成“文件: {条目: 值}”或“文件:条目: 值”的改文件，其余（steps、cores、title）改 case.yaml。返回新的 raw。"""
    raw, put = dict(raw), {}
    for k, v in (changes or {}).items():
        f, _, e = k.partition(":")
        if e:
            put.setdefault(f.strip(), {})[e.strip()] = v
        elif isinstance(v, dict):
            put.setdefault(f.strip(), {}).update(v)
        elif k in KEYS:
            raw[k] = v
        else:
            raise SimError(f"改动 {k} 看不懂。改文件写成 {{\"constant/transportProperties\": {{\"nu\": 1e-5}}}}，也可以写 \"constant/transportProperties:nu\"")
    for f, d in put.items():
        p = inside(case, f)
        if not p.is_file():
            raise SimError(f"没有文件 {f}")
        have = dicts.parse(p.read_text(encoding="utf-8", errors="replace"))
        for e in d:
            if dicts.find(have, e) is None:
                raise SimError(f"{f} 里没有 {e}。最上层有：{'、'.join(k for k in have if k != 'FoamFile')}")
    change(case, None, None, put)
    return raw


def refine(case: Path, f: float) -> str:
    """整体加密或变粗：每个方向的单元数乘以 f。返回改了什么；改不了就说明原因。"""
    done, fs = [], files(case)
    for k, p in fs.items():
        n = p.name
        if n == "blockMeshDict":
            t = p.read_text(encoding="utf-8", errors="replace")
            q = dicts.blank(t)
            hits = list(re.finditer(r"\bhex\s*\([^()]*\)\s*(?:[A-Za-z_]\w*\s*)?\(\s*(\d+)\s+(\d+)\s+(\d+)\s*\)", q))
            if not hits:
                raise SimError(f"{k} 里的单元数是用变量写的，不能自动加密。改用 kind=runs，每个方案自己写网格的改动")
            for m in reversed(hits):
                a = m.start(1)
                t = t[:a] + " ".join(str(max(1, round(int(x) * f)) if int(x) > 1 else 1) for x in m.groups()) + t[m.end(3):]
            write_text(p, t)
            done.append(k)
        elif n == "meshDict":
            d = dicts.parse(p.read_text(encoding="utf-8", errors="replace"))
            sizes = [k2 for k2 in ("maxCellSize", "boundaryCellSize", "minCellSize") if number(str(d.get(k2) or ""), None)]
            if sizes:
                change(case, None, None, {k: {k2: number(d[k2]) / f for k2 in sizes}})
                done.append(k)
    if not done:
        raise SimError("这个算例的网格不是由 blockMesh 或 cfMesh 从尺寸生成的，不能自动加密。改用 kind=runs，每个方案自己写网格的改动")
    for k, p in fs.items():                                           # 固定时间步的瞬态：网格细了时间步也要小
        if k.endswith("system/controlDict"):
            d = dicts.parse(p.read_text(encoding="utf-8", errors="replace"))
            fixed = str(d.get("adjustTimeStep") or "no") not in ("yes", "on", "true")
            top = k[: -len("system/controlDict")]
            if fixed and top + "system/fvSchemes" in fs and "steadyState" not in str(dicts.find(dicts.parse(fs[top + "system/fvSchemes"].read_text(encoding="utf-8", errors="replace")), "ddtSchemes.default")) and number(str(d.get("deltaT") or ""), None):
                v = {"deltaT": float(f"{number(d['deltaT']) / f:.4g}")}
                if str(d.get("writeControl") or "timeStep").strip() == "timeStep" and number(str(d.get("writeInterval") or ""), None):
                    v["writeInterval"] = max(1, round(number(d["writeInterval"]) * f))
                change(case, None, None, {k: v})
    return "、".join(done)


def dicts_text(d):
    from .files import dump
    if not isinstance(d, dict):
        raise SimError("文件内容要写成文字")
    return dump(d)


def header(t: str, rel: str) -> str:
    """没有写文件头的字典补上文件头。"""
    n = rel.rsplit("/", 1)[-1]
    if "FoamFile" in t or not re.match(r"(.*/)?(system|constant|0|0\.orig)/", rel) or re.search(r"\.(gz|stl|obj|csv|m4|vtk|dat|msh|inp|txt|py)$", n, re.I) or n.startswith("All") or "triSurface" in rel or "geometry" in rel:
        return t if t.endswith("\n") else t + "\n"
    from .files import HEAD
    cls = "dictionary"
    if re.match(r"(.*/)?0(\.orig)?/", rel):
        m = re.search(r"internalField\s+(?:non)?uniform\s*(?:List<(\w+)>)?\s*([(\d.+-])", t)
        dims = re.search(r"dimensions\s*\[([^\]]*)\]", t)
        cls = "volScalarField"
        if m and (m[1] == "vector" or m[2] == "(" and len(re.search(r"uniform\s*\(([^)]*)\)", t)[1].split() if re.search(r"uniform\s*\(([^)]*)\)", t) else []) == 3):
            cls = "volVectorField"
        elif m and (m[1] == "symmTensor" or m[2] == "(" and len((re.search(r"uniform\s*\(([^)]*)\)", t) or ["", ""])[1].split()) == 6):
            cls = "volSymmTensorField"
        if not dims:
            raise SimError(f"{rel} 没有写 dimensions")
    elif n == "g" or n.endswith(".uniform"):
        cls = "uniformDimensionedVectorField"
    return HEAD.format(fmt="ascii", arch="", cls=cls, loc=rel.rsplit("/", 1)[0], obj=n) + t.strip("\n") + "\n"


# ---------------------------------------------------------------- 检查
def check(case: Path, raw: dict) -> list:
    """运行前能看出来的问题。返回提醒，不能运行的直接报错。"""
    bad, note, fo = [], [], runtime.foam()
    steps = raw.get("steps")
    if not isinstance(steps, list) or not steps:
        raise SimError("还没有写 steps（依次运行的程序），例如 [\"blockMesh\", \"icoFoam\"]")
    fs = files(case)
    for s in steps:
        d, a = parse(s)
        if (far := next((x for x in a[1:] if x.startswith("../") and posixpath.normpath(posixpath.join(d or ".", x)).startswith("..")), None)):
            bad.append(f"步骤“{s}”要用算例文件夹外面的 {far}（多半是另一个算例算完的结果）。先把那个算例算完，把要用的文件放进来，再改这一步的路径")
        if a[0] not in OWN and not (re.fullmatch(r"\w+", a[0]) and exists(a[0])):
            import difflib
            tip = difflib.get_close_matches(a[0], programs(), 3, 0.6)
            bad.append(f"步骤“{s}”：这套 OpenFOAM 里没有程序 {a[0]}" + (f"，相近的有 {'、'.join(tip)}" if tip else ""))
    app, folder = main_solver(steps)
    pre = folder + "/" if folder else ""
    for n in ("system/controlDict", *(("system/fvSchemes", "system/fvSolution") if app and pre + "constant/regionProperties" not in fs else ())):
        if pre + n not in fs and not any(re.match(r"(cp|mv) ", parse(s)[1][0] + " ") for s in steps) and n not in fs:
            bad.append(f"缺少 {pre + n}")
    ctl = "".join(p.read_text(encoding="utf-8", errors="replace") for k, p in fs.items() if k.endswith("system/controlDict"))
    for k, p in fs.items():
        if not re.search(r"(^|/)(system|constant|0|0\.orig)/", "/" + k) or "polyMesh" in k or p.suffix in (".gz", ".m4", ".obj", ".stl", ".STL", ".vtk", ".msh", ".csv", ".dat", ".inp", ".txt", ".eMesh") or p.stat().st_size > 400000 or not is_text(p):
            continue
        t = p.read_text(encoding="utf-8", errors="replace")
        q = dicts.blank(t)
        if "FoamFile" in t:
            try:
                dicts.items(q)
            except SimError as e:
                bad.append(f"{k}：{e}")
        elif p.name not in ctl:                                       # 没有文件头的只看 controlDict 里引用到的
            continue
        if re.search(r"#codeStream|#calc\b", q) or re.search(r"\b(type|motionSolver)\s+coded\w*\s*;|\bcodedFixedValue\b|\bcodedMixed\b|\bcodedFunctionObject\b", q):
            bad.append(f"{k} 用了要现场编译的代码（coded、#codeStream 或 #calc），这里没有编译器。算数改用 #eval{{...}}，边界条件改用 uniformFixedValue、exprFixedValue、codeless 的函数表，初始场改用 setExprFields 或 setFields")
        if re.search(r"\btype\s+externalCoupled\w*\s*;", q):
            bad.append(f"{k} 用了 externalCoupled，要和另一个程序同时运行、互相等待，这里不支持")
        if re.search(r"\btype\s+systemCall\s*;", q):
            bad.append(f"{k} 用了 systemCall，不允许在算例里运行系统命令")
    if bad:
        raise SimError("算例还不能运行：\n- " + "\n- ".join(bad[:12]))
    if app and app not in ("chemFoam", "financialFoam") and not any(re.match(re.escape(pre) + r"0(\.orig)?/", x) for x in fs):
        note.append("没有 0 或 0.orig 文件夹，求解程序会找不到初始场")
    return note


_progs = None


def programs() -> list:
    """这套 OpenFOAM 有哪些程序。"""
    global _progs
    if _progs is None:
        fo = runtime.foam()
        d = Path(fo.env.get("FOAM_APPBIN") or "")
        if not d.is_dir() and runtime.os.environ.get("SIM_TUTORIALS"):
            d = next((Path(runtime.os.environ["SIM_TUTORIALS"]).parent / "platforms").glob("*/bin"), d)
        _progs = sorted({p.stem if p.suffix.lower() == ".exe" else p.name for p in d.iterdir() if p.is_file() and p.suffix.lower() in ("", ".exe")}) if d.is_dir() else []
    return _progs


def exists(name):
    return name in programs() or not programs()


# ---------------------------------------------------------------- 运行
def _latest(cwd: Path, rel: str) -> str:
    """路径里的 latestTime 换成那里最后一个时间的文件夹。"""
    if "latestTime" not in rel:
        return rel
    a, _, b = rel.partition("latestTime")
    t = [(x, p.name) for p in (cwd / a).glob("*") if p.is_dir() and (x := number(p.name, None)) is not None]
    return f"{a}{max(t)[1] if t else '0'}{b}"


def _local(fc: Path, cwd: Path, rel: str) -> Path:
    q = (cwd / _latest(cwd, rel)).resolve()
    r = fc.resolve()
    if q != r and r not in q.parents:
        raise SimError(f"步骤里的路径 {rel} 不在算例文件夹里")
    return q


def own(fc: Path, cwd: Path, a: list):
    """平台自己做的几个步骤。"""
    c, opt, arg = a[0], [x for x in a[1:] if x.startswith("-")], [_latest(cwd, x.replace(":", "_") if config.WIN else x) for x in a[1:] if not x.startswith("-")]
    if c == "restore0":
        if (cwd / "0.orig").exists():
            config.remove(cwd / "0")
            shutil.copytree(cwd / "0.orig", cwd / "0")
    elif c == "cleanTimeDirectories":
        for q in cwd.glob("[0-9]*"):
            if q.is_dir() and number(q.name, 0) > 0:
                config.remove(q)
    elif c == "createZeroDirectory":
        raise SimError("步骤 createZeroDirectory 用不了，请直接写好 0 文件夹里的场")
    elif c == "remove0DirFields":
        i = a.index("-region") if "-region" in a else None
        d = cwd / "0" / a[i + 1] if i else cwd / "0"
        for f in a[i + 2 if i else 1:]:
            config.remove(d / f)
    elif c == "mkdir":
        for x in arg:
            _local(fc, cwd, x).mkdir(parents=True, exist_ok=True)
    elif c == "rm":
        for x in arg:
            for q in (sorted(cwd.glob(x)) if re.search(r"[*?\[]", x) else [cwd / x]):
                if _local(fc, cwd, str(q)) != fc.resolve():
                    config.remove(q)
    elif c in ("cp", "mv"):
        if len(arg) < 2:
            raise SimError(f"步骤写得不对：{' '.join(a)}")
        to = _local(fc, cwd, arg[-1])
        for x in arg[:-1]:
            got = sorted(cwd.glob(x)) if re.search(r"[*?\[]", x) else [cwd / x]
            for q in got:
                _local(fc, cwd, str(q))
                if not q.exists():
                    raise SimError(f"步骤“{' '.join(a)}”：没有 {x}")
                d = to if x.endswith("/.") or not to.is_dir() and (not arg[-1].endswith("/") or len(arg) == 2 and q.is_dir()) else to / q.name
                if q.resolve() == d.resolve() or q.resolve() in d.resolve().parents and c == "mv":
                    continue
                d.parent.mkdir(parents=True, exist_ok=True)
                if q.is_dir():
                    shutil.copytree(q, d, dirs_exist_ok=True, ignore=(lambda s, n, d=d: [x for x in n if (Path(s) / x).resolve() == d.resolve()]))
                else:
                    shutil.copy2(q, d)
                if c == "mv":
                    config.remove(q)
    elif c == "gunzip":
        import gzip
        for x in arg:
            q = _local(fc, cwd, x)
            if q.exists():
                q.with_suffix("").write_bytes(gzip.decompress(q.read_bytes()))
                q.unlink()
    elif c == "sed":
        a, to = (a[:a.index(">")], a[a.index(">") + 1]) if ">" in a[:-1] else (a, None)
        if not TU.sed(a[1:], lambda x: _local(fc, cwd, x), to):
            raise SimError(f"只支持 sed -i 's/旧/新/g' 文件 这种替换：{' '.join(a)}")
    elif c == "m4":
        if len(arg) != 2:
            raise SimError("m4 的写法：m4 模板文件 输出文件")
        write_text(_local(fc, cwd, arg[1]), m4.expand(_local(fc, cwd, arg[0]).read_text(encoding="utf-8", errors="replace")))


def control(fc: Path, name: str, default=None):
    """controlDict 里的一个值；写成变量或用了 include 时让 foamDictionary 去算。"""
    try:
        v = dicts.parse((fc / "system" / "controlDict").read_text(encoding="utf-8", errors="replace")).get(name)
    except (OSError, SimError):
        return default
    if isinstance(v, str) and re.search(r"[$#]", v) or v is None:
        try:
            code, t = runtime.run(["foamDictionary", "system/controlDict", "-entry", name, "-value"], fc, fc / "log.foamDictionary", check=False, timeout=30)
            v = t.strip().splitlines()[-1].strip() if not code and t.strip() else None
        except SimError:
            v = None
        config.remove(fc / "log.foamDictionary")
    return v if v is not None else default


def number(v, default=0.0):
    try:
        return float(v)
    except (TypeError, ValueError):
        return default


class Table(Watch):
    """自由算例的监测：postProcessing 里各种函数对象写出的表，每一列都读。名字写成“组.曲线”，同一组的画在一张图里。"""

    def __init__(self, *a):
        super().__init__(*a)
        self.cols, self.probe = {}, {}

    def read(self):
        for f in self.fc.glob("postProcessing/**/*"):
            if not f.is_file() or f.suffix not in (".dat", "") or f.stat().st_size > 5e7:
                continue
            rel = f.relative_to(self.fc / "postProcessing").parts
            if len(rel) >= 3 and number(rel[-2], None) is not None:
                self._table(f, " ".join(rel[:-2]))

    def _table(self, f, name):
        try:
            with open(f, "rb") as h:
                h.seek(self.pos.get(f, 0))
                b = h.read()
        except OSError:
            return
        n = b.rfind(b"\n") + 1
        self.pos[f] = self.pos.get(f, 0) + n
        kind = f.stem
        for ln in b[:n].decode("latin1").splitlines():
            if ln.startswith("#"):
                if m := re.match(r"#\s*Probe\s+(\d+)\s+\(([^)]*)\)", ln):
                    self.probe.setdefault(f, []).append("P%d" % (int(m[1]) + 1))
                elif (w := re.findall(r"[^\s()]+(?:\([^()]*\))?|\([^()]*\)", ln.lstrip("# "))) and w[0].startswith("Time"):
                    self.cols[f] = w[1:]
                continue
            v = re.findall(r"\([^()]*\)|[^\s()]+(?:\([^()]*\))?", ln)
            try:
                t = float(v[0])
            except (ValueError, IndexError):
                continue
            c, who = list(self.cols.get(f) or []), ""
            if len(v) > 1 and number(v[1].strip("()").split()[0] if v[1].strip("()") else "", None) is None:      # 第二列是面名或场名
                who, v, c = v[1], [v[0], *v[2:]], c[1:]
            x = [[number(q, None) for q in y.strip("()").split()] for y in v[1:]]
            if kind in ("force", "forces", "moment"):                 # 合力：总、压力、黏性，各三个分量
                flat = [q for y in x for q in y]
                for i, a in enumerate("xyz"):
                    if i < len(flat) and flat[i] is not None:
                        self.mon[f"{name}.{'M' if kind == 'moment' else 'F'}{a}"].append((t, flat[i]))
                continue
            for i, y in enumerate(x[:24]):
                lab = c[i] if i < len(c) and len(c) == len(x) else self.probe[f][i] if f in self.probe and i < len(self.probe[f]) else str(i + 1) if len(x) > 1 else ""
                if not y or any(q is None or not abs(q) < 1e200 for q in y) or lab.startswith(("location", "processor", "position")):
                    continue
                if f in self.probe:
                    g, lab = f"{name} {kind}", self.probe[f][i]
                elif who and kind == "fieldMinMax":
                    g = f"{name} {who}"
                else:
                    g, lab = name, " ".join(filter(None, (who, lab)))
                self.mon[f"{g}.{lab or kind}"].append((t, float(np.linalg.norm(y)) if len(y) > 1 else y[0]))


def regions(fc: Path) -> dict:
    """网格的各个区域：{名字: polyMesh 目录}；只有一个区域时名字是空的。"""
    c = fc / "constant"
    out = {p.parent.name: p for p in sorted(c.glob("*/polyMesh")) if any((p / x).exists() for x in ("owner", "owner.gz"))}
    if any((c / "polyMesh" / x).exists() for x in ("owner", "owner.gz")) and not (out and set(region_types(fc)) & set(out)):      # 分好区的，剩下那份没分区的网格不用
        out = {"": c / "polyMesh", **out}
    return out


def unit_cell(d: Path):
    from .files import write_polymesh
    p = np.array([[x, y, z] for z in (0, 1) for y in (0, 1) for x in (0, 1)], float)
    q = np.array([[0, 4, 6, 2], [1, 3, 7, 5], [0, 1, 5, 4], [2, 6, 7, 3], [0, 2, 3, 1], [4, 5, 7, 6]])
    write_polymesh(d, p, q, np.zeros(6, int), np.zeros(0, int), [("walls", "patch", 0, 6, {})])


def region_types(fc: Path) -> dict:
    """regionProperties 里写的 {区域: fluid 或 solid}。"""
    try:
        t = dicts.parse((fc / "constant" / "regionProperties").read_text(encoding="utf-8", errors="replace"))["regions"]
    except (OSError, SimError, KeyError):
        return {}
    return {r: "solid" if "solid" in k else "fluid" for k, v in re.findall(r"(\w+)\s*\(([^()]*)\)", t) for r in v.split()}


def _run(fc, steps, say, job, solver=None, walk=None):
    """依次运行。solver 是运行求解程序的函数 (cwd, 参数) -> 结果；walk 记下每一步以后网格的样子；返回最后一次求解的结果和提醒。"""
    res, notes, seen = None, [], {}
    for s in steps:
        d, a = parse(s)
        cwd = fc / d if d else fc
        job.check()
        if not cwd.is_dir():
            raise SimError(f"步骤“{s}”：没有文件夹 {d}")
        if a[0] in OWN:
            try:
                own(fc, cwd, a)
            except (SimError, OSError) as e:
                if res is None:
                    raise SimError(str(e)) from None
                notes.append(f"{s}：{str(e)[:300]}")                  # 算完以后的整理出错，不影响结果
            continue
        if solver and is_solver(prog(a)) and not (a[0] in ("potentialFoam", "overPotentialFoam") and any(is_solver(parse(x)[1][0]) for x in steps[steps.index(s) + 1:])):
            res = {**solver(d, a), "folder": d}
            continue
        k = (d, a[0])
        seen[k] = seen.get(k, 0) + 1
        log = cwd / (f"log.{a[0]}" + (f".{seen[k]}" if seen[k] > 1 else ""))
        say(f"{'先' if solver and not res else ''}运行 {a[0]}" + (f"（{d}）" if d else ""))
        if runtime.foam().kind == "windows":
            a = windows.literal(cwd, a)
        if not (cwd / "system" / "controlDict").exists() and not a[0].startswith("surface"):
            from .files import write_dict
            write_dict(cwd, "system/controlDict", {"application": a[0], "startFrom": "startTime", "startTime": 0, "stopAt": "endTime", "endTime": 1, "deltaT": 1, "writeControl": "timeStep", "writeInterval": 1})
        on_line = None
        if walk:
            a, on_line = walk.before(cwd, a, s, d, log)
        code, tail = runtime.run(a, fc, log, job=job, check=False, sub=d, on_line=on_line)
        if on_line and not code:
            settle(cwd)
        if walk and not code:
            walk.after(cwd, a, job)
        if code:
            why = runtime.explain(a[0], tail, code)
            if res is not None or a[0] in AFTER:                      # 算完以后的处理出错，不影响结果
                notes.append(f"{s}：{why[:300]}")
                continue
            raise SimError(f"步骤“{s}”没有成功。{why}")
    return res, notes


SPACED = re.compile(rb'(?m)^([ \t]*)#[ \t]+(?=(include\w*|sinclude\w*|calc|codeStream|eval|inputMode|remove|ifeq|if|else|endif)[ \t\r]*["{$\n\w])')     # “# include”中间有空格时 Mac 版的 OpenFOAM 读不了


def _lay(p: Path, q: Path):
    """把一个算例文件放进运行文件夹。有的写法在 Mac、Windows 上用不了，在这里换掉。"""
    q = q.with_name(q.name.replace(":", "_")) if config.WIN else q
    q.parent.mkdir(parents=True, exist_ok=True)
    if p.stat().st_size < 1 << 20 and is_text(p):
        t = p.read_bytes()
        new = SPACED.sub(rb"\1#", t)
        if runtime.foam().kind == "windows" and (b"FoamFile" in t or p.parent.name in ("system", "constant")):
            new = windows.adapt(p.name, new)
        if new != t:
            q.write_bytes(new)
            return
    shutil.copy2(p, q)


def _copy(case: Path, fc: Path):
    for p in (case / SRC).rglob("*"):                                 # 空文件夹也要有，有的程序不会自己建
        if p.is_dir():
            (fc / p.relative_to(case / SRC)).mkdir(parents=True, exist_ok=True)
    for k, p in files(case).items():
        _lay(p, fc / k)


def mesh(case: Path, raw: dict, say=None, job=None) -> dict:
    """运行网格步骤，检查质量，做出几何视图。每一步以后网格的样子都记下来，给界面看。"""
    from ..mesh.trace import Recorder
    rec = Recorder(case, None, say)
    try:
        return _mesh(case, raw, rec, job or runtime.Job())
    except SimError as e:
        rec.fail(e)
        raise
    finally:
        rec.close()


def _mesh(case, raw, say, job):
    from ..mesh import trace
    from . import steps as W
    check(case, raw)
    steps = raw["steps"]
    todo, _ = split(steps)
    app, folder = main_solver(steps)
    fc, out = case / "计算", case / "网格"
    config.remove(fc)
    config.remove(out)
    _copy(case, fc)
    out.mkdir(parents=True)
    if (fc / "0.orig").exists() and not (fc / "0").exists() and not any(parse(s)[1][0] == "restore0" for s in steps):
        own(fc, fc, ["restore0"])
    _run(fc, todo, say, job, walk=W.Walk(fc, say, todo, OWN, parse))
    base = fc / folder if folder else fc
    settle(base)
    if app == "chemFoam":                                             # 只算化学反应，没有空间网格：补一个单元，结果才有地方放
        unit_cell(base / "constant" / "polyMesh")
    regs = regions(base)
    if not regs and folder:                                           # 接着前一个算例的结果算，网格要等它算完才有：先看前一个的
        d = next((d for d in reversed([parse(s)[0] for s in todo]) if regions(fc / d if d else fc)), None)
        if d is not None:
            folder, base = d, fc / d if d else fc
            regs = regions(base)
    if not regs:
        raise SimError("运行完网格步骤，还没有网格（constant/polyMesh）。检查 steps 里有没有划网格的程序" if app else "没有得到网格（constant/polyMesh）")
    keep = out / "起点"
    for p in fc.rglob("*"):                                           # 记下现在的场和字典，以后重新求解从这里开始
        rel = p.relative_to(fc)
        if p.is_file() and not any(x in ("polyMesh", "triSurface", "extendedFeatureEdgeMesh", "geometry", "postProcessing") for x in rel.parts) and not p.name.startswith("log."):
            (keep / rel).parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(p, keep / rel)
    write_json(out / "清单.json", sums(case))
    say("检查网格质量")
    Ms = [] if trace.big(sum((p / n).stat().st_size for p in regs.values() for n in ("owner", "owner.gz") if (p / n).exists()) / 8) else [read_mesh(p) for p in regs.values()]
    if not any(x["key"] not in ("have", "check") for x in say.steps):   # 自带网格
        say.stage("have", (lambda p: W.draw(p, Ms)) if Ms else None, {"单元": sum(trace.cells(M) for M in Ms)})
    say.begin("check", cmd="checkMesh", tool="checkMesh")
    info = geometry(case, base, regs)
    q = quality(case, base, regs, job)
    cells = sum(x["cells"] for x in q.values())

    def worst(p):
        k = W.room(p, Ms)
        for M in Ms:
            p.worst(M, k)
        p.merge()
    num = [x for x in q.values() if x.get("max_non_ortho") is not None]
    say.stage("check", worst if Ms else None, {"单元": cells, "区域": len(regs) if len(regs) > 1 else None, **({"最大非正交角": f"{max(x['max_non_ortho'] for x in num):.3g}°", "最大偏斜": f"{max(x['max_skewness'] or 0 for x in num):.3g}"} if num else {}), "结论": "可以计算" if all(x.get("ok") for x in q.values()) else "有的指标超标，官方算例常有这种情况，一般照样能算"})
    m = {"cells": cells, "bodies": {k: {"cells": v["cells"], "mesher": next((parse(s)[1][0] for s in reversed(todo) if parse(s)[1][0] in ("blockMesh", "snappyHexMesh", "extrudeMesh", "cartesianMesh", "tetMesh", "pMesh", "foamyHexMesh", "foamyQuadMesh", "PDRblockMesh", "cartesian2DMesh", "extrude2DMesh") or parse(s)[1][0].endswith("ToFoam")), "已有的网格"), "size": None, "finest": None} for k, v in q.items()},
         "quality": q, "folder": folder, "free": True, "dim": info["dim"]}
    write_json(out / "info.json", m)
    return m


AUX = {"cellLevel", "pointLevel", "level0Edge", "surfaceIndex", "refinementHistory", "thickness", "thicknessFraction", "nSurfaceLayers", "cellToRegion", "cellDist", "uniform", "refHistory"}


def settle(fc: Path):
    """有的网格程序把结果写到时间文件夹里（0/polyMesh、1/polyMesh…）。求解从最新的网格开始：都归到 constant 里。"""
    t = sorted((x, p) for p in fc.glob("[0-9]*") if p.is_dir() and (x := number(p.name, None)) is not None)
    for x, p in t:
        for q in [*p.glob("polyMesh"), *p.glob("*/polyMesh")]:
            to = fc / "constant" / q.relative_to(p)
            if any(there(q / n) for n in ("faces", "points")):
                if there(q / "faces"):                                # 整套新网格：旧的不能留
                    config.remove(to)
                shutil.copytree(q, to, dirs_exist_ok=True)
            config.remove(q)
        if x > 0 and all(k.name.split(".")[0] in AUX or k.is_dir() and not any(k.iterdir()) for k in p.iterdir()):
            config.remove(p)


def quality(case, fc, regs, job):
    from ..mesh.plan import read_check
    out = {}
    solo = next(iter(regs)) if len(regs) == 1 else None
    if not (fc / "system" / "fvSchemes").exists() or not (fc / "system" / "fvSolution").exists():
        from ..mesh.plan import ensure_control
        ensure_control(fc)
    for r in regs:
        log = case / "网格" / f"checkMesh.{r or 'main'}.log"
        code, _ = runtime.run(["checkMesh", *(["-region", r] if r else []), "-constant"], fc, log, job=job, check=False)
        q = read_check(log.read_text(encoding="utf-8", errors="replace"), code)
        if not q["cells"]:
            M = read_mesh(regs[r])
            q["cells"] = int(max(M["owner"].max(), M["neighbour"].max() if len(M["neighbour"]) else 0)) + 1
        q["usable"] = True                                            # 官方算例里有些网格过不了检查也照样能算，这里只提醒
        out[r or "流体"] = q
    return out


def forgotten(M, nc, name="") -> str:
    """empty 只能用在只有一层单元的方向上，每个单元前后各一个面。blockMeshDict 里漏写的外表面会悄悄变成 empty，求解器不报错，但那个方向的运动会被去掉。"""
    from .case import face_geometry
    E = [(n, np.arange(q["start"], q["start"] + q["n"])) for n, q in M["patches"].items() if q["type"] == "empty" and q["n"]]
    if not E:
        return ""
    i = np.concatenate([a for _, a in E])
    c, S = face_geometry(M, i)
    d = np.abs(S).argmax(1)
    bad = [k for k in range(3) if (d == k).sum() not in (0, 2 * nc)]
    rest = [np.arange(q["start"], q["start"] + q["n"]) for q in M["patches"].values() if q["type"] != "empty" and q["n"]]
    if not bad or rest and len(set(np.abs(face_geometry(M, np.concatenate(rest))[1]).argmax(1).tolist()) | {k for k in range(3) if (d == k).any()}) == 3 and len({k for k in range(3) if (d == k).any()}) == 2:
        return ""                                                     # 一维问题（四周都是 empty）：别的方向本来就没有运动，几层都一样
    k = min(bad, key=lambda k: (d == k).sum())
    at = d == k
    who = [n for n, a in E if np.isin(a, i[at]).any()]
    lo, hi = c[at].min(0), c[at].max(0)
    return (f"{name + '：' if name else ''}{at.sum()} 个朝 {'xyz'[k]} 方向的外表面被当成了 empty（边界 {'、'.join(who)}），可是网格在 {'xyz'[k]} 方向不止一层单元，这样算出来的结果是错的。"
            f"它们在 " + "，".join(f"{a} {lo[j]:.4g}～{hi[j]:.4g}" for j, a in enumerate("xyz")) + " m。" + ("blockMeshDict 的 boundary 里没有写到的外表面会自动归到 defaultFaces（empty）：" if "defaultFaces" in who else "") + "把这些面写进该属于的边界（wall、patch 等），场文件里也要有对应的条件，再划一次")


def official(case: Path) -> bool:
    """网格的写法和官方算例里的一模一样，没有改过。"""
    raw = config.from_yaml((case / "case.yaml").read_text(encoding="utf-8")) if (case / "case.yaml").is_file() else {}
    t, fs = str((raw or {}).get("tutorial") or ""), [p for p in (case / SRC).rglob("blockMeshDict*") if p.is_file()]
    if not t or not fs:
        return False
    lib = runtime.foam().library()
    near = [f for f in lib.files if f.startswith(t.split("/setups.orig")[0].rsplit("/", 1)[0] + "/") and "blockMeshDict" in f]
    return all(any(lib.read(f) == p.read_bytes() for f in near if f.rsplit("/", 1)[-1] == p.name) for p in fs)


def geometry(case: Path, fc: Path, regs: dict) -> dict:
    """从网格的边界得到几何视图和面的清单，这样几何页、点选、结果页都能照常用。"""
    from ..mesh.view import polygons
    from ..pack import pack
    kinds, P, N, T, F, L, faces, bodies, off, sheet, Q = region_types(fc), [], [], [], [], [], [], [], 0, [], []
    lo, hi, flat, axi, ids = np.full(3, np.inf), np.full(3, -np.inf), True, None, 0
    thin = {str(d.get("region")).strip() for f in fc.glob("system/**/extrudeToRegionMeshDict*") if f.is_file() for d in [dicts.parse(f.read_text(encoding="utf-8", errors="replace"))] if str(d.get("oneD")) in ("true", "yes", "on")}      # 一维的固体区域（热解板等）：侧面本来就全是 empty
    for r, d in regs.items():
        M = read_mesh(d)
        p = M["points"]
        lo, hi = np.minimum(lo, p.min(0)), np.maximum(hi, p.max(0))
        name = r or next(iter(kinds), "流体") if len(regs) == 1 else r or "主区域"
        nc = int(max(M["owner"].max(), M["neighbour"].max() if len(M["neighbour"]) else 0)) + 1
        bodies.append({"name": name, "region": r, "kind": kinds.get(r, "fluid"), "bbox": [p.min(0).tolist(), p.max(0).tolist()], "cells": nc, "volume": None, "area": None})
        if r not in thin and (not r or r in kinds) and (bad := forgotten(M, nc, r)) and not official(case):      # 只查真正要算的区域
            raise SimError(bad)
        empty = [n for n, q in M["patches"].items() if q["type"] == "empty" and q["n"]]
        wedge = [n for n, q in M["patches"].items() if q["type"] == "wedge" and q["n"]]
        z = np.unique(np.round(p[:, 2] / max(np.ptp(p[:, 2]), 1e-300), 6))
        flat = flat and bool(empty) and len(z) == 2 and abs(np.ptp(p[:, 2])) > 0
        if wedge and not empty:
            a = np.arctan2(p[:, 2], p[:, 1])[np.hypot(p[:, 1], p[:, 2]) > 1e-6 * max(np.ptp(p[:, 1]), 1e-300)]
            ok = len(a) and len(np.unique(np.round(a, 5))) <= 2 and abs(a.max() + a.min()) < 1e-4
            axi = (axi is None or axi) and bool(ok) and float(a.max() - a.min())
        for n, q in M["patches"].items():
            if not q["n"]:
                continue
            i = np.arange(q["start"], q["start"] + q["n"])
            pp, tri, _, fi, nor = polygons(M, i)
            from .case import face_geometry
            c, S = face_geometry(M, i)
            A = np.linalg.norm(S, axis=1)
            bodies[-1]["volume"] = (bodies[-1]["volume"] or 0.0) + float((c * S).sum()) / 3      # 高斯定理：由边界面算体积
            hide = q["type"] in ("empty", "wedge")
            if not hide:
                m = S.sum(0)
                plane = np.linalg.norm(m) > 0.9999 * A.sum()
                faces.append({"id": ids, "name": n, "bodies": [name], "kind": "plane" if plane else "mesh", "center": (c * A[:, None]).sum(0) / A.sum(), "normal": m / max(np.linalg.norm(m), 1e-300), "area": float(A.sum()), "bbox": [pp.min(0), pp.max(0)], "type": q["type"], "cells": int(q["n"])})
            if hide:                                                  # 二维的前后面、轴对称的两个侧面：只用来填色
                sheet.append({"name": "front_back", "bodies": [name], "kind": "plane", "normal": [0.0, 0.0, 1.0]})
            P.append(pp), N.append(nor), T.append(tri + off), F.append(np.full(len(pp), -len(sheet) if hide else ids)), Q.append(S.sum(0)[2] if hide else None)
            L.append(outline(M, i, S))
            off += len(pp)
            ids += not hide
    size = float((hi - lo).max())
    unit, k = ("m", 1.0) if size >= 1 else ("mm", 1e-3)
    dim = "2d" if flat else "axi" if axi else "3d"
    for f in faces:
        f["center"], f["area"], f["bbox"], f["normal"] = (f["center"] / k).tolist(), f["area"] / k**2, [(x / k).tolist() for x in f["bbox"]], f["normal"].tolist()
    for b in bodies:
        b["volume"] = None if dim == "axi" or b["volume"] is None else b["volume"] / k**3
        b["bbox"] = [(np.array(x) / k).tolist() for x in b["bbox"]]
    box = [(lo / k).tolist(), (hi / k).tolist()]
    edges, F = [], [np.where(f < 0, len(faces) - 1 - f, f) for f in F]
    if dim == "axi":                                                  # 楔形摊平成一张子午面：半径当作 y
        h = 0.01 * size
        for i, p in enumerate(P):
            up = np.full(len(p), Q[i] > 0) if Q[i] is not None else p[:, 2] >= 0
            P[i] = np.c_[p[:, 0], np.hypot(p[:, 1], p[:, 2]), np.where(up, h, -h)]
            if Q[i] is not None:
                N[i] = np.tile([0.0, 0.0, 1.0 if Q[i] > 0 else -1.0], (len(p), 1))
        L = []
        box = [[box[0][0], 0.0 if lo[1] >= 0 else box[0][1], -h / k], [box[1][0], float(max(p[:, 1].max() for p in P)) / k, h / k]]
    if dim != "3d":
        z = (hi - lo)[2] / k
        for f in faces:                                               # 二维里边界是线：长度 = 面积除以厚度
            (x0, y0, _), (x1, y1, _) = f["bbox"]
            edges.append({**{q: f[q] for q in ("id", "name", "bodies", "center", "bbox", "normal", "type", "cells")}, "kind": "line" if f["kind"] == "plane" else "mesh", "length": f["area"] / z if dim == "2d" else float(np.hypot(x1 - x0, y1 - y0))})
    info = {"unit": unit, "scale": k, "dim": dim, "bbox": box, "bodies": bodies, "faces": faces, "sheet": sheet, "edges": edges, "order": [], "params": [], "notes": ["几何取自网格的边界"], "from_mesh": True, **({"wedge": axi} if dim == "axi" else {})}
    write_json(case / "几何" / "faces.json", info)
    cat = lambda a, w: np.concatenate(a) if a else np.zeros((0, w))
    (case / "几何" / "view.bin").write_bytes(pack({"kind": "geometry", "unit": unit, "dim": dim, "bbox": box}, {"position": cat(P, 3) / k, "normal": cat(N, 3), "index": cat(T, 3).astype(int), "face": cat(F, 1).astype(int) if F else np.zeros(0, int), "lines": cat(L, 3) / k}))
    return info


def outline(M, ids, S, angle=30.0):
    """一个边界的轮廓线：边缘，以及相邻两个面夹角大于 30° 的棱。返回成对的点。"""
    off, lab = M["off"], M["lab"]
    n = off[ids + 1] - off[ids]
    tot = int(n.sum())
    st = np.r_[0, np.cumsum(n)[:-1]]
    pos = np.arange(tot) - np.repeat(st, n) + np.repeat(off[ids], n)
    k = np.arange(tot) - np.repeat(st, n)
    v = lab[pos]
    w = v[np.where(k + 1 == np.repeat(n, n), np.arange(tot) - k, np.arange(tot) + 1)]
    f = np.repeat(np.arange(len(ids)), n)
    a, b = np.minimum(v, w).astype(np.int64), np.maximum(v, w).astype(np.int64)
    key = a * (len(M["points"]) + 1) + b
    o = np.argsort(key, kind="stable")
    key, fs = key[o], f[o]
    u = S / np.maximum(np.linalg.norm(S, axis=1, keepdims=True), 1e-300)
    first = np.r_[True, key[1:] != key[:-1]]
    cnt = np.diff(np.r_[np.flatnonzero(first), len(key)])
    i0 = np.flatnonzero(first)
    sharp = cnt == 1
    two = cnt == 2
    d = np.einsum("ij,ij->i", u[fs[i0[two]]], u[fs[i0[two] + 1]])
    sharp[np.flatnonzero(two)[d < np.cos(np.radians(angle))]] = True
    e = key[i0[sharp]]
    e = np.c_[e // (len(M["points"]) + 1), e % (len(M["points"]) + 1)]
    if len(e) > 300000:
        e = e[:: len(e) // 300000 + 1]
    return M["points"][e.ravel()]


def steady(fc: Path) -> bool:
    try:
        d = dicts.parse((fc / "system" / "fvSchemes").read_text(encoding="utf-8", errors="replace"))
        v = dicts.find(d, "ddtSchemes.default") or ""
    except (OSError, SimError):
        return False
    return "steadyState" in v


def solve(case: Path, raw: dict, emit=None, say=None, job=None) -> dict:
    """从划完网格的状态开始运行求解步骤。"""
    emit, say, job = emit or (lambda d: None), say or (lambda s: None), job or runtime.Job()
    check(case, raw)
    fc, out = case / "计算", case / "网格"
    mesh_steps, todo = split(raw["steps"])
    app, folder = main_solver(raw["steps"])
    if not app:
        raise SimError("steps 里没有求解程序，网格已经划好，可以在网格页查看")
    for p in list(fc.iterdir()) if fc.exists() else []:               # 只留网格，别的都换成划完网格时的样子
        _wipe(p)
    keep = out / "起点"
    for p in keep.rglob("*"):
        if p.is_file():
            q = fc / p.relative_to(keep)
            q.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(p, q)
    old, new = read_json(out / "清单.json", {}) or {}, sums(case)
    touched = [k for k, v in new.items() if old.get(k) != v]
    for k in touched:
        _lay(case / SRC / k, fc / k)
    for k in old.keys() - new.keys():
        config.remove(fc / k)
    if any(k.startswith("0.orig/") for k in [*touched, *(old.keys() - new.keys())]) and any(parse(s)[1][0] == "restore0" for s in mesh_steps):
        own(fc, fc, ["restore0"])
    cells = (read_json(out / "info.json", {}) or {}).get("cells") or 0
    aside(fc / folder if folder else fc)
    t0 = time.time()

    def solver(d, a):
        return launch(fc, d, a, cells, raw, emit, say, job)
    res, notes = _run(fc, todo, say, job, solver)
    if res is None:
        raise SimError("没有运行求解程序，检查 steps")
    base = fc / res["folder"] if res["folder"] else fc
    regs = [r for r in regions(base) if r]
    t = times(base)
    res.update(elapsed=time.time() - t0, regions=regs, mode="raw", rho=1.0, notes=notes, folder=res["folder"], tutorial=raw.get("tutorial"),
               moving=any((base / x / "polyMesh").is_dir() or any((base / x / r / "polyMesh").is_dir() for r in regs) for x in t),
               remesh=any((base / x / r / "polyMesh" / n).exists() for x in t for r in ["", *regs] for n in ("faces", "faces.gz")))
    write_json(fc / "run.json", res)
    return res


def aside(fc: Path):
    """取样线正好压在网格的棱边、单元的对角线或者二维的前后面上时，OpenFOAM 会原地打转，一直没有输出。运行前把它们平移一点点（计算域尺寸的十万分之一）。"""
    size = None
    num = r"\(\s*([-+.\deE]+)\s+([-+.\deE]+)\s+([-+.\deE]+)\s*\)"
    for p in (fc / "system").glob("*"):
        t = p.read_text(encoding="utf-8", errors="replace") if p.is_file() and p.stat().st_size < 1 << 20 else ""
        q, new = dicts.blank(t), []
        for a, b in (("start", "end"), ("end", "start")):             # 两个条目在同一层里，先后都行
            for m in re.finditer(rf"\b{a}\s+{num}\s*;[^{{}}]*?\b{b}\s+{num}\s*;", q):
                try:
                    x, y = np.array(m.groups()[:3], float), np.array(m.groups()[3:], float)
                except ValueError:
                    continue
                if size is None:
                    c = fc / "constant"
                    X = [points(k) for k in (c / "polyMesh", *c.glob("*/polyMesh")) if there(k / "points")]
                    if not X:
                        return
                    a0, a1 = np.min([k.min(0) for k in X], 0), np.max([k.max(0) for k in X], 0)
                    size = (a0 + a1) / 2, a1 - a0
                d = y - x
                v = np.where((x + y) / 2 > size[0], -1, 1) * size[1] * (1e-5, .618e-5, .382e-5)
                if n := float(d @ d):
                    v = v - (v @ d) / n * d                           # 只往旁边移，起点和终点不缩短
                for i, w in ((1, x + v), (4, y + v)):
                    new.append((m.start(i), m.end(i + 2), " ".join(f"{c:.12g}" for c in w)))
        for i, j, w in sorted(new, reverse=True):
            t = t[:i] + w + t[j:]
        if new:
            write_text(p, t)


def _wipe(p: Path):
    if p.is_file():
        p.unlink()
    elif p.name in ("polyMesh", "triSurface", "extendedFeatureEdgeMesh", "geometry"):
        return
    elif p.name == "postProcessing" or re.fullmatch(r"processors?\d+.*|[\d.e+-]+(\.orig)?|VTK|EnSight|dynamicCode", p.name):
        config.remove(p)
    else:
        for q in list(p.iterdir()):
            _wipe(q)


def _obstacles(d: Path):
    """PDRFoam 从 constant 里读障碍物的几个场，前处理程序却把它们写在时刻文件夹里。"""
    t = max(((number(p.name, -1), p) for p in d.glob("[0-9]*") if p.is_dir() and list(p.glob("betav*"))), default=(0, d / "0"))[1]
    for n in ("betav", "Lobs", "CT", "CR", "nsv", "Nv", "Aw", "B"):
        for q in t.glob(f"{n}*"):
            if q.name in (n, n + ".gz") and not any((d / "constant" / x).exists() for x in (n, n + ".gz")):
                shutil.copy2(q, d / "constant" / q.name)


def launch(top: Path, sub: str, a: list, cells: int, raw: dict, emit, say, job) -> dict:
    """运行一个求解程序：需要时分区并行，记下残差和监测量，最后合并。"""
    from ..config import cores
    app, fo, fc = a[0], runtime.foam(), top / sub if sub else top
    run = lambda args, log=None, **k: runtime.run(args, top, log, job=job, check=False, sub=sub, **k)
    regs = [r for r in regions(fc) if r]
    if app == "PDRFoam":
        _obstacles(fc)
    if fo.kind == "windows":
        windows.ready(fc)
    want = raw.get("cores")
    n = max(1, min(int(want), 256)) if want not in (None, "auto") else max(1, min(cores(), int(cells / 6e3)))
    n = n if fo.mpi and n > 1 and app not in ("chemFoam", "financialFoam", "dnsFoam", "boundaryFoam", "moveDynamicMesh") else 1
    ar = ["-allRegions"] if regs else []
    note = ""
    t1, t2 = number(control(fc, "startTime")), number(control(fc, "endTime"), 1.0)
    still = steady(fc)
    if n > 1:
        f = fc / "system" / "decomposeParDict"
        t = f.read_text(encoding="utf-8", errors="replace") if f.exists() else ""
        d = dicts.parse(t) if t else {}
        if int(number(d.get("numberOfSubdomains"), 0)) != n or d.get("method") not in ("scotch", "hierarchical", "simple", "kahip", "metis"):
            t = dicts.put(dicts.put(t, "numberOfSubdomains", n), "method", "scotch") if t else header(f"numberOfSubdomains {n};\nmethod scotch;\n", "system/decomposeParDict")
            write_text(f, t)
        for r in regs:
            if not (fc / "system" / r / "decomposeParDict").exists() or n != int(number(dicts.parse((fc / "system" / r / "decomposeParDict").read_text(errors="replace")).get("numberOfSubdomains"), 0)):
                (fc / "system" / r).mkdir(parents=True, exist_ok=True)
                shutil.copy2(f, fc / "system" / r / "decomposeParDict")
        code, tail = run(["decomposePar", *ar, "-force"])
        if code:
            for p in fc.glob("processor*"):
                config.remove(p)
            n, note = 1, "分区没有成功，改成单核计算：" + runtime.explain("decomposePar", tail, code)[:200]
        elif app == "PDRFoam":
            for p in fc.glob("processor*"):
                _obstacles(p)
    plan = {"mode": "raw", "rho": 1.0, "regions": regs, "transient": not still, "dim": "3d", "np": n, "cells": cells}
    spec = {"_mat": {}, "_re": {}, "time": {"end": t2}, "run": {"iterations": t2}, "physics": "openfoam", "reference": {"pressure": 0.0, "temperature": 0.0}}
    say(f"{app}，{cells} 个单元" + (f"，{n} 核并行" if n > 1 else ""))
    w = Table(fc, plan, spec, lambda d: emit({**d, "progress": min(max((d["time"] - t1) / (t2 - t1), 0), 1) if t2 > t1 else d["progress"]}))
    state, limit = {"reason": ""}, number(raw.get("time_limit"), 0)

    def line(s):
        if s.startswith("Iteration: "):                               # 固体应力的求解程序这样写步数
            s = "Time = " + s[11:]
        elif s.startswith("Crank angle = "):                          # 发动机的求解程序按曲轴转角计时
            s = "Time = " + s.split()[3]
        elif s.startswith(" Time = "):                                # 浅水方程的求解程序前面多一个空格
            s = s[1:]
        state["end"] = s.strip() == "End" or bool(state.get("end")) and not s.startswith("Time = ")
        w.line(s)
        if s.startswith("ExecutionTime"):
            if limit and time.time() - w.t0 > limit and not state["reason"]:
                state["reason"] = "到达时间上限"
                c = fc / "system" / "controlDict"
                write_text(c, dicts.put(dicts.put(c.read_text(encoding="utf-8", errors="replace"), "stopAt", "writeNow"), "runTimeModifiable", "yes"))
        elif "solution converged in" in s or "converged in" in s and "iterations" in s and s.startswith(("SIMPLE", "PIMPLE")) and still:
            state["reason"] = "残差达到要求"
    try:
        code, tail = run(a, fc / f"log.{app}", np=n, on_line=line)
    finally:
        w.flush(True)
        write_json(fc / "history.json", w.history())
    if code and state.get("end"):                                     # 已经正常算完、写完结果，只是退出时出错
        code = 0
    if code:
        why = runtime.explain(app, tail, code)
        raise SimError(why + (f"（停在 t={w.t:g}）" if w.step else ""))
    base = fc / "processor0" if n > 1 else fc
    new = any(float(t) > t1 for t in times(base))
    zero = not new and any(f.stat().st_mtime > w.t0 for f in (base / "0").rglob("*"))           # potentialFoam 把结果写回起始时刻
    if not new and not zero:
        note = "算完了，但是一个时刻的结果都没有写出来：controlDict 里写结果的间隔（writeInterval）比这次算的时间还长。改小以后重新算"
        for p in fc.glob("processor*"):
            config.remove(p)
    elif n > 1:
        say("合并各核的结果")
        if any(fc.glob("processor0/*/polyMesh/faces*")) or any(fc.glob("processor0/*/*/polyMesh/faces*")):
            run(["reconstructParMesh", *ar])
        code, tail = run(["reconstructPar", *ar, *(["-withZero"] if zero else [])])
        if code:
            note = "合并各核结果时出错：" + runtime.explain("reconstructPar", tail, code)[:300]
        else:
            for p in fc.glob("processor*"):
                config.remove(p)
    last = {k: v[-1][1] for k, v in w.res.items() if v}
    ok = not still or state["reason"] == "残差达到要求" or bool(last) and max(last.values()) < 1e-3
    return {"app": app, "cells": cells, "cores": n, "steps": w.step, "time": w.t, "elapsed": time.time() - w.t0, "transient": not still, "reason": state["reason"] or ("算到结束时间" if not still else "达到设定的迭代数"), "converged": ok, "residuals": last, "drift": None, "window": None, "monitors": {k: v[-1][1] for k, v in w.mon.items() if v}, "note": note}


# ---------------------------------------------------------------- 设置（界面和报告用）
def _end(case, folder):
    """瞬态算例的结束时间；稳态的返回 None。"""
    d = case / SRC / folder if case else None
    if d is None or not (d / "system" / "controlDict").exists() or steady(d):
        return None
    try:
        return number(dicts.parse((d / "system" / "controlDict").read_text(encoding="utf-8", errors="replace")).get("endTime"), 0) or None
    except SimError:
        return None


def normalize(raw: dict, case: Path | None = None, info: dict | None = None) -> dict:
    bad = set(raw) - KEYS
    if bad:
        raise SimError(f"physics: openfoam 的设置里没有 {'、'.join(sorted(bad))}。可用：{'、'.join(sorted(KEYS))}；求解设置都写在 算例/ 的文件里，用 openfoam 工具改")
    steps = raw.get("steps") or []
    if not isinstance(steps, list) or not all(isinstance(s, str) for s in steps):
        raise SimError("steps 要写成一串命令，如 [\"blockMesh\", \"icoFoam\"]")
    app, folder = main_solver(steps) if steps else (None, "")
    s = {"physics": "openfoam", "title": raw.get("title") or "", "tutorial": raw.get("tutorial"), "steps": steps, "app": app, "folder": folder, "cores": raw.get("cores", "auto"), "time_limit": raw.get("time_limit"), "notes": raw.get("notes"),
         "_mat": {}, "_re": {}, "_dim": (info or {}).get("dim", "3d"), "reference": {"pressure": 0.0, "temperature": 0.0}, "bodies": {}, "sources": [], "boundaries": {}, "monitor": {}, "mesh": {}, "numerics": {}, "rotating": [], "turbulence": {"model": None}, "time": {"end": _end(case, folder)}, "run": {"cores": raw.get("cores", "auto")}}
    if info:
        kind = {"wall": "wall", "mappedWall": "wall", "symmetry": "symmetry", "symmetryPlane": "symmetry"}
        s["boundaries"] = {f["name"]: {"type": kind.get(f.get("type"), "periodic" if "cyclic" in str(f.get("type")) else "opening")} for f in info["faces"]}
    return s
