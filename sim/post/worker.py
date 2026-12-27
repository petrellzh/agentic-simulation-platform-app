"""后处理进程：把结果留在内存里，网页拖动切面、换场、出图都由它回答。

  python -m sim.post.worker

标准输入每行一个 JSON 请求，标准输出回答：4 字节长度 + JSON 头 + 数据。出图必须在主线程，所以它是单独的进程。
"""
from __future__ import annotations

import json
import os
import struct
import sys
import traceback
from pathlib import Path

from ..config import MAC, SimError, read_json

from .quantities import COMP, GROUPS, REFS

KEEP = 3
_results: dict = {}


def when(q):
    from .data import when as f
    return f(q)


def _stamp(case):
    f = [Path(case) / x for x in ("计算/run.json", "case.yaml", "自定义量.json", "参考值.json")]
    return tuple(p.stat().st_mtime_ns if p.exists() else 0 for p in f)


def result(case):
    """读一个算例的结果，最近用过的几个留在内存里。重新算过之后自动重读。"""
    from .data import Result
    f = Path(case) / "计算" / "run.json"
    if not f.exists():
        raise SimError("还没有计算结果，请先求解")
    stamp, k = _stamp(case), str(case)
    if k not in _results or _results[k][0] != stamp:
        _results.pop(k, None)
        r = Result(case)
        while len(_results) >= KEEP:
            _results.pop(next(iter(_results)))
        _results[k] = (stamp, r)
    else:
        _results[k] = _results.pop(k)                                 # 挪到最后，表示刚用过
    return _results[k][1]


def op_open(q):
    """结果里有什么：场、时刻、面、部件。"""
    return listing(result(q["case"]))


def signals(r) -> list:
    """能做频谱的监测曲线：[{key, label}]。"""
    from .curves import name
    out = []
    for k in r.histories():
        n = name(k, r.physics)
        out.append({"key": k, "label": n[0] if isinstance(n, (tuple, list)) else str(n)})
    return out


def listing(r):
    from . import figures
    F = r.fields()
    return {"fields": F, "frames": r.frames(), "start": r._t(None) if r.times else 0, "faces": r.faces(), "parts": [{"name": p.name, "kind": p.kind} for p in r.parts], "dim": r.dim, "unit": r.unit, "physics": r.physics,
            "analysis": r.run.get("analysis"), "transient": bool(r.run.get("transient")), "bbox": r.info["bbox"], "default": default_field(r), "groups": [g for g in GROUPS if any(v["group"] == g for v in F.values())], "custom": read_json(r.dir / "自定义量.json", []) or [], "kinds": figures.kinds(r), "signals": signals(r) if r.run.get("transient") else [],
            "ref": {**r.refs(p), "given": list(r.given)} if (p := next((p for p in r.foam if p.kind == "fluid"), None)) else None, "refs": REFS, "rev": hash(_stamp(r.dir)[2:]), "clouds": r.clouds(), "colormaps": json.loads(Path(__file__).with_name("colormaps.json").read_text(encoding="utf-8"))}


def op_views(q):
    """自动挑的常用视图：[{title, q, view}]。"""
    from .auto import views
    return {"views": views(result(q["case"]))}


def op_stats(q):
    r = result(q["case"])
    F, out = r.fields(), {}
    for f in q["fields"]:
        try:
            a, c = r._split(f)
        except SimError:
            continue
        out[f] = {**r.stats(f, when(q)), **{k: F[a][k] for k in ("label", "unit")}, "comp": COMP[F[a]["parts_n"]][c] if c is not None else ""}
    return out


def default_field(r):
    if r.physics == "openfoam":
        from .auto import main_fields
        return main_fields(r)[0]
    f = r.fields()
    order = ("mises", "disp") if r.physics == "structure" and r.run.get("analysis") not in ("modal", "buckling") else ("disp",) if r.physics == "structure" else ("T", "U") if r.physics == "heat" else ("U", "p")
    return next((k for k in order if k in f), next(iter(f)))


def op_view(q):
    from .view import view
    return view(result(q["case"]), q.get("view") or {})


def op_summary(q):
    from .summary import summary, text
    s = summary(result(q["case"]), when(q))
    return {**s, "text": text(s)}


def op_probe(q):
    r = result(q["case"])
    f = q.get("fields") or [k for k, v in r.fields().items() if not v["surface"]]
    out = {}
    for k in f:
        v = r.probe(k, q["points"], when(q))
        out[k] = [None if x != x else float(x) for x in v]
    return {"values": out}


def op_line(q):
    r = result(q["case"])
    s, v = r.line(q["field"], q["a"], q["b"], int(q.get("n", 200)), when(q))
    return {"s": s.tolist(), "v": [None if x != x else float(x) for x in v]}


def op_plot(q):
    """一张曲线图或报表，设置见 figures.py。"""
    from . import figures
    return figures.build(result(q["case"]), q["plot"], bool(q.get("full")))


def op_define(q):
    """用公式定义一个新的量；remove 时删掉。"""
    r = result(q["case"])
    if q.get("remove"):
        r.undefine(q["name"])
    else:
        r.define(q["name"].strip(), q["expr"], (q.get("label") or "").strip(), (q.get("unit") or "").strip())
    _results[str(q["case"])] = (_stamp(q["case"]), r)
    return listing(r)


def op_reference(q):
    """改参考值，只影响系数怎么折算。"""
    r = result(q["case"])
    r.reference(**q["values"])
    _results[str(q["case"])] = (_stamp(q["case"]), r)
    return listing(r)


def op_history(q):
    return read_json(Path(q["case"]) / "计算" / "history.json", {}) or {}


def op_image(q):
    """画一张图。what: geometry / mesh / result。"""
    from ..pack import unpack
    from . import render
    d, what, kw = Path(q["case"]), q.get("what", "result"), {k: q[k] for k in ("size", "view", "zoom", "clim", "colors", "scale", "labels", "bar") if q.get(k) is not None}
    if what == "geometry":
        f = d / "几何" / "view.bin"
        if not f.exists():
            raise SimError("还没有几何")
        m, a = unpack(f.read_bytes())
        info = read_json(d / "几何" / "faces.json")
        m.update(faces=info["faces"], bodies=info["bodies"])
        return render.draw(m, a, only=q.get("faces"), **kw)
    if what == "mesh":
        from ..mesh import view
        info = read_json(d / "几何" / "faces.json")
        if not (d / "网格" / "info.json").exists():
            raise SimError("还没有网格")
        m, a = unpack(view.build(d, info, q.get("cut")))
        return render.draw(m, a, **kw)
    from .view import Scene
    return render.draw(*Scene(result(d), q.get("q") or {}).build(), **kw)


def op_mesh(q):
    from ..mesh import view
    return view.build(Path(q["case"]), read_json(Path(q["case"]) / "几何" / "faces.json"), q.get("cut"))


def op_report(q):
    from . import report
    return {"file": str(report.build(Path(q["case"]), result, q.get("options") or {}))}


def op_export(q):
    from . import export
    return {"files": [str(f) for f in export.export(result(q["case"]), Path(q["to"]), q.get("what") or ["vtk"], when(q))]}


def op_drop(q):
    """放开对某个算例的占用（删除、重算之前）。"""
    for k in [k for k in _results if k == q["case"] or k.startswith(q["case"] + os.sep)]:
        _results.pop(k)
    from ..mesh import view
    view._load.cache_clear()
    return {}


def op_ping(q):
    return {"pid": os.getpid()}


def main(ops=None):
    """收请求、回答案。ops 是装着 op_… 函数的字典，语音识别进程也用这一套。"""
    ops = ops or globals()
    out = os.fdopen(os.dup(1), "wb")
    os.dup2(2, 1)                                                     # 库里乱打印的东西不能混进回答
    sys.stdout = sys.stderr
    if MAC:                                                           # 不在程序坞里显示这个后台进程
        try:
            from AppKit import NSApplication
            NSApplication.sharedApplication().setActivationPolicy_(2)
        except Exception:
            pass
    for line in sys.stdin.buffer:
        q = {}
        try:
            q = json.loads(line)
            r = ops["op_" + q["op"]](q)
            head, body = {"ok": True}, r if isinstance(r, bytes) else json.dumps(r, ensure_ascii=False, default=float).encode()
            head["binary"] = isinstance(r, bytes)
        except SimError as e:
            head, body = {"ok": False, "error": str(e)}, b""
        except MemoryError:
            _results.clear()
            head, body = {"ok": False, "error": "内存不够，结果太大。关掉一些别的程序再试"}, b""
        except Exception as e:
            traceback.print_exc()
            head, body = {"ok": False, "error": f"处理结果时出错：{type(e).__name__}：{e}"}, b""
        head.update(id=q.get("id"), size=len(body))
        h = json.dumps(head, ensure_ascii=False).encode()
        out.write(struct.pack("<I", len(h)) + h + body)
        out.flush()


if __name__ == "__main__":
    main()
