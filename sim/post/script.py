"""运行 AI 写的分析脚本：在单独的进程里读结果、算数、出图表。

  python -m sim.post.script 算例文件夹 脚本文件

脚本里能直接用：
  r                 当前算例的结果（Result）
  case("方案名")     同一项目里另一个方案的结果；"main" 是主算例
  cases()           所有已经算好的方案：{名字: Result}
  np                numpy
  chart(标题, 系列, x=, y=, kind="line", refs=, note=)   存一张图表，界面和报告里都能看到
  table(标题, 列名, 行)                                   存一张表
  figure(fig, 标题)                                       存一张 matplotlib 图
"""
from __future__ import annotations

import json
import math
import re
import sys
import time
import traceback
from pathlib import Path

import numpy as np

from ..config import SimError, read_json, write_json
from ..geometry import guard


def slug(t):
    return re.sub(r"[\\/:*?\"<>|\s]+", "_", str(t)).strip("._")[:60] or "未命名"


def axis(a):
    """"位置 [mm]"、("位置", "mm") 或 {label, unit, log} 都可以。"""
    if isinstance(a, dict):
        return a
    if isinstance(a, (tuple, list)):
        return {"label": str(a[0]), "unit": str(a[1]) if len(a) > 1 else ""}
    m = re.fullmatch(r"(.*?)\s*[\[（(]([^\[\]（）()]*(?:\([^()]*\))?[^\[\]（）()]*)[\]）)]\s*", str(a or ""))
    return {"label": m[1], "unit": m[2]} if m else {"label": str(a or ""), "unit": ""}


def nums(v, n=5):
    return [None if x is None or not np.isfinite(x) else float(f"{float(x):.{n}g}") for x in np.asarray(v, float).ravel()]


def make_chart(title, series, x="", y="", kind="line", refs=None, note="", categories=None, **kw):
    """整理成 chart.js 的格式。series: {名字: (x, y)} 或 {名字: y}（配合 categories 或 x 数组）或 [{name, x, y}]。"""
    if kind not in ("line", "scatter", "bar"):
        raise SimError("chart 的 kind 只能是 line、scatter、bar")
    curve = lambda v: isinstance(v, dict) and "x_label" in v          # r.xy、r.along、r.report 一类返回的曲线自带名字和单位
    if curve(series) or isinstance(series, list) and series and curve(series[0]):
        series = {q["name"] or q["label"]: q for q in ([series] if curve(series) else series)}
    if isinstance(series, dict):
        first = next((v for v in series.values() if curve(v)), None)
        if first is not None:
            x, y = x or {"label": first["x_label"], "unit": first["x_unit"]}, y or {"label": first["label"], "unit": first["unit"]}
            if first["kind"] == "bar" and kind != "bar":              # 直方图
                kind, categories, kw = "bar", [f"{a:.4g}～{b:.4g}" for a, b in zip(first["edges"], first["edges"][1:])], {**kw, "edges": nums(first["edges"])}
        series = {k: {"x": v["x"], "y": v["y"], **({"points": True} if v["kind"] == "scatter" else {})} if curve(v) else v for k, v in series.items()}
        items = [{"name": str(k), **(v if isinstance(v, dict) else {"x": v[0], "y": v[1]} if isinstance(v, (tuple, list)) and len(v) == 2 and np.ndim(v[0]) == 1 else {"y": v})} for k, v in series.items()]
    else:
        items = [dict(s) for s in series]
    out = []
    for s in items:
        q = {"name": str(s.get("name", "")), "y": nums(s["y"])}
        if kind != "bar":
            q["x"] = nums(s["x"] if s.get("x") is not None else np.arange(len(q["y"])), 7)
            if len(q["x"]) != len(q["y"]):
                raise SimError(f"图表“{title}”里 {q['name']} 的 x 有 {len(q['x'])} 个，y 有 {len(q['y'])} 个，个数要一样")
        for k in ("dash", "points", "marks", "color"):
            if s.get(k) is not None:
                q[k] = s[k]
        out.append(q)
    if len(out) > 8:
        raise SimError("一张图最多 8 条线，再多就分成几张图")
    spec = {"title": str(title), "kind": kind, "x": {**axis(x), **({"log": True} if kw.get("xlog") else {})}, "y": {**axis(y), **({"log": True} if kw.get("ylog") else {}), **({"flip": True} if kw.get("flip") else {})}, "series": out, "refs": refs or [], "note": note}
    if kind == "bar":
        spec["categories"] = [str(c) for c in (categories if categories is not None else range(1, len(out[0]["y"]) + 1))]
        if kw.get("edges"):
            spec["edges"] = kw["edges"]
    return spec


def store(folder: Path, obj: dict):
    f = folder / f"{slug(obj['title'])}.json"
    old = read_json(f) or {}
    write_json(f, {**obj, "time": old.get("time") or time.time()})
    return f


def main():
    from .data import Result
    d, code = Path(sys.argv[1]), Path(sys.argv[2]).read_text(encoding="utf-8")
    if bad := guard.check(code, guard.ANALYSIS):
        print("脚本没有运行：" + "；".join(bad[:6]))
        sys.exit(3)
    from ..pipeline import Case
    root, out, made = Case(d).root(), d / "结果" / "图表", []

    def case(name):
        c = root if name in ("main", "主算例") else next((v for v in root.variants() if v.name == name), None)
        if c is None:
            raise SimError(f"没有方案 {name}。现有：main{''.join('、' + v.name for v in root.variants())}")
        return Result(c.dir)

    def cases():
        return {c.name: Result(c.dir) for c in [root, *root.variants()] if (c.dir / "计算" / "run.json").exists()}

    def chart(title, series, x="", y="", kind="line", refs=None, note="", **kw):
        s = make_chart(title, series, x, y, kind, refs, note, **kw)
        store(out, {**s, "type": "chart"})
        made.append({"type": "chart", "title": s["title"]})

    def table(title, columns, rows, note=""):
        from .summary import num
        rows = [[num(float(v)) if isinstance(v, (float, np.floating)) else str(v) for v in q] for q in rows]
        store(out, {"type": "table", "title": str(title), "columns": [str(c) for c in columns], "rows": rows, "note": note})
        made.append({"type": "table", "title": str(title)})
        print(" | ".join(map(str, columns)) + "\n" + "\n".join(" | ".join(q) for q in rows))

    def figure(fig, title):
        out.mkdir(parents=True, exist_ok=True)
        fig.savefig(out / f"{slug(title)}.png", dpi=160, bbox_inches="tight")
        store(out, {"type": "image", "title": str(title), "file": f"{slug(title)}.png"})
        made.append({"type": "image", "title": str(title)})
    try:
        import logging

        import matplotlib
        logging.getLogger("matplotlib.font_manager").setLevel(logging.ERROR)      # 有的电脑缺其中几种字体，会反复提示
        matplotlib.rcParams.update({"font.sans-serif": ["PingFang SC", "Hiragino Sans GB", "Heiti TC", "Microsoft YaHei", "DengXian", "SimHei", "Noto Sans CJK SC", "Arial Unicode MS", "DejaVu Sans"], "axes.unicode_minus": False})
    except ImportError:
        pass
    told = []

    def notice(X, n):                                                 # 点在模型外：值是 nan，说一声，最多说三次
        told.append(1)
        if len(told) <= 3:
            print(f"（注意：{n} 个点里有 {len(X)} 个不在模型里，值是 nan，例如 ({', '.join(f'{x:g}' for x in X[0])})）")
    Result.notice = staticmethod(notice)
    ns = {"__name__": "analysis", "np": np, "math": math, "case": case, "cases": cases, "chart": chart, "table": table, "figure": figure, "SimError": SimError}
    ok = True
    try:
        if (d / "计算" / "run.json").exists():
            ns["r"] = Result(d)
        exec(compile(code, "分析脚本", "exec"), ns)                    # 已经过 guard 检查，并且在单独的进程里
    except SimError as e:
        ok = False
        print(f"出错：{e}")
    except Exception as e:
        ok = False
        if isinstance(e, NameError) and e.name == "r":
            e = "还没有计算结果，r 要等算完才有。网格的单元数和质量在 mesh 的返回里，要看网格用 look"
        tb = [f for f in traceback.extract_tb(sys.exc_info()[2]) if f.filename == "分析脚本"]
        ln = tb[-1].lineno if tb else 0
        src = code.splitlines()[ln - 1].strip() if 0 < ln <= len(code.splitlines()) else ""
        print(f"第 {ln} 行出错：" + (e if isinstance(e, str) else f"{type(e).__name__}：{e}") + (f"\n  {src}" if src else ""))
    sys.stdout.flush()
    print("\n@@" + json.dumps({"ok": ok, "made": made}, ensure_ascii=False))


if __name__ == "__main__":
    main()
