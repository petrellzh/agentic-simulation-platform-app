"""生成一份自带图片和图表的 HTML 报告，单个文件，不联网也能打开。"""
from __future__ import annotations

import base64
import html
import json
import re
import time
from pathlib import Path

import numpy as np

from .. import spec as S
from ..config import ROOT, SimError, read_json, write_text
from ..pack import unpack
from . import curves, render
from .auto import close, cut_axis, views
from .summary import num, summary

E = lambda t: html.escape(str(t), quote=True)
KIND = {"inlet": "入口", "outlet": "出口", "freestream": "远场", "opening": "开放边界", "wall": "壁面", "symmetry": "对称", "periodic": "周期", "interface": "接触面", "fixed": "固定", "displacement": "给定位移", "pressure": "压力", "force": "集中力", "traction": "面力", "spring": "弹性支撑", "free": "自由"}
PHYS = {"flow": "流场", "heat": "传热", "structure": "结构受力", "fsi": "流固耦合", "openfoam": "OpenFOAM "}
WORDS = {"velocity": ("速度", "m/s"), "flow": ("体积流量", "m³/s"), "mass_flow": ("质量流量", "kg/s"), "pressure": ("压力", "Pa"), "total_pressure": ("总压", "Pa"), "temperature": ("温度", "K"), "heat_flux": ("热流", "W/m²"), "heat": ("发热量", "W"), "convection": ("对流换热", ""), "slip": ("滑移", ""),
         "adiabatic": ("绝热", ""), "rotate": ("转速", "rpm"), "roughness": ("粗糙度", "m"), "emissivity": ("发射率", ""), "contact_resistance": ("接触热阻", "m²·K/W"), "force": ("合力", "N"), "values": ("强制位移（几何单位）", ""), "dirs": ("约束方向", ""), "value": ("数值", ""), "traction": ("面力", "Pa"), "stiffness": ("刚度", "N/m³"),
         "pair": ("配对面", ""), "average": ("平均压力", ""), "backflow": ("回流温度", "K"), "intensity": ("湍流度", ""), "length": ("湍流尺度", "m"), "turbulence": ("湍流", ""), "profile": ("速度分布", ""), "h": ("换热系数", "W/(m²·K)")}


def tab(columns, rows, note=""):
    if not rows:
        return ""
    keep = [i for i in range(len(columns)) if not i or any(str(q[i]) not in ("", "—") for q in rows if i < len(q))]      # 整列都空就不列
    cell = lambda t, c: f"<{t}{' class=nw' if len(str(c)) <= 7 else ''}>{E(c)}</{t}>"
    r = "".join("<tr>" + "".join(cell("td", q[i]) for i in keep if i < len(q)) + "</tr>" for q in rows)
    return f'<div class="tw{" short" if len(rows) <= 14 else ""}"><table><thead><tr>{"".join(cell("th", columns[i]) for i in keep)}</tr></thead><tbody>{r}</tbody></table></div>' + (f'<p class="note">{E(note)}</p>' if note else "")


def val(k, v):
    """把设置里的一个值写成人能读的样子。"""
    if isinstance(v, dict):
        if "table" in v:
            return f"随时间变化（{len(v['table'])} 个点）"
        if "mean" in v or "amplitude" in v:
            return "，".join(f"{n} {num(float(v[m]))}" for m, n in (("mean", "平均"), ("amplitude", "幅值"), ("frequency", "频率")) if v.get(m) is not None)
        return "，".join(filter(None, (item(a, b) for a, b in v.items())))
    if isinstance(v, bool):
        return "是" if v else ""
    if isinstance(v, (list, tuple)):
        return "(" + ", ".join(num(float(x)) if isinstance(x, (int, float)) else str(x) for x in v) + ")"
    if k in ("temperature", "backflow") and isinstance(v, (int, float)):
        return f"{num(v)} K（{v - 273.15:.4g} ℃）"
    return num(float(v)) if isinstance(v, (int, float)) else str(v)


def item(k, v):
    if v is None or v is False or k in ("type", "faces", "note") or k.startswith("_"):
        return ""
    n, u = WORDS.get(k, (k, ""))
    t = val(k, v)
    if k == "turbulence":                                             # 里面写的就是湍流度、湍流尺度，不用再说一遍
        return t
    return n if t == "是" else f"{n} {t}{' ' + u if u and 'K（' not in t and not isinstance(v, dict) else ''}"


PATHS = {"numerics": "求解方法", "numerics.solver": "求解器", "numerics.flux": "通量格式", "numerics.algorithm": "压力速度耦合", "numerics.gradient": "梯度", "numerics.limiter": "梯度限制器", "numerics.convection": "动量方程的对流", "numerics.turbulence_convection": "湍流方程的对流", "numerics.energy_convection": "能量方程的对流",
         "numerics.normal": "非正交修正", "numerics.time_scheme": "时间格式", "numerics.outer": "每步外迭代次数", "numerics.correctors": "压力修正次数", "numerics.non_orthogonal": "非正交修正次数", "numerics.relax": "松弛系数", "run.iterations": "最多迭代", "run.tolerance": "残差标准", "run.cores": "使用核数",
         "physics": "算什么", "reference.temperature": "参考温度", "reference.pressure": "工作压力", "structure.analysis": "分析类型", "turbulence": "湍流模型", "turbulence.model": "湍流模型", "turbulence.wall": "壁面处理", "turbulence.delta": "滤波尺度", "turbulence.prandtl": "湍流普朗特数", "turbulence.coeffs": "模型系数", "time": "计算类型", "time.mode": "计算类型", "time.end": "总时长", "time.dt": "时间步", "time.co": "库朗数上限", "time.save": "保存帧数", "time.average_from": "开始统计的时间",
         "compressible": "按可压缩计算", "gravity": "考虑重力", "radiation": "辐射换热", "mesh.quality": "网格精细程度", "mesh.size": "网格尺寸", "mesh.layers": "边界层"}


def _word(p, v) -> tuple:
    """设置里的一项（p 是用点连起来的位置）-> (中文名, 值)。"""
    from ..foam import options
    q, n = p.split("."), PATHS.get(p)
    if not n:
        up = next((PATHS[".".join(q[:i])] for i in range(len(q) - 1, 1, -1) if ".".join(q[:i]) in PATHS), "")
        n = f"{q[1]} 的{(WORDS.get(q[-1]) or [{'type': '类型', 'material': '材料'}.get(q[-1], q[-1])])[0]}" if q[0] in ("boundaries", "bodies") and len(q) > 2 else f"{up} {q[-1]}".strip()
    x = next((s[v][0] for s in (options.MODELS, options.CONV, options.GRAD, options.LIMITER, options.TIME, options.NORMAL, options.ALGO, options.SOLVER) if isinstance(v, str) and v in s), {**PHYS, "steady": "稳态", "transient": "瞬态", "coarse": "粗", "medium": "中", "fine": "细"}.get(v) if isinstance(v, str) else None)
    return n, "是" if v is True else "否" if v is False else x or (KIND.get(v, v) if q[-1] == "type" else v)


def changed(d, path="") -> str:
    """用户在界面上改了哪几项，写成一行话。"""
    out = []
    for k, v in d.items():
        p = f"{path}.{k}" if path else k
        if isinstance(v, dict) and v:
            out.append(changed(v, p))
            continue
        n, x = _word(p, v)
        out.append(f"{n}恢复默认" if v is None else f"{n}改为 {x}")
    return "，".join(out)


def compare(old, new) -> list:
    """两份设置不一样的地方：“最多迭代：默认 → 800”。"""
    def flat(d, path=""):
        for k, v in (d or {}).items():
            p = f"{path}.{k}" if path else k
            if path in ("boundaries", "bodies") and isinstance(v, str):      # 简写
                v = {"type" if path == "boundaries" else "material": v}
            if isinstance(v, dict) and v:
                yield from flat(v, p)
            else:
                yield p, v
    a, b = dict(flat(old)), dict(flat(new))
    show = lambda p, d: "默认" if d.get(p) is None else str(_word(p, d[p])[1])[:60]
    return [f"{_word(p, None)[0]}：{show(p, a)} → {show(p, b)}" for p in dict.fromkeys([*b, *a]) if a.get(p) != b.get(p)]


def redrawn(old, new) -> list:
    """几何的尺寸和部件前后有什么不同。"""
    a, b = old["params"], new["params"]
    out = [f"{b[k][0]}：{a[k][1]} → {b[k][1]}" for k in b if k in a and a[k][1] != b[k][1]]
    out += [f"新增部件 {n}" for n in new["bodies"] if n not in old["bodies"]]
    return out + [f"去掉部件 {n}" for n in old["bodies"] if n not in new["bodies"]]


def md(t):
    import markdown
    L = []
    for x in (t or "").split("\n"):                                   # 大模型常把列表、表格直接接在正文下一行，补上空行才能正确排版
        kind = lambda y: "li" if re.match(r"\s*([-*+]|\d+[.)])\s", y) else "tr" if y.lstrip().startswith("|") else "h" if re.match(r"#{1,6}\s", y) else ""
        if L and L[-1].strip() and kind(x) and kind(x) != kind(L[-1]) and not (kind(L[-1]) == "li" and x.startswith(" ")):
            L.append("")
        L.append(x)
    t = "\n".join(L)
    return markdown.markdown(html.escape(t or "", quote=False).replace("&gt;", ">"), extensions=["tables", "sane_lists"])


def img(b, alt):
    return f'<img alt="{E(alt)}" src="data:image/png;base64,{base64.b64encode(b).decode()}">'


def colorbar(m):
    c = render.maps()[m.get("cmap") or "viridis"]["stops"]
    t = "".join(f"<span>{v}</span>" for v in render.marks(*render.limits(m), 3))
    u = f"（{E(m['field_unit'])}）" if m.get("field_unit") else ""
    return f'<div class="cb"><div>{E(m["label"])}{u}</div><div class="ramp" style="background:linear-gradient(90deg,{",".join(c)})"></div><div class="tk">{t}</div></div>'


def wide(m):
    k = render.stretch(m)
    return "" if k == 1 else f"，为了看清，y 方向拉大到 {k:g} 倍" if k > 1 else f"，为了看清，y 方向压缩到 {k:.2g} 倍"


def picture(r, q, caption, **kw):
    from .view import Scene
    m, a = Scene(r, q).build()
    b = render.draw(m, a, bar=False, labels=False, **kw)
    return f'<figure>{img(b, caption)}{colorbar(m) if m.get("field") and m.get("shown") else ""}<figcaption>{E(caption)}{"，" + E(m["label_time"]) if m.get("frames", 1) > 1 and m["label_time"] not in caption else ""}{f"，变形放大 {m["auto_scale"]:g} 倍" if "disp" in a and m.get("auto_scale", 1) > 1 else ""}{wide(m)}</figcaption></figure>'


def pictures(r):
    out = []
    for v in views(r):
        try:
            out.append(picture(r, v["q"], v["title"], **{k: v[k] for k in ("view", "zoom") if v.get(k)}))
        except SimError:                                              # 某个场没有，就少一张图
            pass
    return out


CSS = """
body{margin:0;background:var(--ch-bg);color:var(--ch-ink);font:15px/1.75 system-ui,-apple-system,"PingFang SC","Microsoft YaHei",sans-serif}
main{max-width:920px;margin:0 auto;padding:48px 28px 80px}
h1{font-size:28px;line-height:1.35;margin:0 0 6px;text-wrap:balance}h2{font-size:19px;margin:44px 0 12px;padding-top:18px;border-top:1px solid var(--ch-grid)}h3{font-size:15px;margin:24px 0 8px}
.by{color:var(--ch-sub);margin:0 0 28px}.note,figcaption{color:var(--ch-sub);font-size:13px;margin:6px 0 0}
.keys{display:grid;grid-template-columns:repeat(auto-fill,minmax(190px,1fr));gap:18px 28px;margin:20px 0}.keys b{display:block;font-size:24px;line-height:1.3;font-weight:600}.keys b small{font-size:14px;font-weight:400;color:var(--ch-sub);margin-left:4px}.keys span{color:var(--ch-sub);font-size:13px}
.tw{overflow-x:auto;margin:10px 0}table{border-collapse:collapse;font-size:13.5px;font-variant-numeric:tabular-nums;min-width:60%}th,td{text-align:left;padding:6px 18px 6px 0;border-bottom:1px solid var(--ch-grid);vertical-align:top}th{font-weight:600;color:var(--ch-sub)}.nw{white-space:nowrap}
figure{margin:18px 0;break-inside:avoid}figure img{width:100%;display:block;background:#fff;border-radius:6px}.two{display:grid;grid-template-columns:repeat(auto-fit,minmax(340px,1fr));gap:4px 24px}
.cb{max-width:420px;margin:8px auto 0;font-size:12px;color:var(--ch-sub);text-align:center}.ramp{height:10px;border-radius:2px;margin:3px 0}.tk{display:flex;justify-content:space-between;font-variant-numeric:tabular-nums}
ul.warn{list-style:none;padding:0;margin:12px 0}ul.warn li{padding:8px 0 8px 26px;position:relative;border-bottom:1px solid var(--ch-grid)}ul.warn li:before{content:"!";position:absolute;left:0;top:11px;width:16px;height:16px;border-radius:50%;background:#fbb315;color:#191919;font:600 11px/16px system-ui;text-align:center}
.ch{margin:22px 0;break-inside:avoid}pre{white-space:pre-wrap;font-size:12.5px;background:color-mix(in srgb,var(--ch-ink) 5%,transparent);padding:12px 14px;border-radius:6px;overflow-wrap:anywhere}details summary{cursor:pointer;color:var(--ch-sub)}
@media print{main{max-width:none;padding:0}.chart-tools{display:none}h2,h3,h4{break-after:avoid}.tw{overflow:visible}table,tr{break-inside:avoid}.tw:not(.short) table{break-inside:auto}p{orphans:2;widows:2}details{display:none}body{-webkit-print-color-adjust:exact;print-color-adjust:exact}}
"""


def saved(folder: Path):
    fs = sorted((q for q in (read_json(f) for f in folder.glob("*.json")) if q and q.get("type")), key=lambda q: q.get("time", 0)) if folder.exists() else []
    return fs


def build(case: Path, result, o: dict) -> Path:
    """o: title、conclusion（Markdown）、sections [{title, text}]、author。写到 报告.html。"""
    from ..pipeline import Case
    c = Case(case)
    o = {**(read_json(case / "报告.json") or {}), **{k: v for k, v in o.items() if v}}
    r = result(case)
    s, info, spec = summary(r), r.info, r.spec
    out, charts = [], []

    def chart(q):
        charts.append(q)
        return f'<div class="ch" data-chart="{len(charts) - 1}"></div>'
    title = o.get("title") or spec.get("title") or case.name
    out.append(f'<h1>{E(title)}</h1><p class="by">{E(PHYS[r.physics])}仿真报告　{time.strftime("%Y-%m-%d")}{"　" + E(o["author"]) if o.get("author") else ""}</p>')
    if o.get("conclusion"):
        out.append(md(o["conclusion"]))
    out.append('<div class="keys">' + "".join(f'<div><span>{E(k["label"])}</span><b>{E(k["text"])}<small>{E(k["unit"])}</small></b></div>' for k in s["key"][:12]) + "</div>")
    if s["warnings"]:
        out.append('<h3>使用这些数字前要注意</h3><ul class="warn">' + "".join(f"<li>{E(w)}</li>" for w in s["warnings"]) + "</ul>")
    # 问题
    m, a = unpack((case / "几何" / "view.bin").read_bytes())
    m.update(faces=info["faces"], bodies=info["bodies"])
    lo, hi = np.array(info["bbox"])
    out.append(f'<h2>模型</h2><figure>{img(render.draw(m, a), "几何和边界名")}<figcaption>几何和边界名。外形尺寸 {" × ".join(num(float(v)) for v in (hi - lo)[: 3 if r.dim == "3d" else 2])} {E(r.unit)}{"，二维" if r.dim == "2d" else "，轴对称" if r.dim == "axi" else ""}{wide(m)}</figcaption></figure>')
    if info.get("params"):
        p = info["params"]
        out.append("<h3>参数</h3>" + tab(["参数", "值", "说明"], [[k, num(float(v["value"])) if isinstance(v, dict) and isinstance(v.get("value"), (int, float)) else str(v.get("value") if isinstance(v, dict) else v), (v.get("note") or v.get("label") or "") if isinstance(v, dict) else ""] for k, v in (p.items() if isinstance(p, dict) else ((x["name"], x) for x in p))]))
    if r.physics == "openfoam":
        out += _free(c, info)
    else:
        rows = []
        for b in info["bodies"]:
            q, bc = spec["_mat"].get(b["name"]) or {}, spec["bodies"].get(b["name"]) or {}
            prop = [f"{n} {num(float(q[k]))} {u}" for k, n, u in (("rho", "密度", "kg/m³"), ("mu", "粘度", "Pa·s"), ("cp", "比热", "J/(kg·K)"), ("k", "导热系数", "W/(m·K)"), ("E", "弹性模量", "Pa"), ("nu", "泊松比", ""), ("alpha", "热膨胀系数", "1/K"), ("yield", "屈服强度", "Pa")) if isinstance(q.get(k), (int, float)) and (k not in ("cp", "k") or r.physics != "structure" and r.physics != "flow")]
            rows.append([b["name"], "流体" if b["kind"] == "fluid" else "固体", str(bc.get("material") or q.get("name") or "自定义"), "；".join(prop), f"发热 {val('heat', bc['heat'])} W" if bc.get("heat") is not None else f"发热密度 {val('heat', bc['heat_density'])} W/m³" if bc.get("heat_density") is not None else ""])
        out.append("<h3>部件和材料</h3>" + tab(["部件", "类型", "材料", "物性", "热源"], rows))
        rows = [[n, KIND.get(b["type"], b["type"]), "，".join(filter(None, (item(k, v) for k, v in b.items())))] for n, b in spec["boundaries"].items() if b["type"] not in ("interface", "free") or len(b) > 1]
        out.append("<h3>边界条件</h3>" + tab(["面", "类型", "取值"], rows))
    # 网格
    w = read_json(case / "网格" / "info.json") or {}
    if w:
        from ..mesh import view as MV
        from ..mesh.plan import made
        from ..mesh.trace import half
        cut = cut_axis(r) if r.dim == "3d" and r.physics != "structure" else None
        part = {"axis": "xyz".index(cut), "at": 0.5} if cut else None
        if cut and (q := half(case, info)) and q["at"] != 0.5:         # 正中间看不到什么的（离心叶轮），切截面最大的地方
            cut, part = "xyz"[q["axis"]], q
        m, a = unpack(MV.build(case, info, part))
        rows, qs = [], w.get("quality") or {}
        for n, q in qs.items():
            lay = [x["coverage"] for x in ((w["bodies"].get(n) or {}).get("layer_result") or {}).values() if x.get("coverage") is not None]
            rows.append([n, made(w["bodies"][n]) if (w["bodies"].get(n) or {}).get("mesher") else "—", f"{q['cells']:,}", num(q["max_non_ortho"], 3), num(q["max_skewness"], 3), num(q["max_aspect"], 3), f"{min(lay):.0f}%～{max(lay):.0f}%" if lay else "—"])
        if w.get("structure"):
            rows.append(["、".join(w["structure"]["bodies"]) + "（结构）", "二阶单元（Gmsh）", f"{w['structure']['elements']:,}", "—", "—", "—", "—"])
        look, near = {"view": {"x": "+x", "y": "-y", "z": "+z"}[cut]} if cut else {}, close(info)
        fig = lambda t, **k: f'<figure>{img(render.draw(m, a, labels=False, **look, **k), t)}<figcaption>{t}{"，中间剖面" if cut and part["at"] == 0.5 else "，剖面" if cut else ""}</figcaption></figure>'
        out.append("<h2>网格</h2>" + fig("网格") + (fig("物体附近的网格", zoom={"center": np.mean(near, axis=0).tolist(), "size": near[1][0] - near[0][0]}) if near else "") + tab(["部件", "划法", "单元数", "最大非正交角 °", "最大偏斜", "最大长宽比", "边界层完成度"], rows, "；".join([f"{n}：{b['note']}" for n, b in w["bodies"].items() if b.get("note")] + [f"{n}：{q['amiss']}" for n, q in qs.items() if q.get("amiss")])))
    # 计算
    out.append("<h2>计算过程</h2>" + tab(s["tables"][0]["columns"], s["tables"][0]["rows"]))
    out += [chart(q) for q in curves.charts(read_json(case / "计算" / "history.json") or {}, r.run.get("transient"), r.physics)]
    # 结果
    out.append("<h2>结果</h2>" + "".join(pictures(r)))
    kept = case / "结果" / "图片"
    for q in saved(kept):
        if (kept / q["file"]).exists():
            out.append(f'<figure>{img((kept / q["file"]).read_bytes(), q["title"])}<figcaption>{E(q["title"])}</figcaption></figure>')
    out += [f"<h3>{E(t['title'])}</h3>" + tab(t["columns"], t["rows"], t.get("note", "")) for t in s["tables"][1:]]
    for name, folder in (("分析", case / "结果" / "图表"), ("参数对比", c.root().dir / "对比")):
        q = saved(folder)
        if q:
            out.append(f"<h2>{name}</h2>")
        for x in q:
            if x["type"] == "chart":
                out.append(chart(x))
            elif x["type"] == "table":
                out.append(f"<h3>{E(x['title'])}</h3>" + tab(x["columns"], x["rows"], x.get("note", "")))
            elif (folder / x["file"]).exists():
                out.append(f'<figure>{img((folder / x["file"]).read_bytes(), x["title"])}<figcaption>{E(x["title"])}</figcaption></figure>')
    for x in o.get("sections") or []:
        out.append(f"<h2>{E(x['title'])}</h2>" + md(x.get("text")))
    # 复现
    from ..foam import runtime
    out.append("<h2>怎么复现</h2>" + tab(["软件", "用途", "许可"], software(r, w)) + f'{"" if r.physics == "openfoam" else f"<details><summary>几何脚本</summary><pre>{E(c.script)}</pre></details>"}<details><summary>仿真设置</summary><pre>{E((case / "case.yaml").read_text(encoding="utf-8"))}</pre></details>')
    lib = ROOT / "web" / "src" / "lib"
    if not lib.exists():
        lib = ROOT / "web" / "lib"
    js = re.sub(r"^export ", "", (lib / "chart.js").read_text(encoding="utf-8"), flags=re.M)
    data = json.dumps(charts, ensure_ascii=False).replace("<", "\\u003c")
    page = f'<!DOCTYPE html><html lang="zh-CN"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>{E(title)}</title><style>{(lib / "chart.css").read_text(encoding="utf-8")}{CSS}</style></head><body><main>{"".join(out)}</main><script>(()=>{{{js}\nconst D={data};document.querySelectorAll("[data-chart]").forEach(e=>chart(e,D[+e.dataset.chart]));}})()</script></body></html>'
    f = case / "报告.html"
    write_text(f, page)
    return f


def _free(c, info):
    """自由算例没有统一的设置，列出参照的算例、步骤、边界类型和主要字典。"""
    from ..foam import dicts, free
    raw, src = c.raw(), c.dir / free.SRC
    app, folder = free.main_solver(raw.get("steps") or [])
    out = ["<h3>怎么算的</h3>" + tab(["项目", "内容"], [["求解程序", app or "—"], ["参照的官方算例", raw.get("tutorial") or "—"], ["依次运行", " → ".join(raw.get("steps") or [])]])]
    out.append("<h3>边界</h3>" + tab(["面", "所属", "类型"], [[f["name"], "、".join(f.get("bodies") or []), f.get("type") or ""] for f in info["faces"]]))
    pre, body = folder + "/" if folder else "", []
    for k, p in free.files(c.dir).items():
        a = k.removeprefix(pre)
        if re.match(r"(constant|0(\.orig)?|system)/", a) and "polyMesh" not in a and free.is_text(p) and p.stat().st_size < 12000 and not re.search(r"\.(stl|obj|csv|dat|eMesh)$", a, re.I):
            body.append(f"<details><summary>{E(k)}</summary><pre>{E(dicts.plain(p.read_text(encoding='utf-8', errors='replace')))}</pre></details>")
    return [*out, "<h3>算例文件</h3>", *body[:60]]


def software(r, w=None):
    out, ways = [], {b.get("mesher") for b in ((w or {}).get("bodies") or {}).values()}
    if r.physics != "structure":
        out.append(["OpenFOAM v2512", "流场和传热求解", "GPL-3.0"])
    if r.struct is not None:
        out.append(["CalculiX 2.24", "结构求解", "GPL-2.0"])
    if "icem" in ways:
        out.append(["ICEM CFD", "网格，用的是这台电脑上装好的", "Ansys 商业许可"])
    if ways & {"cartesian", "poly", "tet"}:
        out.append(["cfMesh", "网格", "GPL-3.0"])
    if not ways or r.struct is not None or ways - {"icem", "cartesian", "poly", "tet", "snappy", "blocks", "blockMesh", "snappyHexMesh"}:
        out.append(["Gmsh 4.15", "网格", "GPL-2.0"])
    out += [["CadQuery / OpenCASCADE", "几何", "Apache-2.0 / LGPL-2.1"], ["VTK / PyVista", "结果处理和出图", "BSD-3 / MIT"]]
    return out
