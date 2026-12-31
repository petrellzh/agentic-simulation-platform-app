"""AI 能用的工具。每个工具返回给模型看的文字和图片，以及界面上显示的内容。

数字都来自几何引擎、网格程序和求解器；工具只负责调用它们，把结果整理成模型容易看懂的样子。
"""
from __future__ import annotations

import difflib
import json
import math
import re
import shutil
import sys
import time
from pathlib import Path

import numpy as np

from .. import config
from .. import spec as S
from ..config import ROOT, SimError, from_yaml, read_json, to_yaml, write_json, write_text
from ..foam import free, runtime
from ..pipeline import Case, merge
from ..post.summary import num

GUIDES = {"geometry": "几何脚本", "setup": "设置", "flow": "流场", "heat": "传热", "structure": "结构", "fsi": "流固耦合", "mesh": "网格", "python": "结果分析脚本", "trouble": "排错", "methods": "求解器、湍流模型、数值格式、算法怎么选", "advanced": "直接改求解器文件", "openfoam": "自由算例，用 openfoam 工具写任意 OpenFOAM 算例", "solvers": "全部求解程序的清单", "functions": "函数对象，自由算例里取力、壁面量、监测、平均"}
LONG = 8192                                                           # 超过这个长度的文字只给模型看头尾，全文存成文件


builtins_set = set                                                    # openfoam 工具有个参数也叫 set


class Out:
    def __init__(self, text, images=None, ui=None, error=False):
        self.text, self.images, self.ui, self.error = text, [str(p) for p in images or []], ui or {}, error


# ---------------------------------------------------------------- 工具说明
def _t(name, description, props=None, required=()):
    return {"name": name, "description": description, "parameters": {"type": "object", "properties": props or {}, "required": list(required)}}


def _s(d, **k):
    return {"type": "string", "description": d, **k}


def _o(d, **k):
    return {"type": "object", "description": d, **k}


def _a(d, items):
    return {"type": "array", "description": d, "items": items}


NUM3 = {"type": "array", "items": {"type": "number"}}
TOOLS = [
    _t("geometry", "建立或修改几何。运行 CadQuery 脚本，返回部件、面的名字和位置，并附一张带面名的图。三种用法：code 给出完整脚本（第一次建模或大改）；edits 局部替换现有脚本；params 只改 param() 定义的参数值。", {
        "code": _s("完整的几何脚本"),
        "edits": _a("对现有脚本做替换", {"type": "object", "properties": {"find": _s("脚本里原有的一段文字，只能出现一次"), "replace": _s("换成什么")}, "required": ["find", "replace"]}),
        "params": _o("参数的新值，如 {\"h\": 40}")}),
    _t("setup", "写仿真设置：物理类型、材料、边界条件、网格、求解控制。第一次用 settings 给全；以后用 changes 只写要改的部分，按层级合并，写 null 表示删掉那一项。返回检查结果，写错了会说明错在哪里。", {
        "settings": _o("完整设置，格式见系统说明里的“仿真设置”"),
        "changes": _o("要改的部分，如 {\"boundaries\": {\"inlet\": {\"velocity\": 5}}}")}),
    _t("openfoam", "自由算例：直接写 OpenFOAM 的文件，能运行随软件带的任何一个求解程序（多相流、燃烧、化学反应、颗粒、高速流、动网格、电磁、优化、固体等）。setup 覆盖不到的问题用它。先用 tutorial 找最接近的官方算例，用 start 从它开始，再用 set、edits、files 改成用户的问题，然后照常用 mesh、solve、results、look、python。第一次用之前先读 read_guide 的 openfoam。", {
        "start": _s("从哪里开始：官方算例的路径，如 multiphase/interFoam/laminar/damBreak/damBreak；写 current 就沿用当前方案划好的网格和设置，再换求解程序；写 empty 就自己写全部文件。当前方案已有内容时会自动新建一个方案"),
        "name": _s("新方案的名字，配合 start 用，可以不写"),
        "set": _o("改字典里的条目：{文件: {条目: 新值}}，条目用点分层，如 {\"system/controlDict\": {\"endTime\": 2}, \"0.orig/U\": {\"boundaryField.inlet.value\": \"uniform (1 0 0)\"}}"),
        "edits": _a("替换文件里的一段文字", {"type": "object", "properties": {"file": _s("文件"), "find": _s("原来的文字，只能出现一次"), "replace": _s("换成什么"), "all": {"type": "boolean", "description": "全部替换"}}, "required": ["file", "find", "replace"]}),
        "files": _o("写整个文件：{路径: 内容}，如 {\"constant/g\": \"dimensions [0 1 -2 0 0 0 0]; value (0 -9.81 0);\"}。写 null 删除；内容写成 \"tutorial:官方算例里的文件路径\" 就原样取那个文件，写成 \"输入:文件名\" 就取用户导入的文件"),
        "steps": _a("依次运行的程序，如 [\"restore0\", \"blockMesh\", \"setFields\", \"interFoam\"]。不要写 decomposePar、mpirun，并行由平台处理", {"type": "string"}),
        "title": _s("算例标题"), "cores": {"type": "integer", "description": "用几个核，默认自动"}, "time_limit": {"type": "number", "description": "求解最多用多少秒，到时间就存结果停下"}}),
    _t("confirm", "一步做完、自己检查过没有问题以后，请用户确认，再做下一步。界面上会显示一张卡片，用户点“没问题”或者说要改什么，返回用户的回答。几何建好、设置写好、网格划好以后都要用。", {
        "step": _s("请用户确认哪一步", enum=["geometry", "setup", "mesh", "result"]),
        "summary": _s("给用户看的一两句话：做成了什么样，哪些是你假设的、要请用户留意。不要罗列界面上已经有的数字")}, ["step"]),
    _t("mesh", "按当前设置划网格，返回单元数、质量、边界层情况和一张图。几何或网格设置改了以后要重新划。开始前平台会弹出窗口，由用户决定用哪个工具划（平台自带的开源工具，或者用户电脑里装的 ICEM CFD、TurboGrid、NUMECA AutoGrid5）、划结构化还是非结构化网格。你可以用下面的参数推荐，推荐会显示在窗口里，最后以用户选的为准，不要自己去改 mesh.mesher 和 mesh.kind。", {
        "tool": _s("推荐的工具。turbogrid、numeca（AutoGrid5）只划叶轮机械的叶片通道", enum=["snappy", "cartesian", "poly", "tet", "gmsh", "sweep", "blocks", "icem", "turbogrid", "numeca"]),
        "kind": _s("推荐的网格类型。非结构化：snappy、cartesian 是六面体为主，icem 是四面体＋棱柱层", enum=["structured", "unstructured"]),
        "why": _s("推荐的理由，一句话，给用户看")}),
    _t("solve", "用当前设置求解，算完返回结果摘要（关键数字、表格、提醒）和一张图。网格没划或过期时会先划网格。计算可能要几分钟到几十分钟。"),
    _t("results", "读当前方案的结果摘要。瞬态可以指定时刻，模态可以指定第几阶。", {"time": {"type": "number", "description": "时刻（秒），取最接近的保存时刻；-1 是最后一帧。模态、屈曲写序号，0 是第 1 阶；谐响应写频率"}}),
    _t("look", "画一张图来看几何、网格或结果。图会同时显示给用户。给 title 就把这张图存进报告。", {
        "what": _s("看什么", enum=["geometry", "mesh", "result"]),
        "field": _s("场名：U、U.x、p、T、Mach、vorticity、yPlus、tau、q、mises、disp、sf 等。不写就用最合适的"),
        "slices": _a("切面（三维结果用）", {"type": "object", "properties": {"axis": _s("法向", enum=["x", "y", "z"]), "at": {"type": "number", "description": "位置，几何单位。不写取中间"}}}),
        "faces": _a("只画这些面；写 [\"walls\"] 画所有壁面，写 [\"none\"] 不画面", {"type": "string"}),
        "stream": {"type": "boolean", "description": "画流线"},
        "arrows": {"type": "boolean", "description": "画速度箭头"},
        "iso": _o("等值面，如 {\"field\": \"T\", \"value\": 60}"),
        "view": _s("视角：iso、iso2、+x、-x、+y、-y、+z、-z"),
        "zoom": _o("只看局部：{\"center\": [x, y, z], \"size\": 视野大小}，几何单位"),
        "range": {**NUM3, "description": "色标范围 [最小, 最大]"},
        "time": {"type": "number", "description": "时刻（秒），取最接近的保存时刻，默认最后一帧。模态、屈曲写序号，0 是第 1 阶；谐响应写频率"},
        "title": _s("图题。给了就存进报告")}),
    _t("python", "运行一段 Python 分析结果：取数、积分、画曲线、和理论值比较。写法见系统说明里的“结果分析脚本”。用 print 输出数字，chart、table 出的图表会显示给用户并进入报告。", {"code": _s("脚本")}, ["code"]),
    _t("study", "自动算一组方案并汇总成表格和曲线。kind=mesh：同一工况用粗、中、细三套网格，检查结果和网格的关系，给出网格收敛指数；kind=sweep：一个参数取多个值；kind=runs：自己列出每个方案改什么。", {
        "kind": _s("类型", enum=["mesh", "sweep", "runs"]),
        "name": _s("sweep 用：几何参数名（param 定义的），或设置里的路径，如 boundaries.inlet.velocity；自由算例写“文件:条目”，如 constant/transportProperties:nu"),
        "values": _a("sweep 用：参数取哪些值", {}),
        "runs": _a("runs 用：每个方案一项", {"type": "object", "properties": {"name": _s("方案名"), "params": _o("几何参数"), "changes": _o("设置的改动；自由算例写 {文件: {条目: 值}}")}, "required": ["name"]}),
        "measure": _o("要比较的量：{名字: 表达式}，表达式里可以用 r，如 {\"芯片最高温度 [℃]\": \"r.max('T', part='chip')\"}。不写就用结果摘要里的关键数字"),
        "title": _s("标题")}, ["kind"]),
    _t("new_case", "从当前方案复制出一个新方案并切换过去，原方案的结果保留。用来比较不同设计、换一种物理（如先算传热再算热应力）。", {
        "name": _s("方案名，简短"), "params": _o("要改的几何参数"), "changes": _o("要改的设置；自由算例写 {文件: {条目: 值}}"), "settings": _o("整个换掉的设置"), "code": _s("整个换掉的几何脚本")}, ["name"]),
    _t("use_case", "切换到已有的方案。main 是主方案。", {"name": _s("方案名")}, ["name"]),
    _t("files", "看项目里的文件：不写 path 列出文件；写文件路径读内容（文字、表格、图片、求解器日志）。用户导入的文件在“输入/”里。", {"path": _s("相对项目的路径"), "offset": {"type": "integer", "description": "从第几行开始"}, "limit": {"type": "integer", "description": "读多少行，默认 200"}}),
    _t("tutorial", "在 OpenFOAM 自带的官方算例（约 600 个）里搜索，或读取其中的文件。用来找能作起点的算例，查某个求解器、边界条件、模型、函数对象的正确写法。", {"query": _s("搜索词，用 OpenFOAM 的英文关键字，几个词之间用空格，如 interFoam waves、kOmegaSSTLM、porous、fanPressure"), "path": _s("算例或文件的路径：写算例给出它的步骤、文件和主要内容，写文件给出全文")}),
    _t("report", "生成报告（HTML，自带模型、设置、网格、结果、图表和复现信息）。conclusion 写结论，sections 写补充的章节，都用 Markdown。", {
        "title": _s("报告标题"), "conclusion": _s("结论：回答用户的问题，写清关键数字、依据、可信度和假设"), "sections": _a("补充章节", {"type": "object", "properties": {"title": _s("标题"), "text": _s("正文")}, "required": ["title", "text"]})}, ["title", "conclusion"]),
    _t("ask_user", "缺少关键信息、又不能合理假设时问用户。一次问清，给出选项。调用后本轮结束，等用户回答。", {"question": _s("问题"), "options": _a("可选的回答，2～4 个，推荐的放第一个", {"type": "string"})}, ["question"]),
    _t("read_guide", "读平台的专题说明，做对应的问题之前先读：" + "、".join(f"{k}（{v}）" for k, v in GUIDES.items() if k not in ("geometry", "setup")) + "。", {"topic": _s("专题", enum=list(GUIDES))}, ["topic"]),
]
SCHEMA = {t["name"]: t["parameters"] for t in TOOLS}


def coerce(name: str, args: dict) -> dict:
    """检查参数。能明确改正的就改正（数字写成了文字、对象写成了 JSON 文字），不行就说明。"""
    p = SCHEMA[name]
    known, out = p["properties"], {}
    for k, v in args.items():
        if v is None:
            continue
        if k not in known and (m := [q for q in known if q not in args and q.rstrip("s") == k.rstrip("s")]):
            k = m[0]                                                  # 只差单复数，如 fields 和 field
        if k not in known:
            m = difflib.get_close_matches(k, known, 1)
            raise SimError(f"{name} 没有参数 {k}" + (f"，是不是 {m[0]}？" if m else f"。可用：{'、'.join(known) or '（不需要参数）'}"))
        ty = known[k].get("type")
        if ty in ("object", "array") and isinstance(v, str):
            try:
                v = from_yaml(v)
            except Exception as e:
                try:
                    v = from_yaml(f"[{v}]")                           # 几个对象连着写：{…}, {…}
                except Exception:
                    raise SimError(f"{name} 的 {k} 解析不了：{str(e)[:300]}") from None
        if ty == "array" and not isinstance(v, list):
            v = [v]
        if ty == "object" and isinstance(v, list) and v and all(isinstance(x, dict) for x in v) and len({q for x in v for q in x}) == sum(map(len, v)):
            v = {q: y for x in v for q, y in x.items()}
        if ty == "object" and not isinstance(v, dict):
            raise SimError(f"{name} 的 {k} 要写成对象 {{…}}")
        if ty in ("number", "integer") and isinstance(v, str):
            try:
                v = float(v)
            except ValueError:
                raise SimError(f"{name} 的 {k} 要写数字") from None
        if ty == "integer":
            v = int(v)
        if ty == "boolean":
            v = v if isinstance(v, bool) else bool(v) and str(v).lower() not in ("false", "0", "no")
        if ty == "string" and not isinstance(v, str):
            v = json.dumps(v, ensure_ascii=False) if isinstance(v, (dict, list)) else str(v)
        if known[k].get("enum") and v not in known[k]["enum"]:
            raise SimError(f"{name} 的 {k} 只能是 {'、'.join(known[k]['enum'])}，收到 {v!r}")
        out[k] = v
    miss = [k for k in p["required"] if out.get(k) in (None, "")]
    if miss:
        raise SimError(f"{name} 缺少参数 {'、'.join(miss)}")
    return out


# ---------------------------------------------------------------- 运行环境
class Ctx:
    """一次工具调用需要的东西。emit(kind, data) 把进度发给界面。"""

    def __init__(self, root, worker, emit=None, job=None, vision=False, describe=None, approve=None, ask=None, mode="auto"):
        self.root = Case(root)
        self.worker = worker
        self.emit = emit or (lambda kind, data=None: None)
        self.job = job or runtime.Job()
        self.vision, self.describe = vision, describe
        self.approve = approve or (lambda **k: None)
        self.ask, self.step = ask, bool(ask) and mode == "step"       # step：每做完一步都停下来等用户确认。用户自己在界面上点的操作不用再问

    @property
    def project(self) -> dict:
        return read_json(self.root.dir / "项目.json", {}) or {}

    @property
    def case(self) -> Case:
        n = self.project.get("active") or "main"
        return self.find(n, strict=False)

    def find(self, name, strict=True) -> Case:
        if name in ("main", "主方案", "", None):
            return self.root
        c = next((v for v in self.root.variants() if v.name == name), None)
        if c is None:
            if strict:
                raise SimError(f"没有方案 {name}。现有：main{''.join('、' + v.name for v in self.root.variants())}")
            return self.root
        return c

    def activate(self, name):
        write_json(self.root.dir / "项目.json", {**self.project, "active": name})
        self.emit("project")

    def say(self, s):
        self.emit("say", str(s))

    def line(self, case=None, lab=""):
        """划网格时用：一行行的文字进度，加上每一步的画面。"""
        from ..mesh.trace import Line
        name = (case or self.case).name
        return Line(lambda t: self.say(f"{lab}：{t}" if lab else t), lambda d: self.emit("stage", {**d, "case": name}))

    def call(self, op, case=None, **kw):
        return self.worker.call(op, case=(case or self.case).dir, **kw)

    def drop(self, case):
        """重算之前放开后处理进程占用的文件。"""
        try:
            self.worker.call("drop", case=case.dir)
        except SimError:
            pass

    def picture(self, title="", keep=False, **kw) -> tuple[Path, dict]:
        """出图，存进算例的“图片”文件夹。keep=True 存到“结果/图片”，报告会用。"""
        c = self.case
        png = self.call("image", c, **kw)
        d = c.dir / ("结果/图片" if keep else "图片")
        d.mkdir(parents=True, exist_ok=True)
        from ..post.script import slug, store
        f = d / (f"{slug(title)}.png" if keep else f"{int(time.time() * 1000)}.png")
        f.write_bytes(png)
        if keep:
            store(d, {"type": "image", "title": title, "file": f.name})
        else:                                                         # 临时图只留最近 300 张
            for p in sorted(d.glob("*.png"))[:-300]:        # 对话里还会引用最近的图，留够
                config.remove(p)
        return f, {"type": "image", "title": title, "file": self.rel(f)}

    def rel(self, p) -> str:
        return Path(p).resolve().relative_to(self.root.dir.resolve()).as_posix()

    def see(self, out: Out, question="") -> Out:
        """模型不能看图时，让配置的看图模型描述一下，或者直接说明看不到。"""
        if out.images and not self.vision:
            if self.describe:
                try:
                    out.text += "\n\n图里的内容（由看图模型描述）：" + self.describe(out.images, question)
                except Exception as e:
                    out.text += f"\n\n（看图模型没有给出描述：{e}）"
            else:
                out.text += "\n\n（图已显示给用户；当前模型不能看图，请根据数字判断）"
        return out


# ---------------------------------------------------------------- 文字整理
def _pt(v, dim="3d"):
    big = max(abs(float(x)) for x in v) or 1.0
    return "(" + ", ".join(f"{x if abs(x) > 1e-6 * big and abs(x) > 1e-9 else 0:.4g}" for x in v[: 3 if dim == "3d" else 2]) + ")"


def _dir(n):
    k = int(np.argmax(np.abs(n)))
    return ("+" if n[k] > 0 else "-") + "XYZ"[k] if abs(n[k]) > 0.999 else "斜 " + _pt(n)


KINDS = {"plane": "平面", "cylinder": "圆柱面", "cone": "锥面", "sphere": "球面", "torus": "环面", "line": "直线", "circle": "圆弧"}


def geometry_text(info: dict) -> str:
    u, dim = info["unit"], info["dim"]
    two = dim != "3d"
    lo, hi = info["bbox"]
    L = [f"几何完成。{'二维' if dim == '2d' else '轴对称（X 是对称轴）' if dim == 'axi' else '三维'}，单位 {u}，范围 " + "，".join(f"{a} {lo[i]:.4g}～{hi[i]:.4g}" for i, a in enumerate("xyz"[: 2 if two else 3]))]
    L.append("部件：")
    for b in info["bodies"]:
        x = b["bbox"]
        q = [f"{'面积' if two else '体积'} {b['volume'] / max(x[1][2] - x[0][2], 1e-12) if two else b['volume']:.4g} {u}{'²' if two else '³'}", "范围 " + " ".join(f"{a}[{x[0][i]:.4g}, {x[1][i]:.4g}]" for i, a in enumerate("xyz"[: 2 if two else 3]))]
        if b.get("pieces", 1) > 1:
            q.append(f"{b['pieces']} 块")
        if b.get("min_gap"):
            q.append(f"最窄处约 {b['min_gap']:.3g}")
        L.append(f"- {b['name']}（{'流体' if b['kind'] == 'fluid' else '固体'}）：" + "，".join(q))
    items = info["edges"] if two else info["faces"]
    g = {}
    for f in items:
        g.setdefault(f["name"], []).append(f)
    auto = {"wall", "surface"} | {f"{b['name']}_wall" for b in info["bodies"]}
    L.append("边界（按名字）：" if two else "面（按名字）：")
    size = "length" if two else "area"
    for n, fs in g.items():
        a = sum(f[size] for f in fs)
        c = sum(np.array(f["center"]) * f[size] for f in fs) / max(a, 1e-300)
        kinds = sorted({KINDS.get(f["kind"], "曲面" if not two else "曲线") for f in fs})
        s = f"- {n}：{len(fs)} 个{'/'.join(kinds)}，{'长' if two else '面积'} {a:.4g}，中心 {_pt(c, dim)}"
        if len(fs) == 1 and fs[0].get("normal") and fs[0]["kind"] == "plane":
            s += f"，法向 {_dir(fs[0]['normal'])}"
        if len(fs) == 1 and fs[0].get("radius"):
            s += f"，半径 {fs[0]['radius']:.4g}"
        L.append(s)
        if n in auto and 1 < len(fs):                                 # 没有起名的面给出细节，方便接着起名
            for f in sorted(fs, key=lambda f: -f[size])[:14]:
                L.append(f"    · {KINDS.get(f['kind'], '曲面')} 中心 {_pt(f['center'], dim)} {'长' if two else '面积'} {f[size]:.4g}" + (f" 法向 {_dir(f['normal'])}" if f.get("normal") and f["kind"] == "plane" else "") + (f" 半径 {f['radius']:.4g}" if f.get("radius") else ""))
            if len(fs) > 14:
                L.append(f"    · 还有 {len(fs) - 14} 个更小的")
    if info.get("params"):
        L.append("参数：" + "，".join(f"{k} = {v['value']}" + (f"（{v['note']}）" if v.get("note") else "") for k, v in info["params"].items()))
    L += [f"提醒：{n}" for n in info.get("notes") or []]
    return "\n".join(L)


def setup_text(s: dict, info: dict) -> str:
    L = ["设置已保存。"]
    m = []
    for b in info["bodies"]:
        q = s["_mat"].get(b["name"])
        if not q:
            continue
        w = [f"{n} {num(float(q[k]))}" for k, n in (("rho", "密度"), ("mu", "粘度"), ("cp", "比热"), ("k", "导热系数"), ("E", "弹性模量"), ("nu", "泊松比"), ("yield", "屈服强度")) if isinstance(q.get(k), (int, float)) and not (k == "nu" and b["kind"] == "fluid") and not (k in ("cp", "k") and s["physics"] in ("flow", "structure")) and not (k in ("E", "nu", "yield") and s["physics"] not in ("structure", "fsi"))]
        m.append(f"{b['name']} {(s['bodies'].get(b['name']) or {}).get('material') or '自定义'}（{'，'.join(w)}）")
    if m:
        lib = [q for b in info["bodies"] if b["kind"] == "fluid" and (q := s["_mat"].get(b["name"])) and q.get("name") != "custom"]
        L.append("材料（国际单位）：" + "；".join(m) + (f"。流体物性是 {s['reference']['temperature'] - 273.15:.4g} ℃ 的值，要改温度就设 reference.temperature" if lib else ""))
    from ..post.report import KIND, item
    L.append("边界：" + "；".join(f"{n} {KIND.get(b['type'], b['type'])}" + (" " + "，".join(filter(None, (item(k, v) for k, v in b.items())))) for n, b in s["boundaries"].items() if b["type"] != "interface"))
    t, q = s["time"], s.get("structure") or {}
    if s["physics"] == "structure" and q.get("analysis"):
        an = q["analysis"]
        L.append("分析：" + {"static": "静力", "modal": f"模态，前 {q.get('modes', 10)} 阶", "buckling": "屈曲", "transient": f"瞬态，算到 {q.get('end') or t.get('end')} s", "harmonic": f"谐响应，{'～'.join(num(float(x)) for x in (q.get('frequency') or [])[:2])} Hz，阻尼比 {num(float(q.get('damping', 0.02)))}"}[an]
                 + ("，考虑大变形" if q.get("nonlinear") else "") + ("，先加预应力" if q.get("prestress") else ""))
    else:
        L.append("时间：" + ("稳态" if t.get("steady", not t.get("end")) else f"瞬态，算到 {t['end']} s"))
    L += [f"说明：{n}" for n in s.get("_note") or []]
    return "\n".join(L)


def _ease(n, two, cores) -> float:
    """同一台电脑上，小网格（装得进缓存）、二维（面少）算得快，核多了每个核又会慢一些。折算到“三维、20 万单元、单核”。"""
    return min(max((n / 2e5) ** -0.25, 0.8), 3.0) * (1.6 if two else 1.0) * cores ** -0.15


def speed(app: str, n=2e5, two=False, cores=1) -> float:
    """每秒每核能推进多少“单元·步”。用这台电脑以前算过的速度，没有就用保守的估计。"""
    v = (config.settings().get("pace") or {}).get(app)
    return (v or (1.2e5 if "MultiRegion" in app or "pimple" in app else 2e5)) * _ease(n, two, cores)


def _stage(app, frozen) -> str:
    """强制对流传热先算流场，再算温度；流场固定不动和一起迭代，每步的计算量差几倍，速度分开记。"""
    return f"{app}，{'只算温度' if frozen else '流动和传热一起'}"


def learn(r: dict, two=False):
    """记下这次的计算速度，以后估时间更准。"""
    if not r.get("steps") or not r.get("app") or "CalculiX" in r["app"] or "ccx" in r["app"]:
        return
    c, n, first = max(r.get("cores", 1), 1), r["cells"], r.get("flow_elapsed") or 0
    s = dict(config.settings().get("pace") or {})
    old = dict(s)
    for k, work, t in ((_stage(r["app"], r.get("frozen")) if first else r["app"], n * r["steps"], r.get("elapsed", 0) - first), ("simpleFoam", r.get("flow_work"), first)):
        if work and t > 5:
            v = work / t / c / _ease(n, two, c)
            s[k] = v if k not in s else 0.5 * (v + s[k])
    if s != old:
        config.save_settings(pace=s)


def estimate(case: Case) -> float | None:
    """粗略估计求解时间（秒）。没有网格就估不出来。"""
    w = read_json(case.dir / "网格" / "info.json")
    if not w:
        return None
    s = case.spec()
    n = sum(b.get("cells", 0) for b in w["bodies"].values())
    if s["physics"] == "openfoam":
        q, c = free.estimate(case.dir, s, n), s["run"].get("cores")
        c = c if isinstance(c, int) else max(1, min(config.cores(), n // 6000))
        return q / speed(s["app"] or "", n, case.info["dim"] != "3d", c) / c if q else None
    if s["physics"] == "structure":
        e = (w.get("structure") or {}).get("elements", 0)
        k = {"modal": 3, "buckling": 3, "transient": 60, "harmonic": 5}.get(s["structure"]["analysis"], 1) * (8 if s["structure"].get("nonlinear") else 1)
        return 2 + 4 * k * (e / 3e4) ** 1.4
    c = s["run"].get("cores") or min(config.cores(), max(1, n // 6000))
    tr = bool(s["time"].get("end"))
    app = "pimpleFoam" if tr else "chtMultiRegionSimpleFoam" if s["physics"] == "heat" else "simpleFoam"
    if not tr:
        steps = min(float(s["run"].get("iterations") or 2000), 700)
    else:
        dt = s["time"].get("dt")
        if not dt:                                                    # 用最小尺寸和参考速度估时间步
            h = min([b.get("finest") or b.get("size") or 1e9 for b in w["bodies"].values()] + [q["size"] for q in s["mesh"].get("refine") or [] if q.get("size")]) * case.info["scale"]
            U = max([q["U"] for q in (s.get("_re") or {}).values() if q.get("U")] or [0.1])
            dt = s["time"]["co"] * h / U / 1.5
        steps = float(s["time"]["end"]) / float(dt)
    two = case.info["dim"] != "3d"
    if s["physics"] == "heat" and not tr:
        wet = [b["name"] for b in case.info["bodies"] if b["kind"] == "fluid"]
        first = bool(wet) and not s["gravity"] and not s["compressible"] and not s["numerics"].get("coupled_flow") and (bool(s["rotating"]) or any(
            b["type"] in ("inlet", "outlet", "opening", "freestream", "periodic") or b.get("velocity") is not None or b.get("rotate") for b in s["boundaries"].values()))
        still = first and all(s["_mat"][b]["phase"] != "gas" or s["_mat"][b]["name"] == "custom" for b in wet)
        steps = min(steps, 100 if still or not wet else 300 if first else 700)       # 只有导热，或者流场固定不动时，几十步就稳定
        if first:                                                     # 强制对流先单独算一遍流场
            app = _stage(app, still)
            t0 = sum(w["bodies"][b].get("cells", 0) for b in wet if b in w["bodies"]) * 400 / speed("simpleFoam", n, two, c) / c
        return n * steps / speed(app, n, two, c) / c + (t0 if first else 0)
    t = n * steps / speed(app, n, two, c) / c
    if s["physics"] == "fsi":
        one = 1 + ((w.get("structure") or {}).get("elements", 0) / 3e3) ** 1.2  # 固体每次求解的相对用时
        t = t * 6 + steps * 2.2 * one if tr else t * 7 + 10 * (2 + 4 * one)      # 稳态双向一般来回 5～15 次，每次流场要重新算几百步
    return t


def duration(s: float) -> str:
    return f"{max(s, 1):.0f} 秒" if s < 90 else f"{s / 60:.0f} 分钟" if s < 5400 else f"{s / 3600:.1f} 小时"


def mesh_text(w: dict, info: dict) -> str:
    u = w.get("unit") or info["unit"]
    from ..mesh.plan import made
    L = [f"网格完成，共 {w['cells']:,} 个单元。"]
    for n, b in w["bodies"].items():
        q = (w.get("quality") or {}).get(n) or {}
        s = f"- {n}：{b['cells']:,} 个单元" + (f"，{made(b)}" if b.get("mesher") else "") + (f"，整体尺寸 {b['size']:.3g} {u}" if b.get("size") else "") + (f"，最细 {b['finest']:.3g}" if b.get("finest") else "") + (f"（{b['note']}）" if b.get("note") else "")
        if q:
            s += f"；最大非正交角 {q['max_non_ortho']:.0f}°，最大偏斜 {q['max_skewness']:.2g}" + ("" if q.get("ok") else "，质量偏差但可用：" + "；".join(q.get("problems") or []) if q.get("usable", True) else "，质量不合格：" + "；".join(q.get("problems") or []))
        L.append(s)
        area = lambda f: sum(q["area"] for q in info["faces"] if q["name"] == f)
        whole = sum(area(f) for f in b.get("layer_result") or {}) or 1.0
        for f, x in (b.get("layer_result") or {}).items():
            L.append(f"    · {f} 的边界层：要求 {x['target']} 层，平均做出 {x['layers']:.2g} 层" + ("（面积很小，影响不大）" if area(f) < 0.03 * whole and x["layers"] < 0.8 * x["target"] else "，太少了，近壁结果不可靠；可以把这些面的网格加密（mesh.refine）" if x["layers"] < 0.4 * x["target"] else "，窄缝里会自动减薄" if x["layers"] < 0.8 * x["target"] else ""))
        if not b.get("layer_result"):                                 # 二维网格：边界层是直接画出来的，要求多少就有多少
            for g in (b.get("layers") or {}).get("groups") or []:
                L.append(f"    · {'、'.join(g['faces'])} 的边界层：{g['n']} 层，第一层高 {g['first']:.3g} {u}（中心离壁面 {g['first'] / 2:.3g}，y+ 按中心算），总厚 {g['thickness']:.3g} {u}")
    f = sorted((w.get("surfaces") or {}).items(), key=lambda q: q[1]["size"])
    if f:
        k, more = "段" if info["dim"] != "3d" else "个面", f"；另外 {len(f) - 8} 个壁面更粗" if len(f) > 8 else ""
        L.append("- 壁面实际分成：" + "；".join(f"{n} {q['n']:,} {k}，边长中位数 {q['size']:.3g} {u}（{q['low']:.3g}～{q['high']:.3g}）" for n, q in f[:8]) + more)
    if w.get("structure"):
        t = w["structure"]
        L.append(f"- 结构：{'、'.join(t['bodies'])}，{t['elements']:,} 个二阶单元，{t['nodes']:,} 个节点" if t.get("nodes") else f"- 结构：{'、'.join(t['bodies'])}，{t['elements']:,} 个单元")
    if w.get("free"):
        lo, hi = info["bbox"]
        L.append(f"{'二维' if info['dim'] == '2d' else '轴对称' if info['dim'] == 'axi' else '三维'}，范围 " + "，".join(f"{a} {lo[i]:.4g}～{hi[i]:.4g}" for i, a in enumerate("xyz")) + f" {u}")
        for b in info["bodies"]:
            L.append((f"{b['name']} 的边界：" if len(info["bodies"]) > 1 else "边界：") + "、".join(f"{f['name']}（{f.get('type')}）" for f in info["faces"] if f["bodies"] == [b["name"]]))
    L += [f"提醒：{n}" for n in w.get("notes") or []]
    return "\n".join(L)


def state_text(ctx: Ctx) -> str:
    """项目现在的状态，随每条用户消息一起告诉模型。"""
    c = ctx.case
    st, W = c.status(), {"none": "没有", "ok": "是最新的", "stale": "过期（前面的内容改过）", "failed": "失败"}
    v = ctx.root.variants()
    L = [f"当前方案：{c.name}" + (f"；全部方案：main{''.join('、' + x.name for x in v)}" if v else "")]
    if c.free:
        r = c.raw()
        L.append(f"这个方案是自由算例（用 openfoam 工具改）" + (f"，参照官方算例 {r['tutorial']}" if r.get("tutorial") else "") + f"。步骤：{'　→　'.join(r.get('steps') or []) or '还没有写'}")
    L.append(("" if c.free else "几何" + W[st["geometry"]] + "；") + "设置" + ({"ok": "有效", "none": "没有", "failed": "有错误：" + st.get("setup_error", "")}[st["setup"]]) + "；网格" + W[st["mesh"]] + "；结果" + W[st["solve"]])
    if c.info and st["geometry"] == "ok":
        p = c.info.get("params") or {}
        if p:
            L.append("几何参数：" + "，".join(f"{k}={q['value']}" for k, q in p.items()))
    up = [f for f in sorted((c.dir / "输入").glob("*")) if f.is_file()] if (c.dir / "输入").exists() else []
    if up:
        L.append("用户导入的文件：" + "，".join(f"输入/{f.name}（{size(f.stat().st_size)}）" for f in up[:20]))
    return "\n".join(L)


def size(n):
    return f"{n} B" if n < 1024 else f"{n / 1024:.0f} KB" if n < 1048576 else f"{n / 1048576:.1f} MB"


# ---------------------------------------------------------------- 每一步都等用户确认
STEP = {"geometry": "几何", "setup": "设置", "mesh": "网格", "result": "计算结果"}
AFTER = {"geometry": "再用 setup 写设置", "setup": "再用 mesh 划网格", "mesh": "再用 solve 求解", "result": "再写报告"}


def facts(ctx: Ctx, c: Case, step) -> list:
    """确认卡片上列出的内容：[[名目, 内容], …]，都由程序从实际的几何、设置、网格里取，不经过模型转述。"""
    i = c.info or {}
    if step == "geometry":
        two, u = i["dim"] != "3d", i["unit"]
        d = [b - a for a, b in zip(*i["bbox"])][: 2 if two else 3]
        names = list(dict.fromkeys(f["name"] for f in (i["edges"] if two else i["faces"])))
        return [["大小", " × ".join(f"{x:.4g}" for x in d) + f" {u}" + {"2d": "（二维）", "axi": "（轴对称，绕 X 轴）"}.get(i["dim"], "")],
                ["部件", "、".join(f"{b['name']}（{'流体' if b['kind'] == 'fluid' else '固体'}）" for b in i["bodies"][:8]) + (f"等 {len(i['bodies'])} 个" if len(i["bodies"]) > 8 else "")],
                ["边" if two else "面", "、".join(names[:14]) + (f"等 {len(names)} 组" if len(names) > 14 else "")]]
    if step == "setup":
        s = c.spec()
        if c.free:
            r = c.raw()
            return [["求解程序", s.get("app") or "没有，只划网格"], *([["参照算例", r["tutorial"]]] if r.get("tutorial") else []), ["步骤", " → ".join(s["steps"])]]
        from ..post.report import KIND, PHYS, item
        t, q = s["time"], s.get("structure") or {}
        out = [["算什么", PHYS[s["physics"]] + "，" + ("瞬态，算到 " + num(float(t["end"])) + " s" if t.get("end") else {"modal": "模态", "buckling": "屈曲", "harmonic": "谐响应"}.get(q.get("analysis"), "稳态" if s["physics"] != "structure" else "静力"))]]
        for b in i["bodies"]:
            m = s["_mat"].get(b["name"])
            if m:
                w = [f"{n} {num(float(m[k]))}{v}" for k, n, v in (("rho", "密度", " kg/m³"), ("mu", "粘度", " Pa·s"), ("k", "导热系数", " W/(m·K)"), ("E", "弹性模量", " Pa")) if isinstance(m.get(k), (int, float)) and not (k == "k" and s["physics"] in ("flow", "structure")) and not (k == "E" and s["physics"] not in ("structure", "fsi"))]
                out.append([b["name"], f"{(s['bodies'].get(b['name']) or {}).get('material') or '自定义材料'}（{'，'.join(w)}）"])
        if s.get("turbulence"):
            from ..foam import options
            k = "DNS" if s["turbulence"].get("dns") else s["turbulence"].get("model")
            re_ = [q["Re"] for q in (s.get("_re") or {}).values() if q.get("Re")]
            out.append(["流动", (options.MODELS[k][0] if k in options.MODELS else {"laminar": "层流"}.get(k, str(k))) + (f"，雷诺数约 {num(max(re_))}" if re_ else "")])
        out += [[n, KIND.get(b["type"], b["type"]) + "".join("，" + x for x in filter(None, (item(k, v) for k, v in b.items())))] for n, b in s["boundaries"].items() if b["type"] != "interface"][:16]
        return out
    if step == "mesh":
        w = read_json(c.dir / "网格" / "info.json") or {}
        from ..mesh.plan import made
        out = [["单元数", f"{w.get('cells', 0):,}"]]
        ways = list(dict.fromkeys(made(b) for b in (w.get("bodies") or {}).values() if b.get("mesher")))
        if ways:
            out.append(["划法", "、".join(ways)])
        for n, q in (w.get("quality") or {}).items():
            out.append(["质量" if len(w["quality"]) == 1 else f"{n} 的质量", ("合格" if q.get("ok") else "偏差但能用" if q.get("usable", True) else "不合格") + f"，最大非正交角 {q['max_non_ortho'] or 0:.0f}°，最大偏斜 {q['max_skewness'] or 0:.2g}"])
        out += [["要留心", f"{n}：{q['amiss']}"] for n, q in (w.get("quality") or {}).items() if q.get("amiss")]
        for b in (w.get("bodies") or {}).values():
            if b.get("note"):
                out.append(["要留心", b["note"]])
            for g in ((b.get("layers") or {}).get("groups") or [])[:3]:
                out.append(["边界层", f"{'、'.join(g['faces'][:4])}：{g['n']} 层，第一层 {g['first']:.3g} {w.get('unit', '')}"])
        return out
    if step == "result":
        try:
            q = ctx.call("summary", c)
        except SimError:
            return []
        return [[k["label"], f"{k['text']} {k['unit']}".strip()] for k in q["key"][:6]] + [["要留心", w] for w in q["warnings"][:3]]
    return []


def _brief(s, n=420):
    """卡片上的说明太长时，在一句话的末尾截断。"""
    s = (s or "").strip()
    if len(s) <= n:
        return s
    i = max(s.rfind(x, 0, n) for x in "。；\n")
    return s[:i + 1 if i > n // 3 else n].rstrip() + " ……"


def _card(ctx: Ctx, step, summary="") -> str | None:
    """请用户确认一步。返回 None 表示用户没有意见，否则是交给模型的话。ok 存在 _card.ok 里。"""
    c = ctx.case
    st, go = c.status(), None
    if step == "mesh" or step == "setup" and st["mesh"] == "ok" and c.sure("mesh"):       # 下一步就是计算：把要算多久也写上，点了就直接开始
        go = estimate(c)
    asked = c.state.get("asked") or []                                # 问过一次又回来改的，说法不一样
    again = step in asked
    title = {"geometry": f"几何{'改' if again else '画'}好了，和你想的一样吗？", "setup": f"设置{'改' if again else '写'}好了，对吗？", "mesh": f"网格{'重新' if again else ''}划好了，可以吗？", "result": "计算结果没有问题的话，接着写报告？"}[step]
    rows = facts(ctx, c, step)
    old = (c.state.get("shown") or {}).get(step) if again else None
    c._mark(asked=[*dict.fromkeys([*asked, step])])
    c.showed(step)
    if old:
        from ..post.report import compare, redrawn
        new = c.state["shown"][step]
        if d := compare(old, new) if step == "setup" else redrawn(old, new):
            rows.insert(0, ["这次改了", "；".join(d[:8]) + (f"；等 {len(d)} 处" if len(d) > 8 else "")])
    a = ctx.ask(kind=step, title=title, summary=_brief(summary), facts=rows, seconds=go, next={"geometry": "没问题，下一步", "setup": "没问题，去划网格" if go is None else "没问题，开始计算", "mesh": "没问题，开始计算", "result": "没问题，写报告"}[step])
    t = (a.get("text") or "").strip()
    if a.get("ok"):
        c.confirm(step, *(["solve"] if step == "mesh" or go is not None else []), *(["geometry"] if step == "setup" and not c.free else []))
        ctx.emit("case")
        return f"用户确认了{STEP[step]}。用户还说：{t}" if t else None
    c._mark(sure={k: v for k, v in (c.state.get("sure") or {}).items() if k != step})
    raise Refused(step, f"用户看过{STEP[step]}，还没有同意往下做。" + (f"用户说：{t}\n先按用户说的改好，再用 confirm 请用户确认，然后做下一步。" if t else f"用户没有说要改什么。用 ask_user 问清楚{STEP[step]}哪里要改，先不要往下做。"), t)


class Refused(Exception):
    """用户在确认卡片上说要改。"""

    def __init__(self, step, text, said=""):
        super().__init__(text)
        self.step, self.said = step, said


def need(ctx: Ctx, *steps, summary=""):
    """“每一步都等我确认”时，做下一步之前检查前面几步：用户还没有确认过的，现在就问。返回用户顺带说的话。"""
    if not ctx.step:
        return ""
    said = []
    for k in steps:
        c = ctx.case
        if k == "geometry" and (c.free or c.status()["geometry"] != "ok") or c.sure(k):
            continue
        if t := _card(ctx, k, summary):
            said.append(t)
    return "\n".join(said)


def then(ctx: Ctx, step) -> str:
    """一步做完以后提醒模型：先请用户确认。"""
    return f"\n（先自己检查。有问题就改；没有问题就用 confirm 请用户确认{STEP[step]}，{AFTER[step]}。）" if ctx.step and not ctx.case.sure(step) else ""


def confirm(ctx: Ctx, step, summary=""):
    c = ctx.case
    st = c.status()
    if step == "geometry" and c.free:
        return Out("自由算例的几何写在网格字典里，不用单独确认。请用户确认设置（step: setup）。", ui={"line": "不用确认"})
    if st[{"result": "solve"}.get(step, step)] != "ok":
        raise SimError(f"{STEP[step]}还没有做好，不能请用户确认。" + (st.get("setup_error") or c.state.get(f"{step}_error") or ""))
    if step == "mesh" and not all(q.get("usable", True) for q in ((read_json(c.dir / "网格" / "info.json") or {}).get("quality") or {}).values()):
        raise SimError("网格质量不合格，不能求解。先改几何或网格设置重新划，再请用户确认")
    if not ctx.step:
        return Out("用户选的是中间不用停下来问，直接往下做。", ui={"line": "不用确认"})
    if c.sure(step):
        return Out(f"用户已经确认过{STEP[step]}，可以往下做。", ui={"line": f"{STEP[step]}已确认"})
    t = _card(ctx, step, summary)
    return Out(t or f"用户确认了{STEP[step]}，可以往下做：{AFTER[step]}。", ui={"line": f"{STEP[step]}没问题", "yes": True})


def choose(ctx: Ctx, tool=None, kind=None, why=None, choice=None) -> str:
    """划网格之前先定下来用哪个工具、划结构化还是非结构化。

    “每一步都等我确认”时由用户在窗口里选，AI 给的只是推荐。choice：用户在界面上自己选好的。返回给模型看的话。"""
    from ..mesh import choose as C
    c = ctx.case
    if c.free:
        return ""

    def take(q):
        c.setup(C.apply(c, q))
        c._mark(choice={"key": c.geometry_key(), **{k: q.get(k) for k in ("tool", "kind", "method")}})
        ctx.emit("case")
        return C.text(q)
    if choice:
        take(choice)
        return ""
    last, failed = c.state.get("choice") or {}, c.state.get("mesh_error") or ""
    if not ctx.step:
        if not (tool or kind):
            return ""
        o = C.options(c, tool, kind)
        q = o["pick"]
        if tool in ("icem", *C.ROWS) and q["tool"] != tool or kind and q["kind"] != kind:
            raise SimError(C.cannot(o, tool, kind))
        take({**q, "quality": None})
        return ""
    if last.get("key") == c.geometry_key() and not failed and tool in (None, last["tool"], last["method"]) and kind in (None, last["kind"]):
        return ""                                                     # 这个几何已经选过了，也没有划失败
    o = C.options(c, tool, kind, why or "", failed)
    a = ctx.ask(kind="mesher", title="用什么划网格？", options=o)
    t = (a.get("text") or "").strip()
    if a.get("ok"):
        return f"用户在窗口里选了：{take(a.get('choice') or o['pick'])}。已经写进设置，就按这个划。" + (f"用户还说：{t}" if t else "")
    raise Refused("mesher", "用户还没有选好用什么划网格，先不要划。" + (f"用户说：{t}\n先按用户说的办。" if t else "用 ask_user 问清楚用户想怎么做。"), t)


def _leave_choice(ctx: Ctx, d) -> str:
    """“每一步都等我确认”时，用哪个工具划网格只能由用户在窗口里选：AI 写在设置里的换回原来的。"""
    m, old = d.get("mesh") if isinstance(d, dict) else None, ctx.case.raw().get("mesh")
    if not ctx.step or not isinstance(m, dict) or d.get("physics") == "openfoam":
        return ""
    old, hit = old if isinstance(old, dict) else {}, False

    def back(new, was, keys):
        nonlocal hit
        for k in keys:
            if new.get(k) != was.get(k):
                hit = True
                new.pop(k, None)
                if k in was:
                    new[k] = was[k]
    d["mesh"] = m = {**m}
    back(m, old, ("mesher", "kind", "structured", "quads"))
    if isinstance(m.get("bodies"), dict):
        m["bodies"] = {n: {**v} if isinstance(v, dict) else v for n, v in m["bodies"].items()}
        for n, v in m["bodies"].items():
            if isinstance(v, dict):
                back(v, (old.get("bodies") or {}).get(n) or {}, ("mesher",))
        m["bodies"] = {n: v for n, v in m["bodies"].items() if v}
        if not m["bodies"]:
            m.pop("bodies")
    if not m:
        d.pop("mesh")
    return "用哪个工具划网格、划哪种网格由用户在窗口里选，设置里写的没有采用。要推荐，就写在 mesh 工具的 tool、kind、why 里。" if hit else ""


# ---------------------------------------------------------------- 各个工具
def geometry(ctx: Ctx, code=None, edits=None, params=None):
    c = ctx.case
    if c.free:
        raise SimError("当前方案是自由算例，形状写在 blockMeshDict 等网格字典里，用 openfoam 工具改。要用几何脚本建模，先用 use_case 切到别的方案，或用 new_case 从别的方案新建；几何和网格做好以后，用 openfoam 的 start=\"current\" 接着换求解程序")
    old = c.params
    if edits:
        s = code or c.script
        if not s:
            raise SimError("还没有几何脚本，先用 code 给出完整脚本")
        for e in edits:
            n = s.count(e.get("find") or "\0")
            if n != 1:
                raise SimError(f"edits 里的 find 在脚本里出现了 {n} 次，要正好一次。没有做任何修改：\n{str(e.get('find'))[:200]}")
            s = s.replace(e["find"], e.get("replace", ""))
        keep = old
        code = s
    else:
        keep = {} if code else old
    if not code and not params:
        raise SimError("要给出 code、edits 或 params 中的一个")
    over = {**keep, **(params or {})}
    ctx.say("运行几何脚本")
    ctx.drop(c)
    prev = c.info
    info = c.geometry(code, over, ctx.job)
    ghost = [k for k in over if k not in (info.get("params") or {})]
    if ghost:
        bad = [k for k in params or {} if k in ghost]
        write_json(c.dir / "params.json", {k: v for k, v in over.items() if k not in ghost})
        c._mark(geometry=c.geometry_key())
        if bad:
            raise SimError(f"脚本里没有用 param() 定义参数 {'、'.join(bad)}。现有参数：{'、'.join(info.get('params') or {}) or '没有'}")
    ctx.emit("case")
    t = geometry_text(info) + (f"\n脚本打印的内容：\n{c.printed}" if c.printed else "")
    st = c.status()
    if st["setup"] == "failed":
        t += "\n现有设置和新几何对不上，需要改：" + st["setup_error"]
    t += then(ctx, "geometry")
    f, im = ctx.picture("几何", what="geometry")
    names = {x["name"] for x in (info["faces"] if info["dim"] == "3d" else info["edges"])}
    ui = {"line": f"{len(info['bodies'])} 个部件，{len(names)} 组{'面' if info['dim'] == '3d' else '边'}", "images": [im], "tab": "geometry", "changed": bool(prev)}
    return ctx.see(Out(t, [f], ui), "这是一张几何模型图，图例是各个面的名字。描述形状、各部件的相对位置，以及有没有明显的问题（悬空、错位、缺口）。")


_draft: dict = {}                                                     # 没通过检查的设置，下次可以只改有问题的部分


def setup(ctx: Ctx, settings=None, changes=None):
    if settings is None and changes is None:
        raise SimError("要给出 settings（完整设置）或 changes（要改的部分）")
    said = need(ctx, "geometry")
    c = ctx.case
    if settings is None:
        d, old = _draft.get(str(c.dir)), c.raw()
        if d and d[0] == old:
            old = d[1]
        if not old:
            raise SimError("还没有设置，第一次请用 settings 给出完整设置")
        settings = merge(old, changes)
    elif changes:
        settings = merge(settings, changes)
    if c.free and settings.get("physics") in ("openfoam", None) and builtins_set(settings) - free.KEYS:
        raise SimError("当前方案是自由算例，边界条件、材料、模型、格式都写在 算例/ 的 OpenFOAM 文件里，用 openfoam 工具的 set、edits、files 改，不用 setup")
    said = "\n".join(filter(None, (said, _leave_choice(ctx, settings))))
    try:
        s = c.setup(settings)
    except SimError as e:
        _draft[str(c.dir)] = (c.raw(), settings)
        raise SimError(f"{e}\n（设置还没有生效，但已经记住了。接着用 changes 只改有问题的部分就行）") from None
    _draft.pop(str(c.dir), None)
    ctx.emit("case")
    st = c.status()
    t = setup_text(s, c.info)
    t += "\n网格" + ("不受影响" if st["mesh"] == "ok" else "需要划分" if st["mesh"] == "none" else "需要重新划分") + "。" + then(ctx, "setup") + (f"\n{said}" if said else "")
    if st["mesh"] != "ok" and not c.free:
        from ..mesh import choose as C
        t += "".join(f"\n{x}" for x in [C.about(c.info)] if x)
    if s["physics"] == "openfoam":
        return Out(f"自由算例的设置已保存：步骤 {'　→　'.join(s['steps'])}", ui={"line": s["app"] or "自由算例", "tab": "setup"})
    phys = {"flow": "流场", "heat": "传热", "structure": "结构", "fsi": "流固耦合"}[s["physics"]]
    return Out(t, ui={"line": f"{phys}，{'瞬态' if s['time'].get('end') else '稳态'}" if s["physics"] != "structure" else phys, "tab": "setup", "yaml": to_yaml(settings)})


def mesh(ctx: Ctx, tool=None, kind=None, why=None, choice=None):
    ctx.case.spec()                                                   # 设置有错就先说，不去问用户
    said = need(ctx, "geometry", "setup")
    said = "\n".join(filter(None, (said, choose(ctx, tool, kind, why, choice))))
    c = ctx.case
    s = c.spec()
    t0 = time.time()
    ctx.drop(c)
    try:
        w = c.mesh(ctx.line(c), ctx.job)
    finally:
        ctx.emit("case")
    t = mesh_text(w, c.info)
    e = estimate(c)
    if e:
        t += f"\n求解大约需要 {duration(e)}（粗略估计，{config.cores()} 核）。"
    kw = {}
    if c.info["dim"] == "3d" and s["physics"] != "structure":
        from ..mesh.trace import half
        q = half(c.dir, c.info) or {"axis": int(np.argmin(np.ptp(np.array(c.info["bbox"]), axis=0))), "at": 0.5}
        kw = {"cut": q, "view": ["+x", "-y", "+z"][q["axis"]]}
    from ..post.auto import close
    near = close(c.info)
    if near:
        kw["zoom"] = {"center": np.mean(near, axis=0).tolist(), "size": near[1][0] - near[0][0]}
    f, im = ctx.picture("物体附近的网格" if near else "网格", what="mesh", **kw)
    ok = all(q.get("usable", True) for q in (w.get("quality") or {}).values())
    if not ok:
        t += "\n网格质量不合格，不能求解，要先改几何或网格设置。"
    else:
        t += then(ctx, "mesh")
    t += f"\n{said}" if said else ""
    return ctx.see(Out(t, [f], {"line": f"{w['cells']:,} 个单元，{time.time() - t0:.0f} 秒", "images": [im], "tab": "mesh"}), "这是网格剖面图。说明物体周围和窄缝处的网格够不够细，有没有明显的坏区域。")


def solve(ctx: Ctx, choice=None):
    ctx.case.spec()
    said = need(ctx, "geometry", "setup")
    c = ctx.case
    if c.status()["mesh"] != "ok":
        said += choose(ctx, choice=choice)
        ctx.say("先划网格")
        ctx.drop(c)
        c.mesh(ctx.line(c), ctx.job)
        ctx.emit("case")
    said += need(ctx, "mesh")
    s = c.spec()
    w = read_json(c.dir / "网格" / "info.json") or {}
    e = estimate(c)
    if not (ctx.step and c.sure("solve")):
        no = ctx.approve(title="按现在的设置开始计算", cells=w.get("cells", 0), seconds=e, runs=1)
        if no is not None:
            return Out(no, ui={"line": "没有开始", "refused": True}, error=True)
        if ctx.step:
            c.confirm("solve")
    t0 = time.time()
    ctx.drop(c)
    try:
        r = c.solve(lambda d: ctx.emit("solve", d), ctx.say, ctx.job)
    finally:
        ctx.emit("case")
    learn(r, c.info["dim"] != "3d")
    q = ctx.call("summary", c)
    t = q["text"]
    im, files = [], []
    try:
        v = ctx.call("views", c)["views"][0]
        f, x = ctx.picture(v["title"], what="result", q=v["q"], view=v.get("view"), zoom=v.get("zoom"))
        im, files = [x], [f]
        t += f"\n\n附图：{v['title']}。"
    except (SimError, IndexError) as e:
        t += f"\n\n（配图失败：{e}）"
    t += f"\n{said}" if said else ""
    return ctx.see(Out(t, files, {"line": f"{q['key'][0]['label']} {q['key'][0]['text']} {q['key'][0]['unit']}，用时 {duration(time.time() - t0)}" if q["key"] else f"用时 {duration(time.time() - t0)}", "images": im, "keys": q["key"][:8], "warnings": q["warnings"], "tab": "result"}), f"这是仿真结果图：{im[0]['title'] if im else ''}。描述分布特点，指出不合理的地方。")


def results(ctx: Ctx, time=None):
    q = ctx.call("summary", time=time)
    st = ctx.case.status()["solve"]
    return Out(("注意：设置或几何改过，这是改之前的结果。\n" if st == "stale" else "") + q["text"], ui={"line": q["time"] or "结果摘要", "keys": q["key"][:8], "warnings": q["warnings"], "tab": "result"})


def look(ctx: Ctx, what=None, field=None, slices=None, faces=None, stream=None, arrows=None, iso=None, view=None, zoom=None, range=None, time=None, title=None):
    c = ctx.case
    st = c.status()
    what = what or ("result" if (c.dir / "计算" / "run.json").exists() else "mesh" if st["mesh"] in ("ok", "stale") else "geometry")
    kw = {"what": what}
    if view:
        kw["view"] = view
    if zoom:
        z = zoom.get("size")
        if not zoom.get("center") or not z:
            raise SimError('zoom 要写成 {"center": [x, y, z], "size": 视野大小}')
        kw["zoom"] = {"center": zoom["center"], "size": max(z) if isinstance(z, list) else z}
    text = ""
    if what == "geometry":
        if faces and faces not in (["walls"], ["none"], ["all"]):
            kw["faces"] = faces
        name = title or "几何"
    elif what == "mesh":
        name = title or "网格"
        if slices and c.info["dim"] == "3d":
            a = "xyz".index(slices[0].get("axis", "z"))
            lo, hi = np.array(c.info["bbox"])
            at = slices[0].get("at")
            kw["cut"] = {"axis": a, "at": 0.5 if at is None else float(np.clip((at - lo[a]) / max(hi[a] - lo[a], 1e-12), 0.001, 0.999))}
            kw.setdefault("view", ["+x", "-y", "+z"][a])
    else:
        plain = not (field or slices or faces or stream or arrows or iso)
        if plain:
            v = ctx.call("views", c)["views"][0]
            q, name = dict(v["q"]), title or v["title"]
            for k in ("view", "zoom"):
                if v.get(k) and not (view or zoom):
                    kw[k] = v[k]
        else:
            q, name = {}, title or ""
            q["field"] = field or (iso or {}).get("color") or ctx.call("open", c)["default"]
            if slices:
                q["slices"] = [{"axis": "z"} if not isinstance(x, dict) else {k: v for k, v in x.items() if v is not None} for x in slices]
                if not faces and not view and len(slices) == 1:
                    kw["view"] = {"x": "+x", "y": "-y", "z": "+z"}.get(slices[0].get("axis"), "iso")
                q["faces"] = "none" if not faces else faces
            if faces:
                q["faces"] = faces[0] if faces[0] in ("walls", "all", "none") else faces
            if stream:
                q["stream"] = {"n": 40 if c.info["dim"] != "3d" else 90}
            if arrows:
                q["arrows"] = {"n": 600}
            if iso:
                q["iso"] = [iso] if isinstance(iso, dict) else iso
        if time is not None:
            q["time"] = time
        kw["q"] = q
        if range:
            kw["clim"] = range[:2]
        f = q["field"]
        sx = ctx.call("stats", c, fields=[f], time=q.get("time")).get(f)
        comp = sx["comp"] if sx else ""
        lab, unit = (sx["label"], sx["unit"]) if sx else (f, "")
        name = name or f"{lab}{'（' + comp + ' 分量）' if comp else ''}"
        if sx:
            text = f"{lab}{' ' + comp if comp else ''}：最大 {num(sx['max'])}（{sx['max_at']}，{sx['max_part']}），最小 {num(sx['min'])}（{sx['min_at']}，{sx['min_part']}），平均 {num(sx['mean'])}，单位 {unit or '无'}。"
        if st["solve"] == "stale":
            text = "注意：设置或几何改过，这是改之前的结果。" + text
    f, im = ctx.picture(name, keep=bool(title), **kw)
    return ctx.see(Out((text or f"{name}的图。") + ("已存进报告。" if title else ""), [f], {"line": name, "images": [im], "tab": {"geometry": "geometry", "mesh": "mesh", "result": "result"}[what]}), f"这是{name}的图。描述看到的分布和值得注意的地方。")


def run_script(ctx: Ctx, case: Case, code: str, timeout=300) -> tuple[bool, str, list]:
    d = case.dir / "分析"
    d.mkdir(parents=True, exist_ok=True)
    f = d / f"{time.strftime('%m%d_%H%M%S')}.py"
    k = 1
    while f.exists():
        k += 1
        f = d / f"{time.strftime('%m%d_%H%M%S')}_{k}.py"
    write_text(f, code.rstrip() + "\n")
    rc, out = runtime.stream([sys.executable, "-m", "sim.post.script", str(case.dir), str(f)], case.dir, runtime.python_env(), None, None, ctx.job, timeout)
    got = next((json.loads(x[2:]) for x in reversed(out.splitlines()) if x.startswith("@@")), None)
    text = "\n".join(x for x in out.splitlines() if not x.startswith("@@")).strip()
    if got is None and rc != 3:
        text += f"\n脚本没有正常结束（退出码 {rc}）" + (f"，超过了 {timeout} 秒" if rc < 0 else "")
    return bool(got and got["ok"]), text, (got or {}).get("made") or []


def python(ctx: Ctx, code):
    c = ctx.case
    ctx.say("运行分析脚本")
    ok, text, made = run_script(ctx, c, code)
    from ..post.script import slug
    show = []
    for m in made:
        q = read_json(c.dir / "结果" / "图表" / f"{slug(m['title'])}.json")
        if q:
            if q["type"] == "image":
                q["file"] = ctx.rel(c.dir / "结果" / "图表" / q["file"])
            show.append(q)
    if made:
        text += "\n\n已显示给用户并存进报告：" + "、".join(f"{ {'chart': '图', 'table': '表', 'image': '图片'}[m['type']]}“{m['title']}”" for m in made)
        ctx.emit("case")
    im = [c.dir / "结果" / "图表" / f"{slug(m['title'])}.png" for m in made if m["type"] == "image"]
    return Out(text or "（脚本运行完成，没有输出。用 print 输出要看的数字）", im if ctx.vision else [], {"line": made[-1]["title"] if made else (text.splitlines() or ["完成"])[0][:60], "code": code, "output": text[:6000], "charts": show, "tab": "result" if made else None}, error=not ok)


def _set(d: dict, path: str, v) -> dict:
    """把 a.b.c 这样的路径变成嵌套的改动。"""
    out = cur = {}
    ks = path.split(".")
    for k in ks[:-1]:
        cur[k] = {}
        cur = cur[k]
    cur[ks[-1]] = v
    return out


def _finer(m: dict, lv: str, q0: str) -> dict:
    """换一档网格要改的设置。用户写死的尺寸也跟着缩放，不然三套网格其实是一样的。"""
    k = {"coarse": 1.6, "medium": 1.0, "fine": 1 / 1.6}
    f = k[lv] / k[q0]
    sc = lambda v: float(f"{v * f:.4g}") if isinstance(v, (int, float)) else v
    out = {"quality": lv}
    if m.get("size"):
        out["size"] = sc(m["size"])
    if m.get("bodies"):
        out["bodies"] = {n: {k: sc(v) if k == "size" else lv if k == "quality" else v for k, v in b.items()} for n, b in m["bodies"].items() if isinstance(b, dict)}
    if m.get("refine"):
        out["refine"] = [{k: sc(v) if k == "size" else v for k, v in q.items()} if isinstance(q, dict) else q for q in (m["refine"] if isinstance(m["refine"], list) else [m["refine"]])]
    return out


def _has(d, path):
    for k in path.split("."):
        if not isinstance(d, dict) or k not in d:
            return False
        d = d[k]
    return True


def study(ctx: Ctx, kind, name=None, values=None, runs=None, measure=None, title=None):
    ctx.case.spec()
    need(ctx, "geometry", "setup")
    if ctx.case.status()["mesh"] != "ok":
        choose(ctx)
    base = ctx.case
    s = base.spec()
    raw = base.raw()
    todo = []                                                         # (显示名, 横轴值, 算例)
    if kind == "mesh":
        q0 = (raw.get("mesh") or {}).get("quality", "medium")
        for lv, zh in (("coarse", "粗网格"), ("medium", "中网格"), ("fine", "细网格")):
            if base.free:                                             # 当前网格是中网格，另外两套每个方向变粗、加密 1.5 倍
                v = base if lv == "medium" else base.branch(zh)
                if lv != "medium" and v.status()["solve"] != "ok":
                    free.refine(v.dir, 1.5 if lv == "fine" else 1 / 1.5)
                todo.append((zh, None, v))
                continue
            todo.append((zh, None, base if lv == q0 else base.branch(zh, None, {"mesh": _finer(raw.get("mesh") or {}, lv, q0)})))
        title = title or "网格无关性"
    elif kind == "sweep":
        if not name or not values:
            raise SimError("sweep 要写 name（参数名或设置路径）和 values（取值列表）")
        ps = (base.info or {}).get("params") or {}
        geo = name in ps if isinstance(ps, dict) else False
        if base.free and not re.search(r"[:/]", name):
            raise SimError("自由算例的参数写成“文件:条目”，如 constant/transportProperties:nu、0.orig/U:boundaryField.inlet.value")
        if base.free and ":" not in name:
            name = next((f"{f}:{name[len(f) + 1:]}" for f in free.files(base.dir) if name.startswith((f + ".", f + "/"))), name)
        if not base.free and not geo and "." not in name and not _has(raw, name):
            raise SimError(f"没有参数 {name}。几何参数：{'、'.join(ps) or '没有'}；设置里的量写成路径，如 boundaries.inlet.velocity")
        if not geo and not base.free:
            head = name.rsplit(".", 1)[0]
            if "." in name and not _has(raw, head):
                raise SimError(f"设置里没有 {head}，检查路径。顶层有：{'、'.join(raw)}")
        short = re.split(r"[.:]", name)[-1]
        if base.free:
            f, _, e = name.partition(":")
            short = e.split(".")[-1] if e.split(".")[-1] not in ("value", "uniformValue") else ".".join(e.split(".")[-2:])
        for v in values:
            todo.append((f"{short}={v}", v, base.branch(f"{short}={v}", {name: v} if geo else None, None if geo else {name: v} if base.free else _set({}, name, v))))
        title = title or f"{ps[name].get('note') or name if geo else name.partition(':')[2] or name} 的影响"
    else:
        if not runs:
            raise SimError("runs 要列出每个方案：[{name, params, changes}, …]")
        for q in runs:
            todo.append((q["name"], None, base.branch(q["name"], q.get("params"), q.get("changes"))))
        title = title or "方案对比"
    if len(todo) > 24:
        raise SimError("一次最多算 24 个方案")
    left = [t for t in todo if t[2].status()["solve"] != "ok"]
    if measure and left and base.status()["solve"] == "ok":           # 表达式写错了先说，不要等算完
        _measure(ctx, base, measure)
    one = estimate(base)
    if left:
        no = ctx.approve(title=f"{title}：算 {len(left)} 个方案", cells=(read_json(base.dir / "网格" / "info.json") or {}).get("cells", 0), seconds=one * len(left) * (2 if kind == "mesh" else 1) if one else None, runs=len(left))
        if no is not None:
            return Out(no, ui={"line": "没有开始", "refused": True}, error=True)
    rows, fails = [], []
    for i, (lab, x, c) in enumerate(todo):
        if c.status()["solve"] != "ok":
            ctx.say(f"第 {i + 1}/{len(todo)} 个：{lab}")
            ctx.drop(c)
            try:
                learn(c.run(lambda d, i=i, lab=lab: ctx.emit("solve", {**d, "stage": f"{lab}（{i + 1}/{len(todo)}）" + (f" {d['stage']}" if d.get("stage") else "")}), ctx.line(c, lab), ctx.job), base.info["dim"] != "3d")
            except SimError as e:
                fails.append(f"{lab}：{e}")
                rows.append((lab, x, c, None))
                continue
        rows.append((lab, x, c, _measure(ctx, c, measure)))
        ctx.emit("case")
    good = [q for q in rows if q[3]]
    if not good:
        raise SimError("所有方案都失败了：\n" + "\n".join(fails))
    from ..post.summary import RISE
    for down, up in ((f"{a} [Pa]", f"{b} [Pa]") for a, b in RISE.items()):      # 有的方案升、有的降：都写成升高，降的是负数
        if any(up in q[3] for q in good) and any(down in q[3] for q in good):
            for q in good:
                m = {up if k == down else k: -v if k == down else v for k, v in q[3].items()}
                q[3].clear()
                q[3].update(m)
    keys = list(good[0][3])
    keys = [k for k in keys if all(k in q[3] for q in good) and any(q[3][k] is not None for q in good)]
    if not measure:                                                   # 自动挑：去掉各方案都一样的，最多 8 个
        diff = lambda k: np.ptp([q[3][k] for q in good if q[3][k] is not None]) > 1e-9 * max(abs(q[3][k] or 0) for q in good)
        keys = ([k for k in keys if diff(k)] or keys)[:8]
    from ..post.script import make_chart, store
    out = ctx.root.dir / "对比"
    cells = lambda c: (read_json(c.dir / "网格" / "info.json") or {}).get("cells", 0)
    sized = kind == "mesh" or max(cells(q[2]) for q in good) > 1.02 * min(cells(q[2]) for q in good)        # 网格不一样就列出单元数，免得模型自己猜一个写进报告
    cols = ["方案", *(["单元数"] if sized else []), *keys]
    tab = [[lab, *([f"{cells(c):,}"] if sized else []), *([num(m[k]) if m and m.get(k) is not None else "失败" for k in keys])] for lab, x, c, m in rows]
    extra = []
    weak = ""
    if kind == "mesh" and len(good) > 1 and max(cells(q[2]) for q in good) < 1.3 * min(cells(q[2]) for q in good):
        weak = "\n\n注意：三套网格的单元数差别太小，不能用来判断网格无关性。"
    elif kind == "mesh" and len(good) == 3:
        extra = _gci([cells(q[2]) for q in good], {k: [q[3][k] for q in good] for k in keys}, 2 if base.info["dim"] != "3d" else 3)
    store(out, {"type": "table", "title": title, "columns": cols, "rows": tab, "note": "；".join(fails)})
    show = [{"type": "table", "title": title, "columns": cols, "rows": tab}]
    if extra:
        t2 = f"{title}：网格收敛指数"
        c2 = ["量", "细网格结果", "外推到无限细", "中→细的变化", "GCI（细网格）", "判断"]
        store(out, {"type": "table", "title": t2, "columns": c2, "rows": extra, "note": "按 Celik 等人（2008）的做法，安全系数 1.25。GCI 是细网格结果的离散误差估计。"})
        show.append({"type": "table", "title": t2, "columns": c2, "rows": extra})
    xs = [cells(q[2]) if kind == "mesh" else q[1] for q in good]
    if all(isinstance(x, (int, float)) and not isinstance(x, bool) for x in xs) and len(xs) > 1:
        note = "" if kind == "mesh" else ((base.info.get("params") or {}).get(name) or {}).get("note") or name
        for k in sorted(keys, key=lambda k: -_spread([q[3][k] for q in good]))[:4] if not measure else keys[:6]:
            o = np.argsort(xs)
            lab, _, un = k.partition(" [")
            q = make_chart(f"{title}：{lab}", {lab: {"x": np.array(xs, float)[o], "y": (v := np.array([good[i][3][k] if good[i][3][k] is not None else np.nan for i in o], float)), "marks": True}}, x="单元数" if kind == "mesh" else note, y=f"{lab} [{un}" if un else lab)
            if kind == "mesh" and np.isfinite(v).all() and np.ptp(v) < 0.04 * abs(v[-1]):       # 差别很小时不放大纵轴，免得看起来像变化很大
                q["y"]["range"] = sorted((float(v[-1] - 0.03 * abs(v[-1])), float(v[-1] + 0.03 * abs(v[-1]))))
            store(out, {**q, "type": "chart"})
            show.append({**q, "type": "chart"})
    elif len(good) > 1:
        for k in keys[:4]:
            lab, _, un = k.partition(" [")
            q = make_chart(f"{title}：{lab}", {lab: [m[k] if m[k] is not None else np.nan for _, _, _, m in good]}, y=f"{lab} [{un}" if un else lab, x="方案", kind="bar", categories=[g[0] for g in good])
            store(out, {**q, "type": "chart"})
            show.append({**q, "type": "chart"})
    t = f"{title}\n" + " | ".join(cols) + "\n" + "\n".join(" | ".join(q) for q in tab)
    if extra:
        t += "\n\n网格收敛指数\n量 | 细网格 | 外推 | 中→细变化 | GCI | 判断\n" + "\n".join(" | ".join(q) for q in extra)
    t += weak
    if fails:
        t += "\n\n失败的方案：\n" + "\n".join(fails)
    t += f"\n\n每个方案都保存在项目里（{'、'.join(q[2].name for q in rows)}），可以用 use_case 切换过去细看。当前方案仍是 {base.name}。表和曲线已显示给用户，并会进入报告。"
    ctx.emit("project")
    return Out(t, ui={"line": f"{title}：{len(good)}/{len(todo)} 个完成", "charts": show, "tab": "result"})


def _spread(v):
    v = [x for x in v if x is not None]
    return (max(v) - min(v)) / max(max(abs(x) for x in v), 1e-300) if v else 0


def _measure(ctx, c, measure):
    """每个方案的关键量：{名字 [单位]: 数}。"""
    if measure:
        code = "".join(f"print('@=', {i}, float({e}))\n" for i, e in enumerate(measure.values()))
        ok, text, _ = run_script(ctx, c, code)
        got = {int(m[1]): float(m[2]) for m in re.finditer(r"^@= (\d+) (\S+)$", text, re.M)}
        if not ok and not got:
            raise SimError(f"measure 里的表达式出错：{text[:500]}")
        return {k: got.get(i) if math.isfinite(got.get(i, math.nan)) else None for i, k in enumerate(measure)}
    q = ctx.call("summary", c)
    return {k["label"] + (f" [{k['unit']}]" if k["unit"] else ""): float(k["value"]) for k in q["key"] if isinstance(k["value"], (int, float))}


def _gci(N, data, D):
    """网格收敛指数（Celik 等，2008）。N 从粗到细。"""
    out = []
    h = [n ** (-1 / D) for n in N]
    r21, r32 = h[1] / h[2], h[0] / h[1]                               # 1 细 2 中 3 粗
    if min(r21, r32) < 1.05:
        return out
    for k, (f3, f2, f1) in data.items():
        if None in (f1, f2, f3):
            continue
        e21, e32 = f2 - f1, f3 - f2
        big = max(abs(f1), abs(f2), abs(f3), 1e-300)
        ch = abs(e21) / max(abs(f1), 1e-300)
        if abs(e21) < 1e-6 * big and abs(e32) < 1e-6 * big:
            out.append([k.partition(" [")[0], num(f1), num(f1), "0%", "0%", "和网格无关"])
            continue
        sg = np.sign(e32 / e21) if e21 else 1.0
        p = 2.0
        for _ in range(60):
            q = math.log(max((r21 ** p - sg) / max(r32 ** p - sg, 1e-12), 1e-12)) if sg > 0 or r21 ** p > sg else 0.0
            p = min(max(abs(math.log(abs(e32 / e21)) + q) / math.log(r21), 0.3), 6.0) if e21 and e32 else 2.0
        pp = min(p, 2.5)                                              # 阶数太高不可信，按不超过 2.5 阶外推
        ext = (r21 ** pp * f1 - f2) / (r21 ** pp - 1)
        g = 1.25 * ch / (r21 ** pp - 1)
        verdict = ("已经和网格无关" if g < 0.02 else "基本和网格无关" if g < 0.05 else "还受网格影响，需要继续加密") + ("（粗细之间来回变，外推值仅供参考）" if sg < 0 else "")
        out.append([k.partition(" [")[0], num(f1), num(ext) if sg > 0 else "—", f"{ch * 100:.2g}%", f"{g * 100:.2g}%", verdict])
    return out


def new_case(ctx: Ctx, name, params=None, changes=None, settings=None, code=None):
    base = ctx.case
    clean = re.sub(r"[\\/:*?\"<>|\s]+", "_", str(name)).strip("._")
    if clean in ("main", "") or any(v.name == clean for v in ctx.root.variants()):
        raise SimError(f"方案名 {name} 已经有了，换一个名字，或者用 use_case 切换过去")
    c = base.branch(name, params, changes)
    ctx.activate(c.name)
    t = f"新方案 {c.name} 已建立（从 {base.name} 复制），当前方案已切换过去。"
    ctx.emit("case")
    try:
        if code or params:
            info = c.geometry(code, params if code else None, ctx.job)
            t += "\n" + geometry_text(info)
        if settings is not None:
            t += "\n" + setup_text(c.setup(settings), c.info)
        elif c.free:
            t += "\n" + "\n".join(f"提醒：{x}" for x in free.check(c.dir, c.raw()))
        elif changes is not None:
            t += "\n" + setup_text(c.spec(), c.info)
    except SimError as e:
        raise SimError(f"{t}但是还要改：{e}\n直接用 geometry 或 setup 在这个方案里改，不用重新建方案。") from None
    return Out(t + "\n接下来划网格、求解。", ui={"line": c.name, "tab": "geometry" if code or params else "setup"})


def use_case(ctx: Ctx, name):
    c = ctx.find(name)
    ctx.activate(c.name)
    return Out(state_text(ctx), ui={"line": c.name})


TEXT = {".txt", ".csv", ".dat", ".md", ".py", ".yaml", ".yml", ".json", ".jsonl", ".inp", ".html", ".xml", ".log", ".sta", ".cvg", ".tsv", ".geo", ".xy", ""}
IMAGE = {".png", ".jpg", ".jpeg", ".webp", ".gif", ".bmp"}


def inside(root: Path, p: str) -> Path:
    """只允许访问项目文件夹里的文件。"""
    f = (root / (p or "").lstrip("/\\")).resolve()
    if f != root.resolve() and root.resolve() not in f.parents:
        raise SimError("只能看项目文件夹里的文件")
    return f


def imported(ctx: Ctx, f: Path) -> Out:
    """导入的几何文件：尺寸、孔和管口的位置，加一张图。"""
    import tempfile
    _, txt = runtime.stream([sys.executable, "-X", "utf8", "-m", "sim.geometry.describe", str(f)], config.ROOT, runtime.python_env(), None, None, ctx.job, 180)
    out = Out(f"{ctx.rel(f)}（{size(f.stat().st_size)}）\n{txt.strip()[-6000:]}\n在 geometry 脚本里用 load(\"{f.name}\") 读取。", ui={"line": f.name})
    d = Path(tempfile.mkdtemp(prefix="part-", dir=ctx.case.dir))      # 借用几何步骤画一张图，画不出来就只给文字
    try:
        (d / "输入").mkdir()
        shutil.copy2(f, d / "输入" / f.name)
        c = Case(d)
        row = f.suffix.lower() in (".geomturbo", ".inf")
        if row and f.suffix.lower() == ".inf":                        # 它要用到的几个曲线文件
            for q in f.parent.iterdir():
                if q.suffix.lower() in (".curve", ".crv") and q.is_file():
                    shutil.copy2(q, d / "输入" / q.name)
        c.geometry(f'fluid("air", blade_row(load("{f.name}")))' if row else f'solid("part", load("{f.name}"))', job=ctx.job)
        png = ctx.call("image", c, what="geometry", labels=False)
        keep = ctx.case.dir / "图片" / f"{int(time.time() * 1000)}.png"
        keep.parent.mkdir(exist_ok=True)
        keep.write_bytes(png)
        out.images = [str(keep)]
        out.ui["images"] = [{"type": "image", "title": f.name, "file": ctx.rel(keep)}]
    except (SimError, OSError):
        return out
    finally:
        config.remove(d)
    return ctx.see(out, "这是导入的叶片，图上是一个叶片通道。描述叶片的形状、弯扭和流道的走向" if row else "这是导入的零件。描述它是什么形状、各个管口或安装面在哪里")


def files(ctx: Ctx, path=None, offset=None, limit=None):
    root, c = ctx.root.dir, ctx.case
    f = inside(c.dir, path or "")
    if not f.exists():
        f = inside(root, path or "")
    if not f.exists():
        have, name = [p.relative_to(c.dir).as_posix() for p in c.dir.rglob("*") if p.is_file()][:5000], Path(path).name
        same = lambda n: [p for p in have if p.rsplit("/", 1)[-1] == n]
        near = same(name) or [p for n in difflib.get_close_matches(name, {p.rsplit("/", 1)[-1] for p in have}, 3, 0.5) for p in same(n)]
        near = difflib.get_close_matches(path, near, 8, 0)           # 路径最像的排在前面
        raise SimError(f"没有 {path}" + (f"。相近的文件：{'、'.join(near)}" if near else ""))
    if f.is_dir():
        L = []
        for p in sorted(f.iterdir(), key=lambda p: (p.is_file(), p.name)):
            if p.name.startswith((".", "processor")) or p.name.endswith(".tmp"):
                continue
            if p.is_dir():
                n = sum(1 for _ in p.iterdir())
                L.append(f"{ctx.rel(p)}/  （{n} 项）")
            else:
                L.append(f"{ctx.rel(p)}  {size(p.stat().st_size)}")
        return Out("\n".join(L[:300]) or "空文件夹", ui={"line": path or "项目文件"})
    if f.suffix.lower() in IMAGE:
        return ctx.see(Out(f"图片 {ctx.rel(f)}", [f], {"line": f.name, "images": [{"type": "image", "title": f.name, "file": ctx.rel(f)}]}), "描述这张图的内容。如果是工程图纸，读出尺寸和标注。")
    if f.suffix.lower() in (".step", ".stp", ".iges", ".igs", ".brep", ".stl", ".obj", ".ply", ".3mf", ".geomturbo", ".inf", ".curve", ".crv"):
        return imported(ctx, f)
    if f.suffix.lower() in (".xlsx", ".xls"):
        return Out(f"{ctx.rel(f)} 是 Excel 文件。用 python 工具读取：import pandas as pd; print(pd.read_excel(\"输入/{f.name}\"))", ui={"line": f.name})
    b = f.read_bytes()[:20_000_000]
    if b"\0" in b[:4000]:
        return Out(f"{ctx.rel(f)} 是二进制文件（{size(f.stat().st_size)}），不能直接看", ui={"line": f.name})
    L = b.decode("utf-8", "replace").splitlines()
    n = limit or 200
    a = offset - 1 if offset else max(len(L) - 80, 0) if f.name.startswith("log.") else 0
    part = L[a:a + n]
    return Out(f"{ctx.rel(f)}（共 {len(L)} 行，下面是第 {a + 1}～{a + len(part)} 行）\n" + "\n".join(x[:600] for x in part), ui={"line": f.name})


def tutorial(ctx: Ctx, query=None, path=None):
    lib = runtime.foam().library()
    if path:
        p = re.sub(r"^.*?tutorials/", "", path.strip().strip("/").replace("\\", "/"))
        if p in lib.files:
            return Out(lib.text(p)[:12000], ui={"line": p})
        if p in lib.dirs and p not in lib.app and not any(c.startswith(p + "/setups.orig/") for c in lib.cases) and (inside_ := [c for c in lib.cases if c.startswith(p + "/")]):
            return Out(f"{p} 下的算例：\n" + "\n".join(f"{c}　{lib.app.get(c, '')}" for c in inside_[:150]), ui={"line": p})
        w = lib.resolve(p)
        import tempfile
        d = Path(tempfile.mkdtemp(prefix="看算例-"))
        try:
            q = free.start(d, w)
            text = f"官方算例 {w}，求解程序 {free.main_solver(q['steps'])[0] or '无'}\n" + free.describe(d, q, 6200)
        finally:
            config.remove(d)
        return Out(text + _odd(q) + f"\n用 openfoam 的 start=\"{w}\" 就能从它开始。", ui={"line": w})
    if not query:
        raise SimError("要写 query（搜索词）或 path（算例或文件的路径）")
    words = [w for w in re.split(r"[\s,，、]+", query) if w]
    words = [w for w in words if w.isascii()] or words                # 官方算例里只有英文
    hits = lib.search(words)
    if not hits:
        return Out(f"官方算例里没有出现 {'、'.join(words)}，换个词试试（用 OpenFOAM 的英文关键字）", ui={"line": query})
    top = hits[0][1]
    good = [q for q in hits if q[1] == top]
    L = [f"{len(good)} 个算例" + (f"（没有同时包含全部 {len(words)} 个词的，下面的各含 {top} 个）" if top < len(words) else "") + "，最相关的："]
    low = [w.lower() for w in words]
    for c, _, _, fs in good[:7]:
        L.append(f"\n■ {c}　求解程序 {lib.app.get(c) or '—'}　相关文件：{'、'.join(f.removeprefix(c + '/') for f in fs[:5])}")
        if fs and len(L) < 60:
            ls = lib.small[fs[0]].splitlines()
            i = max(range(len(ls)), key=lambda i: 0 if ls[i].strip().startswith("//") else sum(w in ls[i].lower() for w in low), default=None)
            if i is not None and any(w in ls[i].lower() for w in low):
                L += ["  " + x[:150] for x in ls[max(i - 1, 0):i + 7] if x.strip()]
    if len(good) > 7:
        L.append("\n还有：" + "、".join(q[0] for q in good[7:40]) + (f" 等" if len(good) > 40 else ""))
    L.append("\n用 path 可以看某个算例或文件的完整内容。")
    return Out("\n".join(L), ui={"line": f"{query}：{len(good)} 个算例"})


def _odd(q):
    t = ""
    if q.get("notes"):
        t += "\n说明：" + "；".join(q["notes"])
    if q.get("odd"):
        t += "\n原来的脚本里有平台没有照做的命令（多半是画图或整理）：" + "；".join(map(str, q["odd"][:6]))
    return t


def openfoam(ctx: Ctx, start=None, name=None, files=None, edits=None, set=None, steps=None, title=None, cores=None, time_limit=None):
    c, t, new = ctx.case, [], None
    if start:
        kind = start.strip().strip("/")
        if kind == "current" and c.free:
            raise SimError("当前方案已经是自由算例，直接用 set、edits、files 改就行；想保留现在的结果，先用 new_case 复制一个")
        used = (c.dir / "geometry.py").exists() or (c.dir / "case.yaml").exists() or c.info
        if kind == "current" or used and not (c.free and not (c.dir / "计算" / "run.json").exists()):
            nm = re.sub(r"[\\/:*?\"<>|\s]+", "_", str(name or (kind.rsplit("/", 1)[-1] if kind not in ("current", "empty") else "自由算例"))).strip("._") or "自由算例"
            taken = {v.name for v in ctx.root.variants()} | {"main"}
            k, base = 2, nm
            while nm in taken:
                nm, k = f"{base}_{k}", k + 1
            to = Case(ctx.root.dir / "方案" / nm)
            to.dir.mkdir(parents=True, exist_ok=True)
        else:
            to = c
            for f in ("网格", "计算", "几何", "case.yaml"):
                config.remove(c.dir / f)
        ctx.say("取官方算例" if kind not in ("current", "empty") else "准备文件")
        try:
            q = free.adopt(c, to, ctx.job) if kind == "current" else free.start(to.dir, kind)
        except SimError:
            if to is not c:
                config.remove(to.dir)
            raise
        raw = {"physics": "openfoam", "title": title or q["tutorial"] or "自由算例", **({"tutorial": q["tutorial"]} if q["tutorial"] else {}), "steps": q["steps"]}
        write_text(to.dir / "case.yaml", to_yaml(raw))
        if to is not c:
            ctx.activate(to.name)
            t.append(f"新方案 {to.name} 已建立，当前方案已切换过去。")
        t.append({"current": f"自由算例，文件取自方案 {c.name}。", "empty": "空的自由算例，文件要自己写。"}.get(kind, f"自由算例，从官方算例 {q['tutorial']} 开始。") + _odd(q).replace("\n", " "))
        c, new = to, q
    if not c.free:
        raise SimError("当前方案不是自由算例。先用 start 指定从哪个官方算例开始（或 current、empty）")
    raw = c.raw()
    if steps is not None and not free.split(steps)[0] and free.split(raw.get("steps") or [])[0] and not any("polyMesh/" in k for k in {**free.files(c.dir), **(files or {})}):
        raise SimError(f"steps 要写从头到尾的全部步骤，你给的里面没有划网格的程序（原来有 {'、'.join(free.split(raw['steps'])[0])}）。mesh 和 solve 会各自运行属于自己的那一段，不用为了求解去改 steps。没有做任何修改")
    done, added = free.change(c.dir, files, edits, set) if files or edits or set else ([], [])
    for k, v in (("steps", steps), ("title", title), ("cores", cores), ("time_limit", time_limit)):
        if v is not None:
            raw[k] = v
    free.normalize(raw)
    write_text(c.dir / "case.yaml", to_yaml(raw))
    ctx.emit("case")
    if done:
        t.append(f"改好了 {'、'.join(done)}。" + (f"其中这些条目原来没有，是新加的，确认名字没写错：{'、'.join(added)}。" if added else ""))
    ok = True
    try:
        t += [f"提醒：{x}" for x in free.check(c.dir, raw)]
        st = c.status()
        t.append("网格" + ("不受影响，直接 solve 就会用上这些改动（它每次都从 0.orig 和这些文件重新开始，不用改 steps）" if st["mesh"] == "ok" else "需要划分" if st["mesh"] == "none" else "需要重新划分") + "。")
    except SimError as e:
        ok = False
        t.append(str(e))
    if new or steps is not None and not new:
        t.append(free.describe(c.dir, raw) if new else f"步骤：{'　→　'.join(raw['steps'])}")
    if ok and (w := then(ctx, "setup").strip()):
        t.append(w)
    app = free.main_solver(raw.get("steps") or [])[0]
    return Out("\n".join(t), ui={"line": (f"{app or '自由算例'}" + (f"，参照 {raw['tutorial'].rsplit('/', 1)[-1]}" if raw.get("tutorial") else "") if new else f"改了 {len(done)} 个文件" if done else "已更新") + ("" if ok else "，还没写完"), "tab": "setup"})


def report(ctx: Ctx, title, conclusion, sections=None):
    if not (ctx.case.dir / "计算" / "run.json").exists() and (done := [v for v in (ctx.root, *ctx.root.variants()) if v.status()["solve"] == "ok"]):
        ctx.activate(done[-1].name)                                   # 只算了对比的几个方案、当前方案没有算过：写在算好的方案上
    if ctx.case.status()["solve"] == "ok":
        need(ctx, "result", summary=conclusion)
    c = ctx.case
    write_json(c.dir / "报告.json", {"title": title, "conclusion": conclusion, "sections": sections or []})
    ctx.say("生成报告")
    f = ctx.call("report", c)["file"]
    ctx.emit("case")
    return Out(f"报告已生成：{ctx.rel(f)}（{size(Path(f).stat().st_size)}），界面的“报告”页可以查看、导出 PDF。", ui={"line": title, "report": ctx.rel(f), "tab": "report"})


def ask_user(ctx: Ctx, question, options=None):
    return Out("问题已经显示给用户。这一轮到此结束，等用户回答。", ui={"line": question, "ask": {"question": question, "options": [str(o) for o in options or []][:5]}})


def read_guide(ctx: Ctx, topic):
    s = (ROOT / "guides" / f"{topic}.md").read_text(encoding="utf-8")
    if topic == "methods":
        from ..foam import options
        s = s.rstrip() + "\n" + options.guide()
    return Out(s, ui={"line": GUIDES[topic]})


def call(ctx: Ctx, name: str, args) -> Out:
    """执行一个工具。出错时把原因告诉模型，让它自己改正；只有用户按停止才往外抛。"""
    f = {t["name"]: globals()[t["name"]] for t in TOOLS}.get(name)
    try:
        if f is None:
            raise SimError(f"没有工具 {name}。可用：{'、'.join(SCHEMA)}")
        if args is None:
            raise SimError("工具参数不是合法的 JSON，请重新调用（长文本里的引号和换行要转义）")
        o = f(ctx, **coerce(name, args))
    except runtime.Stopped:
        raise
    except Refused as e:
        o = Out(str(e), ui={"line": f"你要改{STEP.get(e.step, '网格的划法')}" + (f"：{e.said[:60]}" if e.said else ""), "refused": True})
    except SimError as e:
        o = Out(str(e), error=True)
    except Exception as e:
        import traceback
        config.log_error("工具错误.log", f"{name} {json.dumps(args, ensure_ascii=False, default=str)[:2000]}\n{traceback.format_exc()}")
        o = Out(config.full(e) or f"平台内部出错：{type(e).__name__}：{str(e)[:500]}", error=True)
    if len(o.text) > LONG:                                            # 太长的只给头尾，全文留在文件里
        d = ctx.case.dir / "分析"
        d.mkdir(parents=True, exist_ok=True)
        p = d / f"{name}_{int(time.time())}.txt"
        write_text(p, o.text)
        o.text = o.text[:LONG // 2] + f"\n…（中间省略 {len(o.text) - LONG // 2 - 1024} 个字，全文在 {ctx.rel(p)}，可以用 files 读）…\n" + o.text[-1024:]
    if o.error:
        o.ui.setdefault("line", o.text.splitlines()[0][:80] if o.text else "出错")
    return o
