"""划网格之前要用户决定的事：用哪个工具、划结构化还是非结构化、具体哪种方法。

options 给出能选的、不能选的和原因，以及推荐哪一种；apply 把用户选的写进设置。平台只推荐，不替用户决定。
"""
from __future__ import annotations

from ..config import SimError
from . import find, plan

KIND = {"structured": ("结构化网格", "六面体排成整齐的行列，单元少、误差小，边界层好控制；形状要能分成规整的几块"),
        "unstructured": ("非结构化网格", "形状再复杂也能划，局部想多细就多细；单元比结构化的多")}
OPEN = {"structured": ("blocks", "sweep"), "unstructured": ("snappy", "cartesian", "poly", "tet", "gmsh")}
ICEM = {"structured": "Hexa 分块六面体", "unstructured": "Tetra 四面体＋Prism 棱柱层"}
ROWS = {"turbogrid": ("TurboGrid", "叶片通道六面体（自动分块）", "贴着叶片一圈 O 型网格，前后左右自动分好块，叶尖间隙也一起划"),
        "numeca": ("AutoGrid5", "叶片通道六面体（O4H 分块）", "贴着叶片一圈 O 型网格，四周是四个 H 型的块，叶尖间隙也一起划")}      # 只划叶片通道的两个软件


def regions(info, spec) -> list:
    """要用这里选的工具来划的部件。结构分析里的固体不在内，它们的网格要给 CalculiX 用。"""
    p = spec["physics"]
    return [] if p == "structure" else [b for b in info["bodies"] if b["kind"] == "fluid" or p == "heat"]


def options(case, tool=None, kind=None, why="", error="") -> dict:
    """给选择窗口用的内容。tool、kind、why 是 AI 的推荐。"""
    from . import blocks, passage
    info, s = case.info, case.spec()
    two, bodies = info["dim"] != "3d", regions(info, s)
    stl = [b["name"] for b in bodies if b["source"] == "mesh"]
    can = {} if not bodies else {b: {"ok": False, "why": "它是三角网格文件（STL），没有 CAD 曲面，分不了块"} for b in stl} if len(stl) == len(bodies) else blocks.check(case.dir, info, [b["name"] for b in bodies])
    fluid = [b["name"] for b in bodies if b["kind"] == "fluid"] or [b["name"] for b in bodies]
    bad = next((f"{n + '：' if len(bodies) > 1 else ''}{can[n]['why']}" for n in fluid if n in can and not can[n]["ok"]), "")
    straight = not two and bodies and all(can.get(n, {}).get("straight") for n in fluid)
    rest = [n for n in (b["name"] for b in bodies) if n in can and not can[n]["ok"]]
    form = "；".join(dict.fromkeys(can[n]["form"] for n in fluid if can.get(n, {}).get("form")))

    def way(keys):
        out = []
        for k in keys:
            name, app, about, ok = plan.MESHERS[k]
            if k in plan.cf.APP and not plan.has(k) or stl and not ok or k == "sweep" and not straight:
                continue
            out.append([k, f"{name}（{app}）", "截面划四边形和边界层，再沿长度方向拉伸；截面里的四边形不成行列" if k == "sweep" else form if k == "blocks" else about])
        return out
    if not bodies:
        own = "结构分析用 CalculiX，它的网格由 Gmsh 划二阶单元"
        kinds = {"unstructured": {"ok": True, "why": "", "methods": [["gmsh", "二阶四面体（Gmsh）" if not two else "二阶四边形、三角形（Gmsh）", own]]}, "structured": {"ok": False, "why": own, "methods": []}}
        other = {k: {"ok": False, "why": own + "，外面划的网格现在只接到 OpenFOAM", "methods": []} for k in KIND}
        rows = {k: other for k in ROWS}
    else:
        flat = [["quad", "四边形为主（Gmsh）", "带边界层，默认"], ["tri", "三角形（Gmsh）", "带边界层"]]
        kinds = {"structured": {"ok": not bad, "why": bad, "methods": [] if bad else [["blocks", "分块六面体（blockMesh）" if not two else "分块四边形（blockMesh）", form]] if two else way(OPEN["structured"])},
                 "unstructured": {"ok": True, "why": "", "methods": flat if two else way(OPEN["unstructured"])}}
        other = {"structured": {"ok": not bad, "why": bad, "methods": [] if bad else [["icem", ICEM["structured"], form]]},
                 "unstructured": {"ok": not two, "why": "二维的非结构化网格用平台自带的 Gmsh 划，ICEM 这里接的是三维的" if two else "", "methods": [] if two else [["icem", ICEM["unstructured"], "先划表面和四面体，再从壁面长棱柱层"]]}}
        no = [passage.why(info, b["name"]) for b in bodies if b["kind"] == "fluid"] or [passage.why(None)]
        no = "" if "" in no else next((w for w in no if w != passage.why(None)), no[0])
        rows = {k: {"structured": {"ok": not no, "why": no, "methods": [] if no else [[k, *v[1:]]]}, "unstructured": {"ok": False, "why": no or f"{v[0]} 只划结构化的六面体网格", "methods": []}} for k, v in ROWS.items()}
    tools = [{"key": "open", "name": "平台自带的开源工具", "about": "snappyHexMesh、cfMesh、Gmsh、blockMesh，不用另外安装", "found": True, "ok": True, "why": "", "kinds": kinds}]
    for p in find.scan():
        ways = rows.get(p["key"], other)
        ok = p["usable"] and any(k["ok"] for k in ways.values())
        tools.append({"key": p["key"], "name": p["name"] + (f" {p['version']}" if p["version"] else ""), "about": f"装在 {p['root']}" if p["found"] else "", "found": p["found"], "ok": ok, "why": p["why"] or ("" if ok else next(k["why"] for k in ways.values() if k["why"])), "kinds": ways, "given": p["given"]})
    now = current(case.raw(), info, s)
    pick, said = recommend(tools, tool, kind, now, form)
    pick["quality"] = s["mesh"].get("quality", "medium")
    size = (case.raw().get("mesh") or {}).get("size") if isinstance(case.raw().get("mesh"), dict) else None
    note = f"{'、'.join(rest)} 分不了块，仍然用默认的方法划" if rest and not bad else ""
    return {"tools": tools, "kinds": {k: {"name": v[0], "about": v[1]} for k, v in KIND.items()}, "pick": pick, "why": (why or "").strip()[:300] if said is None else said, "error": first(error), "note": note, "last": now, "size": f"{size:g} {info['unit']}" if size else "", "bodies": [b["name"] for b in bodies]}


def about(info) -> str:
    """给 AI 看的一句话：这台电脑里装了哪些能划这个几何的商业软件。它推荐工具时要知道。"""
    from . import passage
    if (info or {}).get("dim") != "3d" or not any(b["kind"] == "fluid" for b in info["bodies"]):
        return ""
    name = lambda p: f"{p['name']} {p['version']}".strip() + f"（tool: {p['key']}）"
    have = [p for p in find.scan() if p["usable"]]
    row = [name(p) for p in have if p["key"] in ROWS] if any(not passage.why(info, b["name"]) for b in info["bodies"] if b["kind"] == "fluid") else []
    rest = [name(p) for p in have if p["key"] not in ROWS]
    return "\n".join(filter(None, (
        f"这台电脑装了 {'、'.join(row)}，专门划这种叶片通道，网格比通用的方法好，推荐时优先考虑。" if row else "",
        f"这台电脑{'还' if row else ''}装了 {'、'.join(rest)}，划网格时用户也可以选。" if rest else "")))


def first(e) -> str:
    return "\n".join((e or "").strip().splitlines()[:3])[:500]


def recommend(tools, tool, kind, now, form):
    """推荐哪一种。返回 (选项, 理由)；理由是 None 时用 AI 给的。"""
    by = {t["key"]: t for t in tools}
    want = tool if tool in by else "open" if tool else None
    kind = kind or next((k for k, v in OPEN.items() if tool in v), None)
    good = lambda t, k: t in by and by[t]["ok"] and by[t]["kinds"].get(k, {}).get("ok")
    if tool or kind:
        for t in ([want] if want else ["open", "icem"]):
            for k in ([kind] if kind else list(KIND)):
                if good(t, k):
                    m = [x[0] for x in by[t]["kinds"][k]["methods"]]
                    return {"tool": t, "kind": k, "method": tool if tool in m else m[0]}, None
    for k, v in ROWS.items():
        if good(k, "structured"):
            return {"tool": k, "kind": "structured", "method": k}, f"这是叶轮机械的叶片通道，{v[0]} 专门划这种形状：六面体贴着叶片排，叶尖间隙也能划好"
    if good("open", "structured"):
        return {"tool": "open", "kind": "structured", "method": by["open"]["kinds"]["structured"]["methods"][0][0]}, f"形状规则（{form}），结构化网格单元少、误差小"
    return {"tool": "open", "kind": "unstructured", "method": by["open"]["kinds"]["unstructured"]["methods"][0][0]}, "这个形状分不成规整的块，非结构化网格更合适"


def cannot(o, tool, kind) -> str:
    """不停下来问用户时，要的划法做不到就说明原因。"""
    by = {t["key"]: t for t in o["tools"]}
    t = by[tool if tool in by else "open"]
    if not t["ok"]:
        return f"{t['name']} 用不了：{t['why']}。可以改用平台自带的开源工具"
    k = t["kinds"].get(kind) or {}
    return f"{t['name']}划不了{KIND[kind][0]}：{k.get('why') or '不支持'}。换一种网格类型再试" if kind else f"{t['name']} 划不了这个形状"


def current(raw, info, spec) -> dict:
    """现在的设置相当于选了什么。"""
    m, two = raw.get("mesh") or {}, info["dim"] != "3d"
    if isinstance(m, str):
        m = {}
    ways = {plan.wanted(spec, b) for b in regions(info, spec) if b["kind"] == "fluid"} or {plan.wanted(spec, b) for b in regions(info, spec)} or {"gmsh"}
    k = ways.pop()
    if k == "icem":
        return {"tool": "icem", "kind": m.get("kind") or "unstructured", "method": "icem"}
    if k in ROWS:
        return {"tool": k, "kind": "structured", "method": k}
    if k == "blocks":
        return {"tool": "open", "kind": "structured", "method": "blocks"}
    if two:
        return {"tool": "open", "kind": "unstructured", "method": "tri" if m.get("quads") is False else "quad"}
    return {"tool": "open", "kind": "structured" if k == "sweep" else "unstructured", "method": "snappy" if k == "auto" else k}


def apply(case, choice: dict) -> dict:
    """把用户选的写进设置，返回新的设置。"""
    from . import blocks, passage
    info, s, raw = case.info, case.spec(), case.raw()
    tool, kind, how = choice.get("tool"), choice.get("kind"), choice.get("method")
    if tool not in ("open", "icem", *ROWS) or kind not in KIND:
        raise SimError(f"划网格的工具只能选平台自带的开源工具、ICEM CFD、TurboGrid、AutoGrid5，网格只能选结构化或非结构化（收到：{tool}、{kind}）")
    if tool in ROWS and kind != "structured":
        raise SimError(f"{ROWS[tool][0]} 只划结构化的六面体网格")
    m = raw.get("mesh") or {}
    m = {"quality": m} if isinstance(m, str) else dict(m)
    if choice.get("quality") in ("coarse", "medium", "fine") and choice["quality"] != m.get("quality", "medium"):
        m["quality"] = choice["quality"]
        m.pop("size", None)
    own = {k: {a: b for a, b in v.items() if a != "mesher"} for k, v in (m.pop("bodies", None) or {}).items()}
    for k in ("mesher", "kind", "structured", "quads"):
        m.pop(k, None)
    bodies = regions(info, s)
    if tool == "icem":
        m.update(mesher="icem", kind=kind)
    elif tool in ROWS:                                                 # 不是叶片通道的部件用默认的方法
        rest = [b["name"] for b in bodies if passage.why(info, b["name"])]
        if len(rest) == len(bodies):
            raise SimError(passage.why(info, rest[0]) if rest else "结构分析的网格由 Gmsh 划")
        m["mesher"] = tool
        for n in rest:
            own.setdefault(n, {})["mesher"] = "auto"
    elif not bodies:
        pass
    elif kind == "structured":
        m["mesher"] = how if how in OPEN["structured"] else "blocks"
    elif info["dim"] != "3d":
        m.update({"structured": False, **({"quads": False} if how == "tri" else {})})
    elif any(b["kind"] == "solid" for b in bodies):                    # 固体不受影响，仍然按默认的划
        for b in bodies:
            if b["kind"] == "fluid":
                own.setdefault(b["name"], {})["mesher"] = how if how in OPEN["unstructured"] else "snappy"
    else:
        m["mesher"] = how if how in OPEN["unstructured"] else "snappy"
    if kind == "structured" and len(bodies) > 1 and tool not in ROWS:  # 分不了块的部件用默认的方法
        can = blocks.check(case.dir, info, [b["name"] for b in bodies])
        for b in bodies:
            if not can[b["name"]]["ok"]:
                own.setdefault(b["name"], {})["mesher"] = "auto"
    own = {k: v for k, v in own.items() if v}
    if own:
        m["bodies"] = own
    return {**raw, "mesh": m}


def text(choice: dict, solid=False) -> str:
    """一句话说明选了什么。solid：只有固体部件，网格给 CalculiX 用，四面体不再换成多面体。"""
    t, k, how = choice.get("tool"), KIND[choice["kind"]][0], choice.get("method")
    if t == "icem":
        return f"ICEM CFD，{k}（{ICEM[choice['kind']]}）"
    if t in ROWS:
        return f"{ROWS[t][0]}，{k}（叶片通道六面体）"
    name = {"quad": "四边形为主，Gmsh", "tri": "三角形，Gmsh", "gmsh": "四面体" if solid else ""}.get(how) or (f"{plan.MESHERS[how][0]}，{plan.MESHERS[how][1]}" if how in plan.MESHERS else "")
    return f"开源工具，{k}" + (f"（{name}）" if name else "")
