"""试一下电脑里的划网格软件：划一个小例子，把启动、划网格、导出、OpenFOAM 读入整条路走一遍。
ICEM CFD 划结构化和非结构化各一个，TurboGrid、AutoGrid5 划一个小的叶片通道。

没有通过，或者开着窗口没有做成、退到后台才做成时，把用到的脚本和日志打成一个压缩包，方便查原因。里面只有这个小例子，没有用户的模型。
"""
from __future__ import annotations

import platform
import shutil
import tempfile
import time
import zipfile
from pathlib import Path

from .. import config
from ..config import SimError
from . import choose, find

SHAPE = '''unit("mm")
fluid("air", cq.Workplane("XY").box(80, 40, 10).cut(cq.Workplane("XY").center(-15, 0).circle(5).extrude(20, both=True)))
name("inlet", "<X")
name("outlet", ">X")
name("wall", "rest")
'''
SET = {"physics": "flow", "bodies": {"air": "air"}, "boundaries": {"inlet": {"type": "inlet", "velocity": 1}, "outlet": "outlet"}, "turbulence": "laminar"}
BLADE = '''unit("mm")
hub, shroud = [(-45, 100), (85, 100)], [(-45, 160), (85, 160)]
sections = [blade_section(r, chord=50, stagger=g, camber=c, thickness=0.1) for r, g, c in [(95, 12, 36), (130, 18, 30), (165, 24, 24)]]
fluid("air", blade_row(hub, shroud, sections, blades=18, tip=0.8))
'''
KEEP = (".tcl", ".tin", ".log", ".txt", ".fbc", ".json", ".yaml", ".py", ".tse", ".curve", ".geomTurbo", ".bcs", ".err")


def run(say, key="icem") -> dict:
    p = find.get(key)
    if not p["usable"]:
        raise SimError(p["why"] or f"没有找到 {p['name']}")
    from ..pipeline import Case
    top, items, shy = Path(tempfile.mkdtemp(prefix="try-", dir=config.tempdir())), [], False
    kinds = {k: v[0] for k, v in choose.KIND.items()} if key == "icem" else {"structured": "叶片通道"}
    try:
        for kind, name in kinds.items():
            t, c, told = time.time(), Case(top / kind), []
            try:
                say(f"{name}：准备一个小例子")
                c.geometry(SHAPE if key == "icem" else BLADE)
                c.setup({**SET, "mesh": {"quality": "coarse", **({"size": 2, "kind": kind} if key == "icem" else {}), "mesher": key}})
                w = c.mesh(lambda x: (told.append(x), say(f"{name}：{x}")))
                q, b = w["quality"]["air"], w["bodies"]["air"]
                back = next((f"。{x.split('：', 1)[-1]}" for x in told if "，改在后台" in x), "")      # 开着窗口没有做成，在后台做成了
                shy = shy or bool(back)
                items.append({"name": name, "ok": bool(q.get("usable", True)), "text": f"{b['cells']:,} 个单元，最大非正交角 {q['max_non_ortho'] or 0:.0f}°，OpenFOAM 检查{'通过' if q['ok'] else '有问题'}" + (f"。{b['note']}" if b.get("note") else "") + back, "seconds": round(time.time() - t, 1)})
            except SimError as e:
                items.append({"name": name, "ok": False, "text": str(e).split("\n完整记录在")[0][:700], "seconds": round(time.time() - t, 1)})
        ok = all(x["ok"] for x in items)
        return {"ok": ok, "items": items, "version": p["version"], "file": "" if ok and not shy else pack(top, p, items)}
    finally:
        shutil.rmtree(top, ignore_errors=True)


def pack(top, p, items) -> str:
    d = config.DATA / "划网格软件检查记录"
    d.mkdir(parents=True, exist_ok=True)
    f = d / f"{p['key']}_{time.strftime('%m%d_%H%M%S')}.zip"
    with zipfile.ZipFile(f, "w", zipfile.ZIP_DEFLATED) as z:
        z.writestr("说明.txt", f"系统：{platform.platform()}\n{p['name']}：{p['version']}\n启动程序：{p['path']}\n\n" + "\n\n".join(f"{x['name']}：{'通过' if x['ok'] else '没有通过'}，{x['seconds']} 秒\n{x['text']}" for x in items) + "\n")
        for q in sorted(top.rglob("*")):
            if q.is_file() and q.suffix in KEEP and q.stat().st_size < 2e7 and "几何" not in q.parts:
                z.write(q, q.relative_to(top).as_posix())
    return str(f)
