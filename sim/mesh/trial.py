"""试一下 ICEM CFD：各划一个结构化和非结构化的小网格，把启动、划网格、导出、OpenFOAM 读入整条路走一遍。

没有通过时，把用到的脚本和日志打成一个压缩包，方便查原因。里面只有这个小例子，没有用户的模型。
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
KEEP = (".tcl", ".tin", ".log", ".txt", ".fbc", ".json", ".yaml", ".py")


def run(say) -> dict:
    p = find.get("icem")
    if not p["usable"]:
        raise SimError(p["why"] or "没有找到 ICEM CFD")
    from ..pipeline import Case
    top, items = Path(tempfile.mkdtemp(prefix="icem-", dir=config.tempdir())), []
    try:
        for kind, (name, _) in choose.KIND.items():
            t, c = time.time(), Case(top / kind)
            try:
                say(f"{name}：准备一个小例子")
                c.geometry(SHAPE)
                c.setup({**SET, "mesh": {"quality": "coarse", "size": 2, "mesher": "icem", "kind": kind}})
                w = c.mesh(lambda x: say(f"{name}：{x}"))
                q, b = w["quality"]["air"], w["bodies"]["air"]
                items.append({"name": name, "ok": bool(q.get("usable", True)), "text": f"{b['cells']:,} 个单元，最大非正交角 {q['max_non_ortho'] or 0:.0f}°，OpenFOAM 检查{'通过' if q['ok'] else '有问题'}" + (f"。{b['note']}" if b.get("note") else ""), "seconds": round(time.time() - t, 1)})
            except SimError as e:
                items.append({"name": name, "ok": False, "text": str(e).split("\n完整记录在")[0][:700], "seconds": round(time.time() - t, 1)})
        ok = all(x["ok"] for x in items)
        return {"ok": ok, "items": items, "version": p["version"], "file": "" if ok else pack(top, p, items)}
    finally:
        shutil.rmtree(top, ignore_errors=True)


def pack(top, p, items) -> str:
    d = config.DATA / "ICEM 检查记录"
    d.mkdir(parents=True, exist_ok=True)
    f = d / f"ICEM检查_{time.strftime('%m%d_%H%M%S')}.zip"
    with zipfile.ZipFile(f, "w", zipfile.ZIP_DEFLATED) as z:
        z.writestr("说明.txt", f"系统：{platform.platform()}\nICEM CFD：{p['version']}\n启动程序：{p['path']}\n\n" + "\n\n".join(f"{x['name']}：{'通过' if x['ok'] else '没有通过'}，{x['seconds']} 秒\n{x['text']}" for x in items) + "\n")
        for q in sorted(top.rglob("*")):
            if q.is_file() and q.suffix in KEEP and q.stat().st_size < 2e7 and "几何" not in q.parts:
                z.write(q, q.relative_to(top).as_posix())
    return str(f)
