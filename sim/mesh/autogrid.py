"""用电脑里装的 NUMECA AutoGrid5（现在归 Cadence，叫 Fidelity AutoGrid）划叶片通道。

平台把轮毂、机匣、叶片写成 .geomTurbo 文件，再写一个 Python 脚本，AutoGrid5 照着一步步做：
  读入叶片 → 行向导（RowWizard）定点数 → 流面 → 叶片间网格 → 三维网格 → 存成 .igg 和 .cgns
脚本由 AutoGrid5 自带的 Python 执行，新旧版本分别是 Python 3 和 Python 2，所以写成两种都能用的样子。
命令的名字和次序来自用户们公开的自动化脚本和他们在 AutoGrid 17.1 上的实测记录；可有可无的设置都单独保护，个别版本没有也不影响划网格。

AutoGrid5 的网格自带三级：每个方向隔一个点取一个，就是它的第二级。要粗一些的网格时平台取第二级，分块不变，质量有保证；
直接去减它的点数，容易划出重叠的单元。
"""
from __future__ import annotations

import math
import os
import re
from pathlib import Path

from .. import config
from ..config import SimError
from . import find, outside, passage, trace

STEP = {"start": "启动", "geometry": "读入轮毂、机匣和叶片", "flow": "定流面", "b2b": "叶片间网格", "3d": "生成三维网格", "export": "导出网格"}
SOFT = "AutoGrid5"
NODES = {"coarse": 1.8e5, "medium": 2.8e5, "fine": 1.45e6}
LAYER = 2.25e4                                                        # 默认的分块在一层流面上大约有多少个点（Rotor 37 上 65 层 146 万）
NEXT = 2.2                                                            # 取第二级网格时，第一层的厚度变成原来的多少倍
SAVE = 'a5_save_mesh("mesh.igg")'


def mesh(case, info, spec, body, h, plan, refine, layers, region, say, job):
    """一个叶片通道。"""
    name, p = body["name"], find.get("numeca")
    if not p["usable"]:
        raise SimError(f"NUMECA AutoGrid5：{p['why']}。可以在“设置”里指定它的位置，或者改用平台自带的开源工具")
    if w := passage.why(info, name):
        raise SimError(w)
    row = passage.Row(case, info, name)
    want, first, ratio = passage.density(info, spec, body, row, layers, NODES)
    n, step = level(want)
    work = passage.folder(case, name, "autogrid")
    row.geomturbo(work / "blade.geomTurbo")
    here = config.ascii_path(work)
    (work / "mesh.py").write_text(script(row, n, first and first / (NEXT if step > 1 else 1), ratio, here.replace("\\", "/")), encoding="ascii", newline="\n")
    gap = max(row.tip) * row.k
    rows = {"start": ("ag-start", None, {"版本": p["version"], "流面": f"{n} 层", "叶片第一层": passage.length(info, first) if first else None}),
            "geometry": ("ag-geometry", lambda q: passage.geometry(q, case, row, name), {"叶片": f"{row.count} 个，取一个通道", "叶型": f"{len(row.b.sections)} 个截面", "叶尖间隙": passage.length(info, gap) if gap else None}),
            "flow": ("ag-flow", None, {"层数": f"{(n - 1) // step + 1} 层"}), "b2b": ("ag-b2b", None, {}), "3d": ("ag-3d", None, {})}
    see = passage.Show(say, name, SOFT, STEP, rows, work, ("igg -autogrid5 -script mesh.py", "igg -autogrid5 -batch -script mesh.py"), ("mesh.py", "blade.geomTurbo"))
    outside.run(p, lambda show: [p["path"], "-autogrid5", *([] if show else ["-batch"]), "-script", f"{here}/mesh.py"], work, here, env(Path(p["root"])), say, job, name, STEP, see)
    parts = load(p, work, here, say, job, name)
    many = sum(int(math.prod(q["grid"].shape[:3])) for q in parts)
    if step > 1:
        less = passage.thin(parts, step)
        if less:
            say(f"{name}：AutoGrid5 划了 {trace.count(many)} 个点，每个方向隔一个点取一个（它的第二级网格）")
            parts = less
        else:
            say(f"{name}：这个网格有的块点数是双数，不能隔点取，按 AutoGrid5 划的全部点来用")
    return see.finish(case, info, spec, parts, row, region, "numeca", {"ag-flow": passage.flows, "ag-b2b": passage.middle}, SAVE, "mesh.cgns", {"AutoGrid5 划的点": trace.count(many)} if step > 1 else {})


def level(want):
    """要这么多点时，让 AutoGrid5 排几层流面、每隔几个点取一个。"""
    best = None
    for step in (1, 2):
        for n in range(33 if step == 1 else 57, 146, 8):
            rows = (n - 1) // step + 1
            off = abs(math.log(LAYER * n / step**3 / want)) + 0.25 * abs(math.log(rows * step / 81))      # 层数要和叶片间的疏密相称
            if best is None or off < best[0]:
                best = (off, n, step)
    return best[1:]


def load(p, work, here, say, job, name) -> list:
    """读它存的网格。CGNS 读不了时，再让它在后台另存一份 PLOT3D 文本。"""
    why = ""
    for f in ("mesh.cgns", "export.cgns"):
        if (work / f).is_file():
            say(f"{name}：读入 AutoGrid5 的网格（{(work / f).stat().st_size / 1e6:.0f} MB）")
            try:
                got = [q for q in passage.read_cgns(work / f, job) if "grid" in q]
                if got:
                    return got
            except SimError as e:
                why = str(e)
    if not (work / "mesh.igg").is_file():
        raise SimError(f"AutoGrid5 划好了 {name}，但没有存下网格文件。完整记录在 {work}")
    say(f"{name}：读不了 CGNS 文件，让 AutoGrid5 另存一份文本格式的")
    (work / "again").mkdir(exist_ok=True)
    (work / "again.py").write_text(AGAIN.replace("@HERE@", here.replace("\\", "/")), encoding="ascii", newline="\n")
    steps = {"start": "启动", "export": "另存网格"}
    outside.run(p, lambda show: [p["path"], "-batch", "-script", f"{here}/again.py"], work / "again", here, env(Path(p["root"])), say, job, name, steps, lambda w: None, False)
    if not (work / "mesh.g").is_file():
        raise SimError(f"读不了 AutoGrid5 的网格：{why or '没有导出文件'}。完整记录在 {work}")
    return passage.read_plot3d(work / "mesh.g", work / "mesh.bcs")


def env(root: Path) -> dict:
    return dict(os.environ)


def script(row, n, first, ratio, here) -> str:
    """给 AutoGrid5 的脚本。它执行脚本时，全局和局部变量可能是分开的，所以函数里只用自己的参数和内置的函数。"""
    more = ["b.set_b2b_default_topology_periodicity_type(1)"]
    if ratio:
        more.append(f"b.set_b2b_default_topology_expansion_ratio_in_bnd_layer({ratio:g})")
    gaps = [k for k, g in (("hub", row.root), ("shroud", row.tip)) if max(g) > 0]
    more += [f"b.{k}_gap().set_number_of_points_in_spanwise_direction(17)" for k in gaps]
    soft = "\n".join(f"""    try:
        {x}
    except Exception as e:
        note("SKIP " + {re.findall(r"[.](\w+)[(]", x)[-1]!r})""" for x in more)
    return f"""# -*- coding: ascii -*-
# Written by the simulation platform. Runs inside NUMECA AutoGrid5 (Python 2 or 3).
import os
import sys
import time
import traceback

HERE = "{here}"
os.chdir(HERE)


def note(text, path=HERE + "/{outside.LOG}"):
    f = open(path, "a")
    f.write(text + "\\n")
    f.close()


def look(step, note=note, wait=time.sleep, show=os.environ.get("SIM_WINDOW") == "1"):
    note("LOOK " + step)
    if show:
        wait(2)


def good(result):
    # the generation commands return (ok, message) in some versions, nothing in others
    if isinstance(result, (tuple, list)) and len(result) > 1 and not result[0]:
        raise RuntimeError(str(result[1]))


step = "start"
try:
    note("PID %d" % os.getpid())
    note("AT start")
    try:
        igg_script_version(2.1)
    except Exception as e:
        pass
    step = "geometry"
    note("AT geometry")
    a5_new_project(1)
    a5_init_new_project_from_a_geomTurbo_file(HERE + "/blade.geomTurbo")
    r = row(1)
    b = r.blade(1)
    try:
        r.set_periodicity({row.count})
    except Exception as e:
        pass
    look(step)
    step = "flow"
    note("AT flow")
    w = r.row_wizard()
    w.set_grid_level(2)
    w.set_flow_path_number({n}){f'''
    w.set_row_cell_width_at_wall({first:.6g})''' if first else ""}
    w.generate()
{soft}
    a5_save_project(HERE + "/mesh.trb")
    good(a5_generate_flow_paths())
    look(step)
    step = "b2b"
    note("AT b2b")
    good(a5_generate_b2b())
    look(step)
    step = "3d"
    note("AT 3d")
    good(a5_generate_3d())
    look(step)
    step = "export"
    note("AT export")
    a5_save_project(HERE + "/mesh.trb")
    a5_save_mesh(HERE + "/mesh.igg")
    if not os.path.isfile(HERE + "/mesh.cgns"):
        a5_export_CGNS_project(HERE + "/export.cgns")
    if not (os.path.isfile(HERE + "/mesh.igg") or os.path.isfile(HERE + "/export.cgns")):
        raise RuntimeError("no mesh file was written")
    note("DONE")
except Exception as e:
    traceback.print_exc()
    note("FAILED " + step + " " + (type(e).__name__ + ": " + str(e)).replace("\\n", " ")[:400])
sys.stdout.flush()
if os.environ.get("SIM_WINDOW") == "1":
    os._exit(0)
"""


AGAIN = """# -*- coding: ascii -*-
# Written by the simulation platform. Saves the finished mesh once more as PLOT3D text.
import os
import traceback

HERE = "@HERE@"


def note(text, path=HERE + "/again/progress.txt"):
    f = open(path, "a")
    f.write(text + "\\n")
    f.close()


try:
    note("PID %d" % os.getpid())
    note("AT start")
    open_igg_project(HERE + "/mesh.igg")
    note("AT export")
    export_plot3D(HERE + "/mesh.g", [3, 1, "ASCII", 0])
    note("DONE")
except Exception as e:
    traceback.print_exc()
    note("FAILED export " + str(e).replace("\\n", " ")[:400])
"""
