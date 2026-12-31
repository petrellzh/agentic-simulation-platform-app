"""用电脑里装的 Ansys TurboGrid 划叶片通道。

平台把轮毂线、机匣线、叶型写成 .curve 文件，再写一个会话脚本（.tse），TurboGrid 照着一步步做：
  读入叶片 → 自动分块（ATM）→ 生成六面体 → 导出 CGNS
脚本里 ! 开头的行是 TurboGrid 自带的 Perl（Power Syntax），用来报告做到哪一步；> 开头的是动作；其余是设置（CCL）。
写法照 Ansys 公开的 TurboGrid User's Guide、Reference Guide 和官方的 Python 客户端 PyTurboGrid（MIT）。
"""
from __future__ import annotations

import os
from pathlib import Path

from .. import config
from ..config import SimError
from . import find, outside, passage, trace

STEP = {"start": "启动", "geometry": "读入轮毂、机匣和叶片", "topology": "自动分块", "mesh": "生成六面体", "export": "导出网格"}
SOFT = "TurboGrid"
NODES = {"coarse": 5e4, "medium": 2.5e5, "fine": 1e6}                 # TurboGrid 自己的三档是 2 万、10 万、25 万个节点，偏粗


def mesh(case, info, spec, body, h, plan, refine, layers, region, say, job):
    """一个叶片通道。"""
    name, p = body["name"], find.get("turbogrid")
    if not p["usable"]:
        raise SimError(f"TurboGrid：{p['why']}。可以在“设置”里指定它的位置，或者改用平台自带的开源工具")
    if w := passage.why(info, name):
        raise SimError(w)
    row = passage.Row(case, info, name)
    want, first, ratio = passage.density(info, spec, body, row, layers, NODES)
    work = passage.folder(case, name, "turbogrid")
    unit = row.curves(work)
    root, here = Path(p["root"]), config.ascii_path(work)
    (work / "mesh.tse").write_text(script(row, unit, want, first, ratio, here.replace("\\", "/")), encoding="ascii", newline="\n")
    n, gap = len(row.b.sections), max(row.tip) * row.k
    rows = {"start": ("tg-start", None, {"版本": p["version"], "目标": f"{trace.count(int(want))} 个节点", "叶片第一层": passage.length(info, first) if first else None}),
            "geometry": ("tg-geometry", lambda q: passage.geometry(q, case, row, name), {"叶片": f"{row.count} 个，取一个通道", "叶型": f"{n} 个截面", "叶尖间隙": passage.length(info, gap) if gap else None}),
            "topology": ("tg-topology", None, {}), "mesh": ("tg-mesh", None, {})}
    see = passage.Show(say, name, SOFT, STEP, rows, work, ("cfxtg -session mesh.tse", "cfxtg -batch mesh.tse"), ("mesh.tse", "hub.curve", "shroud.curve", "profile.curve"))
    outside.run(p, lambda show: [p["path"], "-session" if show else "-batch", "mesh.tse"], work, here, env(root), say, job, name, STEP, see)
    f = work / "mesh.cgns"
    if not f.is_file():
        raise SimError(f"TurboGrid 划好了 {name}，但没有导出网格文件（{f}）。完整记录在 {work}")
    say(f"{name}：读入 TurboGrid 的网格（{f.stat().st_size / 1e6:.0f} MB）")
    return see.finish(case, info, spec, passage.read_cgns(f, job), row, region, "turbogrid", {"tg-topology": passage.topology}, "savemesh filename = mesh.cgns, solver = cgns", "mesh.cgns")


def env(root: Path) -> dict:
    v = root.name[1:]
    return {**os.environ, f"AWP_ROOT{v}": str(root)} if v.isdigit() else dict(os.environ)


def script(row, unit, want, first, ratio, here) -> str:
    """会话脚本。here：工作文件夹，只有英文字符。"""
    e = row.edges
    kind = "".join(f"\n      {a} Edge Type = Double" for a, k in (("Leading", "le"), ("Trailing", "te")) if e[k] > 1)
    tip = lambda what, g: "" if max(g) <= 0 else f"""
    {what} TIP:
      {f"Option = Normal Distance{chr(10)}      Tip Clearance = {g[0] * row.k:.9g} [m]" if abs(g[0] - g[1]) < 1e-9 * max(g) else f"Option = Variable Normal Distance{chr(10)}      Tip Clearance At Leading Edge = {g[0] * row.k:.9g} [m]{chr(10)}      Tip Clearance At Trailing Edge = {g[1] * row.k:.9g} [m]"}
    END"""
    wall = "" if not first else f"""MESH DATA:
  Boundary Layer Specification Method = Target First Element Offset{f'''
  Target Maximum Expansion Rate Enabled = true
  Target Maximum Expansion Rate = {ratio:g}''' if ratio else ''}
  EDGE SPLIT CONTROL:{LABEL} Boundary Layer Control
    Target First Element Offset = {first:.6g} [m]
  END
END
"""
    line = lambda k: f"""
  {k}:
    Coordinate Frame Type = Cartesian
    Curve Representation = Piece-wise linear
    Input Angle Units = degree
    Input Filename = {here}/{k.lower()}.curve
    Input Length Units = {unit}
    Visibility = {"On" if k == "HUB" else "Off"}
  END"""
    return f"""! sub sim_note {{ my $t = shift; if (open(my $f, '>>', '{here}/{outside.LOG}')) {{ print $f "$t\\n"; close($f); }} }}
! sub sim_show {{ my $s = shift; sim_note("LOOK $s"); sleep(2) if $ENV{{'SIM_WINDOW'}}; }}
! sim_note("PID $$");
! sim_note("AT start");
! sim_note("AT geometry");
GEOMETRY:
  MACHINE DATA:
    Bladeset Count = {row.count}
    File Length Units = {unit}
    Machine Type = Other
    Periodic Angle Method = Specified Count
    Principal Axis = Z
    Rotation Axis Type = Principal Axis
  END{line("HUB")}{line("SHROUD")}
  BLADE SET:
    BLADE:{LABEL}
      Coordinate Frame Type = Cartesian
      Curve Representation = Bspline
      Input Angle Units = degree
      Input Filename = {here}/profile.curve
      Input Length Units = {unit}{kind}
      Surface Representation = Bspline
      Visibility = On
    END{tip("HUB", row.root)}{tip("SHROUD", row.tip)}
  END
  INLET:
    Opening Mode = Fully extend
  END
  OUTLET:
    Opening Mode = Fully extend
  END
END
! sim_show("geometry");
! sim_note("AT topology");
TOPOLOGY SET:
  Mesh Generation Mode = ATM{"""
  Conformal Tip Enabled = true""" if max(*row.tip, *row.root) > 0 else ""}
END
MESH DATA:
  Inlet Domain = Off
  Outlet Domain = Off
  Mesh Size Specification Mode = Target Total Node Count
  Target Mesh Granularity = Specify
  Target Mesh Node Count = {int(want)}
END
> um mode=normal, object=/TOPOLOGY SET
{wall}LAYERS:
  LAYER:Hub
    Visibility = On
  END
END
! sim_show("topology");
! sim_note("AT mesh");
> mesh
! sim_show("mesh");
! sim_note("AT export");
> savemesh filename = {here}/mesh.cgns, onefile = True, onedomain = True, addsecondary = True, solver = cgns
! sim_note(-s '{here}/mesh.cgns' ? "DONE" : "FAILED export no mesh file was written");
> quit
"""


LABEL = "Blade 1"
