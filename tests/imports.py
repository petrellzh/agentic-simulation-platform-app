"""检查导入几何文件：同一个带孔的阀体存成七种格式，文件夹和文件名都带中文和空格，读进来取出孔里的流体，核对体积；再各划一次网格。

用法：python tests/imports.py
"""
from __future__ import annotations

import math
import shutil
import sys
import tempfile
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import cadquery as cq  # noqa: E402

from sim.pipeline import Case  # noqa: E402

L, D, SCRIPT = 40.0, 16.0, """part = load("阀体 零件{ext}")
fluid("water", cavity(part))
name("inlet", "<X"); name("outlet", ">X"); name("wall", rest=True)
"""
CASE = {"physics": "flow", "bodies": {"water": {"material": "water"}}, "boundaries": {"inlet": {"type": "inlet", "velocity": 1}, "outlet": "outlet", "wall": "wall"}, "mesh": {"quality": "coarse"}}


def write(shape, f: Path):
    ext = f.suffix
    if ext == ".step":
        cq.exporters.export(cq.Workplane(obj=shape), str(f))
    elif ext == ".brep":
        shape.exportBrep(str(f))
    elif ext == ".iges":
        from OCP.IGESControl import IGESControl_Writer
        w = IGESControl_Writer("MM", 1)
        w.AddShape(shape.wrapped)
        w.ComputeModel()
        w.Write(str(f))
    elif ext in (".stl", ".3mf"):
        cq.exporters.export(cq.Workplane(obj=shape), str(f), tolerance=0.02, angularTolerance=0.05)
    else:
        v, t = shape.tessellate(0.02, 0.05)
        p = [f"{a.x:.6f} {a.y:.6f} {a.z:.6f}" for a in v]
        if ext == ".obj":
            f.write_text("\n".join([*("v " + a for a in p), *("f " + " ".join(str(i + 1) for i in q) for q in t)]) + "\n", encoding="utf-8")
        else:
            f.write_text("\n".join(["ply", "format ascii 1.0", f"element vertex {len(p)}", "property float x", "property float y", "property float z", f"element face {len(t)}", "property list uchar int vertex_indices", "end_header", *p, *("3 " + " ".join(map(str, q)) for q in t)]) + "\n", encoding="utf-8")


def main():
    top = Path(tempfile.mkdtemp(prefix="导入 测试 "))
    part = cq.Workplane("XY").box(L, 30, 30).faces(">X").workplane().hole(D).val()
    want, bad = math.pi * D * D / 4 * L, 0
    for ext in (".step", ".iges", ".brep", ".stl", ".obj", ".ply", ".3mf"):
        t, c = time.time(), Case(top / ext[1:])
        try:
            (c.dir / "输入").mkdir(parents=True)
            write(part, c.dir / "输入" / f"阀体 零件{ext}")
            info = c.geometry(SCRIPT.format(ext=ext))
            got = info["bodies"][0]["volume"]
            c.setup(CASE)
            cells = c.mesh()["cells"]
            ok = abs(got / want - 1) < 0.01 and cells > 500
            print(f"{'通过  ' if ok else '没通过'} {ext[1:].upper():5} 流体体积 {got:.0f} mm³（准确值 {want:.0f}），网格 {cells} 个单元，{time.time() - t:.0f} 秒", flush=True)
            bad += not ok
        except Exception as e:                                        # 一种格式出错，接着查别的
            bad += 1
            print(f"没通过 {ext[1:].upper():5} {type(e).__name__}：{str(e)[:500]}", flush=True)
    shutil.rmtree(top, ignore_errors=True)
    print(f"\n{bad} 种格式没有通过" if bad else "\n全部通过")
    sys.exit(1 if bad else 0)


if __name__ == "__main__":
    main()
