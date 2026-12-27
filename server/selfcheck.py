"""检查求解器能不能用。第一次启动时跑一遍，结果记下来，设置页可以重新检查。"""
from __future__ import annotations

import subprocess
import tempfile
import threading
import time
from pathlib import Path

from sim import config
from sim.config import SimError
from sim.foam import runtime
from sim.foam.files import write_dict

_last: dict = {}
_lock = threading.Lock()


def check(refresh=False) -> dict:
    with _lock:
        if _last and not refresh:
            return _last
        out = []
        for name, f in (("OpenFOAM", _foam), ("CalculiX", _ccx), ("Gmsh", _gmsh)):
            t = time.time()
            try:
                out.append({"name": name, "ok": True, **f(refresh), "seconds": round(time.time() - t, 1)})
            except (SimError, OSError, subprocess.SubprocessError) as e:
                out.append({"name": name, "ok": False, "detail": str(e)[:600]})
        _last.update(items=out, ok=all(q["ok"] for q in out))
        return _last


def _foam(refresh):
    fo = runtime.foam(refresh)
    d = Path(tempfile.mkdtemp(prefix="sim-check-"))
    try:
        # 一个方块，跑一次网格生成；再用两个核跑一次，看并行能不能用
        write_dict(d, "system/controlDict", {"application": "blockMesh", "startTime": 0, "endTime": 1, "deltaT": 1, "writeInterval": 1})
        write_dict(d, "system/fvSchemes", {"gradSchemes": {"default": "Gauss linear"}, "divSchemes": {}, "laplacianSchemes": {}})
        write_dict(d, "system/fvSolution", {})
        write_dict(d, "system/decomposeParDict", {"numberOfSubdomains": 2, "method": "scotch"})
        (d / "system" / "blockMeshDict").write_text("FoamFile{version 2.0; format ascii; class dictionary; object blockMeshDict;}\nscale 1;\nvertices ((0 0 0)(1 0 0)(1 1 0)(0 1 0)(0 0 1)(1 0 1)(1 1 1)(0 1 1));\nblocks (hex (0 1 2 3 4 5 6 7) (8 8 8) simpleGrading (1 1 1));\nedges ();\nboundary ();\nmergePatchPairs ();\n", encoding="ascii")
        runtime.run(["blockMesh"], d, timeout=300)
        par = False
        if fo.mpi:
            try:
                runtime.run(["decomposePar"], d, timeout=120)
                runtime.run(["checkMesh"], d, np=2, timeout=120)
                par = True
            except (SimError, OSError):
                fo.mpi = False                                        # 并行起不来就单核算，慢一些但能用
        return {"version": fo.version, "detail": str(fo.root), "parallel": par, "cores": config.cores() if par else 1}
    finally:
        config.remove(d)


def _ccx(_):
    exe, env = runtime.ccx()
    r = subprocess.run([exe, "-v"], capture_output=True, text=True, timeout=60, env=env, stdin=subprocess.DEVNULL, **config.quiet())
    v = (r.stdout or r.stderr).strip().splitlines()
    v = next((x for x in v if "ersion" in x), v[0] if v else "")
    if not v:
        raise SimError(f"CalculiX 不能运行：{(r.stderr or '没有输出')[-300:]}")
    return {"version": v.replace("This is Version", "").replace("Version", "").strip(), "detail": exe}


# 真的划一个方块：库文件缺了的时候，光是导入不会报错
_CUBE = """from sim.mesh.gmsh_mesh import _import
g = _import()
g.initialize()
g.option.setNumber("General.Terminal", 0)
g.model.occ.addBox(0, 0, 0, 1, 1, 1)
g.model.occ.synchronize()
g.model.mesh.generate(3)
assert len(g.model.mesh.getNodes()[0]) > 8
g.finalize()
print(g.GMSH_API_VERSION)"""


def _gmsh(_):
    import sys
    r = subprocess.run([sys.executable, "-c", _CUBE], capture_output=True, text=True, timeout=90, env=runtime.python_env(), cwd=str(config.ROOT), stdin=subprocess.DEVNULL, **config.quiet())
    if r.returncode:
        raise SimError(f"Gmsh 不能运行：{r.stderr[-300:]}")
    return {"version": r.stdout.strip().splitlines()[-1], "detail": ""}
