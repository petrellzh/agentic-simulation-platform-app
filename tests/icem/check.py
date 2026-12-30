"""用 ICEM CFD 的替身把标准算例重新划网格、重新求解，和理论值比。

  python tests/icem/check.py                 全部
  python tests/icem/check.py cyl20 joint     指定几个
"""
import os
import shutil
import sys
import tempfile
import time
import traceback
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE.parent), str(HERE), str(HERE.parents[1])]
OUT = Path(os.environ.get("SIM_VALIDATE") or tempfile.gettempdir()) / "icem"
BLOCKS, HEXA, TETRA = ({"mesher": m, "kind": k} for m, k in (("blocks", "structured"), ("icem", "structured"), ("icem", "unstructured")))
PLAN = [("cyl20", BLOCKS), ("cyl20", HEXA), ("pipe", BLOCKS), ("pipe", HEXA), ("pipe_ke", HEXA), ("cavity5", HEXA), ("slab", HEXA), ("joint", BLOCKS), ("joint", HEXA), ("joint", TETRA), ("shell", TETRA)]


def one(n, mesh, env):
    os.environ.update(env)
    import validate as V
    from sim.pipeline import Case
    c, t = V.CASES[n], time.time()
    k = Case(OUT / f"{n}_{mesh['mesher']}_{mesh['kind']}")
    shutil.rmtree(k.dir, ignore_errors=True)
    try:
        k.geometry(c["script"])
        k.setup({**c["spec"], "mesh": {**(c["spec"].get("mesh") or {}), **mesh}})
        m = k.mesh()
        t1 = time.time()
        k.solve()
        return n, mesh, c["label"], [(a, float(b), r, tol) for a, b, r, tol in c["check"](k)], sum(b["cells"] for b in m["bodies"].values()), t1 - t, time.time() - t1
    except Exception as e:
        return n, mesh, c["label"], f"{type(e).__name__}: {e}\n" + ("" if type(e).__name__ == "SimError" else traceback.format_exc()[-900:]), 0, time.time() - t, 0


if __name__ == "__main__":
    import emulator
    OUT.mkdir(parents=True, exist_ok=True)
    env = {"SIM_FIND_ROOTS": str(emulator.fake(OUT / "fake").parent)}
    todo, bad = [x for x in PLAN if not sys.argv[1:] or x[0] in sys.argv[1:]], 0
    with ProcessPoolExecutor(3) as ex:
        for f in as_completed([ex.submit(one, *x, env) for x in todo]):
            n, mesh, label, r, cells, a, b = f.result()
            print(f"{label} | {mesh['mesher']} {mesh['kind']} | {cells} 单元，准备 {a:.0f}s，求解 {b:.0f}s")
            if isinstance(r, str):
                bad += 1
                print("   出错", r)
                continue
            for what, v, ref, tol in r:
                ok = abs(v - ref) <= (float(tol[1:]) if isinstance(tol, str) else tol * abs(ref))
                bad += not ok
                print(f"   {'通过' if ok else '不过'} {what}: {v:.5g}  参考 {ref:.5g}  差 {(v / ref - 1) * 100:+.2f}%")
            sys.stdout.flush()
    print("没通过的：", bad)
    sys.exit(bool(bad))
