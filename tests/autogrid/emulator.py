"""测试用的 AutoGrid5 替身，不随软件发布，也不能当 AutoGrid5 用。

没有装 NUMECA 的电脑上，用它检查平台写出来的脚本：只提供公开资料里确认过的命令，写错的名字、漏掉的步骤、对不上的次序都会报错；
脚本按 Python 2 也能懂的写法检查，执行时全局变量和局部变量是分开的。
网格由 tests/turbo/mesher.py 生成，按结构化的块写成 CGNS（HDF5 或 ADF），另存 .bcs；也能写 PLOT3D 文本。

    fake(目录, 版本)                                    做一个假的安装文件夹；也可以运行 python emulator.py fake 目录 fine171
    igg -autogrid5 -batch -script x.py                  由假的启动程序来调用
    igg -autogrid5 -script x.py                         同上，另外开一个窗口
"""
import ast
import os
import pickle
import re
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve()
sys.path[:0] = [str(HERE.parents[2]), str(HERE.parents[1] / "turbo")]


def fake(folder, version="fine171", python=None) -> Path:
    root = Path(folder) / "numeca_software" / version
    p = root / "bin64" / ("iggx86_64.exe" if os.name == "nt" else "igg")
    p.parent.mkdir(parents=True, exist_ok=True)
    if os.name == "nt":
        import launcher
        launcher.build(p, python or sys.executable, HERE, "run")
    else:
        p.write_text(f'#!/bin/sh\nexec "{python or sys.executable}" "{HERE}" run "$@"\n')
        p.chmod(0o755)
    return root


class Bad(Exception):
    pass


def old_python(text):
    """只能用 Python 2 和 3 都有的写法。"""
    if any(ord(c) > 126 for c in text):
        raise SystemExit("SyntaxError: Non-ASCII character in the script")
    for n in ast.walk(ast.parse(text)):
        bad = {ast.JoinedStr: "f-string", ast.Nonlocal: "nonlocal", ast.YieldFrom: "yield from", ast.AsyncFunctionDef: "async", ast.AnnAssign: "annotation", ast.NamedExpr: ":=", ast.Starred: "*"}.get(type(n))
        if isinstance(n, ast.Raise) and n.cause or isinstance(n, ast.arguments) and n.kwonlyargs:
            bad = "raise from / keyword-only"
        if isinstance(n, ast.Name) and n.id in ("FileNotFoundError", "PermissionError", "breakpoint", "exec", "nonlocal"):
            bad = n.id
        if isinstance(n, ast.Call) and isinstance(n.func, ast.Name) and n.func.id == "print" and (len(n.args) != 1 or n.keywords):
            bad = "print with several arguments"
        if bad:
            raise SystemExit(f"SyntaxError: line {getattr(n, 'lineno', '?')}: {bad} does not work in Python 2")


# ---------------------------------------------------------------- 对象：只有确认过的方法
def number(v, lo, hi=10001, whole=True):
    if isinstance(v, bool) or whole and int(v) != v or not lo <= v <= hi:
        raise TypeError(f"bad value {v!r}")
    return v


class Gap:
    def __init__(self, width):
        self.width, self.n = width, 9

    def set_number_of_points_in_spanwise_direction(self, n):
        self.n = number(n, 2)

    def set_clustering(self, x):
        number(x, 0, 1e9, False)


class Blade:
    def __init__(self, A):
        self.A, g = A, A.geo
        self.gaps = {k: Gap(w) for k, w in (("hub", g["root"]), ("shroud", g["tip"])) if np.max(w) > 0}

    def get_shroud_gap(self):
        return int("shroud" in self.gaps)

    def shroud_gap(self):
        return self.gaps["shroud"]

    def hub_gap(self):
        return self.gaps["hub"]

    def set_b2b_default_topology_periodicity_type(self, v):
        if v not in (0, 1):
            raise TypeError(v)

    def set_b2b_default_topology_expansion_ratio_in_bnd_layer(self, v):
        number(v, 1, 100, False)

    def set_b2b_default_topology_cell_width_at_wall(self, v):
        self.A.first = number(v, 1e-12, 1, False)


class Wizard:
    def __init__(self, A):
        self.A, self.level, self.paths, self.width = A, 2, 65, 5e-6

    def set_grid_level(self, v):
        if v not in (1, 2, 3, 4):
            raise TypeError(v)
        self.level = v

    def set_flow_path_number(self, n):
        self.paths = number(n, 3)

    def set_row_cell_width_at_wall(self, v):
        self.width = number(v, 1e-12, 1, False)

    def generate(self):
        self.A.paths, self.A.first, self.A.stage = self.paths, self.width, "wizard"


class Row:
    def __init__(self, A):
        self.A, self.w, self.b = A, Wizard(A), Blade(A)

    def set_periodicity(self, n):
        self.A.count = number(n, 1)

    def row_wizard(self):
        return self.w

    def blade(self, i):
        if i != 1:
            raise IndexError("no such blade")
        return self.b

    def select(self):
        pass


class Auto:
    def __init__(self, window):
        self.window, self.stage, self.geo, self.paths, self.first, self.blocks_ = window, "empty", None, 65, 5e-6, None
        self.log = open("emulator.log", "w", encoding="utf-8")

    def names(self):
        """脚本里能用的命令。"""
        out = {}
        for n in dir(self):
            if n.startswith(("a5_", "igg_", "open_igg", "export_plot")) or n in ("row", "set_preference"):
                f = getattr(self, n)

                def call(*a, _f=f, _n=n):
                    self.log.write(f"{_n}{a}\n")
                    self.log.flush()
                    return _f(*a)
                out[n] = call
        return out

    def _need(self, *stages):
        if self.stage not in stages:
            raise RuntimeError(f"called in the wrong order (now: {self.stage})")

    def _done(self):
        return (1, "") if os.environ.get("EMU_RETURN") == "tuple" else None

    # ---- 命令
    def igg_script_version(self, v):
        number(v, 0.1, 9, False)

    def set_preference(self, name, value):
        pass

    def a5_new_project(self, ask):
        self.stage = "new"

    def a5_init_new_project_from_a_geomTurbo_file(self, path):
        from sim.geometry import bladefile
        self._need("new")
        t = Path(path).read_text(encoding="ascii")
        if not t.startswith("GEOMETRY TURBO"):
            raise RuntimeError("not a geomTurbo file")
        stack = []
        for i, line in enumerate(t.splitlines(), 1):
            w = line.split()
            if w[:1] == ["NI_BEGIN"]:
                stack.append(w[1])
            elif w[:1] == ["NI_END"] and w[1] != "GEOMTURBO":
                if not stack or stack.pop() != w[1]:
                    raise RuntimeError(f"line {i}: {line.strip()} does not match")
        if stack:
            raise RuntimeError(f"not closed: {stack}")
        self.geo = bladefile.read(Path(path), 1.0)
        for k in ("tip", "root"):
            self.geo[k] = np.broadcast_to(np.array(self.geo[k], float).ravel() if np.size(self.geo[k]) != 1 else float(np.ravel(self.geo[k])[0]), 2)
        self.count, self.stage, self.rows = 1, "geometry", [None]     # 叶片数要另外设（有的版本不从文件里读）
        self.count = self.geo["count"]
        self.rows = [Row(self)]
        self.show([np.r_[p, p[:1]] for p in self.geo["sections"]] + self.rings(), "#7a2f1d", f"row 1: {len(self.geo['sections'])} sections, periodicity {self.count}")

    def a5_get_row_number(self):
        return len(self.rows)

    def row(self, n):
        self._need("geometry", "wizard", "flow", "b2b", "3d")
        if not 1 <= n <= len(self.rows):
            raise IndexError("no such row")
        return self.rows[n - 1]

    def a5_save_project(self, path):
        self._need("geometry", "wizard", "flow", "b2b", "3d")
        Path(path).write_text("stand-in for tests\n")

    def a5_generate_flow_paths(self):
        self._need("wizard")
        self.stage = "flow"
        if self.window:
            h, s = self.line("hub"), self.line("shroud")
            self.show([(1 - e) * a + e * b for a, b in zip(self.rings(True)[0], self.rings(True)[1]) for e in np.linspace(0, 1, 17)] if len(h) == len(s) else self.rings(), "#1d4f8a", f"{self.paths} flow paths")
        return self._done()

    def a5_generate_b2b(self):
        self._need("flow")
        self.stage = "b2b"
        self.make()
        if self.window:
            from window import grid
            self.show([q for k, b in self.blocks_.items() if not k.startswith("gap") for q in grid(b[:, b.shape[1] // 2], 2)], "#1d4f8a", "blade to blade, 50% span")
        return self._done()

    def a5_generate_3d(self, *rows):
        self._need("b2b")
        self.stage = "3d"
        if self.window:
            from window import grid
            g = self.blocks_
            self.show([q for k, b in g.items() if not k.startswith("gap") for q in grid(b[:, 0], 2)] + grid(g["skin"][:, :, 0], 2), "#1f6b3a", f"{sum(int(np.prod(b.shape[:3])) for b in g.values())} points")
        return self._done()

    def a5_save_mesh(self, path):
        self._need("3d")
        path = Path(path)
        path.write_bytes(pickle.dumps(self.blocks_))
        self.cgns(path.with_suffix(".cgns"))
        bcs(path.with_suffix(".bcs"), self.blocks_, self.count)

    def a5_export_CGNS_project(self, path):
        self._need("3d")
        self.cgns(Path(path))

    def open_igg_project(self, path):
        self.blocks_, self.stage = pickle.loads(Path(path).read_bytes()), "igg"

    def export_plot3D(self, path, how):
        self._need("igg", "3d")
        if list(how) != [3, 1, "ASCII", 0]:
            raise TypeError(how)
        g = list(self.blocks_.values())
        with open(path, "w") as f:
            f.write(f"{len(g)}\n" + "".join("%d %d %d\n" % b.shape[:3] for b in g))
            for b in g:
                np.savetxt(f, b.transpose(3, 2, 1, 0).ravel(), fmt="%.9e")

    # ---- 网格
    def line(self, k):
        return np.asarray(self.geo[k], float)

    def rings(self, both=False):
        mid = float(np.arctan2(*np.concatenate(self.geo["sections"]).mean(0)[[1, 0]]))
        out = [[np.c_[q[:, 1] * np.cos(a), q[:, 1] * np.sin(a), q[:, 0]] for a in np.linspace(mid - np.pi / self.count, mid + np.pi / self.count, 5)] for q in (self.line("hub"), self.line("shroud"))]
        return out if both else out[0] + out[1]

    def make(self):
        import mesher
        loops = []
        for p in self.geo["sections"]:                                # 吸力面从前缘到尾缘，再从压力面回来；两头的点是重复的
            p = np.asarray(p, float)
            d = np.linalg.norm(np.diff(p, axis=0), axis=1)
            te = int(np.argmin(d[len(d) // 4: 3 * len(d) // 4])) + len(d) // 4
            if d[te] > 1e-9 or np.linalg.norm(p[0] - p[-1]) > 1e-9:
                raise RuntimeError("suction and pressure side do not meet at the edges")
            loops.append((np.r_[p[:te + 1], p[te + 2:-1]], {0: "le1", te: "te1"}))
        b = self.rows[0].b
        gap = max([g.n - 1 for g in b.gaps.values()], default=0)
        k = 1 if os.environ.get("EMU_SIZE") == "real" else 3          # 真的有 146 万个点，平时测试用不到那么多
        size = dict(side=96 // k, nose=24 // k, ring=16, across=36 // k, up=48 // k, down=48 // k)
        size = {a: 4 * max(round(v / 4), 1) for a, v in size.items()}
        P = mesher.Passage(self.line("hub"), self.line("shroud"), loops, self.count, self.geo["tip"], self.geo["root"])
        g = P.blocks(first=self.first, span=self.paths - 1 - gap * len(b.gaps), gap=max(gap, 1), **size)
        old = {"upStream": "inlet", "downStream": "outlet"}
        self.blocks_ = {old.get(q, q): v for q, v in g.items()}
        self.log.write(f"{P.info} {sum(int(np.prod(v.shape[:3])) for v in g.values())} points\n")

    def cgns(self, path):
        import mesher
        if os.environ.get("EMU_CGNS") == "bad":                       # 装作写出来的 CGNS 读不了
            path.write_bytes(b"\x89HDF\r\n\x1a\n" + b"\0" * 5000)
            return
        f = mesher.Cgns(str(path), os.environ.get("EMU_CGNS") == "adf")
        for k, b in self.blocks_.items():
            f.grid(f"r1_f1_Main_Blade_{k}".replace(" ", "_"), b)              # CGNS 的名字最多 32 个字符
        f.close()

    def show(self, lines, color, text):
        if self.window:
            self.window.draw(lines, color, "stand-in for tests   |   " + text)


def bcs(path, blocks, count):
    out = [f"NUMBER_OF_BLOCKS {len(blocks)}"]
    for i, (k, b) in enumerate(blocks.items(), 1):
        out += [f"r1_f1_Main_Blade_{k.replace(' ', '_')} domain{i} FLUID", "%d %d %d" % b.shape[:3], f"ROTATION 0 0 1 0 0 0 {count} 1"]
        for face, (p, q) in (("imin", (1, 2)), ("jmin", (0, 2)), ("kmin", (0, 1)), ("kmax", (0, 1)), ("jmax", (0, 2)), ("imax", (1, 2))):
            out += ["1", f"unknown SOL 1 1 {b.shape[p]} {b.shape[q]}"]
    path.write_text("\n".join(out) + "\n")


if __name__ == "__main__":
    mode, args = sys.argv[1], sys.argv[2:]
    if mode == "fake":
        print(fake(*args))
        sys.exit()
    auto, batch = any(a.lower() == "-autogrid5" for a in args), "-batch" in args
    if set(args) - {"-autogrid5", "-autoGrid5", "-batch", "-print", "-script", args[-1]} or args[-2:-1] != ["-script"]:
        sys.exit("usage: igg [-autogrid5] [-batch] -script file")
    if not batch and os.environ.get("EMU_NOWIN"):                     # 装作打不开窗口
        sys.exit("Error: Can't open display:")
    if os.environ.get("EMU_LICENSE") == "fail":
        print("License call failed for feature FIDELITY_AUTOMESH")
        sys.exit(1)
    text = Path(args[-1]).read_text(encoding="utf-8")
    old_python(text)
    if k := os.environ.get("EMU_CLOSE"):                              # 装作用户在某一步关掉了窗口
        text = text.replace(f'    note("AT {k}")\n', f'    note("AT {k}")\n    os._exit(0)\n')
    if not batch and (k := os.environ.get("EMU_BAD")):                # 装作开着窗口时有一步做不成，在后台没有问题
        text = text.replace(f'    note("AT {k}")\n', f'    note("AT {k}")\n    raise RuntimeError("the window cannot do this")\n')
    w = None
    if not batch:
        from window import Window
        w = Window("AutoGrid5  (stand-in for tests)")
    A = Auto(w)
    G = {"__name__": "__main__", "__builtins__": __builtins__, **A.names()}
    if not auto:                                                      # 只开 IGG 时没有 AutoGrid5 的命令
        G = {k: v for k, v in G.items() if not k.startswith("a5_") and k != "row"}
    if w:                                                             # 脚本停一下的时候，窗口也要能动
        import time
        time.sleep = w.wait
    try:
        exec(compile(text, args[-1], "exec"), G, {})
    except SystemExit:
        raise
    except BaseException:                                             # 真的 IGG 脚本出错时，退出码也是 0
        import traceback
        traceback.print_exc()
    if not batch:
        w.t.mainloop()                                                # 脚本没有让它退出，窗口就一直开着
    sys.exit(0)
