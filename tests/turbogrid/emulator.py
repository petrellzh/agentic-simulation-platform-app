"""测试用的 TurboGrid 替身，不随软件发布，也不能当 TurboGrid 用。

没有装 TurboGrid 的电脑上，用它检查平台写出来的会话脚本：
  · ! 开头的行交给真的 Perl 执行；其余的按出现的次序做，和 TurboGrid 一样
  · 每个对象、每个参数的名字都要在官方状态文件里有（names.json，只有名字，取自 Ansys 的开源项目 PyTurboGrid，MIT 许可证）
  · 能填什么值照 Ansys 公开的 TurboGrid Reference Guide；分块没有做完就去改边界层、网格没有生成就导出，都会报错
网格由 tests/turbo/mesher.py 生成，写成一个非结构化的 CGNS 块，叶尖间隙里是三棱柱（和打开 Conformal Tip 时一样）。

    fake(目录, 版本)                做一个假的安装文件夹，返回它的路径；也可以运行 python emulator.py fake 目录 v252
    cfxtg -batch x.tse              由假的启动程序来调用
    cfxtg -session x.tse            同上，另外开一个窗口
"""
import json
import os
import re
import shutil
import subprocess
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve()
sys.path[:0] = [str(HERE.parents[2]), str(HERE.parents[1] / "turbo")]


def fake(folder, version="v252", python=None) -> Path:
    root = Path(folder) / "ansys inc" / version
    p = root / "TurboGrid" / "bin" / ("cfxtg.exe" if os.name == "nt" else "cfxtg")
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


NAMES = json.loads((HERE.parent / "names.json").read_text(encoding="utf-8"))
YES = {"true": True, "on": True, "yes": True, "false": False, "off": False, "no": False}
UNIT = {"m": 1.0, "cm": 0.01, "mm": 1e-3, "in": 0.0254, "ft": 0.3048, "micron": 1e-6}
VALUES = {                                                            # 平台会写到的选项，能填什么
    "Coordinate Frame Type": ("Cartesian", "Cylindrical"),
    "Curve Representation": ("Bspline", "Piece-wise linear"),
    "Surface Representation": ("Bspline", "Piece-wise linear"),
    "Input Angle Units": ("degree", "radian"),
    "Input Length Units": tuple(UNIT),
    "File Length Units": tuple(UNIT),
    "Machine Type": ("Other", "Axial Compressor", "Axial Turbine", "Centrifugal Compressor", "Fan", "Pump", "Radial Turbine", "Hydraulic Turbine", "Inducer"),
    "Periodic Angle Method": ("Specified Count", "Specified Angle"),
    "Principal Axis": ("X", "Y", "Z"),
    "Rotation Axis Type": ("Principal Axis", "Rotation Axis"),
    "Opening Mode": ("Parametric", "Fully extend", "Adjacent blade"),
    "Leading Edge Type": ("Single", "Double"),
    "Trailing Edge Type": ("Single", "Double"),
    "Mesh Generation Mode": ("ATM",),
    "Mesh Size Specification Mode": ("Topology Block Edge Split", "Target Total Node Count", "Target Passage Mesh Size"),
    "Target Mesh Granularity": ("Coarse", "Medium", "Fine", "Specify"),
    "Boundary Layer Specification Method": ("Proportional", "Target First Element Offset", "First Element Offset"),
    "Option": ("None", "Constant Span", "Normal Distance", "Variable Normal Distance", "Profile Number"),
}
SWITCH = {"Visibility", "Conformal Tip Enabled", "Inlet Domain", "Outlet Domain", "Target Maximum Expansion Rate Enabled"}
LENGTH = {"Tip Clearance", "Tip Clearance At Leading Edge", "Tip Clearance At Trailing Edge", "Target First Element Offset"}


def length(v):
    m = re.fullmatch(r"\s*([-+0-9.eE]+)\s*\[(\w+)\]\s*", v)
    if not m or m[2] not in UNIT:
        raise Bad(f"bad length {v!r}")
    return float(m[1]) * UNIT[m[2]]


def curve(path, tags=False):
    """.curve 文件：[(点 (n, 3), {第几个点: 标记})]。"""
    out, P, T = [], [], {}
    for n, line in enumerate(Path(path).read_text(encoding="ascii").splitlines(), 1):
        w = line.split()
        if not w or line.startswith("#"):
            if P:
                out.append((np.array(P), T))
            P, T = [], {}
            continue
        if len(w) not in ((3, 4) if tags else (3,)):
            raise Bad(f"{path} line {n}: {len(w)} fields")
        if len(w) == 4:
            if w[3] not in ("le1", "le2", "te1", "te2"):
                raise Bad(f"{path} line {n}: unknown label {w[3]}")
            T[len(P)] = w[3]
        P.append([float(x) for x in w[:3]])
    if P:
        out.append((np.array(P), T))
    return out


class Turbo:
    def __init__(self, window=None):
        self.w, self.v, self.stage, self.saved = window, {}, "new", True
        self.mesh = self.row = None
        self.log = open("emulator.log", "w", encoding="utf-8")

    def get(self, path, name, default=None):
        return self.v.get((path, name), default)

    # -------------------------------------------------- 设置
    def ccl(self, text):
        if "$" in text or "@" in text:                                # 这两个符号会被 Perl 当成变量
            raise Bad("CCL with $ or @ would be expanded by Power Syntax")
        stack, node, touched = [], [{"o": NAMES}], set()
        for line in text.replace("\\\n", "").splitlines():
            s = line.strip()
            if not s or s.startswith("#"):
                continue
            if s == "END":
                if not stack:
                    raise Bad("END without an object")
                stack.pop()
                node.pop()
            elif m := re.fullmatch(r"([A-Z][A-Z0-9 ]*):\s*([^=]*)", s):
                q = (node[-1].get("o") or {}).get(m[1])
                if q is None:
                    raise Bad(f"unknown object {'/'.join(['', *stack, m[1]])}")
                name = m[1] + (":" + m[2] if m[2] else "")
                stack.append(name)
                node.append(q)
                path = "/" + "/".join(stack)
                if m[1] == "EDGE SPLIT CONTROL" and self.stage in ("new", "geometry"):
                    raise Bad(f"{path} does not exist yet: the topology has not been created")
                if m[1] == "EDGE SPLIT CONTROL" and m[2] != "Blade 1 Boundary Layer Control":
                    raise Bad(f"{path} does not exist")
                if m[1] == "BLADE" and not m[2]:
                    raise Bad("BLADE needs a name")
                touched.add(stack[0])
            elif m := re.fullmatch(r"([^=]+?)\s*=\s*(.*)", s):
                if not stack:
                    raise Bad(f"parameter outside an object: {s}")
                self.set("/" + "/".join(stack), node[-1], m[1], m[2])
            else:
                raise Bad(f"cannot read the line {s!r}")
        if stack:
            raise Bad(f"object {stack} is not closed by END")
        if "GEOMETRY" in touched:
            self.stage = "geometry"
            self.read()

    def set(self, path, node, name, value):
        if name not in node["p"]:
            raise Bad(f"object {path} has no parameter {name!r}")
        if name in VALUES and value not in VALUES[name]:
            raise Bad(f"{path}: {name} cannot be {value!r}")
        if name in SWITCH and value.lower() not in YES:
            raise Bad(f"{path}: {name} cannot be {value!r}")
        if name in LENGTH:
            value = length(value)
        self.log.write(f"{path} {name} = {value}\n")
        self.v[path, name] = value

    def on(self, path, name, default=False):
        return YES[str(self.get(path, name, default)).lower()]

    # -------------------------------------------------- 几何
    def read(self):
        """读入三个 .curve 文件，照 TurboGrid 的要求检查。"""
        G, B = "/GEOMETRY", "/GEOMETRY/BLADE SET/BLADE:Blade 1"
        f = lambda p: (Path(self.get(p, "Input Filename") or ""), UNIT[self.get(p, "Input Length Units") or "cm"])
        for p in (G + "/HUB", G + "/SHROUD", B):
            if not f(p)[0].is_file():
                raise Bad(f"{p}: cannot open file {f(p)[0]}")
        n = int(self.get(G + "/MACHINE DATA", "Bladeset Count") or 0)
        if n < 2 or self.get(G + "/MACHINE DATA", "Periodic Angle Method") != "Specified Count":
            raise Bad("the number of blade sets is not set")
        ends = []
        for p in ("/HUB", "/SHROUD"):
            q = curve(f(G + p)[0])
            if len(q) != 1 or len(q[0][0]) < 2:
                raise Bad(f"{G + p}: one curve is needed")
            x = q[0][0] * f(G + p)[1]
            ends.append(np.c_[x[:, 2], np.hypot(x[:, 0], x[:, 1])])
        S = [(x * f(B)[1], m) for x, m in curve(f(B)[0], True)]
        if len(S) < 2:
            raise Bad("at least two blade profiles are needed")
        for k, t in (("le", "Leading Edge Type"), ("te", "Trailing Edge Type")):
            want = 2 if self.get(B, t) == "Double" else 1
            for i, (x, m) in enumerate(S):
                have = sorted(v for v in m.values() if v[:2] == k)
                if have != [f"{k}{j + 1}" for j in range(want)]:
                    raise Bad(f"profile {i + 1}: {t} needs {want} label(s), found {have}")
                if np.linalg.norm(x[0] - x[-1]) < 1e-9:
                    raise Bad(f"profile {i + 1}: first and last point are the same")
        gap = []
        for p in ("HUB TIP", "SHROUD TIP"):
            q = f"{G}/BLADE SET/{p}"
            o = self.get(q, "Option", "None")
            if o == "Normal Distance":
                gap.append([self.get(q, "Tip Clearance")] * 2)
            elif o == "Variable Normal Distance":
                gap.append([self.get(q, "Tip Clearance At Leading Edge"), self.get(q, "Tip Clearance At Trailing Edge")])
            elif o == "None":
                gap.append([0.0, 0.0])
            else:
                raise Bad(f"{q}: {o} is not covered by this stand-in")
            if None in gap[-1]:
                raise Bad(f"{q}: the clearance is missing")
        for e in ("INLET", "OUTLET"):
            if self.get(f"{G}/{e}", "Opening Mode") != "Fully extend":
                raise Bad(f"{e}: the stand-in only knows Fully extend")
        self.row = (ends[0], ends[1], S, n, gap[1], gap[0])
        r = [np.concatenate([x[:, :2] for x, _ in S])]
        self.lines([np.r_[x, x[:1]] for x, _ in S] + self.rings(), "#7a2f1d", f"Blade 1: {len(S)} profiles, {n} blade sets")
        return r

    def rings(self):
        h, s, S, n, *_ = self.row
        mid = float(np.arctan2(*np.concatenate([x for x, _ in S]).mean(0)[[1, 0]]))
        out = []
        for q in (h, s):
            for a in np.linspace(mid - np.pi / n, mid + np.pi / n, 7):
                out.append(np.c_[q[:, 1] * np.cos(a), q[:, 1] * np.sin(a), q[:, 0]])
        return out

    def lines(self, L, color, text):
        if self.w:
            self.w.draw(L, color, "stand-in for tests   |   " + text)

    # -------------------------------------------------- 动作
    def act(self, line):
        name, _, rest = line.strip().partition(" ")
        a = {}
        for q in filter(None, (x.strip() for x in rest.split(","))):
            k, e, v = q.partition("=")
            if not e:
                raise Bad(f"{name}: cannot read {q!r}")
            a[k.strip()] = v.strip()
        self.log.write("> " + line + "\n")
        f = getattr(self, "do_" + name, None)
        if f is None:
            raise Bad(f"unknown action {name}")
        f(a)

    def do_um(self, a):
        if a.get("mode") not in ("normal", "suspended", "manual") or not a.get("object"):
            raise Bad(f"um: {a}")
        if a["object"] == "/TOPOLOGY SET" and a["mode"] == "normal":
            if self.stage != "geometry":
                raise Bad("the topology needs a blade")
            if self.get("/TOPOLOGY SET", "Mesh Generation Mode", "ATM") != "ATM":
                raise Bad("only ATM")
            self.stage = "topology"
            if self.w:
                g = self.blocks(coarse=True)
                self.lines([q for k, b in g.items() if b.shape[1] > 2 for q in (b[0, 0], b[-1, 0], b[:, 0, 0], b[:, 0, -1])], "#1d4f8a", "Topology: ATM")

    def blocks(self, coarse=False):
        import mesher
        h, s, S, n, tip, root = self.row
        M, D = "/MESH DATA", dict(side=36, nose=8, ring=10, across=8, up=14, down=16, span=28, gap=6)
        want = {"Coarse": 2e4, "Medium": 1e5, "Fine": 2.5e5}.get(self.get(M, "Target Mesh Granularity", "Coarse")) or float(self.get(M, "Target Mesh Node Count"))
        f = 0.35 if coarse else (want / 8.6e4) ** (1 / 3)
        D = {k: max(2 * round(v * f / 2), 4) for k, v in D.items()}
        first = self.get(M + "/EDGE SPLIT CONTROL:Blade 1 Boundary Layer Control", "Target First Element Offset") if self.get(M, "Boundary Layer Specification Method") == "Target First Element Offset" else None
        if self.get(M, "Boundary Layer Specification Method") == "Target First Element Offset" and not first and not coarse:
            raise Bad("Target First Element Offset is not given")
        P = mesher.Passage(h, s, S, n, tip, root)
        g = P.blocks(first=first or 2e-4 * np.linalg.norm(h[-1] - h[0]), **D)
        self.size = D
        return g

    def do_mesh(self, a):
        if self.stage != "topology":
            raise Bad("mesh: the topology set is suspended")
        for k in ("Inlet Domain", "Outlet Domain"):
            if self.on("/MESH DATA", k, "On"):
                raise Bad(f"{k} is on: the passage would get an extra domain")
        gap = max(*self.row[4], *self.row[5]) > 0
        if gap and not self.on("/TOPOLOGY SET", "Conformal Tip Enabled"):
            raise Bad("non-conformal tip interface")
        self.mesh, self.stage = self.blocks(), "mesh"
        if self.w:
            from window import grid
            g = self.mesh
            self.lines([q for k, b in g.items() if not k.startswith("gap") for q in grid(b[:, 0], 2)] + grid(g["skin"][:, :, 0], 2), "#1f6b3a", f"{sum(int(np.prod(b.shape[:3])) for b in g.values())} nodes")

    def do_savemesh(self, a):
        import mesher
        if self.stage != "mesh":
            raise Bad("savemesh: there is no mesh")
        if extra := set(a) - {"filename", "onefile", "onedomain", "addsecondary", "solver"}:
            raise Bad(f"savemesh: unknown {extra}")
        if a.get("solver") not in ("cgns", "cfx5", "fluent") or a.get("onefile") != "True" or a.get("onedomain") != "True":
            raise Bad(f"savemesh: {a}")
        if a["solver"] != "cgns":
            raise Bad("the stand-in only writes CGNS")
        if self.version() < 232:
            raise Bad("this version cannot write CGNS")
        X, cells, faces = one(self.mesh, self.size)
        f = mesher.Cgns(a["filename"])
        f.cells("Passage Main", X, cells, faces)
        f.close()

    @staticmethod
    def version():
        return int(re.search(r"v(\d{3})", os.environ.get("EMU_ROOT", "v252"))[1])

    def do_quit(self, a):
        self.log.close()
        raise SystemExit(0)


def one(g, size):
    """各块合成一个非结构化的块：(点, [(名字, CGNS 类型, 连接表)], {边界: (CGNS 类型, 连接表)})。叶尖间隙里的六面体换成三棱柱。"""
    from scipy.sparse import coo_matrix
    from scipy.sparse.csgraph import connected_components
    from scipy.spatial import cKDTree
    X, ids, at = [], {}, 0
    for k, b in g.items():
        if not k.startswith("gap"):
            ids[k] = np.arange(at, at + int(np.prod(b.shape[:3]))).reshape(b.shape[:3])
            X.append(b.reshape(-1, 3))
            at += ids[k].size
    X = np.concatenate(X)
    P = cKDTree(X).query_pairs(1e-9 * np.abs(X).max() * 100, output_type="ndarray")
    n, lab = connected_components(coo_matrix((np.ones(len(P)), (P[:, 0], P[:, 1])), (len(X), len(X))), directed=False)
    Y = np.empty((n, 3))
    Y[lab] = X
    ids = {k: lab[v] for k, v in ids.items()}

    def hexes(i):
        d = np.einsum("...i,...i", np.cross(Y[i[1:, :-1, :-1]] - Y[i[:-1, :-1, :-1]], Y[i[:-1, 1:, :-1]] - Y[i[:-1, :-1, :-1]]), Y[i[:-1, :-1, 1:]] - Y[i[:-1, :-1, :-1]])
        i = i if d.sum() > 0 else i[::-1]                             # 写进文件的单元，点的次序都要按右手
        return np.stack([i[:-1, :-1, :-1], i[1:, :-1, :-1], i[1:, 1:, :-1], i[:-1, 1:, :-1], i[:-1, :-1, 1:], i[1:, :-1, 1:], i[1:, 1:, 1:], i[:-1, 1:, 1:]], -1).reshape(-1, 8)

    def quads(i):
        return np.stack([i[:-1, :-1], i[1:, :-1], i[1:, 1:], i[:-1, 1:]], -1).reshape(-1, 4)
    H = np.concatenate([hexes(i) for i in ids.values()])
    F = {"HUB": [], "SHROUD": [], "BLADE": [], "INFLOW": [], "OUTFLOW": [], "PER1": [], "PER2": []}
    for k, i in ids.items():
        F["HUB"].append(quads(i[:, 0]))
        F["SHROUD"].append(quads(i[:, -1]))
        if k.startswith("upStream"):
            F["INFLOW"].append(quads(i[0]))
        if k.startswith("downStream"):
            F["OUTFLOW"].append(quads(i[-1]))
        if k.split()[-1] == "down":
            F["PER1"].append(quads(i[:, :, 0]))
        if k.split()[-1] == "up":
            F["PER2"].append(quads(i[:, :, -1]))
    s = ids["skin"][:, :, 0]                                          # 叶片表面，(一圈, 从轮毂到机匣)
    n0, n1 = (size["gap"] if f"gapO {k}" in g else 0 for k in ("hub", "shroud"))
    F["BLADE"].append(quads(s[:, n0:s.shape[1] - n1]))
    W, caps = [], []
    a, b = size["nose"], size["side"]
    i1, i2, i3, m = a, a + b, 2 * a + b, 2 * (a + b)
    tri = []
    up, lo = np.arange(i1, i2 + 1), np.arange(m, i3 - 1, -1)          # 上下两侧，从前往后
    lo[0] = 0
    for i in range(b):
        tri += [(lo[i], lo[i + 1], up[i + 1]), (lo[i], up[i + 1], up[i])]
    tri += [(0, i, i + 1) for i in range(1, a)] + [(i2, i, i + 1) for i in range(i2 + 1, i3)]
    tri = np.array(tri)
    for layers, end in ((range(n0), n0), (range(s.shape[1] - 1 - n1, s.shape[1] - 1), s.shape[1] - 1 - n1)):
        for j in layers:
            W.append(np.c_[s[tri, j], s[tri, j + 1]])
        if len(layers):
            F["HUB" if end == n0 and layers.start == 0 else "SHROUD"].append(s[tri, layers.start if layers.start == 0 else layers.stop])
            caps.append(s[tri, end])
    for w in W:
        d = np.einsum("ij,ij->i", np.cross(Y[w[:, 1]] - Y[w[:, 0]], Y[w[:, 2]] - Y[w[:, 0]]), Y[w[:, 3]] - Y[w[:, 0]])
        w[d < 0] = w[d < 0][:, [0, 2, 1, 3, 5, 4]]
    cells = [("Hexa", 17, H)] + ([("Wedge", 14, np.concatenate(W))] if W else [])
    out = {}
    for k, v in F.items():
        q = [x for x in v if x.shape[1] == 4]
        out[k] = (7, np.concatenate(q))
        if t := [x for x in v if x.shape[1] == 3]:
            out[k + " Tip"] = (5, np.concatenate(t))
    if caps:
        out["BLADE Tip"] = (5, np.concatenate(caps))
    return Y, cells, out


# ---------------------------------------------------------------- 会话脚本
HEAD = r'''$| = 1;
binmode(STDIN); binmode(STDOUT);
sub sim__send { my ($k, $t) = @_; print "\001$k " . length($t) . "\n" . $t; my $r = <STDIN>; exit(3) unless defined($r); chomp($r); die "$r\n" if $r ne "OK"; }
'''


def translate(text) -> str:
    """会话脚本变成一个 Perl 程序：! 的行原样执行，动作和设置发给替身，做完了再往下走。"""
    if any(ord(c) > 126 for c in text):
        raise Bad("the session contains non-ASCII characters")
    out, block = [HEAD], []

    def flush():
        if block:
            t = "\n".join(block) + "\n"
            out.append(f"sim__send('CCL', <<'SIM__END');\n{t}SIM__END\n")
            block.clear()
    for line in text.splitlines():
        if line.startswith("!"):
            flush()
            out.append(line[1:] + "\n")
        elif line.startswith(">"):
            flush()
            q = line[1:].strip().replace("\\", "\\\\").replace("'", "\\'")
            out.append(f"sim__send('ACT', '{q}');\n")
        else:
            block.append(line)
    flush()
    return "".join(out)


def perl():
    for p in (shutil.which("perl"), r"C:\Strawberry\perl\bin\perl.exe", r"C:\Program Files\Git\usr\bin\perl.exe"):
        if p and Path(p).is_file():
            return p
    raise SystemExit("no perl")


def session(path, window):
    text = Path(path).read_text(encoding="utf-8")
    if not window and text.strip().splitlines()[-1].replace(" ", "") != ">quit":
        raise SystemExit("batch mode: the last command of the session must be >quit")
    if k := os.environ.get("EMU_CLOSE"):                              # 装作用户在某一步关掉了窗口
        text = text.replace(f'! sim_note("AT {k}");\n', f'! sim_note("AT {k}");\n> closed\n')
    if window and (k := os.environ.get("EMU_BAD")):                   # 装作开着窗口时有一步做不成，在后台没有问题
        text = text.replace(f'! sim_note("AT {k}");\n', f'! sim_note("AT {k}");\n> broken\n')
    Path("emulator.pl").write_text(translate(text), encoding="ascii")
    w = None
    if window:
        from window import Window
        w = Window("TurboGrid  (stand-in for tests)", full=True)
    T = Turbo(w)
    T.do_closed = lambda a: os._exit(0)
    p = subprocess.Popen([perl(), "emulator.pl"], stdin=subprocess.PIPE, stdout=subprocess.PIPE)
    lines = p.stdout
    if w:                                                             # 有窗口时，等 Perl 的空当里窗口也要能动
        import queue
        import threading
        q = queue.Queue()

        def pump():
            for x in iter(p.stdout.readline, b""):
                body = p.stdout.read(int(x.split()[1])) if x[:1] == b"\001" else b""
                q.put((x, body))
            q.put(None)
        threading.Thread(target=pump, daemon=True).start()

        def items():
            while True:
                try:
                    x = q.get(timeout=0.03)
                except queue.Empty:
                    w.t.update()
                    continue
                if x is None:
                    return
                yield x
    else:
        def items():
            for x in iter(lines.readline, b""):
                yield x, lines.read(int(x.split()[1])) if x[:1] == b"\001" else b""
    for head, body in items():
        if head[:1] != b"\001":
            sys.stdout.write(head.decode("utf-8", "replace"))
            sys.stdout.flush()
            continue
        kind, body = head[1:].split()[0].decode(), body.decode("ascii")
        try:
            T.ccl(body) if kind == "CCL" else T.act(body)
            back = "OK"
        except SystemExit:
            p.kill()
            return 0
        except Exception as e:
            back = f"ERROR {'' if isinstance(e, Bad) else type(e).__name__ + ': '}{e}".replace("\n", " ")
            print(back, flush=True)
            if not isinstance(e, Bad):
                import traceback
                traceback.print_exc()
        p.stdin.write((back + "\n").encode("utf-8"))
        p.stdin.flush()
    return p.wait()


if __name__ == "__main__":
    mode, args = sys.argv[1], sys.argv[2:]
    if mode == "fake":
        print(fake(*args))
        sys.exit()
    if len(args) != 2 or args[0] not in ("-batch", "-session"):
        sys.exit("usage: cfxtg -batch file | -session file")
    window = args[0] == "-session"
    if window and os.environ.get("EMU_NOWIN"):                        # 装作打不开窗口
        sys.exit("cannot open display")
    if os.environ.get("EMU_LICENSE") == "fail":
        print("ANSYS LICENSE MANAGER ERROR: Request name acfd_turbogrid does not exist in the licensing pool. Could not check out a license.")
        sys.exit(1)
    if s := os.environ.get("EMU_WAIT"):                               # 装作启动得很慢
        import time
        time.sleep(float(s))
    code = session(args[1], window)
    if s := os.environ.get("EMU_STAY"):                               # 装作做完以后没有自己退出
        import time
        time.sleep(float(s))
    sys.exit(code)
