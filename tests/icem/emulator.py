"""测试用的 ICEM CFD 替身，不随软件发布，也不能当 ICEM CFD 用。

没有装 ICEM CFD 的电脑上，用它检查平台写出来的脚本：命令的写法和次序照 Ansys 的 ICEM CFD Programmer's Guide，
Tcl 只开放 8.4 版有的功能，写错的命令、漏掉的步骤、对不上的顶点都会报错。网格由平台自己的插值和 cfMesh 生成，再按 Fluent 的 .msh 写出来。

    fake(目录, 版本)                 做一个假的安装文件夹，返回它的路径；也可以运行 python emulator.py fake 目录 v252
    icemcfd -batch -script x.tcl     由假的启动程序来调用
    icemcfd -script x.tcl            同上，另外开一个窗口，把几何、块、网格画出来
"""
import math
import os
import pickle
import re
import sys
import tkinter
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve()
sys.path.insert(0, str(HERE.parents[2]))


def fake(folder, version="v252", python=None) -> Path:
    """python：用哪个 Python 来运行替身。它要有 tkinter 和 numpy，软件自带的那个没有 tkinter。"""
    root = Path(folder) / "ansys inc" / version
    if os.name == "nt":                                               # Windows 上启动程序是 .bat；导出程序由替身自己代劳，这里只要有这个文件
        d = root / "icemcfd" / "win64_amd"
        for p, t in ((d / "bin" / "icemcfd.bat", f'@echo off\r\nif not defined ICEMCFD_ROOT{version[1:]} exit /b 0\r\n"{python or sys.executable}" "{HERE}" run %*\r\n'), (d / "icemcfd" / "output-interfaces" / "fluent6.exe", "")):
            p.parent.mkdir(parents=True, exist_ok=True)
            p.write_bytes(t.encode("mbcs"))
        return root
    d = root / "icemcfd" / "linux64_amd"
    for p, mode in ((d / "bin" / "icemcfd", "run"), (d / "icemcfd" / "output-interfaces" / "fluent6", "fluent6")):
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(f'#!/bin/sh\nexec "{python or sys.executable}" "{HERE}" {mode} "$@"\n')
        p.chmod(0o755)
    return root


class Bad(Exception):
    pass


# ---------------------------------------------------------------- 只认 Tcl 8.4
NEW = "dict lassign lrepeat lreverse lmap try throw tailcall yield coroutine apply chan lset oo::class zlib lpop lremove ledit".split()


def old_tcl(text):
    if any(ord(c) > 126 for c in text):
        raise Bad("the script contains non-ASCII characters")
    code = "\n".join(x for x in text.splitlines() if not x.lstrip().startswith("#"))
    for pat, what in ((r"\{\*\}", "{*}"), (r"\$\w+\s+(in|ni)\s+\$", "in/ni"), (r"\*\*", "**"), (r"\[(%s)\b" % "|".join(NEW), "a newer command")):
        if m := re.search(pat, code):
            raise Bad(f"not Tcl 8.4: {what} near {code[max(0, m.start() - 40):m.end() + 20]!r}")


# ---------------------------------------------------------------- 几何文件
def read_tin(path):
    rows = iter(Path(path).read_text(encoding="ascii").splitlines())
    G = {"families": [], "points": {}, "curves": {}, "surfaces": {}, "zones": [], "inside": [], "size": 0.0}
    if not next(rows).startswith("// tetin file version"):
        raise Bad("not a tetin file")
    take = lambda n, f=float: [[f(x) for x in next(rows).split()] for _ in range(n)]
    for r in rows:
        w = r.split()
        if not w or r.startswith("//") or r.startswith("#") or w[0] in ("set_triangulation_tolerance", "affix", "return", "define_prism_meshing_parameters"):
            continue
        opt = lambda k: w[w.index(k) + 1]
        if w[0] == "define_family":
            G["families"].append(w[1])
        elif w[0] == "prescribed_point":
            G["points"][opt("name")] = [float(x) for x in w[1:4]]
        elif w[0] == "define_density_poly":
            G["zones"].append((np.array(take(int(opt("npnts")))), float(opt("size"))))
        elif w[0] == "define_curve":
            m = next(rows).split()
            if m[0] != "unstruct_curve":
                raise Bad(r)
            p = np.array(take(int(m[2])))
            take(int(m[4]), int)
            for v, e in (("vertex1", p[0]), ("vertex2", p[-1])):
                if np.abs(np.array(G["points"][opt(v)]) - e).max() > 1e-6 * max(1, np.abs(e).max()):
                    raise Bad(f"curve {opt('name')} does not end at {opt(v)}")
            G["curves"][opt("name")] = p
        elif w[0] == "define_surface":
            m = next(rows).split()
            if m[0] != "unstruct_mesh":
                raise Bad(r)
            p, t = np.array(take(int(m[2]))), np.array(take(int(m[4]), int))
            if t.min() != 0 or t.max() != len(p) - 1:
                raise Bad(f"surface {opt('name')}: wrong point numbers")
            G["surfaces"][opt("name")] = (opt("family"), p, t, float(opt("tetra_size")))
        elif w[0] == "material_point":
            G["inside"].append((opt("family"), [float(x) for x in w[1:4]]))
        elif w[0] == "define_model":
            G["size"], G["ref"] = float(w[1]), float(opt("reference_size"))
        else:
            raise Bad(f"unknown line in the tetin file: {r}")
    for f in [x[0] for x in G["surfaces"].values()] + [x[0] for x in G["inside"]]:
        if f not in G["families"]:
            raise Bad(f"family {f} is not defined")
    return G


# ---------------------------------------------------------------- 命令
class Icem:
    def __init__(self, root, window=False):
        self.root = root
        self.cv = None
        self.seen = {"surface": False, "curve": True, "TRI_3": True, "QUAD_4": True}
        self.geo = self.blk = self.mesh = None
        self.fams, self.curves, self.boco = [], {}, {}
        self.log = open("emulator.log", "w", encoding="utf-8")
        if window:
            t = self.t = tkinter.Tk()
            t.title(f"ICEM CFD {Path(root).name} : (stand-in for tests)")
            t.geometry("900x620+40+40")
            self.cv = tkinter.Canvas(t, bg="#9db4d6", highlightthickness=0)
            self.cv.pack(fill="both", expand=True)
            t.protocol("WM_DELETE_WINDOW", lambda: os._exit(0))        # 用户关掉窗口：真的 ICEM 也就退出了
            t.update()
            managed(t)
        else:
            t = self.t = tkinter.Tcl()
        for c in NEW:
            t.eval(f"catch {{rename {c} {{}}}}")
        t.eval("rename incr sim__incr\nproc incr {v {n 1}} {upvar 1 $v x; if {![info exists x]} {error \"can't read \\\"$v\\\": no such variable\"}; set x [expr {$x+$n}]}")
        for n in dir(self):
            if n.startswith("ic_"):
                t.createcommand("sim__" + n, self._wrap(n))
                t.eval(f"proc {n} args {{set r [eval [linsert $args 0 sim__{n}]]; if {{[lindex $r 0]}} {{error [lindex $r 1]}}; lindex $r 1}}")
        t.createcommand("exit", self._exit)

    # -------------------------------------------------- 窗口
    def ic_view(self, what, *a):
        if what not in ("home", "front", "back", "top", "bottom", "left", "right", "isometric"):
            raise Bad(f"ic_view {what}")
        self._draw()

    def ic_visible(self, kind, what, on):
        if kind not in ("geometry", "unstruct", "family") or on not in ("0", "1"):
            raise Bad(f"ic_visible {kind} {what} {on}")
        self.seen[what] = on == "1"

    def _draw(self):
        if self.cv is None:
            return
        self.cv.delete("all")
        L, color = [], "#103060"
        if self.mesh:
            M, color = self.mesh, "#0a5c2c"
            off, lab, X = M["off"], M["lab"], M["points"]
            ids = np.concatenate([np.arange(q["start"], q["start"] + q["n"]) for q in M["patches"].values()])
            for i in ids[:: len(ids) // 2500 + 1]:
                q = lab[off[i]:off[i + 1]]
                L.append(X[np.r_[q, q[0]]])
        elif self.blk and self.blk["blocks"]:
            L = [self._path(e) for e in self._cache()["edges"]]
        elif self.geo:
            L = [p for _, p in self.curves.values()]
            if self.seen["surface"]:
                L += [p[np.r_[q, q[0]]] for _, p, t, _ in self.geo["surfaces"].values() for q in t[:: len(t) // 300 + 1]]
        if not L:
            return
        a = np.concatenate(L)
        R = np.array([[0.82, 0.57, 0], [-0.25, 0.36, 0.9]])
        lo, hi = (a @ R.T).min(0), (a @ R.T).max(0)
        w, h = max(self.cv.winfo_width(), 300), max(self.cv.winfo_height(), 200)
        s = 0.86 * min(w / max(hi[0] - lo[0], 1e-9), h / max(hi[1] - lo[1], 1e-9))
        for p in L:
            q = (p @ R.T - (lo + hi) / 2) * s
            self.cv.create_line(*np.c_[w / 2 + q[:, 0], h / 2 - q[:, 1]].ravel().tolist(), fill=color)
        self.cv.create_text(12, 12, anchor="nw", text=f"{len(L)} lines", fill="#203040")

    def _wrap(self, n):
        f = getattr(self, n)

        def g(*a):
            self.log.write(f"{n} {' '.join(map(str, a))}"[:300] + "\n")
            try:
                r = f(*[str(x) for x in a])
            except Exception as e:                                    # 出错的说明要能在脚本里用 catch 接到
                return ("1", f"{'' if isinstance(e, Bad) else type(e).__name__ + ': '}{e}")
            return ("0", "" if r is None else str(r))
        return g

    def _exit(self, *a):
        self.log.close()
        sys.stdout.flush()
        os._exit(0)

    def split(self, s):
        return self.t.splitlist(s)

    def pos(self, s):
        p = [float(x) for x in self.split(s)]
        if len(p) != 3:
            raise Bad(f"bad point {s}")
        return np.array(p)

    # -------------------------------------------------- 几何
    def _geo(self):
        if self.geo is None:
            raise Bad("no geometry loaded")

    def ic_get_global(self, name):
        return "emulator" if name == "Version" else ""

    def ic_load_tetin(self, f):
        self.geo = read_tin(f)
        self.fams = list(self.geo["families"])
        self.curves = {k: ("poly", v) for k, v in self.geo["curves"].items()}

    def ic_geo_new_family(self, f, update="1"):
        self._geo()
        if not re.fullmatch(r"[A-Z][A-Z0-9_.]*", f):
            raise Bad(f"error parsing family {f}")
        if f in self.fams:
            return "0"
        self.fams.append(f)
        return "1"

    def ic_geo_cre_crv_arc_ctr_rad(self, fam, name, c, x, n, R, a0, a1):
        self._family(fam)
        c, x, n, R = self.pos(c), self.pos(x), self.pos(n), float(R)
        if abs(x @ n) > 1e-6 or not 0 < float(a1) - float(a0) < 360:
            raise Bad(f"bad arc {name}")
        y = np.cross(n, x)
        t = np.radians(np.linspace(float(a0), float(a1), 721))
        self.curves[name] = ("arc", c + R * (np.cos(t)[:, None] * x + np.sin(t)[:, None] * y))
        return name

    def ic_geo_cre_bsp_crv_n_pnts(self, fam, name, pts, tol="0.0001"):
        from scipy.interpolate import make_interp_spline
        self._family(fam)
        p = np.array([self.pos(x) for x in self.split(pts)])
        s = np.r_[0, np.cumsum(np.linalg.norm(np.diff(p, axis=0), axis=1))]
        if float(tol) <= 0 or (np.diff(s) <= 0).any():
            raise Bad(f"bad curve {name}")
        self.curves[name] = ("spline", make_interp_spline(s, p, k=min(3, len(p) - 1))(np.unique(np.r_[s, np.linspace(0, s[-1], 800)])))
        return name

    def _family(self, f):
        self._geo()
        if f not in self.fams:
            raise Bad(f"family {f} does not exist")

    def ic_save_tetin(self, f, *a):
        self._geo()
        src = Path("geo.tin").read_text(encoding="ascii")
        Path(f).write_text(re.sub(r"define_model \S+ reference_size \S+", f"define_model {self.geo['size']} reference_size {self.geo['ref']}", src), encoding="ascii")

    def ic_set_global(self, group, value, name):
        if (group, name) != ("geo_cad", "toler") or float(value) <= 0:
            raise Bad("ic_set_global")

    def ic_set_meshing_params(self, kind, num, *a):
        d = dict(zip(a[::2], a[1::2]))
        if (kind, num) != ("global", "0") or not set(d) <= {"gref", "gmax", "gfast", "gedgec", "gnat", "gcgap", "gnatref", "gttol", "gtrel"}:
            raise Bad(f"ic_set_meshing_params {kind} {a}")
        self.geo["ref"] = float(d.get("gref", self.geo["ref"]))
        self.geo["size"] = float(d.get("gmax", self.geo["size"]))

    def ic_delete_empty_parts(self):
        pass

    # -------------------------------------------------- 分块
    def ic_hex_new_blocking(self, ents, fam, bbox, trf, version):
        self._family(fam)
        if version != "110":
            raise Bad("version")
        lo, hi = (self.pos(x) for x in self.split(bbox))
        self.blk = {"nodes": {}, "blocks": {}, "free": set(), "edge": {}, "law": {}, "face": {}, "next": 11, "num": 4}
        self._add(fam, [np.array([(lo, hi)[i][0], (lo, hi)[j][1], (lo, hi)[k][2]]) for j in (0, 1) for i in (0, 1) for k in (0, 1)])

    def _b(self):
        if self.blk is None:
            raise Bad("no blocking")
        return self.blk

    def _add(self, fam, vs):
        B, ids = self.blk, []
        for v in vs:
            if isinstance(v, int):
                ids.append(v)
                continue
            tol = 1e-5 * max(float(np.ptp(np.array(list(self.geo["points"].values()) or [[0, 0, 0], [1, 1, 1]]), axis=0).max()), 1e-9)
            same = next((n for n, x in B["nodes"].items() if np.linalg.norm(x - v) < tol), None)      # 真的 ICEM 也会把靠得很近的顶点并成一个
            if same is None:
                same, B["next"] = B["next"], B["next"] + 2
                B["nodes"][same] = v
            ids.append(same)
        if len(set(ids)) != 8:
            raise Bad(f"degenerate block {ids}")
        B["num"] += 3
        B["blocks"][B["num"]] = (fam, ids)

    def ic_hex_select_blocks(self, n, show, how, m, *fams):
        if (n, show, how, m) != ("1", "no_highlight", "all", "m"):
            raise Bad("ic_hex_select_blocks")
        return " ".join(str(k) for k, (f, _) in self._b()["blocks"].items() if f in fams)

    def ic_hex_delete_blocks(self, how, *nums):
        if how != "numbers":
            raise Bad("ic_hex_delete_blocks")
        B = self._b()
        for n in nums:
            del B["blocks"][int(n)]
        use = {i for _, q in B["blocks"].values() for i in q}
        B["nodes"] = {k: v for k, v in B["nodes"].items() if k in use}

    def ic_hex_select_nodes(self, n, how, m, *a):
        if (n, how, m, a[-1]) != ("1", "all", "m", "node_numbers"):
            raise Bad("ic_hex_select_nodes")
        return " ".join(map(str, sorted(self._b()["nodes"])))

    def ic_hex_get_node_location(self, n):
        return " ".join(f"{x:.12g}" for x in self._b()["nodes"][int(n)])

    def ic_hex_create_block(self, fam, *a):
        B = self._b()
        if len(a) != 9 or a[8] != fam or fam not in self.fams:
            raise Bad("ic_hex_create_block PART n1 … n8 PARTS")
        vs = []
        for x in a[:8]:
            p = self.split(x)
            if len(p) == 1 and int(p[0]) not in B["nodes"]:
                raise Bad(f"no vertex {x}")
            vs.append(int(p[0]) if len(p) == 1 else self.pos(x))
        self._add(fam, vs)

    def ic_hex_set_node_location(self, *a):
        d = dict(zip(a[::2], a[1::2]))
        for n in self.split(d["node_numbers"]):
            v = self._b()["nodes"][int(n)]
            self.blk["nodes"][int(n)] = np.array([float(d.get(k, v[i])) for i, k in enumerate("xyz")])

    def ic_hex_set_node_projection(self, n, how):
        if how != "to_none" or int(n) not in self._b()["nodes"]:
            raise Bad("ic_hex_set_node_projection")
        self.blk["free"].add(int(n))

    def _edges(self):
        out = {}
        for num, (_, q) in self.blk["blocks"].items():
            for a in range(8):
                for d in (1, 2, 4):
                    if a & d == 0:
                        out.setdefault((min(q[a], q[a | d]), max(q[a], q[a | d])), []).append((num, d))
        return out

    def _edge(self, a, b):
        a, b = int(a), int(b)
        if (min(a, b), max(a, b)) not in self._cache()["edges"]:
            raise Bad(f"{a} {b} is not an edge")
        return a, b

    def _cache(self):
        k = len(self.blk["blocks"])
        if self.blk.get("cache", (0,))[0] != k:
            E, F = self._edges(), {}
            for num, (_, q) in self.blk["blocks"].items():
                for f in ((0, 2, 4, 6), (1, 3, 5, 7), (0, 1, 2, 3), (4, 5, 6, 7), (0, 1, 4, 5), (2, 3, 6, 7)):
                    F.setdefault(frozenset(q[i] for i in f), []).append(num)
            up = {e: e for e in E}

            def root(e):
                while up[e] != e:
                    e = up[e]
                return e
            for _, (_, q) in self.blk["blocks"].items():
                for d in (1, 2, 4):
                    g = [(min(q[a], q[a | d]), max(q[a], q[a | d])) for a in range(8) if a & d == 0]
                    for e in g[1:]:
                        up[root(e)] = root(g[0])
            self.blk["cache"] = (k, {"edges": E, "faces": F, "group": {e: root(e) for e in E}})
        return self.blk["cache"][1]

    def ic_hex_set_edge_projection(self, a, b, seg, kind, what):
        a, b = self._edge(a, b)
        k = (min(a, b), max(a, b))
        if (seg, kind, what) == ("0", "3", "0"):
            self.blk["edge"][k] = None
        elif (seg, kind) == ("0", "1"):
            if what not in self.curves:
                raise Bad(f"no curve {what}")
            p, x = self.curves[what][1], [self.blk["nodes"][i] for i in k]
            tol = 1e-6 * max(1.0, float(np.abs(p).max()))
            if np.abs(p[0] - x[0]).max() > tol:
                p = p[::-1]
            if np.abs(p[0] - x[0]).max() > tol or np.abs(p[-1] - x[1]).max() > tol:
                raise Bad(f"curve {what} does not run from vertex {k[0]} to {k[1]}")
            self.blk["edge"][k] = p
        else:
            raise Bad("ic_hex_set_edge_projection")

    def _face(self, s):
        q = [int(x) for x in self.split(s)]
        C = self._cache()
        for a, b in ((0, 1), (0, 2), (1, 3), (2, 3)):                 # 次序是 00 01 10 11
            if (min(q[a], q[b]), max(q[a], q[b])) not in C["edges"]:
                raise Bad(f"{q} is not a face given in the order 00 01 10 11")
        if frozenset(q) not in C["faces"]:
            raise Bad(f"{q} is not a face")
        return frozenset(q)

    def ic_hex_unproject_face(self, w, s):
        if w != "node_numbers":
            raise Bad("ic_hex_unproject_face")
        self.blk["face"][self._face(s)] = None

    def ic_hex_project_face(self, w, s, fam):
        k = self._face(s)
        if w != "node_numbers" or fam not in self.fams:
            raise Bad(f"family {fam}")
        if len(self._cache()["faces"][k]) != 1:
            raise Bad("this would make an internal wall")
        self.blk["face"][k] = fam

    def ic_hex_set_mesh(self, a, b, *w):
        a, b = self._edge(a, b)
        if w[-2:] != ("default", "unlocked") or w[0] != "n" or w[10] != "lmax":
            raise Bad(f"ic_hex_set_mesh {w}")
        d = {k: float(v) for k, v in zip(w[:12:2], w[1:12:2])}
        if set(d) != {"n", "h1", "h2", "r1", "r2", "lmax"} or d["n"] < 2 or min(d["r1"], d["r2"]) < 1:
            raise Bad(f"ic_hex_set_mesh {w}")
        g = self._cache()["group"]
        r = g[min(a, b), max(a, b)]
        self.blk.setdefault("count", {})[r] = int(d["n"])
        self.blk["law"][min(a, b), max(a, b)] = (d["h1"], d["r1"], d["h2"], d["r2"]) if a < b else (d["h2"], d["r2"], d["h1"], d["r1"])

    def _marks(self, e):
        """BiGeometric：两头按给定的第一格和变化率变大，中间均匀。"""
        n = self.blk["count"][self._cache()["group"][e]] - 1
        h1, r1, h2, r2 = self.blk["law"][e]
        p = self._path(e)
        L = float(np.linalg.norm(np.diff(p, axis=0), axis=1).sum())
        i = np.arange(n)
        a = h1 * r1 ** np.minimum(i, 400) if h1 else np.full(n, np.inf)
        b = h2 * r2 ** np.minimum(i[::-1], 400) if h2 else np.full(n, np.inf)
        lo, hi = 0.0, 1e3 * L
        for _ in range(200):
            u = (lo + hi) / 2
            lo, hi = (u, hi) if np.minimum(np.minimum(a, b), u).sum() < L else (lo, u)
        s = np.minimum(np.minimum(a, b), hi)
        s = np.r_[0, np.cumsum(s)]
        return s / s[-1]

    def _path(self, e):
        p = self.blk["edge"].get(e)
        return p if p is not None else np.array([self.blk["nodes"][e[0]], self.blk["nodes"][e[1]]])

    def _hexa(self, fams):
        from sim.mesh import blocks
        B, C = self._b(), self._cache()
        for what, need, have in (("vertices still projected", set(B["nodes"]), B["free"]), ("edges never set", set(C["edges"]), set(B["edge"])), ("edges without node numbers", set(C["edges"]), set(B["law"])), ("faces never set", set(C["faces"]), set(B["face"]))):
            if need - have:
                raise Bad(f"{len(need - have)} {what}")
        rim = {k: B["face"][k] for k, v in C["faces"].items() if len(v) == 1}
        if any(v is None for v in rim.values()):
            raise Bad("outer faces without a part")
        used = {f for f, _ in B["blocks"].values()} | set(rim.values())
        if not used <= set(fams):
            raise Bad(f"parts missing in the list: {used - set(fams)}")
        mk = {e: self._marks(e) for e in C["edges"]}

        def side(a, b):
            e = (min(a, b), max(a, b))
            p, w = self._path(e), mk[e]
            s = np.r_[0, np.cumsum(np.linalg.norm(np.diff(p, axis=0), axis=1))]
            x = np.stack([np.interp(w * s[-1], s, p[:, k]) for k in range(3)], 1)
            return (x, w) if a < b else (x[::-1], 1 - w[::-1])
        pts, hexes, quads, tags, at, names = [], [], [], [], 0, sorted(set(rim.values()))
        for fam, q in B["blocks"].values():
            h = [q[i] for i in (0, 2, 6, 4, 1, 3, 7, 5)]              # 换成 0..7 的六面体次序
            ribs = [[side(h[a], h[b]) for a, b in r] for r in blocks.RIB]
            X = blocks.fill([[x for x, _ in r] for r in ribs], [[w for _, w in r] for r in ribs])
            n = X.shape[:3]
            I = at + np.arange(np.prod(n)).reshape(n)
            c = [I[a:n[0] - 1 + a, b:n[1] - 1 + b, d:n[2] - 1 + d].ravel() for d in (0, 1) for a, b in ((0, 0), (1, 0), (1, 1), (0, 1))]
            hexes.append(np.stack(c, 1))
            pts.append(X.reshape(-1, 3))
            at += int(np.prod(n))
            corner = {(0, 0, 0): 0, (1, 0, 0): 1, (1, 1, 0): 2, (0, 1, 0): 3, (0, 0, 1): 4, (1, 0, 1): 5, (1, 1, 1): 6, (0, 1, 1): 7}
            for ax in range(3):
                for s in (0, 1):
                    k = frozenset(h[v] for c_, v in corner.items() if c_[ax] == s)
                    if k in rim:
                        J = np.take(I, -s, axis=ax)
                        f = np.stack([J[:-1, :-1].ravel(), J[1:, :-1].ravel(), J[1:, 1:].ravel(), J[:-1, 1:].ravel()], 1)
                        quads.append(f)
                        tags.append(np.full(len(f), names.index(rim[k])))
        P, H, Q, tag = np.concatenate(pts), np.concatenate(hexes), np.concatenate(quads), np.concatenate(tags)
        size = float(np.ptp(P, axis=0).max())
        _, first, new = np.unique(np.round(P / size + 3.14159265e-9, 8), axis=0, return_index=True, return_inverse=True)      # 加一个零头，整齐的坐标才不会正好卡在进位的边上
        P, H, Q = P[first], new.ravel()[H], new.ravel()[Q]
        q, _ = min((blocks.jac(blocks.fill([[side(h[a], h[b])[0] for a, b in r] for r in blocks.RIB], [[side(h[a], h[b])[1] for a, b in r] for r in blocks.RIB])) for _, v in B["blocks"].values() for h in [[v[i] for i in (0, 2, 6, 4, 1, 3, 7, 5)]]), key=lambda x: x[0])
        if q <= 0:
            raise Bad(f"inverted elements {q}")
        M = faces(P, H, Q, tag, names)
        M["quality"] = q
        return M

    def ic_hex_create_mesh(self, *a):
        i = a.index("proj")
        if a[i:] != ("proj", "2", "dim_to_mesh", "3"):
            raise Bad("ic_hex_create_mesh")
        self.pre = self._hexa(a[:i])

    def ic_hex_ratio_histogram(self, n, fam, *a):
        return f"{self.pre['quality']:.6g} 1\n20 0 1"

    def ic_hex_save_blocking(self, f):
        Path(f).write_bytes(pickle.dumps(self._b()))

    def ic_hex_write_file(self, f, *a):
        i = a.index("proj")
        if a[i:] != ("proj", "2", "dim_to_mesh", "3", "no_boco"):
            raise Bad("ic_hex_write_file")
        Path(f).write_bytes(pickle.dumps(self._hexa(a[:i])))

    # -------------------------------------------------- 非结构化网格
    def ic_uns_is_loaded(self):
        return "1" if self.mesh else "0"

    def ic_unload_mesh(self, n="1"):
        self.mesh = None

    def ic_uns_load(self, f, dim="3", quiet="0", prefix="", check="1"):
        if self.mesh:
            raise Bad("a mesh is loaded already; loading would merge the two")
        self.mesh = pickle.loads(Path(f).read_bytes())

    def _m(self):
        if not self.mesh:
            raise Bad("no mesh")
        return self.mesh

    def ic_save_unstruct(self, f, *a):
        Path(f).write_bytes(pickle.dumps(self._m()))

    def ic_uns_check_duplicate_numbers(self):
        self._m()

    def ic_uns_renumber_all_elements(self, a, b):
        self._m()

    def ic_uns_set_modified(self, a):
        self._m()

    def ic_smooth_elements(self, *a):
        self._m()
        known = {"map": 1, "upto": 1, "iterations": 1, "fix_families": 1, "n_processors": 1, "smooth": 1, "float": 1, "freeze": 1, "laplace": 1, "prism_warp_weight": 1, "metric": 1}
        for k in a[::2]:
            if k not in known:
                raise Bad(f"ic_smooth_elements {k}")

    def _tets(self, tin, layers=None):
        from sim.foam import runtime
        from sim.foam.files import read_mesh, write_dict
        from sim.mesh import cf
        from sim.mesh.snappy import feature_edges, stub
        G = read_tin("work.tin" if layers else tin)
        if layers and read_tin(tin)["ref"] != 1:
            raise Bad("prism heights would be scaled")
        ref = G["ref"]
        for s in [G["size"], *(x[3] for x in G["surfaces"].values()), *(x[1] for x in G["zones"])]:
            if abs(math.log2(s) - round(math.log2(s))) > 1e-9:
                raise Bad(f"octree size {s} is not a power of two of the scale factor")
        self.gmax = G["size"] * ref
        P, T, F, at = [], [], [], 0
        fams, want, of = list(G["surfaces"]), {}, {}                  # 每个面用自己的尺寸，划完再按部件并到一起
        for i, (n, (f, p, t, w)) in enumerate(G["surfaces"].items()):
            P.append(p); T.append(t + at); F.append(np.full(len(t), i))
            at += len(p)
            want[n], of[n] = w * ref, f
        P, T, F = np.concatenate(P), np.concatenate(T), np.concatenate(F)
        size = float(np.ptp(P, axis=0).max())
        _, first, new = np.unique(np.round(P / size + 3.14159265e-9, 8), axis=0, return_index=True, return_inverse=True)      # 加一个零头，整齐的坐标才不会正好卡在进位的边上
        P, T = P[first], new.ravel()[T]
        e = np.sort(np.r_[T[:, :2], T[:, 1:], T[:, [2, 0]]], 1)
        if (np.unique(e, axis=0, return_counts=True)[1] != 2).any():
            raise Bad("the surfaces are not closed")
        if not G["inside"]:
            raise Bad("no material point")
        w = Path("cf").resolve()
        w.mkdir(exist_ok=True)
        cf.write_fms(w / "body.fms", P, T, F, fams, feature_edges(P, T, F))
        for i, n in enumerate(fams):                                  # ICEM 只要三角形不比薄片厚就行；cfMesh 要在薄片里放得下一个完整的格子，否则会把那一片抹掉
            r = want[n] / behind(P, T, F == i)
            want[n] /= 1 if r > 1.1 or r <= 0.5 else 2 if r <= 1 else 4
        d = {"surfaceFile": "body.fms", "maxCellSize": self.gmax, "localRefinement": {f: {"cellSize": 1.01 * v} for f, v in want.items() if v < 0.93 * self.gmax}}      # 正好相等时 cfMesh 会多划细一级
        zones = {}
        for i, (p, s) in enumerate(G["zones"]):
            zones |= cf.box(f"z{i}", p.min(0), p.max(0), 1.01 * s * ref)
        if zones:
            d["objectRefinements"] = zones
        if layers:
            d["boundaryLayers"] = {"patchBoundaryLayers": {s: {"nLayers": n, "thicknessRatio": r, "maxFirstLayerThickness": h, "allowDiscontinuity": 1} for f, n, h, r in layers for s in fams if of[s] == f}, "optimiseLayer": 0, "untangleLayers": 1}
        write_dict(w, "system/meshDict", {k: v for k, v in d.items() if v != {}})
        write_dict(w, "system/controlDict", {"application": "tetMesh", "startFrom": "startTime", "startTime": 0, "stopAt": "endTime", "endTime": 1, "deltaT": 1, "writeControl": "timeStep", "writeInterval": 1, "writeFormat": "binary", "writePrecision": 12})
        for f in ("fvSchemes", "fvSolution"):
            stub(w, f"system/{f}")
        runtime.run(["tetMesh"], w)
        return merge(read_mesh(w / "constant" / "polyMesh"), of)

    def ic_run_tetra(self, tin, out, *a):
        d = dict(zip(a[::2], a[1::2]))
        if set(d) != {"run_cutter", "delete_auto", "run_smoother", "fix_holes", "n_processors", "in_process", "auto_vol", "log"}:
            raise Bad(f"ic_run_tetra {a}")
        self.mesh = self._tets(tin)
        Path(out).write_bytes(pickle.dumps(self.mesh))

    def ic_run_prism(self, tin, src, out, *a):
        d = dict(zip(a[::2], a[1::2]))
        if set(d) != {"layers", "height", "ratio", "family"} or not Path(src).is_file():
            raise Bad(f"ic_run_prism {a}")
        rows = []
        for x in self.split(d["family"]):
            q = self.split(x)
            o = dict(zip(q[1::2], q[2::2]))
            if q[0] not in read_tin(tin)["families"] or not set(o) <= {"height", "ratio"}:
                raise Bad(f"ic_run_prism family {x}")
            rows.append((q[0], int(d["layers"]), float(o.get("height", d["height"])), float(o.get("ratio", d["ratio"]))))
        Path(out).write_bytes(pickle.dumps(self._tets(tin, rows)))

    # -------------------------------------------------- 导出
    def ic_boco_solver(self, name=""):
        if name not in ("", os.environ.get("EMU_SOLVER", "ANSYS Fluent")):
            raise Bad(f"unknown solver {name}")

    def ic_solution_set_solver(self, name, on):
        self.ic_boco_solver(name)

    def ic_boco_set(self, fam, bocos):
        for b in self.split(bocos):
            q = self.split(b)
            if q[0] not in "01" or q[1] not in ("WALL", "VELI", "PRESO", "FLUID"):
                raise Bad(f"ic_boco_set {bocos}")
        self.boco[fam] = bocos

    def ic_boco_save(self, f):
        Path(f).write_text(repr(self.boco))

    def ic_exec(self, tool, *a):
        if not Path(tool + (".exe" if os.name == "nt" else "")).is_file():
            raise Bad(f"can not run {tool}")
        if os.environ.get("EMU_EXPORT") == "fail":
            raise Bad("export failed")
        export(a)


def managed(t):
    """虚拟屏幕上没有窗口管理器，窗口少了“正常显示”的标记，截屏的程序会当它不存在；这里补上。"""
    if os.name == "nt" or sys.platform == "darwin":
        return
    import ctypes
    import ctypes.util
    try:
        X = ctypes.CDLL(ctypes.util.find_library("X11") or "libX11.so.6")
    except OSError:
        return
    X.XOpenDisplay.restype = ctypes.c_void_p
    X.XInternAtom.restype = ctypes.c_ulong
    X.XInternAtom.argtypes = [ctypes.c_void_p, ctypes.c_char_p, ctypes.c_int]
    X.XChangeProperty.argtypes = [ctypes.c_void_p, ctypes.c_ulong, ctypes.c_ulong, ctypes.c_ulong, ctypes.c_int, ctypes.c_int, ctypes.c_void_p, ctypes.c_int]
    X.XFlush.argtypes = X.XCloseDisplay.argtypes = [ctypes.c_void_p]
    d = X.XOpenDisplay(None)
    if d:
        a, v = X.XInternAtom(d, b"WM_STATE", 0), (ctypes.c_long * 2)(1, 0)
        w, root, up, kids, n = t.winfo_id(), ctypes.c_ulong(), ctypes.c_ulong(), ctypes.c_void_p(), ctypes.c_uint()
        X.XQueryTree.argtypes = [ctypes.c_void_p, ctypes.c_ulong] + [ctypes.c_void_p] * 4
        while X.XQueryTree(d, w, ctypes.byref(root), ctypes.byref(up), ctypes.byref(kids), ctypes.byref(n)) and up.value not in (0, root.value):
            w = up.value                                              # 一直找到最外面那个窗口
        X.XChangeProperty(d, w, a, a, 32, 0, v, 2)
        X.XFlush(d)
        X.XCloseDisplay(d)


def behind(P, T, of) -> float:
    """这个面背后的那一片有多厚：从几个三角形的中心往外射线，取中位数；背后是空的就是无穷大。"""
    a, b, c = P[T[:, 0]], P[T[:, 1]], P[T[:, 2]]
    n = np.cross(b - a, c - a)
    own = np.flatnonzero(of)
    own = own[np.argsort(-np.linalg.norm(n[own], axis=1))[:9]]
    out = []
    for i in own:
        d, o = n[i] / np.linalg.norm(n[i]), (a[i] + b[i] + c[i]) / 3
        h = np.cross(d, c - a)
        with np.errstate(all="ignore"):
            f = 1 / np.einsum("ij,ij->i", b - a, h)
            s = o - a
            u, q = f * np.einsum("ij,ij->i", s, h), np.cross(s, b - a)
            v, t = f * (q @ d), f * np.einsum("ij,ij->i", c - a, q)
        t = t[(u >= 0) & (v >= 0) & (u + v <= 1) & (t > 1e-6 * np.ptp(P, axis=0).max())]
        out.append(t.min() if len(t) else math.inf)
    return float(np.median(out))


def faces(P, H, Q, tag, names) -> dict:
    """六面体 -> 按面存的网格。"""
    f = np.concatenate([H[:, q] for q in ((0, 4, 7, 3), (1, 2, 6, 5), (0, 1, 5, 4), (3, 7, 6, 2), (0, 3, 2, 1), (4, 5, 6, 7))])      # 法向朝外
    own = np.tile(np.arange(len(H)), 6)
    key = np.sort(f, 1)
    o = np.lexsort(key.T[::-1])
    k = key[o]
    same = np.r_[(k[1:] == k[:-1]).all(1), False]
    i, j = o[np.flatnonzero(same)], o[np.flatnonzero(same) + 1]
    a, b = np.where(own[i] < own[j], i, j), np.where(own[i] < own[j], j, i)
    single = o[~(same | np.r_[False, same[:-1]])]
    look = {tuple(x): t for x, t in zip(np.sort(Q, 1).tolist(), tag.tolist())}
    t = np.array([look.get(tuple(x), -1) for x in key[single].tolist()])
    if (t < 0).any() or len(look) != len(single):
        raise Bad(f"{(t < 0).sum()} outer faces without a part, {len(look)} against {len(single)}")
    r = np.lexsort((own[single], t))
    single, t = single[r], t[r]
    patches, at = {}, len(a)
    for m, n in enumerate(names):
        patches[n] = {"start": at, "n": int((t == m).sum())}
        at += patches[n]["n"]
    lab = np.r_[f[a], f[single]]
    return {"points": P, "off": np.arange(len(lab) + 1) * 4, "lab": lab.ravel(), "owner": np.r_[own[a], own[single]], "neighbour": own[b], "patches": patches}


def merge(M, of) -> dict:
    """把同一个部件的几块边界并成一块。"""
    ni, n = len(M["neighbour"]), np.diff(M["off"])
    order, patches, at = [np.arange(ni)], {}, ni
    for f in sorted(set(of.values())):
        q = [np.arange(v["start"], v["start"] + v["n"]) for k, v in M["patches"].items() if of.get(k) == f]
        c = sum(map(len, q))
        patches[f] = {"start": at, "n": c}
        order += q
        at += c
    o = np.concatenate(order)
    if len(o) != len(n):
        raise Bad(f"faces without a part: {set(M['patches']) - set(of)}")
    off = np.r_[0, np.cumsum(n[o])]
    lab = M["lab"][np.repeat(M["off"][:-1][o] - off[:-1], n[o]) + np.arange(off[-1])]
    return {**M, "off": off, "lab": lab, "owner": M["owner"][o], "patches": patches}


def export(a):
    d = dict(zip(a[:-1:2], a[1:-1:2]))
    if "-dom" not in d or not set(d) <= {"-dom", "-b"}:
        raise Bad(f"fluent6 {a}")
    msh(Path(a[-1] + ("" if a[-1].endswith(".msh") else ".msh")), pickle.loads(Path(d["-dom"]).read_bytes()), os.environ.get("EMU_FORMAT", "ascii"))


def msh(path, M, form):
    """按 Fluent 的格式写：编号十六进制，面的法向指向 c0，39/45 节里的编号是十进制。"""
    X, off, lab, ni = np.asarray(M["points"], float), M["off"], M["lab"], len(M["neighbour"])
    nb = np.r_[M["neighbour"], np.full(len(M["owner"]) - ni, -1)]
    nc = int(max(M["owner"].max(), nb.max())) + 1
    n = np.diff(off)
    with open(path, "wb") as f:
        w = lambda s: f.write(s.encode())
        w('(0 " Created by the test emulator (not ICEM CFD) ")\n(2 3)\n(0 "Node Section")\n')
        w(f"(10 (0 1 {len(X):x} 0 3))\n")
        wide = {"ascii": 0, "single": 2000, "double": 3000}[form]
        w(f"({wide + 10} (1 1 {len(X):x} 1 3)(" + ("\n" if not wide else ""))
        if wide:
            f.write(X.astype("<f4" if wide == 2000 else "<f8").tobytes())
            w(f")\nEnd of Binary Section   {wide + 10})\n")
        else:
            np.savetxt(f, X, fmt="%.12e")
            w("))\n")
        w(f"(12 (0 1 {nc:x} 0 0))\n(12 (2 1 {nc:x} 1 0)(\n" + "\n".join(" ".join(["4"] * len(r)) for r in np.array_split(np.arange(nc), nc // 9 + 1)) + "\n))\n")
        w(f"(13 (0 1 {len(n):x} 0))\n")
        zones, names, first = [("int_VOLUME", 0, ni, 2)] + [(k, v["start"], v["n"], 3) for k, v in M["patches"].items()], [], 1
        for z, (name, s, c, bc) in enumerate(zones, 9):               # 从 9 开始编号，好让十六进制和十进制不一样
            if not c:
                continue
            kinds = set(n[s:s + c].tolist())
            t = kinds.pop() if len(kinds) == 1 else 0
            w(f'(0 "Faces of zone {name}")\n({(wide or 0) and 2000 + 13 or 13} ({z:x} {first:x} {first + c - 1:x} {bc:x} {t:x})(' + ("" if wide else "\n"))
            rows = []
            for i in range(s, s + c):
                q = lab[off[i]:off[i + 1]][::-1] + 1
                rows.append(([len(q)] if t == 0 else []) + q.tolist() + [M["owner"][i] + 1, nb[i] + 1])
            if wide:
                f.write(np.array([x for r in rows for x in r], "<i4").tobytes())
                w(")\nEnd of Binary Section   2013)\n")
            else:
                w("\n".join(" ".join(f"{x:x}" for x in r) for r in rows) + "\n))\n")
            first += c
            names.append((z, "interior" if bc == 2 else "wall", name))
        w('(0 "Zone Sections")\n(39 (2 fluid VOLUME 1)())\n' + "".join(f"(39 ({z} {t} {k} 1)())\n" for z, t, k in names))


if __name__ == "__main__":
    mode, args = sys.argv[1], sys.argv[2:]
    if mode == "fake":
        print(fake(*args))
        sys.exit()
    if mode == "fluent6":
        export(args)
        sys.exit()
    roots = [k for k in os.environ if re.fullmatch(r"AWP_ROOT\d{3}", k) and Path(os.environ[k], "icemcfd").is_dir()]
    if not roots or not any(k.startswith("ICEMCFD_ROOT") for k in os.environ):
        sys.exit()                                                    # 真的启动程序缺了这两个环境变量也是不声不响地退出
    window = args[:1] != ["-batch"]
    if args[0 if window else 1:-1] != ["-script"] or " " in args[-1]:
        sys.exit("usage: icemcfd [-batch] -script file")
    if window and os.environ.get("EMU_NOWIN"):                        # 装作打不开窗口
        sys.exit("cannot open display")
    if os.environ.get("EMU_LICENSE") == "fail":
        print("ANSYS LICENSE MANAGER ERROR: Failover feature 'ANSYS ICEM CFD' is not available. Could not check out a license.")
        sys.exit(1)
    if w := os.environ.get("EMU_WAIT"):                               # 装作启动得很慢
        import time
        time.sleep(float(w))
    text = Path(args[-1]).read_text(encoding="utf-8")
    old_tcl(text)
    if k := os.environ.get("EMU_CLOSE"):                              # 装作用户在某一步关掉了窗口
        text = text.replace(f'sim_step {k}\n', "exit\n")
    if window and (k := os.environ.get("EMU_BAD")):                   # 装作开着窗口时有一步做不成，在后台没有问题
        text = text.replace(f'sim_step {k}\n', f'proc sim_{k} {{}} {{error "the window cannot do this"}}\nsim_step {k}\n')
    Icem(os.environ[roots[0]], window).t.eval(text)
