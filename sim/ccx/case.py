"""把结构设置写成 CalculiX 输入文件（.inp）。全部用国际单位：米、牛、帕、千克、秒、开尔文。"""
from __future__ import annotations

import math
from pathlib import Path

import numpy as np

from .. import config, spec as S
from ..config import SimError, memory

# Gmsh 单元 -> (CalculiX 类型, 节点重排)
SOLID3 = {4: ("C3D4", [0, 1, 2, 3]), 5: ("C3D8I", list(range(8))), 6: ("C3D6", list(range(6))), 11: ("C3D10", [0, 1, 2, 3, 4, 5, 6, 7, 9, 8]),
          17: ("C3D20R", [0, 1, 2, 3, 4, 5, 6, 7, 8, 11, 13, 9, 16, 18, 19, 17, 10, 12, 14, 15]), 12: ("C3D20R", [0, 1, 2, 3, 4, 5, 6, 7, 8, 11, 13, 9, 16, 18, 19, 17, 10, 12, 14, 15]),
          18: ("C3D15", [0, 1, 2, 3, 4, 5, 6, 9, 7, 12, 14, 13, 8, 10, 11]), 13: ("C3D15", [0, 1, 2, 3, 4, 5, 6, 9, 7, 12, 14, 13, 8, 10, 11])}
SOLID2 = {2: ("3", [0, 1, 2]), 3: ("4", [0, 1, 2, 3]), 9: ("6", list(range(6))), 10: ("8R", list(range(8))), 16: ("8R", list(range(8)))}
# 面（按 CalculiX 的面号，角点）
FACES = {4: [(0, 1, 2), (0, 3, 1), (1, 3, 2), (2, 3, 0)], 8: [(0, 1, 2, 3), (4, 7, 6, 5), (0, 4, 5, 1), (1, 5, 6, 2), (2, 6, 7, 3), (3, 7, 4, 0)], 6: [(0, 1, 2), (3, 4, 5), (0, 1, 4, 3), (1, 2, 5, 4), (2, 0, 3, 5)]}
EDGES = {3: [(0, 1), (1, 2), (2, 0)], 4: [(0, 1), (1, 2), (2, 3), (3, 0)]}
CORNERS = {4: 4, 5: 8, 6: 6, 11: 4, 17: 8, 12: 8, 18: 6, 13: 6, 2: 3, 3: 4, 9: 3, 10: 4, 16: 4}
FCORNER = {1: 2, 8: 2, 2: 3, 9: 3, 3: 4, 10: 4, 16: 4}
FKEEP = {10: 8}
FLIP = {3: [0, 2, 1], 4: [0, 3, 2, 1], 6: [0, 2, 1, 5, 4, 3], 8: [0, 3, 2, 1, 7, 6, 5, 4]}      # 反转平面单元的方向


class Mesh:
    """固体网格：节点（米）、各部件的单元、边界面。"""

    def __init__(self, case: Path, info: dict):
        d = config.npz(case / "网格" / "solid.npz")
        self.info, self.dim = info, info["dim"]
        P = d["points"] * info["scale"]
        self.cells, used = [], np.zeros(len(P), bool)
        order = [b["name"] for b in info["bodies"] if b["kind"] == "solid"]
        names = order
        tab = SOLID3 if self.dim == "3d" else SOLID2
        for k in d.files:
            if not k.startswith("cell_"):
                continue
            _, bi, ty = k.split("_")
            ty = int(ty)
            c = d[k][:, tab[ty][1]]
            used[c] = True
            self.cells.append({"body": names[int(bi)], "type": ty, "name": tab[ty][0], "nodes": c})
        new = np.cumsum(used) - 1
        self.old = np.flatnonzero(used)
        self.points = P[used]
        if self.dim != "3d":
            self.points[:, 2] = 0.0
        self.swap = self.dim == "axi"
        n = 1
        for c in self.cells:
            c["nodes"] = q = new[c["nodes"]]
            if self.dim != "3d":                                      # 平面单元要逆时针（按写进 CalculiX 的坐标）
                X = self.points[q[:, :CORNERS[c["type"]]]][:, :, [1, 0] if self.swap else [0, 1]]
                Y = np.roll(X, -1, 1)
                bad = (X[..., 0] * Y[..., 1] - X[..., 1] * Y[..., 0]).sum(1) < 0
                q[bad] = q[bad][:, FLIP[q.shape[1]]]
            c["first"] = n
            n += len(c["nodes"])
        self.count = n - 1
        by = {f["id"]: f["name"] for f in info["faces"]} if self.dim == "3d" else {i: e["name"] for i, e in enumerate(info["edges"])}
        self.faces = {}
        for k in d.files:
            if k.startswith("face_"):
                ty = int(k[5:])
                f, tag = d[k][:, :FKEEP.get(ty, 99)], d[f"ftag_{ty}"]
                for t in np.unique(tag):
                    q = f[tag == t]
                    if used[q].all():
                        self.faces.setdefault(by[int(t)], []).append((ty, new[q]))

    def nodes(self, name):
        if name not in self.faces:
            raise SimError(f"固体网格里没有面 {name}。现有：{'、'.join(self.faces)}")
        return np.unique(np.concatenate([q.ravel() for _, q in self.faces[name]]))

    def element_faces(self, name):
        """这个面由哪些单元的哪一面组成：[(单元号, 面号)]。"""
        look = {}
        for ty, q in self.faces[name]:
            for r in np.sort(q[:, :FCORNER[ty]], 1):
                look[tuple(r)] = True
        out = []
        for c in self.cells:
            nc = CORNERS[c["type"]]
            tab = FACES[nc] if self.dim == "3d" else EDGES[nc]
            on = np.zeros(len(self.points), bool)
            on[self.nodes(name)] = True
            for i, f in enumerate(tab):
                q = c["nodes"][:, list(f)]
                w = np.flatnonzero(on[q].all(1))
                for j, r in zip(w, np.sort(q[w], 1)):
                    if tuple(r) in look:
                        out.append((c["first"] + j, i + 1))
        return out

    def lumped(self, name, axi=False):
        """面上每个节点分到的面积矢量权重（形函数积分）。返回 (节点, 面积, 面积矢量)。"""
        w, v = np.zeros(len(self.points)), np.zeros((len(self.points), 3))
        for ty, q in self.faces[name]:
            X = self.points[q]
            for xi, wt in gauss(ty):
                N, dN = shape(ty, xi)
                x = np.einsum("n,enk->ek", N, X)
                t = np.einsum("an,enk->eak", dN, X)
                a = np.cross(t[:, 0], t[:, 1]) if len(dN) == 2 else np.cross(t[:, 0], np.array([0.0, 0, 1.0]))
                if axi:
                    a = a * (2 * math.pi * x[:, 1])[:, None]
                m = np.linalg.norm(a, axis=1)
                for i in range(q.shape[1]):
                    np.add.at(w, q[:, i], N[i] * m * wt)
                    np.add.at(v, q[:, i], N[i] * a * wt)
        n = self.nodes(name)
        return n, w[n], v[n]

    def normal(self, name):
        """平面的单位法向；曲面返回 None。"""
        _, w, v = self.lumped(name)
        s = v.sum(0)
        return s / np.linalg.norm(s) if np.linalg.norm(s) > 0.9999 * w.sum() else None


def gauss(ty):
    if ty in (2, 9):
        a, b = 0.445948490915965, 0.091576213509771
        wa, wb = 0.111690794839005, 0.054975871827661
        return [((a, a), wa), ((1 - 2 * a, a), wa), ((a, 1 - 2 * a), wa), ((b, b), wb), ((1 - 2 * b, b), wb), ((b, 1 - 2 * b), wb)]
    g = [(-math.sqrt(0.6), 5 / 9), (0.0, 8 / 9), (math.sqrt(0.6), 5 / 9)]
    if ty in (1, 8):
        return [((x,), w) for x, w in g]
    return [((x, y), wx * wy) for x, wx in g for y, wy in g]


def shape(ty, xi):
    if ty == 1:
        r = xi[0]
        return np.array([(1 - r) / 2, (1 + r) / 2]), np.array([[-0.5, 0.5]])
    if ty == 8:
        r = xi[0]
        return np.array([r * (r - 1) / 2, r * (r + 1) / 2, 1 - r * r]), np.array([[r - 0.5, r + 0.5, -2 * r]])
    r, s = xi
    if ty == 2:
        return np.array([1 - r - s, r, s]), np.array([[-1, 1, 0], [-1, 0, 1]], float)
    if ty == 9:
        t = 1 - r - s
        return np.array([t * (2 * t - 1), r * (2 * r - 1), s * (2 * s - 1), 4 * r * t, 4 * r * s, 4 * s * t]), np.array([[1 - 4 * t, 4 * r - 1, 0, 4 * (t - r), 4 * s, -4 * s], [1 - 4 * t, 0, 4 * s - 1, -4 * r, 4 * r, 4 * (t - s)]])
    if ty == 3:
        return np.array([(1 - r) * (1 - s), (1 + r) * (1 - s), (1 + r) * (1 + s), (1 - r) * (1 + s)]) / 4, np.array([[-(1 - s), 1 - s, 1 + s, -(1 + s)], [-(1 - r), -(1 + r), 1 + r, 1 - r]]) / 4
    c = [(-1, -1), (1, -1), (1, 1), (-1, 1)]
    N = [(1 + r * a) * (1 + s * b) * (r * a + s * b - 1) / 4 for a, b in c] + [(1 - r * r) * (1 - s) / 2, (1 + r) * (1 - s * s) / 2, (1 - r * r) * (1 + s) / 2, (1 - r) * (1 - s * s) / 2]
    dr = [a * (1 + s * b) * (2 * r * a + s * b) / 4 for a, b in c] + [-r * (1 - s), (1 - s * s) / 2, -r * (1 + s), -(1 - s * s) / 2]
    ds = [b * (1 + r * a) * (r * a + 2 * s * b) / 4 for a, b in c] + [-(1 - r * r) / 2, -s * (1 + r), (1 - r * r) / 2, -s * (1 - r)]
    return np.array(N), np.array([dr, ds])


def ax(v, swap):
    """轴对称时把 X、Y 互换（CalculiX 规定半径是 X、对称轴是 Y）。"""
    return (v[1], v[0], *v[2:]) if swap else tuple(v)


def ids(a, n=12):
    a = [str(int(x)) for x in a]
    return "\n".join(", ".join(a[i:i + n]) + "," for i in range(0, len(a), n))


def element_type(c, spec, dim):
    if dim == "3d":
        return c["name"]
    if dim != "axi" and spec["structure"]["plane"] == "stress":       # 平面应力的 8R 单元在大变形动力分析里不稳定，用完全积分的
        return "CPS" + c["name"].replace("8R", "8")
    return ("CAX" if dim == "axi" else "CPE") + c["name"]


def thickness(info, spec):
    """二维的厚度（米）：默认 1 米，结果按每米厚度。"""
    t = spec["structure"].get("thickness")
    return float(t) * info["scale"] if t else 1.0


def materials(m: Mesh, spec):
    out = []
    for n in dict.fromkeys(c["body"] for c in m.cells):
        q = spec["_mat"][n]
        out.append(f"*MATERIAL, NAME=M_{n}")
        hy = q.get("hyperelastic")
        if hy:
            c10 = S.num(hy.get("C10"), "hyperelastic.C10")
            out.append(f"*HYPERELASTIC, {'MOONEY-RIVLIN' if hy.get('C01') else 'NEO HOOKE'}\n{c10:.8g}, " + (f"{S.num(hy['C01'], 'C01'):.8g}, " if hy.get("C01") else "") + f"{S.num(hy.get('D1', 0.0), 'hyperelastic.D1'):.8g}")
        else:
            out.append(f"*ELASTIC\n{q['E']:.8g}, {q['nu']:.6g}")
        if q.get("plastic"):
            pl = [[S.num(a, "plastic"), S.num(b, "plastic")] for a, b in q["plastic"]]
            if pl[0][1] != 0:
                raise SimError(f"{n} 的 plastic 第一行塑性应变要是 0，写成 [[屈服应力, 0], [应力, 塑性应变], ...]")
            out.append("*PLASTIC\n" + "\n".join(f"{a:.8g}, {b:.8g}" for a, b in pl))
        out.append(f"*DENSITY\n{q['rho'] or 1.0:.8g}")
        if q.get("alpha"):
            out.append(f"*EXPANSION, ZERO={spec['structure']['reference_temperature']:.6g}\n{q['alpha']:.8g}")
    return out


def static_only(spec):
    return spec["structure"]["analysis"] == "static"


def write(case: Path, info: dict, spec: dict, out: Path, forces=None, temperature=None, mesh=None) -> dict:
    """写 .inp。forces：{节点下标: (fx, fy, fz)} 额外的节点力（流固耦合用）；temperature：各节点温度。返回计划。"""
    m = mesh or Mesh(case, info)
    t, an = spec["structure"], spec["structure"]["analysis"]
    dim = info["dim"]
    axi = dim == "axi"
    L = [f"** {spec.get('title') or ''} 由 Agentic Simulation Platform 生成", "*NODE, NSET=NALL"]
    L.append("\n".join(f"{i + 1}, {p[0]:.12g}, {p[1]:.12g}, {p[2]:.12g}" for i, p in enumerate(m.points[:, [1, 0, 2]] if axi else m.points)))
    D = {"x": 2, "y": 1, "z": 3} if axi else {"x": 1, "y": 2, "z": 3}
    for c in m.cells:
        L.append(f"*ELEMENT, TYPE={element_type(c, spec, dim)}, ELSET=E_{c['body']}")
        q = c["nodes"] + 1
        if q.shape[1] > 15:
            L.append("\n".join(f"{c['first'] + i}, " + ", ".join(map(str, r[:15])) + ",\n" + ", ".join(map(str, r[15:])) for i, r in enumerate(q.tolist())))
        else:
            L.append("\n".join(f"{c['first'] + i}, " + ", ".join(map(str, r)) for i, r in enumerate(q.tolist())))
    names = list(dict.fromkeys(c["body"] for c in m.cells))
    L.append("*ELSET, ELSET=EALL\n" + "\n".join(f"E_{n}," for n in names))
    bc = {n: b for n, b in spec["boundaries"].items() if n in m.faces}
    for n in bc:
        L.append(f"*NSET, NSET=N_{n}\n{ids(m.nodes(n) + 1)}")
    L += materials(m, spec)
    for n in names:
        L.append(f"*SOLID SECTION, ELSET=E_{n}, MATERIAL=M_{n}" + (f"\n{thickness(info, spec):.8g}" if dim == "2d" else ""))
    # 弹性支承：节点对地弹簧，按面积分配
    k0 = m.count + 1
    for n, b in bc.items():
        if b["type"] == "spring":
            nd, w, _ = m.lumped(n, axi)
            for d in range(3 if dim == "3d" else 2):
                for i, a in zip(nd, w / w.sum()):
                    if a > 1e-9:
                        L.append(f"*ELEMENT, TYPE=SPRING1, ELSET=SP{k0}\n{k0}, {i + 1}\n*SPRING, ELSET=SP{k0}\n{d + 1}\n{S.at(b['stiffness']) * a:.8g}")
                        k0 += 1
    # 约束
    fixed, moved = [], []
    for n, b in bc.items():
        if b["type"] == "fixed":
            for d in b["dirs"]:
                if dim == "3d" or d != "z":
                    fixed.append(f"N_{n}, {D[d]}, {D[d]}")
        elif b["type"] == "symmetry":
            v = m.normal(n)
            if v is None:
                raise SimError(f"边界 {n} 是曲面，不能作对称约束")
            k = int(np.argmax(np.abs(v)))
            if abs(v[k]) < 0.99999:
                e1 = np.cross(v, [0, 0, 1.0] if abs(v[2]) < 0.9 else [1.0, 0, 0])
                L.append(f"*TRANSFORM, NSET=N_{n}, TYPE=R\n" + ", ".join(f"{x:.8g}" for x in (*ax(v, axi), *ax(e1, axi))))
                fixed.append(f"N_{n}, 1, 1")
            else:
                fixed.append(f"N_{n}, {D['xyz'[k]]}, {D['xyz'[k]]}")
        elif b["type"] == "displacement":
            for d, x in b["values"].items():
                (moved if x else fixed).append((n, D[d], x * info["scale"], b.get("table")) if x else f"N_{n}, {D[d]}, {D[d]}")
    if fixed:
        L.append("*BOUNDARY\n" + "\n".join(fixed))
    Tr = t["reference_temperature"]
    hot = temperature is not None or "temperature" in t
    if hot:
        L.append(f"*INITIAL CONDITIONS, TYPE=TEMPERATURE\nNALL, {Tr:.8g}")
    amp = {}
    for n, b in bc.items():
        if b.get("table"):
            amp[n] = f"A_{n}"
            tb = b["table"] if b["table"][0][0] <= 0 else [[0.0, 0.0], *b["table"]]
            L.append(f"*AMPLITUDE, NAME=A_{n}\n" + "\n".join(f"{x:.8g}, {y:.8g}" for x, y in tb))
    big = any(spec["_mat"][n].get("plastic") or spec["_mat"][n].get("hyperelastic") for n in names)
    nl = bool(t.get("nonlinear")) or big
    dof = len(m.points) * (3 if dim == "3d" else 2)
    need = 5.5 * (dof / 3.6e5) ** (4 / 3)                             # 直接法大约要的内存（GB），按实测标定
    sol = ", SOLVER=ITERATIVE CHOLESKY" if need > 0.4 * memory() and an == "static" else ""
    if need > 0.85 * memory() and an != "static":
        raise SimError(f"这个模型有 {dof} 个自由度，{an} 分析大约要 {need:.0f} GB 内存，这台电脑只有 {memory():.0f} GB。请把 mesh.quality 调低一档")
    steps = int(t.get("steps") or 1)
    # 载荷
    P = []
    dl = []
    for n, b in bc.items():
        a = f", AMPLITUDE={amp[n]}" if n in amp else ""
        if b["type"] == "pressure":
            P.append(f"*DLOAD{a}\n" + "\n".join(f"{e}, P{f}, {b['value']:.8g}" for e, f in m.element_faces(n)))
        elif b["type"] in ("force", "traction"):
            nd, w, _ = m.lumped(n, axi)
            if dim == "2d":
                w = w * thickness(info, spec)
            w = w / w.sum() if b["type"] == "force" else w
            v = np.array(ax(b["value"], axi))
            P.append(f"*CLOAD{a}\n" + "\n".join(f"{i + 1}, {k + 1}, {x * v[k]:.10g}" for i, x in zip(nd, w) for k in range(3 if dim == "3d" else 2) if v[k] and x))
    if forces is not None and len(forces):
        P.append("*CLOAD\n" + "\n".join(f"{i + 1}, {k + 1}, {f[k]:.10g}" for i, f in forces.items() for k in range(3 if dim == "3d" else 2) if f[k]))
    g = spec.get("gravity")
    if g:
        q = np.linalg.norm(g)
        dl.append(f"EALL, GRAV, {q:.8g}, " + ", ".join(f"{x / q:.8g}" for x in ax(g, axi)))
    for n in names:
        b = spec["bodies"].get(n) or {}
        if b.get("acceleration"):
            v = -np.array(S.vec(b["acceleration"], f"bodies.{n}.acceleration"))
            q = np.linalg.norm(v)
            dl.append(f"E_{n}, GRAV, {q:.8g}, " + ", ".join(f"{x / q:.8g}" for x in ax(v, axi)))
        if b.get("rotate"):
            r = b["rotate"]
            w = S.num(r.get("rpm"), f"bodies.{n}.rotate.rpm") * 2 * math.pi / 60
            c, a = np.array(S.vec(r.get("center", [0, 0, 0]), "rotate.center")) * info["scale"], np.array(S.vec(r.get("axis", [1, 0, 0] if axi else [0, 0, 1]), "rotate.axis"))
            a = a / np.linalg.norm(a)
            dl.append(f"E_{n}, CENTRIF, {w * w:.10g}, " + ", ".join(f"{x:.8g}" for x in (*ax(c, axi), *ax(a, axi))))
    if dl:
        P.append("*DLOAD\n" + "\n".join(dl))
    for n, d, x, tb in moved:
        P.append(f"*BOUNDARY{f', AMPLITUDE={amp[n]}' if n in amp else ''}\nN_{n}, {d}, {d}, {x:.10g}")
    if hot:
        if temperature is not None:
            P.append("*TEMPERATURE\n" + "\n".join(f"{i + 1}, {x:.8g}" for i, x in enumerate(temperature)))
        else:
            P.append(f"*TEMPERATURE\nNALL, {t['temperature']:.8g}")
    two = ", OUTPUT=2D" if dim != "3d" else ""
    epl = big and any(spec["_mat"][n].get("plastic") for n in names)

    def output(fr="", stress=True):
        o = [f"*NODE FILE{two}{fr}\nU" + (", NT" if hot else "") + ("" if an in ("modal", "buckling", "harmonic") else ", RF")]
        if stress:
            o.append(f"*EL FILE{two}{fr}\nS, E" + (", PEEQ" if epl else "") + (", ERR" if an == "static" and dim == "3d" else ""))
        for n, b in bc.items():
            if b["type"] in ("fixed", "displacement", "symmetry") and an in ("static", "transient"):
                o.append(f"*NODE PRINT, NSET=N_{n}, TOTALS=ONLY{fr}\nRF")
        return o
    ge = ", NLGEOM" if nl else ""
    plan = {"analysis": an, "nonlinear": nl, "dof": dof, "nodes": len(m.points), "elements": m.count, "thickness": thickness(info, spec) if dim == "2d" else None, "sets": [n for n in bc]}
    plan["_head"], plan["_loads"] = "\n".join(L) + "\n", "\n".join(P)     # 流固耦合自己拼分析步，用这两段
    if out is None:
        return plan
    if an == "static":
        inc = nl or steps > 1
        L.append(f"*STEP{ge}{', INC=2000' if inc else ''}")
        L.append(f"*STATIC{sol}" + (", DIRECT" if steps > 1 and not nl else "") + (f"\n{1 / steps if steps > 1 else 0.2 if nl else 1:.8g}, 1.0" + (f", 1e-8, {1 / steps if steps > 1 else 0.5:.8g}" if nl else "") if inc else ""))
        L += P + output() + ["*END STEP"]
    elif an == "modal":
        pre = [p for p in P]
        if pre and t.get("prestress", True) and any(b["type"] in ("pressure", "force", "traction") for b in bc.values()) | bool(dl) | hot:
            L += ["*STEP, NLGEOM", "*STATIC", *pre, "*END STEP", "*STEP, PERTURBATION"]
            plan["prestress"] = True
        else:
            L.append("*STEP")
        L += [f"*FREQUENCY\n{t['modes']}", *output(), "*END STEP"]
    elif an == "buckling":
        L += ["*STEP", f"*BUCKLE\n{t['modes'] if t['modes'] != 10 else 4}", *P, *output(), "*END STEP"]
    elif an == "harmonic":
        f = t.get("frequency")
        if not isinstance(f, (list, tuple)) or len(f) < 2:
            raise SimError("谐响应要写 structure.frequency: [起始 Hz, 终止 Hz]，可以再加第三个数：点数")
        f0, f1 = S.num(f[0], "frequency"), S.num(f[1], "frequency")
        if not 0 <= f0 < f1:
            raise SimError("structure.frequency 要写成 [起始 Hz, 终止 Hz]，终止大于起始")
        z, head = float(t.get("damping", 0.02)), "\n".join(L)
        # 分两次算：先求模态存进 .eig，知道频段里有几阶以后，再在它们附近布置频率点（求解器在相邻两阶之间各放 n 个点，靠近共振处密）
        plan.update(frequency=[f0, f1], points=int(f[2]) if len(f) > 2 else 60, damping=z,
                    _modal=lambda k: f"{head}\n*STEP\n*FREQUENCY, STORAGE=YES\n{k}\n*NODE FILE{two}\nU\n*END STEP\n",
                    _sweep=lambda k, n: "\n".join([head, "*STEP", f"*STEADY STATE DYNAMICS\n{f0:.8g}, {f1:.8g}, {n}, 3.0", f"*MODAL DAMPING\n1, {k}, {z:.6g}", *P, f"*NODE FILE{two}\nU", f"*EL FILE{two}\nS", *([str(spec["overrides"]["ccx"]).strip()] if spec["overrides"].get("ccx") else []), "*END STEP"]) + "\n")
        L += ["*STEP", f"*FREQUENCY, STORAGE=YES\n{t['modes']}", f"*NODE FILE{two}\nU", "*END STEP"]
    else:                                                             # 瞬态动力
        end = S.num(t.get("end", spec["time"].get("end")), "structure.end") if t.get("end") or spec["time"].get("end") else S._err("瞬态动力分析需要 time.end")
        dt = S.num(t.get("dt") or spec["time"].get("dt") or end / 200, "structure.dt")
        fr = max(1, round(end / dt / (spec["time"].get("save") or 40)))
        dm = t.get("damping")
        if isinstance(dm, dict):                                      # 瑞利阻尼 C = αM + βK
            i = next(i for i, x in enumerate(L) if x.startswith("*DENSITY"))
            L.insert(i + 1, f"*DAMPING, ALPHA={float(dm.get('alpha', 0)):.6g}, BETA={float(dm.get('beta', 0)):.6g}")
        L += [f"*STEP{ge}, INC={int(end / dt) + 1000}", f"*DYNAMIC, DIRECT, ALPHA={float(t.get('alpha', -0.05)):.4g}\n{dt:.8g}, {end:.8g}", *P, *output(f", FREQUENCY={fr}"), "*END STEP"]
        plan.update(dt=dt, end=end, every=fr)
    ov = spec["overrides"].get("ccx")
    txt = "\n".join(L) + "\n"
    if ov and an != "harmonic":                                       # 追加到最后一个 *END STEP 之前
        i = txt.rindex("*END STEP")
        txt = txt[:i] + str(ov).strip() + "\n" + txt[i:]
    out.parent.mkdir(parents=True, exist_ok=True)
    with open(out, "w", encoding="utf-8", newline="\n") as f:
        f.write(txt)
    return plan
