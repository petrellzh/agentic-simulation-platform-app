"""扫掠六面体：等截面的直柱体（通道、板、翅片、拉伸体），截面划四边形和边界层，再沿轴向拉伸成六面体。

Gmsh 进程里运行 prepare：认出拉伸方向，把一端的截面转到 XY 平面，交给平面网格的代码。
主进程里运行 extrude：把平面网格一层层叠起来，转回原来的位置。
"""
from __future__ import annotations

import math

import numpy as np


def find_axis(gmsh, vol, info, fmap, want=None, open_=()):
    """返回 (轴向单位矢量, 底面列表, 顶面列表, 侧面列表, 长度)；不是等截面直柱体就返回原因（文字）。"""
    M, occ = gmsh.model, gmsh.model.occ
    faces = [t for _, t in M.getBoundary([(3, vol)], oriented=False, combined=False)]
    N, flat, area, com = {}, {}, {}, {}
    for t in faces:
        a, b = (np.array(v) for v in M.getParametrizationBounds(2, t))
        g = [0.13, 0.5, 0.87]
        uv = [q for i in g for j in g for q in (a[0] + i * (b[0] - a[0]), a[1] + j * (b[1] - a[1]))]
        N[t] = np.array(M.getNormal(t, uv)).reshape(-1, 3)
        flat[t] = np.abs(N[t] - N[t][0]).max() < 1e-6
        area[t], com[t] = occ.getMass(2, t), np.array(occ.getCenterOfMass(2, t))
    names = {t: info["faces"][k]["name"] for t, k in fmap.items()}
    tried, good = [], []
    for t in faces:
        if flat[t] and not any(abs(N[t][0] @ a) > 1 - 1e-6 for a in tried):
            tried.append(N[t][0] / np.linalg.norm(N[t][0]))
    for a in tried:
        cap = [t for t in faces if flat[t] and abs(N[t][0] @ a) > 1 - 1e-6]
        s = {t: com[t] @ a for t in cap}
        lo, hi = min(s.values()), max(s.values())
        A, B = [t for t in cap if s[t] - lo < 1e-5 * (hi - lo)], [t for t in cap if hi - s[t] < 1e-5 * (hi - lo)]
        side = [t for t in faces if t not in cap]
        if hi - lo <= 0 or len(A) + len(B) != len(cap) or any(np.abs(N[t] @ a).max() > 1e-4 for t in side):
            continue
        if abs(sum(area[t] for t in A) / sum(area[t] for t in B) - 1) > 1e-4 or min(len(A), len(B)) > 1:
            continue
        if want is not None and abs(a @ want) < 1 - 1e-6:
            continue
        through = sum(names.get(t) in open_ for t in cap)
        good.append((through, (hi - lo) / math.sqrt(sum(area[t] for t in A)), -int(np.abs(a).argmax()), a, A, B, side, hi - lo))
    if not good:
        return "它不是等截面的直柱体（要有一对平行、同样大小的平面，其余的面都和它们垂直）"
    _, _, _, a, A, B, side, L = max(good, key=lambda q: q[:3])
    return (-a, B, A, side, L) if len(B) > len(A) or len(A) == len(B) and a[np.abs(a).argmax()] < 0 else (a, A, B, side, L)


def frame(a):
    """右手系 (e1, e2, a)，坐标轴方向时就是坐标轮换。"""
    a = np.where(np.abs(a) < 1e-9, 0.0, a)
    k = int(np.abs(a).argmax())
    e1 = np.eye(3)[(k + 1) % 3 if a[k] > 0 else (k + 2) % 3]
    e1 = e1 - (e1 @ a) * a
    e1 /= np.linalg.norm(e1)
    return np.array([e1, np.cross(a, e1), a])


def levels(L, size, first, last, ratio, div=None):
    """轴向的分层位置。两端是壁面时按第一层厚度加密。"""
    def grow(first, room):
        """从壁面往里长，直到达到 size。"""
        z, h = [0.0], first
        while h < size and z[-1] + h < room:
            z.append(z[-1] + h)
            h *= ratio
        return z
    a = grow(first, L * (0.45 if last else 0.9)) if first else [0.0]
    b = grow(last, L * (0.45 if first else 0.9)) if last else [0.0]
    mid = L - a[-1] - b[-1]
    n = max(1, round(mid / size)) if not div else max(1, int(div) - (len(a) - 1) - (len(b) - 1))
    return np.r_[a[:-1], np.linspace(a[-1], L - b[-1], n + 1), L - np.array(b[:-1])[::-1]] if len(b) > 1 else np.r_[a[:-1], np.linspace(a[-1], L, n + 1)]


def prepare(gmsh, job, info, fmap, ents, body, fail):
    """在 Gmsh 里把立体换成一端的截面。返回 (截面, {面: 名}, 边 -> 侧面编号, 说明)。"""
    M, occ = gmsh.model, gmsh.model.occ
    if len(ents) != 1:
        raise fail("扫掠网格只能用在一整块的部件上")
    want = job["sweep"].get("axis")
    r = find_axis(gmsh, ents[0], info, fmap, None if want is None else np.array(want, float) / np.linalg.norm(want), job["sweep"].get("open") or ())
    if isinstance(r, str):
        raise fail(f"部件 {body[ents[0]]} 不能用扫掠网格：{r}。换成 mesher: cartesian 或 snappy")
    a, A, B, side, L = r
    R = frame(a)
    o = a * (np.array(occ.getCenterOfMass(2, A[0])) @ a)
    edge = {}
    for t in A:
        for _, c in M.getBoundary([(2, t)], oriented=False, combined=False):
            up = [f for f in M.getAdjacencies(1, c)[0] if f in side]
            if up:
                edge[c] = fmap[up[0]]
    w = math.acos(np.clip((np.trace(R) - 1) / 2, -1, 1))
    if w > 1e-9:
        v = np.array([R[2, 1] - R[1, 2], R[0, 2] - R[2, 0], R[1, 0] - R[0, 1]])
        if w > math.pi - 1e-6:                                        # 转 180°：轴是特征值为 1 的方向
            v = np.linalg.eigh((R + R.T) / 2)[1][:, -1]
        occ.rotate([(3, ents[0])], 0, 0, 0, *v, w)
    occ.translate([(3, ents[0])], *(-R @ o))
    occ.synchronize()
    every = [t for _, t in M.getBoundary([(3, ents[0])], oriented=False, combined=False)]
    occ.remove([(3, ents[0])])
    occ.remove([(2, t) for t in every if t not in A], recursive=True)
    occ.synchronize()
    for r in job.get("refine", []):                                   # 加密区跟着转，按包围盒算
        if r.get("cylinder"):
            p1, p2, rad = r.pop("cylinder")
            r["box"] = [(np.minimum(p1, p2) - rad).tolist(), (np.maximum(p1, p2) + rad).tolist()]
        if r.get("box"):
            q = np.array([[x, y, z] for x in (r["box"][0][0], r["box"][1][0]) for y in (r["box"][0][1], r["box"][1][1]) for z in (r["box"][0][2], r["box"][1][2])], float)
            q = (q - o) @ R.T
            r["box"] = [q.min(0)[:2].tolist(), q.max(0)[:2].tolist()]
    groups = (job.get("layers") or {}).get("groups", [])
    nm = lambda ts: {info["faces"][fmap[t]]["name"] for t in ts}
    first = lambda ts: min((g["first"] for g in groups if set(g["faces"]) & nm(ts)), default=None)
    size = job["size"]
    D = math.sqrt(sum(occ.getMass(2, t) for t in A))
    long = size * float(np.clip(L / D / 6, 1.0, 3.0)) if first(A) is None and first(B) is None else size      # 细长通道：沿流向可以拉长
    z = levels(L, long, first(A), first(B), float((job.get("layers") or {}).get("ratio", 1.2)), job["sweep"].get("divisions"))
    keys = {t: f"面{fmap[t]}" for t in A}
    if job.get("layers"):
        job["layers"] = {**job["layers"], "bodies": list(keys.values())}
        job["layers"]["groups"] = [g for g in groups if any(info["faces"][k]["name"] in g["faces"] for k in edge.values())]
        if not job["layers"]["groups"]:
            job["layers"] = None
    return A, keys, edge, {"R": R.tolist(), "o": o.tolist(), "z": z.tolist(), "base": [int(fmap[t]) for t in A], "top": [int(fmap[t]) for t in B], "length": L}


def extrude(P2, blocks2, edges, etag, how):
    """平面网格沿轴向叠起来。blocks2: [(底面编号, 单元表)]。返回 点、单元、边界面、标签。"""
    R, o, z = np.array(how["R"]), np.array(how["o"]), np.array(how["z"])
    n, m = len(P2), len(z) - 1
    X = np.concatenate([np.c_[P2[:, :2], np.full(n, h)] for h in z]) @ R + o
    B, faces, tags = [], [], []
    for face, c in blocks2:
        p = P2[c][:, :, :2]
        u, v = p[:, 1] - p[:, 0], p[:, -1] - p[:, 0]
        c = np.where((u[:, 0] * v[:, 1] - u[:, 1] * v[:, 0] < 0)[:, None], c[:, ::-1], c)
        B.append(np.concatenate([np.c_[c + k * n, c + (k + 1) * n] for k in range(m)]))
        pad = c if c.shape[1] == 4 else np.c_[c, np.full(len(c), -1)]
        faces += [pad, np.where(pad >= 0, pad + m * n, -1)]
        tags += [np.full(len(c), face), np.full(len(c), how["top"][0])]
    for k in range(m):
        faces.append(np.c_[edges + k * n, edges[:, ::-1] + (k + 1) * n])
        tags.append(etag)
    return X, B, np.concatenate(faces), np.concatenate(tags)
