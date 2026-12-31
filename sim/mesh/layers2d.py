"""二维边界层：沿壁面逐层往流体里长四边形，中间剩下的区域交给 Gmsh。

凹角和凸角处的列从角平分线方向逐渐过渡到壁面法向，各层始终与壁面平行；很尖的凸角（翼型后缘）
用扇形展开；壁面与进出口、对称面相接时，末端的列落在相邻的边上。窄缝里按对面距离自动减薄。
"""
from __future__ import annotations

import numpy as np

TAG = 1_000_000                                                       # 自建几何的编号从这里开始，避免和导入的冲突
rot = lambda v: np.stack([-v[..., 1], v[..., 0]], -1)
cross = lambda a, b: a[..., 0] * b[..., 1] - a[..., 1] * b[..., 0]
unit = lambda v: v / np.maximum(np.linalg.norm(v, axis=-1, keepdims=True), 1e-300)


class Give(Exception):
    """这组参数长不出边界层，换薄一点再试。"""


class Loop:
    """一圈边界：节点按流体在左侧排列；seg[i] 是节点 i 到 i+1 那一段所属的曲线。"""

    def __init__(self, x, seg, ids):
        self.x, self.seg, self.ids, self.n = x, seg, ids, len(x)


def read_loops(gmsh, s):
    tags, xyz, _ = gmsh.model.mesh.getNodes()
    X = {int(t): p[:2] for t, p in zip(tags, np.asarray(xyz).reshape(-1, 3))}
    nb = {}
    for _, c in gmsh.model.getBoundary([(2, s)], combined=False, oriented=False):
        et, _, nd = gmsh.model.mesh.getElements(1, c)
        for e, q in zip(et, nd):
            for a, b in np.asarray(q, int).reshape(-1, 2 if e == 1 else 3)[:, :2]:
                nb.setdefault(int(a), []).append((int(b), c))
                nb.setdefault(int(b), []).append((int(a), c))
    if any(len(v) != 2 for v in nb.values()):
        raise Give("边界有分叉")
    out, left = [], set(nb)
    while left:
        a = next(iter(left))
        ids, seg, prev, cur = [a], [], None, a
        while True:
            (p, c), (q, d) = nb[cur]
            nxt, k = (q, d) if p == prev and not (q == prev and seg and c != seg[-1]) else (p, c)
            seg.append(k)
            left.discard(cur)
            if nxt == a and len(ids) > 2:
                break
            if nxt == a or len(ids) > len(nb):
                raise Give("边界没有闭合")
            ids.append(nxt)
            prev, cur = cur, nxt
        out.append((ids, seg))
    area = lambda i: 0.5 * cross(np.array([X[k] for k in i]), np.roll([X[k] for k in i], -1, 0)).sum()
    A = [area(i) for i, _ in out]
    big = int(np.argmax(np.abs(A)))
    res = []
    for j, (ids, seg) in enumerate(out):
        if (A[j] > 0) != (j == big):                                  # 外圈逆时针，孔顺时针
            ids, seg = ids[::-1], seg[::-1][1:] + seg[::-1][:1]
        res.append(Loop(np.array([X[k] for k in ids]), np.array(seg), np.array(ids)))
    return res, abs(A[big]) - sum(abs(a) for j, a in enumerate(A) if j != big)


def gaps(P, N, A, B, skip):
    """从每个壁面点沿法向到对面边界的距离，以及打到的是哪一段。"""
    n = len(P)
    D, H = np.full(n, np.inf), np.full(n, -1)
    e = B - A
    for i in range(0, n, 400):
        p, d = P[i:i + 400, None], N[i:i + 400, None]
        w = A[None] - p
        den = cross(np.broadcast_to(d, w.shape), e[None])
        with np.errstate(divide="ignore", invalid="ignore"):
            t = cross(w, e[None]) / den
            u = cross(w, np.broadcast_to(d, w.shape)) / den
        L = np.linalg.norm(e, axis=1)
        t[(u < -1e-9) | (u > 1 + 1e-9) | ~(t > 1e-9 * L)] = np.inf
        for k in range(len(p)):
            t[k, skip[i + k]] = np.inf
        j = t.argmin(1)
        D[i:i + 400], H[i:i + 400] = t[np.arange(len(p)), j], j
    return D, H


def heights(T, first, ratio, n, absolute):
    """每个壁面点各层的高度，n+1 列。总厚度被压缩时，保住第一层高度，减小增长率。"""
    T = np.asarray(T, float)
    k = np.arange(n + 1)
    f = lambda r: np.where(np.abs(r - 1) < 1e-9, 1.0 * k, (r**k - 1) / np.where(np.abs(r - 1) < 1e-9, 1, r - 1))
    if not absolute:
        c = f(np.array(float(ratio)))
        return T[:, None] * (c / c[-1])
    lo, hi = np.full(len(T), 1.0), np.full(len(T), 3.0)
    for _ in range(50):
        m = (lo + hi) / 2
        big = first * f(m[:, None])[:, -1] > T
        lo, hi = np.where(big, lo, m), np.where(big, m, hi)
    c = f(((lo + hi) / 2)[:, None])
    return T[:, None] * c / c[:, -1:]


def columns(loops, wall, bl, scale=1.0):
    """算出每圈壁面上的列。wall: 曲线 -> 该曲线的边界层参数。返回每圈的 [(起点, 长度, 闭合, 列顶点, 每列对应的壁面点)]。"""
    A = np.concatenate([q.x for q in loops])
    B = np.concatenate([np.roll(q.x, -1, 0) for q in loops])
    base = np.cumsum([0] + [q.n for q in loops])
    out = []
    for li, q in enumerate(loops):
        w = np.array([c in wall for c in q.seg])
        if not w.any():
            out.append([])
            continue
        t = unit(np.roll(q.x, -1, 0) - q.x)
        ds = np.linalg.norm(np.roll(q.x, -1, 0) - q.x, axis=1)
        phi = np.arctan2(cross(np.roll(t, 1, 0), t), (np.roll(t, 1, 0) * t).sum(1))   # 节点处的转角，左转为正（凹角）
        runs = []
        if w.all():
            k = int(np.argmin(phi))                                   # 从最凸的角开始
            runs.append((k, q.n, True))
        else:
            for i in np.flatnonzero(w & ~np.roll(w, 1)):
                m = 1
                while w[(i + m) % q.n]:
                    m += 1
                runs.append((int(i), m, False))
        res = []
        for i0, m, closed in runs:
            idx = (i0 + np.arange(m + (0 if closed else 1))) % q.n        # 节点
            sg = (i0 + np.arange(m)) % q.n                                # 段
            g = [wall[q.seg[s]] for s in sg]
            n = max(x["n"] for x in g)
            Ts = np.array([x["thickness"] for x in g]) * scale
            first = min(x["first"] for x in g)
            K = len(idx)
            l = ds[sg]
            s = np.concatenate([[0], np.cumsum(l)])
            T = np.minimum(Ts, np.roll(Ts, 1)) if closed else np.minimum(np.r_[Ts, Ts[-1]], np.r_[Ts[0], Ts])
            f = phi[idx].copy()
            tin, tout = t[(idx - 1) % q.n], t[idx].copy()                 # 进、出两段的切向
            if not closed:
                tin[0], tout[-1] = tout[0], tin[-1]
                f[0] = f[-1] = 0
            nrm = unit(rot(tin) + rot(tout))
            corner = np.abs(f) > np.radians(18)
            fan = f < -np.radians(100)
            nrm[corner] = rot(tout)[corner]
            total = s[-1]
            # 端部：列落在相邻的边上
            ends = {}
            if not closed:
                for e, (k, nxt) in enumerate(((0, (i0 - 1) % q.n), (K - 1, (i0 + m) % q.n))):
                    tb = -t[nxt] if e == 0 else t[nxt]                    # 沿相邻边离开壁面的方向
                    tw = tout[0] if e == 0 else tin[-1]
                    nb = rot(tw)
                    ends[k] = (tb, float(tb @ nb), float(tb @ tw) * (1 if e == 0 else -1))   # 第三项：朝壁面内侧倾斜为正
            # 厚度限制：对面距离、内凹曲率、凹角两侧的长度
            other = np.concatenate([[(j - 1) % q.n, j] for j in idx]).reshape(-1, 2) + base[li]
            D, hit = gaps(q.x[idx], nrm, A, B, other)
            hw = np.zeros(K, bool)
            for j in range(K):
                h = hit[j]
                if not np.isfinite(D[j]):
                    continue
                lj = int(np.searchsorted(base, h, "right") - 1)
                hw[j] = loops[lj].seg[h - base[lj]] in wall
                if lj == li:                                              # 同一圈：只隔着一个凹角的邻边不算“对面”
                    a, b = sorted(((idx[j] - i0) % q.n, (h - base[li] - i0) % q.n))
                    inner = np.arange(a + 1, b + 1)
                    outer = np.r_[np.arange(b + 1, q.n), np.arange(0, a + 1)]
                    for path in (inner, outer):
                        c = np.abs(phi[(i0 + path) % q.n]) > np.radians(18)
                        if c.sum() == 1:
                            D[j] = np.inf
                            break
            T = np.minimum(T, np.where(hw, 0.36, 0.6) * D)
            curv = np.zeros(K)
            lm = (np.roll(l, 1) + l) / 2 if closed else (np.r_[l, l[-1]] + np.r_[l[0], l]) / 2
            curv[~corner] = f[~corner] / lm[~corner]
            with np.errstate(divide="ignore"):
                T = np.minimum(T, np.where(curv > 0, 0.5 / np.maximum(curv, 1e-300), np.inf))
            ck = np.flatnonzero(corner)
            shift = np.zeros(K)                                           # 每单位高度往前（沿切向）偏多少
            pts = [(k, np.tan(f[k] / 2), -np.tan(f[k] / 2)) for k in ck if not fan[k]]     # (节点, 出侧偏移, 进侧偏移)
            stop = sorted(set(ck) | (set() if closed else {0, K - 1}))
            for k, (tb, a, b) in ends.items():
                if a > 0.26:                                              # 与相邻边夹角在 15°～165° 之间
                    pts.append((k, b / a, -b / a))
            dist = lambda a, b: (s[b] - s[a]) % total if closed else s[b] - s[a]
            room = {}
            for k, so, si in pts:
                z = stop.index(k)
                fw = stop[(z + 1) % len(stop)] if closed or z + 1 < len(stop) else None
                bw = stop[z - 1] if closed or z > 0 else None
                for side, nb, v in ((1, fw, so), (-1, bw, -si)):
                    if nb is None or (not closed and ((k == 0 and side < 0) or (k == K - 1 and side > 0))):
                        continue
                    L = (dist(k, nb) if side > 0 else dist(nb, k)) if nb != k else total
                    room[k, side] = (0.5 * L, v)
                    if v > 1e-6:                                          # 凹：顶部会挤在一起
                        T[k] = min(T[k], 0.6 * 0.5 * L / v)
            slope = 0.25                                                  # 厚度沿壁面变化不能太快
            for _ in range(2):
                for a, b in [(j, j + 1) for j in range(K - 1)] + ([(K - 1, 0)] if closed else []):
                    T[b] = min(T[b], T[a] + slope * l[a])
                for a, b in ([(0, K - 1)] if closed else []) + [(j + 1, j) for j in range(K - 2, -1, -1)]:
                    T[b] = min(T[b], T[a] + slope * l[b if b < a else a - 1 if a else K - 1])
            if T.min() <= 0:
                raise Give("厚度为零")
            for k, so, si in pts:
                for side in (1, -1):
                    if (k, side) not in room:
                        continue
                    half, v = room[k, side]
                    S = min(3.0 * T[k] * abs(v), half)
                    if S <= 0:
                        continue
                    j = k
                    while True:
                        d = dist(k, j) if side > 0 else dist(j, k)
                        if d >= S:
                            break
                        if not (j == k and side < 0 and (k, 1) in room):
                            shift[j] += side * v * (1 - d / S)
                        j += side
                        if closed:
                            j %= K
                        elif not 0 <= j < K:
                            break
            H = heights(T, first, bl["ratio"], n, bl["absolute"])
            cols, base_of = [], []
            for j in range(K):
                p = q.x[idx[j]]
                if fan[j]:
                    m_ = max(2, int(np.ceil(-f[j] / np.radians(26))))
                    n1 = rot(tin[j])
                    for z in range(m_ + 1):
                        a = f[j] * z / m_
                        dv = np.array([n1[0] * np.cos(a) - n1[1] * np.sin(a), n1[0] * np.sin(a) + n1[1] * np.cos(a)])
                        cols.append(p + H[j][:, None] * dv)
                        base_of.append(j)
                    continue
                if corner[j]:
                    dv = rot(tout[j]) + np.tan(f[j] / 2) * tout[j]
                elif j in ends and ends[j][1] > 0.26:
                    dv = ends[j][0] / ends[j][1]
                else:
                    tt = unit(tin[j] + tout[j])
                    dv = nrm[j] / max(np.cos(f[j] / 2), 0.5) + shift[j] * tt
                cols.append(p + H[j][:, None] * dv)
                base_of.append(j)
            res.append({"start": i0, "segs": m, "closed": closed, "cols": np.array(cols), "base": np.array(base_of), "idx": idx, "n": n, "step": {k: v[1] <= 0.26 for k, v in ends.items()}})
        out.append(res)
    return out


def fluid(gmsh, s, wall, bl, scale):
    """一块流体：返回 (层里的节点, 四边形, 三角形, 边界边, 边界边的曲线, 内部区域的各圈节点)。"""
    loops, area = read_loops(gmsh, s)
    C = columns(loops, wall, bl, scale)
    P, quads, tris, edges, ecurve, inner = [], [], [], [], [], []
    count = 0

    def add(a):
        nonlocal count
        a = np.atleast_2d(a)
        P.append(a)
        count += len(a)
        return np.arange(count - len(a), count)

    for q, runs in zip(loops, C):
        wid = add(q.x)                                                # 原来的边界节点
        if not runs:
            inner.append(list(wid))
            edges += [(wid[i], wid[(i + 1) % q.n]) for i in range(q.n)]
            ecurve += list(q.seg)
            continue
        ds = np.linalg.norm(np.roll(q.x, -1, 0) - q.x, axis=1)
        ring, runs = [], sorted(runs, key=lambda r: r["start"])
        side = {}                                                     # 端部列：节点号 -> 列上的点
        tops = {}
        for r in runs:
            cols, n = r["cols"], r["n"]
            if not r["closed"]:                                       # 端部的列贴到相邻的边（可能是曲线）上
                for e, c in ((0, q.seg[(r["start"] - 1) % q.n]), (-1, q.seg[(r["start"] + r["segs"]) % q.n])):
                    k = 0 if e == 0 else len(r["idx"]) - 1
                    if not r["step"].get(k):
                        z = np.c_[cols[e][1:], np.zeros(n)]
                        cp, _ = gmsh.model.getClosestPoint(1, int(c), z.ravel().tolist())
                        cols[e][1:] = np.array(cp).reshape(-1, 3)[:, :2]
            K = len(cols)
            ids = np.zeros((K, n + 1), int)
            ids[:, 0] = wid[r["idx"][r["base"]]]
            for j in range(K):
                ids[j, 1:] = add(cols[j][1:])
            pairs = [(j, j + 1) for j in range(K - 1)] + ([(K - 1, 0)] if r["closed"] else [])
            for a, b in pairs:
                tri = ids[a, 0] == ids[b, 0]
                if tri:
                    tris.append((ids[a, 0], ids[b, 1], ids[a, 1]))
                for k in range(1 if tri else 0, n):
                    quads.append((ids[a, k], ids[b, k], ids[b, k + 1], ids[a, k + 1]))
            tops[r["start"]] = (r, ids)
        if runs[0]["closed"]:
            r, ids = tops[runs[0]["start"]]
            inner.append(list(ids[:, -1]))
            edges += [(wid[i], wid[(i + 1) % q.n]) for i in range(q.n)]
            ecurve += list(q.seg)
            continue
        for z, r in enumerate(runs):                                  # 壁面、相邻边、壁面……依次接起来
            nx = runs[(z + 1) % len(runs)]
            ids, idn = tops[r["start"]][1], tops[nx["start"]][1]
            for k in range(r["segs"]):
                a = (r["start"] + k) % q.n
                edges.append((wid[a], wid[(a + 1) % q.n]))
                ecurve.append(q.seg[a])
            ring += list(ids[:, -1])
            a, b = (r["start"] + r["segs"]) % q.n, nx["start"]        # 相邻边从 a 到 b
            m = (b - a) % q.n or q.n
            nodes = [(a + k) % q.n for k in range(m + 1)]
            seg = [q.seg[i] for i in nodes[:-1]]
            arc = np.r_[0, np.cumsum(ds[nodes[:-1]])]
            up = [] if r["step"].get(len(r["idx"]) - 1) else list(ids[-1])
            dn = [] if nx["step"].get(0) else list(idn[0])[::-1]
            pt = lambda i: np.concatenate(P)[i]
            la = np.linalg.norm(pt(up[-1]) - q.x[a]) if up else 0.0
            lb = np.linalg.norm(pt(dn[0]) - q.x[b % q.n]) if dn else 0.0
            keep = [k for k in range(1, m) if (not up or arc[k] > la + 0.45 * ds[nodes[min(k, m - 1)]]) and (not dn or arc[-1] - arc[k] > lb + 0.45 * ds[nodes[k - 1]])]
            if up and dn and arc[-1] < 1.05 * (la + lb):
                raise Give("两侧边界层在端面上碰到了")
            hard = [k for k in range(1, m) if seg[k] != seg[k - 1]]    # 几何顶点不能丢
            if any(k not in keep for k in hard):
                raise Give("边界层比相邻的边还厚")
            line = (up or [wid[a]]) + [wid[nodes[k]] for k in keep] + (dn or [wid[b]])
            where = [0.0] * len(up or [0]) + [arc[k] for k in keep] + [arc[-1]] * len(dn or [0])
            for i in range(len(line) - 1):
                x = 0.5 * (where[i] + where[i + 1]) if where[i] != where[i + 1] else (1e-9 * arc[-1] if where[i] == 0 else arc[-1] * (1 - 1e-9))
                edges.append((line[i], line[i + 1]))
                ecurve.append(seg[min(int(np.searchsorted(arc, x, "right") - 1), m - 1)])
            if not up:                                                # 层在这里突然终止：侧边也是内部区域的边界
                ring += list(ids[-1][:-1][::-1])[:-1] + [wid[a]]
            ring += [wid[nodes[k]] for k in keep]
            if not dn:
                ring += [wid[b]] + list(idn[0][1:-1])
        inner.append(ring)
    P = np.concatenate(P)
    q4 = np.array(quads, int).reshape(-1, 4)
    q3 = np.array(tris, int).reshape(-1, 3)
    x = P[q4]
    J = np.stack([cross(x[:, (k + 1) % 4] - x[:, k], x[:, (k + 3) % 4] - x[:, k]) for k in range(4)])
    L = np.stack([np.linalg.norm(x[:, (k + 1) % 4] - x[:, k], axis=1) for k in range(4)])
    sin = J / np.maximum(np.stack([L[k] * L[k - 1] for k in range(4)]), 1e-300)
    if len(q4) and sin.min() < 0.12:
        raise Give(f"有 {int((sin.min(0) < 0.12).sum())} 个四边形太歪")
    y = P[q3]
    if len(q3) and cross(y[:, 1] - y[:, 0], y[:, 2] - y[:, 0]).min() <= 0:
        raise Give("扇形里有翻转的单元")
    a4 = 0.5 * (cross(x[:, 1] - x[:, 0], x[:, 2] - x[:, 0]) + cross(x[:, 2] - x[:, 0], x[:, 3] - x[:, 0])).sum()
    a3 = 0.5 * cross(y[:, 1] - y[:, 0], y[:, 2] - y[:, 0]).sum() if len(q3) else 0.0
    ring_area = sum(0.5 * cross(P[r], np.roll(P[r], -1, 0)).sum() for r in inner)
    if ring_area <= 0 or _hits(P, inner):
        raise Give("边界层互相碰到了")
    return {"points": P, "quads": q4, "tris": q3, "edges": np.array(edges, int), "curve": np.array(ecurve), "inner": inner, "area": a4 + a3, "want": area}


def _hits(P, rings):
    """内部区域的边界有没有自相交。"""
    from scipy.spatial import cKDTree
    A = np.concatenate([P[r] for r in rings])
    B = np.concatenate([np.roll(P[r], -1, 0) for r in rings])
    M, R = (A + B) / 2, np.linalg.norm(B - A, axis=1) / 2
    if (R <= 0).any():
        return True
    order = np.argsort(R)[::-1]
    tree = cKDTree(M)
    for i in order:
        if R[i] < 1e-300:
            continue
        for j in tree.query_ball_point(M[i], 2 * R[i] + 1e-300):
            if j == i or R[j] > R[i]:
                continue
            a, b, c, d = A[i], B[i], A[j], B[j]
            if min(np.abs(a - d).max(), np.abs(b - c).max(), np.abs(a - c).max(), np.abs(b - d).max()) < 1e-9 * R[i]:
                continue
            if cross(b - a, c - a) * cross(b - a, d - a) < 0 and cross(d - c, a - c) * cross(d - c, b - c) < 0:
                return True
    return False


def mesh(gmsh, job, ents, body, by_name, scale=1.0):
    """给需要边界层的流体长层，其余的面照常划分。返回和 gmsh_mesh.export 一样格式的数据。"""
    from scipy.spatial import cKDTree
    bl = job["layers"]
    wall = {c: g for g in bl["groups"] for n in g["faces"] for c in by_name.get(n, [])}
    M = gmsh.model.mesh
    M.generate(1)
    if job.get("sweep") is None:
        from .gmsh_mesh import show
        show(gmsh, job, "curves", 1, "generate(1)")
    mine = [s for s in ents if body[s] in bl["bodies"]]
    uses = {}
    for s in ents:
        for _, c in gmsh.model.getBoundary([(2, s)], combined=False, oriented=False):
            uses.setdefault(c, set()).add(s)
    R = {s: fluid(gmsh, s, wall, bl, scale) for s in mine}
    for s, r in R.items():                                            # 被改动了节点的边如果还属于别的面，两边就对不上了
        for c in set(r["curve"].tolist()) - set(wall):
            if len(uses[c]) > 1:
                raise Give("边界层改动了两块流体共用的边")
    gmsh.model.removeEntities([(2, s) for s in mine])
    G, t0 = gmsh.model.geo, TAG
    new = {}
    for s, r in R.items():
        cl = []
        for ring in r["inner"]:
            p = [G.addPoint(*r["points"][i], 0, tag=t0 + k) for k, i in enumerate(ring)]
            ln = [G.addLine(p[k], p[(k + 1) % len(p)], tag=t0 + k) for k in range(len(p))]
            cl.append(G.addCurveLoop(ln, tag=t0))
            t0 += len(p) + 1
        new[G.addPlaneSurface(cl, tag=t0)] = s
        t0 += 1
    G.synchronize()
    for _, c in gmsh.model.getEntities(1):
        if c >= TAG:
            M.setTransfiniteCurve(c, 2)
    M.clear()
    M.generate(2)
    tags, xyz, _ = M.getNodes()
    X = np.asarray(xyz).reshape(-1, 3)[:, :2]
    idx = np.zeros(int(tags.max()) + 1, int)
    idx[tags] = np.arange(len(tags))
    nn = {2: 3, 3: 4}
    cells, inside, mark = {}, {}, {}
    names = sorted({body[t] for t in ents})
    get = lambda s: {int(et): idx[np.asarray(c)].reshape(-1, nn[int(et)]) for et, _, c in zip(*M.getElements(2, s))}
    for s in [t for t in ents if t not in mine]:
        for et, c in get(s).items():
            cells.setdefault((names.index(body[s]), et), []).append(c)
            mark.setdefault((names.index(body[s]), et), []).append(np.zeros(len(c), bool))
    for ns, s in new.items():
        inside[s] = get(ns)
    live = np.unique(np.concatenate([c.ravel() for v in cells.values() for c in v] + [c.ravel() for d in inside.values() for c in d.values()]))
    tree = cKDTree(X[live])                                           # 只认单元用到的节点，原来的边上那些已经作废
    pts, base, fe, ft = [X], len(X), [], []
    for s, d in inside.items():
        r = R[s]
        small = np.linalg.norm(r["points"][r["quads"][:, 1]] - r["points"][r["quads"][:, 2]], axis=1).min() if len(r["quads"]) else 1e-9
        used = np.unique(np.concatenate([r["quads"].ravel(), r["tris"].ravel(), r["edges"].ravel()]))
        q, j = tree.query(r["points"][used])
        same = q < 1e-3 * small
        gid = np.full(len(r["points"]), -1)
        gid[used[same]] = live[j[same]]
        gid[used[~same]] = base + np.arange((~same).sum())
        pts.append(r["points"][used[~same]])
        base += int((~same).sum())
        bi, a = names.index(body[s]), 0.0
        for et, c in d.items():
            cells.setdefault((bi, et), []).append(c)
            mark.setdefault((bi, et), []).append(np.zeros(len(c), bool))
            y = X[c]
            a += abs(0.5 * cross(y, np.roll(y, -1, 1)).sum())
        if abs(a + r["area"] - r["want"]) > 1e-5 * r["want"]:
            raise Give(f"面积对不上（差 {(a + r['area']) / r['want'] - 1:.2%}）")
        for k, et in (("quads", 3), ("tris", 2)):
            if len(r[k]):
                cells.setdefault((bi, et), []).append(gid[r[k]])
                mark.setdefault((bi, et), []).append(np.ones(len(r[k]), bool))
        fe.append(gid[r["edges"]])
        ft.append(r["curve"])
    done = {c for r in R.values() for c in r["curve"].tolist()}
    for c in uses:                                                    # 只属于别的面的边
        if c not in done:
            for et, _, nd in zip(*M.getElements(1, c)):
                e = idx[np.asarray(nd)].reshape(-1, 2)
                fe.append(e)
                ft.append(np.full(len(e), c))
    e, c = np.concatenate(fe), np.concatenate(ft)
    P = np.concatenate(pts)
    cells = {k: np.concatenate(v) for k, v in cells.items()}
    use = np.unique(np.concatenate([v.ravel() for v in cells.values()]))
    new_id = np.full(len(P), -1)
    new_id[use] = np.arange(len(use))
    return {"points": np.c_[P[use], np.zeros(len(use))], "cells": {k: new_id[v] for k, v in cells.items()}, "edges": new_id[e], "curve": c, "names": names, "layer": {k: np.concatenate(v) for k, v in mark.items()}}
