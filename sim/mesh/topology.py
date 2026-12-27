"""把单元（四面体、六面体、棱柱、金字塔）连成 OpenFOAM 的 polyMesh；二维网格拉伸或旋转成一层。"""
from __future__ import annotations

from pathlib import Path

import numpy as np

from ..foam.files import write_polymesh

# 各种单元的面，点的顺序使法向朝外（点号约定同 VTK / Gmsh）
FACES = {
    4: [(0, 2, 1, -1), (0, 1, 3, -1), (1, 2, 3, -1), (0, 3, 2, -1)],
    5: [(0, 3, 2, 1), (0, 1, 4, -1), (1, 2, 4, -1), (2, 3, 4, -1), (3, 0, 4, -1)],
    6: [(0, 2, 1, -1), (3, 4, 5, -1), (0, 1, 4, 3), (1, 2, 5, 4), (2, 0, 3, 5)],
    8: [(0, 3, 2, 1), (4, 5, 6, 7), (0, 1, 5, 4), (1, 2, 6, 5), (2, 3, 7, 6), (3, 0, 4, 7)],
}


def cell_faces(blocks):
    """blocks: [(每单元点数, 连接表)]。返回所有面 (n, 4) 和所属单元。"""
    F, C, at = [], [], 0
    for conn in blocks:
        k = conn.shape[1]
        pad = np.c_[conn, np.full(len(conn), -1)]
        for f in FACES[k]:
            F.append(pad[:, [i if i >= 0 else k for i in f]])
            C.append(np.arange(at, at + len(conn)))
        at += len(conn)
    return np.concatenate(F), np.concatenate(C), at


def _key(f):
    return np.sort(f, axis=1)


def _match(keys, table):
    """table 里每行在 keys 中的位置，找不到是 -1。"""
    if not len(table):
        return np.zeros(0, int)
    a = np.concatenate([keys, table])
    _, inv = np.unique(a, axis=0, return_inverse=True)
    inv = inv.ravel()
    pos = np.full(inv.max() + 1, -1)
    pos[inv[:len(keys)]] = np.arange(len(keys))
    return pos[inv[len(keys):]]


def connect(blocks, btris, btag, default):
    """返回 faces, owner, neighbour, 每个边界面的标签。btris: 边界面 (n, 4)，btag: 标签号。"""
    F, C, nc = cell_faces(blocks)
    K = _key(F)
    order = np.lexsort((np.arange(len(K)), K[:, 3], K[:, 2], K[:, 1], K[:, 0]))
    K, F, C = K[order], F[order], C[order]
    same = np.r_[(K[1:] == K[:-1]).all(1), False]
    first = np.flatnonzero(same)
    second = first + 1
    is_int = np.zeros(len(K), bool)
    is_int[first] = is_int[second] = True
    a, b = C[first], C[second]
    own, nei = np.minimum(a, b), np.maximum(a, b)
    fi = np.where((a < b)[:, None], F[first], F[second])
    o = np.lexsort((nei, own))
    fi, own, nei = fi[o], own[o], nei[o]
    bf, bc, bk = F[~is_int], C[~is_int], K[~is_int]
    tag = np.full(len(bf), default)
    if len(btris):
        m = _match(bk, _key(btris))
        tag[m[m >= 0]] = btag[m >= 0]
    return fi, own, nei, bf, bc, tag, nc


def compact(points, *conns):
    """只保留用到的点。"""
    used = np.unique(np.concatenate([c[c >= 0].ravel() for c in conns if len(c)]))
    new = np.full(len(points) + 1, -1)
    new[used] = np.arange(len(used))
    return points[used], [new[c] for c in conns]


def write_region(folder: Path, points, blocks, bfaces, btag, names, types, extra=None, zones=None):
    """names: 标签号 -> 边界名；types: 边界名 -> 类型。空的边界不写。返回单元数。"""
    blocks = [b for b in blocks if len(b)]
    points, conns = compact(points, *blocks)
    remap = conns
    # 边界面的点号也要换
    used = np.unique(np.concatenate([c.ravel() for c in blocks]))
    new = np.full(int(max(used.max(), bfaces.max() if len(bfaces) else 0)) + 2, -1)
    new[used] = np.arange(len(used))
    bf = np.where(bfaces >= 0, new[bfaces], -1) if len(bfaces) else bfaces
    good = (np.where(bfaces >= 0, bf, 0) >= 0).all(1) if len(bfaces) else np.zeros(0, bool)
    fi, own, nei, fb, cb, tag, nc = connect(remap, bf[good] if len(bfaces) else bfaces, btag[good] if len(bfaces) else btag, -1)
    names = {**names, -1: "defaultFaces"}
    order, patches, at = [], [], len(fi)
    for t in sorted(set(tag.tolist()), key=lambda t: (t < 0, t)):
        k = np.flatnonzero(tag == t)
        k = k[np.argsort(cb[k], kind="stable")]
        order.append(k)
        n = names[t]
        patches.append((n, types.get(n, "wall"), at, len(k), (extra or {}).get(n, {})))
        at += len(k)
    o = np.concatenate(order)
    write_polymesh(folder, points, np.r_[fi, fb[o]], np.r_[own, cb[o]], nei, patches, cell_zones=zones)
    return nc


def extrude(points2, cells2, edges, etag, thickness, wedge=None):
    """二维网格（XY 平面）-> 一层三维单元。cells2: [三角形表, 四边形表]；edges: 边界边。
    wedge 给出半角（弧度）时绕 X 轴转成楔形（轴对称），在轴上的点合并。返回 points, blocks, 边界面, 标签（前后面是 -2、-3）。"""
    n = len(points2)
    if wedge:
        y = points2[:, 1]
        lo = np.c_[points2[:, 0], y * np.cos(wedge), -y * np.sin(wedge)]
        hi = np.c_[points2[:, 0], y * np.cos(wedge), y * np.sin(wedge)]
        axis = np.abs(y) < 1e-9 * max(np.ptp(points2), 1e-300)
    else:
        lo, hi = np.c_[points2, np.zeros(n)], np.c_[points2, np.full(n, thickness)]
        axis = np.zeros(n, bool)
    pts = np.r_[lo, hi]
    up = np.where(axis, np.arange(n), np.arange(n) + n)
    blocks, front, back = {k: [] for k in (4, 5, 6, 8)}, [], []
    for c in cells2:
        if not len(c):
            continue
        # 统一成逆时针
        p = points2[c]
        u, v = p[:, 1] - p[:, 0], p[:, -1] - p[:, 0]
        a = u[:, 0] * v[:, 1] - u[:, 1] * v[:, 0]
        c = np.where((a < 0)[:, None], c[:, ::-1], c)
        k = c.shape[1]
        pad = c if k == 4 else np.c_[c, np.full(len(c), -1)]
        upc = np.where(pad >= 0, up[pad], -1)
        front.append(upc)
        back.append(pad)
        on = axis[c].sum(1)
        blocks[2 * k].append(np.c_[c, up[c]][on == 0])
        for i in np.flatnonzero(on > 0):                              # 贴着轴的单元，把重合的点去掉
            q, ax = c[i], axis[c[i]]
            if k == 4 and ax.sum() == 2:                              # 四边形有一条边在轴上 -> 棱柱
                j = next(j for j in range(4) if ax[j] and ax[(j + 1) % 4])
                a0, a1, b1, b0 = (q[(j + m) % 4] for m in range(4))
                blocks[6].append(np.array([[a0, b0, up[b0], a1, b1, up[b1]]]))
            elif k == 3 and ax.sum() == 2:                            # 三角形一条边在轴上 -> 四面体
                j = next(j for j in range(3) if ax[j] and ax[(j + 1) % 3])
                a0, a1, b = (q[(j + m) % 3] for m in range(3))
                blocks[4].append(np.array([[a0, a1, b, up[b]]]))
            elif k == 3:                                              # 三角形一个点在轴上 -> 金字塔
                j = next(j for j in range(3) if ax[j])
                a0, b, d = (q[(j + m) % 3] for m in range(3))
                blocks[5].append(np.array([[b, d, up[d], up[b], a0]]))
            else:
                raise ValueError("轴附近的网格不合格：有四边形只有一个点在轴上，请减小网格尺寸或改用三角形")
    B = [np.concatenate(v) for v in blocks.values() if v and sum(map(len, v))]
    keep = ~(axis[edges].all(1))
    side = np.c_[edges[keep], up[edges[keep]][:, ::-1]]
    one = axis[edges[keep]].any(1)
    side = side.astype(int)
    for i in np.flatnonzero(one):                                     # 边的一端在轴上 -> 三角形
        u = list(dict.fromkeys(side[i].tolist()))
        side[i] = u + [-1] * (4 - len(u))
    fr, bk = np.concatenate(front), np.concatenate(back)
    faces = np.r_[side, fr, bk]
    tags = np.r_[etag[keep], np.full(len(fr), -2), np.full(len(bk), -3)]
    if axis.any():                                                    # 前后面共点的退化情况不会出现，但排序键要一致
        faces = np.where(faces >= 0, faces, -1)
    return pts, B, faces, tags
