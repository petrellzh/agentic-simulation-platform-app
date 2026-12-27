"""把一个算例的温度场传给另一个算例的结构网格（热应力）。两边网格不需要一致，坐标要一致。"""
from __future__ import annotations

from pathlib import Path

import numpy as np

from ..config import SimError
from .data import Result


def source(case: Path, name) -> Path:
    """thermal_from 写方案名（main 表示主算例），或算例文件夹。"""
    from ..pipeline import Case
    if name is True:
        name = "main"
    root = Case(case).root()
    for d in ([root.dir] if str(name) in ("main", "主算例", root.dir.name) else []) + [root.dir / "方案" / str(name), root.dir.parent / str(name)]:
        if (d / "计算" / "run.json").exists():
            return d
    raise SimError(f"structure.thermal_from: {name} 没有找到已经算好的传热结果。可以写：main{''.join('、' + v.name for v in root.variants())}")


def temperature(case: Path, name, points, time=None) -> np.ndarray:
    """points（米）处的温度（K）。在固体里用移动最小二乘（线性）插值；没有落在传热固体里的点取最近处的值。"""
    from scipy.spatial import cKDTree
    d = source(case, name)
    r = Result(d)
    if r.physics == "structure" or not r.foam:
        raise SimError(f"{name} 不是传热算例，没有温度场")
    parts = [p for p in r.foam if p.kind == "solid"] or r.foam
    t = r.times[r._t(time)]
    X, V, D = [], [], []
    for p in parts:
        a, b = p.raw("T", t)
        fc, Sf, cc, _ = p.geo(t)
        ni = len(p.M["neighbour"])
        i = np.concatenate([np.arange(q["start"], q["start"] + q["n"]) for q in p.patches.values()])
        X += [cc, fc[i]]
        V += [a, b[i - ni]]
        D.append(np.linalg.norm(Sf[i], axis=1))
    X, V = np.concatenate(X), np.concatenate(V)
    P = np.array(points, float)
    if r.dim != "3d":                                                 # 二维只看平面坐标
        X, P = X[:, :2], P[:, :2]
        X, k = np.unique(X.round(12), axis=0, return_index=True)
        V = V[k]
    tree = cKDTree(X)
    n = min(12 if r.dim == "3d" else 9, len(X))
    d0, j = tree.query(P, n)
    if n == 1:
        return V[j]
    size = np.linalg.norm(np.ptp(X, axis=0))
    if np.median(d0[:, 0]) > 0.05 * size:
        raise SimError(f"两个算例的几何对不上：结构网格的点离传热网格平均 {np.median(d0[:, 0]):.3g} m。坐标和单位要一致")
    h = d0[:, -1:] * 1.05 + 1e-300
    w = (1 - (d0 / h) ** 2) ** 2 / (d0**2 + (1e-3 * h) ** 2)
    Y = X[j] - P[:, None, :]
    A = np.concatenate([np.ones((*Y.shape[:2], 1)), Y / h[:, :, None]], 2)
    M = np.einsum("nki,nk,nkj->nij", A, w, A)
    M += np.eye(M.shape[1]) * (1e-9 * np.trace(M, axis1=1, axis2=2))[:, None, None]
    c = np.linalg.solve(M, np.einsum("nki,nk,nk->ni", A, w, V[j])[:, :, None])[:, 0, 0]
    return np.clip(c, V[j].min(1), V[j].max(1))                       # 不外推
