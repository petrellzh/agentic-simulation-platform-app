"""容错的四面体网格（TetWild，wildmeshing 包）：破洞、自相交、互相穿插的三角网格也能划。

两个用处：
  repair   把坏的 STL 包成一个封闭表面（几个互相穿插的零件会合成一个整体），之后照常用 snappyHexMesh、cfMesh 划
  tets     直接从 STL 划实心的四面体，给受力分析用
结果和原表面的偏差不超过容差 tol。
"""
from __future__ import annotations

import contextlib
import json
import os
import sys
from pathlib import Path

import numpy as np

from ..config import SimError, cores


@contextlib.contextmanager
def _quiet():
    """TetWild 把几百行过程直接写到标准输出，这里收走，免得和进程之间的消息混在一起。"""
    sys.stdout.flush()
    keep, null = os.dup(1), os.open(os.devnull, os.O_WRONLY)
    try:
        os.dup2(null, 1)
        yield
    finally:
        os.dup2(keep, 1)
        os.close(keep)
        os.close(null)


def _run(P, T, tol, size, energy, rounds, E=None):
    import wildmeshing
    diag = float(np.linalg.norm(np.ptp(P, axis=0)))
    M = {"a": {"V": np.asarray(P, float), "cells": {"triangle": {"connectivity": np.asarray(T, np.int64)}}}}
    o = {"application": "tetwild", "input": ["a"], "filter": "input", "eps_rel": tol / diag, "length_rel": min(size / diag, 0.2), "num_threads": min(cores(), 6), "stop_energy": energy, "max_iterations": rounds, "write_vtu": False}
    if E is not None and len(E):
        M["e"] = _pieces(np.asarray(P, float), E, size)
        o["input_edges"] = ["e"]
    with _quiet():
        got, _ = wildmeshing.tetwild(o, M)
    m = got["mesh"]
    X = next((np.asarray(c["connectivity"]) for k, c in m["cells"].items() if "tet" in k), np.zeros((0, 4), int))
    if not len(X):
        raise SimError("这个三角网格围不成实体：开口太大，或者朝向乱了。请在原来的软件里补好再导出，或者用 cap=True 先封口")
    return np.asarray(m["V"], float), X.astype(int)


def _pieces(P, E, size):
    """棱边切成不超过 size 的小段：太长的一条边程序不接受。"""
    a, b = P[E[:, 0]], P[E[:, 1]]
    n = np.maximum(1, np.ceil(np.linalg.norm(b - a, axis=1) / size)).astype(int)
    k = np.repeat(np.arange(len(E)), n)
    j = np.arange(len(k)) - np.repeat(np.cumsum(n) - n, n)
    at = lambda s: a[k] + (b - a)[k] * (s / n[k])[:, None]
    q = np.r_[at(j), at(j + 1)]
    L = np.ptp(P, axis=0).max()
    _, i, inv = np.unique(np.round(q / L, 9), axis=0, return_index=True, return_inverse=True)
    return {"V": q[i], "cells": {"edge": {"connectivity": inv.reshape(2, -1).T.astype(np.int64)}}}


def skin(X):
    """四面体的外表面，法向朝外。返回 (三角形, 所属单元)。"""
    F = np.concatenate([X[:, [1, 2, 3]], X[:, [0, 3, 2]], X[:, [0, 1, 3]], X[:, [0, 2, 1]]])
    _, i, n = np.unique(np.sort(F, 1), axis=0, return_index=True, return_counts=True)
    k = i[n == 1]
    return F[k], k % len(X)


def _positive(V, X):
    q = V[X]
    v = np.einsum("ij,ij->i", np.cross(q[:, 1] - q[:, 0], q[:, 2] - q[:, 0]), q[:, 3] - q[:, 0])
    X = X.copy()
    X[v < 0] = X[v < 0][:, [0, 2, 1, 3]]
    return X


def repair(P, T, tol=None):
    """坏表面 -> 封闭表面。返回 (点, 三角形, 说明)。"""
    diag = float(np.linalg.norm(np.ptp(P, axis=0)))
    tol = tol or 5e-4 * diag
    V, X = _run(P, T, tol, 0.05 * diag, 60, 25)
    F, _ = skin(_positive(V, X))
    u, inv = np.unique(F, return_inverse=True)
    q = V[X]
    return V[u], inv.reshape(-1, 3), f"表面已修复：和原表面的偏差不超过 {tol:.3g}，封闭体积 {abs(np.einsum('ij,ij->i', np.cross(q[:, 1] - q[:, 0], q[:, 2] - q[:, 0]), q[:, 3] - q[:, 0])).sum() / 6:.5g}"


def second(V, X, F):
    """加上每条边的中点，变成二阶单元。点的顺序同 Gmsh 的 11 号（10 点四面体）和 9 号（6 点三角形）。"""
    pairs = [(0, 1), (1, 2), (2, 0), (0, 3), (2, 3), (1, 3)]
    E = np.sort(np.concatenate([X[:, p] for p in pairs]), 1)
    u, inv = np.unique(E, axis=0, return_inverse=True)
    mid = inv.ravel().reshape(6, -1).T + len(V)
    code = u[:, 0].astype(np.int64) * (len(V) + 1) + u[:, 1]
    at = lambda a, b: np.searchsorted(code, np.minimum(a, b).astype(np.int64) * (len(V) + 1) + np.maximum(a, b)) + len(V)
    return np.r_[V, V[u].mean(1)], np.c_[X, mid], np.c_[F, at(F[:, 0], F[:, 1]), at(F[:, 1], F[:, 2]), at(F[:, 2], F[:, 0])]


def main(job):
    from .. import config
    from .snappy import feature_edges
    d = config.npz(Path(job["surface"]))
    P, T, tag = d["points"], d["tris"], d["face"]
    size = np.ptp(P, axis=0).max()
    u, inv = np.unique(np.round(P[T].reshape(-1, 3) / size, 9), axis=0, return_inverse=True)
    T, P = inv.reshape(-1, 3), u * size
    good = (T[:, 0] != T[:, 1]) & (T[:, 1] != T[:, 2]) & (T[:, 0] != T[:, 2])
    T, tag = T[good], tag[good]
    h = float(job["size"])
    V, X = _run(P, T, min(0.08 * h, 5e-4 * float(np.linalg.norm(np.ptp(P, axis=0)))), h, 10, 40, feature_edges(P, T, tag))
    X = _positive(V, X)
    F, _ = skin(X)
    import pyvista as pv
    s = pv.PolyData(P, np.c_[np.full(len(T), 3), T].ravel())
    near = np.asarray(s.find_closest_cell(V[F].mean(1)))
    V, X, F = second(V, X, F)
    np.savez(job["out"], points=V, cell_0_11=X, face_9=F, ftag_9=tag[near])
    print("RESULT " + json.dumps({"ok": True, "bodies": job["bodies"], "cells": {job["bodies"][0]: len(X)}, "nodes": len(V)}, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    try:
        main(json.loads(Path(sys.argv[1]).read_text(encoding="utf-8")))
    except SimError as e:
        print("RESULT " + json.dumps({"ok": False, "error": str(e)}, ensure_ascii=False))
    except Exception as e:                                            # C++ 抛的都是普通 Exception
        print("RESULT " + json.dumps({"ok": False, "error": f"四面体网格没有划出来：{str(e)[:400]}"}, ensure_ascii=False))
