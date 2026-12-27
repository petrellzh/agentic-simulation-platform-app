"""离屏出图（PNG）：给 AI 看结果和几何，也给报告配图。必须在进程的主线程里调用（macOS 的要求）。"""
from __future__ import annotations

import json
import math
import os
from functools import lru_cache
from pathlib import Path

import numpy as np

from ..config import SimError

VIEWS = {"iso": ((1, -1.3, 0.8), (0, 0, 1)), "iso2": ((-1, -1.3, 0.8), (0, 0, 1)), "+x": ((1, 0, 0), (0, 0, 1)), "-x": ((-1, 0, 0), (0, 0, 1)), "+y": ((0, 1, 0), (0, 0, 1)), "-y": ((0, -1, 0), (0, 0, 1)), "+z": ((0, 0, 1), (0, 1, 0)), "-z": ((0, 0, -1), (0, 1, 0))}
PARTS2 = ["#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac", "#008a17", "#6a4ce2", "#ec4647"]      # 线条的分类色
PARTS = ["#8fa3b5", "#e39a6b", "#6cc0ab", "#e3bd62", "#d998b8", "#7fb07f", "#a294d6", "#dd8585"]      # 部件和面的底色：柔和的分类色


@lru_cache
def maps():
    return json.loads((Path(__file__).with_name("colormaps.json")).read_text(encoding="utf-8"))


def cmap(name):
    from matplotlib.colors import LinearSegmentedColormap
    return LinearSegmentedColormap.from_list(name, maps()[name]["stops"], 256)


def stretch(meta) -> float:
    """细长的二维图（长宽比超过 8）把短的方向拉大，不然只看得到一条线。返回放大倍数，1 表示不拉。"""
    if meta["dim"] == "3d":
        return 1.0
    e = np.maximum(np.ptp(np.array(meta["bbox"], float), axis=0)[:2], 1e-12)
    a = e[0] / e[1]
    k = a / 5 if a > 8 else a * 5 if a < 1 / 8 else 1.0
    return float(f"{k:.1g}") if k >= 1 else 1 / float(f"{1 / k:.1g}")


def draw(meta: dict, arr: dict, size=None, view=None, zoom=None, clim=None, colors=None, scale=None, bar=True, labels=True, only=None) -> bytes:
    """meta、arr 是 view / geometry / mesh 视图的内容。
    view  "iso"（默认）、"+x"、"-y" 这样的方向，或 {"from": 相机位置, "to": 看向的点, "up": [0,0,1]}
    zoom  {"center": [x, y(, z)], "size": 视野高度}，只看局部
    only  几何图里只突出这些面
    scale 变形放大倍数"""
    import pyvista as pv
    pv.OFF_SCREEN = True
    two = meta["dim"] != "3d"
    P = np.array(arr["position"], float)
    sy = 1.0 if zoom else stretch(meta)
    if sy != 1:                                                       # 只拉 y 方向
        K = np.array([1, sy, 1.0])
        meta = {**meta, "bbox": (np.array(meta["bbox"], float) * K).tolist()}
        arr = {**arr, **{k: np.asarray(arr[k], float) * K for k in ("line_position", "band_position", "arrow_position", "arrow_vector", "point_position", "disp") if k in arr}}
        P = P * K
    if scale is None:
        scale = meta.get("auto_scale", 1.0)
    if "disp" in arr:
        P = P + scale * np.array(arr["disp"], float)
    lo, hi = np.array(meta["bbox"], float)
    ext = np.maximum(hi - lo, 1e-9)
    if size is None:
        w = 1200
        a = ext[1] / ext[0] if two and not zoom else 0.62
        size = (w, int(np.clip(w * a + 90, 330, 1000)))
    side = 124 if bar and not two and meta["kind"] == "result" and meta.get("field") else 0       # 右边留给色标，不压在模型上
    size = (size[0] - side, size[1])
    p = pv.Plotter(off_screen=True, window_size=size, lighting="light kit" if not two else "none")
    try:
        p.background_color = "white"
        g, T = np.asarray(arr["group" if "group" in arr else "face"]).astype(int), np.asarray(arr["index"]).astype(int).reshape(-1, 3)
        V = np.asarray(arr["value"], float) if "value" in arr else None
        rng = limits(meta, clim)
        cm = cmap(colors or meta.get("cmap") or "viridis")
        kw = dict(cmap=cm, clim=rng, show_scalar_bar=False, ambient=0.42, diffuse=0.62, specular=0.0)
        groups = meta.get("groups") or []
        tg = g[T[:, 0]] if len(T) else np.zeros(0, int)
        op = meta.get("opacity", 1.0)
        hide = np.zeros(len(P), bool)
        used = []
        tint = {}
        if meta["kind"] == "geometry":
            used = _geometry(p, meta, P, T, tg, two, only, labels)
        else:
            cutting = any(x.get("inside") for x in groups)            # 剖开看网格时，只画剖面和固体，外框不画
            if meta["kind"] == "mesh":
                key = [x.get("region") or x["name"] if cutting else x["name"] for x in groups]      # 剖开时按部件上色，不剖时按面上色
                tint = {n: PARTS[i % 8] for i, n in enumerate(dict.fromkeys(key))}
            for k, x in enumerate(groups):
                m = tg == k
                if cutting and not x.get("inside") and (_box(P[T[m]], lo, hi) or x.get("kind") == "fluid" and "_to_" in x["name"]):   # 接触面两边各有一份，只画固体那份
                    hide[np.unique(T[m])] = True
                    continue
                if not m.any():
                    continue
                f = np.c_[np.full(m.sum(), 3), T[m]].ravel()
                q = pv.PolyData(P, f)
                o = op if x.get("kind") == "surface" else 1.0
                if V is not None and x.get("colored"):
                    q.point_data["v"] = V
                    p.add_mesh(q, scalars="v", opacity=o, lighting=not two and x.get("kind") != "slice", nan_color="#c9ced3", smooth_shading=False, **kw)
                else:
                    c = tint[key[k]] if tint else "#c9ced3"
                    p.add_mesh(q, color=c, opacity=o, lighting=not two, smooth_shading=False, **(dict(ambient=0.55, diffuse=0.5, specular=0.0) if tint else {}))
                    if tint:
                        used.append((key[k], c))
        edge = None
        if "lines" in arr and len(arr["lines"]) and not (two and meta["kind"] == "geometry"):
            L = np.asarray(arr["lines"], float if meta["kind"] == "geometry" else int)
            if meta["kind"] == "geometry":
                p.add_mesh(pv.PolyData(L.reshape(-1, 3), lines=np.c_[np.full(len(L) // 2, 2), np.arange(len(L)).reshape(-1, 2)].ravel()), color="#2b3138", line_width=1.2)
            else:
                full = meta["kind"] == "mesh"
                L = L[~hide[L].any(1)]
                edge = pv.PolyData(np.array(P, float), lines=np.c_[np.full(len(L), 2), L].ravel())
                p.add_mesh(edge, color="#2b3138", line_width=0.6 if full else 1.2, opacity=1.0 if full else 0.75)
        if "line_position" in arr:
            X, n = np.array(arr["line_position"], float), np.asarray(arr["line_count"]).astype(int)
            s = np.r_[0, np.cumsum(n)]
            q = pv.PolyData(X, lines=np.concatenate([np.r_[k, np.arange(a, a + k)] for a, k in zip(s, n)]))
            v = np.asarray(arr["line_value"], float)
            if np.isfinite(v).any():
                q.point_data["v"] = v
                p.add_mesh(q, scalars="v", line_width=2.2, lighting=False, **{k: v for k, v in kw.items() if k not in ("ambient", "diffuse", "specular")})
            else:
                p.add_mesh(q, color="#2b3138", line_width=1.6)
        if "band_position" in arr:                                    # 二维里只在壁面上有的量：沿壁面的彩色粗线
            X, n = np.array(arr["band_position"], float), np.asarray(arr["band_count"]).astype(int)
            s = np.r_[0, np.cumsum(n)]
            q = pv.PolyData(X, lines=np.concatenate([np.r_[k, np.arange(a, a + k)] for a, k in zip(s, n)]))
            q.point_data["v"] = np.asarray(arr["band_value"], float)
            p.add_mesh(q, scalars="v", line_width=9, lighting=False, **{k: v for k, v in kw.items() if k not in ("ambient", "diffuse", "specular")})
        if "arrow_position" in arr and len(arr["arrow_position"]):
            U = np.asarray(arr["arrow_vector"], float)
            q = pv.PolyData(np.array(arr["arrow_position"], float))
            m = np.linalg.norm(U, axis=1)
            q["d"] = U / max(m.max(), 1e-300) * meta["arrow_spacing"] * 1.1
            p.add_mesh(q.glyph(orient="d", scale="d", factor=1.0, geom=pv.Arrow(tip_length=0.3, tip_radius=0.14, shaft_radius=0.045)), color="#20262c", lighting=False)
        if "point_position" in arr and len(arr["point_position"]):
            q = pv.PolyData(np.array(arr["point_position"], float))
            v, d = np.asarray(arr["point_value"], float), np.asarray(arr["point_size"], float)
            c = dict(scalars="v", **{k: x for k, x in kw.items() if k not in ("ambient", "diffuse", "specular")}) if np.isfinite(v).any() else dict(color="#257de0")
            q["v"] = v
            if len(d) <= 8000 and np.nanmax(d) > 0.004 * np.linalg.norm(ext):   # 颗粒够大就按真实大小画成球
                q["d"] = d
                p.add_mesh(q.glyph(scale="d", orient=False, factor=1.0, geom=pv.Sphere(radius=0.5, theta_resolution=10, phi_resolution=10)), lighting=True, **c)
            else:
                p.add_mesh(q, style="points", point_size=float(np.clip(500 / max(len(d), 1) ** 0.5, 2.5, 9)), render_points_as_spheres=True, lighting=False, **c)
        _camera(p, meta, view, zoom, two, lo, hi, P)
        if edge is not None and not two:                              # 线和面重合时深度分不出先后，线会断断续续：沿视线朝镜头挪一点，画面上的位置不变
            edge.points = edge.points + (np.array(p.camera.position) - edge.points) * 1e-3
        if labels:
            p.add_axes(line_width=2, color="#20262c", viewport=(0, 0, 0.14, 0.14 * size[0] / size[1]))
        img = p.screenshot(None, return_img=True)
    finally:
        p.close()
    if labels and (len(dict(used)) > 1 if meta["kind"] == "mesh" else used and not two):    # 二维几何的边都直接标了名字，不用再放图例
        img = _legend(img, list(dict(used).items())[:16])
    if bar and meta["kind"] == "result" and meta.get("field"):
        if side:
            img = np.concatenate([img[:, :, :3], np.full((img.shape[0], side, 3), 255, img.dtype)], 1)
        img = _bar(img, cm, rng, meta, two)
    import io

    from PIL import Image
    if not bar and not labels:                                        # 报告配图：裁掉四周的白边
        m = (img[:, :, :3] < 250).any(2)
        y, x = np.flatnonzero(m.any(1)), np.flatnonzero(m.any(0))
        if len(y) and len(x):
            img = img[max(y[0] - 12, 0):y[-1] + 13, max(x[0] - 12, 0):x[-1] + 13]
    b = io.BytesIO()
    Image.fromarray(img).save(b, "PNG", optimize=True)
    return b.getvalue()


def _box(Q, lo, hi):
    """这批三角形是不是都贴在外框的平面上。"""
    if not len(Q):
        return False
    t = 1e-4 * np.linalg.norm(hi - lo)
    Q = Q.reshape(-1, 3)
    return bool(((np.abs(Q - lo) < t) | (np.abs(Q - hi) < t)).any(1).all())


@lru_cache(maxsize=8)
def _font(size):
    """(字体, 有没有中文)。各个系统、各个版本自带的中文字体不一样，依次试。"""
    import matplotlib
    from PIL import ImageFont
    S = "/System/Library/Fonts/"
    for f in (S + "PingFang.ttc", S + "Hiragino Sans GB.ttc", S + "STHeiti Medium.ttc", S + "STHeiti Light.ttc", S + "Supplemental/Arial Unicode.ttf", "/Library/Fonts/Arial Unicode.ttf",
              *(f"{os.environ.get('SystemRoot', 'C:/Windows')}/Fonts/{n}" for n in ("msyh.ttc", "msyh.ttf", "Deng.ttf", "simhei.ttf", "simsun.ttc")),
              "/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc", "/usr/share/fonts/truetype/wqy/wqy-microhei.ttc"):
        try:
            q = ImageFont.truetype(f, size)
            if q.getmask("温").getbbox() and bytes(q.getmask("温")) != bytes(q.getmask("度")):
                return q, True
        except Exception:                                             # 没有这个文件，或者读不了
            continue
    return ImageFont.truetype(f"{matplotlib.get_data_path()}/fonts/ttf/DejaVuSans.ttf", size), False


def limits(meta, clim=None) -> list:
    """颜色范围。处处一样、只差在舍入时放宽一点，不把舍入误差画成颜色。"""
    a, b = clim or meta.get("clim") or meta.get("shown") or [0, 1]
    return [a, b] if b - a > 1e-6 * max(abs(a), abs(b)) else [a - 1e-3 * (abs(a) or 1), b + 1e-3 * (abs(b) or 1)]


def marks(lo, hi, n=4) -> list:
    """色标上五个数的文字：至少 n 位，相邻两个分不开就加位数。"""
    d = (hi - lo) / 4
    if d > 0:
        n = min(8, max(n, math.ceil(math.log10(max(abs(lo), abs(hi)) / d) + 1.3)))
    return [f"{v:.0f}" if "e+" in f"{v:.{n}g}" and abs(v) < 1e6 else f"{v:.{n}g}" for v in np.linspace(lo, hi, 5)]


def _bar(img, cm, rng, meta, two):
    """色标：三维图放右边竖着，二维图放下面横着。"""
    from PIL import Image, ImageDraw
    font, cn = _font(17)
    im = Image.fromarray(np.ascontiguousarray(img[:, :, :3]))
    d = ImageDraw.Draw(im)
    W, H = im.size
    u = meta.get("field_unit") or ""
    name = (meta["label"] if cn else meta["field"]) + (f" [{u if cn else u.replace('℃', '°C')}]" if u else "")
    ramp = (cm(np.linspace(0, 1, 256))[:, :3] * 255).astype(np.uint8)
    ink, tick = "#20262c", marks(*rng)
    if two:
        w, h, x, y = int(W * 0.42), 14, int(W * 0.29), H - 66
        im.paste(Image.fromarray(np.repeat(ramp[None], h, 0)).resize((w, h)), (x, y))
        for i, t in enumerate(tick):
            d.text((x + w * i / 4, y + h + 3), t, font=font, fill=ink, anchor="ma")
        d.text((x + w / 2, y + h + 25), name, font=font, fill=ink, anchor="ma")
    else:
        w, h = 18, int(H * 0.52)
        x, y = W - 98, int(H * 0.24)
        im.paste(Image.fromarray(np.repeat(ramp[::-1][:, None], w, 1)).resize((w, h)), (x, y))
        for i, t in enumerate(tick):
            d.text((x + w + 7, y + h * (1 - i / 4)), t, font=font, fill=ink, anchor="lm")
        d.text((min(x + w / 2, W - 10 - d.textlength(name, font=font) / 2), y - 16), name, font=font, fill=ink, anchor="md")
    return np.asarray(im)


def _legend(img, items):
    """右上角的图例：色块表示颜色，文字用深色。"""
    from PIL import Image, ImageDraw
    font = _font(17)[0]
    im = Image.fromarray(np.ascontiguousarray(img[:, :, :3]))
    d = ImageDraw.Draw(im, "RGBA")
    w, h = max(d.textlength(n, font=font) for n, _ in items) + 44, 26 * len(items) + 10
    x, y = im.width - w - 14, 12
    d.rounded_rectangle((x, y, x + w, y + h), 8, fill=(255, 255, 255, 225), outline=(40, 50, 55, 40))
    for k, (n, c) in enumerate(items):
        t = y + 7 + 26 * k
        d.rounded_rectangle((x + 10, t + 4, x + 25, t + 19), 3, fill=c)
        d.text((x + 33, t + 1), n, font=font, fill="#2b3538")
    return np.asarray(im)


def _geometry(p, meta, P, T, tg, two, only, labels):
    """几何：每个面名一种颜色，标上名字。流体域的外边界画成半透明，免得挡住里面的物体。"""
    import pyvista as pv
    faces, lo, hi = meta["faces"], np.array(meta["bbox"][0]), np.array(meta["bbox"][1])
    tol = 1e-4 * np.linalg.norm(hi - lo)
    names = [f["name"] for f in faces]
    fluid = {b["name"] for b in meta["bodies"] if b["kind"] == "fluid"}
    used, at = [], {}
    if two:
        for k, b in enumerate(meta["bodies"]):
            ids = [f["id"] for f in faces if b["name"] in f["bodies"] and abs(f["normal"][2]) > 0.99]
            m = np.isin(tg, ids)
            if m.any():
                p.add_mesh(pv.PolyData(P[:, :3] * [1, 1, 0], np.c_[np.full(m.sum(), 3), T[m]].ravel()), color="#e4edf5" if b["name"] in fluid else "#d9d4cc", lighting=False)
        u = [n for n in dict.fromkeys(names) if n not in ("front_back", "front", "back", "axis")]
        for k, n in enumerate(u):
            m = np.isin(tg, [f["id"] for f in faces if f["name"] == n])
            e = np.sort(np.r_[T[m][:, [0, 1]], T[m][:, [1, 2]], T[m][:, [2, 0]]], axis=1)
            z = P[:, 2] > hi[2] - tol if meta["dim"] == "2d" else np.ones(len(P), bool)
            e = np.unique(e[z[e].all(1) & (np.linalg.norm((P[e[:, 0]] - P[e[:, 1]])[:, :2], axis=1) > 1e-3 * tol)], axis=0)
            if len(e):
                p.add_mesh(pv.PolyData(P * [1, 1, 0] + [0, 0, tol], lines=np.c_[np.full(len(e), 2), e].ravel()), color=PARTS2[k % 8], line_width=4 if not only or n in only else 1.5, lighting=False)
                L = np.linalg.norm((P[e[:, 0]] - P[e[:, 1]])[:, :2], axis=1)
                at[n] = P[e[L.argmax()]].mean(0) * [1, 1, 0]
                used.append((n, PARTS2[k % 8]))
    else:
        solid = len(fluid) < len(meta["bodies"])
        u = sorted(set(names))
        for k, n in enumerate(u):
            for clear in (False, True):                               # 贴着计算域外框的流体面画成半透明
                ids = [f["id"] for f in faces if f["name"] == n and clear == (set(f["bodies"]) <= fluid and (solid or f["kind"] == "plane") and any(abs(f["bbox"][0][a] - f["bbox"][1][a]) < tol and min(abs(f["center"][a] - lo[a]), abs(f["center"][a] - hi[a])) < tol for a in range(3)))]
                m = np.isin(tg, ids)
                if not m.any():
                    continue
                q = pv.PolyData(P, np.c_[np.full(m.sum(), 3), T[m]].ravel())
                dim = only and n not in only
                p.add_mesh(q, color=PARTS[k % 8] if not dim else "#d5d9dd", opacity=0.13 if clear else 0.25 if dim else 1.0, lighting=not clear, ambient=0.35, diffuse=0.7)
                used.append((n, PARTS[k % 8]))
            f = max((f for f in faces if f["name"] == n), key=lambda f: f["area"])
            m = tg == f["id"]
            at[n] = P[T[m]].mean(1)[np.linalg.norm(P[T[m]].mean(1) - f["center"], axis=1).argmin()] if m.any() else np.array(f["center"])
    if labels and at:
        show = {n: x for n, x in at.items() if not only or n in only}
        p.add_point_labels(np.array(list(show.values())), list(show), font_size=15, text_color="#14181c", shape_color="white", shape_opacity=0.75, show_points=False, always_visible=True, margin=3)
    return list(dict(used).items())


def _camera(p, meta, view, zoom, two, lo, hi, P):
    c, L = (lo + hi) / 2, float(np.linalg.norm(hi - lo))
    if two:
        if zoom:
            c = np.r_[np.array(zoom["center"], float), 0, 0][:3]
        w, h = p.window_size
        geo = meta["kind"] == "geometry"                              # 几何图的边上有名字，四周多留一点；结果图下面要放色标
        s = zoom["size"] / 2 if zoom else max((hi - lo)[1] / 2 * h / max(h - 90, 50), (hi - lo)[0] / 2 * h / (w - 90 if geo else w)) * 1.03
        dy = 0 if zoom or geo else 40 / h * 2 * s
        p.camera_position = [(c[0], c[1] - dy, 10 * L + 1), (c[0], c[1] - dy, 0), (0, 1, 0)]
        p.enable_parallel_projection()
        p.camera.parallel_scale = s
        return
    if isinstance(view, dict):
        p.camera_position = [tuple(view["from"]), tuple(view.get("to", c)), tuple(view.get("up", (0, 0, 1)))]
        return
    v = VIEWS.get(str(view or "iso").lower())
    if v is None:
        raise SimError(f"view 可以是 {'、'.join(VIEWS)}，或 {{\"from\": 相机位置, \"to\": 目标点}}")
    d = np.array(v[0], float) / np.linalg.norm(v[0])
    if zoom:
        z = np.array(zoom["center"], float)
        p.camera_position = [tuple(z + d * float(zoom["size"]) * 1.9), tuple(z), v[1]]
    else:
        p.camera_position = [tuple(q) for q in _fit(P if len(P) else np.array([lo, hi]), c, d, np.array(v[1], float), p.window_size, p.camera.view_angle)] + [v[1]]
    p.reset_camera_clipping_range()


def _fit(P, c, d, up, size, angle, margin=1.1):
    """从 d 方向看过去，正好把所有点放进画面的相机位置和目标点。"""
    P = np.asarray(P, float)[:: max(1, len(P) // 200_000)]
    x = np.cross(up, d)
    x /= np.linalg.norm(x)
    y = np.cross(d, x)
    ty = math.tan(math.radians(angle) / 2)
    tx = ty * size[0] / size[1]
    c, D = np.array(c, float), 1.0
    for _ in range(4):
        q = P - c
        u, v, w = q @ x, q @ y, q @ d                                 # w：朝向相机的距离
        D = max(float((np.abs(u) * margin / tx + w).max()), float((np.abs(v) * margin / ty + w).max()), 1e-9)
        a, b = u / (D - w), v / (D - w)                               # 投影后左右、上下不对称就挪一下中心
        c = c + (x * (a.max() + a.min()) + y * (b.max() + b.min())) / 2 * D
    q = P - c
    D = max(float((np.abs(q @ x) * margin / tx + q @ d).max()), float((np.abs(q @ y) * margin / ty + q @ d).max()), 1e-9)
    return c + d * D, c
