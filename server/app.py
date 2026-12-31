"""本机服务：界面通过它读写项目、和 AI 对话、看结果。只在本机上监听，并且需要启动时生成的口令。"""
from __future__ import annotations

import asyncio
import base64
import hmac
import json
import os
import re
import secrets
import sys
import tempfile
import threading
import time
import zipfile
from pathlib import Path

from fastapi import FastAPI, File, Form, Request, UploadFile
from fastapi.responses import FileResponse, HTMLResponse, JSONResponse, RedirectResponse, Response, StreamingResponse
from fastapi.staticfiles import StaticFiles

from sim import config, materials, spec
from sim.agent import llm, loop, tools
from sim.config import SimError, read_json
from sim.foam import options, runtime
from sim.mesh import find
from sim.pipeline import Case
from sim.post import report
from sim.post.client import Worker

from . import events, selfcheck
from .project import Store

VERSION = "1.4.0"
TOKEN = os.environ.get("SIM_TOKEN") or secrets.token_urlsafe(24)
WEB = config.ROOT / "web" / "dist"
app = FastAPI(docs_url=None, redoc_url=None, openapi_url=None)
worker = Worker()                                                     # 出图和读结果
voice = Worker("sim.voice", "语音识别", rest=180, first=True)            # 语音输入：用到时才启动，三分钟不用就退出
viewer = Worker()                                                     # 界面拖动视图用，不和 AI 出图抢
store = Store(worker)


# ---------------------------------------------------------------- 安全
@app.middleware("http")
async def guard(req: Request, go):
    """只接受本机窗口的请求：域名必须是本机地址，并且带着口令。防止别的网页借浏览器访问这个服务。"""
    host = (req.headers.get("host") or "").rsplit(":", 1)[0]
    if host not in ("127.0.0.1", "localhost"):
        return Response("拒绝访问", 403)
    o = req.headers.get("origin")
    if o and o not in (f"http://{req.headers['host']}",):
        return Response("拒绝访问", 403)
    if req.url.path == "/open":                                       # 窗口第一次打开：核对口令，写进 cookie
        if not hmac.compare_digest(req.query_params.get("token", ""), TOKEN):
            return Response("拒绝访问", 403)
        r = RedirectResponse("/")
        r.set_cookie("sim", TOKEN, httponly=True, samesite="strict", max_age=30 * 86400)
        return r
    if not hmac.compare_digest(req.cookies.get("sim") or req.headers.get("x-token") or "", TOKEN):
        return Response("请从软件窗口打开", 403)
    r = await go(req)
    r.headers["X-Content-Type-Options"] = "nosniff"
    if req.url.path.startswith("/api"):
        r.headers.setdefault("Cache-Control", "no-store")
    return r


@app.exception_handler(SimError)
async def sim_error(_req, e):
    return JSONResponse({"error": str(e), "code": getattr(e, "code", "")}, 400)


@app.exception_handler(Exception)
async def other_error(_req, e):
    import traceback
    traceback.print_exc()
    return JSONResponse({"error": f"程序内部出错：{type(e).__name__}：{str(e)[:300]}"}, 500)


# ---------------------------------------------------------------- 设置和大模型
def public_settings():
    s = config.settings()
    q = dict(s.get("llm") or {})
    key = q.pop("api_key", "")
    q["has_key"] = bool(key)
    q["key_hint"] = f"…{key[-4:]}" if len(key) > 8 else ""
    return {"llm": q, "mode": s["mode"] if s.get("mode") in loop.MODES else "step", "instructions": s.get("instructions") or "", "author": s.get("author") or "", "cores": s.get("cores"), "ready": bool(q.get("model")), "skipped": bool(s.get("skipped")), "mesher_window": s.get("mesher_window") is not False, "ui": s.get("ui") or {}}


@app.get("/api/state")
def state():
    return {"version": VERSION, "options": options.catalog(), "settings": public_settings(), "projects": store.list(), "data": str(config.DATA), "presets": llm.PRESETS, "modes": loop.MODES, "examples": examples(), "cores": config.cores(), "all_cores": os.cpu_count(), "memory": round(config.memory(), 1), "platform": config.ARCH, "kinds": report.KIND, "words": report.WORDS, "phys": report.PHYS, "bc": spec.BC, "structure_bc": sorted(spec.STRUCT_BC), "flow_bc": sorted(spec.FLOW_BC), "materials": {k: [{q: m.get(q) for q in ("id", "label", "rho", "mu", "cp", "k", "E", "nu", "yield")} for m in v] for k, v in materials.table().items()}}


@app.get("/api/solvers")
def solvers(refresh: bool = False):
    return selfcheck.check(refresh)


def _cfg(d: dict) -> dict:
    """界面传来的大模型设置。没有重新填密钥时，只有接口地址没变才沿用保存过的密钥。"""
    old = config.settings().get("llm") or {}
    q = {k: d.get(k) for k in ("provider", "api", "base_url", "api_key", "model", "vision", "vision_model", "effort", "context") if d.get(k) not in (None, "")}
    q["base_url"] = llm.url(q.get("base_url", ""))
    if not q.get("api_key") and old.get("api_key") and old.get("base_url", "") == q["base_url"] and old.get("api") == q.get("api"):
        q["api_key"] = old["api_key"]
    return q


@app.post("/api/llm/models")
def llm_models(d: dict):
    return {"models": llm.Client(_cfg(d)).models()}


@app.post("/api/llm/test")
def llm_test(d: dict):
    q = _cfg(d)
    if not q.get("model"):
        raise SimError("先选一个模型")
    return llm.check(q)


@app.post("/api/settings")
def settings(d: dict):
    kw = {k: d[k] for k in ("mode", "instructions", "author", "skipped", "cores", "mesher_window") if k in d}
    if "llm" in d:
        kw["llm"] = _cfg(d["llm"])
    if isinstance(d.get("ui"), dict):                                 # 主题、栏宽、上次打开的项目。端口每次都变，不能存在浏览器里
        kw["ui"] = {k: v for k, v in d["ui"].items() if k in ("side", "chat", "theme", "flow", "last", "follow") and isinstance(v, (str, int, float, bool, type(None)))}
    config.save_settings(**kw)
    if set(d) != {"ui"}:
        events.send({"kind": "settings"})
    return public_settings()


# ---------------------------------------------------------------- 电脑里的商业划网格软件
@app.get("/api/meshers")
def meshers(refresh: bool = False):
    return find.scan(refresh)


@app.post("/api/meshers")
def mesher_path(d: dict):
    """用户自己指定一个软件的位置；path 为空就回到自动查找。"""
    k, p = d.get("key"), str(d.get("path") or "").strip()
    if k not in find.PROGRAMS:
        raise SimError("没有这个软件")
    own = {**(config.settings().get("meshers") or {})}
    own.pop(k, None)
    if p:
        if not find.right(k, p):
            raise SimError(f"这个位置里没有找到 {find.PROGRAMS[k][0]}。请选它的安装文件夹，例如 {find.EXAMPLE[k]}")
        own[k] = p
    config.save_settings(meshers=own)
    return find.scan(True)


@app.post("/api/meshers/test")
def mesher_test(d: dict):
    """让电脑里的划网格软件划一个小例子，看接口通不通。"""
    from sim.mesh import trial
    if d.get("key") not in find.PROGRAMS:
        raise SimError("没有这个软件")
    return trial.run(lambda t: events.send({"kind": "mesher", "text": t}), d["key"])


# ---------------------------------------------------------------- 项目
def examples():
    out = []
    for f in sorted((config.ROOT / "examples").glob("*/示例.json")):
        q = read_json(f) or {}
        out.append({"id": f.parent.name, **{k: q.get(k) for k in ("title", "about", "physics", "minutes", "order")}, "image": (f.parent / "图.webp").exists()})
    return sorted(out, key=lambda q: q.get("order") or 99)


@app.get("/api/examples/{name}/image")
def example_image(name: str):
    f = tools.inside(config.ROOT / "examples", f"{name}/图.webp")
    if not f.exists():
        raise SimError("没有图")
    return FileResponse(f, headers={"Cache-Control": "max-age=3600"})


@app.post("/api/examples/{name}")
def example_open(name: str):
    p = store.example(name)
    events.send({"kind": "projects"})
    return p.full()


@app.get("/api/projects")
def projects():
    return store.list()


@app.post("/api/projects")
def create(d: dict):
    p = store.create(d.get("name") or "新项目")
    events.send({"kind": "projects"})
    return p.full()


@app.get("/api/projects/{pid}")
def project(pid: str, brief: bool = False):
    p = store.get(pid)
    return {**p.brief(), **p.shape()} if brief else p.full()


@app.patch("/api/projects/{pid}")
def patch(pid: str, d: dict):
    p = store.get(pid)
    if "name" in d:
        p.save(name=str(d["name"]).strip()[:60] or "未命名", named=True)
    if d.get("mode") in loop.MODES:
        p.save(mode=d["mode"])
    if d.get("active"):
        p.free()
        p.ctx().find(d["active"])
        p.save(active=d["active"])
        p.agent.changes.append(f"切换到方案 {d['active']}")
    events.send({"kind": "projects"})
    return p.full()


@app.delete("/api/projects/{pid}")
def remove(pid: str):
    store.remove(pid)
    try:
        viewer.call("drop", case=config.DATA / pid)
    except SimError:
        pass
    events.send({"kind": "projects"})
    return {}


@app.post("/api/projects/{pid}/chat")
def chat(pid: str, d: dict):
    text = str(d.get("text") or "").strip()
    files = [str(f) for f in d.get("files") or []]
    if not text and not files:
        raise SimError("先写点什么")
    if not public_settings()["ready"]:
        raise SimError("还没有配置大模型，先在设置里填写接口和密钥")
    p = store.get(pid)
    p.chat(text or "看一下我导入的文件", files, d.get("picked"))
    events.send({"kind": "projects"})
    return {}


@app.post("/api/projects/{pid}/stop")
def stop(pid: str):
    store.get(pid).stop()
    return {}


@app.post("/api/projects/{pid}/resume")
def resume(pid: str):
    p = store.get(pid)
    p.free()
    p.agent.resume()
    return {}


@app.post("/api/projects/{pid}/answer")
def answer(pid: str, d: dict):
    store.get(pid).agent.answer(bool(d.get("ok")), str(d.get("text") or ""), d.get("choice") if isinstance(d.get("choice"), dict) else None)
    return {}


@app.post("/api/projects/{pid}/upload")
def upload(pid: str, file: UploadFile = File(...), name: str = Form("")):
    return store.get(pid).upload(name or file.filename or "文件", file.file)


@app.post("/api/projects/{pid}/import")
def import_local(pid: str, d: dict):
    """桌面窗口里用系统对话框选的文件：直接从本机路径复制进项目。"""
    p, out = store.get(pid), []
    for s in d.get("paths") or []:
        f = Path(s).expanduser()
        if not f.is_absolute() or not f.is_file():
            raise SimError(f"找不到文件 {f.name}")
        with open(f, "rb") as h:
            out.append(p.upload(f.name, h))
    return out


@app.get("/api/projects/{pid}/meshers")
def mesher_options(pid: str, refresh: bool = False):
    """划网格之前的选择窗口要显示的内容。"""
    from sim.mesh import choose
    if refresh:
        find.scan(True)
    c = store.get(pid).case()
    return choose.options(c, error=c.state.get("mesh_error") or "")


@app.post("/api/projects/{pid}/act")
def act(pid: str, d: dict):
    """用户直接在界面上做的一步：改参数、改脚本、改设置、划网格、求解、出报告。"""
    p, what = store.get(pid), d.get("what")
    if what == "geometry":
        kw = {k: d[k] for k in ("code", "params") if d.get(k) is not None}
        if not kw:                                                    # 没有改动，按现有脚本和参数重新生成（打开示例时）
            kw = {"code": p.case().script, "params": p.case().params, "quiet": True}
    elif what == "setup":
        if isinstance(d.get("yaml"), str):
            try:
                kw = {"settings": config.from_yaml(d["yaml"]) or {}}
            except Exception as e:
                raise SimError(f"设置的格式不对：{str(e)[:300]}") from None
            if not isinstance(kw["settings"], dict):
                raise SimError("设置要写成“键: 值”的形式")
        else:
            kw = {"changes": d.get("changes") or {}}
    elif what in ("mesh", "solve"):                                   # choice：用户在窗口里选的工具和网格类型
        kw = {"choice": d["choice"]} if isinstance(d.get("choice"), dict) else {}
    elif what == "openfoam":
        kw = {k: d[k] for k in ("set", "files", "edits", "steps", "title", "cores", "time_limit") if d.get(k) is not None}
        if not p.case().free or not kw:
            raise SimError("当前方案不是自由算例")
    elif what == "report":
        o = read_json(p.case().dir / "报告.json", {}) or {}
        kw = {"title": d.get("title") or o.get("title") or p.brief()["name"], "conclusion": d.get("conclusion", o.get("conclusion") or ""), "sections": o.get("sections") or []}
    else:
        raise SimError("没有这个操作")
    p.act(what, **kw)
    return {}


@app.post("/api/projects/{pid}/forget")
def forget(pid: str, d: dict):
    """从报告里拿掉一张图或一张表。"""
    p = store.get(pid)
    c = p.case()
    from sim.post.script import slug
    for folder in (c.dir / "结果" / "图表", c.dir / "结果" / "图片", p.dir / "对比"):
        for f in folder.glob(f"{slug(d.get('title', ''))}.*"):
            config.remove(f)
    p.emit("case")
    return {}


# ---------------------------------------------------------------- 三维数据和结果
def _bin(b: bytes):
    return Response(b, media_type="application/octet-stream")


@app.get("/api/projects/{pid}/geometry.bin")
def geometry_bin(pid: str):
    f = store.get(pid).case().dir / "几何" / "view.bin"
    if not f.exists():
        raise SimError("还没有几何")
    return FileResponse(f, media_type="application/octet-stream")


@app.get("/api/projects/{pid}/mesh.bin")
def mesh_bin(pid: str, axis: int | None = None, at: float = 0.5, side: int = 1):
    c = store.get(pid).case()
    return _bin(viewer.call("mesh", case=c.dir, cut=None if axis is None else {"axis": axis, "at": at, "side": side}))


@app.get("/api/projects/{pid}/step/{name}")
def step_bin(pid: str, name: str, case: str | None = None):
    """划网格某一步的画面（存的时候就压缩过），或者软件自己存的图片。"""
    f = tools.inside(store.get(pid).case(case).dir / "网格" / "过程", name)
    try:
        b = f.read_bytes()                                            # 一次读完：做到一半的画面随时会被新的换掉
    except OSError:
        raise SimError("没有这一步的画面")
    return Response(b, media_type="application/octet-stream", headers={"Content-Encoding": "gzip"}) if f.suffix == ".bin" else Response(b, media_type="image/png" if f.suffix == ".png" else "image/jpeg")


@app.post("/api/projects/{pid}/step/{sid}/image")
async def step_image(pid: str, sid: int, req: Request, case: str | None = None):
    """正在用外面的软件划网格时，界面截下来的它的窗口。"""
    from sim.mesh import trace
    if int(req.headers.get("content-length") or 0) > 8 << 20:
        raise SimError("图片太大")
    return {"ok": trace.attach(store.get(pid).case(case).dir, sid, await req.body())}


@app.post("/api/projects/{pid}/view")
def view(pid: str, d: dict):
    return _bin(viewer.call("view", case=store.get(pid).case().dir, view={**d, "frame": d.get("time")}))


@app.get("/api/projects/{pid}/result")
def result(pid: str):
    c = store.get(pid).case()
    if not c.run_info:
        raise SimError("还没有计算结果")
    return {**viewer.call("open", case=c.dir), "views": viewer.call("views", case=c.dir)["views"], "summary": viewer.call("summary", case=c.dir)}


@app.get("/api/projects/{pid}/summary")
def summary(pid: str, time: float | None = None):
    return viewer.call("summary", case=store.get(pid).case().dir, frame=None if time is None else int(time))


@app.post("/api/projects/{pid}/probe")
def probe(pid: str, d: dict):
    return viewer.call("probe", case=store.get(pid).case().dir, points=d["points"], fields=d.get("fields"), frame=d.get("time"))


@app.post("/api/projects/{pid}/line")
def line(pid: str, d: dict):
    return viewer.call("line", case=store.get(pid).case().dir, field=d["field"], a=d["a"], b=d["b"], n=d.get("n", 200), frame=d.get("time"))


@app.post("/api/projects/{pid}/plot")
def plot(pid: str, d: dict):
    """一张曲线图或报表。full 时给全部数据点（存 CSV 用）。"""
    return viewer.call("plot", case=store.get(pid).case().dir, plot=d["plot"], full=bool(d.get("full")))


@app.post("/api/projects/{pid}/define")
def define(pid: str, d: dict):
    """用公式定义一个新的量，返回更新后的场清单。"""
    return viewer.call("define", case=store.get(pid).case().dir, name=str(d.get("name") or ""), expr=str(d.get("expr") or ""), label=str(d.get("label") or ""), unit=str(d.get("unit") or ""), remove=bool(d.get("remove")))


@app.post("/api/projects/{pid}/reference")
def reference(pid: str, d: dict):
    """改参考速度、密度、长度、温度（null 是恢复自动），返回更新后的场清单。"""
    return viewer.call("reference", case=store.get(pid).case().dir, values={k: d[k] for k in ("velocity", "density", "length", "temperature") if k in d})


@app.post("/api/projects/{pid}/keep")
def keep(pid: str, d: dict):
    """把图和表放进报告。"""
    from sim.post import script
    p = store.get(pid)
    for x in d["items"]:
        x = {k: v for k, v in x.items() if k in ("type", "title", "kind", "x", "y", "series", "refs", "note", "categories", "edges", "columns", "rows")}
        if x.get("type") not in ("chart", "table") or not str(x.get("title") or "").strip():
            raise SimError("图表要有标题")
        script.store(p.case().dir / "结果" / "图表", x)
    p.emit("case")
    return {}


@app.get("/api/projects/{pid}/history")
def history(pid: str):
    return store.get(pid).curves()


@app.get("/api/projects/{pid}/log")
def log(pid: str, name: str = "", lines: int = 200):
    """求解器的屏幕输出。"""
    d = store.get(pid).case().dir
    fs = sorted([f for g in ("计算/log.*", "计算/*/log.*", "网格/log.*", "网格/*/log.*") for f in d.glob(g)], key=lambda f: -f.stat().st_mtime)
    f = next((f for f in fs if f.relative_to(d).as_posix() == name), fs[0] if fs else None)
    text = ""
    if f:
        with open(f, "rb") as h:
            h.seek(max(f.stat().st_size - 400_000, 0))
            text = "\n".join(h.read().decode("utf-8", "replace").splitlines()[-max(1, min(lines, 5000)):])
    return {"names": [f.relative_to(d).as_posix() for f in fs], "name": f.relative_to(d).as_posix() if f else "", "text": text}


# ---------------------------------------------------------------- 文件、报告、导出
@app.get("/api/projects/{pid}/files")
def files(pid: str):
    return store.get(pid).tree()


@app.get("/api/projects/{pid}/file")
def file(pid: str, path: str, download: bool = False):
    f = store.get(pid).file(path)
    if f.is_dir():
        raise SimError("这是文件夹")
    if download:
        return FileResponse(f, filename=f.name)
    k = f.suffix.lower()
    if k == ".html":                                                  # 报告只在沙箱框架里显示
        return HTMLResponse(f.read_text(encoding="utf-8"), headers={"Content-Security-Policy": "sandbox allow-scripts allow-downloads allow-modals; default-src 'none'; style-src 'unsafe-inline'; script-src 'unsafe-inline'; img-src data: blob:"})
    if k in tools.IMAGE:
        return FileResponse(f, headers={"Cache-Control": "max-age=60"})
    if f.stat().st_size > 3_000_000:
        return Response(f.open("rb").read(200_000).decode("utf-8", "replace") + "\n…（文件较大，只显示开头）", media_type="text/plain; charset=utf-8")
    b = f.read_bytes()
    if b"\0" in b[:4000]:
        raise SimError("二进制文件，不能直接显示")
    return Response(b, media_type="text/plain; charset=utf-8")


@app.post("/api/projects/{pid}/reveal")
def reveal(pid: str, d: dict):
    """返回真实路径，桌面外壳用来在访达或资源管理器里显示。"""
    return {"path": str(store.get(pid).file(d.get("path") or ""))}


@app.post("/api/projects/{pid}/export")
def export(pid: str, d: dict):
    """把结果、几何、图片、整个项目导出到用户选的文件夹；没有给位置就打成 zip 下载。"""
    p = store.get(pid)
    c, what = p.case(), d.get("what") or []
    name = re.sub(r"[\\/:*?\"<>|]+", "_", p.brief()["name"]).strip(". ") or "导出"
    to = Path(d["to"]) if d.get("to") else None
    if to and not to.is_dir():
        raise SimError("保存位置不存在")
    tmp = Path(tempfile.mkdtemp(prefix="sim-export-"))
    out = (to or tmp) / f"{name}{'' if c.name == 'main' else '_' + c.name}"
    k = 1
    while out.exists():
        k += 1
        out = out.with_name(f"{name}_{k}")
    out.mkdir(parents=True)
    import shutil
    try:
        for w in what:
            if w in ("vtk", "csv", "case") and not c.run_info:
                raise SimError("还没有计算结果，这一项不能导出")
            if w in ("vtk", "csv", "case"):
                viewer.call("export", case=c.dir, to=out, what=[w], frame=d.get("time"), timeout=1800)
            elif w in ("step", "stl"):
                _geometry_export(c, out, w)
            elif w == "report":
                if not (c.dir / "报告.html").exists():
                    raise SimError("还没有报告，先生成报告")
                shutil.copy2(c.dir / "报告.html", out / "报告.html")
            elif w == "pictures":
                for q in ("图表", "图片"):
                    if (c.dir / "结果" / q).exists():
                        shutil.copytree(c.dir / "结果" / q, out / q, dirs_exist_ok=True, ignore=shutil.ignore_patterns("*.json"))
            elif w == "project":
                shutil.copytree(p.dir, out / "项目", ignore=shutil.ignore_patterns("processor*", "*.tmp"))
            else:
                raise SimError(f"不认识的导出内容 {w}")
        n = [f for f in out.rglob("*") if f.is_file()]
        if not n:
            raise SimError("没有可以导出的内容")
        if to:
            return {"path": str(out), "count": len(n), "size": sum(f.stat().st_size for f in n)}
        z = tmp / f"{name}.zip"
        with zipfile.ZipFile(z, "w", zipfile.ZIP_DEFLATED, compresslevel=5) as h:
            for f in n:
                h.write(f, f.relative_to(out.parent))
        _exports[(key := secrets.token_urlsafe(12))] = z
        return {"download": f"/api/export/{key}", "name": z.name, "count": len(n), "size": z.stat().st_size}
    except Exception:
        config.remove(out)
        raise


_exports: dict = {}


@app.get("/api/export/{key}")
def export_file(key: str):
    f = _exports.get(key)
    if not f or not f.exists():
        raise SimError("导出文件已经清理，请重新导出")
    return FileResponse(f, filename=f.name)


def _geometry_export(c: Case, out: Path, kind: str):
    import shutil
    if kind == "step":
        f = c.dir / "几何" / "model.step"
        if not f.exists():
            raise SimError("这个几何来自三角网格，没有 STEP 数据，请导出 STL")
        shutil.copy2(f, out / "几何.step")
        return
    import numpy as np
    d, info = config.npz(c.dir / "几何" / "surface.npz"), c.info
    P, T, F = d["points"], d["tris"], d["face"]
    for b in info["bodies"]:
        ids = [f["id"] for f in info["faces"] if b["name"] in f["bodies"]]
        t = P[T[np.isin(F, ids)]].astype("<f4")
        if not len(t):
            continue
        n = np.cross(t[:, 1] - t[:, 0], t[:, 2] - t[:, 0])
        n /= np.maximum(np.linalg.norm(n, axis=1, keepdims=True), 1e-30)
        r = np.zeros(len(t), dtype=[("n", "<f4", 3), ("v", "<f4", (3, 3)), ("a", "<u2")])
        r["n"], r["v"] = n, t
        with open(out / f"{b['name']}.stl", "wb") as h:
            h.write(b"binary STL".ljust(80) + np.uint32(len(t)).tobytes() + r.tobytes())


# ---------------------------------------------------------------- 语音输入
@app.post("/api/voice/ready")
def voice_ready():
    """提前读入识别模型。"""
    return voice.call("ready", timeout=180)


@app.post("/api/voice")
async def voice_hear(request: Request, last: int = 0):
    """把一段声音（16 kHz、16 位、单声道）转成文字：{text 已经说完的, cut 用掉多少采样, live 还在说的}。"""
    b = await request.body()
    if len(b) > 16000 * 2 * 120:
        raise SimError("这一段声音太长")
    return await asyncio.to_thread(voice.call, "hear", timeout=120, pcm=base64.b64encode(b).decode(), last=bool(last))


@app.get("/mic.js")
def mic():
    return FileResponse(WEB / "mic.js", media_type="text/javascript")


@app.get("/api/events")
async def event_stream():
    return StreamingResponse(events.stream(), media_type="text/event-stream", headers={"Cache-Control": "no-store", "X-Accel-Buffering": "no"})


@app.get("/")
def index():
    f = WEB / "index.html"
    if not f.exists():
        return HTMLResponse("<p>界面文件缺失</p>", 500)
    return HTMLResponse(f.read_text(encoding="utf-8"), headers={"Cache-Control": "no-store", "Content-Security-Policy": "default-src 'self'; style-src 'self' 'unsafe-inline'; img-src 'self' data: blob:; connect-src 'self'; frame-src 'self'; worker-src 'self' blob:; object-src 'none'; base-uri 'none'; form-action 'none'"})


if WEB.exists():
    app.mount("/assets", StaticFiles(directory=WEB / "assets"), name="assets")


# ---------------------------------------------------------------- 启动
def parent_watch():
    """主窗口退出（或者崩溃）以后，后台服务和正在跑的求解器也跟着结束。"""
    if not os.environ.get("SIM_PARENT"):
        return

    def watch():
        try:                                                          # 主窗口一直开着这根管道，断开就是退出了
            if config.WIN:                                            # 不能一直等在读取上：Windows 上这时别的线程第一次加载动态库会一起卡死，所以隔一会儿看一眼
                import _winapi
                import msvcrt
                h = msvcrt.get_osfhandle(0)
                while True:
                    _winapi.PeekNamedPipe(h, 0)                       # 断开时报错
                    time.sleep(0.5)
            while sys.stdin.buffer.read(1024):
                pass
        except (OSError, ValueError):
            pass
        shutdown()
        os._exit(0)
    threading.Thread(target=watch, daemon=True).start()


def shutdown():
    for p in list(store.open.values()):
        p.stop()
    t = time.time()
    while time.time() - t < 6 and any(p.agent.busy or p.running for p in store.open.values()):
        time.sleep(0.1)
    worker.close()
    viewer.close()
    voice.close()


def main():
    import socket

    import uvicorn
    s = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    if config.WIN:
        from . import windows
        windows.prepare()
        s.setsockopt(socket.SOL_SOCKET, socket.SO_EXCLUSIVEADDRUSE, 1)
    else:
        s.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
    s.bind(("127.0.0.1", int(os.environ.get("SIM_PORT") or 0)))
    s.listen(256)                                                     # 先开始监听再报端口，窗口马上连过来也不会被拒绝
    parent_watch()
    print(json.dumps({"port": s.getsockname()[1], "token": None if os.environ.get("SIM_TOKEN") else TOKEN}), flush=True)
    threading.Thread(target=find.scan, daemon=True).start()          # 先扫描一遍装了哪些商业划网格软件，划网格时窗口马上就能打开
    cfg = uvicorn.Config(app, log_level="warning", access_log=False, timeout_graceful_shutdown=3)
    try:
        uvicorn.Server(cfg).run(sockets=[s])
    finally:
        shutdown()


if __name__ == "__main__":
    main()
