"""项目：一个文件夹就是一个项目，里面有对话、几何、设置、网格、结果和报告。"""
from __future__ import annotations

import json
import re
import shutil
import threading
import time
from pathlib import Path

from sim import config
from sim.agent import tools
from sim.agent.loop import Agent
from sim.config import MAC, WIN, SimError, read_json, to_yaml, write_json
from sim.foam import free, options, panel, runtime
from sim.foam.case import methods
from sim.pipeline import Case
from sim.post import curves
from sim.post.report import KIND, WORDS, saved

from . import events

HIDE = ("processor", ".", "图片", "分析")


def folder_name(name: str) -> str:
    s = re.sub(r"[\\/:*?\"<>|\r\n\t]+", " ", name).strip(" .")
    s = " ".join(s.split())[:40].strip(" .") or "新项目"
    return "_" + s if re.fullmatch(r"(?i)(con|prn|aux|nul|com\d|lpt\d)(\..*)?", s) else s      # Windows 的保留名


PATHS = {"numerics": "求解方法", "numerics.solver": "求解器", "numerics.flux": "通量格式", "numerics.algorithm": "压力速度耦合", "numerics.gradient": "梯度", "numerics.limiter": "梯度限制器", "numerics.convection": "动量方程的对流", "numerics.turbulence_convection": "湍流方程的对流", "numerics.energy_convection": "能量方程的对流",
         "numerics.normal": "非正交修正", "numerics.time_scheme": "时间格式", "numerics.outer": "每步外迭代次数", "numerics.correctors": "压力修正次数", "numerics.non_orthogonal": "非正交修正次数", "numerics.relax": "松弛系数", "run.iterations": "最多迭代", "run.tolerance": "残差标准", "run.cores": "使用核数",
         "turbulence.model": "湍流模型", "turbulence.wall": "壁面处理", "turbulence.delta": "滤波尺度", "turbulence.prandtl": "湍流普朗特数", "turbulence.coeffs": "模型系数", "time": "计算类型", "time.mode": "计算类型", "time.end": "总时长", "time.dt": "时间步", "time.co": "库朗数上限", "time.save": "保存帧数", "time.average_from": "开始统计的时间",
         "compressible": "按可压缩计算", "gravity": "考虑重力", "radiation": "辐射换热", "mesh.quality": "网格精细程度", "mesh.size": "网格尺寸", "mesh.layers": "边界层"}


def changed(d, path="") -> str:
    """用户在界面上改了哪几项，写成一行话。"""
    out = []
    for k, v in d.items():
        p = f"{path}.{k}" if path else k
        if isinstance(v, dict) and v:
            out.append(changed(v, p))
            continue
        q, n = p.split("."), PATHS.get(p)
        if not n:
            up = next((PATHS[".".join(q[:i])] for i in range(len(q) - 1, 1, -1) if ".".join(q[:i]) in PATHS), "")
            n = f"{q[1]} 的{(WORDS.get(q[-1]) or [{'type': '类型', 'material': '材料'}.get(q[-1], q[-1])])[0]}" if q[0] in ("boundaries", "bodies") and len(q) > 2 else f"{up} {q[-1]}".strip()
        x = next((s[v][0] for s in (options.MODELS, options.CONV, options.GRAD, options.LIMITER, options.TIME, options.NORMAL, options.ALGO, options.SOLVER) if isinstance(v, str) and v in s), {"steady": "稳态", "coarse": "粗", "medium": "中", "fine": "细"}.get(v) if isinstance(v, str) else None)
        out.append(f"{n}恢复默认" if v is None else f"{n}改为 {'是' if v is True else '否' if v is False else x or (KIND.get(v, v) if q[-1] == 'type' else v)}")
    return "，".join(out)


class Project:
    def __init__(self, folder: Path, worker):
        self.dir = folder
        self.id = folder.name
        self.worker = worker
        self.agent = Agent(folder, worker, self.emit)
        self.manual = None                                            # 用户自己点的操作（不经过 AI）
        self.job = None
        self.lock = threading.RLock()
        self.progress: dict = {}
        self.trail: dict = {}                                         # 正在算的残差和监测量，画曲线用

    # ---- 事件
    def emit(self, kind, data=None):
        if kind == "solve" and data:
            self.progress = {**data, "at": time.time()}
            t, x = self.trail, data.get("time", data.get("step"))
            if not t or t.get("stage") != data.get("stage") or data.get("step", 0) < t.get("step", 0):
                t = self.trail = {"stage": data.get("stage"), "residuals": {}, "monitors": {}}
            t["step"] = data.get("step", 0)
            for g in ("residuals", "monitors"):
                for k, v in (data.get(g) or {}).items():
                    q = t[g].setdefault(k, [])
                    if v is not None and (not q or q[-1][0] < x):
                        q.append([x, v])
        elif kind == "tool" and data and (data.get("tool") or {}).get("name") in ("solve", "study"):
            self.trail = {}
        elif kind == "case":
            self._title()
        events.send({"project": self.id, "kind": kind, "data": data})

    # ---- 基本信息
    @property
    def meta(self) -> dict:
        return read_json(self.dir / "项目.json", {}) or {}

    def save(self, **kw):
        write_json(self.dir / "项目.json", {**self.meta, **kw})

    def brief(self):
        m = self.meta
        c = Case(self.dir)
        return {"id": self.id, "name": m.get("name") or self.dir.name, "created": m.get("created"), "updated": max((p.stat().st_mtime for p in (self.dir / "对话.jsonl", self.dir / "项目.json", self.dir / "计算" / "run.json") if p.exists()), default=0),
                "busy": self.agent.busy or self.running, "waiting": bool(self.agent.pending), "physics": (c.raw() or {}).get("physics") if (self.dir / "case.yaml").exists() else None, "example": m.get("example")}

    @property
    def running(self):
        return bool(self.manual and self.manual.is_alive())

    def case(self, name=None) -> Case:
        return self.ctx().find(name) if name else self.ctx().case

    def ctx(self, job=None):
        return tools.Ctx(self.dir, self.worker, self.emit, job)

    # ---- 给界面的完整状态
    def shape(self):
        c = self.case()
        return {"active": c.name, "mode": self.meta.get("mode") or config.settings().get("mode") or "smart", "cases": [self.case_brief(v) for v in [Case(self.dir), *Case(self.dir).variants()]], "case": self.case_state(c)}

    def full(self):
        return {**self.brief(), **self.shape(),
                "messages": [self.agent.shown(m) for m in self.agent.msgs], "agent": self.agent.state(), "running": self.running, "progress": self.progress if self.running or self.agent.busy else None}

    @staticmethod
    def case_brief(c: Case):
        st = c.status()
        return {"name": c.name, "status": {k: st[k] for k in ("geometry", "setup", "mesh", "solve")}}

    def case_state(self, c: Case):
        info, st = c.info, c.status()
        out = {"name": c.name, "status": st, "script": c.script, "params": (info or {}).get("params") or {}, "raw": c.raw(), "yaml": (c.dir / "case.yaml").read_text(encoding="utf-8") if (c.dir / "case.yaml").exists() else ""}
        if info:
            items = info["faces"] if info["dim"] == "3d" else info["edges"]
            out["geometry"] = {"unit": info["unit"], "dim": info["dim"], "bbox": info["bbox"], "bodies": [{k: b.get(k) for k in ("name", "kind", "volume", "area", "bbox", "pieces", "min_gap")} for b in info["bodies"]], "faces": items, "notes": info.get("notes") or [], "stamp": (c.dir / "几何" / "view.bin").stat().st_mtime}
            if info["dim"] != "3d":                                   # 三维视图里画的是拉伸出来的薄片，面和边的编号不同
                out["geometry"]["viewFaces"] = [{k: f.get(k) for k in ("name", "bodies", "normal", "kind")} for f in [*info["faces"], *(info.get("sheet") or [])]]
        if st["setup"] == "ok":
            s = c.spec()
            out["spec"] = {"physics": s["physics"], "transient": bool(s["time"].get("end")), "time": s["time"], "boundaries": {n: {**b, "label": KIND.get(b["type"], b["type"])} for n, b in s["boundaries"].items()}, "bodies": s["bodies"], "materials": {n: {k: v for k, v in (m or {}).items() if isinstance(v, (int, float, str))} for n, m in s["_mat"].items()}, "turbulence": (s.get("turbulence") or {}).get("model"), **self.effective(s), "mesh": s["mesh"], "run": s["run"], "notes": s.get("_note") or [], "structure": s.get("structure")}
        if c.free:
            out["free"] = {**panel.overview(c.dir, out["raw"] or {}), "base": self.rel(c.dir / free.SRC), "stamp": max((f.stat().st_mtime_ns for f in free.files(c.dir).values()), default=0)}
        w = read_json(c.dir / "网格" / "info.json")
        if w:
            L = [b - a for a, b in zip(*info["bbox"])] if info else [1, 1, 1]
            from sim.mesh.plan import made
            from sim.post.auto import close
            w["bodies"] = {n: {**b, "made": made(b.get("mesher"))} for n, b in (w.get("bodies") or {}).items()}
            out["mesh"] = {**w, "cut": L.index(min(L)) if info and info["dim"] == "3d" and w.get("bodies") else None, "near": close(info) if info and info["dim"] != "3d" and w.get("bodies") else None, "seconds": c.state.get("mesh_seconds"), "stamp": (c.dir / "网格" / "info.json").stat().st_mtime}
        r = c.run_info
        if r:
            out["run"] = {**{k: v for k, v in r.items() if k not in ("residuals", "monitors")}, "stamp": (c.dir / "计算" / "run.json").stat().st_mtime}
        out["errors"] = {k: c.state.get(k + "_error") for k in ("geometry", "mesh", "solve") if c.state.get(k + "_error") and st[k] in ("failed", "stale")}
        d = c.dir / "结果"
        out["charts"] = [{**q, **({"file": self.rel(d / "图表" / q["file"])} if q["type"] == "image" else {})} for q in saved(d / "图表")]
        out["pictures"] = [{**q, "file": self.rel(d / "图片" / q["file"])} for q in saved(d / "图片")]
        out["compare"] = [{**q, **({"file": self.rel(self.dir / "对比" / q["file"])} if q["type"] == "image" else {})} for q in saved(self.dir / "对比")]
        f = c.dir / "报告.html"
        out["report"] = {"file": self.rel(f), "stamp": f.stat().st_mtime} if f.exists() else None
        up = c.dir / "输入"
        out["inputs"] = [{"name": f.name, "size": f.stat().st_size} for f in sorted(up.iterdir()) if f.is_file() and not f.name.startswith(".")] if up.exists() else []
        return out

    @staticmethod
    def effective(s):
        """实际采用的湍流模型、格式和算法（用户没选的是默认值）。"""
        if s["physics"] not in ("flow", "heat", "fsi") or not s.get("turbulence"):
            return {}
        q = methods(s)
        return {"turbulence_model": "DNS" if s["turbulence"].get("dns") else s["turbulence"].get("model"), "methods": q, "reference": {k: s["reference"][k] for k in ("temperature", "pressure")}}

    def curves(self):
        """收敛曲线：正在算就用实时的，否则读保存下来的。"""
        c = self.case()
        live = bool((self.agent.busy or self.running) and self.trail.get("residuals"))
        h = self.trail if live else read_json(c.dir / "计算" / "history.json", {}) or {}
        try:
            s = c.spec()
        except SimError:
            s = {}
        return {"live": live, "stage": h.get("stage") if live else None, "charts": curves.charts(h, bool((s.get("time") or {}).get("end")), s.get("physics", "flow"), full=True)}

    def _title(self):
        """用户没有自己起名时，用仿真设置里的标题当项目名。"""
        m, t = self.meta, None
        if not m.get("named"):
            try:
                t = str((Case(self.dir).raw() or {}).get("title") or "").strip()[:40]
            except (OSError, SimError, ValueError):
                pass
        if t and t != m.get("name"):
            self.save(name=t)
            self.emit("projects")
            self.emit("project")

    def rel(self, p) -> str:
        return Path(p).resolve().relative_to(self.dir.resolve()).as_posix()

    def file(self, path: str) -> Path:
        f = tools.inside(self.dir, path)
        if not f.exists():
            raise SimError(f"没有文件 {path}")
        return f

    def tree(self):
        """文件页的列表：只列对用户有用的，不列分区和缓存。"""
        out = []

        def walk(d: Path, depth):
            for p in sorted(d.iterdir(), key=lambda p: (p.is_file(), p.name)):
                if p.name.startswith(("processor", ".")) or p.suffix == ".tmp":
                    continue
                r = {"path": self.rel(p), "name": p.name, "depth": depth}
                if p.is_dir():
                    r["dir"] = True
                    r["count"] = sum(1 for _ in p.iterdir())
                    out.append(r)
                    if depth < 5 and len(out) < 3000:
                        walk(p, depth + 1)
                else:
                    out.append({**r, "size": p.stat().st_size, "time": p.stat().st_mtime})
        if self.dir.exists():
            walk(self.dir, 0)
        return out

    # ---- 用户直接在界面上做的操作
    def free(self):
        if self.agent.busy:
            raise SimError("AI 正在工作，先等它做完或者点停止")
        if self.running:
            raise SimError("上一步还在运行，先等它完成或者点停止")

    def act(self, what: str, quiet=False, **kw):
        """在后台运行一步：geometry、setup、mesh、solve、report。进度和 AI 运行时一样显示。"""
        with self.lock:
            self.free()
            self.job = runtime.Job()
            self.progress, self.trail = {}, {}
            self.manual = threading.Thread(target=self._act, args=(what, kw, quiet), name=f"manual-{self.id}", daemon=True)
            self.emit("busy", self.agent.state() | {"running": True, "what": what})     # 要在线程启动之前发，否则很快做完时“开始”会落在“结束”后面
            self.manual.start()

    def _act(self, what, kw, quiet=False):
        names = {"geometry": "更新几何", "setup": "修改设置", "mesh": "划网格", "solve": "求解", "report": "生成报告", "openfoam": "修改算例"}
        ok, text = True, ""
        ctx = self.ctx(self.job)
        try:
            o = getattr(tools, what)(ctx, **kw)
            text, ui = o.text, o.ui
        except runtime.Stopped:
            ok, text, ui = False, "已停止", {"line": "已停止"}
        except SimError as e:
            ok, text, ui = False, str(e), {"line": str(e).splitlines()[0][:80]}
        except Exception as e:
            import traceback
            traceback.print_exc()
            ok, text, ui = False, f"出错：{type(e).__name__}：{e}", {"line": "出错"}
        if ok and what == "setup" and kw.get("changes"):
            ui = {**ui, "line": changed(kw["changes"])}
        d = {"geometry": lambda: "改了几何" + ("参数 " + "，".join(f"{k}={v}" for k, v in kw["params"].items()) if kw.get("params") else "脚本"), "setup": lambda: "改了仿真设置" + (f"（{changed(kw['changes'])}）" if kw.get("changes") else ""), "mesh": lambda: "自己划了网格", "solve": lambda: "自己运行了求解", "report": lambda: "生成了报告", "openfoam": lambda: "改了算例：" + "；".join([f"{f} 的 " + "，".join(f"{k}={v}" for k, v in q.items() if not isinstance(v, dict)) for f, q in (kw.get("set") or {}).items()] + list(kw.get("files") or {}) + (["运行步骤"] if kw.get("steps") else []))}[what]()
        if not (quiet and ok):                                        # quiet：不是用户改的，成功了就不用记
            self.agent.changes.append(d + ("" if ok else f"（没有成功：{text[:200]}）"))
            self.agent.add({"role": "note", "kind": "manual" if ok else "manual-error", "text": names[what], "detail": text, "ui": ui})
        self.manual = None
        self.emit("busy", self.agent.state() | {"running": False})
        self.emit("case")

    def stop(self):
        if self.job and self.running:
            self.job.stop()
        self.agent.stop()

    def upload(self, name: str, data) -> dict:
        """保存用户导入的文件。当前方案和主方案各放一份，之后新建的方案也会带上。"""
        name = re.sub(r"[\\/:*?\"<>|\r\n\t]+", "_", Path(name).name).strip(". ") or "文件"
        c = self.case()
        f = c.dir / "输入" / name
        f.parent.mkdir(parents=True, exist_ok=True)
        with open(f, "wb") as h:
            shutil.copyfileobj(data, h, 1 << 20)
        if c.dir != self.dir:
            (self.dir / "输入").mkdir(exist_ok=True)
            shutil.copy2(f, self.dir / "输入" / name)
        self.emit("case")
        return {"name": name, "size": f.stat().st_size, "image": f.suffix.lower() in tools.IMAGE, "path": self.rel(f)}

    def picked(self, d) -> dict | None:
        """用户在三维图上点中的面，写成模型看得懂的话。"""
        g = self.case().info
        if not g or not isinstance(d, dict):
            return None
        ls = g["faces"] if g["dim"] == "3d" else g["edges"]
        names = [n for n in d.get("names") or [] if any(f["name"] == n for f in ls)][:20]
        if not names:
            return None
        t, k = "用户在三维图上选中了：" + "、".join(f"「{n}」" for n in names), d.get("face")
        if isinstance(k, int) and 0 <= k < len(ls) and ls[k]["name"] in names and sum(f["name"] == ls[k]["name"] for f in ls) > 1:
            f, v = ls[k], lambda c: "(" + ", ".join(f"{x:.4g}" for x in c) + ")"
            t += (f"。其中「{f['name']}」由好几个面组成，点中的是这一个：{ {'plane': '平面', 'cylinder': '圆柱面', 'cone': '圆锥面', 'sphere': '球面', 'torus': '圆环面', 'line': '直线', 'circle': '圆弧'}.get(f['kind'], '曲面')}，"
                  f"中心 {v(f['center'])}，法向 {v(f['normal'])}，" + (f"面积 {f['area']:.4g}" if "area" in f else f"长 {f['length']:.4g}") + f"（{g['unit']}）。要单独给它设条件，先在几何脚本里给它起名字")
        return {"names": names, "text": t}

    def chat(self, text: str, files: list[str], picked=None):
        if self.running:
            raise SimError("上一步还在运行，先等它完成或者点停止")
        c = self.case()
        im = [self.rel(c.dir / "输入" / f) for f in files if Path(f).suffix.lower() in tools.IMAGE and (c.dir / "输入" / f).exists()]
        m = self.meta
        if not m.get("named") and not any(q["role"] == "user" for q in self.agent.msgs):
            t = " ".join(text.split())
            self.save(name=t[:22] + ("…" if len(t) > 22 else "") or "新项目")
        self.agent.send(text, im, files, self.picked(picked))


class Store:
    """所有项目。"""

    def __init__(self, worker):
        self.worker = worker
        self.open: dict[str, Project] = {}
        self.lock = threading.RLock()

    @property
    def root(self) -> Path:
        config.DATA.mkdir(parents=True, exist_ok=True)
        return config.DATA

    def list(self):
        out = []
        for d in self.root.iterdir():
            if d.is_dir() and not d.name.startswith(".") and (d / "项目.json").exists():
                try:
                    out.append(self.get(d.name).brief())
                except (OSError, SimError, ValueError):
                    continue
        return sorted(out, key=lambda q: -(q["updated"] or 0))

    def get(self, pid: str) -> Project:
        with self.lock:
            if pid not in self.open:
                d = self.root / pid
                if "/" in pid or "\\" in pid or pid.startswith(".") or not (d / "项目.json").exists():
                    raise SimError("没有这个项目，可能已经删除")
                self.open[pid] = Project(d, self.worker)
            return self.open[pid]

    def create(self, name="新项目", **kw) -> Project:
        with self.lock:
            base = time.strftime("%Y%m%d_%H%M%S")
            pid, k = base, 1
            while (self.root / pid).exists():
                k += 1
                pid = f"{base}_{k}"
            write_json(self.root / pid / "项目.json", {"name": name, "created": time.time(), **kw})
            return self.get(pid)

    def example(self, name: str) -> Project:
        src = config.ROOT / "examples" / name
        if not (src / "示例.json").exists() or "/" in name:
            raise SimError("没有这个示例")
        q = read_json(src / "示例.json")
        p = self.create(q["title"], example=name, named=True)
        for f in ("geometry.py", "case.yaml", "报告.json"):
            if (src / f).exists():
                shutil.copy2(src / f, p.dir / f)
        if (src / "输入").exists():
            shutil.copytree(src / "输入", p.dir / "输入", dirs_exist_ok=True)
        p.agent.add({"role": "note", "kind": "example", "text": q["title"], "detail": "\n\n".join(x for x in (q.get("about", ""), q.get("note", "") + "几何和设置已经填好，可以直接开始计算，也可以先改。") if x), "ui": {"ask": q.get("ask") or []}})
        return p

    def remove(self, pid: str):
        p = self.get(pid)
        p.stop()
        for _ in range(50):
            if not (p.agent.busy or p.running):
                break
            time.sleep(0.1)
        try:
            self.worker.call("drop", case=p.dir)
        except SimError:
            pass
        with self.lock:
            self.open.pop(pid, None)
            trash(p.dir, p.meta.get("name") or pid)


def trash(d: Path, name: str):
    """放进废纸篓或回收站，可以还原；放不进去时移到数据文件夹里的 .回收站。"""
    if MAC:
        try:
            from Foundation import NSURL, NSFileManager
            ok, _, _ = NSFileManager.defaultManager().trashItemAtURL_resultingItemURL_error_(NSURL.fileURLWithPath_(str(d)), None, None)
            if ok:
                return
        except Exception:
            pass
    if WIN:
        from . import windows
        try:
            if windows.recycle(d):
                return
        except OSError:
            pass
    to = config.DATA / ".回收站"
    to.mkdir(exist_ok=True)
    config._patient(shutil.move, str(d), str(to / f"{folder_name(name)}_{d.name}"))
