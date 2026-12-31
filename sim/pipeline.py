"""一个算例从几何到结果的流程：几何 → 设置 → 网格 → 求解。

每一步都记下输入的指纹。前面的东西改了，后面的结果就标成“过期”，重新运行时只补算过期的部分。
"""
from __future__ import annotations

import hashlib
import json
import re
import shutil
import sys
import threading
import time
from contextlib import contextmanager
from pathlib import Path

from . import config
from . import spec as S
from .config import SimError, from_yaml, read_json, to_yaml, write_json, write_text
from .foam import free, runtime

STAGES = ("geometry", "mesh", "solve")
VARIANTS = "方案"
_slot = threading.RLock()                                             # 同一时间只跑一个网格或求解，几个项目一起跑会互相拖慢


@contextmanager
def slot(say=None, job=None):
    if not _slot.acquire(blocking=False):
        if say:
            say("前面还有别的计算在运行，正在排队")
        while not _slot.acquire(timeout=0.4):
            if job:
                job.check()
    try:
        yield
    finally:
        _slot.release()


def sha(*parts) -> str:
    h = hashlib.sha1()
    for p in parts:
        h.update((p if isinstance(p, bytes) else json.dumps(p, sort_keys=True, ensure_ascii=False, default=str).encode()) + b"\0")
    return h.hexdigest()[:16]


class Case:
    def __init__(self, folder):
        self.dir = Path(folder)

    # ---- 文件
    @property
    def name(self):
        return self.dir.name if self.dir.parent.name == VARIANTS else "main"

    @property
    def info(self) -> dict | None:
        return read_json(self.dir / "几何" / "faces.json")

    @property
    def script(self) -> str:
        p = self.dir / "geometry.py"
        return p.read_text(encoding="utf-8") if p.exists() else ""

    @property
    def params(self) -> dict:
        return read_json(self.dir / "params.json", {}) or {}

    def raw(self) -> dict:
        p = self.dir / "case.yaml"
        return (from_yaml(p.read_text(encoding="utf-8")) or {}) if p.exists() else {}

    @property
    def free(self) -> bool:
        """直接用 OpenFOAM 文件写的算例（physics: openfoam），文件在 算例/ 里。"""
        try:
            return self.raw().get("physics") == "openfoam"
        except (SimError, AttributeError):
            return False

    def spec(self) -> dict:
        if self.free:
            return free.normalize(self.raw(), self.dir, self.info)
        if not self.info:
            raise SimError("还没有几何，先建几何")
        raw = self.raw()
        if not raw:
            raise SimError("还没有仿真设置，先写设置（物理类型、材料、边界条件）")
        return S.normalize(raw, self.info)

    @property
    def run_info(self) -> dict | None:
        return read_json(self.dir / "计算" / "run.json")

    @property
    def state(self) -> dict:
        return read_json(self.dir / "状态.json", {}) or {}

    def _mark(self, **kw):
        write_json(self.dir / "状态.json", {**self.state, **kw})

    # ---- 指纹
    def geometry_key(self):
        up = self.dir / "输入"
        files = sorted((f.name, f.stat().st_size, int(f.stat().st_mtime)) for f in up.glob("*") if f.is_file()) if up.exists() else []
        used = [f for f in files if f[0] in self.script]
        return sha(self.script, self.params, used)

    def mesh_key(self, s=None):
        s = s or self.spec()
        if s["physics"] == "openfoam":
            return free.mesh_key(self.dir, s)
        kind = {n: (b["type"] in ("wall",), bool(b.get("slip")), b["type"] in ("periodic", "symmetry") and b["type"]) for n, b in s["boundaries"].items()}
        y = isinstance(s["mesh"].get("layers"), dict) and s["mesh"]["layers"].get("y_plus")
        return sha(self.geometry_key(), s["physics"], s["mesh"], kind, s["turbulence"]["model"] == "laminar" if s.get("turbulence") else None, s["_re"] if y else None, [(r.get("radius"), r["center"], r["axis"]) for r in s["rotating"]])

    def solve_key(self, s=None):
        s = s or self.spec()
        if s["physics"] == "openfoam":
            return free.solve_key(self.dir, s)
        d = {k: v for k, v in s.items() if k not in ("title", "notes", "mesh", "_note", "_re", "_dim", "_co")}
        n, t = dict(s.get("numerics") or {}), dict(s.get("turbulence") or {})     # 后来版本新加的选项没有用到时不算改动，软件更新以后旧结果仍然有效
        if n.get("solver") == "pressure":
            n.pop("solver")
        elif n.get("solver"):
            n["co"] = s.get("_co")
        if not n.get("relax"):
            n.pop("relax", None)
        if t.get("wall") == "auto":
            t.pop("wall")
        return sha(self.mesh_key(s), {**d, **({"numerics": n} if "numerics" in s else {}), **({"turbulence": t} if s.get("turbulence") else {})})

    def _content(self, step):
        """某一步现在的内容的指纹。内容改了，用户以前的确认就不算数了。step：geometry、setup、mesh、solve（同意开始计算）、result（看过结果）。"""
        if step == "geometry":
            return self.geometry_key() if self.script else None
        if step == "setup":
            return sha(self._settings(), free.solve_key(self.dir, self.spec()) if self.free else None)
        return self.mesh_key() if step == "mesh" else self.solve_key()

    def confirm(self, *steps):
        self._mark(sure={**(self.state.get("sure") or {}), **{k: self._content(k) for k in steps}})
        self.showed(*steps)

    def _afresh(self, *steps) -> dict:
        """重新做过的步骤，哪怕设置一点没改，也要再请用户看一次。"""
        return {k: v for k, v in (self.state.get("sure") or {}).items() if k not in steps}

    def showed(self, *steps):
        """记下用户看到的几何和设置是什么样，下次再问时好写明改了哪些。"""
        new = {}
        if "setup" in steps and not self.free:
            new["setup"] = self._settings()
        if "geometry" in steps and (i := self.info):
            new["geometry"] = {"params": {k: [p.get("note") or k, p.get("value")] for k, p in (i.get("params") or {}).items()}, "bodies": [b["name"] for b in i["bodies"]]}
        if new:
            self._mark(shown={**(self.state.get("shown") or {}), **new})

    def _settings(self) -> dict:
        """设置里要用户确认的部分。网格那一段不算：选网格工具、划完网格都会另外请用户确认。"""
        return {k: v for k, v in self.raw().items() if k not in ("title", "notes", "mesh")}

    def sure(self, step) -> bool:
        """用户确认过这一步现在的内容没有。"""
        try:
            k = self._content(step)
        except SimError:
            return False
        return k is not None and (self.state.get("sure") or {}).get(step) == k

    def status(self) -> dict:
        """各步的状态：none（没做）、ok、stale（过期）、failed。"""
        st, out = self.state, {}
        g = self.geometry_key() if self.script else None
        out["geometry"] = "none" if not self.script else "failed" if st.get("geometry_error") and st.get("geometry") != g else "ok" if st.get("geometry") == g and self.info else "stale"
        try:
            s = self.spec()
            if s["physics"] == "openfoam":
                out["geometry"] = "ok" if self.info else "none"       # 几何就是网格的边界，划完网格才有
                free.check(self.dir, s)
            out["setup"] = "ok"
        except SimError as e:
            s, out["setup"], out["setup_error"] = None, "none" if not (self.dir / "case.yaml").exists() else "failed", str(e)
        for k, have, key in (("mesh", (self.dir / "网格" / "info.json").exists(), self.mesh_key), ("solve", (self.dir / "计算" / "run.json").exists(), self.solve_key)):
            out[k] = "none" if not have and not st.get(k + "_error") else "stale" if s is None or st.get(k) != key(s) else "failed" if st.get(k + "_error") else "ok"
        return out

    # ---- 各步
    def geometry(self, code=None, params=None, job=None, timeout=600) -> dict:
        """运行几何脚本。给了 code 就先存成 geometry.py；params 是要改的参数。"""
        if code is not None:
            write_text(self.dir / "geometry.py", code.rstrip() + "\n")
        if params is not None:
            write_json(self.dir / "params.json", params)
        if not self.script:
            raise SimError("还没有几何脚本")
        key = self.geometry_key()
        _, out = runtime.stream([sys.executable, "-m", "sim.geometry.worker", str(self.dir)], config.ROOT, runtime.python_env(), None, None, job, timeout)
        got = next((json.loads(x) for x in reversed(out.splitlines()) if x.startswith('{"ok"')), None)
        self.printed = "\n".join(x for x in out.splitlines() if x.strip() and not x.startswith('{"ok"') and "Warning" not in x)[-3000:]    # 脚本里 print 的内容要给用的人看到
        if not got or not got["ok"]:
            err = got["error"] + (f"\n脚本打印的内容：\n{self.printed}" if self.printed else "") if got else "几何进程没有正常结束：" + out[-500:]
            self._mark(geometry_error=err)
            raise SimError(err)
        self._mark(geometry=key, geometry_error=None, geometry_time=time.time())
        return self.info

    def setup(self, raw: dict | str) -> dict:
        """检查并保存设置。原文保存，补全的结果只在内存里。"""
        d = from_yaml(raw) if isinstance(raw, str) else raw
        if isinstance(d, dict) and d.get("physics") == "openfoam":
            s = free.normalize(d, self.dir, self.info)
            write_text(self.dir / "case.yaml", raw if isinstance(raw, str) else to_yaml(raw))
            return s
        if not self.info:
            raise SimError("还没有几何，先建几何再写设置（边界条件要用面的名字）")
        s = S.normalize(d, self.info)
        write_text(self.dir / "case.yaml", raw if isinstance(raw, str) else to_yaml(raw))
        return s

    def mesh(self, say=None, job=None) -> dict:
        from .mesh import plan
        s = self.spec()
        own = s["physics"] == "openfoam"
        if not own and self.status()["geometry"] == "stale":
            self.geometry(job=job)
            s = self.spec()
        key = self.mesh_key(s)
        config.remove(self.dir / "网格")
        self._clear_results(mesh=True)
        t = time.time()
        try:
            with slot(say, job):
                r = free.mesh(self.dir, s, say, job) if own else plan.make(self.dir, s, say, job)
        except SimError as e:
            self._mark(mesh=key, mesh_error=str(e))
            raise
        self._mark(mesh=key, mesh_error=None, mesh_seconds=round(time.time() - t, 1), solve=None, solve_error=None, sure=self._afresh("mesh", "solve", "result"))
        return r

    def _clear_results(self, mesh=False):
        """删掉旧结果，免得把旧结果当成新的。"""
        config.remove(self.dir / "结果")
        c = self.dir / "计算"
        for f in ("run.json", "history.json", "structure.npz", "设置.json"):
            config.remove(c / f)
        if mesh and c.exists():
            for p in [*c.glob("constant/**/polyMesh"), *c.glob("*/constant/**/polyMesh")]:
                config.remove(p)
            for p in c.iterdir():
                if p.is_dir() and re.fullmatch(r"[\d.e+-]+|processor\d+|postProcessing", p.name):
                    config.remove(p)

    def solve(self, emit=None, say=None, job=None) -> dict:
        s = self.spec()
        if self.status()["mesh"] != "ok":
            self.mesh(say, job)
            s = self.spec()
        key, kept = self.solve_key(s), {"case": self.raw(), "info": self.info}
        self._clear_results()
        begin = lambda: emit and emit({"time": 0.0, "step": 0, "progress": 0, "residuals": {}, "monitors": {}, "elapsed": 0, "final": False})      # 网格已经好了，开始算。求解器给出第一步之前可能要准备很久，先告诉界面
        try:
            if s["physics"] == "openfoam":
                with slot(say, job):
                    begin()
                    r = free.solve(self.dir, s, emit, say, job)
                self._mark(solve=key, solve_error=None, sure=self._afresh("result"))
                return r
            if s["physics"] == "structure":
                from .ccx import solve as X
            elif s["physics"] == "fsi":
                from .fsi import solve as X
            else:
                from .foam import solve as X
            with slot(say, job):
                begin()
                r = X.solve(self.dir, self.info, s, emit, say, job)
        except SimError as e:
            self._mark(solve=key, solve_error=str(e))
            raise
        finally:
            out = self.dir / "计算"
            if (out / "run.json").exists():                           # 结果按算它时的设置解释：以后改了来流速度、材料，旧结果的系数不能跟着变
                write_json(out / "设置.json", kept)
            # 并行计算的分块和空文件夹不留给用户
            for d in [*out.glob("processor*"), *out.glob("*/processor*")]:
                config.remove(d)
            for d in ("流场", "固体"):
                if (out / d).is_dir() and not any((out / d).iterdir()):
                    (out / d).rmdir()
        self._mark(solve=key, solve_error=None, sure=self._afresh("result"))
        return r

    def run(self, emit=None, say=None, job=None) -> dict:
        """把还没做或过期的步骤补齐。"""
        st = self.status()
        if st["geometry"] != "ok" and not self.free:
            self.geometry(job=job)
        if self.status()["mesh"] != "ok":
            m = self.mesh(say, job)
            if self.free and not free.main_solver(self.raw().get("steps") or [])[0]:
                return {**m, "app": None}                             # 只划网格的算例
        return self.solve(emit, say, job)

    # ---- 方案（同一项目里的另一个工况）
    def root(self) -> "Case":
        return Case(self.dir.parent.parent) if self.dir.parent.name == VARIANTS else self

    def variants(self) -> list["Case"]:
        d = self.root().dir / VARIANTS
        return [Case(p) for p in sorted(d.iterdir()) if p.is_dir() and ((p / "geometry.py").exists() or (p / free.SRC).exists())] if d.exists() else []

    def branch(self, name: str, params: dict | None = None, changes: dict | None = None) -> "Case":
        """从这个算例复制出一个新方案，改掉一部分参数或设置。"""
        name = re.sub(r"[\\/:*?\"<>|\s]+", "_", str(name)).strip("._") or "方案"
        c = Case(self.root().dir / VARIANTS / name)
        c.dir.mkdir(parents=True, exist_ok=True)
        for f in ("geometry.py", "case.yaml", "params.json"):
            if (self.dir / f).exists() and self.dir != c.dir:
                shutil.copy2(self.dir / f, c.dir / f)
        for d in ("输入", free.SRC):
            if (self.dir / d).exists() and self.dir != c.dir:
                shutil.copytree(self.dir / d, c.dir / d, dirs_exist_ok=True)
        if params:
            write_json(c.dir / "params.json", {**self.params, **params})
        if changes and self.free:
            write_text(c.dir / "case.yaml", to_yaml(free.apply(c.dir, self.raw(), changes)))
        elif changes:
            write_text(c.dir / "case.yaml", to_yaml(merge(self.raw(), changes)))
        if self.dir != c.dir and self.info and not params:            # 几何没变就直接用，不用重建
            shutil.copytree(self.dir / "几何", c.dir / "几何", dirs_exist_ok=True)
            if self.state.get("geometry") == self.geometry_key():
                c._mark(geometry=c.geometry_key(), geometry_error=None)
                if self.sure("geometry"):
                    c.confirm("geometry")
        way = self.state.get("choice")
        if self.dir != c.dir and way and way.get("key") == self.geometry_key():      # 只改参数或设置的方案，沿用已经选好的划网格工具
            c._mark(choice={**way, "key": c.geometry_key()})
        return c


def merge(a: dict, b: dict) -> dict:
    """把 b 合并进 a。值写成 null 表示删掉这一项。"""
    out = dict(a or {})
    for k, v in b.items():
        if v is None:
            out.pop(k, None)
        elif isinstance(v, dict) and isinstance(out.get(k), dict) and v.get("type", out[k].get("type")) == out[k].get("type"):
            out[k] = merge(out[k], v)                                 # 换了类型（如 force 改成 free）就整个替换，旧的数值不留
        else:
            out[k] = v
    return out
