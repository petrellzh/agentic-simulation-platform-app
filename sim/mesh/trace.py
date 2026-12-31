"""划网格的过程：每一步做了什么、为什么这样做、网格变成了什么样，都记下来，界面边划边显示，划完可以一步步回放。

每种划法在自己的关键步骤上调用 Recorder：
  rec.start(部件, 方法, 步骤)      先告诉界面接下来有哪几步
  rec.begin(步骤)                  开始做这一步
  rec.stage(步骤, 画面, 数字…)     这一步做完了，留下画面
Recorder 本身也能当 say 用：say("一句话") 就是一行进度文字，它会记到正在做的那一步里。

记录存在“网格/过程”：index.json 是每一步的说明，01.bin、02.bin… 是画面（pack 格式，gzip 压缩），界面拿来就能画。
画面在另一个线程里做，做不出来也不影响划网格。
"""
from __future__ import annotations

import gzip
import math
import queue
import re
import shutil
import threading
import time
from pathlib import Path

import numpy as np

from .. import config
from ..config import read_json, write_json
from ..foam.files import read_mesh
from ..pack import pack

FACES = 260_000                                                       # 一张画面最多画这么多个面，再多就隔几个画一个
ROOM = 80 << 20                                                       # 一个算例的画面最多占这么大地方（压缩以后）

# 每一步的名字和说明。说明写给不熟悉这个程序的人看：做了什么，为什么要做
WHY = {
    "geometry": ("读取几何", "把几何的每个面变成一片片小三角形，找出所有棱边。后面每一步都以这个表面为准。"),
    "size": ("定每个面的网格大小", "按面的弯曲程度、缝隙宽窄、边界条件，给每个面定网格大小。颜色越深，那里的网格越细。"),
    # snappyHexMesh
    "background": ("铺背景网格", "用整齐的大方块把整个几何包起来。方块就是网格的起点，后面在它上面加密、切割。"),
    "refine": ("加密，切掉外面的方块", "靠近表面的方块一分为八，越靠近要求细的面分得越多；然后把落在几何外面的方块去掉。这时表面还是一级级台阶。"),
    "snap": ("贴到表面上", "把台阶上的点挪到真实的表面和棱边上，台阶变成光滑的面。"),
    "layers": ("长边界层", "从壁面往里长出几层薄薄的单元。流速和温度在壁面附近变化最快，要靠这几层才算得准。"),
    # cfMesh
    "template": ("铺模板网格", "先用大小不一的方块填满几何内部，靠近表面的地方自动分得更细。"),
    "project": ("贴到表面，对准棱边", "把最外面一圈点投到真实的表面上，再把棱边、角点一一对准。"),
    "shell": ("长出第一层边界层", "在壁面和内部网格之间插进一整层单元，下一步再把它分成好几层。"),
    "optimise": ("分层，改善形状", "把边界层分成要求的层数，再挪动内部的点，把歪斜的单元扶正。"),
    # Gmsh
    "curves": ("在棱边上排点", "先在每条棱边上按要求的大小排点。面上、体里的网格都从这些点出发。"),
    "surface": ("铺满表面", "从棱边上的点出发，把每个面铺满三角形或四边形。"),
    "volume": ("填满内部", "从表面网格出发，往里填四面体，直到填满。"),
    "second": ("每条边加一个中点", "每条边中间加一个点，单元的边就能弯了，算应力更准。"),
    "poly": ("换成多面体", "把围着同一个点的四面体合并成一个多面体。单元少好几倍，算压降更准。"),
    "section": ("划截面", "这个部件从头到尾截面一样，所以先把一端的截面划好。"),
    "extrude": ("沿长度方向拉伸", "把截面网格一层层叠过去，每个四边形变成一个六面体。"),
    "flat": ("划平面网格", "壁面旁边排边界层，其余地方用四边形、三角形填满。OpenFOAM 的网格必须有厚度，所以最后再拉成一格厚，轴对称的转成一个小楔形。"),
    "wild": ("划四面体", "TetWild 先在表面外留出很小的误差范围，再往里填四面体。表面有小毛病也能划成。"),
    # 分块
    "blocks": ("切成块", "把形状切成一个个六面的块，每块都能排成整齐的行列。粗线就是块的边。"),
    "nodes": ("在块的边上排点", "平行的边必须分得一样多。靠近壁面的点排得密，往里按比例放疏。"),
    "fill": ("块里排满六面体", "按边上的点，把每一块排成整齐的六面体，块和块之间的点一一对上。"),
    # ICEM CFD
    "icem-start": ("打开 ICEM CFD", "平台写好脚本，启动电脑上的 ICEM CFD，让它照着脚本一步步做。"),
    "icem-geometry": ("ICEM：读入几何", "把每个面按名字分好组送进 ICEM，网格划好以后边界的名字就对得上。"),
    "icem-blocks": ("ICEM：建块", "在 ICEM 里建出同样的块，把弯的边和几何对上。"),
    "icem-nodes": ("ICEM：设节点", "给每条边设好段数和疏密。"),
    "icem-fill": ("ICEM：生成六面体", "ICEM Hexa 按块和节点生成六面体网格。"),
    "icem-tetra": ("ICEM：划四面体", "ICEM Tetra 用八叉树从大到小切分空间，填满四面体，再贴到表面。"),
    "icem-smooth": ("ICEM：改善质量", "挪动节点，去掉特别扁的单元。"),
    "icem-prism": ("ICEM：长棱柱层", "ICEM Prism 从壁面往里长出几层薄棱柱，用来算准边界层。"),
    "icem-back": ("接回平台", "ICEM 导出网格文件，平台读进来，对好边界的名字和单位。"),
    # TurboGrid
    "tg-start": ("打开 TurboGrid", "平台写好脚本，启动电脑上的 TurboGrid，让它照着脚本一步步做。"),
    "tg-geometry": ("TurboGrid：读入叶片", "读入轮毂、机匣两条线和叶片在各个高度上的截面，按叶片数分出一个通道。"),
    "tg-topology": ("TurboGrid：分块", "TurboGrid 按叶片前缘、尾缘的形状自动选分块方式（ATM），在各个高度上铺好。"),
    "tg-mesh": ("TurboGrid：生成六面体", "叶片周围一圈 O 形网格，前后接 H 形网格，从轮毂一层层排到机匣。"),
    "tg-back": ("接回平台", "TurboGrid 导出 CGNS 文件，平台把各块拼起来，对好边界的名字和周期面。"),
    # AutoGrid5
    "ag-start": ("打开 AutoGrid5", "平台写好脚本，启动电脑上的 NUMECA AutoGrid5，让它照着脚本一步步做。"),
    "ag-geometry": ("AutoGrid5：读入叶片", "把轮毂、机匣和叶片型面写成 geomTurbo 文件，交给 AutoGrid5，设好叶片数。"),
    "ag-flow": ("AutoGrid5：定流面", "从轮毂到机匣排出一层层流面，两端加密。"),
    "ag-b2b": ("AutoGrid5：叶片间网格", "在每个流面上划叶片到叶片的网格：叶片外面一圈 O 形，四周接 H 形（O4H）。"),
    "ag-3d": ("AutoGrid5：生成三维网格", "把各个流面上的网格连起来，得到整个通道的六面体。"),
    "ag-back": ("接回平台", "AutoGrid5 导出网格，平台把各块拼起来，对好边界的名字和周期面。"),
    "check": ("检查质量", "用 checkMesh 检查每个单元，再和几何对一遍体积和面积。红色标出最差的地方。"),
}
WAYS = {
    "snappy": ["background", "refine", "snap", "layers"], "cartesian": ["template", "project", "shell", "optimise"], "poly": ["template", "project", "shell", "optimise"], "tet": ["template", "project", "shell", "optimise"],
    "gmsh": ["curves", "surface", "volume", "poly"], "sweep": ["section", "extrude"], "blocks": ["blocks", "nodes", "fill"], "planar": ["curves", "flat"],
    "solid": ["curves", "surface", "volume", "second"], "wild": ["wild"],
    "icem-hexa": ["blocks", "nodes", "icem-start", "icem-geometry", "icem-blocks", "icem-nodes", "icem-fill", "icem-back"],
    "icem-tetra": ["icem-start", "icem-geometry", "icem-tetra", "icem-smooth", "icem-prism", "icem-back"],
    "turbogrid": ["tg-start", "tg-geometry", "tg-topology", "tg-mesh", "tg-back"], "autogrid": ["ag-start", "ag-geometry", "ag-flow", "ag-b2b", "ag-3d", "ag-back"],
}


class Line:
    """一行行的进度文字，加上每一步的画面。say 收文字，stage 收步骤的记录。"""

    def __init__(self, say, stage=None):
        self.say, self.stage = say, stage

    def __call__(self, text):
        self.say(text)


class Quiet:
    """什么都不记：直接拿一个普通函数当 say 用的时候（测试、试一下）。"""
    on = False

    def __call__(self, *a, **k):
        return self
    start = begin = stage = skip = swap = fail = again = wait = close = note = peek = look = later = __call__


def of(say):
    """划网格的代码里用这个拿到记录：trace.of(say).stage(…)。"""
    return say if isinstance(say, Recorder) else Quiet()


ACTIVE: dict = {}                                                     # 正在记录的算例：{算例文件夹: Recorder}，界面送来截图时要找到它


WIDEST = {}


class Recorder:
    on = True

    def __init__(self, case: Path, info: dict | None, on_line=None):
        self.case, self.info, self.out = Path(case), info or {}, Path(case) / "网格" / "过程"
        self.line, self.show = on_line or (lambda s: None), getattr(on_line, "stage", None)
        self.steps, self.run, self.now, self.used, self.mark = [], 0, None, 0, time.time()      # mark: 上一步做完的时刻
        self.lock, self.q = threading.RLock(), queue.Queue()
        self.th = threading.Thread(target=self._work, name="mesh-trace", daemon=True)
        self.th.start()
        ACTIVE[str(self.case.resolve())] = self

    # ---- 文字
    def __call__(self, text):
        text = str(text)
        with self.lock:
            if self.now:
                self.now["log"] = [*self.now["log"][-30:], text]
        self.line(text)

    # ---- 步骤
    def start(self, body, tool, keys, note="", names=None):
        """接下来要做的几步。没有做完的旧步骤（换方法重划）标成没做。names: 不在 WHY 里的步骤 {key: (名字, 说明)}。"""
        with self.lock:
            self._drop()
            self.run += 1
            self.mark = time.time()
            for k in keys:
                self._new(k, body, tool, note, (names or {}).get(k))

    def swap(self, key, names):
        """把还没做的一步换成更细的几步，占原来的位置。"""
        with self.lock:
            s = self._find(key)
            i = self.steps.index(s)
            late = self.steps[i + 1:]
            del self.steps[i:]
            for k, v in names.items():
                self._new(k, s["body"], s["tool"], "", v)
            for q in late:
                q["id"] = len(self.steps) + 1
                self.steps.append(q)
            for q in late:
                self._send(q)

    def _new(self, key, body, tool, note="", name=None):
        title, why = name or WHY.get(key) or (key, "")
        s = {"id": len(self.steps) + 1, "run": self.run, "body": body, "tool": tool, "key": key, "title": title, "why": why, "state": "wait", "facts": [], "cmd": "", "files": [], "file": None, "image": None, "note": note, "seconds": None, "log": []}
        self.steps.append(s)
        self._send(s)
        return s

    def _find(self, key, body=None):
        return next((s for s in self.steps if s["run"] == self.run and s["key"] == key and (body is None or s["body"] == body) and s["state"] in ("wait", "run")), None)

    def begin(self, key, body=None, **more):
        with self.lock:
            s = self._find(key, body)
            if s is None:
                p = self.steps[-1] if self.steps else {}
                s = self._new(key, body or p.get("body"), more.get("tool") or p.get("tool"))
            if self.now and self.now is not s and self.now["state"] == "run":
                self._end(self.now)
            if s["state"] != "run":
                s.update(state="run", start=self.mark)
                self.now = s
            s.update({k: v for k, v in more.items() if v is not None})
            self._send(s)
            return s

    def stage(self, key, build=None, facts=None, body=None, **more):
        """这一步做完了。build(Picture) 在后台把画面做出来；more 里可以有 title、why、cmd、files、image。"""
        with self.lock:
            s = self.begin(key, body, **more)
            s["facts"] = [[a, count(b) if isinstance(b, (int, np.integer)) else str(b)] for a, b in (facts or {}).items() if b not in (None, "", 0)]
            self._end(s, "draw" if build else "done")
        if build:
            self.q.put((s, build, 0))
        return s

    def later(self, key, build, facts=None):
        """早就做完的一步，现在才有东西可画（外面的软件最后才交出网格）：补上画面。"""
        with self.lock:
            s = next((s for s in reversed(self.steps) if s["run"] == self.run and s["key"] == key and s["state"] in ("done", "draw")), None)
            if s:
                s["facts"] = [*s["facts"], *([a, str(b)] for a, b in (facts or {}).items() if b)]
                s["state"] = "draw"
                self._send(s)
                self.q.put((s, build, 0))

    def peek(self, key, build):
        """还没有做完，先看一眼现在的样子。"""
        with self.lock:
            s = self._find(key)
            if s:
                s["part"] = s.get("part", 0) + 1
                self.q.put((s, build, s["part"]))

    def look(self, key):
        """外面的软件做完了这一步，结果正显示在它的窗口里：请界面截一张图。"""
        with self.lock:
            s = next((s for s in reversed(self.steps) if s["run"] == self.run and s["key"] == key), None)
            if s:
                s["look"] = True
                self._send(s)

    def image(self, sid, data: bytes, ext=".jpg"):
        """界面截到的图，记到第 sid 步里。"""
        with self.lock:
            s = next((s for s in self.steps if s["id"] == sid), None)
            if s:
                self.out.mkdir(parents=True, exist_ok=True)
                (self.out / f"{sid:02d}{ext}").write_bytes(data)
                s["image"] = f"{sid:02d}{ext}"
                self._send(s)

    def _end(self, s, state="done"):
        self.mark = time.time()
        s["seconds"] = round(self.mark - s.get("start", self.mark), 2)
        s["state"] = state
        if self.now is s:
            self.now = None
        self._send(s)

    def note(self, text, key=None):
        """给正在做的（或者指定的）一步加一句说明。"""
        with self.lock:
            s = self._find(key) if key else self.now
            if s:
                s["note"] = text
                self._send(s)

    def skip(self, *keys):
        """这几步用不着做。"""
        with self.lock:
            for k in keys:
                s = self._find(k)
                if s and s["state"] == "wait":
                    s["state"] = "skip"
                    self._send(s)

    def _drop(self):
        for s in self.steps:
            if s["state"] == "wait":
                s["state"] = "skip"
                self._send(s)
            elif s["state"] == "run":
                self._end(s, "fail")

    def fail(self, why=""):
        """没有划成：原因写在正在做的那一步上；几步都做完了才发现不对的，写在最后一步上。"""
        with self.lock:
            s = self.now or next((s for s in reversed(self.steps) if s["run"] == self.run and s["state"] in ("done", "draw")), None)
            if s:
                s.update(state="fail", note=str(why)[:300])
                if s is self.now:
                    self._end(s, "fail")
                else:
                    self._send(s)
            self._drop()

    def again(self, key, why):
        """从 key 这一步起重来一遍：正在做的那一步写上为什么没有做成，后面重新排上同样的几步。"""
        with self.lock:
            old = [s for s in self.steps if s["run"] == self.run]
            i = next((i for i, s in enumerate(old) if s["key"] == key), 0)
            self.fail(why)
            self.start(old[0]["body"], old[0]["tool"], [s["key"] for s in old[i:]], names={s["key"]: (s["title"], s["why"]) for s in old})

    def wait(self):
        """等排队的画面都做完：删掉或者改写它要读的文件之前调用。"""
        self.q.join()

    def close(self):
        self.wait()
        with self.lock:
            self._drop()
        self.q.put(None)
        self.th.join(5)
        self._save()
        ACTIVE.pop(str(self.case.resolve()), None)

    # ---- 画面
    def _work(self):
        while (job := self.q.get()) is not None:
            s, build, part = job
            if part and s["state"] != "run":                          # 已经做完了，不用再看一半的样子
                self.q.task_done()
                continue
            old = s["file"]
            try:
                p = Picture(self.info, s["body"])
                p.at = widest(self.case, self.info, s["body"])
                build(p)
                b = p.pack()
                if b and self.used < ROOM:
                    z = gzip.compress(b, 4)
                    f = self.out / (f"{s['id']:02d}-{part}.bin" if part else f"{s['id']:02d}.bin")
                    self.out.mkdir(parents=True, exist_ok=True)
                    f.write_bytes(z)
                    self.used += len(z)
                    s["file"], s["both"] = f.name, any(g["look"] == "rest" for g in p.groups)
                    if old and old != f.name:
                        self._drop_later(self.out / old)
                    s["facts"] = [*s["facts"], *p.facts, *([["非正交角超过 60° 的面", f"{p.tally[0]:,} 个（共 {p.tally[1]:,} 个）" if p.tally[0] else "没有"]] if p.tally else [])]
                    if p.scale:
                        s["scale"] = p.scale
                elif b:
                    s["note"] = "画面已经存了很多，这一步不再存"
                elif p.why:
                    s["note"] = p.why
            except Exception as e:                                    # 画面只是给人看的，出什么错都不能影响划网格
                s["note"] = "这一步的画面没有做出来"
                with open(self.case / "网格" / "过程.log", "a", encoding="utf-8") as f:
                    f.write(f"{s['key']}：{type(e).__name__}：{e}\n")
            with self.lock:
                if s["state"] == "draw":
                    s["state"] = "done"
                self._send(s)
            self.q.task_done()
        self.q.task_done()

    @staticmethod
    def _drop_later(f: Path, wait=5):
        """换下来的画面过几秒再删：界面这时可能正在取它。"""
        def drop():
            try:
                if f.stat().st_mtime_ns == t:                         # 名字又被新的一次用上了，就不删
                    f.unlink()
            except OSError:
                pass
        t = f.stat().st_mtime_ns
        h = threading.Timer(wait, drop)
        h.daemon = True
        h.start()

    def _send(self, s):
        if self.show:
            try:
                self.show({"step": {k: v for k, v in s.items() if k != "log"}, "n": len(self.steps)})
            except Exception:
                pass
        if s["state"] in ("done", "skip", "fail"):
            self._save()

    def _save(self):
        with self.lock:
            if (self.case / "网格").is_dir():
                write_json(self.out / "index.json", {"steps": self.steps})


def load(case: Path) -> list:
    """存下来的步骤，给界面用（不带文字日志）。"""
    d = read_json(Path(case) / "网格" / "过程" / "index.json") or {}
    return [{k: v for k, v in s.items() if k != "log"} for s in d.get("steps") or []]


def attach(case: Path, sid: int, data: bytes):
    """界面截到的软件窗口，存成这一步的图片。只在正在划的时候收。"""
    r = ACTIVE.get(str(Path(case).resolve()))
    if r and data[:3] == b"\xff\xd8\xff":
        r.image(sid, data)
    return bool(r)


# ---------------------------------------------------------------- 画面
class Picture:
    """一张画面：几组面、线、点。look 说明怎么画：
      wall 表面网格   cut 剖面   rest 切掉的另一半（看整体时才画）   ghost 半透明的几何   size 按大小上色
      edge 粗线（棱边、块的边）   thin 细线   zone 加密区的框   dots 点   bad 有问题的地方   layer 边界层"""

    def __init__(self, info, body=None):
        self.info, self.groups, self.facts, self.scale, self.why, self.cut, self.at = info, [], [], None, "", None, None
        b = next((b for b in info.get("bodies") or [] if b["name"] == body and b.get("bbox")), None)
        self.room = b["bbox"] if b else info.get("bbox")              # 镜头对准这个部件
        self.P, self.T, self.L, self.D, self.V, self.n, self.tally = [], [], [], [], [], 0, None
        self.cnt = {"tri": 0, "line": 0, "dot": 0}

    def add(self, name, look, P, tri=None, line=None, dot=None, value=None, **more):
        P = np.asarray(P, float).reshape(-1, 3)
        g = {"name": name, "look": look, **more}
        for k, a, w, store in (("tri", tri, 3, self.T), ("line", line, 2, self.L), ("dot", dot, 1, self.D)):
            a = np.zeros((0, w), int) if a is None else np.asarray(a, int).reshape(-1, w)
            g[k] = [self.cnt[k], len(a)]
            self.cnt[k] += len(a)
            store.append(a + self.n)
        if not sum(g[k][1] for k in ("tri", "line", "dot")):
            for s in (self.T, self.L, self.D):
                s.pop()
            return None
        self.groups.append(g)
        self.P.append(P)
        self.V.append(np.full(len(P), np.nan) if value is None else np.asarray(value, float))
        self.n += len(P)
        return g

    def pack(self):
        if not self.groups:
            return b""
        cat = np.concatenate
        P = cat(self.P)
        d = {"position": P, "index": cat(self.T), "line": cat(self.L), "dot": cat(self.D).ravel()}
        if any(np.isfinite(v).any() for v in self.V):
            v = cat(self.V)
            d["value"] = np.where(np.isfinite(v), v, -1.0)
        lo, hi = P.min(0), P.max(0)
        near = None
        if self.info.get("dim", "3d") != "3d" and self.info.get("bodies"):
            from ..post.auto import close
            near = close(self.info)                                   # 物体在大流场里太小时，只看它附近
        return pack({"kind": "stage", "unit": self.info.get("unit", "mm"), "dim": self.info.get("dim", "3d"), "bbox": self.room or [lo.tolist(), hi.tolist()], "box": [lo.tolist(), hi.tolist()], "near": near, "cut": self.cut, "scale": self.scale, "groups": self.groups}, d)

    # ---- 几何
    def ghost(self, P, T, E=None):
        """半透明的几何，用来对照。"""
        self.add("几何", "ghost", P, tri=T, line=E)

    def geometry(self, case, body=None, look="solid", edges=True):
        """一个部件（或者全部）的几何表面和棱边。"""
        P, T, F, E = skin(case, self.info, body)
        if look == "ghost":
            self.ghost(P, T, E if edges else None)
            return P, T, F, E
        if self.info["dim"] != "3d":
            self.add("区域", look, *few(P, T))
            self.add("边", "edge", P, line=E)
            return P, T, F, E
        for n in dict.fromkeys(f["name"] for f in self.info["faces"]):
            k = np.isin(F, [f["id"] for f in self.info["faces"] if f["name"] == n])
            if k.any():
                self.add(n, look, *few(P, T[k]))
        if edges:
            self.add("棱边", "edge", P, line=E)
        return P, T, F, E

    def sizes(self, case, body, want: dict, h):
        """每个面涂上要求的网格大小。want: {面编号: 大小}。"""
        P, T, F, E = skin(case, self.info, body)
        if self.info["dim"] != "3d":                                  # 二维：区域是整体尺寸，边按各自的尺寸上色
            p, t = few(P, T)
            self.add("区域", "size", p, tri=t, value=np.full(len(p), h))
            for i, q in rims(case, self.info):
                self.add(self.info["edges"][i]["name"], "size", q, line=np.arange(len(q)).reshape(-1, 2), value=np.full(len(q), float(want.get(i, h))))
            self.merge()
            return self.legend([h, *map(float, want.values())])
        for i in np.unique(F):
            p, t = few(P, T[F == i])
            self.add(self.info["faces"][i]["name"], "size", p, tri=t, value=np.full(len(p), float(want.get(int(i), h))))
        self.merge()
        self.add("棱边", "thin", P, line=E)
        self.legend([float(want.get(int(i), h)) for i in np.unique(F)])

    def legend(self, v):
        self.scale = {"low": float(min(v)), "high": float(max(v)), "unit": self.info.get("unit", "mm")}

    def box(self, lo, hi, name="加密区"):
        lo, hi = np.asarray(lo, float), np.asarray(hi, float)
        if len(lo) < 3:
            z = (self.info.get("bbox") or [[0, 0, 0], [0, 0, 0]])
            lo, hi = np.r_[lo, z[0][2]], np.r_[hi, z[1][2]]
        q = np.array([[x, y, z] for z in (lo[2], hi[2]) for y in (lo[1], hi[1]) for x in (lo[0], hi[0])])
        self.add(name, "zone", q, line=[(0, 1), (1, 3), (3, 2), (2, 0), (4, 5), (5, 7), (7, 6), (6, 4), (0, 4), (1, 5), (2, 6), (3, 7)])

    # ---- 网格
    def faces(self, M, ids, name, look, f=1.0, flip=None, **more):
        """一批网格面：三角形加网格线。"""
        if not len(ids):
            return
        step = int(math.ceil(len(ids) / FACES))
        if step > 1:
            ids, flip = ids[::step], None if flip is None else flip[::step]
        t, e = shell(M["off"], M["lab"], ids, flip)
        u, inv = np.unique(np.r_[t.ravel(), e.ravel()], return_inverse=True)
        inv = inv.ravel()
        self.add(name, look, M["points"][u] * f, tri=inv[:t.size], line=inv[t.size:], **more)

    def volume(self, *Ms, f=1.0, cut=None, names=None):
        """体网格：从中间剖开，留下靠前的一半和剖面；另一半也存着，看整体时用。几个 M 是并行时各个核上的那一份；
        给了 names 时是几个区域，每个区域一种颜色。"""
        tag = lambda i, n: (names[i], {"tint": i}) if names else (n, {})
        two = self.info.get("dim", "3d") != "3d"
        nc = sum(cells(M) for M in Ms)
        if two:
            for M in Ms:
                b = np.arange(len(M["neighbour"]), len(M["owner"]))
                k = [i for q in M["patches"].values() if q["type"] in ("empty", "wedge") for i in range(q["start"], q["start"] + q["n"])] or b
                k = np.asarray(k)
                z = np.add.reduceat(M["points"][M["lab"], 2], M["off"][:-1])[k] / np.diff(M["off"])[k]
                i = next(j for j, q in enumerate(Ms) if q is M)
                self.faces(M, k[z > (z.min() + z.max()) / 2], tag(i, "网格")[0], "wall", f, **tag(i, "")[1])
            return nc
        lo = np.min([M["points"].min(0) for M in Ms if len(M["points"])], 0)
        hi = np.max([M["points"].max(0) for M in Ms if len(M["points"])], 0)
        a, at = (cut, None) if cut is not None else self.at or (int(np.argmin(hi - lo)), None)
        at, eps, side = (lo[a] + hi[a]) / 2 if at is None else at / f, 1e-6 * (hi[a] - lo[a]), -1 if a == 1 else 1      # 斜视图从 +x、−y、+z 那边看过来：剖面要朝着人
        keep = [(centre(M, a) - at) * side <= eps for M in Ms]
        for i, M in enumerate(Ms):
            o, nb, k = M["owner"], len(M["neighbour"]), keep[i]
            if not len(o):
                continue
            inner = np.flatnonzero(k[o[:nb]] != k[M["neighbour"]])
            self.faces(M, inner, tag(i, "剖面")[0], "cut", f, flip=~k[o[inner]], **tag(i, "")[1])
            on, off = [], []
            for n, q in M["patches"].items():
                ids = np.arange(q["start"], q["start"] + q["n"])
                if q["type"].startswith("processor"):                 # 两个核之间的面：对面那一份里同一个面属于哪一半
                    j = int(re.search(r"To(\d+)", n[4:], re.I)[1] if "o" in n[4:] else n.split("to")[-1])
                    r = next((v for m, v in Ms[j]["patches"].items() if v["type"].startswith("processor") and re.fullmatch(rf"procBoundary{j}to{i}", m, re.I)), None)
                    if r is not None and r["n"] == q["n"]:
                        other = keep[j][Ms[j]["owner"][r["start"]:r["start"] + r["n"]]]
                        self.faces(M, ids[k[o[ids]] & ~other], "剖面", "cut", f)
                    continue
                on.append(ids[k[o[ids]]])
                off.append(ids[~k[o[ids]]])
            if on:
                self.faces(M, np.concatenate(on), tag(i, "表面")[0], "wall", f, **tag(i, "")[1])
                self.faces(M, np.concatenate(off), tag(i, "另一半")[0], "rest", f, **tag(i, "")[1])
        self.cut = {"axis": a, "side": side}
        self.merge()
        return nc

    def sides(self, *Ms, f=1.0):
        """外表面，每个边界一种颜色：看边界的名字有没有对上。"""
        for M in Ms:
            for n, q in M["patches"].items():
                if q["n"] and q["type"] not in ("empty", "wedge"):
                    self.faces(M, np.arange(q["start"], q["start"] + q["n"]), n, "solid", f)

    def boxes(self, N, cells=None):
        """已经建好的几块：半透明的面加粗边。"""
        from .blocks import HEX
        hs = N.H if cells is None else N.H[:cells]
        if not len(hs):
            return
        E = {tuple(sorted((h[a], h[b]))) for h in hs for a, b in ((0, 1), (1, 2), (2, 3), (3, 0), (4, 5), (5, 6), (6, 7), (7, 4), (0, 4), (1, 5), (2, 6), (3, 7))}
        F = {tuple(sorted(h[i] for i in f)): tuple(h[i] for i in f) for h in hs for f in HEX}
        q = np.array(list(F.values()))
        self.add("块", "ghost", N.V, tri=np.r_[q[:, :3], q[:, [0, 2, 3]]])
        for a, b in sorted(E):
            x = N.line(a, b, np.linspace(0, 1, 25 if (a, b) in N.E or (b, a) in N.E else 2))
            n = np.arange(len(x))
            self.add("对到曲线上的边" if (a, b) in N.E or (b, a) in N.E else "直的边", "edge" if (a, b) in N.E or (b, a) in N.E else "thin", x, line=np.c_[n[:-1], n[1:]])
        self.merge()

    def front(self, M, f=1.0, name="front"):
        """拉成一格厚的二维网格：只画正面。"""
        q = M["patches"].get(name) or {"start": 0, "n": 0}
        self.faces(M, np.arange(q["start"], q["start"] + q["n"]), "网格", "wall", f)

    def plane(self, X, cells, name="网格", look="wall", mark=None, layer="边界层"):
        """平面网格：三角形、四边形的表。mark: 每张表里哪些单元是边界层，换一种颜色。"""
        X = np.asarray(X, float)
        X = np.c_[X, np.zeros(len(X))] if X.shape[1] == 2 else X
        for k, c in enumerate(cells):
            m = np.zeros(len(c), bool) if mark is None or mark[k] is None else np.asarray(mark[k], bool)
            for on, n, l in ((~m, name, look), (m, layer, "layer")):
                q = c[on]
                if len(q):
                    w = q.shape[1]
                    e = np.unique(np.sort(np.concatenate([q[:, [i, (i + 1) % w]] for i in range(w)]), axis=1), axis=0)
                    t = q if w == 3 else np.r_[q[:, :3], q[:, [0, 2, 3]]]
                    u, inv = np.unique(t, return_inverse=True)
                    at = np.full(len(X), -1)
                    at[u] = np.arange(len(u))
                    self.add(n, l, X[u], tri=inv.reshape(-1, 3), line=at[e])

    def saved(self, q, place=None):
        """Gmsh 进程存下来的一步：点、边、面或者四面体。画完就删掉。"""
        f = Path(q["file"])
        d = config.npz(f)
        config.remove(f)
        X = d["points"]
        if "tet" in d.files:
            return self.volume(tets(X, d["tet"]))
        if "w2" in d.files:
            self.add("棱边", "edge", X, line=d["w2"])
            self.add("节点", "dots", X, dot=np.unique(d["w2"]))
        self.plane(X, [d[k] for k in ("w3", "w4") if k in d.files], "表面")

    def curved(self, d):
        """二阶单元：每条边画成经过中点的折线，中点画出来。"""
        X, two = d["points"], self.info.get("dim", "3d") != "3d"
        ring = {9: (0, 3, 1, 4, 2, 5), 10: (0, 4, 1, 5, 2, 6, 3, 7), 16: (0, 4, 1, 5, 2, 6, 3, 7)}
        for k in d.files:
            et = int(k.rsplit("_", 1)[1]) if k.startswith("cell_" if two else "face_") else 0
            if et not in ring:
                continue
            r = d[k][:, list(ring[et])]
            r = r[:: int(math.ceil(len(r) * r.shape[1] / FACES))]
            w = r.shape[1]
            t = np.concatenate([r[:, [0, i, i + 1]] for i in range(1, w - 1)])
            e = np.unique(np.sort(np.concatenate([r[:, [i, (i + 1) % w]] for i in range(w)]), axis=1), axis=0)
            u = np.unique(r)
            at = np.full(len(X), -1)
            at[u] = np.arange(len(u))
            self.add("表面", "wall", X[u], tri=at[t], line=at[e])
            self.add("中点", "dots", X[np.unique(r[:, 1::2])], dot=np.arange(len(np.unique(r[:, 1::2]))))

    def worst(self, M, f=1.0, most=400):
        """整个外表面半透明，再把最歪的一批内部面标红。非正交角按 checkMesh 的办法算。"""
        two = self.info.get("dim", "3d") != "3d"
        if two:
            self.volume(M, f=f)
        else:
            b = [np.arange(q["start"], q["start"] + q["n"]) for q in M["patches"].values()]
            self.faces(M, np.concatenate(b), "外表面", "ghost", f)
        nb, n = len(M["neighbour"]), M["neighbour"]
        o = M["owner"][:nb]
        if not nb or big(cells(M)):
            return
        off, lab, X, S = M["off"][: nb + 1], M["lab"], M["points"], np.zeros((nb, 3))
        k = np.repeat(off[:-1], np.diff(off))
        i = np.arange(off[-1])
        j = np.where(i + 1 == np.repeat(off[1:], np.diff(off)), k, i + 1)
        a, c = X[lab[i]] - X[lab[k]], X[lab[j]] - X[lab[k]]
        w = np.cross(a, c)
        for q in range(3):
            S[:, q] = np.add.reduceat(w[:, q], off[:-1])
        d = np.stack([centre(M, q) for q in range(3)], 1)
        d = d[n] - d[o]
        cos = np.einsum("ij,ij->i", S, d) / np.maximum(np.linalg.norm(S, axis=1) * np.linalg.norm(d, axis=1), 1e-300)
        ang = np.degrees(np.arccos(np.clip(cos, -1, 1)))
        bad = np.argsort(-ang)[:most]
        bad = bad[ang[bad] > 60]
        if len(bad):
            self.faces(M, bad, "非正交角超过 60° 的面", "bad", f)
        a, b = self.tally or (0, 0)
        self.tally = a + int((ang > 60).sum()), b + nb

    def net(self, N, nodes=False):
        """分好的块：粗线是块的边；nodes 再画上边上的点。"""
        flat = bool(N.one)
        z = N.V[:, 2].max()
        for a, b in N.edges:
            if flat and ((a, b) in N.one or N.V[a, 2] < z or N.V[b, 2] < z):
                continue
            q = N.line(a, b, np.linspace(0, 1, 25 if (a, b) in N.E else 2))
            n = np.arange(len(q))
            self.add("块的边", "thin" if nodes else "edge", q, line=np.c_[n[:-1], n[1:]])
            if nodes:
                q = N.line(a, b, N.marks(a, b))
                self.add("节点", "dots", q, dot=np.arange(len(q)))
        self.merge()

    def merge(self):
        """同名同样式、挨着的几组并成一组：成百上千条边一条一组，界面画起来很慢。"""
        out = []
        for g in self.groups:
            p = next((q for q in out if (q["name"], q["look"]) == (g["name"], g["look"])), None)
            if p is None:
                out.append({**g, "_": [g]})
            else:
                p["_"].append(g)
        T, L, D = (np.concatenate(s) if s else np.zeros((0, w), int) for s, w in ((self.T, 3), (self.L, 2), (self.D, 1)))
        self.T, self.L, self.D, at = [], [], [], {"tri": 0, "line": 0, "dot": 0}
        for g in out:
            for k, A, store in (("tri", T, self.T), ("line", L, self.L), ("dot", D, self.D)):
                a = np.concatenate([A[q[k][0]:q[k][0] + q[k][1]] for q in g["_"]])
                g[k] = [at[k], len(a)]
                at[k] += len(a)
                store.append(a)
            g.pop("_")
        self.groups = out


def net(rec, case, name, N, info):
    """分块方案的两步：块，边上的节点。"""
    if not rec.on:
        return
    two = info["dim"] != "3d"
    flat = lambda p: p.geometry(case, None if two else name, "ghost", edges=False)
    n = [N.count(a, b) for a, b in N.edges if (a, b) not in N.one]
    rec.stage("blocks", lambda p: (p.net(N), flat(p)), {"块": len(N.H), "分法": N.info["form"], "弯的边": sum(1 for e in N.E if e not in N.one and (not two or N.V[e[0], 2] == N.V[:, 2].max()))}, name)
    lay = (N.info.get("layers") or {}).get("groups") or []
    rec.stage("nodes", lambda p: (p.net(N, True), flat(p)), {"一条边最少、最多分几段": f"{min(n)}、{max(n)}", "单元": count(N.info["cells"]), "贴壁第一层": f"{min(g['first'] for g in lay):.3g} {info['unit']}" if lay else None}, name)


def skin(case, info, body=None):
    """几何表面：点、三角形、每个三角形的面编号、棱边。二维取拉伸出来的薄片的正面。"""
    from .snappy import feature_edges, surface
    if info["dim"] == "3d":
        names = [body] if body else [b["name"] for b in info["bodies"]]
        out, n = [[], [], [], []], 0
        for b in names:
            P, T, F = surface(case, info, b)
            for q, a in zip(out, (P, T + n, F, feature_edges(P, T, F) + n)):
                q.append(a)
            n += len(P)
        return tuple(np.concatenate(q) for q in out)
    from ..pack import unpack
    h, a = unpack((Path(case) / "几何" / "view.bin").read_bytes())
    P, T = a["position"].astype(float).reshape(-1, 3), a["index"].astype(int).reshape(-1, 3)
    F = a["face"].astype(int)[T[:, 0]]
    k = np.ptp(P[T][:, :, 2], axis=1) < 1e-9 * max(np.ptp(P), 1e-300)
    L = np.asarray(a["lines"], float).reshape(-1, 3) if a["lines"].dtype.kind == "f" else P[a["lines"].astype(int).ravel()]
    flat = np.abs(L[:, 2] - L[:, 2].max()) < 1e-9 * max(np.ptp(P), 1e-300)
    e = np.arange(len(L)).reshape(-1, 2)
    e = e[flat[e].all(1)]
    return np.r_[P, L], T[k], F[k], e + len(P)


def rims(case, info):
    """二维的每条边是哪几小段：[(边的编号, 点)]，点两个一组。"""
    from ..pack import unpack
    _, a = unpack((Path(case) / "几何" / "view.bin").read_bytes())
    P, T = a["position"].astype(float).reshape(-1, 3), a["index"].astype(int).reshape(-1, 3)
    F, top = a["face"].astype(int)[T[:, 0]], P[:, 2].max()
    out = []
    for i, e in enumerate(info["edges"]):
        t = T[F == e["face"]]
        s = np.concatenate([t[:, [0, 1]], t[:, [1, 2]], t[:, [2, 0]]]) if len(t) else np.zeros((0, 2), int)
        s = s[(np.abs(P[s][:, :, 2] - top) < 1e-9 * max(np.ptp(P), 1e-300)).all(1)]
        out.append((i, P[np.unique(np.sort(s, 1), axis=0).ravel()]))
    return out


def few(P, T):
    """只留用到的点。"""
    u, inv = np.unique(T, return_inverse=True)
    return P[u], inv.reshape(-1, T.shape[1])


def shell(off, lab, ids, flip=None):
    """一批多边形面 -> (三角形, 网格线)，用网格自己的点号。"""
    n = off[ids + 1] - off[ids]
    tot = int(n.sum())
    first = np.repeat(np.r_[0, np.cumsum(n)[:-1]], n)
    k = np.arange(tot) - first
    v = lab[k + np.repeat(off[ids], n)]
    last = k + 1 == np.repeat(n, n)
    nxt = np.where(last, first, np.arange(tot) + 1)
    i = np.flatnonzero((k >= 1) & ~last)
    t = np.c_[v[first[i]], v[i], v[i + 1]] if len(i) else np.zeros((0, 3), int)
    if flip is not None:
        r = np.repeat(np.arange(len(ids)), n)[i]
        t = np.where(flip[r][:, None], t[:, ::-1], t)
    a, b = np.minimum(v, v[nxt]).astype(np.int64), np.maximum(v, v[nxt]).astype(np.int64)
    m = int(lab.max()) + 1
    c = np.unique(a * m + b)
    return t, np.c_[c // m, c % m]


def kinds(M) -> list:
    """每种形状的单元有多少个：[[名字, 个数]]。"""
    n, o, nb = np.diff(M["off"]), M["owner"], M["neighbour"]
    nc = cells(M)
    f = np.bincount(o, minlength=nc) + np.bincount(nb, minlength=nc)
    q = np.bincount(o, n == 4, nc) + np.bincount(nb, n[: len(nb)] == 4, nc)
    t = {"四面体": (f == 4) & (q == 0), "金字塔": (f == 5) & (q == 1), "棱柱": (f == 5) & (q == 3), "六面体": (f == 6) & (q == 6)}
    c = {k: int(v.sum()) for k, v in t.items()}
    c["多面体"] = nc - sum(c.values())
    return [[k, count(v)] for k, v in c.items() if v]


def cells(M) -> int:
    return int(max(M["owner"].max(initial=-1), M["neighbour"].max(initial=-1))) + 1


def widest(case, info, body=None):
    """从中间剖开时切哪里：(方向, 位置)。一般在最薄的方向正中间切；别处的截面大得多时（离心叶轮的叶片都在一头），切最大的那个截面，才看得到里面。"""
    from . import sizing
    f = Path(case) / "几何" / "surface.npz"
    b = next((b for b in info.get("bodies") or [] if b["name"] == body and b.get("bbox")), info)
    if info.get("dim", "3d") != "3d" or not f.exists() or not b.get("bbox"):
        return None
    key = (str(f), f.stat().st_mtime, body)
    if key not in WIDEST:
        lo, hi = np.array(b["bbox"], float)
        side = {q["id"]: (1 if q["bodies"][:1] == [body] else -1) if body in q["bodies"] else 0 if body else int(len(q["bodies"]) == 1) for q in info["faces"]}
        d = sizing.face_data(Path(case))
        k = np.array([side.get(int(i), 0) for i in d["face"]])
        x, k = d["points"][d["tris"][k != 0]], k[k != 0]
        n, S = np.cross(x[:, 1] - x[:, 0], x[:, 2] - x[:, 0]), {}

        def area(a, at):
            u, v, h = (a + 1) % 3, (a + 2) % 3, x[:, :, a] - at
            t = np.flatnonzero((h.min(1) < 0) & (h.max(1) > 0))
            h, y, i = h[t], x[t], np.arange(len(t))
            one = np.where(((h > 0).sum(1) == 1)[:, None], h > 0, h < 0).argmax(1)      # 单独在一侧的那个角
            p = []
            for q in ((one + 1) % 3, (one + 2) % 3):
                w = (h[i, one] / (h[i, one] - h[i, q]))[:, None]
                p.append(y[i, one] * (1 - w) + y[i, q] * w)
            p, q = p
            out = (q[:, u] - p[:, u]) * n[t][:, v] - (q[:, v] - p[:, v]) * n[t][:, u]
            return abs(float((np.sign(out) * k[t] * (p[:, u] * q[:, v] - q[:, u] * p[:, v])).sum())) / 2
        for a in range(3):
            for w in (0.5, *np.linspace(0.04, 0.96, 47 if len(x) < 2e5 else 9)):
                S[a, w] = area(a, lo[a] + (hi[a] - lo[a]) * (w + 1.3e-7))
        a = int(np.argmin(hi - lo))
        mid = max((S[q, 0.5], q == a, q) for q in range(3))
        m = (a, 0.5) if mid[0] < 1.5 * S[a, 0.5] else (mid[2], 0.5)
        top = max(S, key=S.get)
        if S[top] > 2 * S[m]:                                         # 截面差不多大的一段里取正中间：贴着壁面切，看到的只是边界层
            w = sorted(w for q, w in S if q == top[0])
            i = j = w.index(top[1])
            while i and S[top[0], w[i - 1]] > 0.8 * S[top]:
                i -= 1
            while j + 1 < len(w) and S[top[0], w[j + 1]] > 0.8 * S[top]:
                j += 1
            m = top[0], (w[i] + w[j]) / 2
        if len(WIDEST) > 30:
            WIDEST.clear()
        WIDEST[key] = m[0], float(lo[m[0]] + (hi[m[0]] - lo[m[0]]) * m[1])
    return WIDEST[key]


def half(case, info) -> dict | None:
    """整个模型从哪里剖开：{"axis", "at"（0～1）}。"""
    q = widest(case, info)
    if not q:
        return None
    a, (lo, hi) = q[0], info["bbox"]
    return {"axis": a, "at": round((q[1] - lo[a]) / max(hi[a] - lo[a], 1e-300), 4)}


def centre(M, a):
    """每个单元中心的第 a 个坐标。"""
    off = M["off"]
    x = np.add.reduceat(M["points"][:, a][M["lab"]], off[:-1]) / np.diff(off)
    nc, o, nb = cells(M), M["owner"], M["neighbour"]
    s = np.bincount(o, x, nc) + np.bincount(nb, x[: len(nb)], nc)
    return s / np.maximum(np.bincount(o, minlength=nc) + np.bincount(nb, minlength=nc), 1)


def big(n) -> bool:
    """单元太多时不读中间步骤的网格：读一次要占的内存大约是每个单元 300 字节。"""
    return n * 300 > 0.12 * config.memory() * 1e9


def span(v, unit) -> str:
    """长、宽、高给人看的写法：很大的换成米，不写成 5.08e+04 mm。"""
    k = {"mm": 1000, "cm": 100}.get(unit)
    if k and max(v) >= 1e4:
        v, unit = [x / k for x in v], "m"
    return "×".join(f"{x:.0f}" if x >= 1e4 else f"{x:.4g}" for x in v) + f" {unit}"


def count(n) -> str:
    return f"{n / 1e4:.1f} 万" if n >= 1e4 else f"{n:,}"


def at_time(root: Path, times, n) -> dict:
    """snappyHexMesh 每做完一步写一个时间目录，没有变的文件不重写：缺的到前面的目录里找。"""
    i = times.index(n)
    dirs = [root / t / "polyMesh" for t in reversed(times[: i + 1])] + [root / "constant" / "polyMesh"]
    return read_mesh(dirs[0], dirs[1:])


def tets(X, T4, tri=None):
    """四面体表 -> 和 polyMesh 一样的结构，画剖面用。"""
    from .topology import cell_faces
    B = [c for c in ([T4] if not isinstance(T4, list) else T4) if len(c)]
    F, C, nc = cell_faces(B)
    K = np.sort(F, axis=1)
    _, first, inv, num = np.unique(K, axis=0, return_index=True, return_inverse=True, return_counts=True)
    inv = inv.ravel()
    o = np.argsort(inv, kind="stable")
    st = np.r_[0, np.cumsum(num)[:-1]]
    a = o[st]
    two = num == 2
    b = o[st[two] + 1]
    f = np.r_[F[a[two]], F[a[~two]]]
    n = (f >= 0).sum(1)
    k = int(two.sum())
    return {"points": np.asarray(X, float), "off": np.r_[0, np.cumsum(n)], "lab": f[f >= 0], "owner": np.r_[C[a[two]], C[a[~two]]], "neighbour": C[b],
            "patches": {"外表面": {"type": "wall", "start": k, "n": len(f) - k}}, "cells": nc}
