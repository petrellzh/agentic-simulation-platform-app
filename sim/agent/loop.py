"""一个项目的对话：把用户的话交给大模型，执行它要调用的工具，直到做完。

对话保存在项目的 对话.jsonl，一行一条，只追加：
  user       {text, context: 当时的项目状态, images, files, picked: 在三维图上点中的面}
  assistant  {blocks, usage, model}
  tool       {results: [{id, name, text, images, error, ui, seconds}]}
  compact    {text}：对话太长时写的交接摘要，之后只把它和后面的内容发给模型
  note       {text, kind}：只给用户看的提示
"""
from __future__ import annotations

import json
import os
import re
import threading
import time
import traceback
from pathlib import Path

from .. import config
from ..config import SimError, read_json, write_json
from ..foam import runtime
from . import prompt, tools
from .llm import Client, LLMError, Stopped

ROUNDS = 80                                                           # 一次最多连续调用多少轮
MODES = {"step": "每一步都等我确认", "big": "大计算先问我", "auto": "全自动"}      # 旧版本存的 smart、confirm 不在里面，升级以后就是每一步都等
BIG = 600                                                             # “大计算先问我”：预计超过这么多秒就先问
YES = re.compile(r"(好的?|可以|行|对|是的?|嗯|没问题|没有问题|确认|确定|同意|继续|下一步|开始(计算|吧)?|通过|就这样|ok|okay|yes|好了|可以了|没错|正确|往下(做|走)?|接着做|吧|呀|啊|了|的|哦|，|。|！|\s)+", re.I)
KEEP_IMAGES, CHUNK = 16, 8


def context_limit(cfg) -> int:
    if cfg.get("context"):
        return int(cfg["context"])
    m = (cfg.get("model") or "").lower()
    return 1_000_000 if re.search(r"deepseek-v4|claude-(opus|sonnet|fable|haiku)-5", m) else 128_000


class Agent:
    def __init__(self, folder, worker, emit=None, cfg=None):
        self.dir = Path(folder)
        self.worker = worker
        self.emit = emit or (lambda kind, data=None: None)
        self.cfg = cfg                                                # 不给就用设置里的
        self.log = self.dir / "对话.jsonl"
        self.lock = threading.RLock()
        self.owed: list = []                                          # 还没存进文件的内容
        self.msgs = self._load()
        self.thread = None
        self.halt = threading.Event()
        self.job = None
        self.queue: list = []
        self.changes: list = []                                       # 用户在界面上直接改的东西，下次说话时告诉模型
        self.pending, self.held = None, 0
        self._answer = threading.Event()
        self.live: dict = {}                                          # 正在进行的内容，界面刷新后能接上
        self._buf, self._t = [], 0.0

    # ---- 保存和读取
    def _load(self):
        out = []
        if self.log.exists():
            for ln in self.log.read_text(encoding="utf-8").splitlines():
                try:
                    out.append(json.loads(ln))
                except ValueError:                                    # 写到一半断电留下的半行
                    continue
        last = next((m for m in reversed(out) if m["role"] in ("user", "assistant", "tool", "compact")), None)
        if last and last["role"] == "assistant" and any(b["type"] == "tool" for b in last["blocks"]):
            m = {"role": "tool", "time": time.time(), "results": [{"id": b["id"], "name": b["name"], "text": "程序在这一步中途关闭了，没有完成。", "images": [], "error": True, "ui": {"line": "中断"}} for b in last["blocks"] if b["type"] == "tool"]}
            out.append(m)
            self._write(m)
        return out

    def _write(self, m):
        """接到对话文件的末尾。写不进去（多半是磁盘满了）就先留着，下次一起写，对话照常显示。"""
        self.owed.append(json.dumps(m, ensure_ascii=False, default=float) + "\n")
        size = None
        try:
            self.dir.mkdir(parents=True, exist_ok=True)
            size = self.log.stat().st_size if self.log.exists() else 0
            with open(self.log, "ab") as f:
                f.write("".join(self.owed).encode("utf-8"))
            self.owed.clear()
        except OSError:
            try:
                if size is not None:
                    os.truncate(self.log, size)                       # 去掉写了一半的
            except OSError:
                pass

    def add(self, m):
        m.setdefault("time", time.time())
        with self.lock:
            self.msgs.append(m)
            self._write(m)
            i = len(self.msgs) - 1
        self.emit("msg", {"i": i, "msg": self.shown(m)})
        return m

    @staticmethod
    def shown(m):
        """发给界面的内容：去掉只给模型看的部分。"""
        if m["role"] == "assistant":
            return {**{k: v for k, v in m.items() if k != "raw"}}
        if m["role"] == "user":
            return {k: v for k, v in m.items() if k != "context"}
        return m

    @property
    def busy(self):
        return bool(self.thread and self.thread.is_alive())

    def state(self):
        return {"busy": self.busy, "pending": self.pending, "live": self.live, "queue": [q["text"] for q in self.queue]}

    def _status(self):
        self.emit("busy", self.state())

    # ---- 用户的操作
    def send(self, text, images=None, files=None, picked=None):
        """用户说了一句话。正在工作时先排队，在下一步之前交给模型。picked: {names, text} 是用户在三维图上点中的面。"""
        m = {"role": "user", "text": text.strip(), "images": images or [], "files": files or [], **({"picked": picked} if picked else {})}
        with self.lock:
            if self.busy:
                if self.pending:                                      # 正在等用户确认：说的话就是回答
                    ok = self.pending.get("kind") != "mesher" and not picked and len(text.strip()) <= 16 and bool(YES.fullmatch(text.strip()))
                    self.answer(ok, "" if ok else text + (f"（{picked['text']}）" if picked else ""))
                    return
                self.queue.append(m)
                self._status()
                return
            self._user(m)
            self._start()

    def _user(self, m):
        c = tools.state_text(self._ctx())
        if self.changes:
            c += "\n用户刚才在界面上做的修改：" + "；".join(self.changes)
            self.changes = []
        if m.get("picked"):
            c += "\n" + m["picked"]["text"]
        self.add({**m, "context": c + self._news()})

    def resume(self):
        """接口出错或中途停止以后，从停下的地方继续。"""
        with self.lock:
            if not self.busy and self.msgs:
                last = next((m for m in reversed(self.msgs) if m["role"] != "note"), None)
                if last and last["role"] == "assistant" and not any(b["type"] == "tool" for b in last["blocks"]):
                    self._user({"role": "user", "text": "继续", "images": [], "files": []})
                self._start()

    def stop(self):
        self.halt.set()
        self.queue.clear()
        if self.job:
            self.job.stop()
        self._answer.set()

    def answer(self, ok: bool, text="", choice=None):
        """用户回答了确认卡片。choice：选网格工具的窗口里选了什么。"""
        if self.pending:
            self.pending.update(ok=ok, text=text, choice=choice)
            self._answer.set()

    def _start(self):
        self.halt.clear()
        self.thread = threading.Thread(target=self._run, name=f"agent-{self.dir.name}", daemon=True)
        self.thread.start()

    # ---- 发给模型的历史
    def history(self):
        k = max((i for i, m in enumerate(self.msgs) if m["role"] == "compact"), default=-1)
        ms = [m for m in self.msgs[max(k, 0):] if m["role"] != "note"]
        n = sum(len(m.get("images") or []) + sum(len(r.get("images") or []) for r in m.get("results") or []) for m in ms)
        drop = 0 if self._cfg().get("api") == "anthropic" or n <= KEEP_IMAGES else -(-(n - KEEP_IMAGES) // CHUNK) * CHUNK
        seen, out = 0, []

        def pics(v):
            nonlocal seen
            keep = []
            for p in v or []:
                seen += 1
                if seen > drop:
                    keep.append(str(self.dir / p))
            return keep
        for m in ms:
            if m["role"] == "compact":
                out.append({"role": "user", "text": "（对话太长，前面的内容整理成了这份摘要）\n\n" + m["text"] + "\n\n" + m.get("context", "")})
            elif m["role"] == "user":
                t = m["text"] or "（没有文字）"
                if m.get("files"):
                    t += "\n\n（随这条消息导入的文件：" + "，".join(m["files"]) + "）"
                if m.get("context"):
                    t += "\n\n<项目当前状态>\n" + m["context"] + "\n</项目当前状态>"
                out.append({"role": "user", "text": t, "images": pics(m.get("images"))})
            elif m["role"] == "tool":
                out.append({"role": "tool", "results": [{**r, "images": pics(r.get("images"))} for r in m["results"]]})
            else:
                out.append(m)
        return out

    def _cfg(self):
        return self.cfg or config.settings().get("llm") or {}

    def _head(self, rules, **save):
        """系统提示和工具表：{system, tools, drop}。Claude 会核对历史有没有被改动过，所以一段对话里要一字不变地重发第一次用的内容（存在 .提示.json）；
        之后的变化写进新消息告诉它（见 _news）。其他接口每次都用最新的。"""
        if self._cfg().get("api") != "anthropic":
            return {"system": prompt.system(extra=rules), "tools": tools.TOOLS}
        k = max((i for i, m in enumerate(self.msgs) if m["role"] == "compact"), default=-1)
        f = self.dir / ".提示.json"
        d = read_json(f)
        if not d or d.get("from") != k:
            d = {"from": k, "day": time.strftime("%Y-%m-%d"), "rules": rules, "system": prompt.system(extra=rules), "tools": tools.TOOLS}
            save["new"] = True
        if save:
            save.pop("new", None)
            d.update(save)
            write_json(f, d)
        return d

    def _news(self):
        """固定的系统提示写好以后又变了的东西，随用户的下一句话告诉模型。"""
        d = read_json(self.dir / ".提示.json") if self._cfg().get("api") == "anthropic" else None
        if not d:
            return ""
        now, rules = time.strftime("%Y-%m-%d"), config.settings().get("instructions") or ""
        return (f"\n今天是 {now}。" if d.get("day") != now else "") + (f"\n用户的长期要求已改成：{rules.strip() or '（没有）'}" if d.get("rules") != rules else "")

    # ---- 流式内容
    def _on(self, kind, text):
        L = self.live
        if kind == "reset":
            L.update(blocks=[], note=text)
            self._flush()
            self.emit("live", {"reset": True, "note": text})
            return
        if kind == "vision":
            return
        bl = L.setdefault("blocks", [])
        if kind == "tool":
            bl.append({"type": "tool", "name": text, "size": 0})
        elif kind == "args":
            if bl:
                bl[-1]["size"] = bl[-1].get("size", 0) + len(text)
        else:
            if not bl or bl[-1]["type"] != kind:
                bl.append({"type": kind, "text": ""})
            bl[-1]["text"] += text
        L.pop("note", None)
        if self._buf and self._buf[-1][0] == kind and kind in ("think", "text"):
            self._buf[-1][1] += text
        elif self._buf and self._buf[-1][0] == kind == "args":
            self._buf[-1][1] += len(text)
        else:
            self._buf.append([kind, len(text) if kind == "args" else text])
        if time.time() - self._t > 0.06:
            self._flush()

    def _flush(self):
        if self._buf:
            self.emit("live", {"add": self._buf})
            self._buf = []
        self._t = time.time()

    # ---- 工具环境
    def _ctx(self, client=None):
        def emit(kind, data=None):
            if kind == "say":
                self.live["say"] = data
            elif kind == "solve":
                self.live["solve"] = data
            self.emit(kind, data)

        def describe(images, q):
            v = Client({**self._cfg(), "model": self._cfg()["vision_model"], "vision": True})
            r = v.reply("你替一个不能看图的助手描述图片。准确、具体，只写看到的，不猜测；读得出的数字和文字都写出来。", [{"role": "user", "text": q or "描述这张图。", "images": images}], [], None, self.halt.is_set)
            return "".join(b["text"] for b in r["blocks"] if b["type"] == "text").strip()
        return tools.Ctx(self.dir, self.worker, emit, self.job, bool(client and client.vision), describe if self._cfg().get("vision_model") else None, self._approve, self._wait, mode(self.dir))

    def _approve(self, title, cells=0, seconds=None, runs=1):
        """开始计算之前，需要时先问用户。返回 None 表示可以开始，否则返回给模型看的说明。"""
        m = mode(self.dir)
        if m == "auto" or m == "big" and seconds is not None and seconds < BIG:
            return None
        p = self._wait(kind="solve", title=title, cells=cells, seconds=seconds, runs=runs)
        if p.get("ok"):
            return None
        return "用户没有同意开始计算。" + (f"用户说：{p['text']}" if p.get("text") else "先不要求解，问清楚要怎么改。")

    def _wait(self, **q) -> dict:
        """把一张确认卡片放到界面上，停下来等用户回答。返回的字典里有 ok、text（用户说的话）、choice。"""
        self._answer.clear()
        self.pending = {"id": time.time(), **q, "about": tools.duration(q["seconds"]) if q.get("seconds") else ""}
        self._status()
        t = time.time()
        self._answer.wait()
        self.held += time.time() - t                                  # 等用户同意的时间不算在这一步的用时里
        if "since" in self.live:
            self.live["since"] += time.time() - t
        p, self.pending = self.pending, None
        self._status()
        if self.halt.is_set():
            raise runtime.Stopped("已停止")
        return p

    # ---- 主循环
    def _run(self):
        cl = None
        try:
            cfg = self._cfg()
            if not cfg.get("model"):
                raise LLMError("auth", "还没有配置大模型，请在设置里填写接口和密钥")
            cl = Client(cfg)
            self._status()
            self._loop(cl)
        except (Stopped, runtime.Stopped):
            self.add({"role": "note", "kind": "stopped", "text": "已停止"})
        except LLMError as e:
            self.add({"role": "note", "kind": "error", "code": e.code, "text": str(e)})
        except Exception as e:
            config.log_error("对话错误.log", traceback.format_exc())
            self.add({"role": "note", "kind": "error", "code": "internal", "text": config.full(e) or f"程序内部出错：{type(e).__name__}：{str(e)[:300]}"})
        finally:
            self.live, self._buf, self.job, self.pending = {}, [], None, None
            q, self.queue = self.queue, []
            self.thread = None
            self._status()
            if q:                                                     # 收尾时（包括点了停止以后）又说了话，接着处理；停止时已经清掉之前排队的
                for m in q[:-1]:
                    self._user(m)
                self.send(q[-1]["text"], q[-1]["images"], q[-1]["files"])

    def _loop(self, cl):
        rules = config.settings().get("instructions") or ""
        fails: dict = {}
        last_used = next((m["usage"]["input"] + m["usage"]["output"] for m in reversed(self.msgs) if m["role"] in ("assistant", "compact") and m.get("usage")), 0)
        limit = min(0.7 * context_limit(self._cfg()), 200_000)
        cut = 0
        for n in range(ROUNDS):
            if last_used > limit:
                self._compact(cl, rules)
                last_used = 0
            self.live = {"blocks": []}
            h = self._head(rules)
            cl.unbind = bool(h.get("drop"))
            try:
                r = cl.reply(h["system"], self.history(), h["tools"], self._on, self.halt.is_set)
            except LLMError as e:
                if e.code == "bound" and not cl.unbind:               # 历史和当初的不一样了：让接口丢掉对不上的思考内容，这段对话以后都这样
                    self._head(rules, drop=True)
                    continue
                if e.code != "context":
                    raise
                self._compact(cl, rules)
                last_used = 0
                continue
            self._flush()
            u = r.get("usage") or {}
            last_used = u.get("input", 0) + u.get("output", 0)
            self.live = {}
            self.add({"role": "assistant", "blocks": r["blocks"], "usage": u, "model": cl.model, "stop": r["stop"], **({"raw": r["raw"]} if r.get("raw") else {})})
            calls = [b for b in r["blocks"] if b["type"] == "tool"]
            if not calls:
                if r["stop"] == "pause":
                    continue
                if r["stop"] == "length" and cut < 3:
                    cut += 1
                    self.add({"role": "user", "text": "（回答太长被截断了，请接着写完，不要重复前面的内容）", "auto": True, "images": [], "files": []})
                    continue
                if self.queue:
                    self._deliver()
                    continue
                return
            done = self._tools(cl, calls, fails, r["stop"] == "length")
            self._deliver()
            if done:
                return
        self.add({"role": "note", "kind": "info", "text": f"已经连续做了 {ROUNDS} 步，先停下来。点“继续”可以接着做"})

    def _deliver(self):
        """把用户中途说的话交给模型。"""
        if self.halt.is_set():                                        # 已经点了停止：留到停下以后作为新的一句话处理
            return
        with self.lock:
            q, self.queue = self.queue, []
        for m in q:
            self._user(m)
        if q:
            self._status()

    def _tools(self, cl, calls, fails, cut):
        res, done = [], False
        try:
            for b in calls:
                if self.halt.is_set():
                    raise runtime.Stopped("已停止")
                self.job = runtime.Job()
                self.live = {"tool": {"id": b["id"], "name": b["name"], "args": _brief(b.get("args"))}, "results": [_ui(r) for r in res], "since": time.time()}
                self.emit("tool", self.live)
                t, self.held = time.time(), 0
                o = tools.call(self._ctx(cl), b["name"], None if cut and b is calls[-1] and b.get("args") is None else b.get("args"))
                if o.error:
                    k = b["name"] + json.dumps(b.get("args"), sort_keys=True, ensure_ascii=False, default=str)
                    fails[k] = fails.get(k, 0) + 1
                    if fails[k] >= 2:
                        o.text += "\n（同样的调用已经失败两次，不要再重复，换一种做法或者问用户。）"
                ctx = self._ctx(cl)
                res.append({"id": b["id"], "name": b["name"], "text": o.text, "images": [ctx.rel(p) for p in o.images], "error": o.error, "ui": o.ui, "seconds": round(time.time() - t - self.held, 1)})
                done |= b["name"] == "ask_user" and not o.error
        except (runtime.Stopped, Stopped):
            have = {r["id"] for r in res}
            res += [{"id": b["id"], "name": b["name"], "text": "用户停止了这一步。", "images": [], "error": True, "ui": {"line": "已停止"}, "seconds": 0} for b in calls if b["id"] not in have]
            self.live = {}
            self.add({"role": "tool", "results": res})
            raise
        self.live = {}
        self.add({"role": "tool", "results": res})
        return done

    def _compact(self, cl, rules):
        """对话太长：让模型写一份交接摘要，之后从摘要开始。"""
        self.live = {"say": "对话很长了，正在整理前面的内容"}
        self.emit("say", self.live["say"])
        h, p = self.history(), self._head(rules)
        cl.unbind = bool(p.get("drop"))
        try:
            r = cl.reply(p["system"], h + [{"role": "user", "text": prompt.HANDOVER}], p["tools"], None, self.halt.is_set)
            t = "".join(b["text"] for b in r["blocks"] if b["type"] == "text").strip()
        except LLMError as e:
            if e.code != "context":
                raise
            t = ""
        if not t:                                                     # 连摘要都写不下：只留用户说过的话
            t = "用户说过的话：\n" + "\n".join("- " + m["text"][:1500] for m in self.msgs if m["role"] == "user" and not m.get("auto"))
        last = next((m for m in reversed(self.msgs) if m["role"] == "user" and not m.get("auto")), None)
        if last:
            t += "\n\n用户最近一条消息的原文：\n" + last["text"]
        self.add({"role": "compact", "text": t, "context": "<项目当前状态>\n" + tools.state_text(self._ctx()) + "\n</项目当前状态>\n\n请接着往下做。"})


def mode(folder) -> str:
    """这个项目做到哪里要停下来等用户：项目自己的选择，没有就用设置里的，再没有就是每一步都等。"""
    m = (read_json(Path(folder) / "项目.json", {}) or {}).get("mode") or config.settings().get("mode")
    return m if m in MODES else "step"


def _brief(a):
    """工具参数的简短形式，给界面显示。"""
    return {k: (v if not isinstance(v, str) or len(v) < 4000 else v[:4000] + "…") for k, v in (a or {}).items()}


def _ui(r):
    return {k: r[k] for k in ("id", "name", "error", "ui", "seconds")}
