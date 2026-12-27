"""接大模型。两种接口：OpenAI 兼容（DeepSeek、通义、智谱、Kimi、OpenAI、Ollama 和各种中转）和 Anthropic。

对话在内部用统一的格式保存：
  {"role": "user", "text": ..., "images": [图片路径]}
  {"role": "assistant", "blocks": [{"type": "think"|"text"|"tool", ...}], "raw": 原样回传给 Anthropic 的内容}
  {"role": "tool", "results": [{"id", "name", "text", "images": [], "error": bool}]}
发给模型之前再转成各家的格式。历史只追加、不改写，这样服务端的缓存能一直用上。
"""
from __future__ import annotations

import base64
import io
import json
import queue
import random
import re
import threading
import time
from functools import lru_cache
from pathlib import Path

import httpx

from ..config import SimError

AGENT = "vibe-simulation/1.0"
PRESETS = [
    {"id": "deepseek", "name": "DeepSeek", "api": "openai", "base_url": "https://api.deepseek.com/v1", "keys": "https://platform.deepseek.com/api_keys", "prefer": ["deepseek-v4.1-flash", "deepseek-flash", "deepseek-v4-pro"]},
    {"id": "anthropic", "name": "Claude（Anthropic）", "api": "anthropic", "base_url": "", "keys": "https://platform.claude.com/settings/keys", "prefer": ["claude-opus-5-6"]},
    {"id": "qwen", "name": "通义千问（阿里云百炼）", "api": "openai", "base_url": "https://dashscope.aliyuncs.com/compatible-mode/v1", "keys": "https://bailian.console.aliyun.com/"},
    {"id": "zhipu", "name": "智谱 GLM", "api": "openai", "base_url": "https://open.bigmodel.cn/api/paas/v4", "keys": "https://open.bigmodel.cn/usercenter/apikeys"},
    {"id": "kimi", "name": "Kimi（月之暗面）", "api": "openai", "base_url": "https://api.moonshot.cn/v1", "keys": "https://platform.moonshot.cn/console/api-keys"},
    {"id": "openai", "name": "OpenAI", "api": "openai", "base_url": "https://api.openai.com/v1", "keys": "https://platform.openai.com/api-keys"},
    {"id": "gemini", "name": "Google Gemini", "api": "openai", "base_url": "https://generativelanguage.googleapis.com/v1beta/openai", "keys": "https://aistudio.google.com/apikey"},
    {"id": "openrouter", "name": "OpenRouter", "api": "openai", "base_url": "https://openrouter.ai/api/v1", "keys": "https://openrouter.ai/keys"},
    {"id": "ollama", "name": "本机 Ollama", "api": "openai", "base_url": "http://127.0.0.1:11434/v1", "keys": "", "free": True},
    {"id": "custom", "name": "其他接口（OpenAI 兼容）", "api": "openai", "base_url": "", "keys": ""},
]


class LLMError(SimError):
    """code: auth、quota、rate、context、server、network、vision、bad、refusal。"""

    def __init__(self, code, msg):
        super().__init__(msg)
        self.code = code


class Stopped(Exception):
    """用户按了停止。"""


def url(base: str) -> str:
    """用户可能填得不完整或多填，统一成不带尾巴的地址。"""
    b = (base or "").strip().rstrip("/")
    if b and "://" not in b:
        b = "https://" + b
    for tail in ("/chat/completions", "/models", "/messages", "/completions"):
        b = b.removesuffix(tail)
    return b.rstrip("/")


def explain(status: int, body: str) -> LLMError:
    """把接口返回的错误翻译成能照着做的话。"""
    try:
        d = json.loads(body)
        d = d[0] if isinstance(d, list) and d else d
        e = d.get("error", d) if isinstance(d, dict) else d
        m = (e.get("message") or e.get("msg") or json.dumps(e, ensure_ascii=False)) if isinstance(e, dict) else str(e)
        code = str(e.get("code") or e.get("type") or "") if isinstance(e, dict) else ""
    except ValueError:
        m, code = re.sub(r"<[^>]+>", " ", body).strip(), ""
    m = re.sub(r"sk-[\w-]{6,}", "sk-…", " ".join(m.split()))[:400]
    low = (m + " " + code).lower()
    if "bound to a different conversation" in low:
        return LLMError("bound", f"这段对话的历史和当初的不一致：{m}")
    if status in (401, 403):
        return LLMError("auth", f"大模型接口不接受这个密钥（{status}）：{m}。请在设置里检查接口地址和密钥")
    if status == 402 or "insufficient" in low or "quota" in low and "rate" not in low or "balance" in low or "余额" in m:
        return LLMError("quota", f"大模型账户的余额或额度不够了：{m}")
    if status == 429:
        return LLMError("rate", f"大模型接口限流：{m}")
    if status == 404 or "model_not_found" in low or "does not exist" in low and "model" in low:
        return LLMError("bad", f"接口地址不对，或者没有这个模型（{status}）：{m}")
    if any(w in low for w in ("context length", "context_length", "maximum context", "too many tokens", "prompt is too long", "input is too long", "exceeds the limit of")) and "max_tokens" not in low.split("context")[0]:
        return LLMError("context", f"对话太长，超出模型的上限：{m}")
    if any(w in low for w in ("multimodal", "image", "vision", "图片", "图像")):
        return LLMError("vision", f"这个模型不能看图：{m}")
    if status >= 500:
        return LLMError("server", f"大模型服务出错（{status}）：{m}")
    return LLMError("bad", f"大模型接口报错（{status}）：{m}")


def data_uri(path) -> tuple[str, str]:
    """图片缩到模型够用的大小再发，省流量。同一张图每次的结果相同。"""
    return _shrink(str(path), Path(path).stat().st_mtime_ns)


@lru_cache(maxsize=48)
def _shrink(path, _stamp, side=1280):
    from PIL import Image
    b = Path(path).read_bytes()
    try:
        im = Image.open(io.BytesIO(b))
        if max(im.size) > side:
            im.thumbnail((side, side), Image.LANCZOS)
        if im.mode in ("RGBA", "LA", "P"):
            im = im.convert("RGBA")
            bg = Image.new("RGB", im.size, "white")
            bg.paste(im, mask=im.getchannel("A"))
            im = bg
        o = io.BytesIO()
        im.convert("RGB").save(o, "JPEG", quality=86, optimize=True)
        return "image/jpeg", base64.b64encode(o.getvalue()).decode()
    except OSError as e:
        raise LLMError("bad", f"图片 {Path(path).name} 打不开：{e}") from None


def tool_args(text: str):
    """解析工具参数。模型偶尔会给出不严格的 JSON，能明确修好的就修好，否则返回 None。"""
    t = (text or "").strip()
    if not t:
        return {}
    for f in (lambda s: s, lambda s: re.sub(r",\s*([}\]])", r"\1", s), lambda s: re.sub(r"^```(?:json)?\s*|\s*```$", "", s)):
        try:
            v = json.loads(f(t), strict=False)
            if isinstance(v, str):                                    # 有的接口把 JSON 又包了一层引号
                v = json.loads(v, strict=False)
            return v if isinstance(v, dict) else None
        except ValueError:
            continue
    return None


def _patient(call, on, stopped):
    """在另一个线程里读接口：接口半天不回话时，按停止也能马上停。回调仍在原来的线程里执行。"""
    box, over = queue.Queue(), threading.Event()

    def work():
        try:
            box.put(("done", call(lambda *a: over.is_set() or box.put(("on", a)), over.is_set)))
        except BaseException as e:
            box.put(("error", e))
    threading.Thread(target=work, daemon=True, name="llm").start()
    try:
        while True:
            if stopped():
                raise Stopped()
            try:
                k, v = box.get(timeout=0.2)
            except queue.Empty:
                continue
            if k == "on":
                on(*v)
            elif k == "done":
                return v
            else:
                raise v
    finally:
        over.set()


class Client:
    """cfg: {api, base_url, api_key, model, vision, effort, max_tokens}"""

    def __init__(self, cfg: dict):
        self.cfg = dict(cfg)
        self.api = cfg.get("api") or "openai"
        self.model = cfg.get("model") or ""
        self.vision = bool(cfg.get("vision"))
        self.base = url(cfg.get("base_url"))
        self.key = (cfg.get("api_key") or "").strip()
        self.drop: set = set()                                        # 这个接口不支持的可选参数，第一次报错后记下来
        self.unbind = False                                           # Claude：历史对不上时丢掉旧的思考内容，而不是报错
        self.limit = int(cfg.get("max_tokens") or 16000)

    # ---- 模型列表
    def models(self) -> list[str]:
        if self.api == "anthropic":
            try:
                return [m.id for m in self._anthropic().models.list(limit=100)]
            except Exception as e:
                raise self._convert(e) from None
        try:
            r = httpx.get(self.base + "/models", headers=self._head(), timeout=25, follow_redirects=False)
        except (httpx.HTTPError, httpx.InvalidURL, ValueError) as e:
            raise LLMError("network", f"连不上 {self.base or '（没有填地址）'}：{e or type(e).__name__}") from None
        if r.status_code != 200:
            raise explain(r.status_code, r.text)
        try:
            d = r.json()
            return sorted({str(m.get("id") or m.get("name")) if isinstance(m, dict) else str(m) for m in (d.get("data") or d.get("models") or [] if isinstance(d, dict) else d)})
        except (ValueError, AttributeError):
            raise LLMError("bad", "这个地址返回的不是模型列表，请检查接口地址（一般以 /v1 结尾）") from None

    def _head(self):
        return {"User-Agent": AGENT, "Content-Type": "application/json", **({"Authorization": f"Bearer {self.key}"} if self.key else {})}

    # ---- 一次回答
    def reply(self, system: str, history: list, tools: list, on=None, stopped=None, tries=7) -> dict:
        """返回 {"blocks": [...], "stop": "end"|"tool"|"length", "usage": {...}, "raw": ...}。on(kind, text) 收流式内容：think、text、tool（工具名）、args、reset。
        限流和服务器错误自动等一会儿再试。"""
        on = on or (lambda *a: None)
        stopped = stopped or (lambda: False)
        k = 0
        while True:
            try:
                return _patient(lambda on, stopped: (self._claude if self.api == "anthropic" else self._openai)(system, history, tools, on, stopped), on, stopped)
            except LLMError as e:
                if e.code == "vision" and self.vision:                # 其实不能看图：以后都不发图
                    self.vision = False
                    on("vision", "")
                    continue
                if e.code not in ("rate", "server", "network") or k >= tries - 1:
                    raise
                wait = min(getattr(e, "wait", 0) or 2 ** k * 1.5 + random.random(), 60)
                k += 1
                on("reset", f"{'接口限流' if e.code == 'rate' else '接口暂时出错' if e.code == 'server' else '网络不稳'}，{wait:.0f} 秒后重试（第 {k} 次）")
                t = time.time() + wait
                while time.time() < t:
                    if stopped():
                        raise Stopped() from None
                    time.sleep(0.2)

    # ---- OpenAI 兼容
    def _messages(self, system, history):
        out = [{"role": "system", "content": system}]

        def pics(text, images):
            return [{"type": "text", "text": text}, *[{"type": "image_url", "image_url": {"url": "data:%s;base64,%s" % data_uri(p)}} for p in images if Path(p).exists()]]
        for m in history:
            if m["role"] == "user":
                im = m.get("images") if self.vision else None
                out.append({"role": "user", "content": pics(m["text"], im) if im else m["text"]})
            elif m["role"] == "assistant":
                q = {"role": "assistant", "content": "".join(b["text"] for b in m["blocks"] if b["type"] == "text")}
                for b in m["blocks"]:                                 # 思考过程原样传回，字段名用接口自己用的那个
                    if b["type"] == "think" and b.get("field"):
                        q[b["field"]] = q.get(b["field"], "") + b["text"]
                t = [{"id": b["id"], "type": "function", "function": {"name": b["name"], "arguments": json.dumps(b["args"], ensure_ascii=False) if b.get("args") is not None else "{}"}} for b in m["blocks"] if b["type"] == "tool"]
                if t:
                    q["tool_calls"] = t
                    q["content"] = q["content"] or None
                out.append(q)
            elif m["role"] == "tool":
                im = []
                for r in m["results"]:
                    out.append({"role": "tool", "tool_call_id": r["id"], "content": r["text"] or "（没有输出）"})
                    im += r.get("images") or []
                if im and self.vision:                                # 多数接口不允许工具结果里带图，放到紧接着的一条里
                    out.append({"role": "user", "content": pics("（上面工具返回的图片）", im)})
        return out

    def _openai(self, system, history, tools, on, stopped):
        body = {"model": self.model, "messages": self._messages(system, history), "stream": True}
        if tools:
            body["tools"] = [{"type": "function", "function": {"name": t["name"], "description": t["description"], "parameters": t["parameters"]}} for t in tools]
        if "usage" not in self.drop:
            body["stream_options"] = {"include_usage": True}
        if self.cfg.get("effort") and "effort" not in self.drop:
            body["reasoning_effort"] = self.cfg["effort"]
        if "max" not in self.drop:
            body["max_completion_tokens" if "max_tokens" in self.drop else "max_tokens"] = self.limit
        blocks, calls, stop, usage = [], {}, None, {}

        def add(kind, text, field=None):
            if not blocks or blocks[-1]["type"] != kind:
                blocks.append({"type": kind, "text": "", **({"field": field} if field else {})})
            blocks[-1]["text"] += text
            on(kind, text)
        try:
            with httpx.stream("POST", self.base + "/chat/completions", headers=self._head(), json=body, timeout=httpx.Timeout(240, connect=20), follow_redirects=False) as r:
                if r.status_code != 200:
                    e = explain(r.status_code, r.read().decode("utf-8", "replace"))
                    if e.code == "bad" and r.status_code in (400, 422) and self._adapt(str(e)):
                        return self._openai(system, history, tools, on, stopped)
                    e.wait = float(r.headers.get("retry-after") or 0) if re.fullmatch(r"[\d.]+", r.headers.get("retry-after") or "") else 0
                    raise e
                for line in r.iter_lines():
                    if stopped():
                        raise Stopped()
                    if not line.startswith("data:"):
                        continue
                    s = line[5:].strip()
                    if s == "[DONE]":
                        break
                    try:
                        x = json.loads(s)
                    except ValueError:
                        continue
                    if x.get("error"):
                        raise explain(int(x["error"].get("status") or 500) if isinstance(x["error"], dict) and str(x["error"].get("status", "")).isdigit() else 500, json.dumps(x, ensure_ascii=False))
                    usage = x.get("usage") or usage
                    for c in x.get("choices") or []:
                        d = c.get("delta") or c.get("message") or {}
                        for f in ("reasoning_content", "reasoning"):
                            if isinstance(d.get(f), str) and d[f]:
                                add("think", d[f], f)
                                break
                        if isinstance(d.get("content"), str) and d["content"]:
                            add("text", d["content"])
                        for i, q in enumerate(d.get("tool_calls") or []):
                            k = q.get("index", i) if q.get("index") is not None else i
                            f = q.get("function") or {}
                            z = calls.get(k)
                            if z is None or q.get("id") and z["id"] and q["id"] != z["id"] and f.get("name"):
                                k = k if z is None else max(calls) + 1
                                z = calls[k] = {"type": "tool", "id": "", "name": "", "json": ""}
                                blocks.append(z)
                            z["id"] = z["id"] or q.get("id") or ""
                            if f.get("name") and not z["name"]:
                                z["name"] = f["name"]
                                on("tool", z["name"])
                            a = f.get("arguments")
                            if a:
                                a = a if isinstance(a, str) else json.dumps(a, ensure_ascii=False)
                                z["json"] += a
                                on("args", a)
                        stop = c.get("finish_reason") or stop
        except (httpx.HTTPError, httpx.InvalidURL) as e:
            raise LLMError("network", f"和大模型的连接断了：{e or type(e).__name__}") from None
        blocks = [b for b in blocks if b["type"] == "tool" or b["text"]]
        if not blocks:
            raise LLMError("server", "大模型返回了空内容")
        split_think(blocks)
        for i, b in enumerate(b for b in blocks if b["type"] == "tool"):
            b["id"] = b["id"] or f"call_{int(time.time() * 1000)}_{i}"
            b["args"] = tool_args(b["json"])
            if b["args"] is not None:
                b.pop("json")
        cached = (usage.get("prompt_tokens_details") or {}).get("cached_tokens") or usage.get("prompt_cache_hit_tokens") or 0
        return {"blocks": blocks, "stop": "tool" if any(b["type"] == "tool" for b in blocks) and stop != "length" else "length" if stop == "length" else "end", "usage": {"input": usage.get("prompt_tokens") or 0, "output": usage.get("completion_tokens") or 0, "cached": cached}}

    def _adapt(self, msg: str) -> bool:
        """接口不认识某个可选参数时去掉它再试一次。"""
        m = msg.lower()
        for word, name in (("stream_options", "usage"), ("include_usage", "usage"), ("reasoning_effort", "effort"), ("max_completion_tokens", "max_tokens"), ("max_tokens", "max")):
            if word in m and name not in self.drop:
                n = re.search(r"(?:less than or equal to|at most|maximum|\[1,|<=|不超过|最大)\D{0,30}(\d{4,6})", msg)
                if name in ("max", "max_tokens") and n and int(n[1]) < self.limit:
                    self.limit = int(n[1])
                    return True
                self.drop.add(name)
                return True
        return False

    # ---- Anthropic
    def _anthropic(self):
        import anthropic
        kw = {"max_retries": 0, "timeout": 600.0}
        if self.key:
            kw["api_key"] = self.key
        if self.base:
            kw["base_url"] = self.base.removesuffix("/v1")
        return anthropic.Anthropic(**kw)

    def _convert(self, e):
        import anthropic
        if isinstance(e, anthropic.APIStatusError):
            x = explain(e.status_code, e.response.text if e.response is not None else str(e))
            if e.status_code == 529:
                x.code = "server"
            return x
        if isinstance(e, anthropic.APIConnectionError):
            return LLMError("network", f"连不上 Anthropic：{e}")
        if isinstance(e, anthropic.AnthropicError):
            return LLMError("auth", f"还没有配置 Anthropic 的密钥：{e}")
        return e

    def _claude(self, system, history, tools, on, stopped):
        import anthropic

        def pics(text, images):
            return [{"type": "text", "text": text or "（没有输出）"}, *[{"type": "image", "source": dict(zip(("type", "media_type", "data"), ("base64", *data_uri(p))))} for p in (images or []) if self.vision and Path(p).exists()]]
        msgs = []
        for m in history:
            if m["role"] == "user":
                msgs.append({"role": "user", "content": pics(m["text"], m.get("images"))})
            elif m["role"] == "assistant":
                c = m.get("raw") or [{"type": "text", "text": b["text"]} if b["type"] == "text" else {"type": "tool_use", "id": b["id"], "name": b["name"], "input": b.get("args") or {}} for b in m["blocks"] if b["type"] != "think" and (b["type"] == "tool" or b["text"].strip())]
                if c:
                    msgs.append({"role": "assistant", "content": c})
            else:
                msgs.append({"role": "user", "content": [{"type": "tool_result", "tool_use_id": r["id"], "content": pics(r["text"], r.get("images")), **({"is_error": True} if r.get("error") else {})} for r in m["results"]]})
        kw = dict(model=self.model, max_tokens=max(self.limit, 32000), system=system, messages=msgs, cache_control={"type": "ephemeral"}, tools=[{"name": t["name"], "description": t["description"], "input_schema": t["parameters"], "eager_input_streaming": True} for t in tools])
        if "haiku-4" not in self.model:
            kw["thinking"] = {"type": "adaptive", "display": "summarized"}
            kw["output_config"] = {"effort": self.cfg.get("effort") or "medium"}
            if self.unbind:
                kw["thinking"]["block_binding"] = {"prefix_mismatch_behavior": "drop_block"}
                kw["betas"] = ["thinking-binding-controls-2026-08-01"]
        if re.search(r"(opus|sonnet|fable|mythos)-5", self.model) and not self.base:
            kw.update(betas=[*kw.get("betas", []), "server-side-fallback-2026-07-01"], fallbacks="default")
        for go in range(3):
            try:
                with self._anthropic().beta.messages.stream(**kw) as s:
                    for ev in s:
                        if stopped():
                            raise Stopped()
                        if ev.type == "content_block_start" and ev.content_block.type == "tool_use":
                            on("tool", ev.content_block.name)
                        elif ev.type == "content_block_delta":
                            d = ev.delta
                            if d.type == "text_delta":
                                on("text", d.text)
                            elif d.type == "thinking_delta":
                                on("think", d.thinking)
                            elif d.type == "input_json_delta":
                                on("args", d.partial_json)
                    r = s.get_final_message()
                break
            except ValueError:                                        # 工具参数不是合法 JSON，重新来一次
                if go == 2:
                    raise LLMError("server", "大模型连续三次给出了无法解析的工具参数") from None
                on("reset", "工具参数不完整，重新生成")
            except anthropic.AnthropicError as e:
                raise self._convert(e) from None
        if r.stop_reason in ("refusal", "schema_enforcement_failed"):
            raise LLMError("refusal", "模型拒绝了这个请求，换一种说法再试")
        raw = [b.model_dump(mode="json", exclude_none=True, by_alias=True) for b in r.content]
        blocks = [{"type": "text", "text": b.text} if b.type == "text" else {"type": "think", "text": b.thinking} if b.type == "thinking" else {"type": "tool", "id": b.id, "name": b.name, "args": dict(b.input or {})} for b in r.content if b.type in ("text", "thinking", "tool_use")]
        u = r.usage
        c = u.cache_read_input_tokens or 0
        return {"blocks": blocks, "raw": raw, "stop": {"tool_use": "tool", "max_tokens": "length", "pause_turn": "pause"}.get(r.stop_reason, "end"), "usage": {"input": (u.input_tokens or 0) + c + (u.cache_creation_input_tokens or 0), "output": u.output_tokens or 0, "cached": c}}


def split_think(blocks):
    """有的接口把思考过程用 <think> 标签混在正文里，拆出来。"""
    for i, b in enumerate(blocks):
        if b["type"] == "text" and "</think>" in b["text"]:
            a, _, c = b["text"].partition("</think>")
            blocks[i:i + 1] = [{"type": "think", "text": a.replace("<think>", "").strip()}, *([{"type": "text", "text": c.lstrip()}] if c.strip() else [])]
            return


def check(cfg: dict) -> dict:
    """第一次配置时的连接测试：能不能对话、能不能调用工具、能不能看图。"""
    import tempfile

    from PIL import Image, ImageDraw
    c = Client({**cfg, "vision": True, "max_tokens": 3000})
    t = time.time()
    tool = [{"name": "set_number", "description": "记录一个数字", "parameters": {"type": "object", "properties": {"value": {"type": "number", "description": "数字"}}, "required": ["value"]}}]
    r = c.reply("你是测试助手。", [{"role": "user", "text": "请调用 set_number 工具，把 value 设为 42。"}], tool, tries=4)
    ok = any(b["type"] == "tool" and b["name"] == "set_number" and float((b.get("args") or {}).get("value", 0)) == 42 for b in r["blocks"])
    out = {"ok": True, "tools": ok, "seconds": round(time.time() - t, 1), "vision": False}
    if not ok:
        out["warning"] = "这个模型没有按要求调用工具，没法驱动仿真流程，请换一个支持工具调用（function calling）的模型"
        return out
    im = Image.new("RGB", (320, 160), "white")
    ImageDraw.Draw(im).ellipse((100, 20, 220, 140), fill=(220, 30, 30))
    b = io.BytesIO()
    im.save(b, "PNG")
    with tempfile.TemporaryDirectory() as d:
        f = Path(d) / "t.png"
        f.write_bytes(b.getvalue())
        try:
            r = c.reply("你是测试助手。", [{"role": "user", "text": "图里是什么形状、什么颜色？用中文回答，不超过十个字。", "images": [str(f)]}], [], tries=5)
            s = "".join(b["text"] for b in r["blocks"] if b["type"] == "text").lower()
            out["vision"] = c.vision and any(w in s for w in ("红", "red")) and any(w in s for w in ("圆", "circle", "球"))
        except LLMError as e:
            out["vision_error"] = str(e)
    return out
