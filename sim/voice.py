"""语音转文字：声音只在本机处理，不上传。识别用 X-ASR 中英文模型，由 sherpa-onnx 运行。

单独的进程（python -m sim.voice），用到语音输入时才启动，出错或占满内存都不影响软件本身。收发方式和后处理进程一样。
模型在 RUNTIME/voice 里：encoder、decoder、joiner、tokens.txt、bpe.vocab、vad.onnx。
"""
from __future__ import annotations

import base64
import functools
import os
import re
import tempfile
from pathlib import Path

import numpy as np

from .config import RUNTIME, WIN, SimError, ascii_path

RATE, BLOCK = 16000, 1600                                             # 界面每 0.1 秒交一块
PAUSE, LONG = 0.9, 18.0                                               # 停顿这么多秒算说完一句；一句超过 LONG 秒就在最近的小停顿处断开
HAN = "\u4e00-\u9fff"
_m: dict = {}


def folder() -> Path:
    return Path(os.environ.get("SIM_VOICE") or RUNTIME / "voice")


def _one(pat):
    f = next(iter(sorted(folder().glob(pat))), None)
    if not f:
        raise SimError("这个安装包里没有语音识别模型，不能用语音输入")
    return _plain(f)


def _plain(f: Path) -> str:
    """识别库在 Windows 上打不开路径里有中文的文件，这时走没有中文的链接。"""
    return str(Path(ascii_path(f.parent)) / f.name) if WIN else str(f)


@functools.cache
def words() -> dict[str, list[str]]:
    """专业词 -> 常见的错误写法。"""
    out = {}
    for x in Path(__file__).with_name("voice_words.txt").read_text(encoding="utf-8").splitlines():
        if x.strip() and not x.startswith("#"):
            w, _, bad = x.partition("=")
            out[w.strip()] = bad.split()
    return out


@functools.cache
def sounds() -> dict[str, list[str]]:
    """字 -> 读音（不带声调），主要的读音在前。"""
    out: dict = {}
    for x in Path(__file__).with_name("voice_sounds.txt").read_text(encoding="utf-8").splitlines():
        if not x.startswith("#"):
            s, _, cs = x.partition(" ")
            a, _, b = cs.partition("|")
            for c in a:
                out.setdefault(c, []).insert(0, s)
            for c in b:
                out.setdefault(c, []).append(s)
    return out


def load():
    if _m:
        return _m
    try:
        import sherpa_onnx as S
    except ImportError as e:
        raise SimError(f"语音识别用不了：{e}") from None
    # 词表按模型的写法：汉字之间加空格。模型不会写的字（湍、耦、轭、捩）先用同音字代替，认出来以后由 fix() 换回来
    have = {x.split(" ")[0].lstrip("▁") for x in Path(_one("tokens.txt")).read_text(encoding="utf-8").splitlines()}
    by = {}
    for c, s in sounds().items():
        if c in have:
            by.setdefault(s[0], c)
    like = lambda c: c if c in have or not re.match(f"[{HAN}]", c) else by.get(sounds().get(c, [""])[0], "")
    with tempfile.NamedTemporaryFile("w", suffix=".txt", encoding="utf-8", newline="\n", delete=False) as f:
        for w in words():
            if re.search(f"[{HAN}]", w) and len(w) > 1 and all(like(c) for c in w):        # 英文缩写加权以后反而会只认出前几个字母，不放进去
                f.write(re.sub(r"\s+", " ", re.sub(f"([{HAN}])", r" \1 ", "".join(map(like, w)))).strip() + "\n")
    try:
        r = S.OfflineRecognizer.from_transducer(encoder=_one("encoder*.onnx"), decoder=_one("decoder*.onnx"), joiner=_one("joiner*.onnx"), tokens=_one("tokens.txt"), num_threads=max(1, min(4, (os.cpu_count() or 2) - 1)),
                                                decoding_method="modified_beam_search", hotwords_file=_plain(Path(f.name)), hotwords_score=float(os.environ.get("SIM_VOICE_BOOST", 1.5)), modeling_unit="bpe", bpe_vocab=_one("bpe.vocab"))
    finally:
        os.unlink(f.name)
    c = S.VadModelConfig()
    c.silero_vad.model, c.silero_vad.threshold, c.silero_vad.min_silence_duration, c.silero_vad.min_speech_duration, c.silero_vad.max_speech_duration = _one("vad.onnx"), 0.4, 0.3, 0.15, 60.0
    c.sample_rate = RATE
    _m.update(S=S, rec=r, vad=c)
    return _m


def speech(a) -> list[tuple[int, int]]:
    """声音里有人说话的各段：(开始, 结束) 采样号。最后一段还没停时，结束就是末尾。"""
    v = _m["S"].VoiceActivityDetector(_m["vad"], buffer_size_in_seconds=130)
    out, k = [], 512
    for i in range(0, len(a) - k + 1, k):
        v.accept_waveform(a[i:i + k])
    talking = v.is_speech_detected()
    v.flush()
    while not v.empty():
        s = v.front
        out.append((s.start, s.start + len(s.samples)))
        v.pop()
    if out and talking:
        out[-1] = (out[-1][0], len(a))
    return out


# ---------------------------------------------------------------- 文字整理
def _split(s):
    m = re.match(r"(zh|ch|sh|[bpmfdtnlgkhjqxrzcsyw]?)(.*)", s)
    return m[1], m[2]


_HEAD = [{"zh", "z", "j"}, {"ch", "c", "q"}, {"sh", "s", "x"}, {"n", "l", "r"}, {"f", "h"}, {"b", "p"}, {"d", "t"}, {"g", "k"}]
_TAIL = [{"an", "ang", "ian", "iang", "uan", "uang"}, {"en", "eng", "in", "ing", "un", "ong", "uan"}, {"a", "ia", "ua"}, {"ai", "uai", "ei"}, {"ui", "ei", "i"}, {"e", "uo", "o"}, {"ao", "iao"}, {"ou", "iu"}, {"u", "v"}, {"ie", "ve", "ue"}]


@functools.cache
def far(a: str, b: str) -> float:
    """两个读音差多少：0 一样，0.25 平翘舌、前后鼻音、n 和 l 不分，0.5 比较接近，9 不是一回事。"""
    if a == b:
        return 0
    blur = lambda s: re.sub(r"([aei])ng$", r"\1n", re.sub(r"^n", "l", re.sub(r"^([zcs])h", r"\1", s)))
    if blur(a) == blur(b):
        return 0.25
    (h, t), (i, u) = _split(a), _split(b)
    if h == i and any(t in g and u in g for g in _TAIL) or t == u and any(h in g and i in g for g in _HEAD):
        return 0.5
    return 9


def fix(t: str) -> str:
    """把读音相同或接近的字改成专业词。只看连续的汉字；本来就是词表里的词不动。"""
    s, han = sounds(), lambda x: bool(re.fullmatch(f"[{HAN}]+", x))
    for w, bad in words().items():
        if han(w):
            for b in bad:
                t = t.replace(b, w)
        else:                                                         # 英文：大小写和连写照词表
            for b in [w, *bad]:
                t = re.sub(r"(?<![A-Za-z])" + re.escape(b).replace("_", r"[\s-]*") + r"(?![A-Za-z])", lambda _: w, t, flags=re.I)
    terms = sorted((w for w in words() if len(w) > 2 and han(w)), key=len, reverse=True)
    lens = sorted({len(w) for w in terms}, reverse=True)
    out, i = "", 0
    while i < len(t):
        hit = None
        for n in lens:                                                # 长的词优先；写对了的不动
            x = t[i:i + n]
            if len(x) < n or not han(x):
                continue
            if x in words():
                hit = x
                break
            best = min(((sum(d), w) for w in terms if len(w) == n for d in [[0 if c == k else min((far(p, q) for p in s.get(c, ["?"]) for q in s.get(k, ["!"])[:2]), default=9) for c, k in zip(x, w)]] if max(d) <= 0.5), default=(9, ""))
            if best[0] <= (0.3 if n == 3 else 0.2 * n):
                hit = best[1]
                break
        out += hit or t[i]
        i += len(hit or t[i])
    return out


_D = {c: i for i, c in enumerate("零一二三四五六七八九")} | {"两": 2, "〇": 0}
_U = "千米|厘米|毫米|微米|纳米|平方|立方|米|秒|分钟|小时|度|瓦|千瓦|兆瓦|牛|千牛|兆牛|帕|千帕|兆帕|吉帕|赫兹|千赫|转|升|毫升|千克|公斤|克|吨|摄氏|开尔文|开|马赫|焦|伏|安|倍|核|步|层网格|个周期|片翅片"


def _num(x: str):
    """中文数字 -> 阿拉伯数字的写法；不是完整的数返回 None。"""
    a, dot, b = x.partition("点")
    if dot and (not b or any(c not in _D for c in b)):
        return None
    if a and all(c in _D for c in a):
        if dot and len(a) > 1:
            return None
        n = "".join(str(_D[c]) for c in a)                            # 一位数，或者逐位念的编号
    else:
        n, cur = 0, None
        for c in a:
            if c in _D:
                cur = _D[c] if c not in "零〇" else None
            else:
                k = {"十": 10, "百": 100, "千": 1000}[c]
                n += (1 if cur is None else cur) * k
                cur = None
                last = k
        n = str(n + (0 if cur is None else cur * (last // 10 if last >= 100 and a[-2] not in "零〇" else 1)))
    return n + ("." + "".join(str(_D[c]) for c in b) if dot else "")


def digits(t: str) -> str:
    """量和编号写成阿拉伯数字：三十米每秒 -> 30米每秒，零点零零一 -> 0.001。二阶、第一层、一个、一下这些不动。"""
    N = "[零〇一二两三四五六七八九十百千]+(?:点[零〇一二三四五六七八九]+)?"
    t = re.sub(f"十的(负?)({N})次方", lambda m: f"10^{'-' if m[1] else ''}{_num(m[2]) or m[2]}", t)
    t = re.sub(f"百分之({N})", lambda m: (_num(m[1]) or m[1]) + "%", t)

    def one(m):
        x, rest = m[0], t[m.end():]
        if t[max(0, m.start() - 1):m.start()] in ("第", "几") and "点" not in x or re.match("[几多来]", rest) and x[-1] in "十百千":
            return x
        big = "点" in x or len(x) > 1 and (any(c in "十百千" for c in x) or len(x) > 2)
        return (_num(x) or x) if big or re.match(_U, rest) or x == "十" and not re.match("分|字|足", rest) else x
    return re.sub(N, one, t)


def tidy(t: str) -> str:
    """去掉中文标点旁边和汉字之间的空格，改专业词，写数字。"""
    t = re.sub(r"\s*([，。？！：；、])\s*", r"\1", t.strip())
    t = re.sub(f"(?<=[{HAN}])\\s+(?=[{HAN}])", "", t)
    return digits(fix(t))


def write(a) -> str:
    if len(a) < 0.2 * RATE:
        return ""
    s = _m["rec"].create_stream()
    s.accept_waveform(RATE, np.concatenate([a, np.zeros(int(0.3 * RATE), np.float32)]))
    _m["rec"].decode_stream(s)
    return tidy(s.result.text)


def hear(a, last=False) -> dict:
    """a：还没定下来的声音。返回 {text 已经说完的字, cut 对应多少采样, live 还在说的字}。"""
    load()
    seg = speech(a)
    keep = max(0, len(a) - int(0.4 * RATE)) // BLOCK * BLOCK          # 结尾留 0.4 秒，免得切掉下一句的开头
    if not seg:
        return {"text": "", "cut": len(a) if last else keep if len(a) > 2 * RATE else 0, "live": ""}
    lo, hi = max(0, seg[0][0] - int(0.25 * RATE)), min(len(a), seg[-1][1] + int(0.25 * RATE))
    if last or len(a) - seg[-1][1] >= PAUSE * RATE:
        t = write(a[lo:hi])
        return {"text": t if last or not t or t[-1] in "，。？！：；、,.?!" else t + "，", "cut": len(a) if last else keep, "live": ""}
    if len(a) > LONG * RATE and len(seg) > 1:                         # 一直没有长停顿：在最靠后的小停顿处断开
        cut = (seg[-2][1] + seg[-1][0]) // 2 // BLOCK * BLOCK
        return {"text": write(a[lo:cut]), "cut": cut, "live": write(a[cut:hi]).rstrip("。，")}
    return {"text": "", "cut": 0, "live": write(a[lo:hi]).rstrip("。，")}


def op_ready(q):
    load()
    return {}


def op_hear(q):
    a = np.frombuffer(base64.b64decode(q["pcm"]), "<i2").astype(np.float32) / 32768
    return hear(a, q.get("last"))


if __name__ == "__main__":
    from .post.worker import main
    main(globals())
