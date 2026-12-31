"""电脑里的商业划网格软件怎样启动，怎样看着它一步步做。ICEM CFD、TurboGrid、AutoGrid5 共用。

平台写好脚本，软件照着做。脚本每到一处就往 progress.txt 里写一行，平台一边读一边告诉界面：
  AT 步骤            开始做这一步
  LOOK 步骤          这一步做完了，结果正显示在它自己的窗口里（界面这时截一张图）
  SHOW 步骤 文件     这一步的网格另外存了一份，平台拿来画
  COUNT 几 一共几    做到第几个了
  NOTE 文字          要告诉用户的话
  PID 编号           软件自己的进程编号：有的启动程序启动完就退出，靠它知道软件还在不在
  FAILED 步骤 原因
  DONE
默认打开它的窗口，用户能看到它在做什么；在选择工具的窗口里可以改成在后台做。开着窗口时出了错，自动退到后台从头再做一遍。
"""
from __future__ import annotations

import os
import re
import threading
import time
from pathlib import Path

from .. import config
from ..config import WIN, SimError
from ..foam import runtime
from . import trace

LOG = "progress.txt"
STAY = 20                                                             # 做完（或者报告没有做成）以后过这么多秒还没有退出，就替它关掉
SLOW = 90                                                             # 一步做了这么多秒还没有动静，提醒一下
WAIT, QUIET = 60, 240                                                 # 启动以后脚本一行都没有执行：过 WAIT 秒提醒一下；窗口开着的，过 QUIET 秒关掉它，改在后台做
LOST = re.compile(r"fail|error|den(y|ied)|can(no|')t|could ?n[o']t|unable|unavailable|not (available|found|respon)|expire|exceed|reached|refus|missing|invalid|is down|no (such|valid|licen)", re.I)
GRACE = 40                                                            # 启动程序不声不响地先退出时，等软件自己露面，等到启动以后这么多秒


def window() -> bool:
    """要不要打开它们的窗口。"""
    return config.settings().get("mesher_window") is not False and (WIN or bool(os.environ.get("DISPLAY")))


def alive(pid) -> bool:
    """这个进程还在不在。"""
    if not pid:
        return False
    if WIN:
        import ctypes
        k = ctypes.windll.kernel32
        h = k.OpenProcess(0x1000, False, int(pid))
        if not h:
            return False
        code = ctypes.c_ulong()
        ok = k.GetExitCodeProcess(h, ctypes.byref(code)) and code.value == 259
        k.CloseHandle(h)
        return bool(ok)
    try:
        os.kill(int(pid), 0)
        return True
    except ProcessLookupError:
        return False
    except OSError:
        return True


class Show:
    """把软件报告的进度变成界面上一步步的画面。
    soft: 软件的名字；steps: {脚本里的步骤: 日志里的叫法}；cmd: (打开窗口时的命令, 在后台时的命令)，给用户看的；files: 可以点开看的文件。
    rows: {脚本里的步骤: (界面上的步骤, 画面, 数字)}。画面是 volume、worst 这样的名字时，用它另存出来的网格来画；是 None 时等最后读回网格再画。
    part(几个) -> 画面：还在建块时先看一眼。read(文件) -> 网格，由各个软件自己给。"""

    def __init__(self, say, name, soft, steps, rows, work, cmd, files, part=None):
        self.say, self.rec, self.name, self.soft, self.steps, self.rows, self.work, self.cmd, self.files, self.part = say, trace.of(say), name, soft, steps, rows, work, cmd, files, part
        self.now, self.file, self.read, self.first, self.told, self.open = "start", {}, None, {}, time.monotonic(), None

    def __call__(self, w):
        if w[0] == "OPEN":                                            # 平台正要启动它：1 打开窗口，0 在后台
            self.open = w[1] == "1"
            self.rec.begin(self.rows["start"][0], cmd=self.cmd[0 if self.open else 1], files=[f"网格/{self.work.name}/{f}" for f in self.files], back=not self.open or None)      # back: 在后台做，界面不用等它的窗口
        elif w[0] == "AT" and w[1] != "start":
            if w[1] in self.rows:
                self.end()
                self.now = w[1]
                self.rec.begin(self.rows[w[1]][0])
            self.say(f"{self.name}：{self.soft} {self.steps.get(w[1], w[1])}")
        elif w[0] == "LOOK":
            self.rec.look(self.rows[self.now][0])
        elif w[0] == "SHOW":
            self.file[w[1]] = self.work / w[2]
        elif w[0] == "COUNT":
            if time.monotonic() - self.told > 1:
                self.told = time.monotonic()
                self.say(f"{self.name}：{self.soft} {self.steps.get(self.now, self.now)} {w[1]}/{w[2]}")
            if self.part and w[1] != w[2]:
                self.rec.peek(self.rows[self.now][0], self.part(int(w[1])))
        elif w[0] == "NOTE":
            self.say(f"{self.name}：{' '.join(w[1:])}")
        elif w[0] == "AGAIN":                                         # 开着窗口没有做成，平台要改在后台从头再来
            self.rec.wait()
            self.rec.again(self.rows["start"][0], " ".join(w[1:]))
            self.now, self.file, self.first = "start", {}, {}
        elif w[0] not in ("PID", "DONE", "FAILED", "TRACE", "AT"):
            self.first[w[0]] = " ".join(w[1:])

    def end(self):
        """正在做的这一步做完了。"""
        key, build, facts = self.rows[self.now]
        if self.now == "start":
            facts = {**facts, "窗口": "已经打开" if self.open else "没有打开，在后台做"}
        f = self.file.get(self.now)
        if isinstance(build, str):
            how, build = build, None
            if f:
                def build(p):
                    M = self.read(f)
                    getattr(p, how)(M)
                    p.facts += trace.kinds(M)
                    f.unlink(missing_ok=True)
        self.rec.stage(key, build, facts)


def last(t, n=6) -> str:
    return "\n".join([x for x in t.splitlines() if x.strip()][-n:])[-800:]


def run(p, start, work: Path, here: str, env, say, job, name, steps, row, show=None):
    """运行脚本，返回 progress.txt 里的所有行。
    p: find.get 的结果；start(要不要窗口) -> 命令；steps: {脚本里的步骤: 界面上的叫法}；row(这一行的几个词) 处理每一行。
    脚本从环境变量 SIM_WINDOW 知道有没有窗口，没有窗口就不用停下来给人看。"""
    retry, show, soft = show is None, window() if show is None else show, p["name"]
    had = {f.name for f in work.iterdir()}
    log, over, at, job = work / LOG, threading.Event(), {"n": 0, "step": "start", "pid": None, "t": time.monotonic(), "told": set()}, job or runtime.Job()
    config.remove(log)

    def look():
        try:
            rows = log.read_text(encoding="utf-8", errors="replace").splitlines(keepends=True)
        except OSError:
            return []
        rows = [r.rstrip("\r\n") for r in rows if r.endswith("\n")]    # 正写到一半的一行下次再读
        for r in rows[at["n"]:]:
            w = r.split(" ")
            at["n"] += 1
            at["t"] = time.monotonic()
            if w[0] == "AT":
                at["step"] = w[1]
            elif w[0] == "PID" and w[1].isdigit():
                at["pid"] = int(w[1])
            row(w)
        return rows

    def tell(k, text):
        if k not in at["told"]:
            at["told"].add(k)
            say(text)

    def watch():
        while not over.wait(0.15 if show else 0.4):
            rows = look()
            idle = time.monotonic() - at["t"]
            if idle > STAY and any(r == "DONE" or r.startswith("FAILED ") for r in rows):      # 已经做到头了，它却没有自己退出（例如在问要不要保存）
                if "shut" not in at["told"]:
                    at["told"].add("shut")
                    at["pid"] and alive(at["pid"]) and stop(at["pid"])
                    job.proc and runtime.kill_tree(job.proc)
            elif not rows and show and retry and idle > QUIET:
                if "quiet" not in at["told"]:
                    at["told"].add("quiet")
                    job.proc and runtime.kill_tree(job.proc)
            elif not rows and idle > WAIT:
                tell("start", f"{name}：{soft} 启动得比平时久，可能在等许可证。" + ("可以再等等；要是它的窗口已经开着，里面却一直没有动，就把那个窗口关掉，平台会改在后台做" if show else f"可以再等等，也可以停止，先单独打开一次 {soft} 看看能不能用"))
            elif rows and show and idle > SLOW:
                tell(at["step"], f"{name}：{soft} 在“{steps.get(at['step'], at['step'])}”这一步做得比较久。它的窗口里弹出了提问，就在那里点确认；弹出的是报错，就把它的窗口关掉，平台会改在后台从头再做一遍；都没有就再等等")
    say(f"{name}：启动 {soft} {p['version']}" + ("，它的窗口会自己打开" if show else "，在后台做，不打开窗口"))
    row(["OPEN", "1" if show else "0"])
    t = threading.Thread(target=watch, daemon=True)
    t.start()
    t0 = time.monotonic()
    try:
        code, out = runtime.stream(start(show), Path(here), {**env, "SIM_WINDOW": "1" if show else "0"}, work / "program.log", job=job)
        while code == 0 and not LOST.search(out) and not at["pid"] and "DONE" not in look() and time.monotonic() - t0 < GRACE:      # 启动程序先退出了，软件可能还在打开
            job.check()
            time.sleep(0.3)
        while at["pid"] and alive(at["pid"]) and not {"DONE"} & set(look()):      # 启动程序先退出了，软件还在做
            job.check()
            time.sleep(0.3)
    except BaseException:
        if at["pid"] and alive(at["pid"]):
            stop(at["pid"])
        raise
    finally:
        over.set()
        t.join(5)
    rows = look()
    if "DONE" in rows:
        return rows
    if t := config.full(where=work):
        raise SimError(f"{soft} 没有划完：{t}")
    bad = next((r for r in rows if r.startswith("FAILED ")), "")
    if unlicensed(out, bad, rows, code, "quiet" in at["told"]):
        raise SimError(f"{soft} 没有拿到许可证（license）。请先单独打开一次 {soft}，确认它能正常使用，再回来划网格。\n" + last(out or bad))
    w, where = bad.split(" ", 2), steps.get(at["step"], at["step"])
    # 是用户自己把窗口关掉的。提醒过“做得比较久”以后才关的不算：多半是它报了错停在那里
    shut = show and rows and not bad and not crashed(code) and at["step"] not in at["told"] and not re.search(r"error|fatal|exception|segmentation", last(out, 3), re.I)
    if show and retry and not shut:                                   # 打不开窗口（远程登录、没有桌面），或者开着窗口时出了错：退到后台再做一遍
        if rows:
            say(f"{name}：{soft} 开着窗口时在“{where}”这一步没有做成，改在后台从头再做一遍")
            row(["AGAIN", f"开着窗口时这一步没有做成，改在后台从头再做一遍。{w[2][:200] if len(w) > 2 else last(out, 1)[:200]}"])
            clear(work, had)
        else:
            say(f"{name}：{soft} 的窗口" + ("开着，脚本却一直没有开始做，改在后台做" if "quiet" in at["told"] else "没有打开成功，改在后台做"))
        return run(p, start, work, here, env, say, job, name, steps, row, False)
    if bad:
        raise SimError(f"{soft} 在“{steps.get(w[1], w[1])}”这一步停下了：{w[2][:400] if len(w) > 2 else ''}\n完整记录在 {work}")
    if not rows:
        raise SimError(f"{soft} 启动了，但没有执行平台写的脚本（退出码 {code}）。请先单独打开一次 {soft}，确认它能正常使用。\n" + last(out))
    if shut:
        raise SimError(f"{soft} 的窗口在“{where}”这一步被关掉了，网格没有划完。重新划一次，等它自己关上。要是它弹出了报错才关的，就在选工具的地方去掉“打开 {soft} 的窗口”前面的勾，改在后台做。\n" + last(out, 3))
    raise SimError(f"{soft} 在“{where}”这一步中途退出了（退出码 {code}）。\n" + last(out))


def unlicensed(out, bad, rows, code, quiet=False) -> bool:
    """是不是没有拿到许可证。有的软件启动时会顺便报一句许可证的信息，那不算。quiet：窗口开着，脚本却没有开始做，平台把它关了。"""
    told = [x for x in [*out.splitlines(), bad] if re.search(r"licen[sc]e", x, re.I)]
    if not rows and not quiet:                                        # 脚本一行都没有执行，日志里又提到了许可证
        return bool(told)
    early = not any(r.startswith("AT ") and r != "AT start" for r in rows)
    lost = any(LOST.search(x) for x in told)
    return lost and (bool(bad) or early or code != 0)


def crashed(code) -> bool:
    """自己崩溃的，不是正常退出：Linux 上是信号，Windows 上是 0xC0000005 这样的异常代码。"""
    return code is not None and (code < 0 or code in (134, 136, 139) or code >= 0xC0000000)


def clear(work: Path, had: set):
    """从头再来之前，把这一遍写出来的文件删掉；日志换个名字留着，查原因用。had：原来就有的文件。"""
    for f in work.iterdir():
        try:
            if f.name in (LOG, "program.log"):
                f.replace(f.with_name("window-" + f.name))
            elif f.name not in had and f.is_file() and not f.name.startswith("window-"):
                f.unlink()
        except OSError:                                               # 还被占着的不管
            pass


def stop(pid):
    """停掉平台启动的那个软件。"""
    import signal
    import subprocess
    try:
        if WIN:
            subprocess.run(["taskkill", "/PID", str(pid), "/T", "/F"], capture_output=True, creationflags=runtime._NOWIN)
        else:
            os.kill(pid, signal.SIGTERM)
    except OSError:
        pass
