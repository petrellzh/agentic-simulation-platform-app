"""主程序一侧：启动后处理进程、发请求、收回答。进程意外退出会自动重启。"""
from __future__ import annotations

import json
import struct
import subprocess
import sys
import threading
from pathlib import Path

from .. import config
from ..config import SimError


class Worker:
    def __init__(self, module="sim.post.worker", name="后处理", rest=0, first=False):
        """rest：闲着超过这么多秒就让进程退出，把内存还给系统；0 表示一直留着。first：处理器忙的时候先照顾它（有人在等，每次又只用一两秒）。"""
        self.module, self.name, self.rest, self.nap, self.first = module, name, rest, None, first
        self.p = None
        self.lock = threading.Lock()
        self.n = 0
        self.log = config.DATA / ".日志" / f"{name}.log"

    def _start(self):
        from ..foam.runtime import python_env
        self.log.parent.mkdir(parents=True, exist_ok=True)
        err = open(self.log, "ab" if self.log.exists() and self.log.stat().st_size < 2e6 else "wb")
        how = config.quiet()
        if self.first and config.WIN:                                 # ABOVE_NORMAL_PRIORITY_CLASS。Windows 上画图进程的优先级比普通程序高，没有显卡时会一直排在前面
            how["creationflags"] |= 0x8000
        self.p = subprocess.Popen([sys.executable, "-m", self.module], stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=err, cwd=config.ROOT, env=python_env(), **how)
        err.close()

    def call(self, op, timeout=300, **kw):
        """返回 bytes（二进制回答）或字典。"""
        with self.lock:
            if self.nap:
                self.nap.cancel()
            if self.p is None or self.p.poll() is not None:
                self._start()
            self.n += 1
            t = threading.Timer(timeout, self._kill)
            t.daemon = True
            t.start()
            try:
                self.p.stdin.write(json.dumps({"id": self.n, "op": op, **{k: str(v) if isinstance(v, Path) else v for k, v in kw.items()}}, ensure_ascii=False, default=float).encode() + b"\n")
                self.p.stdin.flush()
                head = json.loads(self._read(struct.unpack("<I", self._read(4))[0]))
                body = self._read(head["size"])
            except (OSError, struct.error, ValueError) as e:
                code = self.p.poll() if self.p else None
                self._kill()
                raise SimError(f"{self.name}进程中断了（{code if code is not None else type(e).__name__}），已经重新启动，请再试一次。多次出现时看日志 {self.log}") from None
            finally:
                t.cancel()
                if self.rest:
                    self.nap = threading.Timer(self.rest, self._doze)
                    self.nap.daemon = True
                    self.nap.start()
        if not head["ok"]:
            raise SimError(head["error"])
        return body if head["binary"] else json.loads(body)

    def _read(self, n):
        b = b""
        while len(b) < n:
            x = self.p.stdout.read(n - len(b))
            if not x:
                raise OSError("进程已退出")
            b += x
        return b

    def _kill(self):
        if self.p and self.p.poll() is None:
            self.p.kill()

    def _doze(self):
        with self.lock:
            self._kill()

    def close(self):
        self._kill()
