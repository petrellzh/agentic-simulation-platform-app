"""把后台的进度推给界面（SSE）。每个窗口一个队列；窗口断开后自动清掉。"""
from __future__ import annotations

import asyncio
import json
import threading

_clients: dict = {}
_lock = threading.Lock()
_n = 0


def send(ev: dict):
    s = json.dumps(ev, ensure_ascii=False, default=float)
    with _lock:
        cs = list(_clients.values())
    for loop, q in cs:
        try:
            loop.call_soon_threadsafe(_put, q, s)
        except RuntimeError:                                          # 窗口正在关闭
            continue


def _put(q: asyncio.Queue, s: str):
    if q.qsize() > 5000:                                              # 窗口长时间没有响应：清空，让它重新读取全部状态
        while not q.empty():
            q.get_nowait()
        s = json.dumps({"kind": "resync"})
    q.put_nowait(s)


async def stream():
    global _n
    q: asyncio.Queue = asyncio.Queue()
    with _lock:
        _n += 1
        me = _n
        _clients[me] = (asyncio.get_running_loop(), q)
    try:
        yield "retry: 1500\ndata: {\"kind\": \"hello\"}\n\n"
        while True:
            try:
                s = await asyncio.wait_for(q.get(), 15)
                yield f"data: {s}\n\n"
            except asyncio.TimeoutError:
                yield ": \n\n"                                        # 保持连接
    finally:
        with _lock:
            _clients.pop(me, None)
