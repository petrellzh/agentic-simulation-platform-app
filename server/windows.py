"""只在 Windows 上用到的系统功能。"""
from __future__ import annotations

import ctypes
import os
import shutil
from pathlib import Path

_job = None                                                           # 句柄要一直留着，进程结束时系统自动关掉


def prepare():
    """服务启动时调用一次：求解器崩溃时不弹系统对话框；服务一结束，它启动的求解器全部跟着结束。"""
    global _job
    k = ctypes.WinDLL("kernel32", use_last_error=True)
    k.SetErrorMode(0x0001 | 0x0002 | 0x8000)                          # 不弹“找不到磁盘”“已停止工作”“找不到文件”，子进程会继承

    class Basic(ctypes.Structure):
        _fields_ = [("a", ctypes.c_int64), ("b", ctypes.c_int64), ("flags", ctypes.c_uint32), ("lo", ctypes.c_size_t), ("hi", ctypes.c_size_t), ("n", ctypes.c_uint32), ("aff", ctypes.c_size_t), ("prio", ctypes.c_uint32), ("sched", ctypes.c_uint32)]

    class Limits(ctypes.Structure):
        _fields_ = [("basic", Basic), ("io", ctypes.c_uint64 * 6), ("mem", ctypes.c_size_t * 4)]
    k.CreateJobObjectW.restype = k.GetCurrentProcess.restype = ctypes.c_void_p
    k.CreateJobObjectW.argtypes = [ctypes.c_void_p, ctypes.c_wchar_p]
    k.SetInformationJobObject.argtypes = [ctypes.c_void_p, ctypes.c_int, ctypes.c_void_p, ctypes.c_uint32]
    k.AssignProcessToJobObject.argtypes = [ctypes.c_void_p, ctypes.c_void_p]
    q = Limits()
    q.basic.flags = 0x2000 | 0x0800                                   # 关闭句柄时结束全部进程；允许 MPI 的管理进程自己脱离
    j = k.CreateJobObjectW(None, None)
    if j and k.SetInformationJobObject(j, 9, ctypes.byref(q), ctypes.sizeof(q)) and k.AssignProcessToJobObject(j, k.GetCurrentProcess()):
        _job = j


def recycle(d: Path) -> bool:
    """放进回收站，可以还原。太大的（回收站放不下，系统会直接永久删除）不放，返回 False。"""
    size = sum(f.stat().st_size for f in d.rglob("*") if f.is_file())
    if size > min(3e9, 0.01 * shutil.disk_usage(d).total):
        return False

    class Op(ctypes.Structure):
        _fields_ = [("hwnd", ctypes.c_void_p), ("func", ctypes.c_uint), ("src", ctypes.c_wchar_p), ("dst", ctypes.c_wchar_p), ("flags", ctypes.c_uint16), ("aborted", ctypes.c_int), ("maps", ctypes.c_void_p), ("title", ctypes.c_wchar_p)]
    f = ctypes.WinDLL("shell32").SHFileOperationW
    f.argtypes = [ctypes.POINTER(Op)]
    q = Op(None, 3, os.path.abspath(d) + "\0", None, 0x0040 | 0x0010 | 0x0004 | 0x0400 | 0x4000, 0, None, None)      # 允许撤销、不确认、不显示进度和错误；万一要永久删除则先问
    return f(ctypes.byref(q)) == 0 and not q.aborted and not d.exists()
