"""测试用：替身的窗口。TurboGrid、AutoGrid5 的替身都用它把正在做的东西画出来。"""
import os
import sys
import time
import tkinter
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "icem"))
from emulator import managed                                          # noqa: E402


sleep = time.sleep                                                    # 替身会把 time.sleep 换成 Window.wait


class Window:
    def __init__(self, title, back="#e9edf2", full=False):
        """full：占满整个屏幕，把平台的窗口盖住。真的软件打开时常常这样，平台照样要录得到。"""
        t = self.t = tkinter.Tk()
        t.title(title)
        t.geometry("900x620+40+40")
        self.cv = tkinter.Canvas(t, bg=back, highlightthickness=0)
        self.cv.pack(fill="both", expand=True)
        if full:
            t.state("zoomed") if os.name == "nt" else t.geometry(f"{t.winfo_screenwidth()}x{t.winfo_screenheight()}+0+0")
        t.protocol("WM_DELETE_WINDOW", lambda: os._exit(0))            # 用户关掉窗口：真的软件也就退出了
        t.update()
        managed(t)

    def draw(self, lines, color="#103060", text=""):
        """lines: [(n, 3)]，一段段折线。"""
        self.cv.delete("all")
        if lines:
            a = np.concatenate(lines)
            mid = np.arctan2(a[:, 1].mean(), a[:, 0].mean())          # 从叶片正上方偏一点看过去
            c, s = np.cos(mid), np.sin(mid)
            R = np.array([[0.25 * c - 0 * s, 0.25 * s, 0.97], [-s, c, 0.12]])
            lo, hi = (a @ R.T).min(0), (a @ R.T).max(0)
            w, h = max(self.cv.winfo_width(), 300), max(self.cv.winfo_height(), 200)
            k = 0.86 * min(w / max(hi[0] - lo[0], 1e-9), h / max(hi[1] - lo[1], 1e-9))
            for p in lines:
                q = (p @ R.T - (lo + hi) / 2) * k
                self.cv.create_line(*np.c_[w / 2 + q[:, 0], h / 2 - q[:, 1]].ravel().tolist(), fill=color)
        self.cv.create_text(12, 12, anchor="nw", text=text, fill="#203040")
        self.t.update()

    def wait(self, seconds):
        """停一会儿，窗口照样能点。"""
        end = time.time() + seconds
        while time.time() < end:
            self.t.update()
            sleep(0.02)


def grid(g, every=1):
    """一张结构化的面 (ni, nj, 3) 上的线。"""
    return [g[i] for i in {*range(0, len(g), every), len(g) - 1}] + [g[:, j] for j in {*range(0, g.shape[1], every), g.shape[1] - 1}]
