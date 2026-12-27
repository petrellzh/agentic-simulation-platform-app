"""每个求解程序挑一个官方算例，照原样建起来，只算几步，看能不能运行、结果能不能读。用来确认安装包里的求解程序都能用。

  python tests/programs.py                    全部
  python tests/programs.py interFoam XiFoam   只跑几个程序
  python tests/programs.py --jobs 2 --limit 150 --part 0/2
"""
from __future__ import annotations

import argparse
import json
import os
import shutil
import sys
import tempfile
import threading
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

sys.path[:0] = [str(Path(__file__).resolve().parent.parent), str(Path(__file__).resolve().parent)]
LIST = Path(__file__).with_name("programs.txt")


def picks() -> list:
    """[(求解程序, 算例, 倍数)]，每行“程序 算例 倍数”。一个程序可以有几行；倍数是每个方向的单元数乘几，不写就是 1。"""
    rows = [x.split() for x in LIST.read_text(encoding="utf-8").splitlines() if x.strip() and not x.startswith("#")]
    return [(x[0], x[1], float(x[2]) if len(x) > 2 else 1) for x in rows]


def crashes(since) -> list:
    """Mac 上程序崩溃时，系统写的崩溃报告里出错的那几层函数。"""
    out = []
    for f in sorted((Path.home() / "Library/Logs/DiagnosticReports").glob("*.ips")):
        if f.stat().st_mtime < since:
            continue
        try:
            q = json.loads(f.read_text(encoding="utf-8", errors="replace").split("\n", 1)[1])
            t = next(x for x in q["threads"] if x.get("triggered"))
            lib = [x.get("name", "?") for x in q["usedImages"]]
            out.append(f"{q.get('procName')}：{q.get('exception', {}).get('type')} {q.get('exception', {}).get('signal')} {q.get('termination', {}).get('indicator', '')} {json.dumps(q.get('asi') or {}, ensure_ascii=False)[:300]}\n" + "\n".join(f"    {lib[x['imageIndex']]}  {x.get('symbol', '?')} + {x.get('symbolLocation', x.get('imageOffset'))}" for x in t["frames"][:14]))
        except (ValueError, KeyError, StopIteration, IndexError) as e:
            out.append(f"{f.name} 读不了：{e}")
    return out


def one(app, w, coarse, limit, keep=None):
    from features import official
    from sim.foam import runtime
    os.environ.setdefault("FOAM_SIGFPE", "false")
    d, t0, job = Path(keep or tempfile.mkdtemp(prefix="程序 ")), time.time(), runtime.Job()
    t = threading.Timer(limit, job.stop)
    t.daemon = True
    t.start()
    try:
        ok, say = official(w, d, 3, job, coarse)
    except runtime.Stopped:
        ok, say = None, f"超过 {limit:.0f} 秒"
    except Exception as e:
        ok, say = False, f"{type(e).__name__}: {str(e)[:500]}".replace("\n", " ")
    finally:
        t.cancel()
        if not keep:
            shutil.rmtree(d, ignore_errors=True)
    return app, w, ok, say, time.time() - t0


if __name__ == "__main__":
    a = argparse.ArgumentParser()
    a.add_argument("names", nargs="*")
    a.add_argument("--jobs", type=int, default=1)
    a.add_argument("--limit", type=float, default=180)
    a.add_argument("--part", default="0/1")
    a = a.parse_args()
    i, n = map(int, a.part.split("/"))
    todo, t0 = [x for x in picks() if not a.names or x[0] in a.names][i::n], time.time()
    bad, slow = [], []
    with ProcessPoolExecutor(a.jobs) as p:
        for f in [p.submit(one, *x, a.limit) for x in todo]:
            k, w, ok, say, s = f.result()
            print(f"{'通过' if ok else '太慢' if ok is None else '失败'} {k}  {w}  {say} {s:.0f} 秒", flush=True)
            (slow if ok is None else bad).append(k) if not ok else None
    if bad and sys.platform == "darwin":
        time.sleep(15)                                                # 崩溃报告过一会儿才写好
        print("\n".join(["", *crashes(t0)]))
    print(f"\n{len(todo)} 个算例，{len(todo) - len(bad) - len(slow)} 个通过" + (f"，{len(slow)} 个没算完：{'、'.join(slow)}" if slow else "") + (f"，{len(bad)} 个失败：{'、'.join(bad)}" if bad else ""))
    sys.exit(bool(bad))
