"""官方算例：从文件夹或 tutorials.zip 里查找、读取、复制，并把 Allrun 脚本读成一串步骤（Windows 上没有 bash，不能直接运行脚本）。"""
from __future__ import annotations

import gzip
import posixpath
import re
import shlex
import shutil
import threading
import zipfile
from functools import cached_property
from pathlib import Path

from ..config import MAC, WIN, SimError
from . import dicts, m4, nocode

SKIP = {"decomposePar", "reconstructPar", "reconstructParMesh", "redistributePar", "surfaceRedistributePar", "preparePar", "foamListTimes", "foamLog", "foamCleanTutorials", "foamCleanPolyMesh", "paraFoam", "gnuplot", "python", "python3", "foamDebugSwitches", "foamHelp", "foamMonitor", "patchSummary", "foamSequenceVTKFiles"}     # 分区由平台自动做；画图用平台的


class Tutorials:
    def __init__(self, src):
        self.src = Path(src)
        self.lock = threading.Lock()

    @cached_property
    def zip(self):
        return zipfile.ZipFile(self.src) if self.src.is_file() else None

    @cached_property
    def files(self) -> dict:
        """相对路径 -> 大小。"""
        if self.zip:
            return {i.filename: i.file_size for i in self.zip.infolist() if not i.is_dir()}
        return {p.relative_to(self.src).as_posix(): p.stat().st_size for p in sorted(self.src.rglob("*")) if p.is_file()}

    @cached_property
    def dirs(self) -> set:
        out = set()
        for f in self.files:
            while (f := posixpath.dirname(f)) and f not in out:
                out.add(f)
        return out

    @cached_property
    def cases(self) -> list:
        """所有算例：有 system/controlDict 的文件夹；公用一套文件的几个方案（setups.orig 里的）各算一个。"""
        out = {f[: -len("/system/controlDict")] for f in self.files if f.endswith("/system/controlDict")}
        for d in self.dirs:
            if posixpath.basename(posixpath.dirname(d)) == "setups.orig":
                out.discard(d) if d.endswith("/common") else out.add(d)
        return sorted(c for c in out if "/multiWorld" not in c and not c.startswith("IO/fileHandler") and not c.endswith("/reEval"))        # 几个求解程序同时运行、互相交换数据的，和要用另一个优化算例算完的结果的，这里不支持

    def read(self, f: str) -> bytes:
        if f not in self.files:
            raise SimError(f"官方算例里没有 {f}")
        if self.zip:
            with self.lock:
                return self.zip.read(f)
        return (self.src / f).read_bytes()

    def text(self, f: str) -> str:
        b = self.read(f)
        return (gzip.decompress(b) if f.endswith(".gz") else b).decode("utf-8", "replace")

    @cached_property
    def app(self) -> dict:
        """每个算例用的求解程序。"""
        out = {}
        for c in self.cases:
            for f in (f"{c}/system/controlDict", re.sub(r"/setups\.orig/[^/]+$", "/setups.orig/common", c) + "/system/controlDict"):
                if f in self.files:
                    m = re.search(r"^\s*application\s+(\w+)\s*;", self.text(f), re.M)
                    out[c] = m[1] if m else ""
                    break
        return out

    def owner(self, f: str) -> str:
        """文件属于哪个算例。"""
        d = posixpath.dirname(f)
        while d and d not in self.app:
            d = posixpath.dirname(d)
        return d

    @cached_property
    def small(self) -> dict:
        """能搜索的文字文件：路径 -> 内容。"""
        out = {}
        for f, n in self.files.items():
            if n < 60000 and not re.search(r"\.(gz|obj|stl|STL|eMesh|png|jpg|vtk|msh|csv|dat)$|/polyMesh/", f):
                b = self.read(f)
                if b"\0" not in b[:2000]:
                    out[f] = b.decode("utf-8", "replace")
        return out

    def search(self, words: list) -> list:
        """按算例归拢的搜索结果：[(算例, 含几个词, 得分, [文件...])]，最相关的在前。"""
        got = {}
        w = [x.lower() for x in words]
        for f, t in self.small.items():
            low, body = f.lower(), t.lower()
            hit = {x: 5 * (x in low) + min(body.count(x), 4) for x in w}
            if any(hit.values()):
                c = self.owner(f) or posixpath.dirname(f)
                g = got.setdefault(c, [set(), 0, []])
                g[0] |= {x for x, n in hit.items() if n}
                g[1] += sum(hit.values()) * (0.3 if "/All" in f else 1)
                g[2].append((sum(hit.values()), f))
        for c, a in self.app.items():                                 # 求解程序正好叫这个名字的排在前面
            for x in w:
                if a.lower() == x:
                    g = got.setdefault(c, [set(), 0, []])
                    g[0].add(x)
                    g[1] += 30
        out = [(c, len(g[0]), g[1] / (1 + 0.02 * len(c)), [f for _, f in sorted(g[2], key=lambda q: (-q[0], q[1]))]) for c, g in got.items()]
        return sorted(out, key=lambda q: (-q[1], -q[2], q[0]))

    def under(self, d: str) -> list:
        d = d.strip("/")
        return [f for f in self.files if f == d or f.startswith(d + "/")] if d else list(self.files)

    def copy(self, src: str, to: Path):
        """复制一个文件或文件夹的内容到 to。"""
        for f in self.under(src):
            q = to if f == src else to / f[len(src) + 1:]
            q.parent.mkdir(parents=True, exist_ok=True)
            q.write_bytes(self.read(f))

    def resolve(self, path: str) -> str:
        """算例路径：允许带 tutorials/ 前缀、少写中间一层，或只写算例名。"""
        p = posixpath.normpath(path.strip().strip("/").replace("\\", "/"))
        p = re.sub(r"^.*?tutorials/", "", p)
        if p in self.cases and f"{p}/setups.orig" not in self.dirs:
            return p
        p = re.sub(r"/(system|constant|0|0\.orig)(/.*)?$|/All\w+$", "", p)
        if p in self.dirs:
            if f"{p}/setups.orig" in self.dirs or p.endswith("setups.orig/common"):
                return next(c for c in self.cases if c.startswith(p.replace("/setups.orig/common", "") + "/setups.orig/"))
            if f"{p}/system" not in self.dirs and (inside := [c for c in self.cases if c.startswith(p + "/")]):
                if len(inside) > 1:
                    raise SimError(f"{path} 里有几个算例，选一个：{'、'.join(inside[:30])}")
                return inside[0]
            return p
        near = [c for c in self.cases if c.endswith("/" + p)] or [c for c in self.cases if all(x in c.split("/") for x in p.split("/"))]
        if len(near) == 1 or near and len({c.split("/")[-1] for c in near}) == 1 and "/" not in p:
            return min(near, key=len)
        import difflib
        tips = near[:8] or difflib.get_close_matches(p, self.cases, 6, 0.45)
        raise SimError(f"官方算例里没有 {path}" + (f"。相近的：{'、'.join(tips)}" if tips else "。先用 tutorial 工具搜索"))


# ---------------------------------------------------------------- 读 Allrun
TOK = re.compile(r"""[ \t\f\v]*(?:(?P<nl>\n)|(?P<op>\d?>>?&?\d?|&&|\|\||;;|[;|&<]|\(\)|[()])|(?P<w>(?:\\.|"(?:[^"\\]|\\.)*"|'[^']*'|\$\((?:[^()]|\([^()]*\))*\)|\$\{[^}]*\}|`[^`]*`|[^\s"'\\;|&<>()])+))""", re.S)


def _bare(x):
    """去掉一行里的注释；引号里的 # 不算。"""
    if "#" not in x:
        return x
    q = ""
    for i, c in enumerate(x):
        if q:
            q = "" if c == q and x[i - 1] != "\\" else q
        elif c in "'\"" and x[i - 1:i] != "\\":
            q = c
        elif c == "#" and (not i or x[i - 1] in " \t;"):
            return x[:i]
    return x if not q else re.sub(r"(^|(?<=[\s;]))#.*", "", x)          # 引号没有配对（跨行的字符串）：照老办法


class Script:
    """只认教程里用得到的 sh 写法：变量、for、if、case、函数、cd、文件操作、runApplication 和 runParallel。
    运行求解程序之前的文件操作当场做到算例里，之后的记成步骤。看不懂的语句留在 odd 里给人看。"""

    def __init__(self, tut: Tutorials, where: str, root: Path, steps=None):
        self.tut, self.where, self.root = tut, where, root           # where：算例在官方目录里的位置；root：复制到的文件夹
        self.cwd, self.vars, self.funcs, self.outer, self.made, self.to = "", {}, {}, set(), set(), None
        self.steps, self.odd, self.depth = steps if steps is not None else [], [], 0
        self.notes, self.args, self.wrote, self.more = [], [], {}, None

    # ---- 分词和语法
    @staticmethod
    def tokens(text):
        text = re.sub(r"\\\r?\n", " ", text.replace("\r", ""))
        text = re.sub(r"<<-?\s*['\"]?(\w+)['\"]?([^\n]*)\n.*?\n\s*\1(?=\n|$)", r"\2", text, flags=re.S)       # 内嵌文档
        text = "\n".join(map(_bare, text.split("\n")))
        out, p = [], 0
        while p < len(text):
            m = TOK.match(text, p)
            if not m or m.end() == p:
                break
            out.append(("nl", "\n") if m["nl"] else ("op", m["op"]) if m["op"] else ("w", m["w"]))
            p = m.end()
        return out

    def run(self, text, args=()):
        self.depth += 1
        if self.depth > 6:
            return
        old, was = {k: self.vars.get(k) for k in "123456789"}, self.args
        self.vars.update({str(i + 1): a for i, a in enumerate(args)})
        self.args = list(args)
        toks = self.tokens(text) + [("nl", "\n")]
        try:
            self.block(toks, 0, len(toks))
        except StopIteration:
            pass
        self.vars.update(old)
        self.args = was
        self.depth -= 1

    KEY = {"if": "fi", "for": "done", "while": "done", "until": "done", "case": "esac", "{": "}"}

    def skip(self, t, i):
        """从复合语句开头跳到它的结尾之后。"""
        end, n = self.KEY.get(t[i][1]) if t[i][0] == "w" else ")", 0
        op = t[i][1]
        while i < len(t):
            k, w = t[i]
            head = k == "w" and (i == 0 or t[i - 1][0] == "nl" or t[i - 1][1] in (";", "&&", "||", "(", "then", "do", "else", "{", "!", ")", "()", "|", ";;"))
            if (k, w) == ("op", "(") and op == "(" or head and w in self.KEY and self.KEY[w] == end:
                n += 1
            elif (w == end and (head or end == ")")):
                n -= 1
                if not n:
                    return i + 1
            i += 1
        return i

    def split(self, t, a, b, words):
        """在同一层里找关键字的位置。"""
        out, i = [], a
        while i < b:
            k, w = t[i]
            head = i == a or t[i - 1][0] == "nl" or t[i - 1][1] in (";", "then", "do", "else")
            if k == "w" and head and w in self.KEY and i > a or (k, w) == ("op", "("):
                i = self.skip(t, i)
                continue
            if k == "w" and head and w in words:
                out.append(i)
            i += 1
        return out

    def block(self, t, i, b):
        ok = True
        while i < b:
            k, w = t[i]
            if k == "nl" or w in (";", ";;", "&", ")", "|"):
                i += 1
                continue
            j = i
            if (k, w) == ("op", "("):                                  # 子进程：里面的 cd 不影响外面
                e = self.skip(t, i)
                keep = self.cwd, dict(self.vars)
                ok = self.block(t, i + 1, e - 1)
                self.cwd, self.vars = keep
                i = self.tail(t, e, b)
            elif k == "w" and i + 1 < b and t[i + 1][1] == "()":         # 函数
                j = i + 2
                while t[j][0] == "nl":
                    j += 1
                e = self.skip(t, j)
                self.funcs[w] = t[j + 1:e - 1]
                i = e
            elif k == "w" and w in self.KEY:
                e = self.skip(t, i)
                self.compound(t, i, e)
                i = self.tail(t, e, b)
            else:
                while j < b and t[j][0] != "nl" and t[j][1] not in (";", ";;", "&&", "||", "&") and not (t[j] == ("op", "(") and j > i):
                    j += 1
                ok = self.command(t[i:j])
                i = max(j, i + 1)
            if i < b and t[i][1] in ("&&", "||"):
                go = ok if t[i][1] == "&&" else not ok
                i += 1
                while i < b and t[i][0] == "nl":
                    i += 1
                if not go and i < b:                                  # 跳过后面这一条
                    if t[i] == ("op", "(") or t[i][1] in self.KEY:
                        i = self.skip(t, i)
                    else:
                        while i < b and t[i][0] != "nl" and t[i][1] not in (";", "&&", "||"):
                            i += 1
        return ok

    def tail(self, t, i, b):
        while i < b and t[i][0] != "nl" and t[i][1] not in (";", "&&", "||", ")"):      # 复合语句后面的重定向、管道
            i += 1
        return i

    def compound(self, t, i, e):
        w = t[i][1]
        if w == "{":
            self.block(t, i + 1, e - 1)
        elif w == "if":
            at = [i, *self.split(t, i + 1, e - 1, {"elif", "else"}), e - 1]
            for a, z in zip(at, at[1:]):
                if t[a][1] == "else":
                    self.block(t, a + 1, z)
                    return
                q = self.split(t, a + 1, z, {"then"})
                if q and self.block(t, a + 1, q[0]):
                    self.block(t, q[0] + 1, z)
                    return
        elif w == "for":
            q = self.split(t, i + 1, e - 1, {"do"})
            head = [x[1] for x in t[i + 1:q[0]] if x[0] == "w"] if q else []
            if len(head) < 2:
                return
            vals = [x for y in head[2:] for x in self.expand(y)]
            if len(vals) > 20:                                        # 对很多个数值各算一遍的，只留第一个
                self.notes.append(f"原来的脚本对 {len(vals)} 个 {head[0]} 值（{vals[0]} 到 {vals[-1]}）各算一遍，这里只算第一个")
                vals = vals[:1]
            for v in vals:
                self.vars[head[0]] = v
                self.block(t, q[0] + 1, e - 1)
        elif w == "while":                                            # while read 变量; do … done < 文件：每行算一遍的，只算第一行
            q = self.split(t, i + 1, e - 1, {"do"})
            head = [x[1] for x in t[i + 1:q[0]] if x[0] == "w"] if q else []
            if head[:1] == ["read"] and len(head) > 1 and e + 1 < len(t) and t[e] == ("op", "<") and (f := self.root / self.cwd / " ".join(self.expand(t[e + 1][1]))).is_file():
                row = [x.strip() for x in f.read_text(encoding="utf-8", errors="replace").splitlines() if x.strip() and not x.startswith("#")]
                if row:
                    if len(row) > 1:
                        self.notes.append(f"原来的脚本对 {f.name} 里的 {len(row)} 个 {head[-1]} 各算一遍，这里只算第一个（{row[0]}）")
                    self.vars[head[-1]] = row[0]
                    self.block(t, q[0] + 1, e - 1)
        elif w == "case":
            v = " ".join(self.expand(t[i + 1][1]))
            j = i + 2
            while j < e - 1:
                if t[j][0] == "nl" or t[j][1] in ("in", "(", ";;"):
                    j += 1
                    continue
                pats, z = [], j
                while z < e - 1 and t[z][1] != ")":
                    pats += [t[z][1]] if t[z][0] == "w" else []
                    z += 1
                end = z + 1
                while end < e - 1 and t[end][1] != ";;":
                    end += 1
                import fnmatch
                if any(fnmatch.fnmatch(v, "".join(self.expand(p)) or p) for p in pats):
                    self.block(t, z + 1, end)
                    return
                j = end + 1

    # ---- 变量
    def expand(self, w) -> list:
        """展开一个词，返回若干个词。"""
        if w == '"$@"':
            return list(self.args)
        if (m := re.match(r"((?:[^{}\"'$]|\"[^\"]*\"|\$\w+)*)(?<!\$)\{([^{}\s]*,[^{}\s]*)\}(.*)$", w, re.S)):
            return [y for x in m[2].split(",") for y in self.expand(m[1] + x + m[3])]
        out, quoted = "", w[:1] in "\"'"
        for m in re.finditer(r"""'([^']*)'|"((?:[^"\\]|\\.)*)"|((?:\\.|\$\((?:[^()]|\([^()]*\))*\)|[^"'\\])+)""", w, re.S):
            out += m[1] if m[1] is not None else re.sub(r'\\(["$`\\])', r"\1", self.subst(m[2])) if m[2] is not None else re.sub(r"\\(.)", r"\1", self.subst(m[3]))      # 单引号里的反斜杠原样保留
        return [out] if quoted else out.split() or ([] if "$" in w or "`" in w else [out])

    def subst(self, s):
        def var(m):
            q = m[1] or m[2]
            z = re.match(r"(\w+|[@#*?])(?::?(%%?|##?|//?|[-?+=]))?(.*)", q, re.S) if m[1] else None
            n, op, d = z.groups() if z else (q, "", "")
            v = {"FOAM_TUTORIALS": "$TUT", "WM_PROJECT_DIR": "$FOAM", "FOAM_ETC": "$FOAM/etc", "PWD": ".", "0": "./Allrun", "FOAM_CASE": "."}.get(n, self.vars.get(n))
            if op == "%" or op == "%%":
                return re.sub(re.escape(d).replace(r"\*", ".*") + "$", "", v or "") if n != "0" else "."
            if op in ("#", "##"):
                return re.sub("^" + re.escape(d).replace(r"\*", ".*"), "", v or "")
            return v if v else self.subst(d) if op in ("-", "=") else ""

        def cmd(m):
            c = (m[1] or m[2]).strip()
            if c.startswith("getApplication"):
                return self.application()
            if c.startswith(("pwd", "dirname")):
                return "."
            if c.startswith("foamListRegions"):
                try:
                    t = dicts.parse(self.here("constant/regionProperties").read_text(encoding="utf-8", errors="replace"))["regions"]
                except (OSError, SimError, KeyError):
                    return ""
                q = re.findall(r"(\w+)\s*\(([^()]*)\)", t)
                want = c.split()[1:]
                return " ".join(v for k, v in q if not want or k in want)
            if c.startswith("foamDictionary"):
                a = [y for w in self.words(c) for y in self.expand(w)][1:]
                return self.lookup(a) or ""
            if c.startswith("foamListTimes") and "-latestTime" in c:
                return "latestTime"                                   # 运行时再看是哪个文件夹
            if c.startswith("basename"):
                return posixpath.basename("".join(self.expand(c.split(None, 1)[1])))
            if c.startswith("seq "):
                return seq([y for w in self.words(c) for y in self.expand(w)][1:])
            if (q := re.fullmatch(r"echo\s+([^|]*?)\s*\|\s*awk\s+'\{\s*print\s+([^{}]*?)\s*\}'", c, re.S)):      # echo 几个数 | awk '{print 算式}'
                a = [y for w in self.words(q[1]) for y in self.expand(w)]
                return sums(re.sub(r"\$(\d+)", lambda k: a[int(k[1]) - 1] if 0 < int(k[1]) <= len(a) else "0", q[2]))
            return ""
        s = re.sub(r"\$\(\(([^()]*)\)\)", lambda m: sums(re.sub(r"\$?\b([A-Za-z_]\w*)", lambda k: self.vars.get(k[1]) or "0", m[1])), s)
        s = re.sub(r"\$\(((?:[^()]|\([^()]*\))*)\)|`([^`]*)`", cmd, s, flags=re.S)
        return re.sub(r"\$(?:\{([^}]*)\}|(\w+|[@#*?]))", var, s)

    @staticmethod
    def words(c):
        return [w for k, w in Script.tokens(c) if k == "w"]

    def lookup(self, a):
        """foamDictionary 文件 -entry 名字 -value"""
        f, e = next((x for x in a if not x.startswith("-")), None), a[a.index("-entry") + 1] if "-entry" in a[:-1] else None
        try:
            v = dicts.find(dicts.parse(self.here(f).read_text(encoding="utf-8", errors="replace")), e.replace("/", "."))
        except (OSError, SimError, AttributeError, TypeError):
            return None
        return v if isinstance(v, str) else None

    def application(self):
        f = self.here("system/controlDict")
        try:
            return dicts.parse(f.read_text(encoding="utf-8", errors="replace")).get("application", "")
        except (OSError, SimError):
            return ""

    # ---- 路径
    def here(self, p) -> Path:
        return self.root / posixpath.normpath(posixpath.join(self.cwd or ".", p))

    def source(self, p):
        """要复制的来源：官方目录里的路径（str），或者算例里的文件（Path）。"""
        if p.startswith("$TUT/"):
            return posixpath.normpath(p[5:])
        if p.startswith("$FOAM/tutorials/"):
            return posixpath.normpath(p[16:])
        if p.startswith("$FOAM"):
            return None
        q = posixpath.normpath(posixpath.join(self.cwd or ".", p))
        if q.startswith(".."):                                        # 用到了旁边文件夹里的东西
            self.outer.add(posixpath.normpath(posixpath.join(self.where, q)))
            return posixpath.normpath(posixpath.join(self.where, q))
        return self.root / q

    def glob(self, p):
        """带星号的来源。"""
        s = self.source(p)
        if s is None or not re.search(r"[*?\[]", str(p)):
            return [s] if s is not None else []
        import fnmatch
        if isinstance(s, str):
            d, n = posixpath.split(s)
            return sorted({x for f in self.tut.under(d) for x in [d + "/" + f[len(d) + 1:].split("/")[0]] if fnmatch.fnmatch(posixpath.basename(x), n)})
        return sorted(s.parent.glob(s.name)) if s.parent.exists() else []

    # ---- 命令
    def add(self, s):
        for f in [x for x in self.wrote if re.search(rf"(?<![\w./-]){re.escape(x)}(?![\w.-])", s)]:       # 脚本里用 echo 写出来、这一步要用的文件
            t = self.wrote.pop(f)
            self.here(f).write_text(t, encoding="utf-8", newline="\n")
            self.steps[:] = [x for x in self.steps if not re.fullmatch(rf"(?:[\w./-]+: )?rm (-\w+ )*{re.escape(f)}", x)]
        self.steps.append((f"{self.cwd}: " if self.cwd not in ("", ".") else "") + " ".join(s.split()))

    def command(self, toks) -> bool:
        ws, redirect, pipe, self.to, self.frm, self.more = [], "", False, None, None, None
        for i, (k, w) in enumerate(toks):
            if k == "op":
                if w == "|":
                    pipe = True
                    if ws and ws[0] == "foamDictionary" and i + 2 < len(toks) and toks[i + 1][1] == "sed":
                        return self.filtered(ws, toks[i + 2:])
                    break
                redirect = w if w not in ("2>&1", ">&2") else ""
                continue
            if redirect:
                if redirect in (">", "1>"):
                    self.to = "".join(self.expand(w))
                elif redirect == "<":
                    self.frm = "".join(self.expand(w))
                elif redirect == ">>":
                    self.more = "".join(self.expand(w))
                redirect = ""
                continue
            ws.append(w)
        neg = bool(ws) and ws[0] == "!"
        ws = ws[neg:]
        while ws and re.fullmatch(r"\w+\[[^\]]*\]=.*", ws[0], re.S):        # 数组只在画图、对比那部分脚本里用
            ws = ws[1:]
        while ws and (m := re.fullmatch(r"(\w+)=(.*)", ws[0], re.S)):
            self.vars[m[1]] = " ".join(self.expand(m[2])) if m[2] else ""
            ws = ws[1:]
        a = [x for w in ws for x in self.expand(w)]
        if not a:
            return not neg
        ok = self.do(a[0], [self.fetch(x) if x.startswith("$TUT/") and a[0] not in ("cp", "ln", "[", "test", ".") else x for x in a[1:]], pipe)
        return ok is not neg if isinstance(ok, bool) else not neg

    def filtered(self, ws, rest):
        """foamDictionary -entry 名字 文件 | sed -ne 's/…/…/p' >> 文件：取出字典里的一项，改写后存成文件。"""
        a = [x for w in ws[1:] for x in self.expand(w)]
        i = next((n for n, t in enumerate(rest) if t[0] == "op" and t[1] in (">", ">>")), None)
        f = next((x for x in a if not x.startswith("-") and x != (a[a.index("-entry") + 1] if "-entry" in a else "")), None)
        if i is None or f is None or i + 1 >= len(rest):
            return True
        t = self.here(f).read_text(encoding="utf-8", errors="replace") if self.here(f).is_file() else ""
        k = a[a.index("-entry") + 1]
        m = re.search(rf"(?m)^\s*{re.escape(k)}\b", t)
        got = [y for x in t[m.start() if m else 0:].split("\n") for y in [sedp([z for w in rest[:i] for z in self.expand(w[1])], x)] if y is not None]
        to = self.here("".join(self.expand(rest[i + 1][1])))
        old = to.read_text(encoding="utf-8") if to.is_file() and rest[i][1] == ">>" else ""
        to.write_text(old + "\n".join(got[:1]) + "\n", encoding="utf-8", newline="\n")
        return True

    def fetch(self, p):
        """步骤里直接用到的官方资源文件：复制到算例的 resources 文件夹，返回新的路径。"""
        q = posixpath.normpath(p[5:])
        got = [q] if q in self.tut.files or q in self.tut.dirs else [f for f in self.tut.files if f.startswith(q + ".")]       # 有的只写了文件名，没写扩展名
        for f in got:
            self.tut.copy(f, self.here("resources") / posixpath.basename(f))
        return "resources/" + posixpath.basename(q)

    def do(self, c, a, pipe=False):
        opt = [x for x in a if x.startswith("-")]
        arg = [x for x in a if not x.startswith("-")]
        if c in self.funcs:
            old, was = {k: self.vars.get(k) for k in "123456789"}, self.args
            self.vars.update({str(i + 1): v for i, v in enumerate(a)} | {"@": " ".join(a), "*": " ".join(a), "#": str(len(a))})
            self.args = list(a)
            self.depth += 1
            if self.depth < 12:
                t = self.funcs[c]
                self.block(t, 0, len(t))
            self.depth -= 1
            self.vars.update(old)
            self.args = was
            return True
        if c in ("runApplication", "runParallel", "mpirun"):
            while a and a[0].startswith("-"):
                n = 2 if a[0] in ("-s", "-suffix", "-np", "-decomposeParDict", "-n") else 1
                a = a[n:]
            return self.do(a[0], a[1:]) if a else True
        if c == "restore0Dir":
            self.add("restore0")
        elif c in ("cd",):
            if a:
                q = posixpath.normpath(posixpath.join(self.cwd or ".", a[0]))
                if a[0] in (".", "./.") or q.startswith("$"):
                    return True
                if q.startswith("../") and q[3:] in self.made:
                    q = q[3:]
                self.cwd = "" if q == "." else q
        elif c in (".", "source"):
            if a and "RunFunctions" not in a[0] and "CleanFunctions" not in a[0] and not a[0].startswith("$FOAM"):
                self.nested(a[0], a[1:])
        elif c in ("exit", "return"):
            if c == "exit" and self.depth <= 1:
                raise StopIteration
        elif c in ("echo", "printf", "set", "export", "unset", "true", ":", "shift", "local", "declare", "typeset", "readonly", "time", "wait", "sleep", "cat", "grep", "tail", "head", "awk", "tr", "tee", "which", "date", "trap", "chmod", "eval", "read", "find", "ls", "diff", "sort", "paste", "bc", "ulimit", "umask", "make", "tar", "gzip", "wmake", "wclean", "pdflatex", "convert", "touch", "break", "continue", "test_"):
            f = self.to or self.more
            if c == "echo" and f and re.fullmatch(r"[\w.-]+", f) and not f.startswith("log"):
                self.wrote[f] = ("" if self.to else self.wrote.get(f, "")) + " ".join(x for x in a if x != "-e") + "\n"
            if c == "find" and "-exec" in a[:-2] and a[a.index("-exec") + 1] == "sed" and arg:      # 对一个文件夹里的每个文件做替换
                return self.do("sed", [arg[0].rstrip("/") + "/*" if x == "{}" else x for x in a[a.index("-exec") + 2:] if x != ";"])
            if c in ("unset",):
                for x in a:
                    self.vars.pop(x, None)
            elif c == "time" and a:
                return self.do(a[0], a[1:])
            elif c == "touch":
                pass
            elif c in ("grep",):
                return False
        elif c == "false" or c in ("isTest", "isParallel", "hasGoldMetis"):
            return False
        elif c in ("notTest", "canCompile"):                             # 要编译的部分后面会去掉或提醒
            return True
        elif c == "isTrue":
            return bool(a) and a[0].lower() in ("true", "yes", "on", "1")
        elif c == "command":
            return False
        elif c in ("[", "test", "[["):
            return self.test([x for x in a if x not in ("]", "]]")])
        elif c in ("mkdir", "cp", "mv", "rm", "ln", "sed"):
            return self.file(c, a, opt, arg)
        elif c in ("cloneCase", "cloneMesh", "cloneParallelCase"):
            if len(arg) > 1:
                q = "" if c == "cloneCase" else "/constant/polyMesh"
                n = len(self.steps)
                self.file("cp", ["-r", arg[0] + q, arg[1] + q], ["-r"], [arg[0] + q, arg[1] + q])
                if not q and arg[0] in (".", "./.") and len(self.steps) == n and "restore0" in self.steps:      # 已经复制过去了，初始场也要有
                    self.steps.append(f"{arg[1].removeprefix('../')}: restore0")
        elif c == "foamRunTutorials":
            pass
        elif posixpath.basename(c) in SKIP:
            pass
        elif c == "gunzip":
            self.add("gunzip " + " ".join(arg))
        elif c == "m4" and (arg or self.frm) and self.to:
            arg = arg or [self.frm]
            if self.late():
                self.add(f"m4 {arg[-1]} {self.to}")
                return True
            try:
                t = m4.expand(self.here(arg[-1]).read_text(encoding="utf-8", errors="replace"))
                self.here(self.to).write_text(t, encoding="utf-8", newline="\n")
            except (OSError, SimError) as e:
                self.odd.append(f"m4 {arg[-1]}（{e}）"[:200])
        elif c == "foamDictionary" and "-set" in a[:-1] and "-entry" in a and arg and not self.late():
            f, e, v = self.here(arg[0]), a[a.index("-entry") + 1], a[a.index("-set") + 1]
            if f.is_file():
                f.write_text(dicts.put(f.read_text(encoding="utf-8", errors="replace"), e.replace("/", "."), v), encoding="utf-8", newline="\n")
            else:
                self.add(self.line(c, a))
        elif c.startswith("./") or re.match(r"All\w+", posixpath.basename(c)):
            self.nested(c, a)
        elif re.fullmatch(r"[A-Za-z]\w*", c):
            if pipe:
                return True
            if "-case" in a[:-1]:                                     # 程序 -case 文件夹：写成在那个文件夹里运行
                i, keep = a.index("-case"), self.cwd
                d, rest = a[i + 1].rstrip("/"), a[:i] + a[i + 2:]
                if self.here(d).is_dir() and d not in (".", ""):
                    rest = [posixpath.relpath(x, d) if not x.startswith("-") and re.fullmatch(r"[\w./-]+", x) and self.here(x).is_dir() else x for x in rest]
                    self.cwd = posixpath.normpath(posixpath.join(self.cwd or ".", d))
                    self.do(c, rest)
                    self.cwd = keep
                    return True
            if any(x.startswith("../") for x in arg) and self.cwd in ("", "."):
                self.outer |= {posixpath.normpath(posixpath.join(self.where, x)) for x in arg if x.startswith("../")}
            self.add(self.line(c, a))
        elif c and c not in self.odd:
            self.odd.append(" ".join([c, *a])[:160])
        return True

    @staticmethod
    def line(c, a):
        q = lambda x: shlex.quote(x) if re.search(r"[\\\"$'`]", x) else f'"{x}"' if re.search(r"[\s();&|<>*]", x) and not re.fullmatch(r"[\w./*-]+", x) or not x else x
        return " ".join([c, *(q(x) for x in a if not x.startswith("-fileHandler") and x not in ("uncollated", "collated", "masterUncollated", "-parallel", "-opt-switch") and not x.startswith("maxThread"))])

    def late(self):
        """已经有程序要运行了：后面的文件操作不能提前做。"""
        return any(not s.split(": ")[-1].startswith(("restore0", "cp ", "mv ", "rm ", "mkdir ")) for s in self.steps)

    def unborn(self, arg):
        """要用到 0 里的场，可是 0 要等运行时才从 0.orig 复制出来。"""
        pre = f"{self.cwd}: " if self.cwd not in ("", ".") else ""
        return pre + "restore0" in self.steps and not self.here("0").exists() and any(re.match(r"(\./)?0(/|$)", x) for x in arg)

    def nested(self, f, a):
        if posixpath.basename(f).startswith(("Allclean", "Allcollect")) or self.depth > 5:
            return
        q = self.source(f)
        try:
            t = self.tut.text(q) if isinstance(q, str) else q.read_text(encoding="utf-8", errors="replace") if q else ""
        except (OSError, SimError):
            return
        if "sh" not in t[:40]:
            return
        keep = self.cwd
        d = posixpath.dirname(f)
        self.cwd = posixpath.normpath(posixpath.join(self.cwd or ".", d)) if d not in ("", ".") else self.cwd
        self.run(t, a)
        self.cwd = keep

    def test(self, a):
        if not a:
            return False
        for op in ("-o", "-a", "||", "&&"):
            if op in a:
                i = a.index(op)
                x, y = self.test(a[:i]), self.test(a[i + 1:])
                return x or y if op in ("-o", "||") else x and y
        if a[0] == "!":
            return not self.test(a[1:])
        if a[0] in ("-f", "-e", "-d", "-r", "-s", "-L", "-x"):
            if any("postProcessing" in x for x in a[1:]) and "../" in a[1]:      # 旁边的算例算完才有
                self.source(a[1])
                return True
            q = self.source(a[1]) if len(a) > 1 else None
            if isinstance(q, str):
                return q in self.tut.files or q in self.tut.dirs
            return bool(q) and (q.is_dir() if a[0] == "-d" else q.exists())
        if a[0] == "-n":
            return len(a) > 1 and bool(a[1])
        if a[0] == "-z":
            return len(a) < 2 or not a[1]
        if len(a) == 3 and a[1] in ("=", "==", "!="):
            return (a[0] == a[2]) == (a[1] != "!=")
        if len(a) == 3 and a[1] in ("-lt", "-gt", "-le", "-ge", "-eq", "-ne"):
            try:
                x, y = float(a[0]), float(a[2])
            except ValueError:
                return False
            return {"-lt": x < y, "-gt": x > y, "-le": x <= y, "-ge": x >= y, "-eq": x == y, "-ne": x != y}[a[1]]
        return len(a) == 1 and bool(a[0])

    def file(self, c, a, opt, arg):
        """文件操作：还没有运行过程序就直接做，否则记成步骤。"""
        if any(x.startswith("$FOAM") for x in arg):
            self.add(" ".join([c, *a]))
            return True
        if arg and c == "cp" and re.fullmatch(r"\.\./[\w.-]+/?", arg[-1]) and self.cwd in ("", "."):      # 复制成旁边的新算例：改成放在里面
            new = arg[-1][3:].rstrip("/")
            a, arg = [new if x == arg[-1] else x for x in a], [*arg[:-1], new]
            self.made.add(new)
        if c == "cp" and arg and all(x.startswith("$TUT/") for x in arg[:-1]) and not arg[-1].startswith("../"):       # 官方资源文件什么时候复制都一样
            if re.match(r"(\./)?0(/|$)", arg[-1]) and self.here("0.orig").is_dir():      # 初始场运行时才从 0.orig 复制，直接放进 0.orig
                new = re.sub(r"^(\./)?0", "0.orig", arg[-1])
                a, arg = [new if x == arg[-1] else x for x in a], [*arg[:-1], new]
        elif (self.late() or self.unborn(arg)) and (c != "ln" or "polyMesh" in f"{self.cwd}/{arg[-1] if arg else ''}"):       # 网格文件夹要等划完网格才有
            if c == "ln":
                c, a = "cp", [x for x in a if not x.startswith("-")]
            if c == "cp" and [x.removeprefix("./").rstrip("/") for x in arg] == ["0.orig", "0"]:
                self.add("restore0")
                return True
            if c == "rm" and all(re.match(r"(\./)?(log\.|processor|\d*\.\d|postProcessing|VTK)", x) for x in arg):
                return True
            if c == "mkdir":
                for x in arg:
                    if not x.startswith(("..", "/", "$")) and "processor" not in x:
                        self.here(x).mkdir(parents=True, exist_ok=True)
                return True
            if c == "sed":
                if not any(x.startswith("-i") for x in a):
                    if not self.to:
                        self.odd.append(" ".join([c, *a])[:160])
                        return True
                    self.add(self.line(c, a) + f" > {self.to}")
                    return True
            self.add(self.line(c, [self.fetch(x) if x.startswith("$TUT/") else x for x in a]))
            return True
        try:
            if c == "mkdir":
                for x in arg:
                    self.here(x).mkdir(parents=True, exist_ok=True)
            elif c == "rm":
                for x in arg:
                    for q in self.glob(x):
                        if isinstance(q, Path) and self.root in q.parents:
                            shutil.rmtree(q) if q.is_dir() else q.unlink(missing_ok=True)
            elif c == "sed":
                return self.sed(a)
            elif c in ("cp", "mv", "ln") and len(arg) > 1:
                to = self.here(arg[-1])
                for x in arg[:-1]:
                    for q in self.glob(x if c != "ln" or x.startswith(("/", "$")) else posixpath.join(posixpath.dirname(arg[-1]), x)):
                        dot = x.endswith("/.")
                        d = to if dot and to.is_dir() or not to.is_dir() and (not arg[-1].endswith("/") or len(arg) == 2 and (q in self.tut.dirs if isinstance(q, str) else q.is_dir())) else to / posixpath.basename(str(q))
                        if self.root not in d.parents and d != self.root:
                            continue
                        if isinstance(q, str):
                            self.tut.copy(q, d)
                        elif q.is_dir():
                            if d != q:
                                shutil.copytree(q, d, dirs_exist_ok=True, ignore=lambda w, n, d=d: [y for y in n if Path(w) / y == d or Path(w) / y in d.parents and Path(w) != q])
                        elif q.exists():
                            d.parent.mkdir(parents=True, exist_ok=True)
                            shutil.copy2(q, d)
                        if c == "mv" and isinstance(q, Path) and q.exists():
                            shutil.rmtree(q) if q.is_dir() else q.unlink()
        except OSError as e:
            self.odd.append(f"{c} {' '.join(a)}（{e.strerror}）"[:200])
        return True

    def sed(self, a):
        """sed 's/a/b/g' 文件：当场替换。"""
        ok = sed(a, self.here, None if any(x.startswith("-i") for x in a) else self.to)
        if not ok:
            self.odd.append(("sed " + " ".join(a))[:160])
        return True


def seq(a) -> str:
    """seq 命令：一串等差的数。"""
    f = a[a.index("-f") + 1] if "-f" in a[:-1] else "%g"
    try:
        v = [float(x) for i, x in enumerate(a) if x != "-w" and x != "-f" and (not i or a[i - 1] != "-f")]
        lo, d, hi = (1, 1, v[0]) if len(v) == 1 else (v[0], 1, v[1]) if len(v) == 2 else v
        return " ".join(f % (lo + i * d) for i in range(min(int((hi - lo) / d + 1e-9) + 1, 5000)))
    except (ValueError, TypeError, IndexError, ZeroDivisionError):
        return ""


def sums(e) -> str:
    """只有数字和加减乘除的算式。"""
    if not re.fullmatch(r"[\d.eE\s+*/()-]+", e) or "**" in e:
        return ""
    try:
        return f"{eval(e, {'__builtins__': {}}):.6g}"
    except (SyntaxError, ZeroDivisionError, TypeError, ValueError, NameError):
        return ""


def sedp(a, line):
    """sed -n 's/a/b/p' 对一行的结果；没有匹配时是 None。"""
    m = next((m for x in a if (m := re.fullmatch(r"s(\W)(.*?)(?<!\\)\1(.*?)(?<!\\)\1\w*", x, re.S))), None)
    if not m:
        return None
    u = re.sub(r"\\?[(){}|+?]", lambda k: k[0][1] if len(k[0]) > 1 else "\\" + k[0], m[2])
    out, n = re.subn(u, m[3], line, count=1)
    return out if n else None


def sed(a, here, to=None) -> bool:
    """sed 的替换命令 s/a/b/g。前面可以写 /只处理含这段的行/ 或 /从这行/,/到这行/，几条用分号隔开，可以加花括号。
    a 是参数，here 把相对路径变成文件。看不懂时返回 False，不改文件。"""
    form = re.compile(r"\s*(?:/((?:[^/\\]|\\.)*)/(?:\s*,\s*/((?:[^/\\]|\\.)*)/)?)?\s*(\{?)\s*s([^\w\s\\])((?:(?!\4)[^\\]|\\.)*)\4((?:(?!\4)[^\\]|\\.)*)\4(\w*)\s*;?\s*(\}?)\s*(?:;|$)", re.S)
    a, exp, fs = [x for x in a if x not in ("-i", "-e", "-if", "-ie")], [], []
    for x in a:
        p, got = 0, []
        while p < len(x) and (m := form.match(x, p)) and bool(m[3]) == bool(m[8]) and m.end() > p:
            got.append(m.groups())
            p = m.end()
        if got and p == len(x):
            exp += got
        else:
            fs.append(x)
    if not exp or any(re.match(r"/|s[^\w.]|-", x) for x in fs):
        return False
    ere = lambda u: re.sub(r"\\?[(){}|+?]", lambda m: m[0][1] if len(m[0]) > 1 else "\\" + m[0], u)      # sed 的基本正则和 Python 的括号写法相反
    for q in [y for f in fs for x in [here(f)] for y in (sorted(x.parent.glob(x.name)) if "*" in f else [x])]:
        if not q.is_file():
            continue
        L = q.read_text(encoding="utf-8", errors="replace").split("\n")
        for r1, r2, _, _, u, v, g, _ in exp:
            u, v, on = re.compile(ere(u)), re.sub(r"(?<!\\)&", r"\\g<0>", v), False
            for i, x in enumerate(L):
                hit = r1 is None or on or bool(re.search(ere(r1), x))
                if r2 is not None and hit:
                    on = not (on and re.search(ere(r2), x))
                if hit:
                    L[i] = u.sub(v, x, 0 if "g" in g else 1)
        (here(to) if to else q).write_text("\n".join(L), encoding="utf-8", newline="\n")
    return True


FILES = ("restore0", "cp ", "mv ", "rm ", "mkdir ", "sed ")


def begin(tut: Tutorials, where: str, root: Path) -> dict:
    """把官方算例复制到 root。返回 {steps, folder: 主文件夹, odd: 看不懂的语句, notes}。"""
    if (WIN or MAC) and where.endswith("PDRFoam/flamePropagationWithObstacles"):
        raise SimError("这个算例同时有 B 和 b 两个场文件，Windows 和 Mac 的磁盘分不清大小写，用不了。同一个求解程序可以换 combustion/PDRFoam/pipeLattice")
    base, name = posixpath.split(where)
    if posixpath.basename(base) == "setups.orig":                     # 几个方案公用一套文件：先放公用的，再放自己的
        tut.copy(f"{base}/common", root)
    tut.copy(where, root)
    template(tut, posixpath.dirname(base), root)
    if where.startswith("incompressible/icoFoam/cavity/cavity") and name != "cavity":        # 原来从上一个方腔的结果接着算，这里改成从头算，不依赖别的算例
        from . import dicts
        f = root / "system" / "controlDict"
        t = dicts.put(dicts.put(f.read_text(encoding="utf-8"), "startFrom", "startTime"), "startTime", 0)
        f.write_text(t, encoding="utf-8", newline="\n")
        return {"steps": ["blockMesh", "icoFoam"], "folder": "", "odd": [], "notes": ["原来从另一个方腔的结果接着算，这里改成从头算"]}
    s = Script(tut, where, root)
    _script(s, root)
    folder, note = "", s.notes
    up = next((f"{base}/{f}" for f in ("Allrun", "Allrun.pre") if f"{base}/{f}" in tut.files), None)
    near = {x[len(base) + 1:].split("/")[0] for x in s.outer if x.startswith(base + "/")} | beside(root)
    near |= {f[len(base) + 1:].split("/")[0] for f in tut.files if f.startswith(base + "/") and re.search(r"/Allrun[\w.-]*$", f) and re.search(rf'(?m)^\s*target\w*="?\.\./{re.escape(name)}"?\s*$', tut.text(f))}       # 旁边的算例把算出来的数据放到这个算例里
    near = {x for x in near if f"{base}/{x}" in tut.dirs and x != name}
    if near or not programs(s.steps) and up and re.search(rf"(?<![\w-]){re.escape(name)}(?![\w-])", tut.text(up)):
        s = together(tut, base, name, near, root, bool(up))
        note = s.notes
        folder = name if any(x.startswith(name + ": ") for x in s.steps) else ""
    s.steps[:] = [x for x in s.steps if not re.match(r"checkMesh( -(all\w+|constant|latestTime|meshQuality|overwrite|time \S+|writeSets \w+))*$", x.split(": ")[-1])]       # 平台自己会检查
    k = next((i for i, x in enumerate(s.steps) if x == "mv -f latestTime latestTime.bak"), 0)
    if k and s.steps[k - 1] in s.steps[k:]:                           # 挪走最后一个时刻再接着算，得到的结果一样
        del s.steps[k:]
        note.append("原来的脚本算完以后又从前一个时刻接着算一遍，用来检验续算；这里只算一遍")
    nocode.fix(where, root, s.steps)
    note += localize(tut, root)
    if not programs(s.steps):                                         # 没有脚本：按文件推断
        s.steps[:] = guess(root)
    for f in root.rglob("All*"):                                      # 脚本已经读成步骤了，留着容易误会
        if f.is_file() and re.match(r"All(run|clean|collect|pre|mesh|post|test|make)", f.name):
            f.unlink()
    return {"steps": s.steps, "folder": folder, "odd": s.odd, "notes": note}


def programs(steps):
    return [x for x in steps if not x.split(": ")[-1].startswith(FILES)]


def beside(root: Path) -> set:
    """字典里写的 "../别的算例"。"""
    out = set()
    for d in ("system", "constant"):
        for f in (root / d).rglob("*"):
            if f.is_file() and f.stat().st_size < 60000 and f.suffix not in (".gz", ".obj", ".stl"):
                out |= set(re.findall(r"\"\.\./([\w.-]+)", f.read_text(encoding="utf-8", errors="replace")))
    return out


def template(tut, top, root: Path):
    """几个方案公用的 某文件.template：用上一层脚本里循环的第一个值代入。"""
    for f in root.rglob("*.template"):
        t = tut.text(f"{top}/Allrun") if not f.with_suffix("").exists() and f"{top}/Allrun" in tut.files else ""
        m = re.search(r'sed "s\|(\w+)\|\$(\w+)\|g"[^>]*' + re.escape(f.name), t)
        v = m and re.search(rf"for {m[2]} in \$?(\S+)", t)
        w = v and re.search(rf'(?m)^\s*{re.escape(v[1])}="\s*(\S+)', t)
        if not m and (m := re.search(r'sed "s/([A-Z]\w*)/\$(\w+)/g"[^>]*' + re.escape(f.name), t)) and (v := re.search(rf"(?m)^\s*{m[2]}=\$\{{(\w+)\[", t)):      # 值写在一张表里：取第一个整数键的（y+ 为 1 那一档）
            w = re.search(rf"(?m)^\s*{v[1]}\[\d+\]=(\S+)", t)
            if w:
                f.with_suffix("").write_text(f.read_text(encoding="utf-8").replace(m[1], w[1]), encoding="utf-8", newline="\n")
            continue
        if m and v:
            f.with_suffix("").write_text(f.read_text(encoding="utf-8").replace(m[1], w[1] if w else v[1]), encoding="utf-8", newline="\n")


def together(tut, base, name, near, root: Path, up: bool):
    """和旁边文件夹里的算例连在一起的（用它的网格、结果）：连同用到的文件夹一起放进来，步骤前面写上文件夹名。"""
    def fresh():
        for q in list(root.iterdir()):
            shutil.rmtree(q) if q.is_dir() else q.unlink()
        for f in tut.under(base):
            d = f[len(base) + 1:].split("/")[0]
            if up or d in near or d == name or "/" not in f[len(base) + 1:]:
                tut.copy(f, root / f[len(base) + 1:])
        return Script(tut, base, root)
    s = fresh()
    if up:
        _script(s, root)
    if not any(x.startswith(name + ": ") for x in programs(s.steps)):      # 上一层没有脚本：先把旁边的做出来，再运行自己的
        s = fresh()
        for d in (*sorted(near), name):
            s.cwd, n = d, len(s.steps)
            _script(s, root / d, own=d == name)
            if not programs(s.steps[n:]):
                g = [x for x in guess(root / d) if d == name or x.split()[0] in ("restore0", "blockMesh", "surfaceFeatureExtract", "snappyHexMesh", "topoSet", "createPatch")]
                s.steps[n:] = [f"{d}: {x}" for x in g] if programs(g) else []
    need, todo = set(), [name]
    while todo:                                                       # 只留真正用到的
        d = todo.pop()
        if d not in need and (root / d).is_dir():
            need.add(d)
            todo += beside(root / d)
            for x in s.steps:
                w, _, y = x.rpartition(": ")
                if w == d or not w and re.search(rf"(?<![\w-]){re.escape(d)}/", y):
                    todo += re.findall(r"\.\./([\w.-]+)", y) if w else re.findall(r"(?<![\w./-])([\w.-]+)/", y)
                elif w and y.startswith(("cp ", "mv ")) and re.match(rf"\.\./{re.escape(d)}(/|$)", y.split()[-1]):       # 往这个算例里放数据的
                    todo.append(w)
    last = max((i for i, x in enumerate(s.steps) if x.startswith(name + ": ")), default=-1)
    ok = lambda x: x.rpartition(": ")[0] in need or ": " not in x and any(re.search(rf"(?<![\w-]){re.escape(d)}/", x) for d in need)
    s.steps[:] = [x for x in s.steps[: last + 1] if ok(x)]
    for q in list(root.iterdir()):
        if q.name not in need:
            shutil.rmtree(q) if q.is_dir() else q.unlink()
    if need == {name}:                                                # 其实不用别的文件夹：还是放在最外面
        tmp = root / name
        inner = tmp.rename(root / "~算例")
        for q in list(inner.iterdir()):
            q.rename(root / q.name)
        inner.rmdir()
        s.steps[:] = [x.removeprefix(name + ": ") if x.startswith(name + ": ") else re.sub(rf"(?<=\s){re.escape(name)}/", "", x) for x in s.steps]
    return s


def localize(tut, root) -> list:
    """字典里引用的官方资源文件拿进算例；要现场编译的函数对象去掉，#calc 换成不用编译的 #eval。"""
    note = []
    for f in root.rglob("*"):
        if not f.is_file() or f.suffix in (".gz", ".obj", ".stl", ".vtk", ".msh", ".dat", ".csv", ".m4") or f.stat().st_size > 400000 or "polyMesh" in f.parts or f.name.startswith("All"):
            continue
        t = old = f.read_text(encoding="utf-8", errors="replace")
        for p in set(re.findall(r"\$FOAM_TUTORIALS/([\w./-]+)", t)):
            if p in tut.files:
                tut.copy(p, root / "resources" / posixpath.basename(p))
                t = t.replace(f"$FOAM_TUTORIALS/{p}", f"<case>/resources/{posixpath.basename(p)}")
        t = re.sub(r"#calc\b", "#eval", t)
        if "coded" in t and ("FoamFile" in t or f.parent.name == "system" and re.search(r"(?m)^\s*type\s+coded\s*;", t)):
            try:
                fo = dicts.parse(t).get("functions") or {}
                top = {k: v for k, v in dicts.parse(t).items() if isinstance(v, dict)}
            except SimError:
                fo = top = {}
            for k, v in (fo.items() if isinstance(fo, dict) else ()):
                if isinstance(v, dict) and v.get("type") == "coded":
                    t = dicts.put(t, f"functions.{k}", None)
                    note.append(f"原算例里的函数对象 {k} 要现场编译，已经去掉")
            for k, v in top.items():
                if v.get("type") == "coded" and f.parent.name == "system":
                    t = dicts.put(t, k, None)
                    note.append(f"原算例里 {f.name} 的函数对象 {k} 要现场编译，已经去掉")
        if t != old:
            f.write_text(t, encoding="utf-8", newline="\n")
    return note


def _script(s, root, own=True):
    for f in ("Allrun", "Allrun-serial", "Allmesh", "Allrun.pre", "Allrun-parallel") if own else ("Allrun.pre", "Allmesh", "Allrun"):
        if (root / f).is_file():
            more = root / "Allrun-parallel" if own and f == "Allrun.pre" else None      # 前一个只划网格，求解写在后一个里；有的后一个自己会先运行前一个
            more = more.read_text(encoding="utf-8", errors="replace") if more and more.is_file() else ""
            if "Allrun.pre" not in more:
                cwd = s.cwd
                s.run((root / f).read_text(encoding="utf-8", errors="replace"))
                s.cwd = cwd
            if not more:
                return


def guess(root: Path) -> list:
    """按文件推断步骤。"""
    out, sysd = [], root / "system"
    if (root / "0.orig").exists():
        out.append("restore0")
    if (sysd / "blockMeshDict").exists() or (root / "constant/polyMesh/blockMeshDict").exists():
        out.append("blockMesh")
    if (sysd / "surfaceFeatureExtractDict").exists():
        out.append("surfaceFeatureExtract")
    if (sysd / "snappyHexMeshDict").exists():
        out.append("snappyHexMesh -overwrite")
    for f, p in (("topoSetDict", "topoSet"), ("createPatchDict", "createPatch -overwrite"), ("setFieldsDict", "setFields")):
        if (sysd / f).exists():
            out.append(p)
    try:
        app = dicts.parse((sysd / "controlDict").read_text(encoding="utf-8", errors="replace")).get("application")
    except (OSError, SimError):
        app = None
    return out + ([app] if app and app not in ("blockMesh", "snappyHexMesh") else [])
