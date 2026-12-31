"""两个系统的打包脚本共用的部分：名字、下载和核对原料、复制平台自己的程序。"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import shutil
import struct
import subprocess
import sys
import tarfile
import urllib.parse
import urllib.request
import zipfile
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
NAME, EXE, ID, VERSION = "Agentic Simulation Platform", "AgenticSimulationPlatform", "cn.simplatform.desktop", "1.4.0"
RAW = json.loads((HERE / "原料.json").read_text(encoding="utf-8"))


def run(*a, **k):
    subprocess.run(list(map(str, a)), check=True, **k)


def copy(src: Path, dst: Path, skip=()):
    """复制文件夹，保留软链接和可执行权限。"""
    def ig(d, names):
        return [n for n in names if n in skip or n in ("__pycache__", ".DS_Store") or n.endswith(".pyc")]
    shutil.copytree(src, dst, symlinks=True, ignore=ig, dirs_exist_ok=True)


def fetch(q: dict, cache: Path) -> Path:
    """下载一个原料，核对校验值。"""
    f = cache / urllib.parse.unquote(q["url"].rsplit("/", 1)[1])

    def sha():
        h = hashlib.sha256()
        with open(f, "rb") as r:
            while b := r.read(1 << 20):
                h.update(b)
        return h.hexdigest()
    if not f.exists() or sha() != q["sha256"]:
        print("下载", q["url"], flush=True)
        cache.mkdir(parents=True, exist_ok=True)
        with urllib.request.urlopen(q["url"], timeout=120) as r, open(f, "wb") as h:
            shutil.copyfileobj(r, h, 1 << 20)
        if sha() != q["sha256"]:
            raise SystemExit(f"{f.name} 的校验值不对，可能没有下载完整，或者文件被改过")
    return f


def conda(q: dict, cache: Path, to: Path, lic: Path, want: dict):
    """从 conda-forge 的包里取出需要的文件和许可证。want：{包名: {包里的文件名: 放到哪里}}。"""
    f = fetch(q, cache)
    name = f.name.rsplit("-", 2)[0]
    tmp = to.parent / f".{name}"
    shutil.rmtree(tmp, ignore_errors=True)
    tmp.mkdir(parents=True)
    with zipfile.ZipFile(f) as z:
        for n in z.namelist():
            if n.endswith(".tar.zst"):
                z.extract(n, tmp)
                run("zstd", "-d", "-q", "--rm", tmp / n, "-o", tmp / n[:-4])
                with tarfile.open(tmp / n[:-4]) as t:
                    t.extractall(tmp / "x", filter="data")
                (tmp / n[:-4]).unlink()
    for n, where in want[name].items():
        (to / where).parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(next(p for p in (tmp / "x").rglob(n) if p.is_file()), to / where)
    for p in (tmp / "x" / "info" / "licenses").rglob("*"):
        if p.is_file():
            (lic / name).mkdir(parents=True, exist_ok=True)
            shutil.copyfile(p, lic / name / p.name)
    shutil.rmtree(tmp)


def wheels(cache: Path, req: Path, site: Path, kind: list):
    """下载并安装 Python 包。kind 指定目标系统，所以不用在目标系统上运行。"""
    kind = [*kind, "--python-version", "3.12", "--implementation", "cp", "--abi", "cp312", "--abi", "abi3", "--abi", "none", "--only-binary=:all:"]
    run(sys.executable, "-m", "pip", "download", "-q", "--no-deps", "-d", cache, "-r", req, *kind)
    run(sys.executable, "-m", "pip", "install", "-q", "--no-deps", "--no-index", "--find-links", cache, "-r", req, "--target", site, "--no-compile", *kind)
    s = site / "sherpa_onnx"                                          # 语音识别：只留 Python 要用的库，不要 C 接口和头文件
    shutil.rmtree(s / "include", ignore_errors=True)
    for q in (s / "lib").iterdir():
        if "c-api" in q.name or "cxx-api" in q.name or q.suffix == ".lib":
            q.unlink()


def gmsh(wheels: Path, to: Path):
    """gmsh 的库。pip 安装到指定文件夹时会漏掉包里 data/lib 下的文件，所以自己取出来，放到 gmsh.py 会去找的位置。"""
    with zipfile.ZipFile(next(wheels.glob("gmsh-*.whl"))) as z:
        n = next(n for n in z.namelist() if n.endswith((".dll", ".dylib")))
        f = to / Path(n).name
        f.write_bytes(z.read(n))
        f.chmod(0o755)


def tutorials(foam: Path):
    """官方算例全部留下，打成一个文件：一万多个小文件分开放会拖慢安装，在 Windows 上有的路径还太长。"""
    src, to = foam / "tutorials", foam / "tutorials.zip"
    todo = [x.split("\t") for x in (HERE / "算例里的链接.txt").read_text(encoding="utf-8").splitlines() if "\t" in x]
    while todo:                                                       # Windows 的安装包里少了软链接，照名单把它们指向的文件补上；链接还可能指向另一个链接
        left = []
        for a, b in todo:
            p, q = src / a, Path(os.path.normpath(src / Path(a).parent / b))
            if not p.exists() and q.exists():
                p.parent.mkdir(parents=True, exist_ok=True)           # 只放着链接的文件夹，在 Windows 的安装包里整个都没有
                shutil.copytree(q, p) if q.is_dir() else shutil.copyfile(q, p)
            elif not p.exists():
                left.append([a, b])
        if len(left) == len(todo):
            raise SystemExit(f"官方算例里缺文件：{left[:5]}")
        todo = left
    with zipfile.ZipFile(to, "w", zipfile.ZIP_DEFLATED, compresslevel=9) as z:
        for f in sorted(src.rglob("*")):
            if f.is_file():                                           # 软链接按它指向的文件存
                z.writestr(zipfile.ZipInfo(f.relative_to(src).as_posix(), (2025, 12, 22, 0, 0, 0)), f.read_bytes(), zipfile.ZIP_DEFLATED, 9)
    shutil.rmtree(src)


def voice(cache: Path, to: Path):
    """语音识别模型。"""
    shutil.rmtree(to, ignore_errors=True)
    to.mkdir(parents=True)
    with tarfile.open(fetch(RAW["voice"]["model"], cache)) as t:
        for m in t.getmembers():
            n = Path(m.name).name
            if m.isfile() and (n.endswith(".onnx") or n == "tokens.txt"):
                (to / n).write_bytes(t.extractfile(m).read())
            elif m.isfile() and n == "bpe.model":
                (to / "bpe.vocab").write_text("".join(f"{a}\t{b}\n" for a, b in pieces(t.extractfile(m).read())), encoding="utf-8", newline="\n")
    shutil.copyfile(fetch(RAW["voice"]["vad"], cache), to / "vad.onnx")


def pieces(b: bytes):
    """从 SentencePiece 的 bpe.model 里取出每个词元和它的分数（热词要用）。文件是 protobuf：第 1 个字段是词元，里面 1 是文字、2 是分数。"""
    def fields(b):
        i = 0
        while i < len(b):
            k, i = num(b, i)
            if k & 7 == 2:
                n, i = num(b, i)
                yield k >> 3, b[i:i + n]
                i += n
            elif k & 7 == 5:
                yield k >> 3, b[i:i + 4]
                i += 4
            elif k & 7 == 1:
                i += 8
            else:
                n, i = num(b, i)
                yield k >> 3, n

    def num(b, i):
        n = s = 0
        while True:
            n |= (b[i] & 127) << s
            s, i = s + 7, i + 1
            if b[i - 1] < 128:
                return n, i
    for k, v in fields(b):
        if k == 1:
            q = dict(fields(v))
            yield q[1].decode(), struct.unpack("<f", q.get(2, b"\0" * 4))[0]


def program(r: Path):
    """平台自己的程序。"""
    s = r / "sim"
    shutil.rmtree(s, ignore_errors=True)
    for d in ("sim", "server", "guides", "examples", "assets"):
        copy(ROOT / d, s / d)
    copy(ROOT / "web" / "dist", s / "web" / "dist")
    copy(ROOT / "web" / "src" / "lib", s / "web" / "lib")             # 报告里的图表和界面用同一份代码


def words(f) -> list:
    """不能出现在安装包里的文字。"""
    return [x.strip().encode() for x in Path(f).read_text(encoding="utf-8").splitlines() if x.strip()] if f else []


def go(about: str, steps):
    """命令行：按顺序做每一步，--only 只做其中几步。steps(缓存, 输出, 禁止出现的文字) 返回 {名字: 函数}。"""
    p = argparse.ArgumentParser(description=about)
    p.add_argument("--cache", required=True, help="放下载文件的文件夹，下载过的不会重复下载")
    p.add_argument("--out", required=True, help="输出文件夹")
    p.add_argument("--only", nargs="*", help="只做这几步")
    p.add_argument("--secrets", help="一个文本文件，每行一条不能出现在安装包里的文字")
    a = p.parse_args()
    for k, f in steps(Path(a.cache).resolve(), Path(a.out).resolve(), words(a.secrets)).items():
        if not a.only or k in a.only:
            f()
            print(k, "完成", flush=True)
