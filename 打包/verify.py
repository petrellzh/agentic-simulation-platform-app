"""检查组装好的 Mac 应用：签名、芯片架构、最低系统版本、依赖库能不能找到、应用封条是否完整、有没有把密钥带进去。不需要 Mac。

用法：python 打包/verify.py "Agentic Simulation Platform.app" [不能出现的文字所在的文件]
"""
from __future__ import annotations

import hashlib
import os
import plistlib
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))
import signature  # noqa: E402

SYSTEM = ("/usr/lib/", "/System/")


def main(app: Path, secrets=()):
    bad, n, newest = [], 0, (0, 0)
    files = {f: r for f, _, r in signature.scan(app) if r is not None or bad.append(f"{f.relative_to(app)}：没有苹果芯片的版本")}
    exe = {f for f, r in files.items() if r["kind"] == 2}             # 可执行程序，其余是库
    # 每个库可能被哪些程序加载：同一个求解器文件夹、或者 Python
    def hosts(f):
        s = str(f)
        for k in ("/solvers/OpenFOAM-v2512/", "/solvers/ccx/", "/python/", "/Frameworks/"):
            if k in s:
                return [e for e in exe if k in str(e)] or [f]
        return [f]

    def parents(f):                                                   # 加载它的模块：查找路径会沿着加载关系往上传
        s = str(f)
        if "/site-packages/" not in s:
            return set()
        top = s.partition("/site-packages/")[2].split("/")[0]
        return {o for o, r in files.items() if r["rpaths"] and f"/site-packages/{top}/" in str(o) and o.suffix == ".so"}

    cache = {}

    def find(dep, f):
        if dep.startswith(SYSTEM):
            return True
        up = cache.setdefault(f.parent, parents(f)) if dep.startswith("@rpath/") else set()
        for e in ([f] if f in exe else hosts(f)[:400]):
            sub = lambda p, o: Path(os.path.normpath(p.replace("@loader_path", str(o.parent)).replace("@executable_path", str(e.parent))))
            if dep.startswith("@rpath/"):
                for o in {f, e} | up:
                    if any(sub(r, o).joinpath(dep[7:]).exists() for r in files.get(o, {"rpaths": []})["rpaths"]):
                        return True
            elif dep.startswith("@"):
                if sub(dep, f).exists():
                    return True
        return False
    for f, r in files.items():
        n += 1
        name = f.relative_to(app)
        if r["signature"]:
            bad.append(f"{name}：{r['signature']}")
        if r["min"] and r["min"] > newest:
            newest = r["min"]
        if r["min"] and r["min"] > (14, 0):
            bad.append(f"{name}：要 macOS {r['min'][0]}.{r['min'][1]} 以上")
        for d, weak in r["deps"]:
            if f.suffix in (".dylib", ".so") and Path(d).name == f.name:
                continue                                              # 自己的名字
            if not weak and not find(d, f):
                bad.append(f"{name}：找不到依赖 {d}")
        if f in exe and not os.access(f, os.X_OK):
            bad.append(f"{name}：没有可执行权限")
    r = app / "Contents" / "Resources"
    for k in ("python/bin/python3.12", "python/lib/libgmsh.*.dylib", "solvers/ccx/bin/ccx", "solvers/OpenFOAM-v2512/platforms/*/bin/chtMultiRegionSimpleFoam", "solvers/OpenFOAM-v2512/platforms/*/bin/cartesianMesh", "solvers/OpenFOAM-v2512/tutorials.zip", "solvers/voice/encoder*.onnx", "solvers/voice/bpe.vocab", "solvers/voice/vad.onnx",
              "python/lib/python3.12/site-packages/sherpa_onnx/lib/_sherpa_onnx*.so", "python/lib/python3.12/site-packages/wildmeshing/_core*.so", "sim/sim/voice_words.txt", "sim/web/dist/mic.js", "sim/web/dist/index.html", "sim/web/lib/chart.js", "app/main.js"):
        if not any(r.glob(k)):
            bad.append(f"缺少 {k}")
    # 封条：Contents 下除可执行文件外的每个文件都要登记，内容要一致
    seal = plistlib.loads((app / "Contents/_CodeSignature/CodeResources").read_bytes())["files2"]
    have = {str(f.relative_to(app / "Contents")): f for f in (app / "Contents").rglob("*") if f.is_symlink() or f.is_file()}
    main_exe = "MacOS/" + plistlib.loads((app / "Contents/Info.plist").read_bytes())["CFBundleExecutable"]
    nested = [k for k, v in seal.items() if "cdhash" in v]
    for k, f in have.items():
        if k in (main_exe, "Info.plist", "PkgInfo") or k.startswith("_CodeSignature/") or any(k == q or k.startswith(q + "/") for q in nested):
            continue
        v = seal.get(k)
        if v is None:
            bad.append(f"{k}：没有登记在签名里")
        elif f.is_symlink():
            if v.get("symlink") != os.readlink(f):
                bad.append(f"{k}：软链接和签名里登记的不一致")
        elif hashlib.sha256(f.read_bytes()).digest() != v.get("hash2"):
            bad.append(f"{k}：内容和签名里登记的不一致")
    gone = [k for k in seal if k not in have and k not in nested]
    bad += [f"{k}：签名里有，文件没有" for k in gone]
    for f in have.values():                                           # 软链接指向存在、不指到应用外面
        if f.is_symlink():
            t = Path(os.path.normpath(f.parent / os.readlink(f)))
            if os.path.isabs(os.readlink(f)) or not t.exists() or app.resolve() not in t.resolve().parents:
                bad.append(f"{f.relative_to(app)}：软链接有问题 → {os.readlink(f)}")
    for b in secrets:
        bad += [f"{k}：里面有不该发布的内容" for k, f in have.items() if not f.is_symlink() and b in f.read_bytes()]
    print(f"{n} 个程序文件，最低要求 macOS {newest[0]}.{newest[1]}；登记 {len(seal)} 个文件；发现 {len(bad)} 个问题")
    for q in bad[:60]:
        print(" -", q)
    return not bad


if __name__ == "__main__":
    s = [x.strip().encode() for x in Path(sys.argv[2]).read_text(encoding="utf-8").splitlines() if x.strip()] if len(sys.argv) > 2 else []
    sys.exit(not main(Path(sys.argv[1]), s))
