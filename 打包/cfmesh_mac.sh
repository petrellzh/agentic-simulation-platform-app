#!/bin/bash
# 给 Mac 版编译 cfMesh：Mac 的 OpenFOAM 包里没有它，Windows 的有。
# 只在换 OpenFOAM 或 cfMesh 版本时运行一次（Actions › Mac 编译 cfMesh），结果放进 打包/cfmesh-mac-arm64.tar.xz。
# 用法：cfmesh_mac.sh 输出.tar.xz        cfMesh 是 GPL-3.0 软件，源码：https://gitlab.com/openfoam/community/cfmesh
set -euo pipefail
here=$(cd "$(dirname "$0")" && pwd)
out=$1
COMMIT=66409e8686                                    # 和 OpenFOAM v2512 对应的版本
tmp=$(mktemp -d)
url=$(python3 -c "import json;print(json.load(open('$here/原料.json'))['mac']['openfoam']['url'])")
sum=$(python3 -c "import json;print(json.load(open('$here/原料.json'))['mac']['openfoam']['sha256'])")
curl -sfL -o "$tmp/of.zip" "$url"
echo "$sum  $tmp/of.zip" | shasum -a 256 -c -
ditto -x -k "$tmp/of.zip" "$tmp/app" && rm "$tmp/of.zip"
mkdir "$tmp/vol"
hdiutil attach -quiet -nobrowse -shadow "$tmp/shadow" -mountpoint "$tmp/vol" "$(find "$tmp/app" -name '*.dmg' | head -1)"
trap 'cd /; hdiutil detach -quiet -force "$tmp/vol" || true' EXIT
rm -f "$tmp/vol/wmake/rules/General/Clang/openmp"    # 苹果自带的编译器不认识 -fopenmp，要这样写
printf 'COMP_OPENMP = -Xpreprocessor -fopenmp\nLINK_OPENMP = -lomp\n' > "$tmp/vol/wmake/rules/General/Clang/openmp"
set +eu
source "$tmp/vol/etc/bashrc"
set -eu
echo "OpenFOAM $WM_PROJECT_VERSION  $WM_OPTIONS  $(c++ --version | head -1)"
curl -sfL "https://gitlab.com/openfoam/community/cfmesh/-/archive/$COMMIT/cfmesh-$COMMIT.tar.gz" -o "$tmp/cf.tgz"
shasum -a 256 "$tmp/cf.tgz"
mkdir "$tmp/src" && tar xzf "$tmp/cf.tgz" -C "$tmp/src" --strip-components 1
export FOAM_MODULE_APPBIN="$tmp/cf/bin" FOAM_MODULE_LIBBIN="$tmp/cf/lib" FOAM_USER_APPBIN="$tmp/cf/bin" FOAM_USER_LIBBIN="$tmp/cf/lib"
mkdir -p "$tmp/cf/bin" "$tmp/cf/lib"
export MACOSX_DEPLOYMENT_TARGET=14.0                  # 软件支持到 macOS 14；不写就按编译用的系统来，旧系统打不开
cd "$tmp/src"
./Allwmake -j "$(sysctl -n hw.ncpu)" > "$tmp/build.log" 2>&1 || { grep -n "error" "$tmp/build.log" | head -40; tail -40 "$tmp/build.log"; exit 1; }
grep -c "warning:" "$tmp/build.log" || true
ls -la "$tmp/cf/bin" "$tmp/cf/lib"
for f in "$tmp"/cf/bin/* "$tmp"/cf/lib/*.dylib; do
    v=$(otool -l "$f" | awk '/minos/{print $2; exit}')
    [ "$v" = "$MACOSX_DEPLOYMENT_TARGET" ] || { echo "$(basename "$f") 要 macOS $v 以上"; exit 1; }
done
for f in "$tmp"/cf/bin/* "$tmp"/cf/lib/*.dylib; do   # 去掉只在这台机器上有效的查找路径
    strip -x "$f" 2>/dev/null || true
    otool -l "$f" | awk '/LC_RPATH/{r=1} r&&/ path /{print $2; r=0}' | { grep "^/" || true; } | while read -r p; do install_name_tool -delete_rpath "$p" "$f"; done
    codesign --force --sign - "$f"
done
otool -L "$tmp/cf/bin/cartesianMesh" "$tmp/cf/lib/libmeshLibrary.dylib"
otool -l "$tmp/cf/bin/cartesianMesh" "$tmp/cf/lib/libmeshLibrary.dylib" | grep -A2 LC_RPATH | grep path
rm -rf "$tmp/vol/tutorials"                           # 映像里没有空地方，腾一点
cp "$tmp"/cf/bin/* "$FOAM_APPBIN/" && cp "$tmp"/cf/lib/*.dylib "$FOAM_LIBBIN/"      # 放到安装包里的位置再试运行
rm -rf "$tmp/cf0" && mv "$tmp/cf" "$tmp/cf0"
for k in cartesianMesh/singleOrifice tetMesh/cutCubeOctree pMesh/multipleOrifices; do
    d=$(find "$tmp/src/tutorials" -maxdepth 2 -path "*/$k" | head -1)
    [ -n "$d" ] || d=$(find "$tmp/src/tutorials/${k%/*}" -maxdepth 1 -mindepth 1 -type d | head -1)
    cd "$d"; echo "== ${k%/*} $(basename "$d")"
    time "${k%/*}" > log.mesh 2>&1 || { tail -20 log.mesh; exit 1; }
    checkMesh -constant 2>&1 | grep -E "cells:|non-orthogonality Max|Mesh OK|Failed" || true
done
cd "$tmp/cf0" && tar cJf "$out" bin lib && ls -la "$out" && shasum -a 256 "$out"
