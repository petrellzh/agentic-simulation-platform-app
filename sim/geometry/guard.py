"""运行模型写的脚本之前先检查：只允许建模和数据处理需要的库，拦下会动到算例以外的东西的写法。
这不是严格的安全沙箱，作用是防止误操作和被文件内容诱导的操作；脚本总是在单独的进程里运行，并且有时间限制。"""
from __future__ import annotations

import ast

GEOMETRY = {"cadquery", "numpy", "math", "scipy", "json", "csv", "itertools", "functools", "random", "statistics", "typing", "dataclasses", "collections"}
ANALYSIS = GEOMETRY | {"pyvista", "vtk", "vtkmodules", "matplotlib", "pandas", "re", "datetime", "time", "textwrap", "io", "pathlib", "PIL", "sim", "yaml", "string", "warnings", "bisect", "fractions", "decimal", "cmath", "operator", "copy"}
NAMES = {"exec", "eval", "compile", "__import__", "globals", "vars", "input", "breakpoint", "__builtins__", "__loader__", "__spec__"}
ATTRS = {"system", "popen", "remove", "unlink", "rmtree", "rmdir", "chmod", "symlink_to", "hardlink_to", "kill", "fork", "spawn", "startfile", "ctypeslib", "load_library", "f2py", "distutils", "ScriptMaker"}


def check(code: str, allowed=GEOMETRY):
    """返回问题列表，空列表表示可以运行。"""
    try:
        tree = ast.parse(code)
    except SyntaxError as e:
        return [f"第 {e.lineno} 行语法错误：{e.msg}"]
    bad = []
    for n in ast.walk(tree):
        ln = getattr(n, "lineno", 0)
        if isinstance(n, (ast.Import, ast.ImportFrom)):
            mods = [a.name for a in n.names] if isinstance(n, ast.Import) else [n.module or "."]
            bad += [f"第 {ln} 行：不能导入 {m}（可用：{'、'.join(sorted(allowed))}）" for m in mods if m.split(".")[0] not in allowed]
        elif isinstance(n, ast.Name) and n.id in NAMES:
            bad.append(f"第 {ln} 行：不能使用 {n.id}")
        elif isinstance(n, ast.Attribute) and (n.attr in ATTRS or n.attr.startswith("__") and n.attr not in ("__name__", "__doc__", "__len__")):
            bad.append(f"第 {ln} 行：不能使用 .{n.attr}")
    return bad
