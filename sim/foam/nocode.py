"""官方算例里要现场编译的几处（coded、#codeStream），换成不用编译的等效写法。用户的电脑上没有编译器。"""
from __future__ import annotations

import math
import re

from . import dicts


def _num(t, name):
    return float(re.search(rf"(?m)^\s*{name}\s+(-?[\d.]+(?:[eE][-+]?\d+)?)\s*;", t)[1])


def _swap(t, key, new):
    """把 key #codeStream {...}; 整段换成 new（key 为空：去掉没有名字的那一段）。"""
    q = dicts.blank(t)
    m = re.search(rf"(?m)^([ \t]*){re.escape(key) + r'[ \t]+' if key else ''}#codeStream\s*\{{", q)
    if not m:
        return t
    n, i = 1, m.end()
    while n and i < len(q):
        n += {"{": 1, "}": -1}.get(q[i], 0)
        i += 1
    e = re.compile(r"\s*;").match(q, i)
    return t[: m.start()] + (f"{m[1]}{key} {new};" if key else "") + t[e.end() if e else i:]


def _inertia(t):
    return _swap(t, "momentOfInertia", "(#eval{ $mass*($Ly*$Ly + $Lz*$Lz)/12 } #eval{ $mass*($Lx*$Lx + $Lz*$Lz)/12 } #eval{ $mass*($Lx*$Lx + $Ly*$Ly)/12 })")


def _points(p, z):
    neg = lambda x: x if not x.startswith("-") else f"#eval{{ {x} }}"
    return "\n(\n" + "\n".join(f"    ({neg(x)} {neg(y)} {k})" for k in z for x, y in p) + "\n)"


def _cylinder(t):
    a = [("$rInner", "0"), ("$rOuter", "0"), ("$xmax", "0"), ("$xmax", "$rOuter45"), ("$rOuter45", "$rOuter45"), ("$rInner45", "$rInner45"), ("$xmax", "$ymax"), ("$rOuter45", "$ymax"),
         ("0", "$ymax"), ("0", "$rOuter"), ("0", "$rInner"), ("-$rInner", "0"), ("-$rOuter", "0"), ("-$xmax", "0"), ("-$xmax", "$rOuter45"), ("-$rOuter45", "$rOuter45"), ("-$rInner45", "$rInner45"),
         ("-$xmax", "$ymax"), ("-$rOuter45", "$ymax")]
    return re.sub(r"(?m)^\s*#remove \([^)]*\"\s*\)[^\n]*\n", "", _swap(t, "vertices", _points(a, ("$zmin", "$zmax"))))


def _cylinder2d(t):
    r = [("$R", "0"), ("$x2", "0"), ("$x3", "0"), ("$x3", "$x2sinPi4"), ("$x2sinPi4", "$x2sinPi4"), ("$RsinPi4", "$RsinPi4"), ("$x3", "$x3"), ("$x2sinPi4", "$x3")]
    a = [*r, ("0", "$x3"), ("0", "$x2"), ("0", "$R"), *((f"-{x}", y) for x, y in r)]
    b = [("0", "0"), ("0", "$x0"), ("$x0", "$x0"), ("$x0", "0"), ("-$x0", "$x0"), ("-$x0", "0")]
    c = [("$xOutlet", "0"), ("$xOutlet", "$x3"), ("$xInlet", "0"), ("$xInlet", "$x3"), ("$xOutlet", "$x2sinPi4"), ("$xInlet", "$x2sinPi4")]
    return _swap(t, "vertices", "\n(" + "".join(_points(p, ("$z0", "$z1"))[2:-2] for p in (a, b, c)) + "\n)")


def _splines(t, xy, *ends):
    return _swap(t, "edges", "\n(\n" + "\n".join(f"    spline {a} {b}\n    (\n" + "\n".join(f"        ({x:.8g} {y:.8g} {z:g})" for x, y in xy) + "\n    )" for a, b, z in ends) + "\n)")


HILL = ((9, (28, 0, 6.775070969851e-3, -2.124527775800e-3)), (14, (25.07355893131, .9754803562315, -1.016116352781e-1, 1.889794677828e-3)), (20, (25.79601052357, .8206693007457, -9.055370274339e-2, 1.626510569859e-3)),
        (30, (40.46435022819, -1.379581654948, 1.945884504128e-2, -2.070318932190e-4)), (40, (17.92461334664, .8743920332081, -5.567361123058e-2, 6.277731764683e-4)), (54, (56.39011190988, -2.010520359035, 1.644919857549e-2, 2.674976141766e-5)))


def _hill(t):
    def y(x):
        x = 252 - x if x > 198 else x
        c = next((c for e, c in HILL if x < e), None)
        return max(0, sum(k * x ** i for i, k in enumerate(c))) if c else 0
    x = [252 * i / 504 for i in range(505)]
    return _splines(t, [(a, y(a)) for a in x], (0, 1, 0), (4, 5, 126))


def _bump(t):
    x = [.3 + .9 * i / 99 for i in range(100)]
    return _splines(t, [(a, .05 * math.sin(math.pi * a / .9 - math.pi / 3) ** 4) for a in x], (2, 3, 1), (14, 15, -1))


def _hump(t):
    v = lambda n: _num(t, n)

    def count(r, ratio, d, l):                                        # 等比分格：首尾格子大小和总长给定时的格数
        n = math.log(ratio) / math.log(r)
        for _ in range(100):
            c, k = ratio ** (1 / (n - 1)), ratio ** (n / (n - 1))
            f = d * (1 - k) / (1 - c) - l
            if abs(f) <= 1e-10:
                break
            n -= f / (d * math.log(ratio) / (n - 1) ** 2 * ((1 - c) * k - (1 - k) * c) / (1 - c) ** 2)
        return math.floor(n)
    nf = math.floor((v("x2Bottom") - v("x1Bottom")) / v("dxFocus") + 1e-9)
    n3 = count(v("rxOutlet"), v("dxOutlet") / (1.05377349658562 * v("dxFocus")), v("dxFocus"), v("xOutlet") - v("x2Bottom"))
    q, d, l = v("rxOutlet"), 1.00141417674807 * (v("x2Top") - v("x1Top")) / nf, v("xOutlet") - v("x2Top")
    for _ in range(100):
        f = d * (q ** n3 - 1) / (q - 1) - l
        if abs(f) <= 1e-10:
            break
        q -= f / (d * ((q - 1) * n3 * q ** (n3 - 1) - (q ** n3 - 1)) / (q - 1) ** 2)
    top = v("yMax") - v("yMin") - v("LyMid") - v("LyFocus") - v("LyBL")
    for k, x in {"NxZ1": count(v("rxInlet"), v("dxInlet") / v("dxFocus"), v("dxFocus"), v("x1Bottom") - v("xInlet")), "NxZ3": n3, "rxOutletcorr": f"{q:.10g}",
                 "NyZ1": count(v("ryBL"), v("dyFocus") / v("dyWall"), v("dyWall"), v("LyBL")), "NyZ3": count(v("ryMid"), v("dyMid") / v("dyFocus"), v("dyFocus"), v("LyMid")),
                 "NyZ4": count(v("ryTop"), v("dyMid") / v("dyTop"), v("dyTop"), top)}.items():
        t = _swap(t, k, str(x))
    return _swap(t, "", "")


def _put(key, new):
    return lambda t: dicts.put(t, key, new)


# 算例路径里的一段, 文件, 怎么换（大多是要编译的代码；沿网格的棱取样会让求解程序一直卡住，往里挪一点）
FIX = (
    ("floatingObject", "constant/dynamicMeshDict.sixDoF", _inertia),
    ("floatingBody", "constant/dynamicMeshDict", _inertia),
    ("potentialFoam/cylinder", "system/blockMeshDict", _cylinder),
    ("cylinder2D", "system/blockMeshDict.main", _cylinder2d),
    ("periodicHill", "system/blockMeshDict", _hill),
    ("bump2D", "system/blockMeshDict", _bump),
    ("wallMountedHump", "system/blockMeshDict", _hump),
    ("simpleFoam/pipeCyclic", "0.orig/U", _put("boundaryField.inlet", "{ type exprFixedValue; valueExpr \"vector(1, 2*pos().z(), -2*pos().y())\"; value $internalField; }")),
    ("rhoSimpleFoam/squareBendLiq", "0.orig/U", _put("boundaryField.inlet.massFlowRate", "5")),
    ("oscillatingCylinder", "0.orig/pointDisplacementy", _put("boundaryField.cylinder", "{ type uniformFixedValue; uniformValue { type sine; amplitude 0.001; frequency 200; scale 1; level 0; } value $internalField; }")),
    ("poolEvaporation", "0.orig/T", _put("boundaryField.left.h", "{ type expression; expression \"(T >= 1000) ? 800 : (T >= 600) ? (0.2*T + 200) : 300\"; }")),
    ("twoPhasePachuka", "0.orig/U", _put("boundaryField.inlet.uniformValue", "{ type table; values ((0 (0 0 0.1)) (1 (0 0 0.1)) (4 (0 0 0.3)) (14 (0 0 0.5))); }")),
    ("damBreakLeakage", "system/createBafflesDict", _put("baffles.cyclicFaces.patches.master.scale", "{ type mappedFile; mapMethod nearest; fieldTable scale; }")),      # 数值在 constant/boundaryData 里，见 _slit
)


VORTEX = """FoamFile
{
    version     2.0;
    format      ascii;
    class       dictionary;
    object      setExprFieldsDict;
}

readFields ( U p T );

// D=0.57, UInf=50, pInf=101325, TInf=224；A=-0.3*D*UInf，r2=(0.5*D)^2/ln(10)，rho=pInf/(287*TInf)
vars
(
    "r2=0.03527557"
    "rho=1.576111"
    "Psi=-8.55*exp(-0.5/r2*(sqr(pos().x()) + sqr(pos().y())))"
);

expressions
(
    U { field U; dimensions [0 1 -1 0 0 0 0]; variables $vars; expression "vector(50 - Psi/(rho*r2)*pos().y(), Psi/(rho*r2)*pos().x(), 0)"; }
    p { field p; dimensions [1 -1 -2 0 0 0 0]; variables $vars; expression "101325 - 0.5*sqr(Psi)/(rho*r2)"; }
    T { field T; dimensions [0 0 0 1 0 0 0]; variables $vars; expression "224*pow((101325 - 0.5*sqr(Psi)/(rho*r2))/101325, 0.4/1.4)"; }
);
"""


def _slit(root):
    """挡板在 0.5 秒以后打开一条缝（y 在 0.07 到 0.1 之间）：打开的比例写成随位置和时间变化的数据文件。"""
    y = [.0495 + .001 * i for i in range(159)]
    for side in ("coupled_half0", "coupled_half1"):
        d = root / "constant/boundaryData" / side
        for t in ("0", "0.5", "0.501"):
            (d / t).mkdir(parents=True, exist_ok=True)
            (d / t / "scale").write_text("(\n" + "\n".join("1" if t == "0.501" and .07 < a < .1 else "0" for a in y) + "\n)\n", encoding="utf-8", newline="\n")
        (d / "points").write_text("(\n" + "\n".join(f"(0.3042 {a:.4f} 0.0073)" for a in y) + "\n)\n", encoding="utf-8", newline="\n")


def fix(where: str, root, steps=None):
    if where.endswith("damBreakLeakage"):
        _slit(root)
    if "rutlandVortex2D" in where and steps:                          # 初始的涡原来靠编译的代码写进场里
        (root / "system/setExprFieldsDict").write_text(VORTEX, encoding="utf-8", newline="\n")
        (root / "system/preProcess").unlink(missing_ok=True)
        steps[:] = ["setExprFields" if "-postProcess" in x else x for x in steps]
    for part, f, how in FIX:
        if part in where:
            for p in root.rglob(f):
                t = p.read_text(encoding="utf-8")
                if (n := how(t)) != t:
                    p.write_text(n, encoding="utf-8", newline="\n")
