L = param("L", 77, "叉臂长", lo=40, hi=150)
t = param("t", 4, "叉臂厚", lo=2, hi=8)
g, w = 10, 8
arm = lambda s: cq.Workplane("XY").box(t, L, w, centered=(True, False, True)).translate((s * (g + t) / 2, 0, 0))
ring = cq.Workplane("XY").circle(g / 2 + t).circle(g / 2).extrude(w / 2, both=True).intersect(cq.Workplane("XY").box(100, 100, 100, centered=(True, False, True)).translate((0, -100, 0)))
stem = cq.Workplane("XZ").circle(3).extrude(40).translate((0, -g / 2 - t + 1, 0))
solid("fork", arm(1).union(arm(-1)).union(ring).union(stem))
name("handle", "<Y"); name("free", rest=True)
