dimension(2)
L = param("L", 50, "边长", lo=5, hi=500)
fluid("air", cq.Workplane("XY").rect(L, L).extrude(1))
name("hot", "<X"); name("cold", ">X"); name("wall", rest=True)
