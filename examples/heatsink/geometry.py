n = param("n", 9, "翅片数", lo=3, hi=20)
h = param("h", 30, "翅片高", lo=10, hi=60)
W, L, t = 60, 60, 1.5
fin = cq.Workplane("XY").box(W, L, 5, centered=(True, True, False))
for x in np.linspace(-W / 2 + t / 2, W / 2 - t / 2, int(n)):
    fin = fin.union(cq.Workplane("XY").box(t, L, h, centered=(True, True, False)).translate((float(x), 0, 5)))
chip = cq.Workplane("XY").box(20, 20, 2, centered=(True, True, False)).translate((0, 0, -2))
fluid("air", cq.Workplane("XY").box(80, 200, h + 30, centered=(True, True, False)).translate((0, 25, -2)))
solid("heatsink", fin); solid("chip", chip)
name("inlet", "<Y", of="air"); name("outlet", ">Y", of="air"); name("chip_bottom", "<Z", of="chip"); name("duct", rest=True)
