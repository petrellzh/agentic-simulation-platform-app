N = param("N", 7, "叶片数", lo=3, hi=15)
tip = param("tip", 1.0, "叶尖间隙", lo=0.3, hi=3)
turn = param("turn", 0, "叶片整体多转的角度", lo=-8, hi=8)
# 轮毂半径 50，机匣半径 100；叶片从叶根到叶尖越来越斜，因为越靠外圆周速度越大
hub, shroud = [(-60, 50), (120, 50)], [(-60, 100), (120, 100)]
sections = [blade_section(r, chord=c, stagger=-(g + turn), camber=-b, thickness=0.09, te=0.012)
            for r, c, g, b in [(48, 44, 41, 16), (65, 46, 50, 11), (83, 48, 57.5, 8), (102, 50, 63, 6)]]
fluid("air", blade_row(hub, shroud, sections, blades=N, tip=tip))
