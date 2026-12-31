# 结果分析脚本（python 工具）
可用：r（当前算例的结果）、case("方案名")、cases()（所有算好的方案）、np、math、chart、table、figure。用 print 输出要看的数字。温度单位 ℃，应力 MPa，位移 mm，其余国际单位；坐标用几何单位。二维积分量是每米厚度，轴对称是整圈。

## r 的函数
- `r.fields()` 有哪些场（按压力、速度、温度、湍流、壁面、物性、网格等分组，先 print 看一遍）；`r.faces()` 有哪些面；`r.times` 保存的时刻。常用：U、p、T、ptot、Cp、Mach、vorticity、Q、lambda2、strain；湍流 k、omega、epsilon、nut（湍流黏度）、nutRatio（湍流黏度比）、muEff（有效黏度）、TI（湍流强度）、Lt（湍流长度尺度）、Gk（湍动能生成）、R（雷诺应力）；只在壁面上的 yPlus、tau（剪应力）、Cf、q（热流）、h、Nu；结构 mises、disp、s1、s3、sxx…、sf。矢量取分量写 "U.x"，不写是大小。
- 没有的量用公式定义：`r.define("动压", "0.5*rho*mag(U)**2", unit="Pa")`，之后和别的场一样用，界面里也能选。可用 grad div curl mag dot cross sqrt exp log where(条件, 是, 否)，坐标 x y z
- `r.stats("T", part="chip")` → {max, min, mean, max_at, …}；`r.max("T")`、`r.min("p")`、`r.mean("p", "inlet")`（面平均）
- `r.value("U.x", [x, y, z])` 一个点；`r.probe("T", [[x,y,z], …])` 多个点；`s, v = r.line("U", [x0,y0,z0], [x1,y1,z1], n=200)` 沿线，s 是距离
- `q = r.on("p", "cylinder")` 面上的分布：q["x"]（n×3 坐标）、q["value"]、q["area"]、q["normal"]（指向流体外面、固体里面：物体上表面的 y 分量是负的）；矢量场（U、tau、disp）的 q["value"] 是大小，三个分量在 q["vector"]（n×3）
- `r.flow("inlet")` 质量流量 kg/s，`r.volume_flow("inlet")` 体积流量 m³/s（流进为正）；`r.bulk("T", "outlet")` 流量加权平均；`r.force("ball")["total"]` 受力 N，`r.force(["blade", "hub"], center=[0, 0, 0])["moment"]` 力矩 N·m（转动部件的扭矩、轴功率、效率，结果摘要里已经有了）；`r.heat("hot")` 热量 W；`r.integral("q", "hot")` 面积分；`r.area("hot")` m²
- 分布曲线 `r.xy(场, 位置, x=横坐标)`，返回的东西直接交给 chart。位置：面名（二维是连好的曲线，三维是散点）、`{"line": [[0,0,0],[100,0,0]]}`、`{"arc": {"center": [0,0,0], "radius": 60, "axis": "z"}}`、`{"slice": {"axis": "x", "at": 50}}`；横坐标 "x" "y" "z" "s"（沿线长度）"r" "angle"（绕中心的角度，center=[…]）、方向 [1,1,0] 或另一个场名；三维散点加 bins=40 分段取平均
- 沿程变化 `r.along("p", "x", n=40, weight="mass")`：垂直于 x 切 40 个截面，每个截面取平均（mass 是按质量流量加权，算压降、混合温度用它）
- 积分报表 `rep = r.report("p", ["inlet", "outlet"])`，位置也可以是切面、`{"iso": {"field": "T", "value": 60}}` 等值面，不写是体积积分。每行有 area、mean、mass_mean、min、max、std、integral、mass_flow、volume_flow、uniformity（均匀性，1 是完全均匀），取数 rep["outlet"]["mean"]，print(rep) 是整张表。几个切面一起取：`r.report("Ut", [{"slice": {"axis": "z", "at": 10}}, {"slice": {"axis": "z", "at": 30}}])`，每个一行，逐行用 rep["rows"].items()
- `r.histogram("yPlus", "wing", bins=20)` 分布的百分比；`r.projected("car", "x")` 沿 x 看的投影面积 m²（算阻力系数用）
- `r.timeline("T", [x,y,z])`、`r.timeline("p", "wall", "max")` 用保存的各帧算随时间的变化；`s = r.spectrum("cyl.Cl")` 监测曲线的频谱，主要频率在 s["peaks"][0]["f"]
- `r.section([x, y, z], "z")` 固体过这一点、法向为 z 的截面上的内力：轴力、剪力、弯矩、扭矩、名义应力（print 出来就是一句话；取数用 ["N"]、["V"]、["M"]、["axial"]、["max"]、["min"]，N、N·m、MPa）。第一个参数只写一个数就是整个切面
- `t, v = r.history("cyl.Cl")` 监测曲线；`r.histories()` 全部曲线名。单位：压力 Pa，温度 K，流量 kg/s（流进为负），热量 W，力 N
- `r.reference(velocity=30, length=100)` 改 Cp、Cf、Nu、St、湍流强度这些系数用的参考值：velocity m/s、density kg/m³、length 几何单位、temperature ℃，写 None 恢复自动，什么都不写是看现在的值。只影响后处理，界面跟着变；自动取的值不合适（内流、几个入口、自然对流）时才改
- 最后一个参数可以写 time=时刻（秒，取最接近的保存时刻；-1 是最后一帧），默认最后一帧。模态、屈曲写序号（0 是第 1 阶，默认第 1 阶），谐响应写频率（默认共振那一帧）
- `r.run`（求解信息）、`r.spec`（设置）、`r.spec["_mat"]["water"]["rho"]`（物性，全部是国际单位，E 和 yield 是 Pa）
- 和公式比较时先把单位统一：坐标是几何单位（常是 mm），应力是 MPa，物性是国际单位

## 出图表（界面和报告里都会显示）
```python
chart("翼型表面压力系数", {"计算": r.xy("Cp", "wing", x="x"), "试验": {"x": [...], "y": [...], "points": True}}, x="x [mm]", y="Cp", flip=True)
s, u = r.line("U.x", [500, -25, 0], [500, 25, 0])
chart("出口段速度分布", {"计算": (s, u), "理论": {"x": s, "y": 2*0.1*(1-((s-25)/25)**2), "dash": True}}, x="位置 [mm]", y="速度 [m/s]")
chart("各方案最高温度", {"最高温度": [60.1, 55.2]}, categories=["方案A", "方案B"], x="方案", y="温度 [℃]", kind="bar")
table("对比", ["量", "计算", "经验值", "误差 %"], [["Nu", 3.68, 3.66, 0.5]])
```
x、y 不写时用曲线自带的名字和单位。对数轴加 xlog=True / ylog=True，纵轴上下颠倒 flip=True（翼型 Cp 习惯这样画），参考线 refs=[{"y": 80, "label": "限值"}]。每张图最多 8 条线，不同量纲的量分开画。

## 上下表面分开画
```python
q = r.on("Cp", "wing")
up = q["normal"][:, 1] < 0        # normal 指向流体域外，也就是指向物体内部
for name, k in (("上表面", up), ("下表面", ~up)):
    print(name, q["value"][k].min(), q["x"][k][q["value"][k].argmin()])
```
