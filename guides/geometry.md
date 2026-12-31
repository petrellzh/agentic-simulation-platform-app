# 几何脚本
Python 脚本，用 CadQuery（变量 cq）建模，不需要 import。已经准备好的名字：cq、np、math 和下面这些函数。

## 函数
- `unit("mm")`：长度单位，默认 mm，可选 um、cm、m、inch。整个脚本只用一种。
- `dimension(2)`：二维。在 XY 平面画轮廓，沿 Z 拉伸任意厚度（一般写 1）。`dimension("axi")`：轴对称，X 轴是对称轴，只画 Y≥0 的半个剖面再拉伸。不写就是三维。
- `D = param("D", 20, "管径", lo=5, hi=50)`：可调参数，返回当前值。用户会改的尺寸、参数研究要扫的尺寸都用它。
- `fluid("air", 形状)`：流体域。`solid("fin", 形状)`：固体。固体会自动从流体里扣掉，不用自己减。固体之间不能重叠。
- `name("inlet", "<X")`：给面起名，边界条件按名字设置。先写的优先，最后一般写 `name("wall", rest=True)` 收尾。
  - 选择器：`<X` X 最小处的面，`>Z` Z 最大处的面，`|Z` 法向平行 Z 的面，`#Z` 法向垂直 Z 的面，`%Cylinder` 圆柱面。可写几个取并集：`name("side", "<Y", ">Y")`
  - `on=形状`：贴在这个形状表面上的面，如 `name("cylinder", on=cyl)`
  - `near=(x,y,z)`：离这个点最近的面（二维写两个数），也可以是几个点的列表
  - `where=lambda f: f.center[0] > 5 and f.kind == "cylinder"`：f 有 center、normal、area、kind（plane、cylinder、cone、sphere…）、radius、bbox
  - `of="fin"`：只在这个部件的表面里选
- 名字只能用英文字母、数字、下划线，字母开头。
- 两个部件的接触面自动叫 `前一个_to_后一个`（按声明顺序，如 air_to_fin），会自动传热/传力，不用起名也不用设边界。
- `load("零件.step")`：读用户导入的文件（STEP、IGES、BREP、STL、OBJ、PLY、3MF）。CAD 文件和 3MF 自动换算成毫米；STL、OBJ、PLY 没有单位，数值当成当前 unit。`load("a.stl", cap=True)` 把开口封起来；`load("a.stl", repair=True)` 修补有破洞、自相交、零件互相穿插的三角网格，写成数字就是允许的偏差（几何单位），小细节会稍微变平，导入后提示不封闭或划网格失败时用。STL 物体有 .translate、.rotate(起点, 终点, 角度)、.scale、.bounds、.size、.center，可以从 CadQuery 实体里减：`box.cut(stl)` 或直接 `box - stl`。
- `around(物体)`：外流计算域，默认来流沿 +X。上游、下游、侧面的距离是物体最大尺寸的倍数，三维默认 5、10、5，二维默认 20、30、20，一般不用改；要改写 up、down、side、flow="-y"，up、down 不要比 side 小。二维、轴对称先写 dimension。
- `naca("2412", chord=100, alpha=5)`：翼型轮廓点，前缘在原点。用 `cq.Workplane("XY").spline(naca(...)).close().extrude(1)` 变成实体。翼型、叶型这类光滑外形都用 spline，不要用 polyline：折线的棱角会让表面压力出现锯齿。
- `imprint(形状, 工具形状)`：在形状表面印出一块区域（形状不变），这样同一个平面能分成两个名字，如芯片顶面的热源区。
- 叶轮机械（风扇、压气机、涡轮、泵、水轮机的一排叶片）用 `blade_row`，返回一个叶片通道的流体域，转轴必须是 Z 轴，流动从进口到出口：
  - `blade_row(hub, shroud, sections, blades=叶片数, tip=叶尖间隙)`：hub、shroud 是轮毂线、机匣线的 (z, r) 点，叶片前后都要留出 0.5～1 倍弦长，不够长就加 `extend=(0.5, 0.8)`（前、后各几倍弦长），会自动延长；sections 是从轮毂到机匣的叶型，至少两个截面，最外、最里的截面稍微伸出流道更好。tip、root 写一个数或 (前缘, 尾缘)
  - 面会自动叫 inlet、outlet、hub、shroud、blade、per1、per2，不用再写 name；per1、per2 是两侧的周期面，边界会自动设好。改名用 names={"shroud": "casing"}
  - 离心、向心叶轮：半径大的那一头，叶片外面的一段流道接的是固定的扩压段或蜗壳，那里的轮毂、机匣会单独叫 hub_out、shroud_out（向心的是 hub_in、shroud_in）。它们不转，不要写进 rotating 的 walls，否则扬程、扭矩会偏大两三成。轴流的不分；要自己定从哪里分开写 `wheel=(前, 后)`：叶片前、后各有几倍子午弦长跟着转，None 是那一头不分，如 wheel=(0.1, 0.1)
  - 轴流叶片的截面用 `blade_section(r, chord=弦长, stagger=安装角, camber=折转角, thickness=0.1)`：角度从轴向量起，正的朝 +θ；前缘角 = 安装角 + 折转角/2，尾缘角 = 安装角 - 折转角/2。转子的叶片斜向和转动相反的方向：绕 +Z 正转（rpm 为正）的风扇、压气机、泵，stagger 和 camber 写负的
  - 离心、混流叶轮用 `blade_angles(hub, shroud, le=((z,r) 轮毂处, (z,r) 机匣处), te=(…, …), beta={0: [前缘角, …, 尾缘角], 1: […]}, thickness=厚度)` 生成 sections，角度是和子午方向的夹角（手册上从圆周方向量的叶片角 β 要写成 90-β）。前缘放在流道转弯的地方，不要放在进口的直管里；从前缘到尾缘绕轴转过的角度一般是 90°～160°，结果里会写出来
  - 导入的叶片文件：`blade_row(load("rotor.geomTurbo"))`，有几排叶片时 `load("stage.geomTurbo", row=2)`；BladeGen 的 .inf 要连同它的三个 .curve 一起导入。流道太长时也用 extend 截短
  - 只有用 blade_row 建的通道，才能选 TurboGrid、AutoGrid5 来划

## 例子
三维外流（汽车、球、建筑）：刚体不用声明成 solid，直接从流体里减掉
```python
R = param("R", 50, "球半径")
ball = cq.Workplane("XY").sphere(R)
fluid("air", around(ball).cut(ball))
name("inlet", "<X"); name("outlet", ">X"); name("ball", on=ball); name("far", rest=True)
```
二维圆柱绕流
```python
dimension(2)
D = param("D", 100, "圆柱直径")
cyl = cq.Workplane("XY").circle(D/2).extrude(1)
fluid("air", around(cyl).cut(cyl))
name("cylinder", on=cyl); name("inlet", "<X"); name("outlet", ">X"); name("far", rest=True)
```
弯管（沿路径扫掠）
```python
D, R, L = param("D", 50, "内径"), param("R", 100, "弯曲半径"), param("L", 250, "直管段长")
path = cq.Workplane("XZ").lineTo(L, 0).radiusArc((L + R, R), -R).lineTo(L + R, R + L)
pipe = cq.Workplane("YZ").circle(D/2).sweep(path)
fluid("water", pipe)
name("inlet", "<X"); name("outlet", ">Z"); name("wall", rest=True)
```
散热器共轭传热（流体 + 两个固体）
```python
n, h, t = param("n", 9, "翅片数"), param("h", 30, "翅片高"), 1.5
W, L = 60, 60
fin = cq.Workplane("XY").box(W, L, 5, centered=(True, True, False))
for x in np.linspace(-W/2 + t/2, W/2 - t/2, int(n)):
    fin = fin.union(cq.Workplane("XY").box(t, L, h, centered=(True, True, False)).translate((float(x), 0, 5)))
chip = cq.Workplane("XY").box(20, 20, 2, centered=(True, True, False)).translate((0, 0, -2))
fluid("air", cq.Workplane("XY").box(80, 220, 60, centered=(True, True, False)).translate((0, 20, -2)))
solid("heatsink", fin); solid("chip", chip)
name("inlet", "<Y", of="air"); name("outlet", ">Y", of="air"); name("chip_bottom", "<Z", of="chip"); name("duct", rest=True)
```
轴流风扇的一个叶片通道（绕 Z 轴 3000 rpm，设置里写 rotating: [{axis: [0,0,1], center: [0,0,0], rpm: 3000, walls: [hub, blade]}]）
```python
N, tip = param("N", 7, "叶片数"), param("tip", 1.0, "叶尖间隙")
hub, shroud = [(-60, 50), (120, 50)], [(-60, 100), (120, 100)]
sections = [blade_section(r, chord=c, stagger=-g, camber=-b, thickness=0.09)
            for r, c, g, b in [(48, 44, 41, 16), (65, 46, 50, 11), (83, 48, 57.5, 8), (102, 50, 63, 6)]]
fluid("air", blade_row(hub, shroud, sections, blades=N, tip=tip))
```
离心叶轮
```python
hub = [(-30, 20), (0, 20), (20, 24), (38, 40), (46, 62), (48, 90), (48, 150)]
shroud = [(-30, 45), (0, 45), (15, 47), (28, 56), (36, 72), (40, 95), (40, 150)]
sections = blade_angles(hub, shroud, le=((0, 20), (0, 45)), te=((48, 100), (40, 100)), beta={0: [-45, -40, -30], 1: [-62, -50, -30]}, thickness=2.0, stack="te")
fluid("air", blade_row(hub, shroud, sections, blades=7, tip=0.5))
```
用导入的零件做内流（STEP、IGES、STL 都行，管口要在平面上）：`cavity` 自动把管口封平，取出里面的空间，并打印每个开口的位置和直径
```python
part = load("valve.step")
fluid("water", cavity(part))          # 有几个腔时用 cavity(part, at=(x, y, z)) 指定
name("inlet", "<X"); name("outlet", ">X"); name("branch", near=(0, 0, 100)); name("wall", rest=True)
```
要同时算管壁的传热或受力，再加一句 solid("valve", part)。管口不在平面上时，用“填满的外形减去零件”：`full.cut(part).solids(cq.selectors.NearestToPointSelector((0, 0, 0)))`。

## 容易出错的地方
- 阵列、参数化循环里的坐标要转成 float，数量要转成 int。
- `box` 默认以原点为中心；不想居中时用 centered=(True, True, False)。
- 圆角、倒角失败时先去掉，对流场影响小的小特征（螺纹、刻字、小圆角）应当删掉，网格会小很多。
- 流体域要完整包住固体的发热面；固体贴着域边界时，尺寸要正好对齐，不要留 0.01 mm 的缝。
- 对称的问题只算一半或四分之一，切开的面起名 symmetry。
- 细长管、平板间流动、轴对称零件优先用二维或轴对称，又快又准。
- 二维时所有部件和被减掉的物体都要拉伸同样的厚度，Z 起点也一样。
- 看图时发现形状不对，先改脚本再往下走。
