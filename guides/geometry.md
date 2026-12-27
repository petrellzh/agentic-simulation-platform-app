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
