# 网格
- 平时只写 mesh: {quality: medium}。coarse 用来先跑通，fine 用来定稿。尺寸会按几何曲率、缝隙、边界层自动调整。
- 物体表面、窄缝、尾流、边界层都会自动加密，先用默认的，看过结果再决定要不要手动加密。
- 局部加密：mesh: {refine: [{faces: [fillet], size: 0.5}, {box: [[0,-20,-20],[100,20,20]], size: 2}]}，size 用几何单位。尾流、射流、激波区用 box。
- 边界层：layers: {y_plus: 1}（解析到壁面）、{y_plus: 40}（壁面函数）、{n: 8, first: 0.02, ratio: 1.2}，或 layers: false。
- 单元数：二维 1～10 万，三维 20～300 万。普通电脑每 100 万单元大约需要 2 GB 内存；三维稳态 100 万单元大约几十分钟。
- 划完平台会把网格的体积、每个边界的面积和几何对一遍。提示“比几何小”说明网格太粗：薄片丢了，或者小的面没有划准，把那些面加密（mesh.refine）或者换一种方法再划。
- 质量：非正交角 < 65° 很好，65～75 可用，> 80 精度偏低（70 以上求解时会自动把压力松弛调小，算得稳）；边界层完成度低于 70% 时壁面摩擦和换热不可靠，应加密表面网格。
- 网格无关性：正式结论前用 study(kind="mesh") 跑三套网格，看关键量变化；三套之间变化小于 2%～3% 才能说和网格无关。

## 用什么划，由用户选
- 用户选了“每一步都等我确认”时，划网格之前平台会弹出窗口，列出工具（开源工具、用户电脑里装的 ICEM CFD、TurboGrid、NUMECA AutoGrid5）和网格类型（结构化、非结构化），由用户选。你用 mesh 工具的 tool、kind、why 推荐，不要在 setup 里写 mesher、kind，写了也不会采用。用户在对话里说了要用什么，就把它放进 tool、kind，让窗口默认选中它。
- 用户选了“大计算先问我”或“全自动”时，由你用 tool、kind 决定；不写就用默认的 snappy。
- 结构化网格（kind: structured）：平台自动把形状切成规整的块。能切的是一层层叠起来的形状（通道、台阶、圆柱绕流、管束、散热器、拉伸的翼型）和沿一条路径延伸的管道（直管、弯管、变径管、喷管、方转圆、套管）；三通、球面、复杂零件切不了，会说明原因，这时推荐非结构化。
- 形状规则、要准确算壁面摩擦和换热、要省单元时推荐结构化；形状复杂、要局部加密很多处时推荐非结构化。
- ICEM CFD（tool: icem）：电脑里装了才有。structured 用它的 Hexa 分块，分块由平台自动做；unstructured 用它的 Tetra 四面体加 Prism 棱柱层。平台写好脚本在后台启动它，划完自动转成 OpenFOAM 网格。二维只接了结构化的。
- TurboGrid（tool: turbogrid）、NUMECA AutoGrid5（tool: numeca）：电脑里装了才有，只划叶轮机械的叶片通道，都是结构化六面体，叶片周围是 O 型网格，叶尖间隙也一起划。几何要用 blade_row(...) 建，或者导入 .geomTurbo、BladeGen 的 .inf；用 STEP、STL 画的叶片它们用不了，改用别的工具。一次划一排叶片的一个通道，暂时不带分流叶片。TurboGrid 要 2023 R2 或更新的版本。
- 这几个软件划的时候，界面上会播放它自己的窗口，每做完一步画出那一步的网格；不用替用户描述它在做什么。

## 三维流体的划分方法
| 名字 | 单元 | 程序 | 什么时候用 |
|---|---|---|---|
| blocks | 结构化六面体 | blockMesh | 形状切得成规整的块时优先：单元最少、最准，边界层完整；mesh.divisions: {sweep: 60} 不起作用，粗细用 quality 或 size |
| icem | 结构化六面体，或四面体＋棱柱层 | ICEM CFD | 用户要用电脑里的 ICEM CFD 时 |
| turbogrid、numeca | 叶片通道的结构化六面体 | TurboGrid、AutoGrid5 | 几何是 blade_row 建的叶片通道，电脑里又装了它们时优先 |
| 不写（snappy） | 六面体为主 | snappyHexMesh | 默认，什么形状都能划，表面有小缝也行。划不成时会自动换 cartesian |
| sweep | 扫掠六面体 | Gmsh | 等截面的直管、槽道、平板、翅片。单元最少、最准，优先考虑；mesh.divisions: {sweep: 60} 定轴向份数，mesh.sweep: x 定方向 |
| cartesian | 六面体 | cfMesh | 边界层长得完整、划得快；表面必须封闭 |
| poly | 多面体 | cfMesh | 流向多变的复杂流道；单元比六面体多 |
| tet | 四面体＋棱柱层 | cfMesh | 尖角、窄缝多，别的方法丢特征时用；单元最多 |
| gmsh | 四面体转多面体 | Gmsh | 很窄的弯曲缝隙。没有边界层，壁面摩擦和换热偏差大，只作后备 |
同样的圆管层流（quality: coarse），压降和理论的偏差：sweep 0.4%（2.2 万单元）、snappy 0.3%（5.5 万）、cartesian 0.3%（6.7 万）、tet 0.2%（20 万）、poly 3%（15 万）、gmsh 6%（2.8 万）。blocks 和 ICEM CFD 的两种网格在同类算例里都在 1% 以内。
- 二维和轴对称默认用 Gmsh 的四边形网格，四条边的截面自动划成规则网格；mesh.quads: false 改成三角形；选结构化时用 blockMesh 或 ICEM CFD 分块划。
- 受力分析的固体用 Gmsh 二阶四面体；STL 固体用 TetWild 二阶四面体。
- 坏的 STL（破洞、自相交、零件互相穿插）：几何脚本里写 load("a.stl", repair=True)，先包成一个封闭表面再划。
- 官方算例里的其他网格程序（blockMesh、extrudeMesh、foamyHexMesh、refineMesh、mirrorMesh、mergeMeshes 等）用 openfoam 工具写自由算例来用。
- 失败时：先看错误里说的位置；常见是缝隙太窄、尖锐夹角、固体之间有微小缝隙。可以减小 size、去掉小特征、关掉那一处的边界层，或者换 cartesian、tet。
