# 网格
- 平时只写 mesh: {quality: medium}。coarse 用来先跑通，fine 用来定稿。尺寸会按几何曲率、缝隙、边界层自动调整。
- 物体表面、窄缝、尾流、边界层都会自动加密，先用默认的，看过结果再决定要不要手动加密。
- 局部加密：mesh: {refine: [{faces: [fillet], size: 0.5}, {box: [[0,-20,-20],[100,20,20]], size: 2}]}，size 用几何单位。尾流、射流、激波区用 box。
- 边界层：layers: {y_plus: 1}（解析到壁面）、{y_plus: 40}（壁面函数）、{n: 8, first: 0.02, ratio: 1.2}，或 layers: false。
- 单元数：二维 1～10 万，三维 20～300 万。普通电脑每 100 万单元大约需要 2 GB 内存；三维稳态 100 万单元大约几十分钟。
- 质量：非正交角 < 65° 很好，65～75 可用，> 80 会不稳定；边界层完成度低于 70% 时壁面摩擦和换热不可靠，应加密表面网格。
- 网格无关性：正式结论前用 study(kind="mesh") 跑三套网格，看关键量变化；三套之间变化小于 2%～3% 才能说和网格无关。

## 三维流体的划分方法：mesh: {mesher: 名字}，单个部件用 mesh: {bodies: {air: {mesher: 名字}}}
| 名字 | 单元 | 程序 | 什么时候用 |
|---|---|---|---|
| 不写（snappy） | 六面体为主 | snappyHexMesh | 默认，什么形状都能划，表面有小缝也行。划不成时会自动换 cartesian |
| sweep | 扫掠六面体 | Gmsh | 等截面的直管、槽道、平板、翅片。单元最少、最准，优先考虑；mesh.divisions: {sweep: 60} 定轴向份数，mesh.sweep: x 定方向 |
| cartesian | 六面体 | cfMesh | 边界层长得完整、划得快；表面必须封闭 |
| poly | 多面体 | cfMesh | 流向多变的复杂流道；单元比六面体多 |
| tet | 四面体＋棱柱层 | cfMesh | 尖角、窄缝多，别的方法丢特征时用；单元最多 |
| gmsh | 四面体转多面体 | Gmsh | 很窄的弯曲缝隙。没有边界层，壁面摩擦和换热偏差大，只作后备 |
同样的圆管层流（quality: coarse），压降和理论的偏差：sweep 0.4%（2.2 万单元）、snappy 0.3%（5.5 万）、cartesian 0.3%（6.7 万）、tet 0.2%（20 万）、poly 3%（15 万）、gmsh 6%（2.8 万）。
- 二维和轴对称用 Gmsh 的四边形网格，四条边的截面自动划成规则网格；mesh.quads: false 改成三角形。
- 受力分析的固体用 Gmsh 二阶四面体；STL 固体用 TetWild 二阶四面体。
- 坏的 STL（破洞、自相交、零件互相穿插）：几何脚本里写 load("a.stl", repair=True)，先包成一个封闭表面再划。
- 官方算例里的其他网格程序（blockMesh、extrudeMesh、foamyHexMesh、refineMesh、mirrorMesh、mergeMeshes 等）用 openfoam 工具写自由算例来用。
- 失败时：先看错误里说的位置；常见是缝隙太窄、尖锐夹角、固体之间有微小缝隙。可以减小 size、去掉小特征、关掉那一处的边界层，或者换 cartesian、tet。
