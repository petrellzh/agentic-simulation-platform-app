# 自由算例：用 openfoam 工具写任意 OpenFOAM 算例
setup 只包括常见的流动、传热、结构和流固耦合。下面这些用自由算例：有自由液面或气泡的多相流、空化、沸腾、燃烧和化学反应、颗粒和喷雾、激波和高超音速、重叠网格和刚体运动、多孔介质的特殊模型、电磁、声学、形状优化、稀薄气体，以及 setup 没有提供的边界条件和模型。能用 setup 解决的就用 setup，它会自动定网格、检查单位、算出力和热量。
## 步骤
1. 选求解程序：read_guide 的 solvers 有全部清单。
2. 找起点：tutorial 搜求解程序名加上问题的特点，用 path 看一眼步骤和主要文件。选物理相同、几何最接近的，不要只看名字。官方算例算的就是这个问题时，直接用它、只改尺寸和参数，不要另搭一套模型去代替。
3. openfoam 的 start 从它开始。返回主要文件的内容，不用再逐个去读。
4. 改成用户的问题：几何和网格（blockMeshDict 等）、物性、边界、初始场、结束时间、存结果的间隔。一次调用里把要改的都改完。
5. mesh 划网格，看范围和边界名字对不对。solve 求解，看提醒。然后 results、look、python。
6. 先用原来的粗网格算通，再加密出正式结果。
## 改文件
- set 改单个条目最省事：{"system/controlDict": {"endTime": 2, "writeInterval": 0.1}}；有子字典就用点分层："boundaryField.inlet.value": "uniform (1 0 0)"；整个换掉就把值写成对象。名字里有括号的照写："divSchemes.div(phi,U)"。
- edits 替换一段文字，适合 blockMeshDict 里的顶点和分块。files 写整个文件；写成 "tutorial:路径" 就取官方算例里的那个文件；写成 "输入:文件名" 就取用户导入的文件（如把 STL 放到 constant/triSurface/part.stl）。
- 有 0.orig 就改 0.orig 里的场，restore0 这一步会把它复制成 0。改了初始场、物性、求解设置以后直接 solve 就行，它每次都重新取这些文件，不用重划网格，也不用为此改 steps。
- blockMeshDict 的坐标要乘 scale 才是米；其他文件全用国际单位。
- 改了边界名字，每个场文件的 boundaryField 都要跟着改。边界多的时候可以用正则，如 ".*Wall"。
- 不可压求解器的 p 是压力除以密度（m²/s²），粘度写运动粘度 nu；可压缩的 p 是 Pa，T 是 K。
## 步骤写法
- steps 是依次运行的程序，如 ["restore0", "blockMesh", "topoSet", "setFields", "interFoam"]。不写 decomposePar、mpirun、reconstructPar，平台自动并行。要写从头到尾的全部步骤：mesh 运行到最后一个划网格的程序为止，solve 接着运行后面的，不用为了求解去改 steps。
- 平台自己做的几步：restore0、cp、mv、rm、mkdir。在子文件夹里运行写 "子文件夹: 程序"。
- 没有编译器：coded 开头的类型、#codeStream、#calc 都不能用。算数用 #eval{ ... }；随空间、时间变化的边界用 exprFixedValue、uniformFixedValue（table、sine、csvFile）、codeless 的函数；初始场用 setFields 或 setExprFields。官方算例里用了这些的，取过来时已经换好了。
## 自己的几何
- 形状简单就直接写 blockMeshDict（二维的前后面用 empty，轴对称用 wedge）。
- 形状复杂：先照常用 geometry 建流体域、setup 写一个最简单的流场设置、mesh 划好网格，再用 openfoam 的 start="current"。网格和边界名字沿用，文件里已经有 0、constant、system，接着换求解程序：把新程序需要的场和字典用 "tutorial:路径" 取来再改边界名字，steps 只写求解那几步。
- 用户给了 STL：放进 constant/triSurface，照 snappyHexMesh 的算例写 snappyHexMeshDict，注意 STL 的单位。
## 算不下去时
- 先看 计算/log.求解程序名 的末尾。库朗数变得很大：减小 deltaT 或 maxCo；刚开始就发散：检查初始场和入口的单位、量级；中途发散：对流格式换成 upwind 或 limitedLinear，网格质量差的加 nNonOrthogonalCorrectors。
- 报缺少某个条目：照报错写的名字补，用 tutorial 搜它的写法。
- 时间步很小、算得很慢：先缩短 endTime 看趋势，估计总时间再决定；用 time_limit 限时。
## 取结果
- 速度、压力和求解器存下来的场，look 和 python 都能直接用，场名和文件里的一样（alpha.water、U.air、T、CH4 …）；涡量、流函数、Q 准则、马赫数等平台会补算。单位就是文件里的。
- 受力、壁面剪应力、y+、热流、监测点、流量、时间平均要在求解前加函数对象，写法见 read_guide 的 functions。
- 颗粒会画成点。
