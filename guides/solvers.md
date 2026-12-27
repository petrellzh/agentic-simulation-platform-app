# 求解程序清单
随软件带的全部 OpenFOAM v2512 求解程序。用 tutorial 工具搜程序名就能找到它的官方算例；标 ※ 的没有官方算例，从括号里相近的程序的算例改。
**不可压流动**（p 是压力除以密度，m²/s²）
- simpleFoam 稳态；pimpleFoam 瞬态，可用大时间步和动网格；pisoFoam 瞬态；icoFoam 瞬态层流；nonNewtonianIcoFoam 非牛顿层流；potentialFoam 势流，常用来给初场
- porousSimpleFoam 多孔介质；SRFSimpleFoam、SRFPimpleFoam 整个区域一起旋转（稳态、瞬态）；boundaryFoam 一维充分发展湍流，给入口剖面；shallowWaterFoam 浅水方程；dnsFoam 各向同性湍流直接模拟
- overSimpleFoam、overPimpleDyMFoam、overPotentialFoam 重叠网格；adjointOptimisationFoam 伴随灵敏度、形状和拓扑优化；adjointShapeOptimizationFoam 管道阻塞优化

**可压缩流动**
- rhoCentralFoam 密度基，激波、超音速、高超音速；rhoSimpleFoam 稳态亚、跨音速；rhoPimpleFoam 瞬态；sonicFoam、sonicDyMFoam 瞬态跨、超音速（后者动网格）；sonicLiquidFoam 可压缩液体、压力波
- rhoPorousSimpleFoam 多孔介质；rhoPimpleAdiabaticFoam 低马赫数气动声学；acousticFoam 声压波动方程；overRhoSimpleFoam、overRhoPimpleDyMFoam 重叠网格

**传热**
- buoyantBoussinesqSimpleFoam、buoyantBoussinesqPimpleFoam 小温差自然对流（稳态、瞬态）；buoyantSimpleFoam、buoyantPimpleFoam 变密度、可加辐射；overBuoyantPimpleDyMFoam 重叠网格
- chtMultiRegionSimpleFoam、chtMultiRegionFoam 流体和固体一起算；chtMultiRegionTwoPhaseEulerFoam 固体加两相沸腾；solidFoam 固体导热；laplacianFoam、overLaplacianDyMFoam 扩散方程；scalarTransportFoam 给定流场里的标量输运；thermoFoam ※ 固定流场算温度（buoyantSimpleFoam）

**有清楚界面的多相流**（VOF）
- interFoam 两种不相溶流体：溃坝、波浪、晃动、液滴，可动网格、自适应加密；interIsoFoam 界面更锐利；interMixingFoam 三种流体、其中两种互溶；multiphaseInterFoam 多种流体
- compressibleInterFoam、compressibleInterDyMFoam、compressibleInterIsoFoam 可压缩、有温度；compressibleMultiphaseInterFoam 多种；compressibleInterFilmFoam ※ 加壁面液膜（compressibleInterFoam）
- interPhaseChangeFoam、interPhaseChangeDyMFoam 空化（螺旋桨、水翼）；cavitatingFoam 均匀平衡空化；cavitatingDyMFoam ※（cavitatingFoam）；interCondensatingEvaporatingFoam 蒸发冷凝；icoReactingMultiphaseInterFoam 熔化凝固、蒸发、激光加热
- overInterDyMFoam、overInterPhaseChangeDyMFoam、overCompressibleInterDyMFoam 重叠网格（浮体、船）；potentialFreeSurfaceFoam、potentialFreeSurfaceDyMFoam 单相近似自由面
- twoLiquidMixingFoam 两种互溶液体；driftFluxFoam 漂移流，沉淀池、泥浆

**弥散多相流**（欧拉—欧拉）
- twoPhaseEulerFoam 气泡塔、流化床；reactingTwoPhaseEulerFoam 加传质、反应、壁面沸腾、气泡尺寸分布；multiphaseEulerFoam、reactingMultiphaseEulerFoam 多相

**颗粒和喷雾**（拉格朗日）
- icoUncoupledKinematicParcelFoam、icoUncoupledKinematicParcelDyMFoam 颗粒不影响流场；uncoupledKinematicParcelDyMFoam；uncoupledKinematicParcelFoam ※（icoUncoupledKinematicParcelFoam）
- DPMFoam 稠密颗粒，直接算碰撞；DPMDyMFoam ※（DPMFoam）；MPPICFoam、MPPICDyMFoam 稠密颗粒，用颗粒团，旋风分离器、流化床；MPPICInterFoam 自由面加颗粒
- kinematicParcelFoam 颗粒加壁面液膜；reactingParcelFoam 蒸发、反应、干燥、液膜；simpleReactingParcelFoam 稳态；reactingHeterogenousParcelFoam 颗粒表面反应
- sprayFoam 喷雾燃烧；sprayDyMFoam、engineFoam、simpleSprayFoam ※（sprayFoam）；coalChemistryFoam 煤粉；simpleCoalParcelFoam ※（simpleReactingParcelFoam）

**燃烧和化学反应**
- reactingFoam 详细化学反应；rhoReactingFoam 密度基热物性；rhoReactingBuoyantFoam ※（rhoReactingFoam）；chemFoam 单个单元，只算化学；fireFoam 火灾、扩散火焰、热解
- XiFoam、XiDyMFoam、XiEngineFoam 预混燃烧（后两个是动网格、发动机）；PDRFoam 有障碍物的爆炸；coldEngineFoam 发动机冷流

**液膜和曲面上的输运**：liquidFilmFoam 液膜；surfactantFoam、sphereSurfactantFoam 表面活性剂
**电磁**：electrostaticFoam 静电；magneticFoam ※ 永磁体（electrostaticFoam）；mhdFoam 磁流体（哈特曼流动就用它的 hartmann 算例）
**固体**：solidDisplacementFoam 线弹性、热应力；solidEquilibriumDisplacementFoam 稳态。复杂零件用平台自己的结构分析更好
**稀薄气体和分子**：dsmcFoam（先运行 dsmcInitialise）；mdFoam、mdEquilibrationFoam（先运行 mdInitialise）
**其他**：financialFoam 期权定价方程
**群体平衡和颗粒动理学**（OpenQBMM，Windows 版没有，都是 ※）：pbeFoam、mixingFoam 单个单元；pbeTransportFoam、compressiblePbeTransportFoam、mixingTransportFoam 固定流场；buoyantPbePimpleFoam；polydisperseBubbleFoam；vdfTransportFoam、oneWayCoupledVdfTransportFoam、diluteVdfTransportFoam；denseAGFoam；explicitRhoFoam 显式密度基
