# 仿真设置（setup 工具的 settings）
长度类的几何量（probes、center、box、mesh.size、radius）用几何脚本的单位；其余全部是国际单位，也可以写带单位的字符串："25 C"、"3 bar"、"12 L/min"、"5 m/s"、"200 MPa"。温度的数字是开尔文。压力是表压。

## 总表
| 键 | 内容 |
|---|---|
| title | 标题 |
| physics | flow 流场、heat 传热（含共轭传热、自然对流、纯导热）、structure 结构、fsi 流固耦合 |
| time | 不写 = 稳态。瞬态：{end: 结束秒数, dt: 时间步（不写自动）, co: 目标库朗数 0.8, save: 保存帧数 40, average_from: 从几秒开始统计} |
| bodies | {部件名: {material: 材料名, heat: 总发热 W, heat_density: W/m³, porous: {d: 1/m², f: 1/m} 或 {permeability: m²}, emissivity: 发射率, temperature: 固定温度}} |
| materials | 自定义材料。流体：rho、mu 或 nu、cp、k、beta、phase(gas/liquid)、viscosity；固体：rho、cp、k、E、nu、alpha、yield、plastic。可以写 base: 库里的材料名，再改几项 |
| boundaries | {面名: {type: ..., ...}}，见下 |
| gravity | true（三维 −Z，二维 −Y）或向量。自然对流必须写 |
| reference | {temperature K, pressure Pa, velocity m/s, length m}，一般自动。长度用米，不是几何单位 |
| turbulence | 不写 = 按雷诺数自动选层流或 kOmegaSST。可以选 34 种：雷诺平均（kEpsilon、realizableKE、kOmegaSST、SpalartAllmaras、转捩、雷诺应力 LRR/SSG …）、SAS、分离涡（DES/DDES/IDDES）、大涡（WALE、Smagorinsky、dynamicKEqn …）、DNS。后三类要瞬态。清单和选法读专题 methods |
| compressible | true：可压缩（马赫数 > 0.3、大压比、喷管） |
| radiation | true：考虑辐射。各面 emissivity 默认 0.9 左右 |
| rotating | [{axis, center, rpm, radius, from, to, walls: [跟着转的面]}]：稳态用旋转坐标系。from、to 是沿轴的范围；不写 radius 就是整个流体一起转（叶片通道用）。rpm 的正负按右手螺旋，转向和叶片对不上时会提醒 |
| sources | [{box: [[x,y,z],[x,y,z]] 或 cylinder 或 body, heat: W, momentum: [N/m³], porous}] |
| mesh | {quality: coarse/medium/fine, size: 全局尺寸, bodies: {部件: {size, quality}}, refine: [{faces: [面], size}, {box: [[..],[..]], size}], layers: {n, first, ratio, y_plus, faces} 或 false}。用哪个工具、划哪种网格（mesher、kind）不在这里写，见网格说明 |
| run | {iterations: 最大迭代数, tolerance: 残差, cores, time_limit: 秒} |
| numerics | 求解器（压力基/密度基）、对流、梯度、时间格式、算法、松弛系数，一般不用写；要改先读专题 methods |
| monitor | {forces: [{name, faces: [面], drag: [1,0,0], lift: [0,1,0], velocity, area: m², length: m}], probes: {名字: [x,y,z]}} |
| structure | {analysis: static/modal/buckling/transient/harmonic, modes: 10, nonlinear: true（大变形）, plane: strain/stress, temperature 均匀温度, reference_temperature, thermal_from: 方案名, frequency: [f0, f1], damping: 0.02} |
| fsi | {mode: two-way/one-way} |
| overrides | {"system/fvSolution": {...}, "constant/...": {...}, "0/U": {...}} 直接改求解器文件，会合并进去 |

## 边界类型
流体：
- inlet：velocity（垂直进入的速度大小 m/s，或向量）、mach（气体）、flow（m³/s）、mass_flow（kg/s）、total_pressure（Pa）选一个；可加 profile: developed（充分发展）、temperature、turbulence: {intensity: 0.05, length: 米}
- outlet：默认表压 0。可写 pressure、average: true（只固定平均压力，适合有旋涡穿出）、flow / mass_flow（抽吸）
- freestream：外流远场，velocity 写向量 [30, 0, 0]。三维外流的入口、出口、侧面可以用同一个名字统一设成它；二维有升力时上下边界用 symmetry，不用它
- opening：敞开的大气边界（自然对流的开口），可进可出
- wall：默认静止无滑移、绝热。可加 velocity（移动壁面向量）、rotate: {axis, center, rpm}、slip: true、roughness（米）
- symmetry、periodic: {pair: 对面的名字}。只取一圈里的一份（一个叶片通道、一个扇形）时，flow、mass_flow、力、扭矩、功率都是这一份的：流量要先除以份数再写，结果要乘以份数才是整圈的（结果摘要里的轴扭矩、轴功率已经是整圈的）
热（流体壁面和固体外表面都能用，四选一）：temperature、heat_flux（W/m²，进入为正）、heat（该面总功率 W）、convection: {h: W/m²K, temperature: "25 C"}；另可加 emissivity
部件接触面自动耦合，只能加 contact_resistance（m²K/W）
结构：
- fixed：全固定；只固定某方向写 {type: fixed, x: true}
- displacement：{x: 数值}（几何单位）；pressure：{value: Pa}，压向表面为正；force：{value: [Fx,Fy,Fz]}，整个面的合力 N；traction：{value: [..] Pa}；spring：{stiffness: N/m³}；symmetry；free
没写的面：流体按绝热无滑移壁面，固体按绝热或自由。
随时间变化：把数值换成 {table: [[t0, v0], [t1, v1]]} 或 {sine: {mean, amplitude, frequency}}。

## 材料库
气体：air nitrogen oxygen co2 hydrogen helium methane argon steam
液体：water seawater glycol50 glycerin oil transformer_oil pao fc72 novec7100 blood mercury gasoline
固体：aluminium aluminium_1060 copper brass steel steel_q345 steel_45 stainless stainless_316 cast_iron titanium inconel718 magnesium tungsten silver silicon sic alumina aln glass concrete brick wood pmma abs pc peek rubber fr4 grease epoxy carbon_fiber graphite
流体物性按 reference.temperature 自动计算。

## 例子
内流压降
```yaml
physics: flow
bodies: {water: {material: water}}
boundaries:
  inlet: {type: inlet, velocity: 2}
  outlet: {type: outlet}
  wall: {type: wall}
```
外流阻力（二维圆柱）
```yaml
physics: flow
bodies: {air: {material: air}}
boundaries:
  inlet: {type: inlet, velocity: 15}
  outlet: {type: outlet}
  far: {type: symmetry}
  cylinder: {type: wall}
monitor: {forces: [{name: cyl, faces: [cylinder], drag: [1,0,0], lift: [0,1,0], velocity: 15, length: 0.1, area: 0.1}]}
```
二维的力是每米厚度，area 写 弦长或直径 × 1 米。
散热器（共轭传热）
```yaml
physics: heat
bodies:
  air: {material: air}
  heatsink: {material: aluminium}
  chip: {material: silicon, heat: 40}
boundaries:
  inlet: {type: inlet, velocity: 3, temperature: "25 C"}
  outlet: {type: outlet}
```
封闭腔自然对流
```yaml
physics: heat
gravity: true
bodies: {air: {material: air}}
boundaries:
  hot: {type: wall, temperature: "60 C"}
  cold: {type: wall, temperature: "20 C"}
```
支架静力
```yaml
physics: structure
bodies: {bracket: {material: steel}}
boundaries:
  bolt: {type: fixed}
  load: {type: force, value: [0, 0, -500]}
```
