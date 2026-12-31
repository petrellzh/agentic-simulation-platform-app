# 求解设置：求解器、湍流模型、数值格式、算法
都写在 setup 里，不写就用默认值，多数问题用默认值就好。用户指定了某种格式或模型，照他说的设；换设置前后的结果要对比说明差别。界面的“设置”页也能直接选。
```yaml
turbulence: {model: kOmegaSST, wall: auto, coeffs: {betaStar: 0.09}}
numerics:
  solver: pressure            # pressure 压力基（默认）；density 密度基，激波、超音速、高超音速用
  convection: linearUpwind    # 动量方程的对流格式
  turbulence_convection: upwind
  energy_convection: limitedLinear
  gradient: leastSquares      # 梯度
  limiter: cell               # 梯度限制器，limiter_coeff: 0～1（1 限制最多）
  normal: corrected           # 非正交修正
  time_scheme: backward       # 只用于瞬态
  algorithm: simplec          # simple、simplec（稳态），piso、pimple（瞬态）
  relax: {p: 0.3, U: 0.7, turbulence: 0.5, energy: 0.7}
  outer: 20                   # 瞬态每步的外迭代次数；correctors 是压力修正次数，non_orthogonal 是非正交修正次数
run: {iterations: 2000, tolerance: 1.0e-6}     # 稳态的最大步数和残差标准
time: {end: 1, dt: 0.001}     # 或者 co: 0.8，按库朗数自动定时间步
```
## 怎么选
- 从雷诺平均到大涡：稳态、只要平均量用 RAS；分离区的大尺度非定常用 SAS 或 DES 类；要湍流脉动、噪声用 LES；很低的雷诺数、简单几何才能用 DNS。DES、LES、DNS 都要三维、瞬态、细网格，先估算时间再决定。
- 雷诺应力模型用在强旋流（旋风分离器）、弯管二次流；难收敛，先用 realizableKE 算好看趋势。
- 壁面：y+ 30 以上用壁面函数，y+ 约 1 解析到壁面；auto 会按网格自己选。
- 网格里有非正交角 70° 以上的单元时，压力松弛自动用 0.3；用户自己写了 relax.p 就照他的，残差或进口压力一直晃时先把它改回 0.3。
- 发散时按这个顺序放松：turbulence_convection 和 convection 改 upwind；limiter: cell；减小 relax；瞬态减小时间步。算稳以后再换回二阶。
- 最后的结果用二阶（linearUpwind 或 limitedLinear）；大涡和直接模拟用中心差分类（LUST、linear、filteredLinear2），迎风的耗散会把小涡抹掉。
- 四面体、多面体网格：gradient: leastSquares 更准。固体导热已经默认用它。
- 用户说的“向后差分”在空间上是 upwind，在时间上是 Euler（一阶）或 backward（二阶）；“向前差分”是 downwind，不稳定，只能作对比；“中心差分”是 linear，在时间上是 CrankNicolson。
## 密度基（激波、超音速）
- numerics: {solver: density}，只算气体，自动按可压缩算。入口写 velocity 或 mach，加 pressure（静压，表压）和 temperature（静温）；亚音速入口写 total_pressure 加总温。远场 freestream 也能写 mach。
- 超音速出口不写 pressure；亚音速出口写 pressure，用的是不反射的出口。
- 高空低压：reference: {pressure: 静压, temperature: 静温}，边界的 pressure 写 0。
- 稳态用当地时间步推进，默认最多 8000 步；要看激波运动就用瞬态。convection 是重构限制器（vanLeer 默认，Minmod 最稳，SuperBee 最锐）；flux: Tadmor 更稳。发散时用 convection: upwind 起步，或者 co: 0.1。
- 激波处要加密网格。算完和斜激波、正激波关系式核对。
