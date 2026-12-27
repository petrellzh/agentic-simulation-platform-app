# 直接改求解器文件
平台按设置自动写 OpenFOAM / CalculiX 的文件。要用平台没有直接提供的功能时，用 overrides 改，内容会合并进自动生成的文件：
```yaml
overrides:
  system/fvSolution: {relaxationFactors: {equations: {U: 0.5}}}
  system/fvSchemes: {divSchemes: {"div(phi,U)": "bounded Gauss limitedLinearV 1"}}
  system/controlDict: {functions: {myQ: {type: Q, libs: [fieldFunctionObjects], writeControl: writeTime}}}
  0/U: {boundaryField: {inlet: {type: exprFixedValue, value: "uniform (0 0 0)", valueExpr: '"vector(15*(1 - sqr((pos().y() - 0.1)/0.1)), 0, 0)"'}}}
```
- 随位置、时间变化的边界用 exprFixedValue（valueExpr 里可用 pos().x()、time()、sin、sqr、pi() 等，单位是米和秒）。coded 开头的类型要编译器，这里不能用。
- 多部件传热的文件在各自的子目录，如 system/air/fvSolution、0/air/U。
- CalculiX：overrides: {ccx: "附加的输入卡片"}。
- 不确定 OpenFOAM 某个功能的写法时，用 tutorial 工具在自带的官方算例里搜索，照着官方写法改，不要凭记忆编关键字。
- 改完先看 计算/ 里生成的文件对不对（files 工具）。
