# 函数对象：边算边取数
写在 system/controlDict 的 functions 里。自由算例里壁面剪应力、y+、受力都靠它们；普通方案写在 overrides 的 system/controlDict 里。写成场的，结果页可以画云图、XY 曲线；写成表的，会出现在监测曲线里。
用 openfoam 工具加一个：set: {"system/controlDict": {"functions.forces1": {"type": "forces", ...}}}。求解程序名、边界名、部件名换成实际的。
```
functions
{
    forces1                                   // 受力，N
    {
        type forces; libs (forces); patches (lowerWall); rho rhoInf; rhoInf 1.2; CofR (0 0 0); writeControl timeStep; writeInterval 1;
    }                                         // 可压缩求解器：去掉 rhoInf，写 rho rho;
    coeffs1                                   // 阻力、升力系数
    {
        type forceCoeffs; libs (forces); patches (lowerWall); rho rhoInf; rhoInf 1.2; magUInf 10; lRef 0.1; Aref 0.01; liftDir (0 1 0); dragDir (1 0 0); pitchAxis (0 0 1); CofR (0 0 0); writeControl timeStep; writeInterval 1;
    }
    yPlus1 { type yPlus; libs (fieldFunctionObjects); writeControl writeTime; }                    // 壁面 y+
    shear1 { type wallShearStress; libs (fieldFunctionObjects); writeControl writeTime; }          // 壁面剪应力，不可压时是除以密度的
    probes1                                   // 几个点上的值，坐标是米
    {
        type probes; libs (sampling); fields (p U); probeLocations ((0.1 0 0) (0.2 0 0)); writeControl timeStep; writeInterval 1;
    }
    flow1                                     // 一个边界上的流量；平均压力写 operation areaAverage; fields (p);
    {
        type surfaceFieldValue; libs (fieldFunctionObjects); regionType patch; name outlet; operation sum; fields (phi); writeFields no; log no; writeControl timeStep; writeInterval 1;
    }
    vol1                                      // 整个区域的平均、最大：operation volAverage、max、min、volIntegrate
    {
        type volFieldValue; libs (fieldFunctionObjects); regionType all; operation volAverage; fields (U); writeFields no; log no; writeControl timeStep; writeInterval 1;
    }
    average1                                  // 时间平均和脉动：得到 UMean、UPrime2Mean，timeStart 之后开始
    {
        type fieldAverage; libs (fieldFunctionObjects); timeStart 0; writeControl writeTime;
        fields ( U { mean on; prime2Mean on; base time; } p { mean on; prime2Mean on; base time; } );
    }
    minmax1 { type fieldMinMax; libs (fieldFunctionObjects); fields (U p); writeControl timeStep; writeInterval 1; }
    turb1 { type turbulenceFields; libs (fieldFunctionObjects); fields (R k epsilon omega nut nuEff L I); writeControl writeTime; }  // 湍流量
}
```
有温度的可压缩求解器还可以用：
```
    heat1 { type wallHeatFlux; libs (fieldFunctionObjects); writeControl writeTime; }              // 壁面热流，W/m²
    htc1 { type heatTransferCoeff; libs (fieldFunctionObjects); field T; patches (walls); htcModel fixedReferenceTemperature; TRef 300; writeControl writeTime; }
    Mach1 { type MachNo; libs (fieldFunctionObjects); writeControl writeTime; }
```
- 速度、压力、涡量、Q 准则、流函数、库朗数这些平台自己会算，不用加函数对象。
- 稳态求解器的 writeControl 用 timeStep；writeTime 表示和场一起存。
- 部件（多区域）里的写 region 部件名;。
- 一条线上的分布算完再取（python 里 r.line、r.xy），一般不用写 sets。
