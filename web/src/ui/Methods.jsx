import { useState } from "react";
import { Plus, RotateCcw } from "lucide-react";
import { Btn, Num, Seg, Toggle } from "./bits.jsx";

const plain = (v) => v && typeof v === "object" && !Array.isArray(v);
const SAME = { p: ["p", "p_rgh", "pressure"], u: ["u", "velocity", "momentum"], turbulence: ["turbulence", "k", "omega", "epsilon", "nutilda"], energy: ["energy", "h", "e", "t", "temperature"], rho: ["rho", "density"] };

// 一个下拉框，下面写着现在这一项是什么。items：[值, 名字, 说明, 分组, 不能选]。没选时显示程序实际采用的默认值
export function Pick({ label, value, auto, items, onChange, busy, note, must, title }) {
  const now = items.find((x) => x[0] === (value || auto)), groups = items.some((x) => x[3]) ? [...new Set(items.map((x) => x[3]))] : null, opt = (x) => <option key={x[0]} value={x[0]} disabled={!!x[4]}>{x[1]}{x[4] ? `（${x[4]}）` : ""}</option>;
  return <div className="opt"><div className="row val"><span title={title}>{label}</span><span className="grow" /><select aria-label={label} disabled={busy} value={value || ""} onChange={(e) => onChange(e.target.value)}>
    {!must && <option value="">{auto ? `自动：${now && !value ? now[1] : items.find((x) => x[0] === auto)?.[1] || auto}` : "自动"}</option>}
    {value && !items.some((x) => x[0] === value) && <option value={value}>{value}</option>}
    {groups ? groups.map((g) => <optgroup key={g} label={g}>{items.filter((x) => x[3] === g).map(opt)}</optgroup>) : items.map(opt)}
  </select></div>{(note || now?.[2]) && <p className="mute sm">{note || now[2]}</p>}</div>;
}
export const Line = ({ label, unit, children, title }) => <div className="row val"><span title={title}>{label}</span><span className="grow" />{children}{unit && <i className="unit">{unit}</i>}</div>;

function Coeffs({ value, onChange, busy }) {                             // 模型系数：名字 = 数值
  const [add, setAdd] = useState(null), done = (e) => { const m = e.target.value.match(/^\s*(\w+)\s*[=:：＝\s]\s*([-+\d.eE]+)\s*$/); setAdd(null); if (m && isFinite(+m[2])) onChange({ [m[1]]: +m[2] }); };
  return <div className="opt"><div className="row val"><span>模型系数</span><span className="grow" />{add === null ? <button className="link" disabled={busy} onClick={() => setAdd("")}><Plus size={12} />改一个系数</button> : <input autoFocus className="w110" placeholder="如 Cmu = 0.09" value={add} onChange={(e) => setAdd(e.target.value)} onBlur={done} onKeyDown={(e) => { if (e.key === "Enter" && !e.nativeEvent.isComposing) e.target.blur(); if (e.key === "Escape") setAdd(null); }} />}</div>
    {Object.entries(value || {}).map(([k, v]) => <Line key={k} label={"　" + k}><Num value={v} disabled={busy} onCommit={(x) => onChange({ [k]: x })} /><button className="link mute" disabled={busy} onClick={() => onChange({ [k]: null })}>还原</button></Line>)}</div>;
}

export default function Methods({ raw, spec, app, put, busy, rest }) {
  const o = app.options, phys = raw.physics, m = spec?.methods || {}, tr = !!spec?.transient, heat = phys === "heat", dens = m.solver === "density", [end, setEnd] = useState(false);
  const T = plain(raw.turbulence) ? raw.turbulence : raw.turbulence ? { model: raw.turbulence } : {}, N = raw.numerics || {}, R = raw.run || {}, D = plain(raw.time) ? raw.time : {}, relax = plain(N.relax) ? N.relax : N.relax != null ? { u: N.relax } : {};
  const tput = (k, v) => put(["turbulence"], { ...(plain(raw.turbulence) ? {} : T), [k]: v === "" ? null : v }), nput = (k, v) => put(["numerics", k], v === "" ? null : v), own = (k) => (N[k] != null && N[k] !== "auto" ? m[k] || N[k] : "");
  const model = spec?.turbulence_model || "", mine = T.model && T.model !== "auto" ? (o.models.some((x) => x[0] === T.model) ? T.model : model) : "", les = ["分离涡（DES）", "大涡（LES）"].includes(o.models.find((x) => x[0] === model)?.[2]), none = ["laminar", "DNS", ""].includes(model);
  const models = o.models.map(([k, l, g, a, y]) => [k, l, [a, y].filter(Boolean).join("；"), g]), key = (q) => Object.keys(relax).find((k) => SAME[q].includes(k.toLowerCase())), step = (q, l) => m.relax?.[q] != null && <Line key={q} label={"　" + l}><Num value={key(q) ? relax[key(q)] : null} placeholder={String(+m.relax[q].toPrecision(3))} disabled={busy} onCommit={(x) => put(["numerics", "relax"], { ...(plain(N.relax) ? {} : relax), [key(q) || q]: x })} /></Line>;
  const seen = { time: ["mode", "end", "dt", "co", "save", "average_from"], turbulence: ["model", "wall", "delta", "prandtl", "coeffs"], run: ["iterations", "tolerance", "cores"], numerics: ["solver", "flux", "convection", "turbulence_convection", "energy_convection", "gradient", "limiter", "limiter_coeff", "normal", "time_scheme", "ddt", "algorithm", "relax", "outer", "correctors", "non_orthogonal"] };
  const more = (k) => plain(raw[k]) && Object.entries(raw[k]).filter(([q]) => !seen[k].includes(q)).map(([q, v]) => rest(q, v, [k, q])), touched = Object.keys(N).length > 0;
  return <>
    <section className="sect"><h3>物理模型</h3><div className="rows">
      <Line label="计算类型"><Seg small value={tr || end} items={[[false, "稳态"], [true, "瞬态"]]} onChange={(v) => { if (busy) return; if (v && !tr) setEnd(true); else { setEnd(false); if (!v && tr) put(["time"], "steady"); } }} /></Line>
      {end && !tr && <Line label="　算多长时间" unit="s"><Num value={null} placeholder="填好回车" disabled={busy} onCommit={(v) => { setEnd(false); if (v > 0) put(["time"], { end: v }); }} /></Line>}
      {phys === "flow" && <Line label="按可压缩计算"><Toggle on={raw.compressible || dens} disabled={busy || dens} onChange={(v) => put(["compressible"], v)} /></Line>}
      {spec?.reference && <><Line label="工作压力" unit="Pa" title="结果里的压力都是相对它的"><Num value={raw.reference?.pressure != null ? spec.reference.pressure : null} placeholder={String(spec.reference.pressure)} disabled={busy} onCommit={(v) => put(["reference", "pressure"], v)} /></Line>
        <Line label="参考温度" unit="℃" title="流体的密度、黏度按这个温度取"><Num value={raw.reference?.temperature != null ? +(spec.reference.temperature - 273.15).toFixed(4) : null} placeholder={`自动 ${+(spec.reference.temperature - 273.15).toFixed(2)}`} disabled={busy} onCommit={(v) => put(["reference", "temperature"], `${v} C`)} /></Line></>}
      {(heat || raw.gravity != null) && !Array.isArray(raw.gravity) && <Line label="考虑重力"><Toggle on={!!raw.gravity} disabled={busy} onChange={(v) => put(["gravity"], v)} /></Line>}
      {heat && !plain(raw.radiation) && <Line label="辐射换热"><select disabled={busy} value={raw.radiation === true ? "fvDOM" : raw.radiation || ""} onChange={(e) => put(["radiation"], e.target.value || false)}><option value="">不考虑</option><option value="fvDOM">离散坐标法（DO）</option><option value="P1">P1</option></select></Line>}
      <Pick label="湍流模型" value={mine} auto={model} items={models} busy={busy} onChange={(v) => tput("model", v)} />
      {!none && <Pick label="壁面处理" value={T.wall && T.wall !== "auto" ? T.wall : ""} items={o.walls.filter((x) => x[0] !== "auto").map((x) => [x[0], x[1], x[2]])} note={!T.wall || T.wall === "auto" ? "按网格的 y+ 自动选" : ""} busy={busy} onChange={(v) => tput("wall", v)} />}
      {les && <Pick label="滤波尺度" value={T.delta} auto={T.delta ? "" : ""} items={o.deltas} busy={busy} onChange={(v) => tput("delta", v)} />}
      {!none && heat && <Line label="湍流普朗特数"><Num value={T.prandtl ?? null} placeholder="0.85" disabled={busy} onCommit={(v) => tput("prandtl", v)} /></Line>}
      {!none && <Coeffs value={T.coeffs} busy={busy} onChange={(v) => tput("coeffs", v)} />}
      {more("turbulence")}{more("time")}
    </div></section>
    <section className="sect"><h3>求解方法<span className="grow" />{touched && <Btn small icon={RotateCcw} disabled={busy} onClick={() => put(["numerics"], null)}>全部恢复默认</Btn>}</h3><div className="rows">
      {phys === "flow" && <Pick label="求解器" must value={m.solver || "pressure"} items={o.solver} busy={busy} onChange={(v) => nput("solver", v === "pressure" ? "" : v)} />}
      {dens ? <Pick label="通量格式" must value={m.flux} items={o.flux} busy={busy} onChange={(v) => nput("flux", v)} /> : <Pick label="压力速度耦合" value={own("algorithm")} auto={m.algorithm} items={o.algo.filter((x) => x[0] !== "auto" && ["piso", "pimple"].includes(x[0]) === tr)} busy={busy} onChange={(v) => nput("algorithm", v)} />}
      <Pick label="梯度" value={own("gradient")} auto={m.gradient} items={o.grad} busy={busy} onChange={(v) => nput("gradient", v)} />
      <Pick label="梯度限制器" value={own("limiter")} auto={m.limiter} items={o.limiter.filter((x) => x[0] !== "auto")} busy={busy} onChange={(v) => nput("limiter", v)} />
      <Pick label={dens ? "界面重构" : "动量方程的对流"} value={own("convection")} auto={m.convection} items={o.conv.filter((x) => !dens || o.tvd.includes(x[0]))} busy={busy} onChange={(v) => nput("convection", v)} />
      {!none && <Pick label="湍流方程的对流" value={own("turbulence_convection")} auto={m.turbulence_convection} items={o.conv} busy={busy} onChange={(v) => nput("turbulence_convection", v)} />}
      {(heat || raw.compressible) && !dens && <Pick label="能量方程的对流" value={own("energy_convection")} auto={m.energy_convection} items={o.conv} busy={busy} onChange={(v) => nput("energy_convection", v)} />}
      <Pick label="非正交修正" value={own("normal")} auto={m.normal} items={o.normal.filter((x) => x[0] !== "auto")} busy={busy} onChange={(v) => nput("normal", v)} />
      {tr && !dens && <Pick label="时间格式" value={own("time_scheme") || (N.ddt ? m.time_scheme : "")} auto={m.time_scheme} items={o.time.filter((x) => x[0] !== "steadyState")} busy={busy} onChange={(v) => nput("time_scheme", v)} />}
      {more("numerics")}
    </div></section>
    <section className="sect"><h3>求解控制</h3><div className="rows">
      {tr ? <><Line label="算多长时间" unit="s"><Num value={D.end} disabled={busy} onCommit={(v) => put(["time", "end"], v)} /></Line>
        <Line label="时间步" unit="s"><Num value={D.dt === "auto" ? null : D.dt} placeholder="自动" disabled={busy} onCommit={(v) => put(["time", "dt"], v)} /></Line>
        {(D.dt == null || D.dt === "auto") && <Line label="库朗数上限"><Num value={D.co ?? null} placeholder={dens ? "0.2" : "0.8"} disabled={busy} onCommit={(v) => put(["time", "co"], v)} /></Line>}
        <Line label="保存帧数"><Num value={D.save ?? null} placeholder="40" disabled={busy} onCommit={(v) => put(["time", "save"], v)} /></Line>
        <Line label="从几秒开始统计平均" unit="s"><Num value={D.average_from ?? null} placeholder="不统计" disabled={busy} onCommit={(v) => put(["time", "average_from"], v)} /></Line>
        {!dens && <><Line label="每步外迭代次数"><Num value={N.outer ?? null} placeholder={String(m.outer ?? "")} disabled={busy} onCommit={(v) => nput("outer", Math.round(v))} /></Line>
        <Line label="压力修正次数"><Num value={N.correctors ?? null} placeholder={String(m.correctors ?? "")} disabled={busy} onCommit={(v) => nput("correctors", Math.round(v))} /></Line></>}</>
        : <><Line label="最多迭代"><Num value={R.iterations ?? null} placeholder={String(spec?.run?.iterations ?? "")} disabled={busy} onCommit={(v) => put(["run", "iterations"], Math.round(v))} /></Line>
        {!dens && <Line label="残差标准"><Num value={R.tolerance ?? null} placeholder={spec?.run?.tolerance != null ? String(spec.run.tolerance) : ""} disabled={busy} onCommit={(v) => put(["run", "tolerance"], v)} /></Line>}
        {dens && <Line label="库朗数上限"><Num value={D.co ?? null} placeholder="0.4" disabled={busy} onCommit={(v) => put(["time"], { mode: "steady", co: v })} /></Line>}</>}
      {!dens && <Line label="非正交修正次数"><Num value={N.non_orthogonal ?? null} placeholder="按网格" disabled={busy} onCommit={(v) => nput("non_orthogonal", Math.round(v))} /></Line>}
      {m.relax && <><p className="mute sm">松弛系数（发散时调小）</p>{step("p", "压力")}{step("u", "速度")}{!none && step("turbulence", "湍流量")}{(heat || raw.compressible) && step("energy", "能量")}{raw.compressible && step("rho", "密度")}</>}
      <Line label="使用核数"><Num value={R.cores ?? null} placeholder="自动" disabled={busy} onCommit={(v) => put(["run", "cores"], Math.round(v))} /></Line>
      {more("run")}
    </div></section></>;
}
