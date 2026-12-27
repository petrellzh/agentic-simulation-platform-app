import { useEffect, useState } from "react";
import { ArrowRight, FileCode2, ListOrdered } from "lucide-react";
import { OS, file, text } from "../api.js";
import { useS, act, quote, toast } from "../store.js";
import { Btn, Fold, Num, Spin, Toggle, size } from "./bits.jsx";
import { Txt } from "./Case.jsx";
import { Line, Pick } from "./Methods.jsx";
import { Drawer } from "./Work.jsx";

// 自由算例的设置页：常改的项目直接在这里改，其余的打开原文件改
export default function Free({ c, busy, pid }) {
  const q = c.free, [open, setOpen] = useState(null), [steps, setSteps] = useState(false), pre = q.folder ? q.folder + "/" : "";
  const put = (r, v) => !busy && act("openfoam", { set: { [r.f]: { [r.k]: (r.pre || "") + v } } });
  const turb = (r, v) => { const [k, m] = v.split("/"); if (!busy) act("openfoam", { set: { [r.f]: k === "laminar" ? { simulationType: "laminar" } : { simulationType: k, [k]: { [r.v.startsWith(k + "/") ? r.key : k + "Model"]: m, turbulence: "on", printCoeffs: "on", ...(k === "LES" && !r.v.startsWith("LES/") ? { delta: "cubeRootVol", cubeRootVolCoeffs: { deltaCoeff: 1 } } : {}) } } } }); };
  const cell = (r) => {
    if (r.turb) return <Turb key={r.f + r.k} r={r} busy={busy} onChange={(v) => turb(r, v)} />;
    const k = r.f + ":" + r.k, tip = `${r.f} 的 ${r.k}`;
    if (r.o) return <Pick key={k} label={r.n} title={tip} must value={r.v} items={r.o} busy={busy} onChange={(v) => put(r, v)} />;
    return <Line key={k} label={r.n} unit={r.u} title={tip}>{r.b ? <Toggle on={["yes", "on", "true"].includes(r.v)} disabled={busy} onChange={(v) => put(r, { yes: ["yes", "no"], no: ["yes", "no"], on: ["on", "off"], off: ["on", "off"] }[r.v]?.[v ? 0 : 1] || String(v))} /> : r.num ? <Num value={+r.v} disabled={busy} onCommit={(v) => put(r, v)} /> : <Txt v={r.v} busy={busy} list={r.list ? "dl-" + r.list : undefined} onCommit={(v) => v.trim() && put(r, v.trim())} />}</Line>;
  };
  const rows = (g) => { const by = []; for (const r of g.rows) { const l = by.at(-1); l && l[0] === (r.g || "") ? l[1].push(r) : by.push([r.g || "", [r]]); } return by.map(([t, l], i) => (t && !(l.length === 1 && l[0].n === t) ? <div className="group" key={t + i}><b>{t}</b><div className="rows">{l.map(cell)}</div></div> : l.map(cell))); };
  return <div className="page setup"><div className="page-head"><div><h2>{c.raw.title || q.app}</h2><p className="mute sm">{q.app}{q.about && `：${q.about}`}{q.tutorial && `。从官方算例 ${q.tutorial} 开始`}</p></div><span className="grow" /><Btn small icon={ListOrdered} onClick={() => setSteps(true)}>改运行步骤</Btn></div>
    {c.status.setup_error && <div className="note bad"><pre>{c.status.setup_error}</pre></div>}
    <div className="steps">{q.steps.map((s, i) => <span key={i}>{i > 0 && <ArrowRight size={12} />}<code>{s}</code></span>)}</div>
    {q.bc.map((b) => <section className="sect" key={b.name}><h3>边界条件{b.name && `（${b.name}）`}<span className="grow" /><i className="mute sm">点格子打开对应的文件</i></h3><div className="tbl big wide"><table><thead><tr><th>边界</th>{b.cols.map(([n, f, v]) => <th key={n}><button className="link-b" title={`初始值 ${v}，打开 ${f}`} onClick={() => setOpen(f)}>{n}</button></th>)}</tr></thead><tbody>{b.rows.map(([n, t, v]) => <tr key={n}><td><b>{n}</b>{t && t !== "patch" && <span className="tagk">{WORD[t] || t}</span>}</td>{b.cols.map(([k, f]) => <td key={k}>{v[k] ? <button className="cellb" title={`${v[k][0]} ${v[k][1]}`} onClick={() => setOpen(f)}>{BC[v[k][0]] || v[k][0]}{v[k][1] && !v[k][1].startsWith("$internal") && ["fixedValue", "inletOutlet", "fixedMean", "totalPressure", "fixedGradient", "flowRateInletVelocity", "movingWallVelocity", "prghPressure", "prghTotalPressure"].includes(v[k][0]) && <i>{v[k][1].replace(/^uniform |^constant /, "")}</i>}</button> : <span className="mute">—</span>}</td>)}</tr>)}</tbody></table></div></section>)}
    <div className="cols">{q.groups.map((g) => <section className="sect" key={g.t}><h3>{g.t}</h3><div className="rows">{rows(g)}</div></section>)}</div>
    <Fold title={`全部文件（${q.files.length + q.more} 个）`} open={!q.groups.length}><div className="flist">{q.files.map((f) => <button key={f.path} disabled={!f.text} onClick={() => setOpen(f.path)}><FileCode2 size={13} /><span>{f.path}</span><em className="num">{size(f.size)}</em></button>)}{q.more > 0 && <p className="mute sm">还有 {q.more} 个没有列出，在“文件”页里看</p>}</div></Fold>
    {Object.entries(q.lists).map(([k, l]) => <datalist id={"dl-" + k} key={k}>{l.map((x) => <option key={x} value={x} />)}</datalist>)}
    {open && <FileEdit key={open} pid={pid} path={open} base={q.base} busy={busy} stamp={q.stamp} onClose={() => setOpen(null)} />}
    {steps && <Drawer title="运行步骤" value={q.steps.join("\n")} lang="foam" busy={busy} onClose={() => setSteps(false)} run={(t) => act("openfoam", { steps: t.split("\n").map((x) => x.trim()).filter(Boolean) })} hint={`一行一个程序，从上到下依次运行。写法：“程序 参数”，在子文件夹里运行写“子文件夹: 程序 参数”。快捷键 ${OS.key} S`} />}
  </div>;
}
function Turb({ r, busy, onChange }) {
  const miss = r.turb.filter((x) => x[3]).length;
  return <><Pick label={r.n} title={r.f} must value={r.v} items={r.turb.map(([k, l, g, m]) => [k, l, "", g, m && `缺 ${m}`])} busy={busy} onChange={onChange} />{miss > 0 && <p className="mute sm">灰色的模型还缺初始场，<button className="link" onClick={() => quote("把湍流模型换成（写模型名字），需要的初始场、边界条件、数值格式和求解器一起补上")}>让 AI 换</button></p>}</>;
}
function FileEdit({ pid, path, base, busy, stamp, onClose }) {
  const [t, setT] = useState(null);
  useEffect(() => { let off; text(file(pid, `${base}/${path}`, `&t=${stamp}`)).then((x) => !off && setT(x)).catch((e) => { toast(e.message); onClose(); }); return () => { off = true; }; }, [path, stamp]);
  if (t === null) return <div className="drawer"><div className="center"><Spin big /></div></div>;
  return <Drawer title={path} value={t} lang="foam" busy={busy} onClose={onClose} run={(x) => act("openfoam", { files: { [path]: x } })} hint={`保存时会检查写法。快捷键 ${OS.key} S`} />;
}
const WORD = { wall: "壁面", empty: "二维", wedge: "轴对称", symmetry: "对称", symmetryPlane: "对称", cyclic: "周期", cyclicAMI: "滑移面", cyclicACMI: "滑移面", processor: "分区", mappedWall: "耦合面", overset: "重叠网格" };
const BC = { fixedValue: "固定值", zeroGradient: "零梯度", inletOutlet: "流出，回流取定值", noSlip: "无滑移", slip: "滑移", empty: "二维", symmetryPlane: "对称", symmetry: "对称", wedge: "轴对称", cyclic: "周期", cyclicAMI: "滑移面", calculated: "由计算得到", fixedFluxPressure: "按通量定压力梯度", totalPressure: "总压", prghPressure: "静压", prghTotalPressure: "总压", pressureInletOutletVelocity: "速度由压力决定", flowRateInletVelocity: "流量", nutkWallFunction: "壁面函数", epsilonWallFunction: "壁面函数", omegaWallFunction: "壁面函数", kqRWallFunction: "壁面函数", nutUSpaldingWallFunction: "Spalding 壁面函数", movingWallVelocity: "随壁面运动", fixedGradient: "固定梯度", turbulentIntensityKineticEnergyInlet: "湍流强度", turbulentMixingLengthDissipationRateInlet: "混合长度", turbulentMixingLengthFrequencyInlet: "混合长度", "compressible::alphatWallFunction": "壁面函数", "compressible::alphatJayatillekeWallFunction": "壁面函数" };
