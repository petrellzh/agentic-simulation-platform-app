import { useState } from "react";
import { Plus, SlidersHorizontal, FileCode2, X } from "lucide-react";
import { OS } from "../api.js";
import { useS, act, set, quote } from "../store.js";
import { Btn, Empty, Icon, Menu, Num, Seg, Toggle } from "./bits.jsx";
import { fmt } from "../lib/chart.js";
import { Drawer } from "./Work.jsx";
import Methods from "./Methods.jsx";
import Free from "./Free.jsx";

const NAMES = { mesher: ["网格方法"], growth: ["尺寸增长率"], curvature: ["按曲率加密"], divisions: ["分段数"], thickness: ["厚度"], wake: ["尾流加密"], sweep: ["扫掠"], gravity: ["考虑重力"], compressible: ["按可压缩计算"], quality: ["精细程度"], size: ["整体尺寸"], layers: ["边界层"], n: ["层数"], first: ["第一层厚度"], ratio: ["增长率"], y_plus: ["目标 y+"], refine: ["局部加密"], iterations: ["最多迭代"], tolerance: ["收敛标准"], cores: ["使用核数"], end: ["总时长", "s"], dt: ["时间步", "s"], co: ["库朗数上限"], save: ["保存间隔", "s"], frames: ["保存帧数"], analysis: ["分析类型"], nonlinear: ["几何非线性"], modes: ["阶数"], plane: ["平面类型"], reference_temperature: ["参考温度", "K"], model: ["模型"], velocity: ["速度", "m/s"], length: ["长度", "m"], temperature: ["温度", "K"], material: ["材料"], heat: ["发热功率", "W"], probes: ["监测点"], forces: ["受力"], quads: ["四边形网格"], structured: ["结构化网格"], expansion: ["过渡比例"], faces: ["面"], value: ["数值"], permeability: ["渗透率", "m²"], rpm: ["转速", "rpm"], axis: ["转轴"], center: ["中心"], density: ["密度", "kg/m³"], name: ["名字"], area: ["面积", "m²"], mode: ["方式"], relaxation: ["松弛系数"], coupling_dt: ["耦合时间步", "s"], point: ["位置"], box: ["范围（两个角点）"], pressure: ["压力", "Pa"] };
const CHOICE = { "fsi.mode": [["two-way", "双向"], ["one-way", "单向（只把流体载荷传给固体）"]], "structure.analysis": [["static", "静力"], ["modal", "模态"], ["buckling", "屈曲"], ["transient", "瞬态动力"], ["harmonic", "谐响应"]], "structure.plane": [["strain", "平面应变"], ["stress", "平面应力"]] };
const SECT = [["time", "时间"], ["turbulence", "湍流"], ["gravity", "重力"], ["compressible", "可压缩"], ["radiation", "辐射"], ["reference", "参考值"], ["rotating", "旋转区域"], ["sources", "内部热源和阻力"], ["initial", "初始状态"], ["structure", "结构分析"], ["fsi", "流固耦合"], ["mesh", "网格"], ["run", "求解控制"], ["numerics", "离散格式"], ["monitor", "监测量"], ["overrides", "求解器原始参数"]];
const nest = (path, v) => path.reduceRight((a, k) => ({ [k]: a }), v);
const plain = (v) => v && typeof v === "object" && !Array.isArray(v);

export default function Setup(p) { return p.c.free ? <Free {...p} /> : <Standard {...p} />; }
function Standard({ c, busy }) {
  const app = useS((s) => s.app), [edit, setEdit] = useState(false), raw = c.raw || {}, spec = c.spec;
  if (!Object.keys(raw).length) return <div className="page"><Empty icon={SlidersHorizontal} title="还没有仿真设置">{c.geometry ? "在左边说清楚工况（材料、速度、温度、载荷），AI 会写好设置" : "先有几何，再设置工况"}</Empty></div>;
  const put = (path, v) => !busy && act("setup", { changes: nest(path, v) }), phys = raw.physics, fluid = ["flow", "heat", "fsi"].includes(phys);
  return <div className="page setup"><div className="page-head"><div><h2>{raw.title || app.phys[phys]}</h2><p className="mute sm">{[app.phys[phys], spec && (spec.transient ? "瞬态" : phys !== "structure" && "稳态"), spec?.turbulence && (spec.turbulence_model === "DNS" ? "直接数值模拟" : spec.turbulence === "laminar" ? "层流" : `${app.options.models.find((x) => x[0] === spec.turbulence_model)?.[1] || spec.turbulence} 湍流模型`)].filter(Boolean).join("，")}</p></div><span className="grow" /><Btn small icon={FileCode2} onClick={() => setEdit(true)}>编辑全部设置</Btn></div>
    {c.status.setup_error && <div className="note bad"><pre>{c.status.setup_error}</pre></div>}
    {spec?.notes?.map((n) => <p className="mute sm" key={n}>{n}</p>)}
    <section className="sect"><h3>部件和材料</h3><Bodies raw={raw} spec={spec} geo={c.geometry} app={app} put={put} busy={busy} /></section>
    <section className="sect"><h3>边界条件</h3><Bounds raw={raw} geo={c.geometry} app={app} put={put} busy={busy} phys={phys} /></section>
    <div className="cols">{fluid && <Methods raw={raw} spec={spec} app={app} put={put} busy={busy} rest={(k, v, path) => <Val key={k} k={k} v={v} path={path} put={put} busy={busy} app={app} />} />}{SECT.filter(([k]) => raw[k] != null && !(fluid && (["time", "turbulence", "run", "numerics", "compressible"].includes(k) || k === "reference" && !Object.keys(raw[k]).some((x) => x !== "temperature" && x !== "pressure") || k === "gravity" && !Array.isArray(raw[k]) || k === "radiation" && !plain(raw[k])))).map(([k, n]) => <section className="sect" key={k}><h3>{n}</h3><div className="rows">{k === "mesh" && raw.mesh?.quality ? <><Row name="quality"><Seg small value={raw.mesh.quality} items={[["coarse", "粗"], ["medium", "中"], ["fine", "细"]]} onChange={(v) => put(["mesh", "quality"], v)} /></Row>{fluid && c.geometry?.dim === "3d" && !raw.mesh.mesher && <Val k="mesher" v="auto" path={["mesh", "mesher"]} put={put} busy={busy} app={app} />}{Object.entries(raw.mesh).filter(([q]) => q !== "quality").map(([q, v]) => <Val key={q} k={q} v={v} path={["mesh", q]} put={put} busy={busy} app={app} />)}</> : plain(raw[k]) ? Object.entries(raw[k]).map(([q, v]) => <Val key={q} k={q} v={v} path={[k, q]} put={put} busy={busy} app={app} />) : <Val k={k} v={raw[k]} path={[k]} put={put} busy={busy} app={app} />}</div></section>)}</div>
    {edit && <Drawer title="仿真设置（YAML）" value={c.yaml} lang="yaml" busy={busy} onClose={() => setEdit(false)} run={(t) => act("setup", { yaml: t })} hint={`保存时会检查，写错会说明哪里不对。快捷键 ${OS.key} S`} />}
  </div>;
}
function Row({ name, children }) { const app = useS((s) => s.app), [n, u] = NAMES[name] || app.words[name] || [name]; return <div className="row val"><span title={name}>{n}</span><span className="grow" />{children}{u && <i className="unit">{u}</i>}</div>; }

function Way({ busy }) {                                                // 用什么划网格：在专门的窗口里选
  const c = useS((s) => s.p.case);
  return <div className="row val"><span>工具和类型</span><span className="grow" /><span className="mute">{c.way}</span><button className="link" disabled={busy} onClick={() => set({ dialog: { kind: "mesher", what: "mesh" } })}>换一种</button></div>;
}
const WAY = ["mesher", "kind", "structured", "quads"];
function Val({ k, v, path, put, busy, app }) {                          // 任意一项设置：按值的类型给出对应的输入框
  if (path[0] === "mesh" && path.length === 2 && WAY.includes(k)) return WAY.find((x) => x in useS.getState().p.case.raw.mesh) === k ? <Way busy={busy} /> : null;
  const w = NAMES[k] || app.words[k] || [k, ""], unit = typeof v === "string" ? "" : w[1];
  if (plain(v)) return <div className="group"><b title={k}>{w[0]}</b><div className="rows">{Object.entries(v).map(([a, b]) => <Val key={a} k={a} v={b} path={[...path, a]} put={put} busy={busy} app={app} />)}</div></div>;
  if (Array.isArray(v) && v.some(plain)) return <div className="group"><b title={k}>{w[0]}</b>{v.map((q, i) => <div className="rows" key={i}>{plain(q) ? Object.entries(q).map(([a, b]) => <Val key={a} k={a} v={b} path={path} put={(p, x) => { const l = v.slice(), t = p.slice(path.length); l[i] = deep(q, [a, ...t.slice(0)], x); put(path, l); }} busy={busy} app={app} />) : String(q)}</div>)}</div>;
  let e; const pick = k === "mesher" ? [["auto", "自动"], ...(app.options.meshers || [])] : CHOICE[path.join(".")];
  if (pick?.some((x) => x[0] === v)) e = <select disabled={busy} value={v} aria-label={w[0]} onChange={(x) => put(path, k === "mesher" && x.target.value === "auto" ? null : x.target.value)}>{pick.map(([a, b]) => <option key={a} value={a}>{b}</option>)}</select>;
  else if (typeof v === "boolean") e = <Toggle on={v} disabled={busy} onChange={(x) => put(path, x)} />;
  else if (typeof v === "number") e = <Num value={v} disabled={busy} onCommit={(x) => put(path, x)} />;
  else if (Array.isArray(v) && v.length && v.every((x) => typeof x === "number") && v.length <= 4) e = <span className="vec">{v.map((x, i) => <Num key={i} value={x} disabled={busy} onCommit={(y) => put(path, v.map((z, j) => (j === i ? y : z)))} />)}</span>;
  else e = <Txt v={Array.isArray(v) ? v.join(", ") : String(v ?? "")} busy={busy} onCommit={(t) => put(path, Array.isArray(v) ? t.split(/[,，]\s*/).filter(Boolean).map((x) => (isFinite(+x) ? +x : x)) : isFinite(+t) && t.trim() ? +t : t)} />;
  return <div className="row val"><span title={k}>{w[0]}</span><span className="grow" />{e}{unit && <i className="unit">{unit}</i>}</div>;
}
function deep(o, p, x) { return p.length > 1 && plain(o[p[0]]) ? { ...o, [p[0]]: deep(o[p[0]], p.slice(1), x) } : { ...o, [p[0]]: x }; }
export function Txt({ v, onCommit, busy, list }) {
  const [t, setT] = useState(null), done = () => { if (t !== null && t !== v) onCommit(t); setT(null); };
  return <input value={t ?? v} list={list} disabled={busy} onChange={(e) => setT(e.target.value)} onBlur={done} onKeyDown={(e) => { if (e.key === "Enter" && !e.nativeEvent.isComposing) e.target.blur(); if (e.key === "Escape") { setT(null); } }} />;
}

function Bodies({ raw, spec, geo, app, put, busy }) {
  const bodies = geo?.bodies || Object.keys(raw.bodies || {}).map((n) => ({ name: n })), solid = bodies.some((b) => b.kind !== "fluid") && ["structure", "fsi"].includes(raw.physics);
  return <div className="tbl big"><table><thead><tr><th>部件</th><th>材料</th><th className="r">密度<i>kg/m³</i></th>{bodies.some((b) => b.kind === "fluid") && <th className="r">粘度<i>Pa·s</i></th>}{raw.physics !== "flow" && <><th className="r">比热<i>J/(kg·K)</i></th><th className="r">导热<i>W/(m·K)</i></th></>}{solid && <><th className="r">弹性模量<i>GPa</i></th><th className="r">屈服<i>MPa</i></th></>}<th>其他</th></tr></thead><tbody>{bodies.map((b) => {
    const r = raw.bodies?.[b.name] || {}, m = spec?.materials?.[b.name] || {}, kind = b.kind === "fluid" ? "fluid" : "solid", own = Object.entries(r).filter(([k]) => k !== "material");
    return <tr key={b.name}><td><b>{b.name}</b> <span className="tagk">{kind === "fluid" ? "流体" : "固体"}</span></td><td>{typeof (r.material ?? "") === "string" ? <select disabled={busy} value={r.material || m.name || ""} onChange={(e) => put(["bodies", b.name], { material: e.target.value })}>{!app.materials[kind].some((x) => x.id === (r.material || m.name)) && <option value={r.material || m.name || ""}>{r.material || m.label || "默认"}</option>}{app.materials[kind].map((x) => <option key={x.id} value={x.id}>{x.label}</option>)}</select> : "自定义"}</td>
      <td className="r num">{fmt(m.rho, 4)}</td>{bodies.some((x) => x.kind === "fluid") && <td className="r num">{m.mu ? fmt(m.mu, 4) : "—"}</td>}{raw.physics !== "flow" && <><td className="r num">{fmt(m.cp, 4)}</td><td className="r num">{fmt(m.k, 4)}</td></>}{solid && <><td className="r num">{m.E ? fmt(m.E / 1e9, 4) : "—"}</td><td className="r num">{m.yield ? fmt(m.yield / 1e6, 4) : "—"}</td></>}
      <td><div className="rows in">{own.map(([k, v]) => <Val key={k} k={k} v={v} path={["bodies", b.name, k]} put={put} busy={busy} app={app} />)}</div></td></tr>; })}</tbody></table></div>;
}

const START = { slip: true, average: true, profile: "developed", convection: { h: 10, temperature: "25 C" }, turbulence: { intensity: 0.05 } };   // 点“+”时先填上的值
const parse = (t) => { const n = t.split(/[,，\s]+/).filter(Boolean); return n.length && n.every((x) => isFinite(+x)) ? (n.length > 1 ? n.map(Number) : +n[0]) : t.trim(); };
function Fresh({ k, app, onDone }) {                                     // 新加的一项：填好值按回车才生效
  const [t, setT] = useState(""), w = app.words[k] || [k, ""], end = () => onDone(t.trim() ? parse(t) : undefined);
  return <div className="row0"><div className="row val"><span title={k}>{w[0]}</span><span className="grow" /><input autoFocus value={t} placeholder="填数值" onChange={(e) => setT(e.target.value)} onBlur={end} onKeyDown={(e) => { if (e.key === "Enter" && !e.nativeEvent.isComposing) e.target.blur(); if (e.key === "Escape") onDone(); }} />{w[1] && <i className="unit">{w[1]}</i>}</div></div>;
}

function Bounds({ raw, geo, app, put, busy, phys }) {
  const [add, setAdd] = useState(null);
  const items = [...new Set([...(geo?.faces || []).map((f) => f.name), ...Object.keys(raw.boundaries || {})])].filter((n) => !["axis"].includes(n)), types = phys === "structure" ? app.structure_bc : phys === "fsi" ? [...new Set([...app.flow_bc, ...app.structure_bc])] : app.flow_bc;
  return <div className="tbl big"><table><thead><tr><th>边界</th><th>类型</th><th>参数</th><th /></tr></thead><tbody>{items.map((n) => {
    const b = raw.boundaries?.[n], q = plain(b) ? b : b ? { type: b } : {}, t = q.type || "", rest = Object.entries(q).filter(([k]) => !["type", "note"].includes(k)), more = (app.bc[t] || []).filter((k) => !(k in q)), inside = n.includes("_to_");
    return <tr key={n}><td><button className="link-b" title="在几何里显示" onClick={() => set({ tab: "geometry", sel: new Set([n]) })}>{n}</button></td>
      <td>{!b && inside ? <span className="mute">接触面</span> : <select disabled={busy} value={t} onChange={(e) => put(["boundaries", n], { ...Object.fromEntries(Object.keys(q).map((k) => [k, null])), type: e.target.value })}>{!t && <option value="">{phys === "structure" ? "自由" : "壁面（默认）"}</option>}{types.map((k) => <option key={k} value={k}>{app.kinds[k] || k}</option>)}</select>}</td>
      <td><div className="rows in">{rest.map(([k, v]) => <div className="row0" key={k}><Val k={k} v={v} path={["boundaries", n, k]} put={put} busy={busy} app={app} /><Icon icon={X} size={12} title="去掉这一项" disabled={busy} onClick={() => put(["boundaries", n, k], null)} /></div>)}{add?.n === n && <Fresh key={add.k} k={add.k} app={app} onDone={(v) => { setAdd(null); if (v !== undefined) put(["boundaries", n, add.k], v); }} />}</div></td>
      <td className="r">{more.length > 0 && <Menu right button={(o) => <button className="icon" title="添加参数" disabled={busy} onClick={o}><Plus size={14} /></button>}><div className="pop-list">{more.map((k) => <button key={k} onClick={() => (k in START ? put(["boundaries", n, k], START[k]) : k === "rotate" ? quote(`让边界「${n}」转起来，转速是`) : setAdd({ n, k }))}><b>{(app.words[k] || [k])[0]}</b><span>{(app.words[k] || ["", ""])[1]}</span></button>)}</div></Menu>}</td></tr>; })}</tbody></table></div>;
}
