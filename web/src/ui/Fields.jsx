import { useState } from "react";
import { Plus, Sigma, Trash2 } from "lucide-react";
import { post, of } from "../api.js";
import { Btn, Icon, Modal, Num, Seg } from "./bits.jsx";
import { fmt } from "../lib/chart.js";

// 场名和分量分开："U.x" -> ["U", "x"]。场名里本来就可能有点（alpha.water），所以按清单里最长的名字认
export function part(m, f) {
  const s = f || ""; if (m.fields[s]) return [s, ""];
  const k = Object.keys(m.fields).filter((x) => s.startsWith(x + ".")).sort((a, b) => b.length - a.length)[0];
  return k ? [k, s.slice(k.length + 1)] : [s, ""];
}
export const label = (m, f) => { const [a, c] = part(m, f), x = m.fields[a]; return x ? x.label + (c ? ` ${c}` : "") : f; };

// 选物理量：按类分组，矢量和张量再选分量
export function FieldPick({ m, value, onChange, only, none, name = "物理量", wide }) {
  const [a, c] = part(m, value), f = m.fields[a], all = Object.entries(m.fields).filter(([, x]) => !only || only(x));
  const go = (k, d) => { const x = m.fields[k]; onChange(d && x?.comps.includes(d) ? `${k}.${d}` : k); };
  return <><select className={wide === false ? "" : "wide"} aria-label={name} value={a} onChange={(e) => (e.target.value ? go(e.target.value, c) : onChange(undefined))}>
    {none != null && <option value="">{none}</option>}
    {a && !f && <option value={a}>{a}</option>}
    {m.groups.map((g) => { const l = all.filter(([, x]) => x.group === g); return l.length > 0 && <optgroup key={g} label={g}>{l.map(([k, x]) => <option key={k} value={k}>{x.label}{x.unit ? `（${x.unit}）` : ""}{x.surface ? "，只在壁面" : ""}</option>)}</optgroup>; })}
  </select>{f?.comps.length === 3 && <Seg small value={c} items={[["", "大小"], ...f.comps.filter((k) => m.dim === "3d" || k !== "z").map((k) => [k, k])]} onChange={(k) => go(a, k)} />}
    {f?.comps.length > 3 && <select className="wide" aria-label="分量" value={c} onChange={(e) => go(a, e.target.value)}><option value="">大小</option>{f.comps.map((k) => <option key={k} value={k}>{k} 分量</option>)}</select>}</>;
}

// 用公式定义新的量（Fluent 的 Custom Field Functions）
export function Formula({ m, pid, onDone, onClose }) {
  const [q, setQ] = useState({ name: "", expr: "", unit: "" }), [err, setErr] = useState(""), [busy, setBusy] = useState(false);
  const call = (b, pick) => { setBusy(true); setErr(""); post(`${of(pid)}/define`, b).then((r) => { onDone(r, pick); if (pick) onClose(); }).catch((e) => setErr(e.message)).finally(() => setBusy(false)); };
  const add = (s) => setQ({ ...q, expr: q.expr + (q.expr && !/[\s(]$/.test(q.expr) ? " " : "") + s }), ok = q.name.trim() && q.expr.trim() && !busy;
  return <Modal title="自定义量" onClose={onClose} foot={<><Btn onClick={onClose}>取消</Btn><Btn main disabled={!ok} onClick={() => call({ ...q, label: q.name }, q.name.trim())}>添加</Btn></>}>
    <div className="form"><label>名字<input value={q.name} placeholder="如 动压" onChange={(e) => setQ({ ...q, name: e.target.value })} /></label><label>单位<input value={q.unit} placeholder="可以不填" onChange={(e) => setQ({ ...q, unit: e.target.value })} /></label></div>
    <label className="formula">公式<textarea rows={3} spellCheck={false} value={q.expr} placeholder="0.5*rho*mag(U)**2" onChange={(e) => setQ({ ...q, expr: e.target.value })} /></label>
    <div className="row0"><select aria-label="插入物理量" value="" onChange={(e) => add(e.target.value)}><option value="">插入物理量…</option>{m.groups.map((g) => <optgroup key={g} label={g}>{Object.entries(m.fields).filter(([, x]) => x.group === g).map(([k, x]) => <option key={k} value={k}>{x.label}　{k}</option>)}</optgroup>)}</select><select aria-label="插入函数" value="" onChange={(e) => add(e.target.value)}><option value="">插入函数…</option>{[["mag(", "矢量大小"], ["grad(", "梯度"], ["div(", "散度"], ["curl(", "旋度"], ["dot(", "点积"], ["cross(", "叉积"], ["sqrt(", "开方"], ["abs(", "绝对值"], ["exp(", "指数"], ["log(", "自然对数"], ["log10(", "常用对数"], ["sin(", "正弦"], ["cos(", "余弦"], ["min(", "取小"], ["max(", "取大"], ["where(", "条件：where(条件, 是, 否)"]].map(([k, t]) => <option key={k} value={k}>{t}　{k}</option>)}</select></div>
    <p className="mute sm">矢量分量写 U.x，坐标写 x、y、z（单位和几何一样），乘方写 **。</p>
    {err && <p className="bad sm">{err}</p>}
    {m.custom.length > 0 && <div className="customs"><h3>已有的</h3>{m.custom.map((x) => <div className="row" key={x.name}><Sigma size={13} className="mute" /><b>{x.name}</b><code className="grow">{x.expr}</code>{x.unit && <span className="mute sm">{x.unit}</span>}<Icon icon={Trash2} size={13} title="删除" disabled={busy} onClick={() => call({ name: x.name, remove: true })} /></div>)}</div>}
  </Modal>;
}
// 参考值（Fluent 的 Reference Values）：只影响系数怎么折算，不用重新计算
const REF = { U: ["velocity", "速度", "m/s"], rho: ["density", "密度", "kg/m³"], L: ["length", "长度", ""], T: ["temperature", "温度", "℃"] };
export function Reference({ m, pid, onDone, onClose }) {
  const [q, setQ] = useState(() => Object.fromEntries(Object.keys(REF).map((k) => [k, m.ref.given.includes(k) ? m.ref[k] : null]))), [err, setErr] = useState(""), [busy, setBusy] = useState(false);
  const save = () => { setBusy(true); setErr(""); post(`${of(pid)}/reference`, Object.fromEntries(Object.entries(q).map(([k, x]) => [REF[k][0], x]))).then((r) => { onDone(r); onClose(); }).catch((e) => { setErr(e.message); setBusy(false); }); };
  return <Modal title="参考值" onClose={onClose} foot={<><Btn onClick={onClose}>取消</Btn><Btn main disabled={busy} onClick={save}>确定</Btn></>}>
    <p className="mute sm">算压力系数、摩擦系数、换热系数、努塞尔数用。只改变系数的折算，不用重新计算。</p>
    {Object.entries(REF).map(([k, [, t, u]]) => <div className="row val" key={k}><span>参考{t}</span><span className="grow" />{q[k] != null && <button className="link" onClick={() => setQ({ ...q, [k]: null })}>恢复自动</button>}<Num value={q[k] ?? undefined} placeholder={m.ref.given.includes(k) || !m.ref[k] ? "自动" : `自动 ${fmt(m.ref[k], 4)}`} onCommit={(x) => setQ({ ...q, [k]: x })} /><i className="unit">{u || m.unit}</i></div>)}
    {err && <p className="bad sm">{err}</p>}
  </Modal>;
}
export function RefLine({ m, field, onClick }) {
  const need = m.ref && m.refs[part(m, field)[0]]; if (!need) return null;
  return <p className="mute sm">按{need.map((k) => `参考${REF[k][1]} ${m.ref[k] == null ? "（没有）" : fmt(m.ref[k], 4)} ${REF[k][2] || m.unit}`).join("、")} 折算　<button className="link" onClick={onClick}>改</button></p>;
}
export const AddFormula = ({ onClick, onRef }) => <span className="row0 tight">{onRef && <button className="link" onClick={onRef}>参考值</button>}<button className="link" onClick={onClick}><Plus size={12} />自定义量</button></span>;
