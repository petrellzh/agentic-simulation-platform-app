import { useEffect, useMemo, useRef, useState } from "react";
import { ChartSpline, Circle, Crosshair, FileUp, FlipVertical2, Plus, Scissors, Square, Waves, X } from "lucide-react";
import { toast } from "../store.js";
import { of, post, save } from "../api.js";
import { Btn, Chart, Fold, Icon, Menu, Num, Seg, Spin, Table, Toggle } from "./bits.jsx";
import { fmt } from "../lib/chart.js";
import { Pick } from "./Methods.jsx";
import { AddFormula, FieldPick, Formula, Reference, RefLine } from "./Fields.jsx";

const CURVES = { xy: "XY 曲线", along: "沿程平均", hist: "直方图", time: "随时间", fft: "频谱" }, TABLES = { surface: "面积分", volume: "体积分", flux: "通量", force: "受力", area: "投影面积", section: "截面内力" };
const PLACES = { face: ["面", Square], line: ["直线", ChartSpline], slice: ["切面", Scissors], arc: ["圆弧", Circle], point: ["点", Crosshair], iso: ["等值面", Waves], all: ["整个计算域", Square] };
const CAN = { xy: ["face", "line", "slice", "arc"], hist: ["all", "face", "slice"], time: ["point", "face", "slice", "all"], surface: ["slice", "iso", "line"], section: ["slice"] };
const NONE = [], kept = new Map();                                                 // 每个项目记住上次的设置
export const remember = (pid, x) => kept.set(pid, { ...kept.get(pid), ...x });

const mid = (m) => m.bbox[0].map((v, i) => (m.dim === "3d" || i < 2 ? +((v + m.bbox[1][i]) / 2).toPrecision(5) : 0));
function make(m, k) {                                                   // 新加一个位置时的初值
  const c = mid(m), lo = m.bbox[0], hi = m.bbox[1], r = (v) => +v.toPrecision(5), f = Object.keys(m.faces);
  if (k === "face") return { faces: [f.find((x) => !/inlet|outlet|far|sym|入口|出口|进口/i.test(x)) || f[0]] };
  if (k === "line") return { line: m.dim === "3d" ? [[r(lo[0]), c[1], c[2]], [r(hi[0]), c[1], c[2]]] : [[c[0], r(lo[1]), 0], [c[0], r(hi[1]), 0]] };
  if (k === "slice") return { slice: { axis: "x", at: c[0] } };
  if (k === "arc") return { arc: { center: c, radius: r(Math.min(hi[0] - lo[0], hi[1] - lo[1]) / 4), axis: "z", from: 0, to: 360 } };
  if (k === "point") return { point: c };
  if (k === "iso") return { iso: { field: m.default, value: 0 } };
  return { all: true };
}
const kindOf = (a) => (a.faces ? "face" : a.line ? "line" : a.slice ? "slice" : a.arc ? "arc" : a.point ? "point" : a.iso ? "iso" : "all");
function first(m) {
  const f = Object.keys(m.faces), wall = make(m, "face").faces[0], F = m.fields;
  if (m.dim === "3d") return { kind: "xy", field: m.default, at: [make(m, "line")] };
  return { kind: "xy", field: F.Cp && f.length ? "Cp" : F.p && f.length ? "p" : m.default, ...(F.Cp && f.length ? { x: "x" } : {}), at: f.length && !(m.physics === "structure") ? [{ faces: [wall] }] : [make(m, "line")] };
}
// 换一种图时：保留还能用的位置，不能用的换成合适的
function turn(m, q, kind) {
  const can = CAN[kind], n = { ...q, kind };
  if (kind === "flux") return { ...n, at: [] };
  if (["force", "area"].includes(kind)) return { ...n, at: (q.at || []).filter((a) => a.faces) };
  if (!can) return n;
  const ok = (q.at || []).filter((a) => can.includes(kindOf(a)) || kind === "surface" && a.faces);
  return { ...n, at: ok.length ? ok : kind === "surface" ? Object.keys(m.faces).map((f) => ({ faces: [f] })) : kind === "hist" ? [{ all: true }] : [make(m, can[0])], ...(m.fields[q.field]?.surface && kind === "volume" ? { field: m.default } : {}) };
}

const Vec = ({ v, n, onChange }) => <span className="vec">{v.slice(0, n).map((x, i) => <Num key={i} value={x} digits={5} onCommit={(y) => onChange(v.map((z, j) => (j === i ? y : z)))} />)}</span>;
function Place({ a, m, onChange }) {
  const k = kindOf(a), [t, I] = PLACES[k], n = m.dim === "3d" ? 3 : 2, ax = n === 3 ? ["x", "y", "z"] : ["x", "y"], kv = (label, x) => <div className="row val"><span>{label}</span><span className="grow" />{x}</div>;
  const del = <Icon icon={X} size={13} title="去掉" onClick={() => onChange(null)} />;
  if (k === "face") return <div className="place"><div className="row0"><I size={13} /><select className="grow" aria-label="面" value={a.faces[0]} onChange={(e) => onChange({ faces: [e.target.value] })}>{Object.keys(m.faces).map((f) => <option key={f}>{f}</option>)}</select>{del}</div></div>;
  if (k === "slice") return <div className="place"><div className="row0"><I size={13} /><Seg small value={a.slice.axis} items={ax.map((x) => [x, x])} onChange={(x) => onChange({ slice: { axis: x, at: mid(m)["xyz".indexOf(x)] } })} /><Num value={a.slice.at} digits={5} onCommit={(x) => onChange({ slice: { ...a.slice, at: x } })} /><i className="unit">{m.unit}</i><span className="grow" />{del}</div></div>;
  if (k === "all") return <div className="place"><div className="row0"><I size={13} /><span className="grow">{t}</span>{del}</div></div>;
  return <div className="place"><div className="row0"><I size={13} /><span className="grow">{t}</span>{del}</div>
    {k === "line" && <>{kv("起点", <Vec v={a.line[0]} n={n} onChange={(v) => onChange({ line: [v, a.line[1]] })} />)}{kv("终点", <Vec v={a.line[1]} n={n} onChange={(v) => onChange({ line: [a.line[0], v] })} />)}</>}
    {k === "point" && kv("坐标", <Vec v={a.point} n={n} onChange={(v) => onChange({ point: v })} />)}
    {k === "arc" && <>{kv("圆心", <Vec v={a.arc.center} n={n} onChange={(v) => onChange({ arc: { ...a.arc, center: v } })} />)}{kv("半径", <Num value={a.arc.radius} onCommit={(v) => onChange({ arc: { ...a.arc, radius: v } })} />)}{n === 3 && kv("转轴", <Seg small value={a.arc.axis} items={ax.map((x) => [x, x])} onChange={(x) => onChange({ arc: { ...a.arc, axis: x } })} />)}{kv("角度", <span className="vec"><Num value={a.arc.from} onCommit={(v) => onChange({ arc: { ...a.arc, from: v } })} /><Num value={a.arc.to} onCommit={(v) => onChange({ arc: { ...a.arc, to: v } })} /></span>)}</>}
    {k === "iso" && <><FieldPick m={m} name="等值面的量" value={a.iso.field} only={(x) => !x.surface} onChange={(f) => onChange({ iso: { ...a.iso, field: f } })} />{kv("等于", <Num value={a.iso.value} onCommit={(v) => onChange({ iso: { ...a.iso, value: v } })} />)}</>}</div>;
}
function Faces({ m, at, onChange, hint }) {                             // 勾选几个面
  const on = new Set(at.flatMap((a) => a.faces || [])), rest = at.filter((a) => !a.faces), all = Object.keys(m.faces), put = (s) => onChange([...all.filter((f) => s.has(f)).map((f) => ({ faces: [f] })), ...rest]);
  return <><div className="faces">{all.map((f) => <label className="row face" key={f}><input type="checkbox" checked={on.has(f)} onChange={() => { const s = new Set(on); if (!s.delete(f)) s.add(f); put(s); }} /><span className="nm">{f}</span></label>)}</div><div className="row0"><button className="link" onClick={() => put(new Set(all))}>全选</button><button className="link" onClick={() => put(new Set())}>全不选</button>{!on.size && hint && <span className="mute sm">{hint}</span>}</div></>;
}

// 对比数据：第一列是横坐标，后面每一列是一条曲线。逗号、分号、空格、制表符分隔都行
export function parse(text, name) {
  const rows = text.replace(/^\ufeff/, "").split(/\r?\n/).map((l) => l.trim()).filter((l) => l && !/^[#%!;"(]/.test(l) || /^"/.test(l)).map((l) => (l.includes(",") || l.includes(";") ? l.split(/\s*[,;]\s*/) : l.split(/\s+/)).map((x) => x.replace(/^"|"$/g, "")));
  const num = rows.map((r) => r.map((x) => (x === "" ? null : Number(x)))), ok = num.filter((r) => r.length > 1 && r[0] != null && r.slice(0, 2).every((x) => x == null || isFinite(x)));
  if (ok.length < 2) throw new Error("没有读到两列以上的数字。第一列放横坐标，第二列放数值");
  const head = rows.find((r, i) => num[i].some((x) => x != null && isNaN(x)) && r.length === ok[0].length), n = Math.min(Math.max(...ok.map((r) => r.length)), 5), base = name.replace(/\.[^.]+$/, "");
  return Array.from({ length: n - 1 }, (_, j) => ({ name: n > 2 ? `${base} ${head?.[j + 1] || j + 1}` : base, x: ok.map((r) => r[0]), y: ok.map((r) => (isFinite(r[j + 1]) ? r[j + 1] ?? null : null)), points: true }));
}
const turned = (t) => (t.rows.length <= 4 && t.columns.length > 7 ? { ...t, columns: ["", ...t.rows.map((r) => r[0])], rows: t.columns.slice(1).map((c, i) => [c, ...t.rows.map((r) => r[i + 1])]).filter((r) => r.slice(1).some((x) => x != null)) } : t);      // 行少列多的表转过来放
const tableCsv = (t) => "\ufeff" + [t.columns, ...t.rows].map((r) => r.map((c) => { const s = c == null ? "" : String(c); return /[",\n]/.test(s) ? `"${s.replace(/"/g, '""')}"` : s; }).join(",")).join("\n");
const clean = (s) => s.replace(/[\\/:*?"<>|]/g, "_");

export default function Plots({ m, setM, pid, stamp, head }) {
  const [q, setQ] = useState(() => { const k = kept.get(pid)?.q; return k && m.kinds.includes(k.kind) && (k.kind === "fft" || k.kind === "flux" || k.kind === "force" || k.kind === "area" || k.kind === "section" || k.field) ? k : first(m); });
  const [all, setAll] = useState(() => kept.get(pid)?.data || {}), [ax, setAx] = useState(() => kept.get(pid)?.ax || {}), [out, setOut] = useState(null), [err, setErr] = useState(null), [load, setLoad] = useState(true), [dlg, setDlg] = useState(false), [refer, setRef] = useState(false), [done, setDone] = useState(false);
  const seq = useRef(0), file = useRef(), key = JSON.stringify(q), two = m.dim !== "3d", at = q.at || [], n = m.frames.length, up = (x) => setQ({ ...q, ...x }), k = q.kind, data = all[k] || NONE, setData = (x) => setAll({ ...all, [k]: x });      // 对比数据只跟着它导入时的那一种图
  useEffect(() => { remember(pid, { q, data: all, ax }); }, [pid, key, all, ax]);
  useEffect(() => {
    const me = ++seq.current; setLoad(true); setDone(false);
    const h = setTimeout(() => post(`${of(pid)}/plot`, { plot: q }).then((r) => { if (me === seq.current) { setOut(r.items); setErr(null); } }).catch((e) => { if (me === seq.current) { setErr(e.message); setOut(null); } }).finally(() => me === seq.current && setLoad(false)), 120);
    return () => clearTimeout(h);
  }, [key, pid, stamp, m.rev]);
  useEffect(() => () => { seq.current++; }, []);
  const dress = (x) => (x.type !== "chart" ? turned(x) : { ...x, title: ax.title || x.title, x: { ...x.x, ...(ax.xlog ? { log: true } : {}), ...(ax.x ? { range: ax.x } : {}) }, y: { ...x.y, ...(ax.ylog != null ? { log: ax.ylog } : {}), ...(ax.flip != null ? { flip: ax.flip } : {}), ...(ax.y ? { range: ax.y } : {}) }, series: x.kind === "bar" ? x.series : [...x.series, ...data].slice(0, 8) });
  const items = useMemo(() => out?.map(dress), [out, data, ax]), main = items?.find((x) => x.type === "chart");
  const go = (kind) => { setQ(turn(m, q, kind)); setAx({}); }, range = (a, i, v) => { const r = [...(ax[a] || [null, null])]; r[i] = v; setAx({ ...ax, [a]: r.some((x) => x != null) ? r : undefined }); };
  const read = async (f) => { try { setData([...data, ...parse(await f.text(), f.name)].slice(0, 6)); } catch (e) { toast(e.message); } };
  const keep = () => post(`${of(pid)}/keep`, { items }).then(() => { setDone(true); toast("已放进报告，在“汇总”里能看到", "ok"); }).catch((e) => toast(e.message));
  const full = async () => { if (!main?.note?.includes("存 CSV 时是全部")) return null; const r = await post(`${of(pid)}/plot`, { plot: q, full: true }).catch(() => null); return r && dress(r.items.find((x) => x.type === "chart")); };
  const front = () => post(`${of(pid)}/plot`, { plot: { kind: "area", at } }).then((r) => { const t = r.items[0], c = t.columns.findIndex((x) => x.startsWith("沿 x")), v = t.rows.at(-1)[c]; if (v) up({ A: +v.toPrecision(5) }); }).catch((e) => toast(e.message));
  const cloud = !two && k === "xy" && at.some((a) => a.faces || a.slice), group = (t, G) => { const l = Object.entries(G).filter(([x]) => m.kinds.includes(x)); return l.length > 0 && <><h3>{t}</h3><div className="kinds">{l.map(([x, y]) => <button key={x} className={k === x ? "on" : ""} aria-pressed={k === x} onClick={() => k !== x && go(x)}>{y}</button>)}</div></>; };
  const field = !["fft", "flux", "force", "area", "section"].includes(k);
  return <div className="over plots">{head}<div className="plots-in"><aside className="plots-set">
    <div className="plots-kind">{group("曲线", CURVES)}{group("报表", TABLES)}</div>
    {field && <Fold title="物理量" open right={<AddFormula onClick={() => setDlg(true)} onRef={m.ref && !m.ref.U ? () => setRef(true) : null} />}><FieldPick m={m} value={q.field} onChange={(f) => { up({ field: f }); setAx({ ...ax, title: undefined, y: undefined, flip: undefined }); }} only={k === "volume" || k === "along" ? (x) => !x.surface : null} /><RefLine m={m} field={q.field} onClick={() => setRef(true)} /></Fold>}
    {k === "fft" && <Fold title="信号" open><select className="wide" aria-label="监测曲线" value={q.signal || ""} onChange={(e) => up({ signal: e.target.value || undefined })}><option value="">选一条监测曲线…</option>{m.signals.map((s) => <option key={s.key} value={s.key}>{s.label}</option>)}</select><div className="row val"><span>从什么时刻开始</span><span className="grow" /><Num value={q.start} placeholder="自动" onCommit={(v) => up({ start: v })} /><i className="unit">s</i></div><Toggle on={q.psd} onChange={(x) => up({ psd: x || undefined })}>功率谱密度</Toggle></Fold>}
    {CAN[k] && k !== "surface" && <Fold title="位置" open right={<Menu right button={(f) => <Icon icon={Plus} size={14} title="加位置" onClick={f} />}>{CAN[k].map((x) => { const [t, I] = PLACES[x]; return <button key={x} onClick={() => up({ at: [...at, make(m, x)] })}><I size={14} />{t}</button>; })}</Menu>}>{at.map((a, i) => <Place key={i} a={a} m={m} onChange={(x) => up({ at: x ? at.map((y, j) => (j === i ? x : y)) : at.filter((_, j) => j !== i) })} />)}{!at.length && <p className="mute sm">点右上角的加号，选一个位置</p>}</Fold>}
    {["surface", "flux", "force", "area"].includes(k) && <Fold title="面" open><Faces m={m} at={at} onChange={(x) => up({ at: x })} hint={{ flux: "没有选，算全部进出口", force: "没有选，算全部壁面", area: "没有选，算全部面", surface: "" }[k]} /></Fold>}
    {k === "surface" && <Fold title="切面和线" open={at.some((a) => !a.faces)} right={<Menu right button={(f) => <Icon icon={Plus} size={14} title="加位置" onClick={f} />}>{CAN.surface.map((x) => { const [t, I] = PLACES[x]; return <button key={x} onClick={() => up({ at: x === "line" ? [make(m, x)] : [...at.filter((a) => !a.line), make(m, x)] })}><I size={14} />{x === "iso" && two ? "等值线" : t}</button>; })}</Menu>}>{at.map((a, i) => !a.faces && <Place key={i} a={a} m={m} onChange={(x) => up({ at: x ? at.map((y, j) => (j === i ? x : y)) : at.filter((_, j) => j !== i) })} />)}</Fold>}
    {k === "xy" && <Fold title="横坐标" open><select className="wide" aria-label="横坐标" value={Array.isArray(q.x) ? "dir" : q.x && !["x", "y", "z", "s", "r", "angle"].includes(q.x) ? "field" : q.x || ""} onChange={(e) => { const v = e.target.value; up({ x: v === "dir" ? [1, 1, 0] : v === "field" ? m.default : v || undefined }); setAx({ ...ax, x: undefined }); }}><option value="">自动</option><option value="x">X 坐标</option><option value="y">Y 坐标</option>{!two && <option value="z">Z 坐标</option>}<option value="s">沿线长度</option><option value="r">到中心的距离</option><option value="angle">绕中心的角度</option><option value="dir">沿一个方向</option><option value="field">另一个物理量</option></select>
      {Array.isArray(q.x) && <div className="row val"><span>方向</span><span className="grow" /><Vec v={q.x} n={two ? 2 : 3} onChange={(v) => up({ x: v })} /></div>}
      {(q.x === "r" || q.x === "angle") && <><div className="row val"><span>中心</span><span className="grow" />{q.center ? <Vec v={q.center} n={two ? 2 : 3} onChange={(v) => up({ center: v })} /> : <button className="link" onClick={() => up({ center: mid(m) })}>自动，改成指定</button>}</div>{!two && <div className="row val"><span>转轴</span><span className="grow" /><Seg small value={q.axis || "z"} items={[["x", "x"], ["y", "y"], ["z", "z"]]} onChange={(x) => up({ axis: x })} /></div>}</>}
      {q.x && !Array.isArray(q.x) && !["x", "y", "z", "s", "r", "angle"].includes(q.x) && <FieldPick m={m} name="横坐标的量" value={q.x} onChange={(f) => up({ x: f })} />}
      {cloud && <><Toggle on={!!q.bins} onChange={(x) => up({ bins: x ? 40 : undefined, band: undefined })}>分段取平均</Toggle>{q.bins && <><div className="row val"><span>段数</span><span className="grow" /><Num value={q.bins} onCommit={(v) => up({ bins: Math.max(2, Math.round(v)) })} /></div><Toggle on={q.band} onChange={(x) => up({ band: x || undefined })}>画出每段的最大最小</Toggle></>}</>}</Fold>}
    {k === "along" && <Fold title="截面" open><div className="row val"><span>沿着</span><span className="grow" /><Seg small value={q.axis || "x"} items={[["x", "x"], ["y", "y"], ...(two ? [] : [["z", "z"]])]} onChange={(x) => up({ axis: x })} /></div><div className="row val"><span>截面个数</span><span className="grow" /><Num value={q.n || 40} onCommit={(v) => up({ n: Math.min(400, Math.max(2, Math.round(v))) })} /></div>{m.physics !== "structure" && <div className="row val"><span>平均方式</span><span className="grow" /><Seg small value={q.weight || "area"} items={[["area", "面积"], ["mass", "质量流量"]]} onChange={(x) => up({ weight: x })} /></div>}<Toggle on={q.band} onChange={(x) => up({ band: x || undefined })}>画出每个截面的最大最小</Toggle></Fold>}
    {k === "hist" && <Fold title="分段" open><div className="row val"><span>段数</span><span className="grow" /><Num value={q.bins || 30} onCommit={(v) => up({ bins: Math.min(200, Math.max(2, Math.round(v))) })} /></div></Fold>}
    {k === "time" && !at.every((a) => a.point) && <Fold title="取什么" open><select className="wide" aria-label="统计方式" value={q.stat || "mean"} onChange={(e) => up({ stat: e.target.value })}>{[["mean", "平均"], ["mass_mean", "质量加权平均"], ["max", "最大"], ["min", "最小"], ["std", "标准差"], ["integral", "积分"], ["mass_flow", "质量流量"], ["volume_flow", "体积流量"]].map(([x, t]) => <option key={x} value={x}>{t}</option>)}</select></Fold>}
    {k === "volume" && m.parts.length > 1 && <Fold title="部件" open><select className="wide" aria-label="部件" value={q.part || ""} onChange={(e) => up({ part: e.target.value || undefined })}><option value="">全部</option>{m.parts.map((p) => <option key={p.name}>{p.name}</option>)}</select></Fold>}
    {k === "force" && <Fold title="力系数" open><div className="row val"><span>参考速度</span><span className="grow" /><Num value={q.U ?? (m.ref.U || undefined)} placeholder="—" onCommit={(v) => up({ U: v })} /><i className="unit">m/s</i></div><div className="row val"><span>参考密度</span><span className="grow" /><Num value={q.rho ?? m.ref.rho} placeholder="—" digits={5} onCommit={(v) => up({ rho: v })} /><i className="unit">kg/m³</i></div><div className="row val"><span>参考面积</span><span className="grow" /><Num value={q.A} placeholder="没填" onCommit={(v) => up({ A: v })} /><i className="unit">{m.dim === "2d" ? "m²/m" : "m²"}</i></div>{m.kinds.includes("area") && <button className="link" onClick={front}>用沿 x 方向的迎风面积</button>}<div className="row val"><span>力矩中心</span><span className="grow" /><Vec v={q.center || [0, 0, 0]} n={two ? 2 : 3} onChange={(v) => up({ center: v })} /></div></Fold>}
    {n > 1 && k !== "time" && k !== "fft" && <Fold title={m.transient || m.physics === "openfoam" ? "时刻" : "帧"} open={!!q.frames} right={(k === "xy" || k === "along") && <Icon icon={Plus} size={14} title="再加一个时刻" onClick={() => up({ frames: [...(q.frames || [m.start]), Math.max(0, (q.frames || [m.start]).at(-1) - Math.max(1, Math.round(n / 5)))] })} />}>{(q.frames || [m.start]).map((f, i, l) => <div className="row val" key={i}><input type="range" min={0} max={n - 1} value={f} onChange={(e) => up({ frames: l.map((x, j) => (j === i ? +e.target.value : x)) })} /><span className="num sm nowrap">{m.frames[f]?.label}</span>{l.length > 1 && <Icon icon={X} size={13} title="去掉" onClick={() => up({ frames: l.filter((_, j) => j !== i) })} />}</div>)}</Fold>}
    {main && main.kind !== "bar" && <Fold title="对比数据" open={data.length > 0}>{data.map((s, i) => <div className="row0" key={i}><span className="grow nm">{s.name}</span><span className="mute sm">{s.x.length} 个点</span><Icon icon={X} size={13} title="去掉" onClick={() => setData(data.filter((_, j) => j !== i))} /></div>)}<input ref={file} type="file" accept=".csv,.txt,.dat,.tsv,.xy" hidden onChange={(e) => { const f = e.target.files[0]; e.target.value = ""; if (f) read(f); }} /><Btn small icon={FileUp} onClick={() => file.current.click()}>导入实验或别处的数据</Btn><p className="mute sm">两列的 CSV 或文本：横坐标，数值</p></Fold>}
    {main && main.kind !== "bar" && <Fold title="坐标轴"><Toggle on={main.x.log} onChange={(x) => setAx({ ...ax, xlog: x || undefined })}>横轴用对数</Toggle><Toggle on={main.y.log} onChange={(x) => setAx({ ...ax, ylog: x })}>纵轴用对数</Toggle><Toggle on={main.y.flip} onChange={(x) => setAx({ ...ax, flip: x })}>纵轴上下颠倒</Toggle>{["x", "y"].map((a) => <div className="row val" key={a}><span>{a === "x" ? "横轴范围" : "纵轴范围"}</span><span className="grow" /><span className="vec"><Num value={ax[a]?.[0]} placeholder="自动" onCommit={(v) => range(a, 0, v)} /><Num value={ax[a]?.[1]} placeholder="自动" onCommit={(v) => range(a, 1, v)} /></span></div>)}{(ax.x || ax.y) && <button className="link" onClick={() => setAx({ ...ax, x: undefined, y: undefined })}>恢复自动范围</button>}</Fold>}
  </aside><div className="plots-out">
    {err && <div className="empty"><b>画不出来</b><p>{err}</p></div>}
    {items?.map((x, i) => <div className={"panel" + (load ? " dim" : "")} key={x.type + i}>{x.type === "chart" ? <Chart spec={x} height={i || items.length > 1 ? 340 : 430} onCsv={full} /> : <><div className="row0"><b className="grow">{x.title}</b><button className="link" onClick={() => save(new Blob([tableCsv(x)], { type: "text/csv" }), clean(x.title) + ".csv")}>存 CSV</button></div><Table t={x} /></>}</div>)}
    {!items && !err && <div className="center"><Spin /></div>}
    {items && <div className="row0"><Btn small main disabled={load || done} onClick={keep}>{done ? "已放进报告" : "放进报告"}</Btn>{main && <input className="grow" aria-label="图的标题" placeholder="图的标题" value={ax.title ?? main.title} onChange={(e) => { setAx({ ...ax, title: e.target.value || undefined }); setDone(false); }} />}{load && <Spin />}</div>}
  </div></div>{dlg && <Formula m={m} pid={pid} onClose={() => setDlg(false)} onDone={(r, f) => { setM((o) => ({ ...o, ...r })); if (f) up({ field: f }); }} />}{refer && <Reference m={m} pid={pid} onClose={() => setRef(false)} onDone={(r) => setM((o) => ({ ...o, ...r }))} />}</div>;
}
