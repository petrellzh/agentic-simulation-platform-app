import { useEffect, useMemo, useRef, useState } from "react";
import { Box, Grid3x3, LineChart, SlidersHorizontal, FileText, Folder, Play, Square, RotateCw, Crosshair, Tag, Scissors, Camera, Eye, EyeOff, X, Maximize, Code2, Download } from "lucide-react";
import { useS, set, act, stop, change, toast } from "../store.js";
import { bin, get, of, OS, save, desktop } from "../api.js";
import { Btn, Chart, dur, Empty, Fold, Guard, Icon, Menu, Num, Seg, size, Spin, Toggle } from "./bits.jsx";
import { Viewer, unpack } from "../view/viewer.js";
import { fmt } from "../lib/chart.js";
import { Editor } from "./Editor.jsx";
import { Progress } from "./Chat.jsx";
import Setup from "./Case.jsx";
import { Pick, Line } from "./Methods.jsx";
import Result from "./Result.jsx";
import { Report, Files } from "./Docs.jsx";
import Steps, { useSteps } from "./Steps.jsx";

const TABS = [["geometry", "几何", Box, "geometry"], ["setup", "设置", SlidersHorizontal, "setup"], ["mesh", "网格", Grid3x3, "mesh"], ["solve", "计算", Play, "solve"], ["result", "结果", LineChart, "solve"], ["report", "报告", FileText], ["files", "文件", Folder]];

export default function Work() {
  const p = useS((s) => s.p), tab = useS((s) => s.tab), busy = useS((s) => s.agent.busy || s.running);
  if (!p) return <main className="work"><div className="center"><Spin big /></div></main>;
  const c = p.case, st = c.status;
  return <main className="work">
    <nav className="tabs">{TABS.map(([k, n, I, step]) => <button key={k} className={tab === k ? "on" : ""} onClick={() => set({ tab: k })}><I size={14} strokeWidth={1.9} />{n}{step && k !== "result" && <i className={"dot " + st[step]} title={{ ok: "完成", stale: "前面改过，需要重做", failed: "没有成功", none: "还没有做" }[st[step]]} />}</button>)}
      <span className="grow" />
      {p.cases.length > 1 && <Menu right button={(t) => <button className="pick" onClick={t}>方案：{p.active === "main" ? "主方案" : p.active}</button>}><div className="pop-list">{p.cases.map((v) => <button key={v.name} disabled={busy} className={v.name === p.active ? "on" : ""} onClick={() => change({ active: v.name })}><b>{v.name === "main" ? "主方案" : v.name}</b><span>{v.status.solve === "ok" ? "已算完" : v.status.solve === "stale" ? "结果需要更新" : "没有结果"}</span></button>)}</div></Menu>}
    </nav>
    <Guard on={p.id + c.name + tab + (c.run?.stamp || "")}>{["geometry", "mesh", "result"].includes(tab) ? <Space key={p.id + c.name} tab={tab} c={c} pid={p.id} busy={busy} /> : tab === "setup" ? <Setup c={c} busy={busy} pid={p.id} key={p.id + c.name} /> : tab === "solve" ? <Solve c={c} busy={busy} pid={p.id} /> : tab === "report" ? <Report c={c} pid={p.id} busy={busy} /> : <Files pid={p.id} />}</Guard>
  </main>;
}

// 几何、网格、结果共用一个三维画布，切换页签不用重新创建
function Space({ tab, c, pid, busy }) {
  const el = useRef(), [v, setV] = useState(null), on = useRef({}), way = useSteps(c, pid), path = tab === "mesh" && (way.live || way.steps.length > 0 || !!c.mesh), drawn = way.steps.some((s) => s.file), ready = tab === "geometry" ? c.geometry : tab === "mesh" ? (way.live ? drawn : c.mesh || drawn) : c.run;
  useEffect(() => { let x; try { x = new Viewer(el.current, { pick: (...a) => on.current.pick?.(...a), hover: (...a) => on.current.hover?.(...a) }); } catch (e) { document.documentElement.toggleAttribute("data-slow", true); toast("这台电脑的三维显示不可用：" + e.message); return; } setV(x); window.__viewer = x; return () => x.dispose(); }, []);
  const props = { v, c, pid, busy, on };
  return <div className={"space" + (path ? " with-steps" : "")}><div className="duo"><div><div className="stage"><div className="canvas" ref={el} style={{ visibility: ready ? "" : "hidden" }} />{v && ready && <Views v={v} c={c} tab={tab} />}
    {!ready && path && way.live && <div className="center"><div className="wait"><Spin /><span>正在读取几何，马上开始划网格</span></div></div>}
    {!ready && !(path && way.live) && <div className="center">{tab === "geometry" ? <Empty icon={Box} title={c.status.geometry === "failed" ? "几何没有建成" : "还没有几何"}>{c.errors.geometry || "在左边说清楚形状和尺寸，或者把 STEP、STL 文件拖进来"}</Empty> : tab === "mesh" ? <Empty icon={Grid3x3} title="还没有网格">{c.errors.mesh || (c.status.setup === "ok" ? "" : "先有几何和设置，才能划网格")}{c.status.setup === "ok" && <Btn main icon={Grid3x3} disabled={busy} onClick={() => remesh(c)}>划分网格</Btn>}</Empty> : <Empty icon={LineChart} title="还没有结果">{c.errors.solve || ""}{c.status.mesh === "ok" && <Btn main icon={Play} disabled={busy} onClick={() => remesh(c, "solve")}>开始计算</Btn>}</Empty>}</div>}
    <div id="overlay" /></div><div id="cast" /></div></div>
    {v && (path ? <Steps {...props} {...way}>{c.mesh && <Mesh {...props} />}</Steps> : ready && (tab === "geometry" ? <Geometry {...props} /> : tab === "mesh" ? <Mesh {...props} /> : <Result {...props} />))}</div>;
}

function Views({ v, c, tab }) {
  const two = c.geometry?.dim !== "3d", [tags, setTags] = useState(true), [ratio, setRatio] = useState(v.ratio), [real, setReal] = useState(!!v.real);
  useEffect(() => { v.on.ratio = setRatio; return () => { v.on.ratio = null; }; }, [v]);
  useEffect(() => { v.setTags(tags && tab === "geometry"); }, [v, tags, tab]);
  const shot = async () => { const dark = document.documentElement.dataset.theme === "dark"; save(await v.shot({ bg: dark ? "#14191a" : "#ffffff", bar: v.legend }), `${{ geometry: "几何", mesh: "网格", result: "结果" }[tab]}.png`); };
  return <div className="views">
    <Icon icon={Maximize} title="适合窗口（双击画面也可以）" onClick={() => v.fit()} />
    {!two && [["iso", "斜"], ["+x", "+x"], ["-x", "−x"], ["+y", "+y"], ["-y", "−y"], ["+z", "+z"], ["-z", "−z"]].map(([k, n]) => <button key={k} className="vbtn" title={k === "iso" ? "斜视图" : `从 ${n} 方向看`} onClick={() => v.view(k)}>{n}</button>)}
    {tab === "geometry" && <Icon icon={Tag} on={tags} title="显示名字" onClick={() => setTags(!tags)} />}
    <Icon icon={Camera} title="保存图片" onClick={shot} />
    {ratio && <button className="vbtn wide" title="区域很细长，放大短边才看得清。点一下切换" onClick={() => { v.setReal(!real); setReal(!real); }}>{real ? "真实比例" : `${ratio.axis === "y" ? "纵向" : "横向"}放大 ${ratio.k} 倍显示`}</button>}
  </div>;
}

// ---------------------------------------------------------------- 几何
function Geometry({ v, c, pid, busy, on }) {
  const g = c.geometry, dark = useS((s) => s.dark), sel = useS((s) => s.sel), [hover, setHover] = useState(null), [hidden, setHidden] = useState(new Set()), [info, setInfo] = useState(null), [cut, setCut] = useState(null), [edit, setEdit] = useState(false), [ok, setOk] = useState(0);
  const dead = useRef(false);
  useEffect(() => { dead.current = false; bin(`${of(pid)}/geometry.bin?v=${g.stamp}`).then((b) => { if (!dead.current) { v.geometry(unpack(b), g, dark); setOk((n) => n + 1); } }).catch((e) => toast(e.message)); return () => { dead.current = true; }; }, [v, pid, g.stamp, dark]);
  useEffect(() => { v.mark(sel, hover?.name, hidden); }, [v, ok, sel, hover, hidden]);
  useEffect(() => { v.setClip(cut, g.bbox); return () => v.setClip(null); }, [v, ok, cut]);
  const pick = (name, more) => { const s = new Set(more ? sel : []); if (sel.has(name) && (more || sel.size === 1)) s.delete(name); else s.add(name); set({ sel: s }); };
  on.current = { pick: (h, e) => { if (!h?.name) { set({ sel: new Set() }); return setInfo(null); } pick(h.name, e.shiftKey || e.metaKey || e.ctrlKey); setInfo(h); set({ face: h.face ?? null }); }, hover: (h) => setHover(h) };
  useEffect(() => () => { on.current = {}; set({ sel: new Set() }); }, []);
  const u = g.unit, two = g.dim !== "3d", names = useMemo(() => { const m = new Map(); for (const f of g.faces) { const q = m.get(f.name) || { name: f.name, n: 0, area: 0, bodies: new Set() }; q.n++; q.area += two ? f.length : f.area; f.bodies.forEach((b) => q.bodies.add(b)); m.set(f.name, q); } return [...m.values()].sort((a, b) => (a.name < b.name ? -1 : 1)); }, [g.stamp]);
  const f = info && sel.has(info.name) && (two ? g.faces.find((x) => x.name === info.name) : g.faces[info.face]) , par = Object.entries(c.params);
  return <><aside className="side">
    <Fold title="部件" open>{g.bodies.map((b) => <div className="row" key={b.name}><b>{b.name}</b><span className="tagk">{b.kind === "fluid" ? "流体" : "固体"}</span><span className="grow" />{b.volume != null && <span className="num mute">{fmt(two ? b.volume / Math.max(b.bbox[1][2] - b.bbox[0][2], 1e-12) : b.volume, 4)} {u}{two ? "²" : "³"}</span>}</div>)}</Fold>
    {par.length > 0 && <Params par={par} busy={busy} />}
    <Fold title={two ? "边" : "面"} open>
      <div className="faces">{names.map((n) => <div key={n.name} className={"row face" + (sel.has(n.name) ? " on" : "")} onMouseEnter={() => setHover({ name: n.name })} onMouseLeave={() => setHover(null)} onClick={(e) => { pick(n.name, e.shiftKey || e.metaKey || e.ctrlKey); setInfo(null); set({ face: null }); }}><i className="sw" style={{ background: v.colors?.[n.name] || "var(--t3)" }} /><span className="nm">{n.name}</span><span className="grow" /><span className="num mute">{fmt(n.area, 3)} {u}{two ? "" : "²"}</span><Icon icon={hidden.has(n.name) ? EyeOff : Eye} size={13} title={hidden.has(n.name) ? "显示" : "隐藏"} onClick={(e) => { e.stopPropagation(); const h = new Set(hidden); h.has(n.name) ? h.delete(n.name) : h.add(n.name); setHidden(h); }} /></div>)}</div>
    </Fold>
    {!two && <Fold title="剖开看" right={cut && <button className="link" onClick={() => setCut(null)}>取消</button>}><Cut value={cut} onChange={setCut} bbox={g.bbox} unit={u} /></Fold>}
    {c.script && <div className="side-foot"><Btn small icon={Code2} onClick={() => setEdit(true)}>几何脚本</Btn></div>}
    {c.inputs.length > 0 && <p className="mute sm pad8">导入的文件：{c.inputs.map((x) => x.name).join("，")}</p>}
    {g.notes?.map((n) => <p key={n} className="mute sm pad8">{n}</p>)}
  </aside>
  {f && <div className="info"><header><b>{f.name}</b><Icon icon={X} size={14} title="关闭" onClick={() => { setInfo(null); set({ sel: new Set() }); }} /></header><dl className="kv num"><div><dt>形状</dt><dd>{{ plane: "平面", cylinder: "圆柱面", cone: "圆锥面", sphere: "球面", torus: "圆环面", line: "直线", circle: "圆弧", mesh: "网格面" }[f.kind] || "曲面"}</dd></div>{f.radius != null && <div><dt>半径</dt><dd>{fmt(f.radius, 5)} {u}</dd></div>}<div><dt>{two ? "长度" : "面积"}</dt><dd>{fmt(two ? f.length : f.area, 5)} {u}{two ? "" : "²"}</dd></div>{f.normal && f.kind === "plane" && <div><dt>法向</dt><dd>({f.normal.map((x) => fmt(Math.abs(x) < 1e-6 ? 0 : x, 3)).join(", ")})</dd></div>}<div><dt>中心</dt><dd>({f.center.slice(0, two ? 2 : 3).map((x) => fmt(Math.abs(x) < 1e-9 ? 0 : x, 4)).join(", ")})</dd></div><div><dt>点击处</dt><dd>({info.point.slice(0, two ? 2 : 3).map((x) => fmt(x, 4)).join(", ")})</dd></div></dl></div>}
  {edit && <Drawer title="几何脚本" onClose={() => setEdit(false)} value={c.script} lang="python" busy={busy} run={(t) => act("geometry", { code: t })} hint={`改完后运行，几何会重新生成。快捷键 ${OS.key} S`} />}</>;
}
function Params({ par, busy }) {
  const [d, setD] = useState({}), n = Object.keys(d).length;
  return <Fold title="参数" open right={n > 0 && <span className="row0"><button className="link mute" onClick={() => setD({})}>还原</button><button className="link" disabled={busy} onClick={async () => { if (await act("geometry", { params: d })) setD({}); }}>应用</button></span>}>{par.map(([k, q]) => <label className="row par" key={k} title={q.lo != null || q.hi != null ? `范围 ${q.lo ?? ""} 到 ${q.hi ?? ""}` : ""}><span>{q.note || k}<i>{k}</i></span><span className="grow" />{typeof q.value === "number" ? <Num className={d[k] != null ? "chg" : ""} value={d[k] ?? q.value} onCommit={(x) => { const y = Math.min(Math.max(x, q.lo ?? -Infinity), q.hi ?? Infinity); if (y !== x) toast(`${q.note || k} 的范围是 ${q.lo ?? ""} 到 ${q.hi ?? ""}`, "info"); setD({ ...d, [k]: y }); }} /> : <input value={d[k] ?? q.value} onChange={(e) => setD({ ...d, [k]: e.target.value })} />}</label>)}</Fold>;
}
export function Cut({ value, onChange, bbox, unit }) {
  const q = value || { axis: 0, at: 0.5, side: 1 }, x = bbox[0][q.axis] + (bbox[1][q.axis] - bbox[0][q.axis]) * q.at;
  return <div className="cut"><div className="row0"><Seg small value={value ? q.axis : null} items={[[0, "x"], [1, "y"], [2, "z"]]} onChange={(a) => onChange({ ...q, axis: a })} /><span className="grow" /><Btn small disabled={!value} onClick={() => onChange({ ...q, side: -q.side })}>换另一半</Btn></div><div className="row0"><input type="range" min={0.001} max={0.999} step={0.001} value={q.at} onChange={(e) => onChange({ ...q, at: +e.target.value })} /><span className="num sm w70 r">{fmt(x, 4)} {unit}</span></div></div>;
}
export function Drawer({ title, value, lang, run, onClose, busy, hint }) {
  const [t, setT] = useState(value || ""), dirty = t !== (value || "");
  return <div className="drawer"><header><b>{title}</b><span className="mute sm">{hint}</span><span className="grow" /><Btn small main icon={Play} disabled={busy || !dirty} onClick={() => run(t)}>{lang === "python" ? "运行" : "保存"}</Btn><Icon icon={X} title="关闭" onClick={() => (!dirty || confirm("改动还没有运行，要放弃吗？")) && onClose()} /></header><Editor value={value || ""} lang={lang} onChange={setT} onSave={(x) => !busy && run(x)} /></div>;
}

// ---------------------------------------------------------------- 网格
// 划网格之前先让用户选工具和网格类型；网格已经划好时，计算就直接开始
const remesh = (c, what = "mesh") => (c.free || (what === "solve" && c.status.mesh === "ok") ? act(what) : set({ dialog: { kind: "mesher", what } }));
function Mesh({ v, c, pid, busy, on }) {
  const m = c.mesh, g = c.geometry, dark = useS((s) => s.dark), two = g.dim !== "3d", first = m.cut ? { ...m.cut, side: m.cut.axis === 1 ? -1 : 1 } : null, [cut, setCut] = useState(first), [want, setWant] = useState(first), [groups, setGroups] = useState([]), [hidden, setHidden] = useState(new Set()), [load, setLoad] = useState(false), pack = useRef(null), seq = useRef(0);
  on.current = {};
  useEffect(() => { const h = setTimeout(() => setWant(cut), 220); return () => clearTimeout(h); }, [cut]);
  useEffect(() => {
    const n = ++seq.current; setLoad(true);
    bin(`${of(pid)}/mesh.bin?v=${m.stamp}` + (want ? `&axis=${want.axis}&at=${want.at}&side=${want.side}` : "")).then((b) => { if (n !== seq.current) return; const first = !pack.current; pack.current = unpack(b); setGroups(pack.current.head.groups); v.mesh(pack.current, dark, hidden); if (first && m.near && !v.moved) v.view("+z", false, m.near); }).catch((e) => n === seq.current && toast(e.message)).finally(() => n === seq.current && setLoad(false));
  }, [v, pid, m.stamp, want]);
  useEffect(() => { if (pack.current) v.mesh(pack.current, dark, hidden); }, [dark, hidden]);
  useEffect(() => () => { seq.current++; }, []);
  const q = c.raw?.mesh?.quality || "medium", mm = c.status.mesh;
  return <aside className="side">
    {mm === "stale" && <p className="outdated">几何或设置改过，这是改之前的网格。</p>}
    {!c.free && m.notes?.map((n) => <p className="outdated" key={n}>{n}</p>)}
    <Fold title="概况" open><dl className="kv num"><div><dt>单元总数</dt><dd>{m.cells?.toLocaleString()}</dd></div>{Object.entries(m.bodies || {}).map(([n, b]) => <Body key={n} n={n} b={b} q={m.quality?.[n]} u={m.unit} many={Object.keys(m.bodies).length > 1} />)}{m.structure && <><div><dt>结构单元</dt><dd>{m.structure.elements.toLocaleString()}（二阶四面体等）</dd></div>{m.structure.nodes && <div><dt>节点</dt><dd>{m.structure.nodes.toLocaleString()}</dd></div>}</>}{m.seconds != null && <div><dt>用时</dt><dd>{dur(m.seconds)}</dd></div>}</dl></Fold>
    {Object.values(m.bodies || {}).some((b) => b.layer_result && Object.keys(b.layer_result).length) && <Fold title="边界层" open><div className="tbl"><table><thead><tr><th>面</th><th className="r">要求</th><th className="r">实际</th></tr></thead><tbody>{Object.entries(m.bodies).flatMap(([, b]) => Object.entries(b.layer_result || {}).map(([f, x]) => <tr key={f}><td>{f}</td><td className="r num">{x.target}</td><td className="r num">{fmt(x.layers, 2)}</td></tr>))}</tbody></table></div></Fold>}
    {!two && <Fold title="剖开看" open right={load ? <Spin /> : cut && <button className="link" onClick={() => setCut(null)}>取消</button>}><Cut value={cut} onChange={setCut} bbox={g.bbox} unit={g.unit} /></Fold>}
    <Fold title={c.free ? "重新生成" : "怎么划"} open>{!c.free && <Way c={c} busy={busy} />}<Btn small wide icon={RotateCw} disabled={busy || c.status.setup !== "ok"} onClick={() => remesh(c)}>重新划网格</Btn></Fold>
    {!two && groups.length > 1 && <Fold title="显示的面">{[...new Set(groups.map((x) => x.name))].map((n) => <div className="row face" key={n} onClick={() => { const h = new Set(hidden); h.has(n) ? h.delete(n) : h.add(n); setHidden(h); }}><span className="nm">{n}</span><span className="grow" />{hidden.has(n) ? <EyeOff size={13} /> : <Eye size={13} />}</div>)}</Fold>}
  </aside>;
}
function Way({ c, busy }) {                                             // 精细程度、方法、尺寸、边界层
  const raw = c.raw || {}, m = raw.mesh || {}, g = c.geometry, two = g.dim !== "3d", flow = raw.physics !== "structure", L = m.layers, own = L && typeof L === "object" && !Array.isArray(L) ? L : typeof L === "number" ? { n: L } : null;
  const put = (d) => !busy && act("setup", { changes: { mesh: d } }), kind = L === false || L === 0 ? "none" : !own ? "" : own.y_plus && !own.n && !own.first ? (own.y_plus <= 5 ? "low" : "high") : "own";
  return <>
    <Seg small value={m.quality || "medium"} items={[["coarse", "粗"], ["medium", "中"], ["fine", "细"]]} onChange={(k) => k !== (m.quality || "medium") && put({ quality: k })} />
    {c.way && <div className="opt"><div className="row val"><span>工具和类型</span><span className="grow" /><button className="link" disabled={busy} onClick={() => remesh(c)}>换一种</button></div><p className="mute sm">{c.way}</p></div>}
    <Line label="整体尺寸" unit={g.unit}><Num value={m.size ?? null} placeholder="自动" disabled={busy} onCommit={(v) => put({ size: v > 0 ? v : null })} />{m.size != null && <button className="link mute" disabled={busy} onClick={() => put({ size: null })}>自动</button>}</Line>
    {flow && <Pick label="边界层" value={kind} auto="" items={[["none", "不加"], ["low", "解析到壁面", "第一层 y+ 约 1，算壁面摩擦和换热用"], ["high", "用壁面函数", "第一层 y+ 约 40，单元少"], ["own", "自己定"]]} busy={busy} onChange={(v) => put({ layers: { "": null, none: false, low: { y_plus: 1 }, high: { y_plus: 40 }, own: { n: 5, ratio: 1.2 } }[v] })} note={kind ? undefined : "层数和厚度按网格尺寸和湍流模型定"} />}
    {flow && kind === "own" && <><Line label="　层数"><Num value={own.n ?? null} placeholder="自动" disabled={busy} onCommit={(v) => put({ layers: { ...own, n: Math.round(v) } })} /></Line><Line label="　第一层厚度" unit={g.unit}><Num value={own.first ?? null} placeholder="自动" disabled={busy} onCommit={(v) => put({ layers: { ...own, first: v > 0 ? v : null } })} /></Line><Line label="　增长率"><Num value={own.ratio ?? null} placeholder="1.2" disabled={busy} onCommit={(v) => put({ layers: { ...own, ratio: v } })} /></Line></>}
  </>;
}
const Body = ({ n, b, q, u, many }) => <>{many && <div className="sub"><dt>{n}</dt><dd>{b.cells?.toLocaleString()}</dd></div>}{b.made && <div><dt>{many ? "　" : ""}方法</dt><dd title={b.note || ""}>{b.made}{/自动换/.test(b.note) ? "（自动换的）" : ""}</dd></div>}{b.note && !/自动换/.test(b.note) && <div><dt>{many ? "　" : ""}要留心</dt><dd className="warn">{b.note}</dd></div>}<div><dt>{many ? "　" : ""}尺寸</dt><dd>{fmt(b.size, 3)} {u}{b.finest ? `，最细 ${fmt(b.finest, 3)}` : ""}</dd></div>{q && <div><dt>{many ? "　" : ""}质量</dt><dd className={q.ok ? "" : "warn"} title={(q.problems || []).join("\n")}>非正交 {fmt(q.max_non_ortho, 2)}°，偏斜 {fmt(q.max_skewness, 2)}</dd></div>}{q?.amiss && <div><dt>{many ? "　" : ""}要留心</dt><dd className="warn">{q.amiss}</dd></div>}</>;

// ---------------------------------------------------------------- 计算
function Solve({ c, busy, pid }) {
  const [h, setH] = useState(null), pr = useS((s) => s.progress), say = useS((s) => s.agent.live?.say || s.say), run = c.run, st = c.status.solve, [log, setLog] = useState(null), [logName, setLogName] = useState("");
  const live = busy && pr, tr = c.spec?.transient;
  useEffect(() => { let off = false; const f = () => get(`${of(pid)}/history`).then((x) => !off && setH(x)).catch(() => {}); f(); if (!busy) return () => { off = true; }; const t = setInterval(f, 2000); return () => { off = true; clearInterval(t); }; }, [pid, busy, run?.stamp, c.name]);
  const charts = h?.charts || [];
  useEffect(() => { if (log === null) return; const f = () => get(`${of(pid)}/log?name=${encodeURIComponent(logName)}`).then(setLog).catch(() => {}); f(); if (!busy) return; const h = setInterval(f, 2500); return () => clearInterval(h); }, [log === null, logName, busy, pid]);
  return <div className="page solve"><div className="solve-head">
    <div><h2>{live ? (pr.stage || "正在计算") : st === "ok" ? "计算完成" : st === "stale" ? "设置或几何改过，结果需要更新" : st === "failed" ? "计算没有完成" : "还没有计算"}</h2>
      <p className="mute sm num">{live ? pr.step ? (tr ? `时刻 ${fmt(pr.time, 4)} s` : `第 ${pr.step} 步`) : say || "正在准备" : run ? [run.app, `${run.cells?.toLocaleString()} 个单元`, `${run.cores} 核`, `用时 ${dur(run.elapsed)}`, run.reason].filter(Boolean).join("，") : c.status.mesh === "ok" ? "网格已经准备好" : "开始计算时会先自动划网格"}</p></div>
    <span className="grow" />
    {busy ? <Btn icon={Square} onClick={stop}>停止</Btn> : <Btn main icon={Play} disabled={c.status.setup !== "ok"} onClick={() => remesh(c, "solve")}>{run ? "重新计算" : "开始计算"}</Btn>}</div>
    {live && <Progress d={pr} />}
    {c.errors.solve && !busy && <div className="note bad"><pre>{c.errors.solve}</pre></div>}
    {c.status.setup_error && c.geometry && <p className="mute sm">{c.status.setup_error}</p>}
    <div className="charts">{charts.map((m) => <Chart key={m.title} spec={m} height={charts[0] === m ? 250 : 210} />)}</div>
    {!charts.length && !busy && !run && <Empty icon={Play} title="开始计算后，这里显示收敛曲线和监测量" />}
    <Fold key={run && !charts.length ? "o" : "c"} title="求解器日志" open={!!run && !!h && !charts.length} right={log?.names?.length > 1 && <select value={log.name} onChange={(e) => setLogName(e.target.value)}>{log.names.map((n) => <option key={n}>{n}</option>)}</select>}><LogBox on={() => setLog((l) => l || { names: [], text: "" })} off={() => setLog(null)} text={log?.text} /></Fold></div>;
}
function LogBox({ on, off, text }) { const el = useRef(); useEffect(() => { on(); return off; }, []); useEffect(() => { if (el.current) el.current.scrollTop = el.current.scrollHeight; }, [text]); return <pre className="log" ref={el}>{text || "没有日志"}</pre>; }
