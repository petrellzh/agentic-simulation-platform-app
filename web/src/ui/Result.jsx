import { useCallback, useEffect, useMemo, useRef, useState } from "react";
import { Film, Play, Pause, Plus, X, Crosshair, Spline, Trash2, Download } from "lucide-react";
import { useS, set, setUi, act, toast } from "../store.js";
import { bin, get, post, of, save } from "../api.js";
import { Btn, Chart, Fold, Icon, Num, Seg, Spin, Table, Toggle } from "./bits.jsx";
import { unpack } from "../view/viewer.js";
import { fmt, ticks, tickText } from "../lib/chart.js";
import { Made } from "./Chat.jsx";
import { film } from "../lib/film.js";
import { AddFormula, FieldPick, Formula, Reference, RefLine, part } from "./Fields.jsx";
import Plots, { remember } from "./Plots.jsx";

const cache = new Map(); let bytes = 0;                               // 播放时不重复取数据
async function fetchView(pid, stamp, q) {
  const k = pid + stamp + JSON.stringify(q);
  if (cache.has(k)) { const v = cache.get(k); cache.delete(k); cache.set(k, v); return unpack(v); }
  const b = await bin(`${of(pid)}/view`, q); cache.set(k, b); bytes += b.byteLength;
  for (const [a, v] of cache) { if (bytes < 4e8) break; cache.delete(a); bytes -= v.byteLength; }
  return unpack(b);
}

export default function Result({ v, c, pid, busy, on }) {
  const dark = useS((s) => s.dark), flow = useS((s) => s.ui.flow), stamp = c.run.stamp;
  const [m, setM] = useState(null), [page, setPage] = useState("view"), [q, setQ] = useState(null), [head, setHead] = useState(null), [load, setLoad] = useState(true), [err, setErr] = useState(null);
  const [range, setRange] = useState(null), [cmap, setCmap] = useState(null), [bands, setBands] = useState(0), [factor, setFactor] = useState(1), [swing, setSwing] = useState(true), [tool, setTool] = useState("probe"), [pins, setPins] = useState([]), [ends, setEnds] = useState([]), [curve, setCurve] = useState(null), [hover, setHover] = useState(null), [play, setPlay] = useState(false), [dlg, setDlg] = useState(false), [refer, setRef] = useState(false), [filming, setFilm] = useState(null), rec = useRef(false);
  const seq = useRef(0), two = m?.dim !== "3d", modal = ["modal", "buckling"].includes(m?.analysis), wave = modal || m?.analysis === "harmonic";
  useEffect(() => { let off; setM(null); setErr(null); get(`${of(pid)}/result?v=${stamp}`).then((r) => { if (off) return; setM(r); setQ({ ...r.views[0]?.q }); setCmap(null); setRange(null); setPins([]); setEnds([]); setCurve(null); v.next = r.views[0] || null; }).catch((e) => !off && setErr(e.message)); return () => { off = true; }; }, [pid, stamp]);
  const show = useCallback((p, colors) => { v.result(p, dark); colors(); }, [v, dark]);
  const key = q && JSON.stringify(q);
  useEffect(() => {
    if (!q || !m) return; const n = ++seq.current; setLoad(true);
    fetchView(pid, `${stamp}/${m.rev}/`, q).then((p) => { if (n !== seq.current) return; v.last = p; setHead(p.head); setErr(null); setPins((x) => (x.length ? [] : x)); }).catch((e) => n === seq.current && setErr(e.message)).finally(() => n === seq.current && setLoad(false));
  }, [key, m]);
  const auto = useMemo(() => head && limits(head, m), [head, m]), lim = range || auto, map = cmap || head?.cmap || "viridis", stops = m?.colormaps[map]?.stops, scale = head?.disp_max ? (head.auto_scale || 1) * factor : 0;
  useEffect(() => { if (!head || !v.last || v.last.head !== head) return; v.color = head.field ? [stops, lim, bands, flow] : null; v.result(v.last, dark); if (v.next) { v.view(v.next.view || (two ? "+z" : "iso"), false, v.next.box); v.next = null; } v.deform(scale, wave && swing); }, [head, dark]);
  useEffect(() => { if (head?.field && v.last?.head === head) v.paint(stops, lim, bands, flow); }, [stops, lim?.[0], lim?.[1], bands, flow]);
  useEffect(() => { if (head) v.deform(scale, wave && swing); }, [scale, swing]);
  useEffect(() => { v.pins([...pins, ...ends.map((p, i) => ({ p, text: i ? "终点" : "起点" }))]); }, [pins, ends, head]);
  useEffect(() => { v.legend = head?.field ? (g, w, h) => drawBar(g, w, h, head, stops, lim, dark) : null; });
  useEffect(() => { v.setPad(head?.field ? 108 : 0); }, [v, !!head?.field]);
  useEffect(() => () => { seq.current++; v.setPad(0); v.legend = null; v.pins([]); on.current = {}; }, []);
  on.current = {
    hover: (h) => setHover(h?.value != null && h.value < 1e29 && h.value === h.value ? h : null),
    pick: (h) => { if (!h?.point) return; if (tool === "line") { const e = ends.length === 2 ? [h.point] : [...ends, h.point]; setEnds(e); if (e.length === 2) draw(e); } else if (h.value === h.value && h.value < 1e29) setPins((x) => [...x.slice(-7), { p: h.shown || h.point, text: `${fmt(h.value, 4)} ${head?.field_unit || ""}`, at: h.point }]); },
  };
  const tidy = (p) => { const L = Math.max(...m.bbox[1].map((x, i) => x - m.bbox[0][i])); return p.slice(0, two ? 2 : 3).map((x) => (Math.abs(x) < 1e-5 * L ? 0 : +x.toPrecision(5))); };
  const along = (e) => ({ kind: "xy", field: q.field, x: "s", at: [{ line: e.map(tidy) }], ...(q.time != null ? { frames: [q.time] } : {}) });
  const draw = (e) => post(`${of(pid)}/plot`, { plot: along(e) }).then((r) => setCurve({ ...r.items[0], title: `${head.label}沿直线的分布`, note: `从 (${tidy(e[0]).join(", ")}) 到 (${tidy(e[1]).join(", ")}) ${m.unit}` })).catch((x) => toast(x.message));
  const n = m?.frames.length || 0, t = q?.time ?? m?.start ?? n - 1;
  useEffect(() => { if (!play || load) return; const h = setTimeout(() => setQ((x) => ({ ...x, time: ((x.time ?? n - 1) + 1) % n })), 90); return () => clearTimeout(h); }, [play, load, key]);
  if (err && !m) return <aside className="side"><p className="outdated">{err}</p></aside>;
  if (!m || !q) return <aside className="side"><div className="center"><Spin /></div></aside>;
  const up = (x) => setQ({ ...q, ...x }), f = m.fields[part(m, q.field)[0]], stale = c.status.solve === "stale";
  const pick = (k) => { setRange(null); setCmap(null); up({ field: k, iso: undefined }); }, grain = Object.entries(m.clouds || {}), cl = q.cloud && (typeof q.cloud === "object" ? q.cloud : { name: q.cloud });
  if (page === "plots") return <Plots key={pid + stamp} m={m} setM={setM} pid={pid} stamp={stamp} head={<Head page={page} setPage={setPage} />} />;
  if (page === "data") return <div className="over"><Head page={page} setPage={setPage} /><Data c={c} m={m} pid={pid} busy={busy} /></div>;
  const ax = q.slices || [], b = m.bbox, sliceOn = !two;
  const record = async () => {                                         // 逐帧画好、截图，再合成视频；色标范围全程不变
    const N = wave ? 32 : n, shots = [], bg = dark ? "#14191a" : "#ffffff", px = Math.min(2, 1920 / v.w), at = { ...q };
    setPlay(false); rec.current = true; setFilm([0, N]); seq.current++;
    try {
      for (let i = 0; i < N && rec.current; i++) {
        if (wave) v.deform(scale * Math.sin((2 * Math.PI * i) / N), false);
        else { const p = await fetchView(pid, `${stamp}/${m.rev}/`, { ...q, time: i }); v.last = p; v.color = p.head.field ? [stops, lim, bands, flow] : null; v.result(p, dark); v.deform(scale, false); }
        const text = m.frames[wave ? t : i]?.label; shots.push(await v.shot({ bg, scale: px, type: "image/jpeg", bar: (g, w, h) => { v.legend?.(g, w, h); g.fillStyle = dark ? "#e7ecec" : "#1b2324"; g.font = "600 15px system-ui, sans-serif"; g.textAlign = "left"; g.textBaseline = "alphabetic"; g.fillText(text || "", 16, h - 18); } })); setFilm([i + 1, N]);
      }
      if (rec.current) { setFilm([N, N]); const all = wave ? [...shots, ...shots, ...shots] : shots, f = await film(all, wave ? 24 : Math.max(5, Math.min(25, n / 7))); save(f.blob, `${head.label || "结果"}.${f.ext}`.replace(/[\\/:*?"<>|]/g, "_")); }
    } catch (e) { toast("没有存成：" + e.message); }
    rec.current = false; setFilm(null); fetchView(pid, `${stamp}/${m.rev}/`, at).then((p) => { v.last = p; setHead(p.head); });
  };
  return <><aside className="side"><Head page={page} setPage={setPage} />
    {stale && <p className="outdated">设置或几何改过，这是改之前的结果。</p>}
    {err && <p className="outdated">{err}</p>}
    <div className="presets">{m.views.map((x) => <button key={x.title} className={JSON.stringify(x.q) === key ? "on" : ""} onClick={() => { setRange(null); setCmap(null); if (JSON.stringify(x.q) === key) v.view(x.view || (two ? "+z" : "iso"), true, x.box); else { v.next = x; setQ({ ...x.q }); } }}>{x.title}</button>)}</div>
    <Fold title="显示什么" open right={load ? <Spin /> : <AddFormula onClick={() => setDlg(true)} onRef={m.ref && !m.ref.U ? () => setRef(true) : null} />}>
      <FieldPick m={m} value={q.field} onChange={pick} none={cl ? "只看颗粒" : null} />
      <RefLine m={m} field={q.field} onClick={() => setRef(true)} />
      <div className="row val"><span>范围</span><span className="grow" /><Num digits={4} value={lim?.[0]} onCommit={(x) => setRange([x, lim[1]])} /><span className="mute">到</span><Num digits={4} value={lim?.[1]} onCommit={(x) => setRange([lim[0], x])} /></div>
      <div className="row0">{range ? <button className="link" onClick={() => setRange(null)}>恢复自动范围</button> : head && <button className="link" onClick={() => setRange(head.range)}>用全部时刻的最大最小</button>}<span className="grow" /><select value={map} onChange={(e) => setCmap(e.target.value)}>{Object.entries(m.colormaps).map(([k, x]) => <option key={k} value={k}>{x.label}</option>)}</select></div>
      <Toggle on={bands > 0} onChange={(x) => setBands(x ? 12 : 0)}>颜色分段</Toggle>
      {m.physics !== "structure" && <Toggle on={!!q.cells} onChange={(x) => up({ cells: x || undefined })}>按单元值显示，不插值</Toggle>}
    </Fold>
    {grain.length > 0 && <Fold title="颗粒" open><select className="wide" aria-label="颗粒群" value={cl?.name || ""} onChange={(e) => up({ cloud: e.target.value ? { name: e.target.value } : undefined, ...(e.target.value || q.field ? {} : { field: m.default }) })}><option value="">不显示</option>{grain.map(([k]) => <option key={k} value={k}>{k}</option>)}</select>{cl && <><div className="row val"><span>颜色</span><span className="grow" /><select aria-label="颗粒的颜色" value={cl.field || head?.cloud?.field || ""} onChange={(e) => { setRange(null); up({ cloud: { name: cl.name, field: e.target.value }, field: undefined }); }}>{Object.entries(m.clouds[cl.name]?.fields || {}).map(([k, x]) => <option key={k} value={k}>{x.label}</option>)}</select></div>{head?.cloud && <p className="mute sm">这个时刻有 {head.cloud.count} 个</p>}</>}</Fold>}
    {m.physics !== "structure" && <Fold title="流线和箭头" open><Toggle on={!!q.stream} onChange={(x) => up({ stream: x ? { n: two ? 40 : 90 } : undefined })}>流线</Toggle>{q.stream && <><label className="row val"><span>条数</span><input type="range" min={10} max={300} step={10} defaultValue={q.stream.n || 60} onPointerUp={(e) => up({ stream: { ...q.stream, n: +e.target.value } })} onKeyUp={(e) => up({ stream: { ...q.stream, n: +e.target.value } })} /></label><Toggle on={flow} onChange={(x) => setUi({ flow: x })}>流动动画</Toggle></>}<Toggle on={!!q.arrows} onChange={(x) => up({ arrows: x ? { n: 320 } : undefined })}>{two ? "速度箭头" : "切面上的速度箭头"}</Toggle></Fold>}
    {sliceOn && <Fold title="切面" open right={<Icon icon={Plus} size={14} title="添加切面" onClick={() => up({ slices: [...ax, { axis: "xyz"[ax.length % 3] }], faces: q.faces === undefined ? "none" : q.faces })} />}>{ax.map((s, i) => <Slice key={i} s={s} b={b} unit={m.unit} onChange={(x) => up({ slices: x ? ax.map((y, j) => (j === i ? x : y)) : ax.filter((_, j) => j !== i) })} />)}{!ax.length && <p className="mute sm">没有切面</p>}</Fold>}
    {!two && <Fold title="表面"><Seg small value={Array.isArray(q.faces) ? "some" : q.faces || "walls"} items={[["walls", "壁面"], ["all", "全部"], ["none", "不显示"], ...(Array.isArray(q.faces) ? [["some", "选定"]] : [])]} onChange={(k) => k !== "some" && up({ faces: k, opacity: k === "none" ? undefined : q.opacity })} /><label className="row val"><span>不透明度</span><input type="range" min={0.05} max={1} step={0.05} value={q.opacity ?? head?.opacity ?? 1} onChange={(e) => up({ opacity: +e.target.value })} /></label><div className="faces">{Object.keys(m.faces).map((n) => { const on1 = Array.isArray(q.faces) && q.faces.includes(n); return <label className="row face" key={n}><input type="checkbox" checked={on1} onChange={() => { const l = Array.isArray(q.faces) ? q.faces : []; const x = on1 ? l.filter((y) => y !== n) : [...l, n]; up({ faces: x.length ? x : "none" }); }} /><span className="nm">{n}</span></label>; })}</div></Fold>}
    {!f?.surface && <Fold title="等值面">{(q.iso || []).map((s, i) => <div className="row0" key={i}><Num value={s.value} onCommit={(x) => up({ iso: q.iso.map((y, j) => (j === i ? { ...y, value: x } : y)) })} /><span className="mute sm">{head?.field_unit}</span><span className="grow" /><Icon icon={X} size={13} title="去掉" onClick={() => up({ iso: q.iso.filter((_, j) => j !== i) })} /></div>)}<Btn small icon={Plus} onClick={() => up({ iso: [...(q.iso || []), { field: q.field, value: lim ? +((lim[0] + lim[1]) / 2).toPrecision(3) : 0 }] })}>{two ? "添加等值线" : "添加等值面"}</Btn></Fold>}
    {head?.disp_max > 0 && <Fold title="变形" open><label className="row val"><span>{modal ? "幅度" : "放大"}</span><input type="range" min={0} max={3} step={0.05} value={factor} onChange={(e) => setFactor(+e.target.value)} />{!modal && <b className="num sm">{fmt(scale, 3)} 倍</b>}</label><div className="row0"><button className="link" onClick={() => setFactor(0)}>不变形</button>{!modal && <button className="link" onClick={() => setFactor(1 / (head.auto_scale || 1))}>真实比例</button>}<button className="link" onClick={() => setFactor(1)}>{modal ? "恢复" : "自动放大"}</button></div>{wave && <Toggle on={swing} onChange={setSwing}>来回摆动</Toggle>}</Fold>}
    <Fold title="取值" open><Seg small value={tool} items={[["probe", "点取数值"], ["line", "画线取分布"]]} onChange={(k) => { setTool(k); setEnds([]); }} /><p className="mute sm">{tool === "probe" ? "在画面上点一下，读出那里的数值" : ends.length === 1 ? "再点一下终点" : "在画面上依次点起点和终点"}</p>{pins.length > 0 && <>{pins.map((x, i) => <div className="row num sm" key={i}><b>{x.text}</b><span className="grow" /><span className="mute">({x.at.slice(0, two ? 2 : 3).map((y) => fmt(Math.abs(y) < 1e-9 ? 0 : y, 4)).join(", ")})</span></div>)}<button className="link" onClick={() => setPins([])}>清除标记</button></>}</Fold>
  </aside>
  {dlg && <Formula m={m} pid={pid} onClose={() => setDlg(false)} onDone={(r, k) => { setM((o) => ({ ...o, ...r })); if (k) pick(k); }} />}
  {refer && <Reference m={m} pid={pid} onClose={() => setRef(false)} onDone={(r) => { setRange(null); setM((o) => ({ ...o, ...r })); }} />}
  {head?.field && lim && <Bar head={head} stops={stops} lim={lim} />}
  {(n > 1 || wave) && !filming && <div className="timebar">{n > 1 && <><Icon icon={play ? Pause : Play} title={play ? "暂停" : "播放"} onClick={() => setPlay(!play)} /><input type="range" min={0} max={n - 1} value={t} onChange={(e) => { setPlay(false); up({ time: +e.target.value }); }} /></>}<span className="num sm">{m.frames[t]?.label}</span>{(m.transient || wave) && <Icon icon={Film} title="存成视频" onClick={record} />}</div>}
  {filming && <div className="timebar"><Spin /><span className="grow">{filming[0] < filming[1] ? `正在画第 ${filming[0] + 1} / ${filming[1]} 帧` : "正在合成视频"}</span><button className="link" onClick={() => { rec.current = false; }}>取消</button></div>}
  {hover && !play && <div className="tip num" style={{ left: hover.x + 14, top: hover.y + 14 }}><b>{fmt(hover.value, 4)} {head?.field_unit}</b><span>{hover.name}</span></div>}
  {curve && <div className="float"><header><span className="grow" /><Icon icon={X} title="关闭" onClick={() => { setCurve(null); setEnds([]); }} /></header><Chart spec={curve} height={210} /><button className="link" onClick={() => { remember(pid, { q: along(ends), ax: {} }); setCurve(null); setPage("plots"); }}>在“曲线和报表”里打开</button></div>}
  {head?.notes?.length > 0 && <div className="hint">{head.notes.join("；")}</div>}</>;
}
const Head = ({ page, setPage }) => <div className="side-top"><Seg value={page} items={[["view", "三维图"], ["plots", "曲线和报表"], ["data", "汇总"]]} onChange={setPage} /></div>;

function Slice({ s, b, unit, onChange }) {
  const k = "xyz".indexOf(s.axis), mid = (b[0][k] + b[1][k]) / 2, [at, setAt] = useState(s.at ?? mid);
  useEffect(() => setAt(s.at ?? mid), [s]);
  if (k < 0) return null;
  const done = () => at !== (s.at ?? mid) && onChange({ ...s, at });
  return <div className="cut"><div className="row0"><Seg small value={s.axis} items={[["x", "x"], ["y", "y"], ["z", "z"]]} onChange={(a) => onChange({ axis: a })} /><Num value={at} onCommit={(x) => onChange({ ...s, at: Math.min(Math.max(x, b[0][k]), b[1][k]) })} /><span className="mute sm">{unit}</span><span className="grow" /><Icon icon={X} size={13} title="去掉切面" onClick={() => onChange(null)} /></div><input type="range" min={b[0][k]} max={b[1][k]} step={(b[1][k] - b[0][k]) / 400} value={at} onChange={(e) => setAt(+(+e.target.value).toPrecision(5))} onPointerUp={done} onKeyUp={done} /></div>;
}

function limits(h, m) {                                                // 自动范围：去掉个别极端值（大部分地方只有舍入误差时不去），正负量以零为中心
  let [lo, hi] = (m?.transient ? h.range : h.shown) || [0, 1]; const [a, b] = h.robust || [lo, hi];
  if (b - a > 1e-6 * (hi - lo) && hi - lo > 2.2 * (b - a)) { const d = 0.05 * (b - a); lo = Math.max(lo, a - d); hi = Math.min(hi, b + d); }
  if (lo > 0 && lo < 0.02 * hi || lo < 0 && -lo < 1e-5 * hi) lo = 0;
  if (h.cmap === "diverging") { const x = Math.max(Math.abs(lo), Math.abs(hi)); lo = -x; hi = x; }
  return hi - lo > 1e-6 * Math.max(Math.abs(lo), Math.abs(hi)) ? [lo, hi] : [lo - (Math.abs(lo) || 1) * 1e-3, hi + (Math.abs(hi) || 1) * 1e-3];      // 处处一样，只差在舍入：不把舍入误差画成颜色
}
function Bar({ head, stops, lim }) {
  const t = ticks(lim[0], lim[1], 6), L = tickText(t);
  return <div className="cbar num"><p>{head.label}</p><div className="cbar-b"><i style={{ background: `linear-gradient(to top, ${stops.join(",")})` }} /><div>{t.map((x, i) => <span key={x} style={{ bottom: `${(100 * (x - lim[0])) / (lim[1] - lim[0])}%` }}>{L[i]}</span>)}</div></div><p className="mute">{head.field_unit}</p></div>;
}
function drawBar(g, w, h, head, stops, lim, dark) {                    // 存图时画在右边
  const H = Math.min(h * 0.5, 260), x = w - 86, y = (h - H) / 2, ink = dark ? "#e9edec" : "#15191a", q = g.createLinearGradient(0, y + H, 0, y);
  stops.forEach((s, i) => q.addColorStop(i / (stops.length - 1), s)); g.fillStyle = q; g.fillRect(x, y, 14, H); g.fillStyle = ink; g.font = '12px -apple-system, "PingFang SC", sans-serif'; g.textBaseline = "middle";
  const T = ticks(lim[0], lim[1], 6), L = tickText(T); T.forEach((t, i) => g.fillText(L[i], x + 20, y + H - (H * (t - lim[0])) / (lim[1] - lim[0])));
  g.textAlign = "right"; g.fillText(head.label + (head.field_unit ? ` ${head.field_unit}` : ""), w - 14, y - 18); g.textAlign = "left";
}

function Data({ c, m, pid, busy }) {
  const s = m.summary, extra = [...c.compare, ...c.charts, ...c.pictures], drop = (q) => post(`${of(pid)}/forget`, { title: q.title }).catch((e) => toast(e.message));
  return <div className="data"><p className="mute sm">{s.time}</p>
    <div className="tiles">{s.key.map((k) => <div className="tile" key={k.label}><span>{k.label}</span><b className="num">{k.text}<i>{k.unit}</i></b>{k.note && <p className="mute sm">{k.note}</p>}</div>)}</div>
    {s.warnings.length > 0 && <div className="warns big">{s.warnings.map((w) => <p key={w}>{w}</p>)}</div>}
    {extra.length > 0 && <section><h3>分析</h3><div className="grid2">{extra.map((q) => <div className="panel" key={q.type + q.title}><Icon className="del" icon={Trash2} size={13} title="从报告里去掉" disabled={busy} onClick={() => drop(q)} /><Made c={q} pid={pid} /></div>)}</div></section>}
    <section><h3>数据</h3><div className="grid2">{s.tables.map((t) => <div className="panel" key={t.title}><b>{t.title}</b><Table t={t} /></div>)}</div></section></div>;
}
