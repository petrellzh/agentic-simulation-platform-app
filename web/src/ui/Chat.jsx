import { memo, useEffect, useLayoutEffect, useMemo, useRef, useState } from "react";
import { ArrowUp, Box, Brain, Check, ChevronRight, CircleAlert, CircleHelp, Code2, FileText, FolderSearch, Grid3x3, Image as Img, Info, Layers, LineChart, Mic as MicIcon, Paperclip, Play, Search, SlidersHorizontal, Square, X, BookOpen, GitBranch, RotateCw, Settings, FileUp, Hand, Eye, MousePointer2 } from "lucide-react";
import { useS, set, send, stop, answer, resume, addFiles, importFiles, dropFile, setUi, mode as mode_, toast } from "../store.js";
import { desktop, file } from "../api.js";
import { Voice, join } from "../lib/voice.js";
import { Btn, Chart, CopyBtn, Icon, Md, Menu, Spin, Table, dur, size } from "./bits.jsx";
import { Code } from "./Editor.jsx";

export const TOOL = {
  geometry: ["建立几何", Box], confirm: ["请你确认", Check], setup: ["仿真设置", SlidersHorizontal], mesh: ["划分网格", Grid3x3], solve: ["求解", Play], results: ["读取结果", LineChart], look: ["查看", Eye], python: ["分析数据", Code2], study: ["对比计算", Layers],
  new_case: ["新建方案", GitBranch], use_case: ["切换方案", GitBranch], files: ["查看文件", FolderSearch], tutorial: ["查阅官方算例", Search], report: ["生成报告", FileText], ask_user: ["提问", CircleHelp], read_guide: ["查阅说明", BookOpen],
};
const IDEAS = ["直径 10 cm 的圆柱在 Re=100 的来流里，阻力系数多大？看看涡街", "芯片 20×20 mm 发热 30 W，配一个 9 片翅片的铝散热器，风速 3 m/s，芯片会到多少度？", "长 200 mm、10×20 mm 的钢悬臂梁，端部受 500 N，最大应力和变形多大？", "NACA0012 翼型，风速 30 m/s，画出 0 到 12 度攻角的升力曲线"];

export default function Chat() {
  const pid = useS((s) => s.pid), msgs = useS((s) => s.msgs), agent = useS((s) => s.agent), running = useS((s) => s.running), p = useS((s) => s.p), w = useS((s) => s.ui.chat);
  const box = useRef(), stick = useRef(true), top = useRef(0), [drag, setDrag] = useState(false), end = () => { const e = box.current; if (stick.current && e) { e.scrollTop = e.scrollHeight; top.current = e.scrollTop; } };
  const rows = useMemo(() => arrange(msgs), [msgs]);
  useLayoutEffect(end, [msgs, agent, running]);
  useEffect(() => { stick.current = true; end(); const o = new ResizeObserver(end); o.observe(box.current); for (const e of box.current.children) o.observe(e); const m = new MutationObserver((l) => l.forEach((x) => x.addedNodes.forEach((n) => n.nodeType === 1 && o.observe(n)))); m.observe(box.current, { childList: true }); return () => { o.disconnect(); m.disconnect(); }; }, [pid]);
  const drop = (e) => { e.preventDefault(); setDrag(false); const f = [...(e.dataTransfer?.files || [])]; if (f.length) addFiles(f); };
  const last = msgs.at(-1), halted = !agent.busy && !running && last && (last.role === "note" ? ["error", "stopped", "info"].includes(last.kind) : last.role === "tool" && !last.results.some((r) => r.ui?.ask));
  return (
    <section className={"chat" + (drag ? " drag" : "")} style={{ width: w }} onDragOver={(e) => { e.preventDefault(); setDrag(true); }} onDragLeave={(e) => !e.currentTarget.contains(e.relatedTarget) && setDrag(false)} onDrop={drop}>
      <div className="chat-list" ref={box} onScroll={(e) => { const t = e.currentTarget; if (t.scrollHeight - t.scrollTop - t.clientHeight < 60) stick.current = true; else if (t.scrollTop < top.current - 2) stick.current = false; top.current = t.scrollTop; }}>
        {p && !msgs.length && !agent.busy && <Hello />}
        {rows.map((r) => <Row key={r.k} r={r} pid={pid} />)}
        {(agent.busy || running) && <Live agent={agent} running={running} />}
        {agent.pending && <Approve q={agent.pending} />}
        {halted && <div className="again"><Btn small icon={RotateCw} onClick={() => resume()}>{last.kind === "error" ? "重试" : "继续"}</Btn>{["auth", "quota"].includes(last.code) && <Btn small icon={Settings} onClick={() => set({ dialog: { kind: "settings", page: "llm" } })}>检查大模型设置</Btn>}</div>}
      </div>
      <Composer />
      {drag && <div className="dropzone"><FileUp size={28} strokeWidth={1.4} /><b>松开鼠标导入</b><span>STEP、IGES、STL、OBJ、图片、表格、文本都可以</span></div>}
    </section>
  );
}

function Hello() {
  return <div className="hello"><h3>想仿真什么？</h3><p>用自己的话说清楚形状、尺寸和工况，或者把几何文件拖进来。没说的部分我会按常见做法假设，并告诉你。</p><div className="ideas">{IDEAS.map((t) => <button key={t} onClick={() => send(t)}>{t}</button>)}</div></div>;
}

function arrange(msgs) {                                              // 把工具调用和它的结果配成一张卡片
  const out = [], res = new Map();
  for (const m of msgs) if (m?.role === "tool") for (const r of m.results) res.set(r.id, r);
  msgs.forEach((m, i) => {
    if (!m || m.role === "tool" || m.auto) return;
    if (m.role === "assistant") m.blocks.forEach((b, j) => { if (b.type === "tool") { const r = res.get(b.id); if (r) out.push({ k: `${i}.${j}`, type: "tool", call: b, res: r }); } else if (b.text?.trim()) out.push({ k: `${i}.${j}`, type: b.type, text: b.text }); });
    else out.push({ k: `${i}`, type: m.role, m });
  });
  return out;
}

const Row = memo(function Row({ r, pid }) {
  if (r.type === "text") return <div className="say"><Md text={r.text} /></div>;
  if (r.type === "think") return <Think text={r.text} />;
  if (r.type === "tool") return <Card call={r.call} res={r.res} pid={pid} />;
  if (r.type === "user") return <div className="me"><p>{r.m.text}</p>{(r.m.files?.length > 0 || r.m.picked) && <div className="me-files">{r.m.picked?.names.map((n) => <span key={"p" + n}><MousePointer2 size={11} />{n}</span>)}{(r.m.files || []).map((f) => <span key={f}><Paperclip size={11} />{f}</span>)}</div>}</div>;
  if (r.type === "compact") return <Fold2 icon={Info} text="对话较长，已经整理了前面的内容"><Md text={r.m.text} className="sm" /></Fold2>;
  return <Note m={r.m} />;
}, (a, b) => a.pid === b.pid && (a.r === b.r || (a.r.k === b.r.k && a.r.text === b.r.text && a.r.res === b.r.res && a.r.m === b.r.m && a.r.call === b.r.call)));

function Think({ text, live }) {
  const [open, setOpen] = useState(false), t = text.trim(), tail = t.split("\n").filter(Boolean).at(-1) || "";
  return <div className={"think" + (open ? " open" : "")}><button onClick={() => setOpen(!open)}><Brain size={13} /><span>{live ? tail.slice(-90) || "正在思考" : "思考过程"}</span><ChevronRight size={13} className="chev" /></button>{open && <pre>{t}</pre>}</div>;
}
function Fold2({ icon: I, text, children }) {
  const [open, setOpen] = useState(false);
  return <div className={"think" + (open ? " open" : "")}><button onClick={() => setOpen(!open)}><I size={13} /><span>{text}</span><ChevronRight size={13} className="chev" /></button>{open && <div className="think-in">{children}</div>}</div>;
}
function Note({ m }) {
  if (m.kind === "error" || m.kind === "manual-error") return <div className="note bad"><CircleAlert size={14} /><div>{m.kind === "manual-error" && <b>{m.text}没有完成</b>}<pre>{m.kind === "manual-error" ? m.detail : m.text}</pre></div></div>;
  if (m.kind === "example") return <div className="note ex"><b>{m.text}</b><Md text={m.detail} />{m.ui?.ask?.length > 0 && <div className="ideas">{m.ui.ask.map((t) => <button key={t} onClick={() => send(t)}>{t}</button>)}</div>}</div>;
  if (m.kind === "manual") return <Fold2 icon={Hand} text={`你${m.text === "求解" ? "运行了求解" : m.text}${m.ui?.line ? "：" + m.ui.line : ""}`}><pre>{m.detail}</pre></Fold2>;
  return <div className="note"><Info size={14} /><span>{m.text}</span></div>;
}

const lang = { code: "python", geometry: "python" };
function Args({ name, args }) {
  if (!args) return null;
  const { code, settings, changes, ...rest } = args;
  return <>{code && <Code text={code} lang="python" />}{(settings || changes) && <Code text={yaml(settings || changes)} lang="yaml" />}{Object.keys(rest).length > 0 && <Code text={yaml(rest)} lang="yaml" />}</>;
}
export function yaml(o, d = 0) {                                       // 只用来显示
  const p = "  ".repeat(d), one = (v) => (Array.isArray(v) && v.every((x) => typeof x !== "object" || x === null) ? `[${v.join(", ")}]` : typeof v === "string" ? (v.includes("\n") ? "|\n" + v.split("\n").map((l) => p + "  " + l).join("\n") : v) : String(v));
  if (Array.isArray(o)) return o.map((v) => p + "- " + (v && typeof v === "object" && !Array.isArray(v) ? yaml(v, d + 1).trimStart() : one(v))).join("\n");
  return Object.entries(o).map(([k, v]) => p + k + ":" + (v && typeof v === "object" && !(Array.isArray(v) && one(v)[0] === "[") ? (Object.keys(v).length ? "\n" + yaml(v, d + 1) : " {}") : " " + one(v))).join("\n");
}

function Card({ call, res, pid }) {
  const [open, setOpen] = useState(false), [t, I] = TOOL[res.name] || [res.name, Code2], u = res.ui || {};
  const shots = (u.images || []).slice(0, 4), charts = u.charts || [];
  if (u.ask) return <Ask q={u.ask} id={call.id} />;
  return <div className={"card" + (res.error ? " err" : "")}>
    <button className="card-head" onClick={() => setOpen(!open)}><I size={14} strokeWidth={1.9} /><b>{t}</b><span className="card-line">{res.error ? (u.refused ? "没有开始" : u.line === "已停止" ? "已停止" : first(res.text)) : u.line}</span>{res.seconds >= 1 && <span className="card-time">{dur(res.seconds)}</span>}<ChevronRight size={13} className="chev" /></button>
    {!open && u.keys?.length > 1 && <dl className="keys">{u.keys.slice(0, 5).map((k) => <div key={k.label} title={k.note || ""}><dt>{k.label}</dt><dd className="num">{k.text} <i>{k.unit}</i></dd></div>)}</dl>}
    {!open && shots.length > 0 && <div className={"shots n" + shots.length}>{shots.map((s) => <Shot key={s.file} s={s} pid={pid} tab={u.tab} />)}</div>}
    {!open && charts.map((c, i) => <Made key={i} c={c} pid={pid} />)}
    {!open && u.warnings?.length > 0 && <div className="warns">{u.warnings.slice(0, 3).map((w) => <p key={w}><CircleAlert size={12} />{w}</p>)}</div>}
    {u.report && <div className="card-foot"><Btn small icon={FileText} onClick={() => set({ tab: "report" })}>打开报告</Btn></div>}
    {open && <div className="card-body"><Args name={res.name} args={call.args} /><div className="out"><CopyBtn text={res.text} /><pre>{res.text}</pre></div></div>}
  </div>;
}
const first = (t) => (t || "").split("\n")[0].slice(0, 80);
export function Shot({ s, pid, tab }) {
  const src = file(pid, s.file, `&v=${s.time || 0}`), [gone, setGone] = useState(false);
  return gone ? <span className="gone"><Img size={14} />图片已清理</span> : <figure onClick={() => set({ light: { src, title: s.title } })}><img src={src} alt={s.title} loading="lazy" onError={() => setGone(true)} />{s.title && <figcaption>{s.title}</figcaption>}</figure>;
}
export function Made({ c, pid }) {
  if (c.type === "table") return <div className="made"><b>{c.title}</b><Table t={c} /></div>;
  if (c.type === "image") return <div className="shots n1"><Shot s={c} pid={pid} /></div>;
  return <div className="made"><Chart spec={c} height={200} /></div>;
}

function Live({ agent, running }) {
  const L = agent.live || {}, bl = L.blocks || [], t = L.tool, say = useS((s) => s.say), pr = useS((s) => s.progress);
  const [now, setNow] = useState(0), wait = useRef(0);
  useEffect(() => { const h = setInterval(() => setNow((n) => n + 1), 1000); return () => clearInterval(h); }, []);
  if (agent.pending || running || t) wait.current = 0;                // 计算、等用户同意的时间不算在“等模型回答”里
  if (agent.pending) return null;
  if (running || t) {
    const [n, I] = t ? TOOL[t.name] || [t.name, Code2] : ["正在运行", Hand], sv = L.solve || (running ? pr : null);
    return <>{(L.results || []).map((r) => <div className="card" key={r.id}><div className="card-head"><I size={14} /><b>{(TOOL[r.name] || [r.name])[0]}</b><span className="card-line">{r.ui?.line}</span></div></div>)}
      <div className="card run"><div className="card-head"><Spin /><b>{n}</b><span className="card-line">{sv?.stage || L.say || say || (t?.args?.title ?? "")}</span>{L.since && <span className="card-time">{dur(Date.now() / 1000 - L.since)}</span>}</div>{sv && <Progress d={sv} />}</div></>;
  }
  const last = bl.at(-1), t0 = wait.current;
  if (last || L.note) wait.current = 0; else if (!t0) wait.current = Date.now();
  const s = wait.current ? (Date.now() - wait.current) / 1000 : 0;
  return <>{bl.map((b, i) => b.type === "text" ? <div className="say" key={i}><Md text={b.text} /></div> : b.type === "think" ? <Think key={i} text={b.text} live={b === last} /> : <div className="card run" key={i}><div className="card-head"><Spin /><b>{(TOOL[b.name] || [b.name])[0]}</b><span className="card-line">{b.size > 200 ? `正在写，${b.size} 字` : "准备中"}</span></div></div>)}
    {(!last || L.note) && <div className="wait"><Spin /><span>{L.note || L.say || `正在等待模型回答${s >= 10 ? `，已等 ${dur(s)}` : ""}${s >= 60 ? "，模型服务这会儿比较慢" : ""}`}</span></div>}</>;
}
export function Progress({ d }) {
  const left = d.progress > 0.02 && d.elapsed ? d.elapsed * (1 / d.progress - 1) : null;
  return <div className="prog"><div className="bar"><i style={{ width: `${Math.min(100 * (d.progress || 0), 100)}%` }} /></div><div className="prog-line num"><span>{Math.round(100 * (d.progress || 0))}%</span>{d.step > 0 && <span>已用 {dur(d.elapsed) || "0 秒"}</span>}{left != null && d.progress < 0.995 && <span>最多还要约 {dur(left)}</span>}<span className="grow" /><button className="link" onClick={() => set({ tab: "solve" })}>看收敛曲线</button></div></div>;
}

const HINT = { geometry: "哪里不对写在这里，比如：高度改成 30 mm", setup: "哪里不对写在这里，比如：入口速度改成 2 m/s", mesh: "哪里不满意写在这里，比如：圆柱附近再细一点", result: "还想看什么、改什么，写在这里", mesher: "想先改几何或设置，写在这里", solve: "想改什么可以写在这里，比如：先用粗网格" };
function Approve({ q }) {                                              // 每做完一步停下来，等用户确认；划网格前是选工具的窗口；开始计算前是计算量
  const [t, setT] = useState(""), el = useRef(), k = q.kind || "solve", calc = k === "solve";
  const amount = [q.cells ? `${q.cells.toLocaleString()} 个单元` : "", q.runs > 1 ? `${q.runs} 次计算` : "", q.about ? `计算大约要 ${q.about}` : ""].filter(Boolean).join("，");
  return <div className="ask"><b>{calc ? "可以开始计算吗？" : q.title}</b>{calc && <p>{q.title}</p>}{q.summary && <Md text={q.summary} />}
    {q.facts?.length > 0 && <dl className="facts">{q.facts.map(([n, v], i) => <div key={i} className={n === "这次改了" ? "new" : undefined}><dt>{n}</dt><dd>{v}</dd></div>)}</dl>}
    {amount && <p className="mute sm num">{amount}</p>}
    <div className="ask-row">{k === "mesher" ? <Btn main small icon={Grid3x3} onClick={() => set({ dialog: { kind: "mesher" } })}>选工具和网格类型</Btn> : <Btn main small icon={calc ? Play : Check} onClick={() => answer(true, t)}>{q.next || "开始计算"}</Btn>}<Btn small onClick={() => (t.trim() || calc || k === "mesher" ? answer(false, t) : el.current?.focus())}>{t.trim() ? "按这个改" : calc ? "先不算" : k === "mesher" ? "先不划" : "要改"}</Btn></div>
    <input ref={el} value={t} placeholder={HINT[k]} onChange={(e) => setT(e.target.value)} onKeyDown={(e) => e.key === "Enter" && !e.nativeEvent.isComposing && t.trim() && answer(false, t)} /></div>;
}
function Ask({ q, id }) {
  const done = useS((s) => { const i = s.msgs.findIndex((m) => m?.role === "tool" && m.results.some((r) => r.id === id)); return s.msgs.slice(i + 1).some((m) => m?.role === "user"); });
  return <div className={"ask" + (done ? " done" : "")}><b>{q.question}</b>{q.options?.length > 0 && <div className="opts">{q.options.map((o) => <button key={o} disabled={done} onClick={() => send(o)}>{o}</button>)}</div>}{!done && <p className="mute sm">也可以在下面直接输入回答</p>}</div>;
}

export const MODES = [["step", "每一步都等我确认", "几何、设置、网格每做完一步都停下来，你说没问题再往下做；用什么划网格由你选"], ["big", "大计算先问我", "中间不停，预计超过 10 分钟的计算开始前先问一声"], ["auto", "全自动", "中间不停下来问，一直做到出结果"]];
let refused = false;                                                  // 上一次用麦克风被系统拒绝
function Listen({ onDone, onSend, onCancel, level }) {                 // 录音时换掉发送那一行：音量、时间、取消、完成
  const [t, setT] = useState(0), bars = useRef(Array(64).fill(0)), loud = useRef(0); useEffect(() => { const t0 = Date.now(), h = setInterval(() => { bars.current = [...bars.current.slice(1), level.current]; loud.current += level.current > 0.01; setT((Date.now() - t0) / 1000); }, 90); return () => clearInterval(h); }, []);
  return <div className="composer-row listen"><Icon icon={X} title="取消（Esc）" onClick={onCancel} />{t > 4 && loud.current < 5 ? <span className="grow mute sm">没有听到声音，看看麦克风是不是静音了</span> : <div className="wave" aria-label="正在听">{bars.current.map((x, i) => <i key={i} style={{ height: `${3 + 17 * x}px` }} />)}</div>}<span className="mute sm num">{Math.floor(t / 60)}:{String(Math.floor(t % 60)).padStart(2, "0")}</span><Icon icon={Check} title="说完了，先看看再发（回车）" onClick={onDone} /><button className="send" title="说完了，直接发送" aria-label="直接发送" onClick={onSend}><ArrowUp size={17} strokeWidth={2.4} /></button></div>;
}
export function Composer({ big }) {
  const pid = useS((s) => s.pid) || "", v = useS((s) => s.drafts[s.pid || ""] || ""), sel = useS((s) => s.sel), files = useS((s) => s.files[s.pid || ""]) || [], busy = useS((s) => s.agent.busy || s.running), up = useS((s) => s.uploading), mode = useS((s) => s.p?.mode || s.settings?.mode || "step"), wait = useS((s) => !!s.agent.pending), llm = useS((s) => s.settings?.llm), queue = useS((s) => s.agent.queue);
  const el = useRef(), put = (t) => set({ drafts: { ...useS.getState().drafts, [pid]: t } });
  useLayoutEffect(() => { const e = el.current; if (!e) return; e.style.height = "0"; e.style.height = Math.min(e.scrollHeight, 220) + "px"; }, [v]);
  const go = async () => { const t = v; if (!t.trim() && !files.length) return; put(""); if (!(await send(t))) put(t); };
  const [rec, setRec] = useState(null), voice = useRef(null), level = useRef(0);      // 语音输入：rec 是 null、"on"（在听）、"end"（正在识别最后一段）
  const speak = () => {
    const from = v.trimEnd(), e = el.current, gone = () => { voice.current = null; setRec(null); level.current = 0; };
    const x = voice.current = new Voice({ level: (a) => { level.current = a; }, text: (a, b) => { put(join(from, join(a, b))); if (e) e.scrollTop = e.scrollHeight; }, error: (m, no) => { gone(); if (no && refused && desktop?.mic) { desktop.mic(); m = "在打开的系统设置里允许这个软件用麦克风，然后再点话筒"; } else if (no) m += "要用语音输入，再点一次话筒，到系统设置里打开"; refused = no; toast(m); } });
    x.from = v; setRec("on"); x.start();
  };
  const said = async (then) => { const x = voice.current; if (!x) return; setRec("end"); const from = x.from.trimEnd(), t = join(from, await x.stop()); if (voice.current !== x) return; voice.current = null; setRec(null); put(t); if (then) { if (t.trim()) { put(""); if (!(await send(t))) put(t); } } else requestAnimationFrame(() => { const e = el.current; e?.focus(); e?.setSelectionRange(t.length, t.length); }); };
  const hush = () => { const x = voice.current; if (!x) return; x.cancel(); voice.current = null; setRec(null); put(x.from); };
  useEffect(() => () => { voice.current?.cancel(); voice.current = null; level.current = 0; setRec(null); }, [pid]);      // 换到别的项目就停，已经认出来的字留在原来的项目里
  useEffect(() => { if (!rec) return; const f = (e) => { if (e.key === "Escape") { e.preventDefault(); hush(); } else if (e.key === "Enter" && !e.isComposing) { e.preventDefault(); said(false); } }; addEventListener("keydown", f, true); return () => removeEventListener("keydown", f, true); }, [rec]);
  return <div className={"composer" + (big ? " big" : "")}>
    {queue?.length > 0 && <div className="queue">{queue.map((q, i) => <p key={i}>等这一步做完就处理：{q}</p>)}</div>}
    {(files.length > 0 || up || sel.size > 0) && <div className="chips">{[...sel].map((n) => <span key={"p" + n} className="chip" title="选中的面，会和这句话一起告诉 AI"><MousePointer2 size={12} />{n}<button aria-label="取消选中" onClick={() => set({ sel: new Set([...sel].filter((x) => x !== n)) })}><X size={12} /></button></span>)}{files.map((f) => <span key={f.name} className="chip"><Paperclip size={12} />{f.name}<i>{size(f.size)}</i><button aria-label="移除" onClick={() => dropFile(f.name)}><X size={12} /></button></span>)}{up && <span className="chip"><Spin />正在导入</span>}</div>}
    <textarea ref={el} rows={1} value={v} readOnly={!!rec} placeholder={rec ? "请说话，边说边出字" : wait ? "没问题就说“可以”，要改就直接说" : busy ? "可以随时补充，下一步之前会看到" : "说说要仿真什么，或者要怎么改"} onChange={(e) => put(e.target.value)} onPaste={(e) => { const f = [...e.clipboardData.files]; if (f.length) { e.preventDefault(); addFiles(f.map((x, i) => (x.name && x.name !== "image.png" ? x : new File([x], `粘贴图片_${Date.now() % 1e6}${i || ""}.png`, { type: x.type })))); } }}
      onKeyDown={(e) => { if (e.key === "Enter" && !e.shiftKey && !e.nativeEvent.isComposing && e.keyCode !== 229) { e.preventDefault(); go(); } }} />
    {rec === "on" ? <Listen level={level} onDone={() => said(false)} onSend={() => said(true)} onCancel={hush} /> : rec === "end" ? <div className="composer-row listen"><Spin /><span className="mute sm">正在识别最后一句</span></div> : <div className="composer-row">
      <Icon icon={Paperclip} title="导入几何、图片或数据文件" onClick={importFiles} />
      <Menu up button={(t) => <button className="pick" onClick={t}>{MODES.find((m) => m[0] === mode)?.[1]}</button>}><div className="pop-list">{MODES.map(([k, n, d]) => <button key={k} className={k === mode ? "on" : ""} onClick={() => mode_(k)}><b>{n}</b><span>{d}</span></button>)}</div></Menu>
      <button className="pick" title="大模型设置" onClick={() => set({ dialog: { kind: "settings", page: "llm" } })}>{llm?.model || "接入大模型"}</button>
      <span className="grow" />
      {navigator.mediaDevices && <Icon icon={MicIcon} title="语音输入" onClick={speak} />}
      {busy && <button className="send stop" title="停止" aria-label="停止" onClick={stop}><Square size={12} fill="currentColor" /></button>}
      {(!busy || v.trim() || files.length > 0) && <button className="send" title="发送" aria-label="发送" disabled={(!v.trim() && !files.length) || up} onClick={go}><ArrowUp size={17} strokeWidth={2.4} /></button>}
    </div>}
  </div>;
}
