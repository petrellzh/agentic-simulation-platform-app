// 划网格的过程：下面一条时间轴，每一步一个圆点；点哪一步，画面和右边的说明就到哪一步。正在划的时候跟着最新的一步走。
import { useEffect, useMemo, useRef, useState } from "react";
import { createPortal } from "react-dom";
import { Check, CircleAlert, ExternalLink, Grid3x3, Pause, Play, Radio } from "lucide-react";
import { S, set, useS, toast } from "../store.js";
import { bin, desktop, of, post } from "../api.js";
import { Btn, dur, Fold, Seg, Spin } from "./bits.jsx";
import Cast, { Shot, soft } from "./Cast.jsx";
import { SIZES, unpack } from "../view/viewer.js";
import { fmt } from "../lib/chart.js";

const url = (pid, name, s, f = s.file) => `${of(pid)}/step/${encodeURIComponent(f)}?case=${encodeURIComponent(name)}&v=${s.start || 0}`;
const sec = (s) => (s == null ? "" : s < 10 ? `${Math.max(s, 0.01).toFixed(s < 1 ? 2 : 1)} 秒` : dur(s));

// 现在有哪些步骤：正在划就用实时收到的，否则用存下来的
export function useSteps(c, pid) {
  const t = useS((s) => s.trace), busy = useS((s) => s.agent.busy || s.running), on = !!(t && t.pid === pid && (t.case === c.name || t.on && busy)), all = on ? t.steps : c.steps;      // 一次算好几个方案时，正在划的不一定是界面上选的那个
  return useMemo(() => ({ steps: (all || []).filter((s) => s && s.state !== "skip"), live: on && t.on && busy, log: on ? t.log : [], name: on ? t.case : c.name }), [all, on, t, busy, c.name]);
}

// 画面用过一次就留着，来回看不用重新取。最多留 300 MB
const kept = new Map();
async function frame(u) {
  const hit = kept.get(u); if (hit) return hit;
  const b = await bin(u); kept.set(u, b);
  let n = 0; for (const x of kept.values()) n += x.byteLength;
  for (const [k, x] of kept) { if (n < 3e8 || k === u) break; kept.delete(k); n -= x.byteLength; }
  return b;
}

/* 选哪一步：want 是用户点的那一步，0 是成品网格，null 是没有点（正在划就跟着走，划完看成品）。
   walk 是跟着走时正在放的那一步：划得比看得快时，每一步也至少停一会儿，挨个放完再停在成品上 */
const HOLD = 1000;
// 已经开始计算了，这里也放完了：回到计算那一页。用户自己点过哪一步、转过画面，就留在这里
const out = () => { if (!S().leave) return false; set({ tab: "solve", back: null, leave: false }); return true; }, stay = () => S().back && set({ back: null, leave: false });
export default function Steps({ v, c, pid, on, steps, live, log, name, children }) {
  const dark = useS((s) => s.dark), [want, setWant] = useState(null), [walk, setWalk] = useState(null), [play, setPlay] = useState(false), [whole, setWhole] = useState(false), [legend, setLegend] = useState([]), [scale, setScale] = useState(null), [load, setLoad] = useState(false), [shown, setShown] = useState(null);
  const seen = useMemo(() => steps.filter((s) => s.file), [steps]), done = c.mesh && !live, bad = !live && (c.status.mesh === "failed" || !c.mesh), last = seen.at(-1);
  const id = want === 0 && done ? 0 : want && steps.some((s) => s.id === want) ? want : walk && seen.some((s) => s.id === walk) ? walk : live || bad ? last?.id ?? null : 0;
  const cur = id ? steps.find((s) => s.id === id) : null, pic = cur && (cur.file ? cur : seen.filter((s) => s.id < cur.id).at(-1)), seq = useRef(0), since = useRef(0), bar = useRef(), host = document.getElementById("overlay");
  const was = useRef(live); useEffect(() => { if (live && !was.current) { setWant(null); setPlay(false); setWalk(null); } was.current = live; }, [live]);
  const u = pic ? url(pid, name, pic) : null, leave = useS((s) => s.leave);
  useEffect(() => { v.el.addEventListener("pointerdown", stay); v.el.addEventListener("wheel", stay, { passive: true }); return () => { stay(); v.el.removeEventListener("pointerdown", stay); v.el.removeEventListener("wheel", stay); }; }, [v]);
  useEffect(() => { if (!leave) return; const h = setTimeout(out, 8000); return () => clearTimeout(h); }, [leave, walk, shown]);      // 有一步的画面一直没有取到，也不会停在这里
  useEffect(() => {
    if (!u) return;
    const n = ++seq.current; setLoad(true);
    frame(u).then((b) => { if (n !== seq.current) return; const p = unpack(b); on.current = {}; v.setClip(null); setLegend(v.stage(p, { dark, whole, wipe: true })); setScale(p.head.scale); setShown(pic.id); since.current = Date.now(); }).catch((e) => n === seq.current && toast(e.message)).finally(() => n === seq.current && setLoad(false));
    return () => { seq.current++; };
  }, [v, u, dark]);
  useEffect(() => { if (!u) { setLegend([]); setScale(null); setShown(null); } }, [u]);
  useEffect(() => { if (u) v.whole(whole); }, [whole, shown]);
  // 回放：画面出来以后停一会儿再到下一步，最后停在成品上
  useEffect(() => {
    if (!play || !pic || shown !== pic.id) return;
    const next = seen[seen.findIndex((s) => s.id === pic.id) + 1], h = setTimeout(() => { if (next) setWant(next.id); else { setPlay(false); setWant(done ? 0 : null); } }, 1900);
    if (next) frame(url(pid, name, next)).catch(() => {});
    return () => clearTimeout(h);
  }, [play, shown, pic?.id, seen.length]);
  useEffect(() => {
    if (want !== null || play) return;
    if (!live && (walk === null || !seen.length)) { out(); return; }
    if (!seen.length) return;
    if (walk === null) { const t = Date.now() / 1000 - 4; return setWalk((seen.find((s) => (s.start || 0) + (s.seconds || 0) > t) || last).id); }      // 划到一半才打开这一页：从刚做完的那一步看起
    const i = seen.findIndex((s) => s.id === walk), next = seen[i + 1];
    if (i < 0) return setWalk(null);
    if (shown !== walk || !next && live) return;                      // 画面还没出来，或者已经追上了
    const h = setTimeout(() => { if (next) setWalk(next.id); else if (!out()) setWalk(null); }, Math.max(HOLD - (Date.now() - since.current), 0)); if (next) frame(url(pid, name, next)).catch(() => {});
    return () => clearTimeout(h);
  }, [want, play, live, walk, shown, seen, leave]);
  useEffect(() => { const b = bar.current, e = b?.querySelector(live && want === null && (!walk || walk === last?.id) ? ".run" : ".on") || b?.querySelector(".on"); if (e) { const x = e.getBoundingClientRect(), y = b.getBoundingClientRect(), w = x.width + 8, d = Math.min(x.left - w - y.left, 0) || Math.max(x.right + w - y.right, 0); if (d) b.scrollBy({ left: d, behavior: "smooth" }); } }, [id, steps]);      // 不能用 scrollIntoView：它会把外面的画面也一起推走
  const go = (k) => { stay(); setPlay(false); setWalk(null); setWant(live && k === last?.id ? null : k); }, start = () => { stay(); if (play) return setPlay(false); setWant(seen[0].id); setPlay(true); };
  const runs = useMemo(() => { const m = new Map(); for (const s of steps) { const k = s.run + "|" + s.body; if (!m.has(k)) m.set(k, { body: s.body, tool: s.tool, list: [] }); m.get(k).list.push(s); } return [...m.values()]; }, [steps]), many = new Set(runs.filter((r) => r.list[0].key !== "check").map((r) => r.body)).size > 1;
  const no = new Map(steps.map((s, i) => [s.id, i + 1])), busyStep = steps.find((s) => s.state === "run"), Final = children;
  // 正在用外面的软件划：把它的窗口放到画面旁边。用户在看前面某一步时，放那一步当时的样子
  const show = useS((s) => s.settings?.mesher_window), [size, setSize] = useState("half"), at = steps.findLast((s) => s.state !== "wait"), prog = live && show && desktop?.window && !desktop.mac && !steps.some((s) => s.back && s.run === at?.run) && at?.state !== "fail" && !/-back$/.test(at?.key) ? soft(at?.key) : null, shot = cur?.image && (!prog || want !== null), side = document.getElementById("cast");
  return <>
    <div className="st-box">
      <div className="st-cap">{cur ? <><b>{`第 ${no.get(cur.id)} 步　${cur.title}`}</b>{name !== c.name && <span className="tagk">{name === "main" ? "主方案" : name}</span>}{many && <span className="tagk">{cur.body}</span>}<p title={cur.why}>{cur.note && cur.state === "fail" ? cur.note : cur.why}</p></> : live ? <><b>{busyStep?.title || "正在准备"}</b><p>{busyStep?.why || "平台正在读取几何，马上开始"}</p></> : <><b>成品网格</b><p>{seen.length ? "点下面任何一步，看当时网格是什么样；也可以从头回放一遍。" : "这个网格是以前划的，没有留下过程。点右边的“重新划网格”，就能一步步看它怎么划出来。"}</p></>}
        {(load || cur && pic && pic !== cur && (cur.state === "run" || cur.state === "draw")) && <Spin />}
        {pic?.both && cur && <Seg small value={whole} items={[[false, "剖开"], [true, "整体"]]} onChange={setWhole} />}
        {live && want !== null && <Btn small icon={Radio} onClick={() => { setPlay(false); setWant(null); }}>跟着进度走</Btn>}</div>
      <div className="st-row">{seen.length > 1 && <button className="st-play" title={play ? "停在这一步" : "从头回放"} aria-label={play ? "停在这一步" : "从头回放"} onClick={start}>{play ? <Pause size={15} /> : <Play size={15} />}</button>}
        <div className="st-bar" ref={bar}>{runs.map((r, i) => <div className="st-run" key={i}>{r.list[0].key !== "check" && <span className="st-tool" title={tools(r)}>{many ? `${r.body}：${tools(r)}` : tools(r)}</span>}<div>{r.list.map((s) => <button key={s.id} className={`st ${s.state}${id === s.id ? " on" : ""}`} disabled={s.state === "wait"} onClick={() => go(s.id)} title={s.why}><i>{s.state === "run" || s.state === "draw" ? <Spin /> : s.state === "fail" ? <CircleAlert size={13} /> : no.get(s.id)}</i><span>{s.title}</span></button>)}</div></div>)}
          {(done || !live && c.mesh) && <div className="st-run"><div><button className={"st end" + (id === 0 ? " on" : "")} onClick={() => go(0)}><i><Grid3x3 size={13} /></i><span>成品网格</span></button></div></div>}</div></div>
    </div>
    {side && prog && createPortal(<Cast key={prog + at.run} pid={pid} name={name} which={prog} steps={steps} size={size} setSize={setSize} hide={!!shot} />, side)}
    {side && shot && createPortal(<Shot src={url(pid, name, cur, cur.image)} which={soft(cur.key)} size={size} setSize={setSize} />, side)}
    {scale && cur && host && createPortal(<div className="st-scale"><p>网格大小（{scale.unit}）</p><i style={{ background: `linear-gradient(to right, ${SIZES.join(", ")})` }} /><p><span className="num">{fmt(scale.low, 3)}</span><span className="grow" />{scale.high > scale.low * 1.0001 && <span className="num">{fmt(scale.high, 3)}</span>}</p></div>, host)}
    {cur || live ? <Side s={cur} name={name} pid={pid} no={no} n={steps.length} legend={legend} live={live} log={log} now={busyStep} many={many} /> : Final}
  </>;
}

// 右边：这一步的说明、数字、用的命令和文件；正在划的时候还有一行行的进度
function Side({ s, name, pid, no, n, legend, live, log, now, many }) {
  const box = useRef(); useEffect(() => { if (box.current) box.current.scrollTop = box.current.scrollHeight; }, [log.length]);
  const open = async (path) => { try { const { path: q } = await post(`${of(pid)}/reveal`, { path }); if (desktop) desktop.reveal(q); else toast(q, "info"); } catch (e) { toast(e.message); } };
  return <aside className="side step">
    {live && <div className="st-now"><header><Spin /><b>{now ? `正在做：${now.title}` : "正在划网格"}</b>{now && <Clock key={now.id} from={now.start} />}</header>{now && <p className="mute sm">{[many && now.body, now.tool].filter(Boolean).join("，")}</p>}<pre ref={box}>{log.join("\n") || "正在准备"}</pre></div>}
    {s && <><div className="st-head"><small className="mute">{`第 ${no.get(s.id)} 步${live ? "" : `，共 ${n} 步`}`}</small><h3>{s.title}</h3><p>{s.why}</p>{s.note && <p className={s.state === "fail" ? "bad" : "note0"}>{s.note}</p>}</div>
      <Fold title="这一步的结果" open><dl className="kv num">{s.facts.map(([k, v]) => <div key={k}><dt>{k}</dt><dd>{v}</dd></div>)}<div><dt>用时</dt><dd>{s.state === "run" ? "正在做" : sec(s.seconds)}</dd></div></dl></Fold>
      <Fold title="用的工具" open><dl className="kv">{s.body && <div><dt>部件</dt><dd>{s.body}</dd></div>}<div><dt>工具</dt><dd>{s.tool}</dd></div>{s.cmd && <div><dt>运行</dt><dd><code>{s.cmd}</code></dd></div>}</dl>{(s.files || []).map((f) => <button key={f} className="link st-file" title={f} onClick={() => open(f)}><ExternalLink size={12} /><span>{f.split("/").at(-1)}</span></button>)}</Fold>
      {legend.length > 0 && <Fold title="颜色" open><div className="faces">{legend.map((q) => <div className="row face" key={q.name}><i className="sw" style={{ background: q.color }} /><span className="nm">{q.name}</span></div>)}</div></Fold>}</>}
  </aside>;
}
// 一组步骤用到的程序，按先后写出来
const tools = (r) => [...new Set(r.list.map((s) => s.tool).filter((t) => t && t !== "checkMesh" && t !== "OpenFOAM"))].join(" → ") || r.tool;
function Clock({ from }) {
  const [t, setT] = useState(Date.now()); useEffect(() => { const h = setInterval(() => setT(Date.now()), 500); return () => clearInterval(h); }, []);
  return <span className="num mute sm">{dur(Math.max(t / 1000 - (from || t / 1000), 0))}</span>;
}
