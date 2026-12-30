import { useEffect, useRef, useState } from "react";
import { PanelLeft, Plus, Settings2, MoreHorizontal, Upload, Pencil, Trash2, FolderOpen, ArrowRight, WifiOff } from "lucide-react";
import { useS, set, setUi, open, change, toast, refresh, example, guard, addFiles } from "../store.js";
import { del, desktop, of, OS, post, save } from "../api.js";
import { Btn, Guard, Icon, Light, Menu, Modal, Spin, Toast } from "./bits.jsx";
import Chat, { Composer } from "./Chat.jsx";
import Work from "./Work.jsx";
import Settings, { Logo, Welcome } from "./Settings.jsx";
import Mesher from "./Mesher.jsx";

export default function App() {
  const app = useS((s) => s.app), dead = useS((s) => s.dead), pid = useS((s) => s.pid), side = useS((s) => s.ui.side), d = useS((s) => s.dialog), online = useS((s) => s.online), name = useS((s) => s.p?.name), first = useS((s) => s.wizard);
  useEffect(() => { document.title = name ? `${name} - Agentic Simulation Platform` : "Agentic Simulation Platform"; }, [name]);
  if (!app) return <div className="splash"><Logo size={44} />{dead ? <p className="bad">{dead}</p> : <Spin />}</div>;
  if (first) return <><div className="drag-top" /><Welcome /><Toast /></>;
  const close = () => set({ dialog: null });
  return <div className={"app" + (desktop?.mac ? " mac" : "") + (side ? "" : " noside")}>
    {side && <Side />}
    <div className="col"><header className="top"><Icon icon={PanelLeft} title={side ? "收起项目列表" : "显示项目列表"} onClick={() => setUi({ side: !side })} />{!side && <Icon icon={Plus} title="新建项目" onClick={() => open(null)} />}{pid && <Title />}<span className="grow" />{!online && <span className="off"><WifiOff size={13} />正在重新连接</span>}{pid && <Btn small icon={Upload} onClick={() => set({ dialog: { kind: "export" } })}>导出</Btn>}<Icon icon={Settings2} title="设置" onClick={() => set({ dialog: { kind: "settings" } })} /></header>
      <div className="body">{pid ? <><Guard on={pid}><Chat /></Guard><Split /><Work /></> : <Home />}</div></div>
    {d?.kind === "settings" && <Settings key={d.page} page={d.page} onClose={close} />}
    {d?.kind === "export" && <Export onClose={close} />}
    {d?.kind === "mesher" && pid && <Mesher key={pid + (d.what || "")} what={d.what} onClose={close} />}
    {d?.kind === "delete" && <Modal title="删除项目" onClose={close} foot={<><Btn onClick={close}>取消</Btn><Btn danger onClick={guard(async () => { close(); await del(of(d.p.id)); if (pid === d.p.id) open(null); })}>删除</Btn></>}><p>“{d.p.name}”会移到{OS.bin}，需要时可以从那里放回来。</p></Modal>}
    <Toast /><Light /></div>;
}

function Title() {
  const p = useS((s) => s.p), [t, setT] = useState(null);
  if (!p) return null;
  const done = () => { if (t?.trim() && t !== p.name) change({ name: t }); setT(null); };
  return t !== null ? <input className="title-in" autoFocus value={t} onChange={(e) => setT(e.target.value)} onBlur={done} onKeyDown={(e) => { if (e.key === "Enter" && !e.nativeEvent.isComposing) done(); if (e.key === "Escape") setT(null); }} /> : <button className="title" title="改名" onClick={() => setT(p.name)}>{p.name}</button>;
}

function Side() {
  const list = useS((s) => s.projects), pid = useS((s) => s.pid), [ren, setRen] = useState(null);
  return <aside className="projects"><header><Logo /><b>Agentic Simulation<br />Platform</b></header><button className="new" onClick={() => open(null)}><Plus size={15} />新建项目</button>
    <div className="plist">{list.map((p) => ren?.id === p.id ? <input key={p.id} autoFocus value={ren.name} onChange={(e) => setRen({ ...ren, name: e.target.value })} onBlur={() => { if (ren.name.trim() && ren.name !== p.name) change({ name: ren.name }, p.id); setRen(null); }} onKeyDown={(e) => { if (e.key === "Enter" && !e.nativeEvent.isComposing) e.target.blur(); if (e.key === "Escape") setRen(null); }} /> :
      <div key={p.id} className={"pitem" + (p.id === pid ? " on" : "")} onClick={() => open(p.id)}><span className="nm" title={p.name}>{p.name}</span>{p.waiting ? <i className="led ask-i" title="等你回答" /> : p.busy ? <Spin /> : null}<span onClick={(e) => e.stopPropagation()}><Menu right button={(o) => <button className="icon more" aria-label="更多" onClick={o}><MoreHorizontal size={14} /></button>}><div className="pop-list slim"><button onClick={() => setRen({ id: p.id, name: p.name })}><Pencil size={13} />改名</button>{desktop && <button onClick={guard(async () => desktop.reveal((await post(`${of(p.id)}/reveal`, {})).path))}><FolderOpen size={13} />{OS.reveal}</button>}<button className="bad" onClick={() => set({ dialog: { kind: "delete", p } })}><Trash2 size={13} />删除</button></div></Menu></span></div>)}{!list.length && <p className="mute sm pad8">还没有项目</p>}</div></aside>;
}

function Split() {
  const w = useS((s) => s.ui.chat), [on, setOn] = useState(false);
  return <div className={"split" + (on ? " on" : "")} onPointerDown={(e) => { const x = e.clientX; e.currentTarget.setPointerCapture(e.pointerId); setOn(true); const t = e.currentTarget, f = (m) => setUi({ chat: Math.min(Math.max(w + m.clientX - x, 320), Math.min(760, innerWidth - 640)) }), g = () => { t.removeEventListener("pointermove", f); t.removeEventListener("pointerup", g); setOn(false); }; t.addEventListener("pointermove", f); t.addEventListener("pointerup", g); }} onDoubleClick={() => setUi({ chat: 420 })} />;
}

const KINDS = { flow: "流场", heat: "传热", structure: "结构", fsi: "流固耦合" };
function Home() {
  const ex = useS((s) => s.app.examples), drop = (e) => { e.preventDefault(); const f = [...(e.dataTransfer?.files || [])]; if (f.length) addFiles(f); };
  return <div className="home" onDragOver={(e) => e.preventDefault()} onDrop={drop}><div className="home-in"><h1>想仿真什么？</h1><p className="mute">说清楚形状、尺寸和工况，或者把几何文件拖进来</p><Composer big />
    {ex.length > 0 && <><h3>从示例开始</h3><div className="exs">{ex.map((e) => <button key={e.id} onClick={() => example(e.id)}>{e.image && <img src={`/api/examples/${encodeURIComponent(e.id)}/image`} alt="" loading="lazy" />}<div><b>{e.title}</b><p>{e.about}</p><small>{(KINDS[e.physics] || "") + "，" + (e.minutes == null ? "" : e.minutes < 1 ? "不到 1 分钟" : `约 ${Math.round(e.minutes)} 分钟`)}</small></div></button>)}</div></>}</div></div>;
}

const WHAT = [["report", "报告", "网页文件，带可以交互的图表", (c) => c.report], ["pictures", "图片和图表", "结果图、曲线和表格", (c) => c.charts.length + c.pictures.length], ["csv", "数据表", "关键数字、监测量、边界上的数据（CSV）", (c) => c.run], ["vtk", "三维结果", "VTK 格式，可以用 ParaView 打开", (c) => c.run], ["step", "几何 STEP", "给 CAD 软件用", (c) => c.geometry], ["stl", "几何 STL", "三角网格", (c) => c.geometry?.dim === "3d"], ["case", "求解器算例", "OpenFOAM、CalculiX 的输入文件，可以单独运行", (c) => c.mesh], ["project", "整个项目", "包括对话、脚本和全部结果", () => true]];
function Export({ onClose }) {
  const c = useS((s) => s.p?.case), pid = useS((s) => s.pid), [sel, setSel] = useState(() => new Set(["report", "pictures"].filter((k) => WHAT.find((w) => w[0] === k)[3](c)))), [busy, setBusy] = useState(false);
  if (!c) return null;
  const go = async () => {
    const what = [...sel]; let to;
    if (desktop) { to = await desktop.folder("选择保存位置"); if (!to) return; }
    setBusy(true);
    try { const r = await post(`${of(pid)}/export`, { what, to }); if (r.path) { onClose(); toast(`已导出 ${r.count} 个文件`, "ok"); desktop.reveal(r.path); } else { save(r.download, r.name); onClose(); } } catch (e) { toast(e.message); } finally { setBusy(false); }
  };
  return <Modal title="导出到本地" onClose={onClose} foot={<><Btn onClick={onClose}>取消</Btn><Btn main disabled={busy || !sel.size} onClick={go}>{busy ? <><Spin />正在导出</> : desktop ? "选择位置并导出" : "导出"}</Btn></>}><div className="checks">{WHAT.map(([k, n, d, can]) => { const y = !!can(c); return <label key={k} className={y ? "" : "off"}><input type="checkbox" disabled={!y} checked={sel.has(k)} onChange={() => { const s = new Set(sel); s.has(k) ? s.delete(k) : s.add(k); setSel(s); }} /><div><b>{n}</b><span>{d}</span></div></label>; })}</div></Modal>;
}
