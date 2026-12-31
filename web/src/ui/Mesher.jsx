import { useEffect, useMemo, useState } from "react";
import { Check, CircleAlert, FolderOpen, Grid3x3, RotateCw } from "lucide-react";
import { useS, set, act, answer, toast } from "../store.js";
import { desktop, get, of, post } from "../api.js";
import { Btn, dur, Modal, Seg, Spin } from "./bits.jsx";

// 用户自己指定一个商业软件装在哪里；path 为空就回到自动查找
export async function locate(p) {
  const path = desktop ? await desktop.folder(`选择 ${p.name} 的安装文件夹`) : prompt(`${p.name} 的安装文件夹`);
  if (!path) return null;
  return post("/api/meshers", { key: p.key, path });
}

// 两种网格的小示意图：中间都有一个鼓包
const bump = (x) => 15 * Math.exp(-(((x - 60) / 19) ** 2));
function Sketch({ kind }) {
  const d = useMemo(() => {
    const P = [], nx = 12, ny = 5, rnd = (i, j) => { const s = Math.sin(i * 12.9898 + j * 78.233) * 43758.5453; return s - Math.floor(s) - 0.5; };
    for (let j = 0; j <= ny; j++) for (let i = 0; i <= nx; i++) {
      const free = kind === "unstructured" && i > 0 && i < nx && j > 0 && j < ny, x = (i + (free ? rnd(i, j) * 0.55 : 0)) * 10, t = (j + (free ? rnd(j, i) * 0.55 : 0)) / ny;
      P.push([x, 54 - bump(x) - t * (52 - bump(x))]);
    }
    const at = (i, j) => P[j * (nx + 1) + i].map((v) => v.toFixed(1)).join(" "), L = [];
    for (let j = 0; j <= ny; j++) for (let i = 0; i <= nx; i++) {
      if (i < nx) L.push(`M${at(i, j)}L${at(i + 1, j)}`);
      if (j < ny) L.push(`M${at(i, j)}L${at(i, j + 1)}`);
      if (kind === "unstructured" && i < nx && j < ny) L.push(rnd(i + 3, j + 7) > 0 ? `M${at(i, j)}L${at(i + 1, j + 1)}` : `M${at(i + 1, j)}L${at(i, j + 1)}`);
    }
    return L.join("");
  }, [kind]);
  return <svg className="sketch" viewBox="-1 -1 122 57" aria-hidden="true"><path d={d} /></svg>;
}

// 划网格之前的窗口：用户选工具、网格类型、方法和粗细。what 是 mesh 或 solve 时由用户自己打开，否则是 AI 停下来等用户选
export default function Mesher({ what, onClose }) {
  const show = useS((s) => s.settings?.mesher_window), pid = useS((s) => s.pid), q = useS((s) => s.agent.pending), ai = !what && q?.kind === "mesher" ? q : null, [o, setO] = useState(ai?.options || null), [v, setV] = useState(ai?.options.pick || null), [err, setErr] = useState(""), [busy, setBusy] = useState("");
  const load = async (again) => {
    setBusy("scan"); setErr("");
    try { const r = await get(`${of(pid)}/meshers${again ? "?refresh=1" : ""}`); setO((old) => ({ ...r, ...(ai && old ? { why: old.why, pick: old.pick, error: old.error } : {}) })); setV((x) => x || r.pick); }
    catch (e) { setErr(e.message); } finally { setBusy(""); }
  };
  useEffect(() => { if (!o) load(); }, []);
  if (!o) return <Modal title="用什么划网格？" onClose={onClose}>{err ? <div className="note bad"><CircleAlert size={14} /><div>{err}</div></div> : <div className="wait"><Spin /><span>正在看这个形状能怎么划，并查找电脑里的划网格软件</span></div>}</Modal>;
  const t = o.tools.find((x) => x.key === v.tool), k = t.kinds[v.kind], best = o.pick, star = (a, b) => best.tool === a && (b === undefined || best.kind === b);
  const go = (tool, kind) => {                                         // 换工具或类型时，挑一个能用的组合
    const T = o.tools.find((x) => x.key === tool), K = T.kinds[kind]?.ok ? kind : Object.keys(T.kinds).find((x) => T.kinds[x].ok), m = T.kinds[K].methods.map((x) => x[0]);
    setV({ ...v, tool, kind: K, method: star(tool, K) && m.includes(best.method) ? best.method : m.includes(v.method) ? v.method : m[0] });
  };
  const find = async (x) => { try { const r = await locate(x); if (r) await load(); } catch (e) { toast(e.message); } };
  const done = async () => { setBusy("go"); if (ai) await answer(true, "", v); else await act(what, { choice: v }); onClose(); };
  const no = () => { if (ai) answer(false); onClose(); };
  return <Modal wide title="用什么划网格？" onClose={onClose} foot={<><span className="mute sm grow pickline">{`${t.name}，${o.kinds[v.kind].name}`}</span><Btn onClick={no}>先不划</Btn><Btn main icon={busy === "go" ? null : Grid3x3} disabled={!!busy || !k?.ok} onClick={done}>{busy === "go" ? <><Spin />正在开始</> : what === "solve" ? "确认，划网格并计算" : "确认，开始划网格"}</Btn></>}>
    <div className="mesher">
      {o.error && <div className="note bad"><CircleAlert size={14} /><div><b>上一次没有划成，可以换一种再试</b><pre>{o.error}</pre></div></div>}
      {o.why && <p className="advice"><b>{ai ? "AI 推荐" : "推荐"}</b><span>{o.tools.find((x) => x.key === best.tool).name}，{o.kinds[best.kind].name}。{o.why}</span></p>}
      <header><h3>工具</h3><span className="grow" /><button className="link" disabled={!!busy} onClick={() => load(true)}>{busy === "scan" ? <><Spin />正在查找</> : <><RotateCw size={12} />重新扫描电脑</>}</button></header>
      <div className="m-tools" role="radiogroup" aria-label="工具">{o.tools.map((x) => <div key={x.key} className={"m-tool" + (v.tool === x.key ? " on" : "") + (x.ok ? "" : " na")}>
        <button role="radio" aria-checked={v.tool === x.key} disabled={!x.ok} onClick={() => go(x.key, v.kind)}><b>{x.name}{star(x.key) && <i className="rec">推荐</i>}</b><small title={x.about}>{x.ok ? x.about : x.why}</small></button>
        {x.key !== "open" && !x.found && <button className="link" onClick={() => find(x)}><FolderOpen size={12} />指定位置</button>}</div>)}</div>
      <h3>网格类型</h3>
      <div className="m-kinds" role="radiogroup" aria-label="网格类型">{Object.entries(o.kinds).map(([n, x]) => { const c = t.kinds[n]; return <button key={n} role="radio" aria-checked={v.kind === n} className={v.kind === n ? "on" : ""} disabled={!c?.ok} onClick={() => go(v.tool, n)}><Sketch kind={n} /><b>{x.name}{star(v.tool, n) && <i className="rec">推荐</i>}</b><small>{c?.ok ? x.about : c?.why || "这个工具划不了"}</small></button>; })}</div>
      {k?.methods.length > 0 && <><h3>划法</h3><div className="m-ways" role="radiogroup" aria-label="划法">{k.methods.map(([m, n, a]) => <label key={m} className={v.method === m ? "on" : ""}><input type="radio" name="way" checked={v.method === m} onChange={() => setV({ ...v, method: m })} /><span><b>{n}</b>{a && <small>{a}</small>}</span></label>)}</div></>}
      <div className="row0"><h3>粗细</h3><Seg small value={v.quality} items={[["coarse", "粗", "先看趋势，单元约 15 万以内"], ["medium", "中", "一般用这个，单元约几十万"], ["fine", "细", "出正式结果，单元可能上百万"]]} onChange={(quality) => setV({ ...v, quality })} />{o.size && <span className="mute sm">{v.quality === best.quality ? `按设置里写的整体尺寸 ${o.size} 划，换粗细后改为自动定` : "整体尺寸改为自动定"}</span>}</div>
      {o.note && <p className="mute sm">{o.note}</p>}
      {v.tool !== "open" && <div className="m-win"><label className="check"><input type="checkbox" checked={show !== false} onChange={(e) => post("/api/settings", { mesher_window: e.target.checked }).then((s) => set({ settings: s })).catch((x) => toast(x.message))} /><b>{`打开 ${t.name} 的窗口，看着它一步步做`}</b></label>
        <p className="mute sm">{show !== false ? "它的窗口会自己打开，照平台写的脚本操作，每做完一步停一下；这里的“网格”页同时播放它的窗口，并画出每一步的网格。做的时候不要去点它，做完它会自己关上。" : "在后台做，不打开它的窗口，快几秒；“网格”页照样画出每一步。"}划完自动转成 OpenFOAM 的网格。需要它的许可证能正常使用。</p></div>}
    </div></Modal>;
}

// 设置里：电脑里装了哪些商业划网格软件
export function Programs() {
  const [list, setList] = useState(null), [busy, setBusy] = useState(""), [r, setR] = useState(null), say = useS((s) => s.trial), run = (n, f) => async () => { setBusy(n); try { await f(); } catch (e) { toast(e.message); } finally { setBusy(""); } };
  const scan = (again) => run("scan", async () => setList(await get(`/api/meshers${again ? "?refresh=1" : ""}`)));
  useEffect(() => { scan(false)(); }, []);
  const test = (key) => run("test " + key, async () => { setR(null); set({ trial: "" }); setR({ key, ...await post("/api/meshers/test", { key }) }); });
  return <div className="solvers programs">{!list ? <div className="wait"><Spin /><span>正在查找</span></div> : list.map((p) => <div key={p.key} className="solver"><i className={p.usable ? "good-i" : "none-i"}>{p.usable ? <Check size={13} /> : p.found ? <Check size={13} /> : "–"}</i><div><div><b>{p.name}</b> <span className="mute sm">{p.version}</span></div><p className="mute sm">{p.found ? <>{p.path}{p.why && <><br />{p.why}</>}</> : p.why}</p>
      <div className="row0">{p.usable && <Btn small disabled={!!busy} onClick={test(p.key)}>{busy === "test " + p.key ? <><Spin />正在试</> : "试一下"}</Btn>}<button className="link" disabled={!!busy} onClick={run("find", async () => { const x = await locate(p); if (x) setList(x); })}>{p.found ? "换一个位置" : "指定位置"}</button>{p.given && <button className="link mute" disabled={!!busy} onClick={run("find", async () => setList(await post("/api/meshers", { key: p.key, path: "" })))}>恢复自动查找</button>}</div>
      {busy === "test " + p.key && <p className="mute sm">{say || "准备一个小例子"}</p>}
      {r?.key === p.key && !busy && <div className={"note " + (r.ok ? "fine" : "bad")}><div>{r.items.map((x) => <p key={x.name}><b>{x.name}：{x.ok ? "通过" : "没有通过"}</b>（{dur(x.seconds)}）{x.text}</p>)}{r.file && <p>脚本和日志已经打包，查原因时用得到：<code>{r.file}</code>{desktop && <button className="link" onClick={() => desktop.reveal(r.file)}>打开所在位置</button>}</p>}</div></div>}</div></div>)}
    <Btn small icon={RotateCw} disabled={!!busy} onClick={scan(true)}>{busy === "scan" && list ? "正在扫描" : "重新扫描"}</Btn></div>;
}
