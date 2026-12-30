import { useEffect, useRef, useState } from "react";
import { Check, CircleAlert, ExternalLink, KeyRound, Loader, Cpu, Palette, UserRound, Info, Plug, FolderOpen, RotateCw, ArrowRight } from "lucide-react";
import { useS, set, setUi, refresh, toast } from "../store.js";
import { desktop, get, post } from "../api.js";
import { Btn, Icon, Modal, Num, Seg, Spin, dur } from "./bits.jsx";
import { Programs } from "./Mesher.jsx";

const link = (u) => window.open(u, "_blank", "noopener");

// 大模型设置：选服务商 → 填密钥 → 选模型 → 测试。首次启动和设置里用同一个
export function Llm({ onDone, first }) {
  const app = useS((s) => s.app), old = useS((s) => s.settings.llm), P = app.presets;
  const [q, setQ] = useState(() => ({ provider: old.provider || P[0].id, api: old.api || P[0].api, base_url: old.base_url ?? P[0].base_url, model: old.model || "", vision_model: old.vision_model || "", effort: old.effort || "", api_key: "" })), [models, setModels] = useState([]), [busy, setBusy] = useState(""), [err, setErr] = useState(""), [ok, setOk] = useState(null), [more, setMore] = useState(false);
  const p = P.find((x) => x.id === q.provider) || P.at(-1), up = (x) => { setQ({ ...q, ...x }); setOk(null); setErr(""); }, same = old.has_key && old.provider === q.provider && (old.base_url || "") === (q.base_url || ""), keyed = q.api_key.trim() || same || p.id === "ollama";
  const load = async () => {
    setBusy("models"); setErr("");
    try { const { models: m } = await post("/api/llm/models", { ...q, api_key: q.api_key.trim() }); setModels(m); if (!q.model || !m.includes(q.model)) { const w = (p.prefer || []).find((x) => m.includes(x)) || (q.model && m.includes(q.model) ? q.model : ""); setQ((o) => ({ ...o, model: w || o.model || m[0] || "" })); } }
    catch (e) { setErr(e.message); } finally { setBusy(""); }
  };
  const test = async () => {
    setBusy("test"); setErr(""); setOk(null);
    try { const r = await post("/api/llm/test", { ...q, api_key: q.api_key.trim() }); if (!r.tools) return setErr(r.warning); setOk(r); await post("/api/settings", { llm: { ...q, api_key: q.api_key.trim(), vision: r.vision }, skipped: false }); await refresh(); if (!first) toast("大模型已经接好", "ok"); }
    catch (e) { setErr(e.message); } finally { setBusy(""); }
  };
  const end = useRef(); useEffect(() => { if (ok || err) end.current?.scrollIntoView({ block: "end", behavior: "smooth" }); }, [ok, err]);
  const t = useRef(); useEffect(() => { clearTimeout(t.current); if (keyed && (q.api_key.length > 12 || same || p.id === "ollama") && !models.length) t.current = setTimeout(load, 700); return () => clearTimeout(t.current); }, [q.api_key, q.provider, q.base_url]);
  return <div className="llm">
    <div className="provs">{P.map((x) => <button key={x.id} className={x.id === q.provider ? "on" : ""} onClick={() => { setModels([]); const back = x.id === old.provider; up({ provider: x.id, api: x.api, base_url: back ? old.base_url : x.base_url, model: back ? old.model : "", api_key: "" }); }}>{x.name}</button>)}</div>
    {(p.id === "custom" || p.id === "ollama" || more) && <label className="fld"><span>接口地址</span><input value={q.base_url} placeholder="https://…/v1" spellCheck={false} onChange={(e) => { setModels([]); up({ base_url: e.target.value }); }} /><em>兼容 OpenAI 格式的接口都可以，填到 /v1 为止</em></label>}
    {p.id !== "ollama" && <label className="fld"><span>API 密钥{p.keys && <button type="button" className="link" onClick={() => link(p.keys)}>去获取<ExternalLink size={11} /></button>}</span><input type="password" value={q.api_key} autoComplete="off" spellCheck={false} placeholder={same ? `已保存（${old.key_hint}），不改就留空` : "粘贴密钥"} onChange={(e) => { setModels([]); up({ api_key: e.target.value }); }} /><em>只保存在这台电脑上，只发给你选的服务商</em></label>}
    <label className="fld"><span>模型{busy === "models" ? <Spin /> : keyed && <button type="button" className="link" onClick={load}>{models.length ? `共 ${models.length} 个，刷新` : "读取可用模型"}</button>}</span><input list="models" value={q.model} spellCheck={false} placeholder={(p.prefer || [])[0] || "模型名称"} onChange={(e) => up({ model: e.target.value })} /><datalist id="models">{models.map((m) => <option key={m} value={m} />)}</datalist></label>
    {models.length > 0 && <div className="mods">{[...new Set([...(p.prefer || []).filter((m) => models.includes(m)), ...models])].slice(0, 14).map((m) => <button key={m} className={m === q.model ? "on" : ""} onClick={() => up({ model: m })}>{m}</button>)}</div>}
    {more && <><label className="fld"><span>看图用的模型</span><input list="models" value={q.vision_model} spellCheck={false} placeholder="主模型能看图就不用填" onChange={(e) => up({ vision_model: e.target.value })} /><em>主模型不能看图时，由它看网格图和结果图，再转告主模型</em></label><div className="fld"><span>思考深度</span><Seg small value={q.effort} items={[["", "默认"], ["low", "低"], ["medium", "中"], ["high", "高"]]} onChange={(x) => up({ effort: x })} /></div></>}
    {!more && <button className="link" onClick={() => setMore(true)}>更多选项</button>}
    {err && <div className="note bad"><CircleAlert size={14} /><div>{err}</div></div>}
    {ok && <div className="good"><p><Check size={14} />连接正常，回答用了 {dur(ok.seconds)}</p><p><Check size={14} />能调用工具</p><p className={ok.vision || q.vision_model ? "" : "mute"}>{ok.vision ? <><Check size={14} />能看图，会自己检查网格图和结果图</> : <><Info size={14} />不能看图，会改为只看数据。想让它看图，可以换一个能看图的模型{q.vision_model ? "（已设置看图模型）" : ""}</>}</p></div>}
    <div className="row0 end" ref={end}>{first && !ok && <button className="link mute" onClick={onDone}>先跳过，看看示例</button>}<span className="grow" />{ok && first ? <Btn main onClick={onDone}>下一步<ArrowRight size={15} /></Btn> : <Btn main disabled={!!busy || !q.model || !keyed} onClick={test}>{busy === "test" ? <><Spin />正在测试</> : "测试并保存"}</Btn>}</div>
  </div>;
}

export function Solvers({ auto }) {
  const [r, setR] = useState(null), [busy, setBusy] = useState(false);
  const run = (f) => { setBusy(true); get(`/api/solvers?refresh=${!!f}`).then(setR).catch((e) => toast(e.message)).finally(() => setBusy(false)); };
  useEffect(() => run(false), []);
  return <div className="solvers">{busy && !r && <div className="wait"><Spin /><span>正在检查，第一次要多等一会儿</span></div>}{r?.items.map((x) => <div key={x.name} className="solver"><i className={x.ok ? "good-i" : "bad-i"}>{x.ok ? <Check size={13} /> : <CircleAlert size={13} />}</i><div><b>{x.name}</b> <span className="mute sm">{x.version}</span><p className="mute sm">{{ OpenFOAM: "流场、传热、流固耦合里的流体", CalculiX: "固体受力、振动、流固耦合里的固体", Gmsh: "网格" }[x.name]}{x.ok && x.name === "OpenFOAM" && (x.parallel ? `，${x.cores} 核并行` : "，单核运行")}</p>{!x.ok && <pre className="bad sm">{x.detail}</pre>}</div></div>)}{!auto && <Btn small icon={RotateCw} disabled={busy} onClick={() => run(true)}>重新检查</Btn>}</div>;
}

export function Welcome() {
  const [step, setStep] = useState(0), skip = async () => { if (!useS.getState().settings.ready) await post("/api/settings", { skipped: true }); await refresh(); set({ wizard: false }); };
  const names = ["接入大模型", "检查求解器", "开始使用"];
  return <div className="welcome"><div className="w-card"><div className="w-side"><Logo size={34} /><h1>Agentic Simulation Platform</h1><p>用对话完成建模、划网格、计算和分析</p><ol>{names.map((n, i) => <li key={n} className={i === step ? "on" : i < step ? "ok" : ""}><i>{i < step ? <Check size={12} /> : i + 1}</i>{n}</li>)}</ol></div>
    <div className="w-main">{step === 0 ? <><h2>先接入一个大模型</h2><p className="mute">平台里的 AI 助手用它来理解你的话、建模和分析结果。费用由服务商按用量收取。</p><Llm first onDone={() => setStep(1)} /></> : step === 1 ? <><h2>检查求解器</h2><p className="mute">求解器已经装在软件里，这里确认它们在这台电脑上能运行。</p><Solvers auto /><div className="row0 end"><span className="grow" /><Btn main onClick={() => setStep(2)}>下一步<ArrowRight size={15} /></Btn></div></> : <><h2>可以开始了</h2><ul className="tips"><li>直接说要仿真什么，或者把 STEP、STL 文件拖进窗口</li><li>几何、设置、网格每做完一步都会停下来等你确认，用什么工具划网格由你选；想让它一口气做完，可以在输入框下面切换</li><li>几何、设置、网格都能在右边直接改，改完让 AI 接着做</li><li>项目保存在 <DataDir /></li></ul><div className="row0 end"><span className="grow" /><Btn main onClick={skip}>开始使用</Btn></div></>}</div></div></div>;
}
const DataDir = () => { const d = useS((s) => s.app.data); return <code>{d}</code>; };
export const Logo = ({ size = 22 }) => <svg width={size} height={size} viewBox="0 0 32 32" aria-hidden="true"><rect width="32" height="32" rx="8" fill="var(--accent)" /><g fill="none" stroke="var(--on-accent)" strokeWidth="2.1" strokeLinecap="round"><path d="M5 11c5 0 5.5-3.6 11-3.6S22 11 27 11" /><path d="M5 21c5 0 5.5 3.6 11 3.6S22 21 27 21" /></g><circle cx="16" cy="16" r="3.9" fill="var(--on-accent)" /></svg>;

const PAGES = [["llm", "大模型", Plug], ["solve", "求解", Cpu], ["habit", "习惯", UserRound], ["look", "外观", Palette], ["about", "关于", Info]];
export default function Settings({ page: p0, onClose }) {
  const [page, setPage] = useState(p0 || "llm"), app = useS((s) => s.app), s = useS((x) => x.settings), ui = useS((x) => x.ui), [ins, setIns] = useState(s.instructions), [who, setWho] = useState(s.author);
  const put = (q) => post("/api/settings", q).then(refresh).catch((e) => toast(e.message));
  return <Modal wide title="设置" onClose={onClose}><div className="set"><nav>{PAGES.map(([k, n, I]) => <button key={k} className={k === page ? "on" : ""} onClick={() => setPage(k)}><I size={15} />{n}</button>)}</nav><div className="set-main">
    {page === "llm" && <Llm />}
    {page === "solve" && <><h3>什么时候停下来等我确认</h3><div className="radios">{Object.entries({ step: "每做完一步都等我确认，用什么划网格由我选", big: "中间不停，预计超过 10 分钟的计算才先问我", auto: "不用问，全自动做完" }).map(([k, n]) => <label key={k}><input type="radio" name="mode" checked={s.mode === k} onChange={() => put({ mode: k })} />{n}</label>)}</div><p className="mute sm">这是新项目的默认值，每个项目可以在输入框下面单独改。</p><h3>使用核数</h3><div className="row0"><Num value={s.cores || app.cores} onCommit={(x) => put({ cores: Math.max(1, Math.min(Math.round(x), app.all_cores)) })} /><span className="mute sm">这台电脑一共 {app.all_cores} 核，内存 {Math.round(app.memory)} GB</span>{s.cores && <button className="link" onClick={() => put({ cores: null })}>自动</button>}</div><h3>电脑里的商业划网格软件</h3><p className="mute sm">划网格之前可以选它们。现在能用 ICEM CFD 划，另外两个先只识别。</p><Programs /><h3>求解器</h3><Solvers /></>}
    {page === "habit" && <><label className="fld"><span>长期要求</span><textarea rows={7} value={ins} placeholder={"每次对话 AI 都会看到，比如：\n报告里的温度都用摄氏度\n默认材料用 6061 铝合金\n先做粗网格给我看趋势，再细化"} onChange={(e) => setIns(e.target.value)} onBlur={() => ins !== s.instructions && put({ instructions: ins })} /></label><label className="fld"><span>报告署名</span><input value={who} placeholder="可以不填" onChange={(e) => setWho(e.target.value)} onBlur={() => who !== s.author && put({ author: who })} /></label></>}
    {page === "look" && <><h3>主题</h3><Seg value={ui.theme} items={[["auto", "跟随系统"], ["light", "浅色"], ["dark", "深色"]]} onChange={(theme) => setUi({ theme })} /><h3>工作区</h3><div className="radios"><label><input type="checkbox" checked={ui.follow !== false} onChange={(e) => setUi({ follow: e.target.checked })} />AI 做到哪一步，右边自动切到哪个页签</label></div></>}
    {page === "about" && <><div className="row0"><Logo size={40} /><div><b>Agentic Simulation Platform {app.version}</b><p className="mute sm">流场、传热、流固耦合、固体受力</p></div></div><h3>项目保存位置</h3><div className="row0"><code>{app.data}</code>{desktop && <><Btn small icon={FolderOpen} onClick={() => desktop.reveal(app.data)}>打开</Btn><Btn small onClick={() => desktop.moveData()}>更改</Btn></>}</div><h3>开源软件</h3><p className="mute">平台调用这些独立的开源程序完成计算：OpenFOAM v2512（GPL v3）、CalculiX 2.24（GPL v2）、Gmsh 4.15（GPL v2）。界面和后处理用到 VTK、Open CASCADE、three.js、React 等。完整名单和许可证在软件包的 licenses 文件夹里。</p><p className="mute sm">仿真结果受网格、模型和边界条件影响，用于设计和安全判断前请和试验或标准核对。</p></>}
  </div></div></Modal>;
}
