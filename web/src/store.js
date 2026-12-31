import { create } from "zustand";
import { desktop, get as GET, post, patch, of, upload } from "./api.js";

export const useS = create(() => ({
  app: null, online: true, projects: [], settings: null,
  pid: null, p: null, msgs: [], agent: { busy: false, live: {}, queue: [] }, running: false, progress: null,
  back: null, leave: false,                                            // back: 划网格时从计算那一页跳过来的；leave: 已经开始算了，网格页放完剩下的几步就回去
  trace: null,                                                         // 正在划网格时每一步的记录：{pid, case, steps, log, on}
  tab: "geometry", sel: new Set(), face: null, drafts: {}, files: {}, dialog: null, toast: null, light: null, live: 0, seen: 0,
  ui: { side: true, chat: 420, theme: "auto", flow: true },
}));
export const set = useS.setState, S = useS.getState;
let uid;
export const setUi = (q) => { set({ ui: { ...S().ui, ...q } }); theme(); clearTimeout(uid); uid = setTimeout(() => post("/api/settings", { ui: S().ui }).catch(() => {}), 400); };

const mq = matchMedia("(prefers-color-scheme: dark)");
export function theme() { const t = S().ui.theme, d = t === "dark" || (t === "auto" && mq.matches); if (document.documentElement.dataset.theme !== (d ? "dark" : "light")) { document.documentElement.dataset.theme = d ? "dark" : "light"; set({ dark: d }); } desktop?.theme?.(t); }
mq.addEventListener("change", theme);

let tid;
export function toast(text, kind = "bad", ms) { clearTimeout(tid); set({ toast: { text, kind, id: Math.random() } }); tid = setTimeout(() => set({ toast: null }), ms || (kind === "bad" ? 9000 : 3500)); }
export const guard = (f) => async (...a) => { try { return await f(...a); } catch (e) { toast(e.message); } };

// ---- 读取
export async function refresh() { const app = await GET("/api/state"); set({ app, projects: app.projects, settings: app.settings }); }
const list = later(async () => set({ projects: await GET("/api/projects") }), 150);
function later(f, ms) { let t; return () => { clearTimeout(t); t = setTimeout(() => f().catch(() => {}), ms); }; }

function take(p) { const { messages, agent, progress, running, ...rest } = p; set({ p: rest, ...(messages ? { msgs: messages } : {}), agent, running, progress, mode: p.mode }); }
export async function open(pid, tab) {
  const last = S().pid;
  set({ pid, sel: new Set(), ...(last !== pid ? { p: null, msgs: [], progress: null, trace: null, agent: { busy: false, live: {}, queue: [] } } : {}) });
  setUi({ last: pid });
  if (!pid) return;
  try {
    const p = await GET(of(pid));
    if (S().pid !== pid) return;
    take(p);
    if (tab || last !== pid) set({ tab: tab || start_tab(p) });
  } catch (e) { toast(e.message); set({ pid: null }); }
}
const start_tab = (p) => (p.case.status.solve === "ok" || p.case.status.solve === "stale" ? "result" : p.case.status.mesh === "ok" ? "mesh" : "geometry");
const reload = later(async () => {
  const pid = S().pid; if (!pid) return;
  const p = await GET(of(pid) + "?brief=true");
  if (S().pid === pid) set({ p, ...(S().agent.busy || S().running ? {} : { trace: null }) });      // 划完以后用存下来的步骤
}, 120);
// ---- 后台事件
const STEPTAB = { geometry: "geometry", setup: "setup", mesh: "mesh", result: "result" };
const meshed = (s) => s.trace?.on ? { trace: { ...s.trace, on: false } } : {};
function event(ev) {
  const { kind, data, project } = ev, s = S();
  if (kind === "hello") { if (!s.online || s.hello) { refresh().catch(() => {}); if (s.pid) open(s.pid, s.tab); } return set({ online: true, hello: true }); }
  if (kind === "resync") { refresh().catch(() => {}); return s.pid && open(s.pid, s.tab); }
  if (kind === "projects") return list();
  if (kind === "mesher") return set({ trial: ev.text });                // 设置里“试一下 ICEM CFD”的进度
  if (kind === "settings") return GET("/api/state").then((app) => set({ app, settings: app.settings })).catch(() => {});
  if (kind === "busy" || kind === "msg") list();
  if (project !== s.pid) return;
  if (kind === "msg") {
    const msgs = s.msgs.slice(); msgs[data.i] = data.msg; set({ msgs, agent: { ...s.agent, live: {} }, ...(data.msg.role === "tool" ? meshed(s) : {}) });      // 这一步做完了：网格页换成划好的网格
    if (data.msg.role === "tool") for (const r of data.msg.results) if (r.ui?.tab && s.ui.follow !== false) set({ tab: r.ui.tab });
  } else if (kind === "live") {
    const L = { ...s.agent.live };
    if (data.reset) { L.blocks = []; L.note = data.note; }
    else {
      delete L.note; L.blocks = (L.blocks || []).slice();
      for (const [k, t] of data.add) {
        const b = L.blocks.at(-1);
        if (k === "tool") L.blocks.push({ type: "tool", name: t, size: 0 });
        else if (k === "args") { if (b) L.blocks[L.blocks.length - 1] = { ...b, size: (b.size || 0) + t }; }
        else if (b?.type === k) L.blocks[L.blocks.length - 1] = { ...b, text: b.text + t };
        else L.blocks.push({ type: k, text: t });
      }
    }
    set({ agent: { ...s.agent, live: L } });
  } else if (kind === "tool") { set({ agent: { ...s.agent, live: data }, ...(["mesh", "solve", "study"].includes(data.tool?.name) ? {} : meshed(s)) }); if (data.tool?.name === "solve" || data.tool?.name === "study") set({ progress: null, ...(s.ui.follow !== false ? { tab: "solve" } : {}) }); }
  else if (kind === "say") set({ agent: { ...s.agent, live: { ...s.agent.live, say: data } }, say: data, ...(s.trace?.on ? { trace: { ...s.trace, log: [...s.trace.log.slice(-199), data] } } : {}) });
  else if (kind === "stage") {                                         // 划网格做到了哪一步
    const q = data.step, fresh = q.id === 1 && data.n === 1, t = s.trace?.pid === project && s.trace.case === data.case && !fresh ? s.trace : { pid: project, case: data.case, log: [], steps: fresh ? [] : (s.p?.case.name === data.case && s.p.case.steps) || [] }, steps = t.steps.slice();
    steps[q.id - 1] = q;
    if (fresh && s.settings?.mesher_window) desktop?.window?.("", true).catch(() => {});      // 记下现在已经开着的窗口，等会儿好认出新打开的那一个
    set({ trace: { ...t, steps, on: true }, ...(!fresh ? {} : { leave: false, ...(s.tab === "mesh" ? { back: s.leave ? s.back : null } : s.ui.follow !== false ? { tab: "mesh", back: s.tab === "solve" ? "solve" : null } : { back: null }) }) });
  }
  else if (kind === "solve") set({ progress: data, agent: { ...s.agent, live: { ...s.agent.live, solve: data } }, ...meshed(s), ...(s.back === "solve" && s.tab === "mesh" ? { leave: true } : {}) });      // 网格划好开始算了：网格页把剩下的几步放完，就回到计算那一页
  else if (kind === "busy") {
    const { running, what, ...agent } = data, q = agent.pending, now = q && q.id !== s.agent.pending?.id; set({ agent, running: running ?? s.running, say: null });
    if (now && q.kind === "mesher") set({ dialog: { kind: "mesher" } }); else if (now && s.ui.follow !== false && STEPTAB[q.kind]) set({ tab: STEPTAB[q.kind] });      // 请用户确认哪一步，右边就切到哪一页
    if (!q && s.dialog?.kind === "mesher" && !s.dialog.what) set({ dialog: null });
    if (!q && s.agent.pending && s.ui.follow !== false && ["solve", "study"].includes((agent.live || s.agent.live)?.tool?.name)) set({ progress: null, tab: "solve" });      // 确认完马上开始算，右边回到计算那一页
    if (running && what === "solve") set({ progress: null, tab: "solve" });
    if (!agent.busy && !running) { set({ progress: null, back: s.leave ? s.back : null, ...meshed(s) }); reload(); }
  }
  else if (kind === "case" || kind === "project") reload();
}
export async function start() {
  theme();
  try { await refresh(); } catch (e) { return set({ dead: e.message }); }
  set({ ui: { ...S().ui, ...S().settings.ui } }); theme();
  if (!S().settings.ready && !S().settings.skipped) set({ wizard: true });
  const es = new EventSource("/api/events");
  es.onmessage = (m) => event(JSON.parse(m.data));
  es.onerror = () => set({ online: false });
  const last = S().ui.last;
  if (last && S().projects.some((p) => p.id === last)) open(last);
  desktop?.on?.((what) => { if (what === "new") open(null); if (what === "settings") set({ dialog: { kind: "settings" } }); if (what === "import") importFiles(); if (what === "export") S().pid && set({ dialog: { kind: "export" } }); });
}

// ---- 操作
export async function ensure() {                                      // 还没有项目时先建一个
  if (S().pid) return S().pid;
  const p = await post("/api/projects", {}); take(p); set({ pid: p.id, tab: "geometry", sel: new Set(), drafts: { ...S().drafts, [p.id]: S().drafts[""] || "", "": "" }, files: { ...S().files, [p.id]: S().files[""] || [], "": [] } }); setUi({ last: p.id });
  return p.id;
}
export const send = guard(async (text) => {
  const files = (S().files[S().pid || ""] || []).map((f) => f.name);
  if (!text.trim() && !files.length) return false;
  if (!S().settings.ready) { set({ dialog: { kind: "settings", page: "llm" } }); throw new Error("先接入一个大模型，再和 AI 对话"); }
  const pid = await ensure();
  await post(`${of(pid)}/chat`, { text, files, ...(S().sel.size ? { picked: { names: [...S().sel], face: S().face } } : {}) });
  set({ drafts: { ...S().drafts, [pid]: "" }, files: { ...S().files, [pid]: [] }, sel: new Set() });
  return true;
});
export const mode = guard(async (k) => { if (S().pid) await change({ mode: k }); else await post("/api/settings", { mode: k }); });
export const act = guard(async (what, kw = {}) => { set({ running: true }); try { await post(`${of(S().pid)}/act`, { what, ...kw }); } catch (e) { set({ running: false }); throw e; } return true; });     // 先标成运行中：很快做完的操作，“结束”会比这次请求的回答先到
export const stop = guard(async () => { await post(`${of(S().pid)}/stop`); });
export const answer = guard(async (ok, text = "", choice) => { await post(`${of(S().pid)}/answer`, { ok, text, choice }); });
export const resume = guard(async () => { await post(`${of(S().pid)}/resume`); });
export const change = guard(async (kw, pid) => { const id = pid || S().pid, p = await patch(of(id), kw); if (id === S().pid) { take(p); if (kw.active) set({ sel: new Set() }); } });
const attach = (pid, fs) => set({ files: { ...S().files, [pid]: [...(S().files[pid] || []).filter((f) => !fs.some((x) => x.name === f.name)), ...fs] } });
export const addFiles = guard(async (list) => {
  const pid = await ensure(); set({ uploading: true });
  try { for (const f of list) attach(pid, [await upload(pid, f)]); } finally { set({ uploading: false }); }
});
export const importFiles = guard(async () => {
  if (desktop?.pick) {
    const paths = await desktop.pick(); if (!paths?.length) return;
    const pid = await ensure(); set({ uploading: true });
    try { attach(pid, await post(`${of(pid)}/import`, { paths })); } finally { set({ uploading: false }); }
  } else { const i = document.createElement("input"); i.type = "file"; i.multiple = true; i.onchange = () => i.files.length && addFiles([...i.files]); i.click(); }
});
export const dropFile = (name) => { const pid = S().pid || ""; set({ files: { ...S().files, [pid]: (S().files[pid] || []).filter((f) => f.name !== name) } }); };
export const quote = (t) => { const pid = S().pid || "", d = S().drafts[pid] || ""; set({ drafts: { ...S().drafts, [pid]: d + (d && !/\s$/.test(d) ? " " : "") + t + " " } }); document.querySelector(".composer textarea")?.focus(); };
export const example = guard(async (id) => { const p = await post(`/api/examples/${encodeURIComponent(id)}`); set({ pid: p.id, sel: new Set() }); take(p); set({ tab: start_tab(p) }); setUi({ last: p.id }); act("geometry"); });
