// 检查装好的软件：打开真正的窗口，像用户一样点按钮走完第一次使用、跑示例、出报告，截图，退出，再打开一次。Windows、Mac、Linux 通用，不需要大模型。
// 用法：node tests/installed.mjs 程序位置 输出文件夹 [示例名…]     需要 Node 22 以上
// 示例名后面可以写用哪个商业软件划，如 elbow:icem fan:numeca（要先放好测试替身）
import { spawn, execSync } from "node:child_process";
import fs from "node:fs";
import os from "node:os";
import path from "node:path";

const [, , exe, out, ...names] = process.argv, WIN = process.platform === "win32", MAC = process.platform === "darwin", PORT = +(process.env.PORT || 9333);
const data = path.join(os.homedir(), "仿真 测试"), sleep = (s) => new Promise((r) => setTimeout(r, s * 1000)), EX = path.join(import.meta.dirname, "..", "examples");
fs.mkdirSync(out, { recursive: true }); fs.rmSync(data, { recursive: true, force: true });
// 用一段录音当话筒。Mac 上要人点系统的话筒授权，只直接检查识别
const WAV = path.resolve(out, "voice.wav"), MIC = MAC ? [] : ["--use-fake-device-for-media-stream", `--use-file-for-fake-audio-capture=${WAV}%noloop`];
fs.copyFileSync(path.join(import.meta.dirname, "语音.wav"), WAV);
const SOFT = { icem: "ICEM CFD", turbogrid: "TurboGrid", numeca: "NUMECA AutoGrid5" };
const bad = [], rows = [], errs = [], say = (...a) => console.log(new Date().toISOString().slice(11, 19), ...a), check = (ok, what) => { say(ok ? "通过  " : "没通过", what); if (!ok) bad.push(what); return ok; };
const until = async (f, s, step = 0.5) => { for (let t = 0; t < s; t += step) { const v = await f(); if (v) return v; await sleep(step); } return null; };

// ---- 控制窗口
let app, ws, id = 0, shots = 0; const wait = new Map();
const send = (method, params = {}) => new Promise((r, no) => { const k = ++id, t = setTimeout(() => { wait.delete(k); no(new Error("软件 3 分钟没有应答")); }, 180000); wait.set(k, (d) => { clearTimeout(t); r(d); }); ws.send(JSON.stringify({ id: k, method, params })); });
const js = async (e) => { const r = await send("Runtime.evaluate", { expression: `(async()=>{${e}})()`, awaitPromise: true, returnByValue: true }); if (!r.result || r.result.exceptionDetails) throw new Error(JSON.stringify(r.error || r.result.exceptionDetails.exception?.description).slice(0, 600)); return r.result.result.value; };
const api = (m, p, b) => js(`const r=await fetch(${JSON.stringify(p)},{method:${JSON.stringify(m)},headers:{"content-type":"application/json"},body:${b === undefined ? "undefined" : JSON.stringify(JSON.stringify(b))}});const t=await r.text();if(!r.ok)throw new Error(t.slice(0,500));return JSON.parse(t)`);
const text = () => js("return document.body?.innerText||''");
const wide = async (n) => {                                         // 说明文档用的大图：浅色，1440×900 的 1.25 倍
  await send("Emulation.setDeviceMetricsOverride", { width: 1440, height: 900, deviceScaleFactor: 1.25, mobile: false });
  const was = await js("const r=document.documentElement,t=r.dataset.theme;r.dataset.theme='light';return t"); await sleep(1.5); await shot(n);
  await js(`document.documentElement.dataset.theme=${JSON.stringify(was)}`); await send("Emulation.clearDeviceMetricsOverride"); await sleep(1);
};
const shot = async (n) => { const r = await send("Page.captureScreenshot", { format: "png" }); fs.writeFileSync(path.join(out, `${String(++shots).padStart(2, "0")}-${n}.png`), Buffer.from(r.result.data, "base64")); };
const desk = (n) => { const f = path.resolve(out, `桌面-${n}.png`); try { if (WIN) execSync(`powershell -NoProfile -Command "Add-Type -AssemblyName System.Windows.Forms,System.Drawing; $b=[System.Windows.Forms.Screen]::PrimaryScreen.Bounds; $i=New-Object System.Drawing.Bitmap $b.Width,$b.Height; [System.Drawing.Graphics]::FromImage($i).CopyFromScreen(0,0,0,0,$i.Size); $i.Save('${f}')"`); else if (MAC) execSync(`screencapture -x "${f}"`); } catch (e) { say("桌面截图没有成功：", String(e.message).slice(0, 200)); } };
async function click(s, sel = "button,label") {
  const p = await until(() => js(`const q=[...document.querySelectorAll(${JSON.stringify(sel)})].filter(e=>e.offsetParent&&!e.disabled&&(e.innerText.trim()===${JSON.stringify(s)}||e.title===${JSON.stringify(s)}||e.querySelector("b")?.innerText===${JSON.stringify(s)}));if(!q.length)return null;q[0].scrollIntoView({block:"nearest"});const b=q[0].getBoundingClientRect();return [b.left+b.width/2,b.top+b.height/2]`), 10);
  if (!p) throw new Error(`界面上没有“${s}”`);
  for (const type of ["mouseMoved", "mousePressed", "mouseReleased"]) await send("Input.dispatchMouseEvent", { type, x: p[0], y: p[1], button: type === "mouseMoved" ? "none" : "left", clickCount: 1 });
  await sleep(0.5);
}

async function open() {
  const t0 = Date.now(), me = (app = spawn(exe, [`--remote-debugging-port=${PORT}`, ...MIC], { env: { ...process.env, SIM_DATA: data, SIM_QUIET: "1" }, stdio: ["ignore", "pipe", "pipe"] }));
  let log = ""; for (const s of [me.stdout, me.stderr]) s.on("data", (b) => { log += b; }); me.on("exit", (c) => { me.done = true; if (c) { say("窗口程序的退出代码", c); console.log(log.slice(-3000)); } });
  const t = await until(async () => { if (me.done) return "x"; try { return (await (await fetch(`http://127.0.0.1:${PORT}/json`)).json()).find((x) => x.type === "page" && x.url.startsWith("http://127.0.0.1")); } catch { return null; } }, 180, 0.25);
  if (!t?.webSocketDebuggerUrl) { desk("没有打开"); console.log(log.slice(-4000)); throw new Error("窗口没有打开"); }
  ws = new WebSocket(t.webSocketDebuggerUrl); await new Promise((r) => (ws.onopen = r));
  ws.onmessage = (m) => { const d = JSON.parse(m.data); if (d.id) { wait.get(d.id)?.(d); wait.delete(d.id); } else if (d.method === "Runtime.exceptionThrown") errs.push(d.params.exceptionDetails.exception?.description?.slice(0, 400) || d.params.exceptionDetails.text); };
  await send("Runtime.enable"); await send("Page.enable"); await until(() => js("return (document.body?.innerText||'').trim().length>20"), 30, 0.25);
  return ((Date.now() - t0) / 1000).toFixed(0);
}
async function close() {
  await Promise.race([send("Browser.close").catch(() => {}), sleep(2)]);
  check(await until(() => app.done, 20), "退出后窗口程序正常结束"); await sleep(2);
  const all = execSync(WIN ? "tasklist /FO CSV /NH" : "ps -axo comm=").toString().split("\n").map((l) => (WIN ? l.split('"')[1] || "" : l.trim()).split(/[\\/]/).pop()), left = all.filter((n) => /Foam|^ccx|mpiexec|mpirun|prterun|smpd|blockMesh|snappy|AgenticSim/i.test(n));
  check(!left.length, "没有留下后台进程" + (left.length ? "：" + left.join("、") : ""));
}
const project = (p) => api("GET", `/api/projects/${p}`), idle = async (p, s) => { let k = 0; const q = await until(async () => { const x = await project(p); if (!x.running && !x.agent.busy) return x; if (++k % 60 === 0) say("      ", JSON.stringify(x.progress ?? x.running).slice(0, 260)); return null; }, s, 1); if (!q) throw new Error(`${s} 秒还没做完`); return q; };

// 一张画面是不是真的有内容：缩小以后看亮度变化。全黑、全白都是 0
const LOOK = `const look=(v,w,h)=>{const c=document.createElement("canvas");c.width=96;c.height=64;const g=c.getContext("2d",{willReadFrequently:true});g.drawImage(v,0,0,96,64);const d=g.getImageData(0,0,96,64).data;let a=0,b=0;for(let i=0;i<d.length;i+=4){const x=(d[i]+d[i+1]+d[i+2])/3;a+=x;b+=x*x}a/=6144;return [w,h,Math.sqrt(Math.max(b/6144-a*a,0))]};`;
// 正在划：商业软件的窗口有没有在平台里实时播放
async function cast(n, tool, until_) {
  let best = [0, 0, 0], taken = false;
  while (!until_()) { const v = await js(LOOK + `const v=document.querySelector(".st-video video");return v&&v.videoWidth?look(v,v.videoWidth,v.videoHeight):null`).catch(() => null); if (v && v[2] > best[2]) best = v; if (v && v[2] > 8 && !taken) { taken = true; await shot(`${n}-${tool}-正在划`); desk(`${n}-${tool}-正在划`); } await sleep(0.4); }
  check(best[2] > 8, `${n}：平台里实时播放 ${SOFT[tool]} 的窗口（${best[0]}×${best[1]}，亮度变化 ${best[2].toFixed(0)}）`);
}
// 划完：每一步都有画面；点时间轴能看那一步；商业软件的每一步都有截图，而且张张不同（平台的窗口被它盖住时，画面也不能停在前一步）
async function steps(n, id, c, tool, replay) {
  const S = (c.steps || []).filter((s) => s.state !== "skip"), none = S.filter((s) => !s.file).map((s) => s.title), url = (f) => `/api/projects/${id}/step/${encodeURIComponent(f)}?case=${encodeURIComponent(c.name)}`;
  check(S.length > 2 && S.every((s) => s.state === "done") && none.length <= (tool ? 1 : 0), `${n}：划网格的 ${S.length} 步都有画面` + (none.length ? `（没有的：${none.join("、")}）` : ""));
  if (tool) { const L = S.filter((s) => s.look), v = await js(LOOK + `const r=[];let p=null;for(const u of ${JSON.stringify(L.map((s) => (s.image ? url(s.image) : "")))}){if(!u){r.push([0,0]);continue}const b=await createImageBitmap(await (await fetch(u)).blob()),c=document.createElement("canvas");c.width=240;c.height=160;const g=c.getContext("2d",{willReadFrequently:true});g.drawImage(b,0,0,240,160);const d=g.getImageData(0,0,240,160).data;let m=0;if(p)for(let i=0;i<d.length;i+=4)m+=Math.abs(d[i]-p[i]);r.push([look(b,b.width,b.height)[2],p?m/38400:9]);p=d}return r`);
    check(L.length > 2 && v.every((x) => x[0] > 8 && x[1] > 0.05), `${n}：${SOFT[tool]} 的 ${L.length} 步都留下了窗口截图，张张不同（亮度变化 ${v.map((x) => x[0].toFixed(0)).join("、")}；和前一张差 ${v.slice(1).map((x) => x[1].toFixed(1)).join("、")}）`); }
  await click("网格", ".tabs button"); await sleep(1); const k = tool ? S.findIndex((s) => s.look && s.file) : Math.min(3, S.length - 2);
  await js(`document.querySelectorAll(".st-bar .st")[${k}].click()`); check(await until(() => js(`return (document.querySelector(".st-cap")?.innerText||"").startsWith("第 ${k + 1} 步")&&!document.querySelector(".st-cap .spin")`), 30), `${n}：点时间轴，看第 ${k + 1} 步“${S[k].title}”`); await sleep(1); await shot(`${n}-第${k + 1}步`); await wide(`${n}-第${k + 1}步-大窗口`);
  if (replay) { await click("从头回放", ".st-play"); check(await until(() => js(`return !!document.querySelector(".st.end.on")`), S.length * 12), `${n}：从头回放，最后停在成品网格`); } else await js(`document.querySelector(".st.end").click()`);
}

let played = false;
async function example(name) {
  const [n, tool] = name.split(":");
  const title = JSON.parse(fs.readFileSync(path.join(EX, n, "示例.json"), "utf8")).title, old = (await api("GET", "/api/projects")).map((p) => p.id);
  await click("新建项目"); await click(title, ".exs button");
  const p = await until(async () => (await api("GET", "/api/projects")).find((x) => !old.includes(x.id)), 20); if (!p) throw new Error("没有建出项目");
  await sleep(1); let q = await idle(p.id, 180); if (!check(q.case.status.geometry === "ok", `${title}：建出几何`)) throw new Error(JSON.stringify(q.messages.slice(-1)).slice(0, 800));
  if (n === "fan" && tool) { await api("POST", `/api/projects/${p.id}/act`, { what: "geometry", params: { turn: -8 } }); q = await idle(p.id, 180); check(q.case.status.geometry === "ok" && q.case.params.turn.value === -8, `${title}：改参数，叶片少转 8°（测试替身划不好太斜的叶片）`); }
  await click("几何", ".tabs button"); await sleep(3); await shot(`${n}-几何`);
  await click("计算", ".tabs button"); await click("开始计算"); if (!check(await until(() => js("return !!document.querySelector('.mesher .m-tools')"), 60), `${title}：划网格之前弹出窗口，让用户选工具和网格类型`)) throw new Error((await text()).slice(-600));
  const tools = await js("return [...document.querySelectorAll('.m-tool')].map((x)=>x.innerText.replace(/\\s+/g,' ')).join('；')"); say("       能选的工具：", tools); if (tool) { await click(await js("return [...document.querySelectorAll('.m-tool b')].map((x)=>x.innerText).find((x)=>x.startsWith(" + JSON.stringify(SOFT[tool]) + "))||" + JSON.stringify(SOFT[tool])), ".m-tool button"); await sleep(0.5); }
  await shot(`${n}-选网格工具`); await wide(`${n}-选网格工具-大窗口`); const t0 = Date.now(); await click("确认，划网格并计算"); await sleep(1.5); await shot(`${n}-计算`);
  let over = false; const see = tool ? cast(n, tool, () => over) : null; q = await idle(p.id, 2400); over = true; await see; const s = Math.round((Date.now() - t0) / 1000);
  if (!check(q.case.run && q.case.status.solve === "ok", `${title}：算完，用了 ${s} 秒`)) throw new Error(JSON.stringify(q.messages.slice(-1)).slice(0, 1500));
  check(await until(() => js(`return document.querySelector(".tabs button.on")?.innerText.trim()==="计算"`), 60), `${title}：划网格的每一步放完，自动转到计算页`);
  if (tool) check(q.case.way.includes(SOFT[tool].replace("NUMECA ", "")) && Object.values(q.case.mesh.bodies).some((b) => b.mesher === tool), `${title}：网格是用选的 ${SOFT[tool]} 划的（${q.case.way}）`);
  await steps(n, p.id, q.case, tool, !played); played = true;
  rows.push({ name: n, title, way: q.case.way, seconds: s, run: q.case.run, summary: await api("GET", `/api/projects/${p.id}/summary`) }); fs.writeFileSync(path.join(out, "结果.json"), JSON.stringify(rows, null, 1));
  if (n === "fan") { const v = Object.fromEntries(rows.at(-1).summary.key.map((k) => [k.label, k.value])); check(q.case.run.converged && v["总压升高"] > 20 && v["效率"] > 40 && v["效率"] < 95, `${title}：${q.case.run.steps} 步算稳，总压升高 ${v["总压升高"]?.toFixed(1)} Pa，效率 ${v["效率"]?.toFixed(1)}%`); }
  await click("网格", ".tabs button"); await sleep(3); await shot(`${n}-网格`);
  await click("结果", ".tabs button"); await sleep(5); await shot(`${n}-结果`);
  return p.id;
}

say(`第一次打开用了 ${await open()} 秒`); await sleep(1); await shot("第一次打开"); desk("第一次打开");
check(/先接入一个大模型/.test(await text()), "第一次打开出现配置大模型的步骤");
await click("先跳过，看看示例"); const done = await until(() => js("return [document.querySelectorAll('.solver .good-i').length,document.querySelectorAll('.solver .bad-i').length]").then((v) => (v[0] + v[1] >= 3 ? v : null)), 180); await shot("检查求解器");
const sol = await api("GET", "/api/solvers"); if (!check(done && done[0] === 3 && sol.ok, "OpenFOAM、CalculiX、Gmsh 都能用")) console.log(JSON.stringify(sol, null, 1)); check(sol.items[0].parallel, "OpenFOAM 能多核并行");
await click("下一步"); await click("开始使用"); await sleep(1); await shot("首页");
const st = await api("GET", "/api/state"); say(`用 ${st.cores} 核（共 ${st.all_cores} 核），内存 ${st.memory.toFixed(0)} GB，数据放在 ${st.data}`); say("三维显示：", await js(`const g=document.createElement("canvas").getContext("webgl2");if(!g)return "不支持 WebGL2";const e=g.getExtension("WEBGL_debug_renderer_info");return g.getParameter(e?e.UNMASKED_RENDERER_WEBGL:g.RENDERER)`));

let last; for (const n of names.length ? names : ["elbow"]) try { last = await example(n); } catch (e) { check(false, `示例 ${n}：${e.message}`); await shot(`${n.replace(":", "-")}-没有成功`).catch(() => {}); }
desk("算完");
if (last) try {
  const pcm = fs.readFileSync(WAV).subarray(44).toString("base64");
  const [heard, ms] = await js(`const b=Uint8Array.from(atob("${pcm}"),(c)=>c.charCodeAt(0));await fetch("/api/voice/ready",{method:"POST"});const t=Date.now(),r=await fetch("/api/voice?last=1",{method:"POST",body:b});return [await r.text(),Date.now()-t]`);
  if (!check(/湍流模型换成大涡模拟/.test(heard), `语音识别用了 ${ms} 毫秒：${heard.slice(0, 200)}`)) try { console.log(fs.readFileSync(path.join(st.data, ".日志", "语音识别.log"), "utf8").slice(-1500)); } catch {}
  if (!MAC) {
    await click("语音输入"); const t = await until(() => js("return document.querySelector('.composer textarea')?.value||''").then((v) => (/大涡模拟[^]*周期/.test(v) ? v : null)), 40); await shot("语音输入");
    check(t, "对着话筒说话，输入框里出现文字：" + (t || (await text()).slice(-300)));
    for (const type of ["keyDown", "keyUp"]) await send("Input.dispatchKeyEvent", { type, key: "Escape", code: "Escape", windowsVirtualKeyCode: 27 }); await sleep(1);
  }
} catch (e) { check(false, "语音输入：" + e.message); await shot("语音没有成功").catch(() => {}); }
if (last) try {
  await click("报告", ".tabs button"); await click("生成报告"); await sleep(1); let q = await idle(last, 300); await sleep(3); await shot("报告");
  const to = path.join(os.homedir(), "导出 测试"); fs.rmSync(to, { recursive: true, force: true }); fs.mkdirSync(to);
  const r = await api("POST", `/api/projects/${last}/export`, { what: ["report", "pictures", "csv", "vtk", "case", "step", "stl", "project"], to }), all = fs.readdirSync(to, { recursive: true }), f = all.find((x) => x.endsWith("报告.html")), h = f ? fs.readFileSync(path.join(to, f), "utf8") : "";
  const miss = [".vtu", ".csv", ".step", ".stl", "geometry.py", "case.yaml"].filter((x) => !all.some((y) => y.endsWith(x))); check(r.count > 5 && !miss.length, `导出 ${r.count} 个文件，${(r.size / 1e6).toFixed(1)} MB` + (miss.length ? "，缺 " + miss.join("、") : "")); if (check(h.length > 50000 && /<img /.test(h), `报告：${(h.length / 1e6).toFixed(1)} MB，${(h.match(/<img /g) || []).length} 张图`)) fs.copyFileSync(path.join(to, f), path.join(out, "报告.html")); else console.log(all.slice(0, 60).join("\n"), JSON.stringify(q.messages.slice(-1)).slice(0, 1500));
  const n0 = (await api("GET", "/api/projects")).length; await api("DELETE", `/api/projects/${last}`); check((await api("GET", "/api/projects")).length === n0 - 1, "删掉的项目放进了系统的废纸篓或回收站");
} catch (e) { check(false, "报告、导出、删除：" + e.message); await shot("没有成功").catch(() => {}); }
await close();
say(`第二次打开用了 ${await open()} 秒`); await sleep(2); check(/想仿真什么|开始计算|几何/.test(await text()) && !/先接入一个大模型/.test(await text()), "第二次打开直接进入主界面"); await shot("第二次打开"); await close();
check(!errs.length, "界面没有报错" + (errs.length ? "：" + [...new Set(errs)].join("；").slice(0, 800) : ""));
const lf = path.join(data, ".日志", "后台服务.log"); if (fs.existsSync(lf)) { const t = fs.readFileSync(lf, "utf8"); fs.writeFileSync(path.join(out, "后台服务.log"), t); check(!/Traceback/.test(t), "后台没有报错"); if (/Traceback/.test(t)) console.log(t.slice(-3000)); }
console.log(bad.length ? `\n${bad.length} 项没有通过：\n` + bad.join("\n") : "\n全部通过"); process.exit(bad.length ? 1 : 0);
