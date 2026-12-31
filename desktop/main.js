// 桌面外壳：启动本机服务，开窗口，提供系统对话框、打开文件夹、PDF 导出和菜单
const { screen, app, BrowserWindow, desktopCapturer, dialog, ipcMain, Menu, nativeTheme, Notification, powerSaveBlocker, session, shell, systemPreferences } = require("electron");
const { spawn } = require("node:child_process");
const crypto = require("node:crypto");
const fs = require("node:fs");
const os = require("node:os");
const path = require("node:path");

const MAC = process.platform === "darwin", WIN = process.platform === "win32", NAME = "Agentic Simulation Platform", VERSION = "1.4.0";
const RES = process.env.SIM_ROOT ? path.dirname(process.env.SIM_ROOT) : process.resourcesPath, ROOT = process.env.SIM_ROOT || path.join(RES, "sim");
const TOKEN = crypto.randomBytes(24).toString("base64url");
app.setName(NAME);
if (WIN) app.setAppUserModelId("cn.simplatform.desktop");               // 通知和任务栏图标靠它对应到这个软件
if (process.env.SIM_USER) app.setPath("userData", process.env.SIM_USER);
app.commandLine.appendSwitch("lang", "zh-CN");
if (!MAC) app.commandLine.appendSwitch("enable-unsafe-swiftshader");     // 没有显卡的电脑（虚拟机、远程桌面）也能看三维图；界面只加载本机内容
const CONF = () => path.join(app.getPath("userData"), "外壳.json");
const conf = () => { for (const f of [CONF(), path.join(app.getPath("appData"), "通用仿真平台", "外壳.json")]) try { return JSON.parse(fs.readFileSync(f, "utf8")); } catch { /* 没有就看 1.0 版留下的 */ } return {}; };
const keep = (q) => { fs.mkdirSync(path.dirname(CONF()), { recursive: true }); fs.writeFileSync(CONF(), JSON.stringify({ ...conf(), ...q }, null, 1)); };
const OLD = path.join(os.homedir(), "通用仿真平台"), home = path.join(os.homedir(), NAME);     // 1.0 版叫这个名字，已有的项目接着用
const dataDir = () => process.env.SIM_DATA || conf().data || (!fs.existsSync(home) && fs.existsSync(path.join(OLD, ".设置.json")) ? OLD : home);

let win, server, port, quitting = false, log = "", blocker = null, busy = new Map(), poll;

if (!app.requestSingleInstanceLock()) app.quit();
app.on("second-instance", () => { if (win) { if (win.isMinimized()) win.restore(); win.show(); win.focus(); } });

// ---------------------------------------------------------------- 本机服务
function python() {
  if (process.env.SIM_PYTHON) return process.env.SIM_PYTHON;
  return WIN ? path.join(RES, "python", "python.exe") : path.join(RES, "python", "bin", "python3.12");
}
function start() {
  return new Promise((ok, bad) => {
    const data = dataDir(); fs.mkdirSync(data, { recursive: true });
    const env = { ...process.env, SIM_DATA: data, SIM_TOKEN: TOKEN, SIM_PARENT: "1", PYTHONUTF8: "1", PYTHONDONTWRITEBYTECODE: "1", PYTHONNOUSERSITE: "1", PYTHONUNBUFFERED: "1", ...(process.env.SIM_ROOT ? {} : { SIM_RUNTIME: path.join(RES, "solvers") }) };
    if (!process.env.SIM_ROOT) for (const k of ["PYTHONPATH", "PYTHONHOME", "DYLD_LIBRARY_PATH", "DYLD_INSERT_LIBRARIES", "WM_PROJECT_DIR"]) delete env[k];
    log = ""; let out = "", done = false;
    server = spawn(python(), ["-m", "server.app"], { cwd: ROOT, env, stdio: ["pipe", "pipe", "pipe"], windowsHide: true });
    const t = setTimeout(() => { if (!done) { done = true; bad(new Error("后台服务 3 分钟内没有启动")); } }, 180000);
    server.stdout.on("data", (b) => { if (done) return; out += b; const i = out.indexOf("\n"); if (i > 0) { try { port = JSON.parse(out.slice(0, i)).port; done = true; clearTimeout(t); ok(); } catch { out = out.slice(i + 1); } } });
    server.stderr.on("data", (b) => { log = (log + b).slice(-20000); try { const d = path.join(data, ".日志"); fs.mkdirSync(d, { recursive: true }); fs.appendFileSync(path.join(d, "后台服务.log"), b); } catch { /* 磁盘满了也不影响使用 */ } });
    server.on("error", (e) => { if (!done) { done = true; clearTimeout(t); bad(e); } });
    server.on("exit", (code) => { clearTimeout(t); server = null; if (!done) { done = true; bad(new Error(log.trim().split("\n").slice(-12).join("\n") || `退出代码 ${code}`)); } else if (!quitting) crashed(); });
  });
}
async function crashed() {
  const { response } = await dialog.showMessageBox(win && !win.isDestroyed() ? win : undefined, { type: "error", message: "后台服务意外退出", detail: log.trim().split("\n").slice(-8).join("\n"), buttons: ["重新启动", "退出"], defaultId: 0, noLink: true });
  if (response) return app.quit();
  try { await start(); load(); } catch (e) { failed(e); }
}
function failed(e) { dialog.showErrorBox("软件没有启动成功", `${e.message}\n\n可以重新打开试试。仍然不行时，把这段内容发给开发者。`); quitting = true; app.exit(1); }
const call = (p, o = {}) => fetch(`http://127.0.0.1:${port}${p}`, { ...o, headers: { "x-token": TOKEN, ...(o.headers || {}) } });

// ---------------------------------------------------------------- 窗口
const origin = () => `http://127.0.0.1:${port}`;
const load = () => win.loadURL(`${origin()}/open?token=${TOKEN}`);
function create() {
  const dark = nativeTheme.shouldUseDarkColors, { width: W, height: H } = screen.getPrimaryDisplay().workAreaSize, on = ({ workArea: a }, r) => r.x < a.x + a.width - 100 && r.x + r.width > a.x + 100 && r.y > a.y - 20 && r.y < a.y + a.height - 60;
  let b = conf().bounds; if (!b || !screen.getAllDisplays().some((d) => on(d, b))) b = { width: Math.min(1440, W), height: Math.min(900, H) };       // 上次用的外接显示器已经拔掉时，回到主屏幕
  win = new BrowserWindow({ ...b, minWidth: Math.min(1080, W), minHeight: Math.min(680, H), title: NAME, show: false, backgroundColor: dark ? "#0d1011" : "#f3f4f4", titleBarStyle: MAC ? "hiddenInset" : "default", trafficLightPosition: { x: 16, y: 14 }, autoHideMenuBar: !MAC,
    webPreferences: { preload: path.join(__dirname, "preload.js"), contextIsolation: true, sandbox: true, nodeIntegration: false, spellcheck: false, backgroundThrottling: false } });
  win.once("ready-to-show", () => win.show());
  win.loadURL("data:text/html;charset=utf-8," + encodeURIComponent(`<!doctype html><meta charset=utf-8><style>html{height:100%;display:grid;place-content:center;justify-items:center;font:14px -apple-system,"PingFang SC","Microsoft YaHei UI",sans-serif;color:${dark ? "#a6b1af" : "#54605f"};background:${dark ? "#0d1011" : "#f3f4f4"};-webkit-app-region:drag}i{width:26px;height:26px;border:2px solid #8884;border-top-color:#d9763f;border-radius:50%;animation:a .8s linear infinite;margin:0 auto 16px;display:block}@keyframes a{to{transform:rotate(1turn)}}p{text-align:center;line-height:1.8;margin:0}</style><i></i><p>正在启动${conf().ran ? "" : "<br>第一次打开要多等一会儿"}</p>`));
  const save = () => { if (!win.isDestroyed() && !win.isMinimized() && !win.isFullScreen()) keep({ bounds: win.getBounds() }); };
  win.on("resized", save); win.on("moved", save);
  win.on("close", (e) => { if (MAC && !quitting) { e.preventDefault(); if (win.isFullScreen()) { win.once("leave-full-screen", () => win.hide()); win.setFullScreen(false); } else win.hide(); } });
  win.webContents.on("will-navigate", (e, u) => { if (!u.startsWith(origin() + "/")) { e.preventDefault(); web(u); } });
  win.webContents.setWindowOpenHandler(({ url }) => { web(url); return { action: "deny" }; });
  win.webContents.on("render-process-gone", (_e, d) => { if (!quitting && d.reason !== "clean-exit") load(); });
}
const web = (u) => { if (/^https?:\/\//.test(u) && !u.startsWith(origin())) shell.openExternal(u); };

// ---------------------------------------------------------------- 给界面用的系统功能
const mine = (f) => (e, ...a) => { if (e.senderFrame?.origin !== origin()) throw new Error("拒绝访问"); return f(...a); };
const GEO = ["step", "stp", "iges", "igs", "brep", "stl", "obj", "ply", "geomTurbo", "geomturbo", "inf", "curve", "crv"], DATA = ["csv", "txt", "dat", "xlsx", "json"], IMG = ["png", "jpg", "jpeg", "webp", "bmp", "tif", "tiff", "gif"];
ipcMain.handle("pick", mine(async () => { const r = await dialog.showOpenDialog(win, { title: "导入文件", message: "选择几何、图片或数据文件", properties: ["openFile", "multiSelections"], filters: [{ name: "几何、图片和数据", extensions: [...GEO, ...IMG, ...DATA] }, { name: "几何", extensions: GEO }, { name: "所有文件", extensions: ["*"] }] }); return r.canceled ? [] : r.filePaths; }));
ipcMain.handle("folder", mine(async (title) => { const r = await dialog.showOpenDialog(win, { title: String(title || "选择文件夹"), message: String(title || ""), defaultPath: app.getPath("downloads"), properties: ["openDirectory", "createDirectory"], buttonLabel: "选择" }); return r.canceled ? null : r.filePaths[0]; }));
ipcMain.handle("reveal", mine(async (p) => { p = String(p); if (!path.isAbsolute(p) || !fs.existsSync(p)) throw new Error("找不到这个位置"); if (fs.statSync(p).isDirectory()) await shell.openPath(p); else shell.showItemInFolder(p); }));
ipcMain.handle("mic", mine(() => shell.openExternal(MAC ? "x-apple.systempreferences:com.apple.preference.security?Privacy_Microphone" : "ms-settings:privacy-microphone")));      // 打开系统里管麦克风权限的那一页
// 划网格软件自己的窗口：界面里要实时播放它。只认这几个软件的窗口，别的窗口界面拿不到；mark 记下已经开着的，免得播放成用户以前打开的那一个
const MESHER = { icem: /\bicem ?cfd\b/i, turbogrid: /\bturbogrid\b/i, numeca: /\bautogrid|\bigg\b|numeca|fine[/™ ]*turbo|fidelity/i }, OTHER = /chrome|edge|firefox|opera|safari|explorer|资源管理器|notepad|记事本|word|excel|powerpoint|wps|pdf|visual studio/i;
const before = {}; let cast = 0;
ipcMain.handle("window", mine(async (key, mark) => {
  if (MAC || process.env.WAYLAND_DISPLAY || !(mark || MESHER[key])) return null;
  const t = Date.now(), of = (all, k) => all.filter((s) => MESHER[k].test(s.name) && !OTHER.test(s.name) && !s.name.startsWith(NAME)), got = await desktopCapturer.getSources({ types: ["window"], thumbnailSize: { width: 0, height: 0 } });
  if (mark) { for (const k in MESHER) before[k] = { ids: new Set(Date.now() - t < 600 ? of(got, k).map((s) => s.id) : []), at: t }; return null; }      // 列得太慢时，新窗口可能已经混在里面，不能算“以前就开着的”
  const all = of(got, key);
  const w = all.find((s) => !before[key]?.ids.has(s.id)) || (Date.now() - (before[key]?.at || 0) > 45000 ? all[0] : null);      // 有的版本会重用同一个窗口：等久了就用已经开着的
  if (w) cast = Date.now(); return w ? { id: w.id, name: w.name } : null;
}));
ipcMain.handle("theme", mine((t) => { nativeTheme.themeSource = { light: "light", dark: "dark" }[t] || "system"; }));
ipcMain.handle("pdf", mine(async (u, name) => {
  if (!String(u).startsWith(origin() + "/api/projects/")) throw new Error("地址不对");
  const w = new BrowserWindow({ show: false, width: 1000, height: 1400, webPreferences: { sandbox: true, contextIsolation: true } });
  try {
    await w.loadURL(u); await new Promise((k) => setTimeout(k, 900));
    const b = await w.webContents.printToPDF({ printBackground: true, pageSize: "A4", margins: { marginType: "custom", top: 0.5, bottom: 0.55, left: 0.45, right: 0.45 }, displayHeaderFooter: true, headerTemplate: "<span></span>", footerTemplate: '<div style="font-size:8px;width:100%;text-align:center;color:#888"><span class="pageNumber"></span> / <span class="totalPages"></span></div>' });
    let to = process.env.SIM_PDF; if (!to) { const r = await dialog.showSaveDialog(win, { title: "保存报告", defaultPath: path.join(app.getPath("downloads"), String(name || "报告.pdf")), filters: [{ name: "PDF", extensions: ["pdf"] }] }); if (r.canceled) return null; to = r.filePath; }
    fs.writeFileSync(to, b); return to;
  } finally { w.destroy(); }
}));
ipcMain.handle("moveData", mine(async () => {
  if ([...busy.values()].some(Boolean)) throw new Error("还有计算在运行，等它完成再更改");
  const r = await dialog.showOpenDialog(win, { title: "选择新的项目保存位置，已有的项目不会移动", message: "选择新的项目保存位置。已有项目不会移动，需要的话请在访达里自己搬过去", properties: ["openDirectory", "createDirectory"], buttonLabel: "用这个文件夹" });
  if (r.canceled) return; keep({ data: r.filePaths[0] }); app.relaunch(); app.quit();
}));

// ---------------------------------------------------------------- 菜单
function menu() {
  const go = (k) => () => { win?.show(); win?.webContents.send("menu", k); }, sep = { type: "separator" };
  Menu.setApplicationMenu(Menu.buildFromTemplate([
    ...(MAC ? [{ label: NAME, submenu: [{ role: "about", label: `关于${NAME}` }, sep, { label: "设置…", accelerator: "Cmd+,", click: go("settings") }, sep, { role: "hide", label: `隐藏${NAME}` }, { role: "hideOthers", label: "隐藏其他" }, { role: "unhide", label: "全部显示" }, sep, { role: "quit", label: `退出${NAME}` }] }] : []),
    { label: "文件", submenu: [{ label: "新建项目", accelerator: "CmdOrCtrl+N", click: go("new") }, { label: "导入文件…", accelerator: "CmdOrCtrl+O", click: go("import") }, { label: "导出…", accelerator: "CmdOrCtrl+E", click: go("export") }, sep, { label: "打开项目文件夹", click: () => shell.openPath(dataDir()) }, ...(MAC ? [sep, { role: "close", label: "关闭窗口" }] : [{ label: "设置…", accelerator: "Ctrl+,", click: go("settings") }, sep, { role: "quit", label: "退出" }])] },
    { label: "编辑", submenu: [{ role: "undo", label: "撤销" }, { role: "redo", label: "重做" }, sep, { role: "cut", label: "剪切" }, { role: "copy", label: "拷贝" }, { role: "paste", label: "粘贴" }, { role: "selectAll", label: "全选" }] },
    { label: "显示", submenu: [{ label: "重新载入界面", accelerator: "CmdOrCtrl+R", click: () => load() }, { role: "resetZoom", label: "实际大小" }, { role: "zoomIn", label: "放大" }, { role: "zoomOut", label: "缩小" }, sep, { role: "togglefullscreen", label: "进入或退出全屏" }, ...(process.env.SIM_ROOT ? [{ role: "toggleDevTools" }] : [])] },
    { label: "窗口", role: "window", submenu: [{ role: "minimize", label: "最小化" }, { role: "zoom", label: "缩放" }, sep, { role: "front", label: "前置全部窗口" }] },
    { label: "帮助", role: "help", submenu: [{ label: "打开日志文件夹", click: () => shell.openPath(path.join(dataDir(), ".日志")) }, ...(MAC ? [] : [{ label: "关于", click: () => app.showAboutPanel() }])] },
  ]));
  app.setAboutPanelOptions({ applicationName: NAME, applicationVersion: VERSION, version: "", copyright: "计算由开源求解器 OpenFOAM、CalculiX、Gmsh 完成" });
}

// ---------------------------------------------------------------- 计算时不休眠，算完发通知
async function watch() {
  if (!port || !server) return;
  let list; try { list = await (await call("/api/projects")).json(); } catch { return; }
  for (const p of list) {
    const was = busy.get(p.id), now = p.busy && !p.waiting;
    if (was && !now && !win.isFocused() && Notification.isSupported()) { const n = new Notification({ title: p.name, body: p.waiting ? "在等你回答" : "已经做完" }); n.on("click", () => { win.show(); win.focus(); }); n.show(); }
    busy.set(p.id, now);
  }
  const any = list.some((p) => p.busy);
  if (any && blocker === null) blocker = powerSaveBlocker.start("prevent-app-suspension");
  if (!any && blocker !== null) { powerSaveBlocker.stop(blocker); blocker = null; }
}

app.whenReady().then(async () => {
  menu(); create();
  if (WIN && !process.env.SIM_ROOT) try {                               // 开始菜单的快捷方式带上标识，系统通知才能显示软件的名字和图标
    const f = path.join(app.getPath("appData"), "Microsoft", "Windows", "Start Menu", "Programs", `${NAME}.lnk`);
    if (fs.existsSync(f) && shell.readShortcutLink(f).appUserModelId !== "cn.simplatform.desktop") shell.writeShortcutLink(f, "update", { target: process.execPath, appUserModelId: "cn.simplatform.desktop" });
  } catch { /* 没有快捷方式也能用 */ }
  // 只有自己的界面能用麦克风（语音输入），不给摄像头；Mac 上第一次用时由系统询问
  const own = (u) => { try { return new URL(u).origin === origin(); } catch { return false; } };
  session.defaultSession.setPermissionRequestHandler(async (_w, p, ok, d) => {
    if (p === "display-capture") return ok(own(d.requestingUrl || d.securityOrigin || "") && Date.now() - cast < 20000);      // 只给上面刚找到的那个划网格软件的窗口
    if (p !== "media") return ok(["clipboard-sanitized-write", "fullscreen"].includes(p));
    if (!own(d.requestingUrl || d.securityOrigin || "") || !d.mediaTypes?.length || d.mediaTypes.some((x) => x !== "audio")) return ok(false);
    ok(MAC && systemPreferences.getMediaAccessStatus("microphone") !== "granted" ? await systemPreferences.askForMediaAccess("microphone").catch(() => false) : true);
  });
  session.defaultSession.setPermissionCheckHandler((_w, p, from, d) => (p === "media" ? own(from) && d.mediaType !== "video" : ["clipboard-sanitized-write", "fullscreen"].includes(p)));
  try { await start(); } catch (e) { return failed(e); }
  load(); keep({ ran: true }); poll = setInterval(watch, 4000);
});
app.on("activate", () => { if (win) win.show(); });
app.on("window-all-closed", () => { if (!MAC) app.quit(); });
app.on("before-quit", async (e) => {
  if (quitting) return;
  e.preventDefault();
  let run = []; try { run = (await (await call("/api/projects")).json()).filter((p) => p.busy); } catch { /* 服务已经不在 */ }
  if (run.length && !process.env.SIM_QUIET) { win?.show(); const { response } = await dialog.showMessageBox(win, { type: "warning", message: "还有任务在运行，确定退出吗？", detail: `${run.map((p) => p.name).join("、")}\n退出会停止计算，已经保存的结果还在。`, buttons: ["继续运行", "停止并退出"], defaultId: 0, cancelId: 0, noLink: true }); if (!response) return; }
  quitting = true; clearInterval(poll); win?.hide();
  if (server) { const s = server; await new Promise((ok) => { const t = setTimeout(() => { s.kill("SIGKILL"); ok(); }, 9000); s.once("exit", () => { clearTimeout(t); ok(); }); s.stdin.end(); }); }
  app.quit();
});
process.on("SIGTERM", () => app.quit());
