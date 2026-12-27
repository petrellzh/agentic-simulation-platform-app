// 和本机服务通信；桌面外壳提供的功能（系统对话框、打开文件夹）在 window.desktop 里
export const desktop = window.desktop || null;
// 各系统的叫法
const mac = desktop ? desktop.mac : /Mac/.test(navigator.platform);
export const OS = mac ? { reveal: "在访达中显示", bin: "废纸篓", key: "⌘" } : { reveal: "在文件夹中显示", bin: "回收站", key: "Ctrl" };

async function fail(r) {
  let m = `请求失败（${r.status}）`, code;
  try { const q = await r.json(); m = q.error || m; code = q.code; } catch { /* 不是 JSON */ }
  const e = new Error(m); e.code = code; throw e;
}
async function call(method, path, body, raw) {
  let r;
  try { r = await fetch(path, { method, headers: body && !raw ? { "content-type": "application/json" } : undefined, body: raw ? body : body ? JSON.stringify(body) : undefined }); }
  catch { throw new Error("后台服务没有响应"); }
  if (!r.ok) await fail(r);
  return r;
}
export const get = (p) => call("GET", p).then((r) => r.json());
export const post = (p, b = {}) => call("POST", p, b).then((r) => r.json());
export const patch = (p, b) => call("PATCH", p, b).then((r) => r.json());
export const del = (p) => call("DELETE", p).then((r) => r.json());
export const bin = (p, b) => call(b ? "POST" : "GET", p, b).then((r) => r.arrayBuffer());
export const text = (p) => call("GET", p).then((r) => r.text());
export const of = (pid) => `/api/projects/${encodeURIComponent(pid)}`;
export const file = (pid, path, extra = "") => `${of(pid)}/file?path=${encodeURIComponent(path)}${extra}`;
export function upload(pid, f, name) { const d = new FormData(); d.append("file", f); d.append("name", name || f.name); return call("POST", `${of(pid)}/upload`, d, true).then((r) => r.json()); }

export function save(blob, name) {                                    // 保存到本地：弹系统的保存对话框
  const u = typeof blob === "string" ? blob : URL.createObjectURL(blob), a = document.createElement("a");
  a.href = u; a.download = name; document.body.appendChild(a); a.click(); a.remove();
  if (typeof blob !== "string") setTimeout(() => URL.revokeObjectURL(u), 60000);
}
