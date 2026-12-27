import { useEffect, useMemo, useState } from "react";
import { FileText, Folder, FileDown, FolderOpen, Printer, RotateCw, ChevronRight, File as F0 } from "lucide-react";
import { act, set, toast } from "../store.js";
import { desktop, file, get, of, OS, post, save, text } from "../api.js";
import { Btn, Empty, Spin, size } from "./bits.jsx";
import { Code } from "./Editor.jsx";

export function Report({ c, pid, busy }) {
  const r = c.report, src = r && file(pid, r.file, `&v=${r.stamp}`), [wait, setWait] = useState(false);
  const pdf = async () => { setWait(true); try { const p = await desktop.pdf(new URL(src, location.href).href, "报告.pdf"); if (p) toast(`已保存到 ${p}`, "ok"); } catch (e) { toast("导出 PDF 没有成功：" + e.message); } finally { setWait(false); } };
  if (!r) return <div className="page"><Empty icon={FileText} title="还没有报告">{c.run ? "报告会写清楚几何、设置、网格、结果和图表" : "算完以后可以生成报告"}{c.run && <Btn main icon={FileText} disabled={busy} onClick={() => act("report")}>生成报告</Btn>}</Empty></div>;
  return <div className="report"><header>{c.status.solve === "stale" && <span className="warn sm">结果需要更新，这份报告对应改之前的计算</span>}<span className="grow" /><Btn small icon={RotateCw} disabled={busy || !c.run} onClick={() => act("report")}>更新报告</Btn><Btn small icon={FileDown} onClick={() => save(src + "&download=true", "报告.html")}>存成网页</Btn>{desktop?.pdf && <Btn small main icon={wait ? undefined : Printer} disabled={wait} onClick={pdf}>{wait && <Spin />}存成 PDF</Btn>}</header><iframe key={src} title="报告" src={src} /></div>;
}

const TEXT = /\.(py|ya?ml|json|jsonl|txt|csv|log|inp|dat|md|html?|geo|msh|foam|cvg|sta|frd)$/i, IMG = /\.(png|jpe?g|webp|gif|svg)$/i;
export function Files({ pid }) {
  const [all, setAll] = useState(null), [open, setOpen] = useState(new Set()), [sel, setSel] = useState(null), [body, setBody] = useState(null);
  useEffect(() => { get(`${of(pid)}/files`).then(setAll).catch((e) => toast(e.message)); }, [pid]);
  useEffect(() => { setBody(null); if (!sel || IMG.test(sel.name)) return; let off; text(file(pid, sel.path)).then((t) => !off && setBody(t.slice(0, 300000))).catch((e) => !off && setBody({ e: e.message })); return () => { off = true; }; }, [sel]);
  const rows = useMemo(() => (all || []).filter((f) => { const p = f.path.split("/"); return p.slice(0, -1).every((_, i) => open.has(p.slice(0, i + 1).join("/"))); }), [all, open]);
  const reveal = async (path) => { const { path: q } = await post(`${of(pid)}/reveal`, { path }); if (desktop) desktop.reveal(q); else toast(q, "info"); };
  if (!all) return <div className="center"><Spin big /></div>;
  return <div className="files"><div className="tree"><header><Btn small icon={FolderOpen} onClick={() => reveal(sel?.path || "")}>{OS.reveal}</Btn></header>{rows.map((f) => <button key={f.path} className={sel?.path === f.path ? "on" : ""} style={{ paddingLeft: 12 + 15 * f.depth }} onClick={() => { if (f.dir) { const o = new Set(open); o.has(f.path) ? o.delete(f.path) : o.add(f.path); setOpen(o); } else setSel(f); }}>{f.dir ? <ChevronRight size={12} className={"chev" + (open.has(f.path) ? " down" : "")} /> : <i className="gap" />}{f.dir ? <Folder size={14} /> : <F0 size={14} />}<span>{f.name}</span><em className="num">{f.dir ? "" : size(f.size)}</em></button>)}</div>
    <div className="peek">{!sel ? <Empty icon={F0} title="选一个文件查看" /> : <><header><b>{sel.name}</b><span className="mute sm num">{size(sel.size)}，{new Date(sel.time * 1000).toLocaleString("zh-CN", { hour12: false })}</span><span className="grow" /><Btn small icon={FileDown} onClick={() => save(file(pid, sel.path, "&download=true"), sel.name)}>另存为</Btn></header>{IMG.test(sel.name) ? <div className="pic"><img src={file(pid, sel.path)} alt={sel.name} /></div> : body == null ? <div className="center"><Spin /></div> : body.e ? <Empty icon={F0} title={body.e} /> : /\.(py|ya?ml)$/.test(sel.name) ? <Code text={body} lang={sel.name.endsWith(".py") ? "python" : "yaml"} /> : <pre className="raw">{body}</pre>}</>}</div></div>;
}
