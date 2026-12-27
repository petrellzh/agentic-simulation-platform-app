import { Component, useEffect, useRef, useState } from "react";
import { X, Check, Copy, ChevronRight } from "lucide-react";
import { marked } from "marked";
import DOMPurify from "dompurify";
import { chart } from "../lib/chart.js";
import { useS, set } from "../store.js";
import { save } from "../api.js";

marked.setOptions({ gfm: true, breaks: true });
export function Md({ text, className = "" }) {
  const html = DOMPurify.sanitize(marked.parse(text || ""), { FORBID_TAGS: ["img", "style", "form", "input", "iframe"], FORBID_ATTR: ["style"] });
  return <div className={"md " + className} onClick={(e) => { const a = e.target.closest("a"); if (a) { e.preventDefault(); if (/^https?:/.test(a.href)) window.open(a.href, "_blank", "noopener"); } }} dangerouslySetInnerHTML={{ __html: html }} />;
}
export const Btn = ({ main, small, wide, danger, icon: I, children, className = "", ...p }) => <button className={`btn${main ? " main" : ""}${small ? " sm" : ""}${wide ? " wide" : ""}${danger ? " danger" : ""} ${className}`} {...p}>{I && <I size={small ? 13 : 15} strokeWidth={2} />}{children}</button>;
export const Icon = ({ icon: I, title, on, size = 16, className = "", ...p }) => <button className={`icon${on ? " on" : ""} ${className}`} title={title} aria-label={title} {...p}><I size={size} strokeWidth={1.9} /></button>;
export const Seg = ({ value, items, onChange, small }) => <div className={"seg" + (small ? " small" : "")} role="tablist">{items.map(([k, t, tip]) => <button key={String(k)} role="tab" title={tip} aria-selected={value === k} className={value === k ? "on" : ""} onClick={() => onChange(k)}>{t}</button>)}</div>;
export const Spin = ({ big }) => <i className={"spin" + (big ? " big" : "")} />;
export const Toggle = ({ on, onChange, children, disabled }) => <label className={"toggle" + (disabled ? " off" : "")}><input type="checkbox" checked={!!on} disabled={disabled} onChange={(e) => onChange(e.target.checked)} /><i /><span>{children}</span></label>;
export const Empty = ({ icon: I, title, children }) => <div className="empty">{I && <I size={30} strokeWidth={1.3} />}<b>{title}</b>{children && <p>{children}</p>}</div>;
export const size = (n) => (n < 1024 ? `${n} B` : n < 1048576 ? `${(n / 1024).toFixed(0)} KB` : n < 1073741824 ? `${(n / 1048576).toFixed(1)} MB` : `${(n / 1073741824).toFixed(2)} GB`);
export const dur = (s) => (s == null || !isFinite(s) ? "" : s < 90 ? `${Math.max(s, 1).toFixed(0)} 秒` : s < 5400 ? `${(s / 60).toFixed(0)} 分钟` : `${(s / 3600).toFixed(1)} 小时`);

const show = (v, n) => { const a = Math.abs(v); return a && (a < 1e-4 || a >= 1e7) ? String(v.toExponential(Math.min(n, 4) - 1)).replace(/\.?0+e/, "e").replace("e+", "e") : String(+v.toPrecision(n)); };
export function Num({ value, onCommit, disabled, className = "", placeholder, digits = 7 }) {   // 数字输入：回车或离开时才提交
  const [t, setT] = useState(null), bad = t !== null && t.trim() !== "" && !isFinite(+t);
  const done = () => { if (t === null) return; const v = +t; if (t.trim() !== "" && isFinite(v) && v !== value) onCommit(v); setT(null); };
  return <input className={`num ${bad ? "bad " : ""}${className}`} disabled={disabled} placeholder={placeholder} value={t ?? (value == null ? "" : show(+value, digits))} onFocus={(e) => e.target.select()} onChange={(e) => setT(e.target.value)} onBlur={done} onKeyDown={(e) => { if (e.key === "Enter") { e.preventDefault(); e.target.blur(); } if (e.key === "Escape") { setT(null); e.target.blur(); } }} />;
}

export class Guard extends Component {                             // 某一块出错时只换掉这一块，不让整个窗口变白；换了项目或标签页就重来
  state = { err: null };
  static getDerivedStateFromError(err) { return { err }; }
  componentDidUpdate(p) { if (this.state.err && p.on !== this.props.on) this.setState({ err: null }); }
  render() { const e = this.state.err; return e ? <div className="center solid"><div className="empty"><b>这一页显示时出错了</b><p>{String(e.message || e)}</p><Btn onClick={() => this.setState({ err: null })}>再试一次</Btn></div></div> : this.props.children; }
}

export function Chart({ spec, height, onCsv }) {                  // chart.js 自己画 SVG，这里只负责挂上去
  const el = useRef(), c = useRef(null), more = useRef(null); more.current = onCsv;
  useEffect(() => { c.current = chart(el.current, spec, { height, onSave: save, onCsv: () => more.current?.() }); return () => c.current.destroy(); }, [height]);
  useEffect(() => { c.current?.update(spec); }, [spec]);
  return <div ref={el} className="chart-box" />;
}
export function Table({ t }) {
  return <div className="tbl"><table><thead><tr>{t.columns.map((c, i) => <th key={i} className={i ? "r" : ""}>{c}</th>)}</tr></thead><tbody>{t.rows.map((r, i) => <tr key={i}>{r.map((c, j) => <td key={j} className={j ? "r num" : ""}>{typeof c === "number" ? +c.toPrecision(5) : c ?? "—"}</td>)}</tr>)}</tbody></table>{t.note && <p className="mute sm pad8">{t.note}</p>}</div>;
}
export function CopyBtn({ text }) {
  const [ok, setOk] = useState(false);
  return <Icon icon={ok ? Check : Copy} size={13} title="复制" onClick={(e) => { e.stopPropagation(); navigator.clipboard.writeText(text); setOk(true); setTimeout(() => setOk(false), 1200); }} />;
}
export function Fold({ title, open: o = false, children, right, className = "" }) {
  const [open, setOpen] = useState(o);
  return <section className={`fold ${open ? "open " : ""}${className}`}><header onClick={() => setOpen(!open)}><ChevronRight size={13} /><h3>{title}</h3><span className="grow" />{right && <span onClick={(e) => e.stopPropagation()}>{right}</span>}</header>{open && <div className="fold-body">{children}</div>}</section>;
}
export function Modal({ title, onClose, children, wide, foot }) {
  useEffect(() => { const f = (e) => e.key === "Escape" && onClose?.(); addEventListener("keydown", f); return () => removeEventListener("keydown", f); }, [onClose]);
  return <div className="shade" onMouseDown={(e) => e.target === e.currentTarget && onClose?.()}><div className={"modal" + (wide ? " wide" : "")} role="dialog" aria-label={title}><header><h2>{title}</h2>{onClose && <Icon icon={X} title="关闭" onClick={onClose} />}</header><div className="modal-body">{children}</div>{foot && <footer>{foot}</footer>}</div></div>;
}
export function Menu({ button, children, up, right }) {
  const [open, setOpen] = useState(false), el = useRef();
  useEffect(() => { if (!open) return; const f = (e) => !el.current?.contains(e.target) && setOpen(false), k = (e) => e.key === "Escape" && setOpen(false); addEventListener("pointerdown", f); addEventListener("keydown", k); return () => { removeEventListener("pointerdown", f); removeEventListener("keydown", k); }; }, [open]);
  return <div className="menu" ref={el}>{button(() => setOpen(!open), open)}{open && <div className={`pop${up ? " up" : ""}${right ? " right" : ""}`} onClick={() => setOpen(false)}>{children}</div>}</div>;
}
export function Toast() {
  const t = useS((s) => s.toast);
  return t && <div className={"toast " + t.kind} key={t.id}><span>{t.text}</span><Icon icon={X} size={14} title="关闭" onClick={() => set({ toast: null })} /></div>;
}
export function Light() {
  const l = useS((s) => s.light), close = () => set({ light: null });
  useEffect(() => { if (!l) return; const f = (e) => e.key === "Escape" && close(); addEventListener("keydown", f); return () => removeEventListener("keydown", f); }, [l]);
  return l && <div className="light" onClick={close}><img src={l.src} alt={l.title || ""} /><p>{l.title}</p></div>;
}
