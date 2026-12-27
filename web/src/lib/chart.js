// 图表：界面和报告共用。纯 SVG，没有依赖。
// spec = { title, kind: "line" | "scatter" | "bar", x: {label, unit, log, range: [下限或 null, 上限或 null]}, y: {同 x, flip: 上下颠倒},
//          series: [{name, x: [], y: [], dash, points}], refs: [{y|x, label}], note, categories: [], edges: [直方图各段的分界] }
const NS = "http://www.w3.org/2000/svg";
const el = (n, a = {}, p) => { const e = document.createElementNS(NS, n); for (const k in a) if (a[k] != null) e.setAttribute(k, a[k]); if (p) p.appendChild(e); return e; };
const div = (c, p, t) => { const e = document.createElement("div"); e.className = c; if (t != null) e.textContent = t; if (p) p.appendChild(e); return e; };

export function fmt(v, n = 4) {
  if (v == null || !isFinite(v)) return "—";
  if (v === 0) return "0";
  const a = Math.abs(v);
  if (a >= Math.max(1e5, 10 ** n) || a < 1e-3) { const [m, e] = v.toExponential(Math.max(n - 1, 0)).split("e"); return `${+m}×10${[...String(+e)].map((c) => "⁰¹²³⁴⁵⁶⁷⁸⁹"[c] ?? "⁻").join("")}`; }
  return String(+v.toPrecision(n));
}
const unitText = (a) => (a?.unit ? `${a.label || ""}（${a.unit}）` : a?.label || "");

export function ticks(lo, hi, n) {
  if (!(hi - lo > 1e-9 * Math.max(Math.abs(lo), Math.abs(hi)))) return [lo];      // 几乎相等时步长小到加不动，会一直循环
  const s0 = (hi - lo) / Math.max(n, 1), p = 10 ** Math.floor(Math.log10(s0)), r = s0 / p;
  const s = (r > 7.07 ? 10 : r > 3.16 ? 5 : r > 1.41 ? 2 : 1) * p, out = [];
  for (let k = Math.ceil(lo / s - 1e-9), e = Math.min(hi / s + 1e-9, k + 200); k <= e; k++) out.push(+(k * s).toPrecision(12));
  return out.length < 2 && n < 20 ? ticks(lo, hi, n * 2) : out;
}
// 刻度的文字：位数刚好分得开相邻两个
export const tickText = (T, log) => { if (log) return T.map((v) => fmt(v, 2)); const d = Math.max(...T.map(Math.abs)); const n = T.length > 1 ? Math.min(8, Math.max(1, Math.ceil(Math.log10(d / Math.abs(T[1] - T[0])) + 1.3))) : 4; return T.map((v) => fmt(v, n)); };
function logTicks(lo, hi, n) {
  const a = Math.ceil(Math.log10(lo) - 1e-9), b = Math.floor(Math.log10(hi) + 1e-9), k = Math.max(1, Math.ceil((b - a + 1) / Math.max(n, 2))), out = [];
  for (let e = a; e <= b; e += k) out.push(10 ** e);
  return out.length > 1 ? out : ticks(lo, hi, n).filter((v) => v > 0);
}
function range(vals, log, pad, zero) {
  let lo = Infinity, hi = -Infinity;
  for (const v of vals) if (v != null && isFinite(v) && (!log || v > 0)) { if (v < lo) lo = v; if (v > hi) hi = v; }
  if (lo > hi) return log ? [0.1, 1] : [0, 1];
  if (zero) { lo = Math.min(lo, 0); hi = Math.max(hi, 0); }
  if (log) return lo === hi ? [lo / 3, hi * 3] : [lo / (hi / lo) ** pad, hi * (hi / lo) ** pad];
  if (hi - lo <= 1e-9 * Math.max(Math.abs(lo), Math.abs(hi))) { const d = Math.abs(lo) * 0.1 || 1; return [lo - d, hi + d]; }
  const d = (hi - lo) * pad;
  return [zero && lo === 0 ? 0 : lo - d, zero && hi === 0 ? 0 : hi + d];
}
const limit = (auto, q, log) => {                                      // 用户自己定的坐标范围，可以只定一头
  const r = q?.range; if (!r) return auto;
  let a = r[0] ?? auto[0]; const b = r[1] ?? auto[1]; if (log && !(a > 0)) a = auto[0];
  return b > a ? [a, b] : auto;
};
// 点太多时每个像素列只留最大、最小，形状不变
function thin(P, w) {
  if (P.length <= w * 3) return P;
  const out = []; let i = 0;
  while (i < P.length) {
    const c = Math.floor(P[i][0]); let a = P[i], b = P[i], j = i;
    while (j < P.length && Math.floor(P[j][0]) === c) { if (P[j][1] < a[1]) a = P[j]; if (P[j][1] > b[1]) b = P[j]; j++; }
    if (a === b) out.push(a); else out.push(...(a[0] <= b[0] && P.indexOf(a, i) < P.indexOf(b, i) ? [a, b] : [b, a]));
    i = j;
  }
  return out;
}

export function csv(spec) {
  const q = (s) => (/[",\n]/.test(s) ? `"${s.replace(/"/g, '""')}"` : s), xs = unitText(spec.x) || "x", yu = spec.y?.unit ? `（${spec.y.unit}）` : "";
  if (spec.kind === "bar") return "\ufeff" + [[xs, ...spec.series.map((s) => s.name + yu)].map(q).join(","), ...spec.categories.map((c, i) => [q(String(c)), ...spec.series.map((s) => s.y[i] ?? "")].join(","))].join("\n");
  const same = spec.series.every((s) => s.x.length === spec.series[0].x.length && s.x.every((v, i) => v === spec.series[0].x[i]));
  if (same) return "\ufeff" + [[xs, ...spec.series.map((s) => s.name + yu)].map(q).join(","), ...spec.series[0].x.map((v, i) => [v, ...spec.series.map((s) => s.y[i] ?? "")].join(","))].join("\n");
  const n = Math.max(...spec.series.map((s) => s.x.length));
  return "\ufeff" + [spec.series.flatMap((s) => [`${s.name} ${xs}`, s.name + yu]).map(q).join(","), ...Array.from({ length: n }, (_, i) => spec.series.flatMap((s) => [s.x[i] ?? "", s.y[i] ?? ""]).join(","))].join("\n");
}

export function chart(host, spec, opts = {}) {
  host.classList.add("chart");
  host.textContent = "";
  const head = div("chart-head", host), title = div("chart-title", head), tools = div("chart-tools", head), legend = div("chart-legend", host), plot = div("chart-plot", host), table = div("chart-table", host), note = div("chart-note", host), tip = div("chart-tip", plot);
  tip.hidden = true; table.hidden = true;
  const button = (t, f) => { const b = document.createElement("button"); b.type = "button"; b.textContent = t; b.onclick = f; tools.appendChild(b); return b; };
  let W = 0, showTable = false, state = null;
  const bt = button("看数据", () => { showTable = !showTable; bt.textContent = showTable ? "看图" : "看数据"; table.hidden = !showTable; plot.hidden = showTable; draw(); });
  const save = (blob, name) => { if (opts.onSave) return opts.onSave(blob, name); const a = document.createElement("a"); a.href = URL.createObjectURL(blob); a.download = name; a.click(); setTimeout(() => URL.revokeObjectURL(a.href), 5000); };
  const fname = () => (spec.title || "图表").replace(/[\\/:*?"<>|]/g, "_");
  button("存 CSV", async () => { const q = (await opts.onCsv?.()) || spec; save(new Blob([csv(q)], { type: "text/csv" }), fname() + ".csv"); });
  button("存图", () => png(plot.querySelector("svg"), spec, (b) => save(b, fname() + ".png")));

  function draw() {
    title.textContent = spec.title || "";
    note.textContent = spec.note || ""; note.hidden = !spec.note;
    legend.textContent = "";
    const S = (spec.series || []).map((s, i) => ({ ...s, i: s.color ?? i % 8 }));
    if (S.length > 1) for (const s of S) { const k = div("chart-key", legend); const m = document.createElement("i"); m.style.background = `var(--c${s.i + 1})`; if (s.dash) m.className = "dash"; if (spec.kind === "scatter" || spec.kind === "bar" || s.points) m.className = "dot"; k.appendChild(m); k.appendChild(document.createTextNode(s.name)); }
    legend.hidden = S.length < 2;
    if (showTable) return fill();
    W = plot.clientWidth || opts.width || 640;
    const H = opts.height || Math.round(Math.min(Math.max(W * 0.46, 190), 360));
    plot.querySelector("svg")?.remove();
    const g = el("svg", { width: W, height: H, viewBox: `0 0 ${W} ${H}`, role: "img", "aria-label": spec.title || "图表" });
    plot.insertBefore(g, tip);
    if (!S.some((s) => s.y.some((v) => v != null && isFinite(v)))) { el("text", { x: W / 2, y: H / 2, class: "ax", "text-anchor": "middle" }, g).textContent = "还没有数据"; state = null; return; }
    (spec.kind === "bar" ? bars : lines)(g, S, H);
  }

  function frame(g, H, yr, ylog, left) {
    const m = { l: left, r: 14, t: 10, b: 40 }, part = (v) => (ylog ? Math.log(v / yr[0]) / Math.log(yr[1] / yr[0]) : (v - yr[0]) / (yr[1] - yr[0])), y = (v) => m.t + (H - m.t - m.b) * (spec.y?.flip ? part(v) : 1 - part(v));
    return { m, y };
  }
  const yTicks = (yr, ylog, H) => (ylog ? logTicks : ticks)(yr[0], yr[1], Math.max(3, Math.round(H / 52))).filter((v) => v >= yr[0] * (1 - 1e-9) - 1e-300 && v <= yr[1] + Math.abs(yr[1]) * 1e-9);
  const width = (L) => Math.max(...L.map((t) => [...t].reduce((a, c) => a + (c > "\u2e80" ? 12 : "⁰¹²³⁴⁵⁶⁷⁸⁹⁻".includes(c) ? 4.5 : 6.8), 0)));

  function yAxis(g, T, L, y, m, H, zero) {
    T.forEach((v, i) => { el("line", { x1: m.l, x2: W - m.r, y1: y(v), y2: y(v), class: zero && v === 0 ? "base" : "grid" }, g); el("text", { x: m.l - 8, y: y(v) + 4, "text-anchor": "end", class: "ax" }, g).textContent = L[i]; });
    const t = unitText(spec.y);
    if (t) el("text", { transform: `translate(13 ${m.t + (H - m.t - m.b) / 2}) rotate(-90)`, "text-anchor": "middle", class: "axl" }, g).textContent = t;
  }

  function lines(g, S, H) {
    const xl = !!spec.x?.log, yl = !!spec.y?.log;
    const xr = limit(range(S.flatMap((s) => s.x).concat((spec.refs || []).map((r) => r.x)), xl, spec.kind === "scatter" || spec.series.some((s) => s.points || s.marks) ? 0.04 : 0), spec.x, xl), refs = (spec.refs || []).map((r) => r.y), full = range(S.flatMap((s) => s.y).concat(refs), yl, 0.06), tail = S.every((s) => s.y.length >= 60) && !yl && spec.kind !== "scatter" && /时间|步/.test(spec.x?.label) ? range(S.flatMap((s) => s.y.slice(Math.ceil(s.y.length * 0.05))).concat(refs), yl, 0.06) : full, cut = !spec.y?.range && full[1] - full[0] > 3 * (tail[1] - tail[0]) && tail[1] - tail[0] > 1e-9 * Math.abs(tail[1]), yr = limit(cut ? tail : full, spec.y, yl);
    if (cut) { note.hidden = false; note.textContent = (spec.note ? spec.note + "　" : "") + "开头的尖峰超出了坐标范围，看数据里有完整数值。"; }
    const T = yTicks(yr, yl, H), L = tickText(T, yl), { m, y } = frame(g, H, yr, yl, Math.max(width(L) + 16 + (unitText(spec.y) ? 18 : 0), 44));
    const x = (v) => m.l + (W - m.l - m.r) * (xl ? Math.log(v / xr[0]) / Math.log(xr[1] / xr[0]) : (v - xr[0]) / (xr[1] - xr[0]));
    yAxis(g, T, L, y, m, H);
    const X = (xl ? logTicks : ticks)(xr[0], xr[1], Math.max(3, Math.round(W / 95))).filter((v) => v >= xr[0] - 1e-300 && v <= xr[1] * (1 + 1e-9)), XL = tickText(X, xl);
    el("line", { x1: m.l, x2: W - m.r, y1: H - m.b, y2: H - m.b, class: "base" }, g);
    X.forEach((v, i) => { el("line", { x1: x(v), x2: x(v), y1: H - m.b, y2: H - m.b + 4, class: "base" }, g); el("text", { x: x(v), y: H - m.b + 17, "text-anchor": "middle", class: "ax" }, g).textContent = XL[i]; });
    el("text", { x: m.l + (W - m.l - m.r) / 2, y: H - 5, "text-anchor": "middle", class: "axl" }, g).textContent = unitText(spec.x);
    const id = "c" + Math.random().toString(36).slice(2), cp = el("clipPath", { id }, el("defs", {}, g));
    el("rect", { x: m.l, y: m.t - 2, width: W - m.l - m.r, height: H - m.t - m.b + 4 }, cp);
    const body = el("g", { "clip-path": `url(#${id})` }, g);
    for (const r of spec.refs || []) {
      if (r.y != null) { el("line", { x1: m.l, x2: W - m.r, y1: y(r.y), y2: y(r.y), class: "ref" }, body); if (r.label) el("text", { x: W - m.r - 4, y: y(r.y) - 5, "text-anchor": "end", class: "ax" }, g).textContent = r.label; }
      if (r.x != null) { el("line", { x1: x(r.x), x2: x(r.x), y1: m.t, y2: H - m.b, class: "ref" }, body); if (r.label) el("text", { x: x(r.x) + 5, y: m.t + 11, class: "ax" }, g).textContent = r.label; }
    }
    const pts = S.map((s) => s.x.map((v, i) => [v, s.y[i]]).filter(([a, b]) => a != null && b != null && isFinite(a) && isFinite(b) && (!xl || a > 0) && (!yl || b > 0)));
    S.forEach((s, i) => {
      const P = pts[i].map(([a, b]) => [x(a), y(b)]), col = `var(--c${s.i + 1})`, dots = spec.kind === "scatter" || s.points || P.length < 2;
      if (!dots) el("path", { d: "M" + thin(P, W).map((p) => p[0].toFixed(1) + " " + p[1].toFixed(1)).join("L"), class: "ln", style: `stroke:${col}`, "stroke-dasharray": s.dash ? "6 4" : null }, body);
      if ((dots || s.marks) && P.length <= 20000) { const n = P.length, r = n <= 60 ? 4.5 : n <= 400 ? 2.6 : 1.7; P.forEach((p) => el("circle", { cx: p[0].toFixed(1), cy: p[1].toFixed(1), r, class: n <= 60 ? "pt" : "pt many", style: `fill:${col}` }, body)); }
    });
    const cross = el("line", { y1: m.t, y2: H - m.b, class: "cross", visibility: "hidden" }, g), marks = S.map((s) => el("circle", { r: 4.5, class: "pt", style: `fill:var(--c${s.i + 1})`, visibility: "hidden" }, g));
    const hit = el("rect", { x: m.l, y: m.t, width: W - m.l - m.r, height: H - m.t - m.b, fill: "transparent" }, g);
    const near = (P, v) => { let a = 0, b = P.length - 1; if (spec.kind === "scatter" || !sorted(P)) { let k = 0; P.forEach((p, i) => { if (Math.abs(p[0] - v) < Math.abs(P[k][0] - v)) k = i; }); return k; } while (b - a > 1) { const c = (a + b) >> 1; if (P[c][0] < v) a = c; else b = c; } return Math.abs(P[a][0] - v) < Math.abs(P[b][0] - v) ? a : b; };
    const cloud = S.map((s, i) => (spec.kind === "scatter" || s.points) && pts[i].length > 60);
    hit.onpointermove = (e) => {
      const at = g.getBoundingClientRect(), px = e.clientX - at.left, py = e.clientY - at.top;
      if (cloud.some(Boolean)) {                                       // 散点很多时找离鼠标最近的那一个
        let k = null, d = 900; pts.forEach((P, i) => P.forEach((p) => { const q = (x(p[0]) - px) ** 2 + (y(p[1]) - py) ** 2; if (q < d) { d = q; k = [i, p]; } }));
        cross.setAttribute("visibility", "hidden"); marks.forEach((c, i) => c.setAttribute("visibility", k?.[0] === i ? "visible" : "hidden"));
        if (!k) { tip.hidden = true; return; }
        const [i, p] = k; marks[i].setAttribute("cx", x(p[0])); marks[i].setAttribute("cy", y(p[1])); tip.textContent = "";
        div("chart-tip-x", tip, `${spec.x?.label || "x"} ${fmt(p[0], 5)}${spec.x?.unit ? " " + spec.x.unit : ""}`); row(S[i], p[1]); return place(x(p[0]), y(p[1]));
      }
      const f = (px - m.l) / (W - m.l - m.r), v = xl ? xr[0] * (xr[1] / xr[0]) ** f : xr[0] + f * (xr[1] - xr[0]);
      let best = null; const rows = [];
      pts.forEach((P, i) => { if (!P.length) return marks[i].setAttribute("visibility", "hidden"); const p = P[near(P, v)]; if (best == null || Math.abs(p[0] - v) < Math.abs(best - v)) best = p[0]; rows.push([S[i], p, i]); });
      if (best == null) return;
      const bx = x(best); cross.setAttribute("x1", bx); cross.setAttribute("x2", bx); cross.setAttribute("visibility", "visible");
      tip.textContent = ""; div("chart-tip-x", tip, `${spec.x?.label || "x"} ${fmt(best, 5)}${spec.x?.unit ? " " + spec.x.unit : ""}`);
      rows.forEach(([s, p, i]) => { const ok = Math.abs(x(p[0]) - bx) < 24; marks[i].setAttribute("visibility", ok ? "visible" : "hidden"); if (!ok) return; marks[i].setAttribute("cx", x(p[0])); marks[i].setAttribute("cy", y(p[1])); row(s, p[1]); });
      place(bx, e.clientY - g.getBoundingClientRect().top);
    };
    hit.onpointerleave = () => { tip.hidden = true; cross.setAttribute("visibility", "hidden"); marks.forEach((k) => k.setAttribute("visibility", "hidden")); };
  }
  const sorted = (P) => { for (let i = 1; i < P.length; i++) if (P[i][0] < P[i - 1][0]) return false; return true; };
  const row = (s, v) => { const r = div("chart-tip-r", tip), k = document.createElement("i"); k.style.background = `var(--c${s.i + 1})`; r.appendChild(k); div("v", r, `${fmt(v, 5)}${spec.y?.unit ? " " + spec.y.unit : ""}`); if ((spec.series || []).length > 1) div("n", r, s.name); };
  const place = (px, py) => { tip.hidden = false; const w = tip.offsetWidth, h = tip.offsetHeight; tip.style.left = (px + 14 + w > W ? Math.max(0, px - 14 - w) : px + 14) + "px"; tip.style.top = Math.max(0, py - h - 10) + "px"; };

  function bars(g, S, H) {
    const yr = range(S.flatMap((s) => s.y).concat((spec.refs || []).map((r) => r.y)), false, 0.08, true), T = yTicks(yr, false, H), L = tickText(T), { m, y } = frame(g, H, yr, false, Math.max(width(L) + 16 + (unitText(spec.y) ? 18 : 0), 44));
    yAxis(g, T, L, y, m, H, true);
    const n = spec.categories.length, hist = spec.edges?.length === n + 1, band = (W - m.l - m.r) / n, bw = hist ? Math.max(1, (band - 2 * S.length) / S.length) : Math.min(24, (band * 0.72 - 2 * (S.length - 1)) / S.length), y0 = y(0);
    if (hist) { const E = spec.edges, X = ticks(E[0], E[n], Math.max(3, Math.round(W / 95))), T = tickText(X); X.forEach((v, i) => { const a = m.l + (W - m.l - m.r) * (v - E[0]) / (E[n] - E[0]); el("line", { x1: a, x2: a, y1: H - m.b, y2: H - m.b + 4, class: "base" }, g); el("text", { x: a, y: H - m.b + 17, "text-anchor": "middle", class: "ax" }, g).textContent = T[i]; }); }
    const every = Math.max(1, Math.ceil(Math.max(...spec.categories.map((c) => width([String(c)]))) / Math.max(band - 6, 8)));
    spec.categories.forEach((c, i) => {
      const cx = m.l + band * (i + 0.5);
      if (!hist && i % every === 0) el("text", { x: cx, y: H - m.b + 17, "text-anchor": "middle", class: "ax" }, g).textContent = c;
      S.forEach((s, k) => {
        const v = s.y[i]; if (v == null) return;
        const x0 = cx - (S.length * bw + 2 * (S.length - 1)) / 2 + k * (bw + 2), a = y(v), r = Math.min(4, Math.abs(a - y0), bw / 2), u = v >= 0 ? 1 : -1;
        el("path", { d: `M${x0} ${y0}V${a + u * r}Q${x0} ${a} ${x0 + r} ${a}H${x0 + bw - r}Q${x0 + bw} ${a} ${x0 + bw} ${a + u * r}V${y0}Z`, style: `fill:var(--c${s.i + 1})` }, g);
        if (S.length === 1 && n <= 12) el("text", { x: cx, y: a - u * 6 + (u < 0 ? 8 : 0), "text-anchor": "middle", class: "val" }, g).textContent = fmt(v, 3);
      });
      const h = el("rect", { x: m.l + band * i, y: m.t, width: band, height: H - m.t - m.b, fill: "transparent" }, g);
      h.onpointermove = (e) => { tip.textContent = ""; div("chart-tip-x", tip, String(c)); S.forEach((s) => row(s, s.y[i])); const b = g.getBoundingClientRect(); place(e.clientX - b.left, e.clientY - b.top); };
      h.onpointerleave = () => { tip.hidden = true; };
    });
    el("text", { x: m.l + (W - m.l - m.r) / 2, y: H - 5, "text-anchor": "middle", class: "axl" }, g).textContent = unitText(spec.x);
    for (const r of spec.refs || []) if (r.y != null) { el("line", { x1: m.l, x2: W - m.r, y1: y(r.y), y2: y(r.y), class: "ref" }, g); if (r.label) el("text", { x: W - m.r - 4, y: y(r.y) - 5, "text-anchor": "end", class: "ax" }, g).textContent = r.label; }
  }

  function fill() {
    table.textContent = "";
    const rows = csv(spec).slice(1).split("\n").map((l) => l.match(/("([^"]|"")*"|[^,]*)(,|$)/g).slice(0, -1 + (l.endsWith(",") ? 1 : 0) || undefined).map((c) => c.replace(/,$/, "").replace(/^"|"$/g, "").replace(/""/g, '"')));
    const t = document.createElement("table"), step = Math.max(1, Math.ceil((rows.length - 1) / 500));
    rows.forEach((r, i) => { if (i && (i - 1) % step) return; const tr = t.insertRow(); r.forEach((c, j) => { const td = document.createElement(i ? "td" : "th"); td.textContent = i && (j || spec.kind !== "bar") && c !== "" && isFinite(+c) ? fmt(+c, 5) : c; tr.appendChild(td); }); });
    table.appendChild(t);
    if (step > 1) div("chart-note", table, `共 ${rows.length - 1} 行，这里每 ${step} 行显示一行。全部数据请存 CSV。`);
  }

  const ro = typeof ResizeObserver === "undefined" ? null : new ResizeObserver(() => { if (!showTable && plot.clientWidth && Math.abs(plot.clientWidth - W) > 1) draw(); });
  ro?.observe(plot);
  draw();
  return { update(s) { spec = s; draw(); }, destroy() { ro?.disconnect(); host.textContent = ""; } };
}

// 存图：把样式写进 SVG，放大两倍画到画布上，带标题和图例，白底
function png(svg, spec, done) {
  if (!svg) return;
  const w = svg.width.baseVal.value, h = svg.height.baseVal.value, top = (spec.title ? 30 : 8) + (spec.series.length > 1 ? 22 : 0), c = svg.cloneNode(true), css = getComputedStyle(document.documentElement);
  const light = ["#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac", "#008a17", "#6a4ce2", "#ec4647"], sub = (t) => t.replace(/var\(--c(\d)\)/g, (_, k) => light[k - 1]);
  c.querySelectorAll("[style]").forEach((e) => e.setAttribute("style", sub(e.getAttribute("style"))));
  const st = el("style", {}, c); st.textContent = "text{font:12px system-ui,-apple-system,'PingFang SC',sans-serif;fill:#666}.val{fill:#191919}.grid{stroke:#e7e7e7}.base{stroke:#c2c2c2}.ref{stroke:#666;stroke-width:1.5;stroke-dasharray:5 4}.ln{fill:none;stroke-width:2;stroke-linejoin:round}.pt{stroke:#fff;stroke-width:2}.pt.many{stroke:none;opacity:.6}.cross{display:none}";
  c.setAttribute("xmlns", NS);
  const img = new Image();
  img.onload = () => {
    const k = 2, cv = document.createElement("canvas"); cv.width = w * k; cv.height = (h + top) * k;
    const x = cv.getContext("2d"); x.scale(k, k); x.fillStyle = "#fff"; x.fillRect(0, 0, w, h + top); x.fillStyle = "#191919"; x.textBaseline = "middle"; const F = "system-ui,-apple-system,'PingFang SC',sans-serif";
    if (spec.title) { x.font = `600 14px ${F}`; x.fillText(spec.title, 12, 17); }
    if (spec.series.length > 1) { let p = 12; x.font = `12px ${F}`; spec.series.forEach((s, i) => { x.fillStyle = light[(s.color ?? i) % 8]; x.fillRect(p, top - 14, 14, 3); x.fillStyle = "#666"; x.fillText(s.name, p + 19, top - 12); p += 32 + x.measureText(s.name).width; }); }
    x.drawImage(img, 0, top, w, h); cv.toBlob(done, "image/png");
  };
  img.src = "data:image/svg+xml;charset=utf-8," + encodeURIComponent(new XMLSerializer().serializeToString(c));
}
