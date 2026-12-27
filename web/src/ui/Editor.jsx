import { useEffect, useRef } from "react";
import { EditorView, basicSetup } from "codemirror";
import { EditorState } from "@codemirror/state";
import { keymap } from "@codemirror/view";
import { HighlightStyle, StreamLanguage, syntaxHighlighting, indentUnit } from "@codemirror/language";
import { indentWithTab } from "@codemirror/commands";
import { python } from "@codemirror/lang-python";
import { yaml } from "@codemirror/lang-yaml";
import { highlightTree, tags as t } from "@lezer/highlight";
import { CopyBtn } from "./bits.jsx";

const hi = HighlightStyle.define([{ tag: [t.keyword, t.bool, t.null], class: "k" }, { tag: [t.string, t.special(t.string)], class: "s" }, { tag: t.number, class: "n" }, { tag: t.comment, class: "c" }, { tag: [t.function(t.variableName), t.function(t.definition(t.variableName))], class: "f" }, { tag: [t.propertyName, t.definition(t.propertyName)], class: "p" }]);
// OpenFOAM 的字典文件
const foam = () => StreamLanguage.define({
  name: "foam", startState: () => ({ c: false }), languageData: { commentTokens: { line: "//", block: { open: "/*", close: "*/" } } },
  token: (s, q) => {
    if (q.c) { if (s.skipTo("*/")) { s.match("*/"); q.c = false; } else s.skipToEnd(); return "comment"; }
    if (s.eatSpace()) return null;
    if (s.match("//")) { s.skipToEnd(); return "comment"; }
    if (s.match("/*")) { q.c = true; return "comment"; }
    if (s.match(/^"(?:[^"\\]|\\.)*"/)) return "string";
    if (s.match(/^#\w+/)) return "keyword";
    if (s.match(/^\$[\w.:{}]+/)) return "atom";
    if (s.match(/^[-+]?(?:\d+\.?\d*|\.\d+)(?:[eE][-+]?\d+)?(?![\w.])/)) return "number";
    if (s.match(/^[A-Za-z_][\w.:]*/)) return s.sol() || /^\s*[\w.:]+$/.test(s.string.slice(0, s.pos)) ? "variableName.function" : null;
    s.next(); return null;
  },
});
const LANG = { python, yaml, foam };

export function Editor({ value, lang, onSave, onChange, readOnly }) {
  const el = useRef(), v = useRef(), cb = useRef({}); cb.current = { onSave, onChange };
  useEffect(() => {
    v.current = new EditorView({ parent: el.current, state: EditorState.create({ doc: value, extensions: [
      keymap.of([{ key: "Mod-s", preventDefault: true, run: (e) => (cb.current.onSave?.(e.state.doc.toString()), true) }, { key: "Mod-Enter", run: (e) => (cb.current.onSave?.(e.state.doc.toString()), true) }, indentWithTab]),
      basicSetup, LANG[lang](), syntaxHighlighting(hi), indentUnit.of(lang === "yaml" ? "  " : "    "), EditorState.readOnly.of(!!readOnly), EditorView.updateListener.of((u) => u.docChanged && cb.current.onChange?.(u.state.doc.toString()))] }) });
    return () => v.current.destroy();
  }, [lang, readOnly]);
  useEffect(() => { const d = v.current?.state.doc.toString(); if (d !== undefined && d !== value) v.current.dispatch({ changes: { from: 0, to: d.length, insert: value } }); }, [value]);
  return <div className="editor" ref={el} />;
}

export function Code({ text, lang }) {                                 // 只读的代码块，带高亮
  const el = useRef();
  useEffect(() => {
    const out = document.createDocumentFragment(); let at = 0;
    const put = (a, b, c) => { if (b > a) { const s = document.createElement("span"); if (c) s.className = c; s.textContent = text.slice(a, b); out.appendChild(s); } };
    highlightTree(LANG[lang]().language.parser.parse(text), hi, (a, b, c) => { put(at, a); put(a, b, c); at = b; }); put(at, text.length);
    el.current.replaceChildren(out);
  }, [text, lang]);
  return <div className="code"><CopyBtn text={text} /><pre ref={el} /></div>;
}
