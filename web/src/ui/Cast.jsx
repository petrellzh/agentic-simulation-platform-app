// 电脑里的划网格软件（ICEM CFD、TurboGrid、AutoGrid5）正在做的时候，把它的窗口搬到这里实时播放；
// 每做完一步截一张图存下来，以后回放时还能看到当时它窗口里的样子。
import { useEffect, useRef, useState } from "react";
import { Maximize2, Minimize2, Minus, MonitorPlay } from "lucide-react";
import { desktop, of } from "../api.js";
import { Icon, Spin } from "./bits.jsx";

export const NAMES = { icem: "ICEM CFD", turbogrid: "TurboGrid", numeca: "AutoGrid5" };
export const soft = (key) => (/^icem-/.test(key) ? "icem" : /^tg-/.test(key) ? "turbogrid" : /^ag-/.test(key) ? "numeca" : null);

// size：half 和平台自己的画面各占一半，big 占满，small 收成一条
function Frame({ title, live, size, setSize, hide, children }) {
  return <section className={"st-cast " + size} aria-label={title} style={hide ? { display: "none" } : undefined}>
    <header><MonitorPlay size={13} /><b>{title}</b>{live && <i className="on-air">实时</i>}<span className="grow" />{size !== "small" && <Icon icon={size === "big" ? Minimize2 : Maximize2} title={size === "big" ? "缩小" : "放大"} onClick={() => setSize(size === "big" ? "half" : "big")} />}<Icon icon={size === "small" ? Maximize2 : Minus} title={size === "small" ? "展开" : "收起"} onClick={() => setSize(size === "small" ? "half" : "small")} /></header>
    {children}</section>;
}

export default function Cast({ pid, name, which, steps, ...box }) {
  const video = useRef(), [on, setOn] = useState(false), sent = useRef(new Set());
  useEffect(() => {
    let stop = false, stream = null, timer;
    const find = async () => {
      if (stop) return;
      try {
        const w = await desktop.window(which);
        if (w && !stop) {
          stream = await navigator.mediaDevices.getUserMedia({ audio: false, video: { mandatory: { chromeMediaSource: "desktop", chromeMediaSourceId: w.id, maxWidth: 1920, maxHeight: 1200, maxFrameRate: 12 } } });
          if (stop) return stream.getTracks().forEach((t) => t.stop());
          video.current.srcObject = stream; await video.current.play().catch(() => {}); setOn(true);
          stream.getVideoTracks()[0].onended = () => { setOn(false); timer = setTimeout(find, 700); };       // 窗口关了：可能是换了一个窗口，接着找
          return;
        }
      } catch { /* 取不到画面时，平台自己画的每一步照样有 */ }
      timer = setTimeout(find, 700);
    };
    find();
    return () => { stop = true; clearTimeout(timer); stream?.getTracks().forEach((t) => t.stop()); };
  }, [which]);
  // 脚本每做完一步会停一下（look）：这时把画面截下来
  const s = steps.find((x) => x.look && !x.image && !sent.current.has(x.id));
  useEffect(() => {
    if (!s || !on) return;
    const h = setTimeout(() => {
      const v = video.current; if (!v?.videoWidth || sent.current.has(s.id)) return;
      const k = Math.min(1, 1600 / v.videoWidth), c = document.createElement("canvas"); c.width = Math.round(v.videoWidth * k); c.height = Math.round(v.videoHeight * k);
      c.getContext("2d").drawImage(v, 0, 0, c.width, c.height); sent.current.add(s.id);
      c.toBlob((b) => b && fetch(`${of(pid)}/step/${s.id}/image?case=${encodeURIComponent(name)}`, { method: "POST", body: b }).catch(() => {}), "image/jpeg", 0.86);
    }, 450);
    return () => clearTimeout(h);
  }, [s?.id, on]);
  return <Frame title={`${NAMES[which]} 的窗口`} live={on} {...box}><div className="st-video"><video ref={video} muted playsInline style={{ visibility: on ? "" : "hidden" }} />{!on && <p><Spin /><span>{`正在等 ${NAMES[which]} 的窗口打开`}</span></p>}</div></Frame>;
}

// 回放：这一步做完时，那个软件的窗口是什么样
export function Shot({ src, which, ...box }) {
  const t = `${NAMES[which]} 当时的窗口`;
  return <Frame title={t} {...box}><div className="st-video"><img src={src} alt={t} onClick={() => box.setSize(box.size === "big" ? "half" : "big")} /></div></Frame>;
}
