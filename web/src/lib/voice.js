// 语音输入：录音，隔一会儿把这一句的声音送去识别（在本机的后台服务里，不上传），边说边出字；停顿时这一句定下来，接着下一句
const RATE = 16000, WHY = {
  NotAllowedError: "系统没有允许使用麦克风。", NotFoundError: "没有找到麦克风，接上麦克风或带麦克风的耳机再试", NotReadableError: "麦克风正被别的软件占用，或者没有接好",
};
export class Voice {
  // on: { text(已经定下来的字, 正在说的字), level(0～1), error(说明, 是不是没给权限) }
  constructor(on) { this.on = on; this.fixed = ""; this.live = ""; this.buf = []; this.n = 0; this.sent = 0; this.quiet = 0; this.over = false; }
  async start() {
    let ctx;
    try {
      this.stream = await navigator.mediaDevices.getUserMedia({ audio: { channelCount: 1, echoCancellation: true, noiseSuppression: true, autoGainControl: true } });
      if (this.over) return this._close();
      ctx = this.ctx = new AudioContext({ sampleRate: RATE }); await ctx.audioWorklet.addModule("/mic.js");
      const src = ctx.createMediaStreamSource(this.stream), node = this.node = new AudioWorkletNode(ctx, "mic", { numberOfOutputs: 1 }), mute = ctx.createGain(); mute.gain.value = 0;
      node.port.onmessage = (e) => this._take(e.data); src.connect(node); node.connect(mute); mute.connect(ctx.destination);      // 接到静音的输出上，录音线程才会一直运行
      this.stream.getAudioTracks()[0].onended = () => this.on.error("麦克风断开了");
    } catch (e) { this._close(); if (!this.over) this.on.error(WHY[e.name] || `打不开麦克风：${e.message}`, e.name === "NotAllowedError"); this.over = true; return; }
    fetch("/api/voice/ready", { method: "POST" }).catch(() => {});      // 趁说第一句话的时候把识别模型读进来
  }
  _take(x) {
    if (this.over) return;
    let s = 0; for (let i = 0; i < x.length; i++) s += x[i] * x[i];
    this.on.level(Math.min(1, Math.sqrt(s / x.length) * 9)); this.buf.push(x); this.n += x.length;
    if (!this.busy && this.n - this.sent >= RATE * 0.7) this._hear(false).catch(() => {});
  }
  async _hear(last) {                                                  // 识别还没定下来的这一段
    const n = this.n; if (!n) return; this.sent = n;
    const pcm = new Int16Array(n); let i = 0; for (const b of this.buf) for (let j = 0; j < b.length; j++) pcm[i++] = Math.max(-1, Math.min(1, b[j])) * 32767;
    this.busy = (async () => {
      const r = await fetch(`/api/voice?last=${last ? 1 : 0}`, { method: "POST", headers: { "Content-Type": "application/octet-stream" }, body: pcm });
      const d = await r.json().catch(() => ({})); if (!r.ok) throw new Error(d.detail || d.error || `识别失败（${r.status}）`);
      if (this.gone) return;
      this.fixed = join(this.fixed, d.text); this.live = d.live; this.buf.splice(0, d.cut / 1600); this.n -= d.cut; this.sent -= d.cut;
      this.on.text(this.fixed, this.live);
    })();
    try { await this.busy; } catch (e) { if (!this.gone) { this.on.error(e.message); this.cancel(); } throw e; } finally { this.busy = null; }
  }
  async stop() {                                                       // 说完了：把最后一段识别完，返回全部文字
    this.over = true; this._close(); if (this.busy) await this.busy.catch(() => {});
    if (this.n && !this.gone) await this._hear(true).catch(() => {});
    return join(this.fixed, this.live).replace(/[，、]$/, "");
  }
  cancel() { this.over = this.gone = true; this._close(); }
  _close() { this.stream?.getTracks().forEach((t) => t.stop()); if (this.ctx && this.ctx.state !== "closed") this.ctx.close().catch(() => {}); this.stream = null; }
}
export const join = (a, b) => (!a ? b : !b ? a : /[a-zA-Z0-9.,;:!?]$/.test(a) && /^[a-zA-Z0-9]/.test(b) ? `${a} ${b}` : a + b);
