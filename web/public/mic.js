// 录音线程：攒够 0.1 秒就把声音（16 kHz 单声道）交给界面
class Mic extends AudioWorkletProcessor {
  constructor() { super(); this.b = new Float32Array(1600); this.n = 0; }
  process(inputs) {
    const c = inputs[0][0]; if (!c) return true;
    for (let i = 0; i < c.length; i++) { this.b[this.n++] = c[i]; if (this.n === this.b.length) { this.port.postMessage(this.b); this.b = new Float32Array(1600); this.n = 0; } }
    return true;
  }
}
registerProcessor("mic", Mic);
