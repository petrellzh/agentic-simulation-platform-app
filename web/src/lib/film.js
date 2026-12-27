// 把一串图片合成视频：能写 MP4 就写 MP4（幻灯片里能直接放），不能就写 WebM
export async function film(shots, fps) {
  const first = await createImageBitmap(shots[0]), c = document.createElement("canvas"); c.width = first.width & ~1; c.height = first.height & ~1;
  const g = c.getContext("2d"), type = ["video/mp4;codecs=avc1.640033", "video/mp4;codecs=avc1.4d0033", "video/mp4;codecs=avc1.42E033", "video/webm;codecs=vp9", "video/webm"].find((t) => MediaRecorder.isTypeSupported(t));
  g.drawImage(first, 0, 0);
  const s = c.captureStream(0), k = s.getVideoTracks()[0], r = new MediaRecorder(s, { mimeType: type, videoBitsPerSecond: Math.min(4e7, c.width * c.height * fps * 0.22) }), out = [];
  r.ondataavailable = (e) => e.data.size && out.push(e.data);
  const end = new Promise((ok, no) => { r.onstop = ok; r.onerror = (e) => no(e.error || new Error("视频编码失败")); });
  r.start(); const t0 = performance.now(), n = shots.length;
  for (let i = 0; i <= n; i++) {                                       // 最后一帧多停一拍，否则有的播放器会丢掉它
    if (i < n) { const b = await createImageBitmap(shots[i]); g.drawImage(b, 0, 0); b.close(); }
    k.requestFrame(); const w = t0 + (1000 * (i + 1)) / fps - performance.now(); if (w > 0) await new Promise((ok) => setTimeout(ok, w));
  }
  r.stop(); await end; k.stop();
  return { blob: new Blob(out, { type: type.split(";")[0] }), ext: type.includes("mp4") ? "mp4" : "webm" };
}
