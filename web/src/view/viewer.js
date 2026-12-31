// 三维视图：几何、网格、结果共用一个画布。只在内容或视角变化时重画。
import * as THREE from "three";
import { OrbitControls } from "three/examples/jsm/controls/OrbitControls.js";
import { LineSegments2 } from "three/examples/jsm/lines/LineSegments2.js";
import { LineSegmentsGeometry } from "three/examples/jsm/lines/LineSegmentsGeometry.js";
import { LineMaterial } from "three/examples/jsm/lines/LineMaterial.js";
import { mergeGeometries } from "three/examples/jsm/utils/BufferGeometryUtils.js";

THREE.ColorManagement.enabled = false;                                // 颜色按屏幕值直接用，色标和图上的颜色完全一致

export const PARTS = ["#8fa3b5", "#e39a6b", "#6cc0ab", "#e3bd62", "#d998b8", "#7fb07f", "#a294d6", "#dd8585"];
export const LINES = ["#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac", "#008a17", "#6a4ce2", "#ec4647"];
export const VIEWS = { iso: [[1, -1.3, 0.8], [0, 0, 1]], "+x": [[1, 0, 0], [0, 0, 1]], "-x": [[-1, 0, 0], [0, 0, 1]], "+y": [[0, 1, 0], [0, 0, 1]], "-y": [[0, -1, 0], [0, 0, 1]], "+z": [[0, 0, 1], [0, 1, 0]], "-z": [[0, 0, -1], [0, 1, 0]] };
const NONE = 1e30;
export const SIZES = ["#0d5c75", "#2f8ba3", "#7fbccb", "#d5eaf0"];        // 网格大小的色标：深的细，浅的粗

export function unpack(buf) {
  const n = new DataView(buf).getUint32(0, true), head = JSON.parse(new TextDecoder().decode(new Uint8Array(buf, 4, n))), a = {};
  for (const k in head.arrays) { const q = head.arrays[k]; a[k] = new (q.t === "f" ? Float32Array : Uint32Array)(buf, 4 + n + q.o, q.n); }
  return { head, a };
}

const VERT = `
attribute float value; attribute vec3 disp;
uniform float uScale;
varying vec3 vN; varying float vV; varying vec3 vView;
#include <common>
#include <clipping_planes_pars_vertex>
void main() {
  vec3 p = position + disp * uScale;
  vN = normalMatrix * normal; vV = value;
  vec4 mvPosition = modelViewMatrix * vec4(p, 1.0);
  vView = mvPosition.xyz;
  gl_Position = projectionMatrix * mvPosition;
  #include <clipping_planes_vertex>
}`;
const FRAG = `
uniform sampler2D uLut; uniform vec2 uRange; uniform float uBands, uOpacity, uValue, uFlat, uMix, uFacet; uniform vec3 uColor, uHi;
varying vec3 vN; varying float vV; varying vec3 vView;
#include <common>
#include <clipping_planes_pars_fragment>
void main() {
  #include <clipping_planes_fragment>
  vec3 c = uColor;
  float o = uOpacity;
  if (uValue > 0.5 && vV < 1e29) {
    float t = clamp((vV - uRange.x) / max(uRange.y - uRange.x, 1e-30), 0.0, 1.0);
    if (uBands > 0.5) t = (min(floor(t * uBands), uBands - 1.0) + 0.5) / uBands;
    c = texture2D(uLut, vec2(t * 255.0 / 256.0 + 0.5 / 256.0, 0.5)).rgb;
  }
  c = mix(c, uHi, uMix);
  if (uFlat < 0.5) {
    vec3 n;
    if (uFacet > 0.5) n = normalize(cross(dFdx(vView), dFdy(vView)));  // 没有带法向的网格：由屏幕上相邻两点算，每个面是平的，总朝着人
    else { n = normalize(vN); if (!gl_FrontFacing) n = -n; }
    vec3 v = normalize(-vView);
    float d = max(dot(n, normalize(vec3(0.35, 0.45, 1.0))), 0.0), e = max(dot(n, normalize(vec3(-0.6, -0.3, 0.5))), 0.0);
    float s = pow(max(dot(n, normalize(v + normalize(vec3(0.35, 0.45, 1.0)))), 0.0), 40.0);
    c = c * (uValue > 0.5 ? 0.58 + 0.42 * d + 0.06 * e : 0.42 + 0.58 * d + 0.14 * e) + (uValue > 0.5 ? 0.05 : 0.09) * s;
  }
  gl_FragColor = vec4(c, o);
}`;

export function lut(stops) {
  const d = new Uint8Array(256 * 4), c = stops.map((s) => [1, 3, 5].map((i) => parseInt(s.slice(i, i + 2), 16)));
  for (let i = 0; i < 256; i++) {
    const t = (i / 255) * (c.length - 1), k = Math.min(Math.floor(t), c.length - 2), f = t - k;
    for (let j = 0; j < 3; j++) d[4 * i + j] = Math.round(c[k][j] * (1 - f) + c[k + 1][j] * f);
    d[4 * i + 3] = 255;
  }
  return d;
}

export class Viewer {
  constructor(el, on = {}) {
    this.el = el; this.on = on;
    this.r = new THREE.WebGLRenderer({ antialias: true, alpha: true, powerPreference: "high-performance" });
    this.r.outputColorSpace = THREE.LinearSRGBColorSpace;
    this.r.localClippingEnabled = true;
    this.r.setPixelRatio(Math.min(window.devicePixelRatio, 2));
    this.r.autoClear = false;
    el.appendChild(this.r.domElement);
    document.documentElement.toggleAttribute("data-slow", weak(this.r.getContext()));      // 转圈、进度条少画几帧，不和正在算的求解器抢处理器
    this.labels = document.createElement("div"); this.labels.className = "v-labels"; el.appendChild(this.labels);
    this.scene = new THREE.Scene(); this.root = new THREE.Group(); this.scene.add(this.root);
    this.persp = new THREE.PerspectiveCamera(26, 1, 0.1, 1000); this.ortho = new THREE.OrthographicCamera(-1, 1, 1, -1, 0.1, 1000);
    this.tex = new THREE.DataTexture(lut(["#000000", "#ffffff"]), 256, 1); this.tex.minFilter = this.tex.magFilter = THREE.LinearFilter; this.tex.needsUpdate = true;
    this.clip = []; this.tags = []; this.meshes = []; this.grids = []; this.dirty = true; this.box = null; this.two = null; this.pickOk = true;
    this._gizmo();
    this._mode(false);
    this.ro = new ResizeObserver(() => this.resize()); this.ro.observe(el);
    const c = this.r.domElement;
    let down = null;
    c.addEventListener("pointerdown", (e) => { down = [e.clientX, e.clientY]; });
    c.addEventListener("pointerup", (e) => { if (down && Math.hypot(e.clientX - down[0], e.clientY - down[1]) < 4 && e.button === 0) this.on.pick?.(this.pick(e), e); down = null; });
    c.addEventListener("pointermove", (e) => { if (!e.buttons && this.on.hover) { this._hover = e; this.wake(); } });
    c.addEventListener("pointerleave", () => { this._hover = null; this.on.hover?.(null); });
    c.addEventListener("dblclick", () => this.fit());
    this.wake();
  }

  // 有变化才画；转动的惯性、视角切换和动画会在每一帧里再叫醒下一帧，停下来以后不占用处理器
  wake() { this.dirty = true; this.raf ||= requestAnimationFrame((t) => { this.raf = 0; this._tick(t); }); }

  // 动画的下一帧。没有显卡时每一帧都靠处理器画，连着画会占满所有的核，计算、语音识别和别的程序都变得很慢：先量出一帧要多久，再留出两倍的空闲
  _next(t) {
    const p = (this.pace ||= { q: [], gap: 0, n: 0, soft: soft(this.r.getContext()) }), d = t - (p.t ?? t); p.t = t;
    if (p.gap && ++p.n < 120) { this.nap ||= setTimeout(() => { this.nap = 0; if (this.anim) this.wake(); }, p.gap); return; }
    if (p.gap) { p.gap = p.n = 0; p.q = []; }                          // 过一阵重新量
    else if (d > 0 && d < 1000 && p.q.push(d) > 8) { const m = p.q.sort((a, b) => a - b)[4]; p.q = []; if (p.soft || m > 45) p.gap = Math.max(2 * m, 66); }
    this.wake();
  }

  _mode(two) {                                                         // 二维用正交相机、不能旋转
    if (this.two === two) return;
    this.two = two;
    this.cam = two ? this.ortho : this.persp;
    this.cam.up.set(0, two ? 1 : 0, two ? 0 : 1);
    this.ctl?.dispose();
    const c = (this.ctl = new OrbitControls(this.cam, this.r.domElement));
    c.enableDamping = true; c.dampingFactor = 0.18; c.zoomToCursor = true; c.rotateSpeed = 0.9; c.enableRotate = !two;
    if (two) c.mouseButtons = { LEFT: THREE.MOUSE.PAN, MIDDLE: THREE.MOUSE.DOLLY, RIGHT: THREE.MOUSE.PAN };
    c.addEventListener("start", () => { this.moved = true; }); c.addEventListener("change", () => this.wake());
    this.box = null;
  }

  resize() {
    const w = this.el.clientWidth, h = this.el.clientHeight;
    if (!w || !h) return;
    this.r.setSize(w, h);
    this.w = w; this.h = h;
    this.persp.aspect = w / h;
    this._frustum();
    this.root.traverse((o) => o.material?.resolution?.set(w, h));
    this._again();
    this.wake();
  }
  _again() { if (!this.moved && this.box) this.view(this.aim?.[0] || (this.two ? "+z" : "iso"), false, this.aim?.[1]); }  // 用户还没转过视角，窗口变了就重新对准
  _frustum() {
    const o = this.ortho, k = (this.half || 1), a = (this.w || 1) / (this.h || 1);
    o.left = -k * a; o.right = k * a; o.top = k; o.bottom = -k;
    for (const c of [o, this.persp]) { if (this.pad && this.w) c.setViewOffset(this.w, this.h, this.pad / 2, 0, this.w, this.h); else c.clearViewOffset(); c.updateProjectionMatrix(); }
  }
  setPad(px) { if ((this.pad || 0) === px) return; this.pad = px; this._frustum(); this._again(); this.wake(); }  // 右边留给色标的宽度

  _gizmo() {
    const s = (this.gz = new THREE.Scene()); this.gc = new THREE.OrthographicCamera(-1.5, 1.5, 1.5, -1.5, 0.1, 10);
    const tag = (t, col, p) => {
      const c = document.createElement("canvas"); c.width = c.height = 64; const g = c.getContext("2d");
      g.font = "600 44px -apple-system, system-ui, sans-serif"; g.textAlign = "center"; g.textBaseline = "middle"; g.fillStyle = col; g.fillText(t, 32, 34);
      const q = new THREE.Sprite(new THREE.SpriteMaterial({ map: new THREE.CanvasTexture(c), depthTest: false })); q.scale.setScalar(0.62); q.position.copy(p); s.add(q);
    };
    [["x", "#e5534b"], ["y", "#3fa45b"], ["z", "#3d85e0"]].forEach(([n, c], i) => {
      const d = new THREE.Vector3().setComponent(i, 1), q = new THREE.Quaternion().setFromUnitVectors(new THREE.Vector3(0, 1, 0), d), m = new THREE.MeshBasicMaterial({ color: c });
      const a = new THREE.Mesh(new THREE.CylinderGeometry(0.035, 0.035, 0.8), m), b = new THREE.Mesh(new THREE.ConeGeometry(0.11, 0.26, 16), m);
      a.quaternion.copy(q); a.position.copy(d).multiplyScalar(0.4); b.quaternion.copy(q); b.position.copy(d).multiplyScalar(0.9); s.add(a, b);
      tag(n, c, d.clone().multiplyScalar(1.24));
    });
  }

  _tick(t) {
    this.ctl.update();
    if (this.fly) {
      const f = this.fly, k = Math.min((t - (f.t0 ??= t)) / 260, 1), e = 1 - (1 - k) ** 3;
      this.cam.position.lerpVectors(f.p0, f.p1, e); this.ctl.target.lerpVectors(f.c0, f.c1, e); this.cam.up.copy(f.up);
      if (k === 1) this.fly = null;
      this.ctl.update(); this.wake();
    }
    if (this.anim) { this.anim(t); this._next(t); }
    if (!this.dirty || !this.w) return;
    this.dirty = false;
    if (this._hover && !this.ctl.state?.dragging) { const e = this._hover; this._hover = null; if (this.pickOk) this.on.hover?.(this.pick(e), e); }
    this._depth(); this._ink();
    const r = this.r;
    r.setViewport(0, 0, this.w, this.h); r.setScissorTest(false); r.clear(); r.render(this.scene, this.cam);
    if (!this.noGizmo) {
      this.gc.position.copy(this.cam.position).sub(this.ctl.target).normalize().multiplyScalar(5); this.gc.up.copy(this.cam.up); this.gc.lookAt(0, 0, 0);
      r.clearDepth(); r.setViewport(10, 10, 84, 84); r.render(this.gz, this.gc); r.setViewport(0, 0, this.w, this.h);
    }
    this._tags();
  }
  _depth() {
    if (!this.sphere) return;
    const d = this.cam.position.distanceTo(this.sphere.center), R = this.sphere.radius * 1.6 + (this.extra || 0);
    this.cam.near = this.two ? 0.01 * R : Math.max(d - R, 2e-3 * d, 1e-4 * R); this.cam.far = d + R; this.cam.updateProjectionMatrix();
  }

  // ---- 视角
  frame(box, keep, stay) {                                              // keep：外框没变就不动镜头；stay：只记下外框，镜头不动
    const k = box.min.toArray().concat(box.max.toArray()).map((v) => v.toPrecision(5)).join(), same = this.box === k;
    this.box = k; this.raw = box.clone(); this._scale();
    if ((keep && same) || stay) return;
    this.moved = false; this.view(this.two ? "+z" : "iso", false);
  }
  _scale() {                                                           // 很细长的二维区域把短边放大显示，否则只剩一条线
    const s = new THREE.Vector3(1, 1, 1), d = this.raw.getSize(new THREE.Vector3()), r = d.x / d.y, n = (v) => (v > 3 ? Math.round(v) : +v.toFixed(1));
    this.ratio = this.two && r > 8 ? { axis: "y", k: n(r / 6) } : this.two && r < 1 / 6 ? { axis: "x", k: n(1 / r / 4) } : null;
    if (this.ratio && !this.real) s[this.ratio.axis] = this.ratio.k;
    this.root.scale.copy(s); this.bb = new THREE.Box3(this.raw.min.clone().multiply(s), this.raw.max.clone().multiply(s));
    this.sphere = new THREE.Sphere(); this.bb.getBoundingSphere(this.sphere); if (!(this.sphere.radius > 0)) this.sphere.radius = 1;
    this.on.ratio?.(this.ratio);
  }
  setReal(v) { this.real = v; if (this.raw) { this._scale(); this.view(this.two ? "+z" : "iso"); } }
  view(name, smooth = true, box) {                                     // box：[[最小], [最大]]，只对准这一块
    if (!this.sphere) return;
    if (name !== "_now") this.aim = [name, box];
    const bb = box ? new THREE.Box3(...box.map((q) => new THREE.Vector3(...q).multiply(this.root.scale))) : this.bb;
    const [d, up] = VIEWS[name] || VIEWS.iso, c = bb.getCenter(new THREE.Vector3()), dir = new THREE.Vector3(...d).normalize(), u = new THREE.Vector3(...up);
    // 按投影后的外框算距离，长条形的物体也能占满画面
    const right = new THREE.Vector3().crossVectors(u, dir).normalize(), top = new THREE.Vector3().crossVectors(dir, right);
    const a = ((this.w || 1) - (this.pad || 0)) / (this.h || 1), tan = Math.tan((this.persp.fov * Math.PI) / 360);
    let dist = 1e-9, half = 1e-9;
    for (let i = 0; i < 8; i++) {
      const q = new THREE.Vector3(i & 1 ? bb.max.x : bb.min.x, i & 2 ? bb.max.y : bb.min.y, i & 4 ? bb.max.z : bb.min.z).sub(c);
      const x = Math.abs(q.dot(right)), y = Math.abs(q.dot(top)), z = q.dot(dir);
      half = Math.max(half, x / a, y); dist = Math.max(dist, z + Math.max(x / a, y) / tan);
    }
    half *= 1.14; dist *= 1.12;
    if (this.two) { this.half = half; this.ortho.zoom = 1; this._frustum(); dist = this.sphere.radius * 3; }
    const p1 = c.clone().addScaledVector(dir, dist);
    if (Math.abs(dir.z) > 0.99 && !this.two) p1.addScaledVector(new THREE.Vector3(0, -1, 0), dist * 1e-3);  // 正上方看时给一点偏角，旋转不会卡住
    const up1 = new THREE.Vector3(0, this.two ? 1 : 0, this.two ? 0 : 1);
    if (smooth) this.fly = { p0: this.cam.position.clone(), p1, c0: this.ctl.target.clone(), c1: c, up: up1 };
    else { this.fly = null; this.cam.position.copy(p1); this.ctl.target.copy(c); this.cam.up.copy(up1); this.ctl.update(); }
    this.wake();
  }
  fit() {
    if (this.two) return this.view("+z");
    const d = this.cam.position.clone().sub(this.ctl.target).normalize(), k = "_now";
    VIEWS[k] = [d.toArray(), [0, 0, 1]]; this.view(k); delete VIEWS[k];
  }

  // ---- 内容
  clear() {
    this.root.traverse((o) => { o.geometry?.dispose(); o.material?.dispose?.(); });
    if (this.wipe) { this.wipe = null; this.clip.length = 0; }
    this.root.clear(); this.meshes = []; this.grids = []; this.anim = null; this.tags = []; this.labels.textContent = ""; this.marker = null; this.extra = 0; this.wake();
  }
  _mat(o = {}) {
    const m = new THREE.ShaderMaterial({
      vertexShader: VERT, fragmentShader: FRAG, side: THREE.DoubleSide, clipping: true, clippingPlanes: this.clip, transparent: (o.opacity ?? 1) < 1, depthWrite: (o.opacity ?? 1) >= 1,
      polygonOffset: true, polygonOffsetFactor: 1, polygonOffsetUnits: 1,
      uniforms: { uLut: { value: this.tex }, uRange: { value: new THREE.Vector2(0, 1) }, uBands: { value: 0 }, uOpacity: { value: o.opacity ?? 1 }, uValue: { value: o.value ? 1 : 0 }, uFlat: { value: o.flat ? 1 : 0 }, uFacet: { value: o.facet ? 1 : 0 }, uMix: { value: 0 }, uColor: { value: new THREE.Color(o.color || "#aab4b8") }, uHi: { value: new THREE.Color("#ff8a3d") }, uScale: { value: 0 } },
    });
    return m;
  }
  _geo(pos, nor, idx, extra) {
    const g = new THREE.BufferGeometry(), n = pos.count;
    g.setAttribute("position", pos); if (nor) g.setAttribute("normal", nor);
    g.setAttribute("value", extra?.value || new THREE.BufferAttribute(new Float32Array(n).fill(NONE), 1));
    g.setAttribute("disp", extra?.disp || new THREE.BufferAttribute(new Float32Array(3 * n), 3));
    g.setIndex(new THREE.BufferAttribute(idx, 1));
    return g;
  }
  _fat(seg, color, width, colors) {
    const g = new LineSegmentsGeometry(); g.setPositions(seg); if (colors) g.setColors(colors);
    const m = new LineMaterial({ color: colors ? "#ffffff" : color, linewidth: width, vertexColors: !!colors, clipping: true, clippingPlanes: this.clip }); m.resolution.set(this.w || 1, this.h || 1);
    const l = new LineSegments2(g, m); this.root.add(l); return l;
  }
  // 网格线的深浅按一格在屏幕上有多大来定：离得远时一格只有两三个像素，画浓了就是一片黑
  _grid(pos, idx, color, ink) { const l = this._thin(pos, idx, color, ink); l.userData.ink = ink; this.grids.push(l); return l; }
  _ink() {
    const s = this.root.scale, px = this.two ? (this.h / (2 * (this.half || 1))) * this.ortho.zoom : this.h / (2 * Math.tan((this.persp.fov * Math.PI) / 360) * this.cam.position.distanceTo(this.ctl.target));
    for (const l of this.grids) {
      if (!l.userData.cell) {                                          // 一格多大：抽几百条线，取中间的长度
        const P = l.geometry.attributes.position.array, I = l.geometry.index.array, d = [], q = 2 * Math.max(1, Math.floor(I.length / 1600));
        for (let i = 0; i + 1 < I.length; i += q) { const a = 3 * I[i], b = 3 * I[i + 1]; d.push(Math.hypot((P[a] - P[b]) * s.x, (P[a + 1] - P[b + 1]) * s.y, (P[a + 2] - P[b + 2]) * s.z)); }
        l.userData.cell = d.sort((x, y) => x - y)[d.length >> 1] || 1e-9;
      }
      l.material.opacity = l.userData.ink * Math.min(1, Math.max(0.17, (px * l.userData.cell) / 9));
    }
  }
  _thin(pos, idx, color, opacity = 1) {
    const g = new THREE.BufferGeometry(); g.setAttribute("position", pos); if (idx) g.setIndex(new THREE.BufferAttribute(idx, 1));
    const l = new THREE.LineSegments(g, new THREE.LineBasicMaterial({ color, transparent: opacity < 1, opacity, clippingPlanes: this.clip, depthWrite: false })); this.root.add(l); return l;
  }

  setClip(c, bbox) {                                                   // 几何的剖切：{axis, at 0-1, side}
    this.clip.length = 0;
    if (c && bbox) {
      const lo = bbox[0][c.axis], hi = bbox[1][c.axis], n = new THREE.Vector3().setComponent(c.axis, -c.side);
      this.clip.push(new THREE.Plane(n, c.side * (lo + (hi - lo) * c.at)));
    }
    this.root.traverse((o) => { if (o.material) { o.material.clippingPlanes = this.clip; o.material.needsUpdate = true; } });
    this.wake();
  }

  // 几何：faces 是 info.faces（二维时是拉伸体的面），每个名字一种颜色
  geometry(pack, geo, dark) {
    this.clear();
    const { head, a } = pack, two = geo.dim !== "3d", faces = geo.viewFaces || geo.faces, [lo, hi] = geo.bbox;
    this._mode(two);
    const pos = new THREE.BufferAttribute(a.position, 3), nor = new THREE.BufferAttribute(a.normal, 3), F = a.face, I = a.index, tol = 1e-4 * Math.hypot(...hi.map((v, i) => v - lo[i]));
    const fluid = new Set(geo.bodies.filter((b) => b.kind === "fluid").map((b) => b.name)), solid = fluid.size < geo.bodies.length;
    const names = [...new Set(faces.map((f) => f.name))].sort(), by = new Map();
    this.kind = "geometry"; this.faceOf = F; this.colors = {};
    const drop = (k) => { let v = by.get(k); if (!v) by.set(k, (v = [])); return v; };
    const outer = (f) => f.bodies.every((b) => fluid.has(b)) && (solid || f.kind === "plane") && f.bbox && [0, 1, 2].some((x) => Math.abs(f.bbox[0][x] - f.bbox[1][x]) < tol && Math.min(Math.abs(f.center[x] - lo[x]), Math.abs(f.center[x] - hi[x])) < tol);
    if (two) {
      const show = names.filter((n) => !["front_back", "front", "back", "axis"].includes(n));
      show.forEach((n, i) => (this.colors[n] = LINES[i % 8]));
      const top = (v) => a.position[3 * v + 2] > hi[2] - tol, seg = {}, seen = new Set();
      for (let t = 0; t < I.length; t += 3) {
        const f = faces[F[I[t]]];
        if (Math.abs(f.normal?.[2] ?? 0) > 0.99) { if (top(I[t])) drop("fill:" + f.bodies[0]).push(I[t], I[t + 1], I[t + 2]); continue; }
        for (let e = 0; e < 3; e++) {
          const p = I[t + e], q = I[t + ((e + 1) % 3)];
          if (!top(p) || !top(q)) continue;
          const k = [p, q].map((v) => a.position[3 * v].toPrecision(7) + "," + a.position[3 * v + 1].toPrecision(7)).sort().join();
          if (seen.has(k)) continue;
          seen.add(k); (seg[f.name] ||= []).push(...[p, q].flatMap((v) => [a.position[3 * v], a.position[3 * v + 1], hi[2] + tol]));
        }
      }
      for (const [k, idx] of by) {
        const b = k.slice(5), m = new THREE.Mesh(this._geo(pos, nor, new Uint32Array(idx)), this._mat({ color: fluid.has(b) ? (dark ? "#22343c" : "#e2edf4") : dark ? "#4a4540" : "#d8d2c9", flat: true }));
        m.userData = { body: b }; this.root.add(m); this.meshes.push(m);
      }
      for (const n in seg) {
        const l = this._fat(seg[n], this.colors[n] || (dark ? "#66757a" : "#9aa5a9"), n === "axis" ? 1.2 : 3); l.userData = { name: n, seg: seg[n] }; this.meshes.push(l);
        let best = 0, at = 0;
        for (let i = 0; i < seg[n].length; i += 6) { const L = Math.hypot(seg[n][i] - seg[n][i + 3], seg[n][i + 1] - seg[n][i + 4]); if (L > best) { best = L; at = i; } }
        this._tag(n, [(seg[n][at] + seg[n][at + 3]) / 2, (seg[n][at + 1] + seg[n][at + 4]) / 2, hi[2]], this.colors[n]);
      }
    } else {
      names.forEach((n, i) => (this.colors[n] = PARTS[i % 8]));
      const clear = faces.map(outer);
      for (let t = 0; t < I.length; t += 3) { const k = F[I[t]]; drop((clear[k] ? "1" : "0") + faces[k].name).push(I[t], I[t + 1], I[t + 2]); }
      for (const [k, idx] of by) {
        const n = k.slice(1), see = k[0] === "1", m = new THREE.Mesh(this._geo(pos, nor, new Uint32Array(idx)), this._mat({ color: this.colors[n], opacity: see ? 0.13 : 1, flat: see }));
        m.userData = { name: n, clear: see }; m.renderOrder = see ? 5 : 0; this.root.add(m); this.meshes.push(m);
      }
      for (const n of names) {
        const f = faces.filter((x) => x.name === n).sort((x, y) => y.area - x.area)[0];
        if (f?.center) this._tag(n, this._on(a, faces.indexOf(f), f.center), this.colors[n]);
      }
      if (a.lines?.length) this._thin(new THREE.BufferAttribute(a.lines, 3), null, dark ? "#0a0d0e" : "#2b3336", dark ? 0.85 : 0.6);
    }
    this.frame(new THREE.Box3(new THREE.Vector3(...lo), new THREE.Vector3(...hi)), true);
  }
  _on(a, id, c) {                                                      // 面上离中心最近的三角形中心，标签贴着面
    let best = Infinity, at = c;
    for (let t = 0; t < a.index.length; t += 3) if (a.face[a.index[t]] === id) {
      const p = [0, 1, 2].map((k) => (a.position[3 * a.index[t] + k] + a.position[3 * a.index[t + 1] + k] + a.position[3 * a.index[t + 2] + k]) / 3), d = (p[0] - c[0]) ** 2 + (p[1] - c[1]) ** 2 + (p[2] - c[2]) ** 2;
      if (d < best) { best = d; at = p; }
    }
    return at;
  }
  mark(sel, hover, hidden) {                                           // 选中、悬停、隐藏
    for (const m of this.meshes) {
      const n = m.userData.name; if (!n) continue;
      m.visible = !hidden?.has(n);
      const s = sel?.has(n), h = hover === n;
      if (m.material.uniforms?.uMix) { m.material.uniforms.uMix.value = s ? 0.62 : h ? 0.25 : 0; m.material.uniforms.uOpacity.value = m.userData.clear ? (s ? 0.42 : h ? 0.3 : 0.13) : 1; }
      else m.material.linewidth = s ? 6 : h ? 4.5 : n === "axis" ? 1.2 : 3;
    }
    for (const t of this.tags) if (t.name) { t.el.classList.toggle("on", !!sel?.has(t.name)); t.off = hidden?.has(t.name); }
    this.wake();
  }

  // 网格
  mesh(pack, dark, hidden) {
    this.clear(); this.kind = "mesh";
    const { head, a } = pack; this._mode(head.dim !== "3d");
    const pos = new THREE.BufferAttribute(a.position, 3), nor = new THREE.BufferAttribute(a.normal, 3), G = a.group, regions = [...new Set(head.groups.map((g) => g.region))];
    const tri = split(a.index, 3, G, head.groups.length), lin = split(a.lines, 2, G, head.groups.length);
    head.groups.forEach((g, i) => {
      if (!tri[i].length) return;
      const c = g.inside ? (dark ? "#8b9a9e" : "#dfe7ea") : this.two ? (dark ? "#2b3a40" : "#eef3f6") : PARTS[(regions.length > 1 ? regions.indexOf(g.region) : i) % 8], m = new THREE.Mesh(this._geo(pos, nor, tri[i]), this._mat({ color: c, flat: this.two }));
      const l = this._grid(pos, lin[i], this.two ? (dark ? "#8fa3ab" : "#51636b") : dark ? "#0b0f10" : "#2d383c", this.two ? 0.8 : dark ? 0.75 : 0.55);
      m.userData = { name: g.name, region: g.region, inside: g.inside }; m.visible = l.visible = !hidden?.has(g.name);
      this.root.add(m); this.meshes.push(m);
    });
    const [lo, hi] = head.bbox; this.frame(new THREE.Box3(new THREE.Vector3(...lo), new THREE.Vector3(...hi)), true);
  }

  // 划网格过程里的一步：几组面、线、点，每组的 look 说明怎么画。返回图例 [{name, color}]。wipe：新画面从一头扫到另一头，盖住上一步的
  stage(pack, { dark, whole, wipe } = {}) {
    const { head, a } = pack, two = head.dim !== "3d", old = wipe && this.kind === "stage" && this.two === two && this.at === head.bbox.join() && !(this.slow ??= soft(this.r.getContext())) ? this.root.children.slice() : [];
    for (const o of old) this.root.remove(o);
    this.clear(); this.kind = "stage"; this._mode(two); this.at = head.bbox.join();
    const pos = new THREE.BufferAttribute(a.position, 3), V = a.value, part = (A, q, k) => A.subarray(k * q[0], k * (q[0] + q[1])), legend = [];
    const S = head.scale, tone = lut(SIZES), pick = (v) => { const t = !S || S.high <= S.low * 1.0001 ? 0.35 : Math.min(Math.max(Math.log(v / S.low) / Math.log(S.high / S.low), 0), 1), k = 4 * Math.round(t * 255); return [tone[k] / 255, tone[k + 1] / 255, tone[k + 2] / 255]; };
    if (S) { this.tex.image = { data: tone, width: 256, height: 1 }; this.tex.needsUpdate = true; }
    const val = S && V ? new THREE.BufferAttribute(Float32Array.from(V, (v) => (v > 0 ? Math.log(v) : NONE)), 1) : null, range = S ? (S.high <= S.low * 1.0001 ? [Math.log(S.low) - 0.35, Math.log(S.low) + 0.65] : [Math.log(S.low), Math.log(S.high)]) : null;
    const ink = dark ? "#0b0f10" : "#2d383c", L = dark ? { wall: "#7f95a8", cut: "#a9b6ba", flat: "#2b3a40", grid: "#8fa3ab", layer: "#6d4a33", edge: "#dfe7e9", dot: "#e08a55" } : { wall: "#a9bccb", cut: "#e8eef0", flat: "#eef3f6", grid: "#51636b", layer: "#f6d3b8", edge: "#26333a", dot: "#c8622a" };
    const names = [...new Set(head.groups.filter((g) => g.look === "solid").map((g) => g.name))].sort(), lift = two ? 1e-3 * Math.hypot(...head.bbox[1].map((v, i) => v - head.bbox[0][i])) : 0;
    const none = new THREE.BufferAttribute(new Float32Array(pos.count).fill(NONE), 1), still = new THREE.BufferAttribute(new Float32Array(3 * pos.count), 3);
    const segs = (q) => { const I = part(a.line, q, 2), o = new Float32Array(3 * I.length); for (let i = 0; i < I.length; i++) { o[3 * i] = a.position[3 * I[i]]; o[3 * i + 1] = a.position[3 * I[i] + 1]; o[3 * i + 2] = a.position[3 * I[i] + 2] + lift; } return o; };
    const say = (name, color) => { if (!legend.some((q) => q.name === name)) legend.push({ name, color }); };
    for (const g of head.groups) {
      const k = g.look, made = [];
      if (g.tri[1]) {
        const i = names.indexOf(g.name), c = k === "solid" ? (two ? L.flat : PARTS[i % 8]) : k === "layer" ? L.layer : k === "bad" ? "#e5383b" : g.tint != null && k !== "ghost" ? mix(PARTS[g.tint % 8], k === "cut" || two ? (dark ? "#20292c" : "#ffffff") : null, two ? 0.62 : 0.5) : two && k !== "ghost" ? L.flat : k === "cut" ? L.cut : k === "ghost" ? (dark ? "#9fb2bd" : "#6f8794") : L.wall;
        const m = new THREE.Mesh(this._geo(pos, null, part(a.index, g.tri, 3).slice(), { value: (k === "size" && val) || none, disp: still }), this._mat({ color: c, value: k === "size", flat: two || k === "ghost" || k === "layer", facet: true, opacity: k === "ghost" ? (g.line[1] ? 0.1 : 0.13) : 1 }));
        if (range) m.material.uniforms.uRange.value.set(...range);
        m.renderOrder = k === "ghost" ? 5 : 0; made.push(m); this.root.add(m); this.meshes.push(m);
        if (k === "solid" && !two || k === "layer" || k === "bad" || g.tint != null && k === "wall") say(g.name, c);
      }
      if (g.line[1]) {
        if (k === "edge" || k === "zone" || k === "size" || k === "bad") {
          const q = segs(g.line), I = part(a.line, g.line, 2), cl = k === "size" ? new Float32Array(q.length) : null;
          if (cl) for (let i = 0; i < I.length; i++) cl.set(pick(V[I[i]]), 3 * i);
          const l = this._fat(q, k === "edge" ? L.edge : k === "zone" ? L.dot : "#c92a2a", k === "size" ? 4 : k === "edge" ? (g.line[1] > 4000 ? 1.4 : 2.2) : 1.5, cl); made.push(l);
          if (k !== "size" && k !== "bad") say(g.name, k === "edge" ? L.edge : L.dot);
        } else { const I = part(a.line, g.line, 2).slice(); made.push(k === "thin" ? this._thin(pos, I, ink, 0.5) : this._grid(pos, I, two && k !== "ghost" ? L.grid : ink, k === "ghost" ? 0.3 : two ? 0.8 : dark ? 0.75 : 0.6)); }
      }
      if (g.dot[1]) {
        const I = part(a.dot, g.dot, 1), q = new Float32Array(3 * I.length); for (let i = 0; i < I.length; i++) { q[3 * i] = a.position[3 * I[i]]; q[3 * i + 1] = a.position[3 * I[i] + 1]; q[3 * i + 2] = a.position[3 * I[i] + 2] + 2 * lift; }
        const b = new THREE.BufferGeometry(); b.setAttribute("position", new THREE.BufferAttribute(q, 3));
        const d = new THREE.Points(b, new THREE.PointsMaterial({ color: L.dot, size: I.length > 3000 ? 3.2 : 5, sizeAttenuation: false, map: (this.disc ||= disc()), alphaTest: 0.4, clippingPlanes: this.clip })); d.frustumCulled = false; this.root.add(d); made.push(d); say(g.name, L.dot);
      }
      for (const o of made) o.userData = { ...o.userData, name: g.name, look: k };
    }
    this.whole(whole);
    const box = new THREE.Box3(...head.bbox.map((q) => new THREE.Vector3(...q))), was = this.box; this.frame(box, true);
    if (head.near && this.box !== was) this.view("+z", false, head.near);
    if (old.length) this._wipe(old);
    return legend;
  }
  whole(on) {                                                          // 体网格：剖开看里面，或者看整个外表面
    for (const o of this.root.children) { const k = o.userData.look; if (k === "cut") o.visible = !on; if (k === "rest") o.visible = !!on; }
    this.wake();
  }
  _wipe(old) {
    const d = this.bb.getSize(new THREE.Vector3()).toArray(), x = d.indexOf(Math.max(...d)), lo = this.bb.min.getComponent(x), hi = this.bb.max.getComponent(x), e = new THREE.Vector3().setComponent(x, 1);
    const now = new THREE.Plane(e.clone().negate(), lo), was = new THREE.Plane(e, -lo), g = new THREE.Group(); let t0;
    for (const o of old) { o.material.clippingPlanes = [was]; o.material.needsUpdate = true; g.add(o); }
    g.userData.look = "old"; this.root.add(g); this.clip.push(now); this.wipe = true;
    this.anim = (t) => {
      const k = Math.min((t - (t0 ??= t)) / 700, 1), s = lo - 0.02 * d[x] + (hi - lo + 0.04 * d[x]) * (1 - (1 - k) ** 2); now.constant = s; was.constant = -s;
      if (k < 1) return;
      this.root.remove(g); g.traverse((o) => { o.geometry?.dispose(); o.material?.dispose?.(); });
      this.clip.length = 0; this.wipe = this.anim = null;
    };
    this.wake();
  }

  // 结果
  result(pack, dark) {
    const was = this.kind === "result"; this.clear(); this.kind = "result"; this.head = pack.head;
    const { head, a } = pack; this._mode(head.dim !== "3d");
    const val = Float32Array.from(a.value, (v) => (v === v ? v : NONE)), ex = { value: new THREE.BufferAttribute(val, 1), disp: a.disp ? new THREE.BufferAttribute(a.disp, 3) : null };
    const pos = new THREE.BufferAttribute(a.position, 3), nor = new THREE.BufferAttribute(a.normal, 3), tri = split(a.index, 3, a.group, head.groups.length);
    head.groups.forEach((g, i) => {
      if (!tri[i].length) return;
      const o = g.kind === "surface" ? head.opacity ?? 1 : g.kind === "iso" ? 0.92 : 1;
      const m = new THREE.Mesh(this._geo(pos, nor, tri[i], ex), this._mat({ color: dark ? "#7d8a8e" : "#c3ccd0", value: true, opacity: o, flat: this.two || g.kind === "slice" || o < 0.5 }));
      m.userData = { name: g.name, part: g.part, kind: g.kind, value: true }; m.renderOrder = o < 1 ? 5 : 0; this.root.add(m); this.meshes.push(m);
    });
    if (a.lines?.length) {
      const g = new THREE.BufferGeometry(); g.setAttribute("position", pos); if (ex.disp) g.setAttribute("disp", ex.disp); g.setIndex(new THREE.BufferAttribute(a.lines, 1));
      const m = new THREE.LineBasicMaterial({ color: dark ? "#dfe6e8" : "#1c2427", transparent: true, opacity: 0.55, clippingPlanes: this.clip, depthWrite: false });
      if (ex.disp) { m.onBeforeCompile = (s) => { s.uniforms.uScale = this.scaleU ||= { value: 0 }; s.vertexShader = "attribute vec3 disp; uniform float uScale;\n" + s.vertexShader.replace("#include <begin_vertex>", "vec3 transformed = position + disp * uScale;"); }; }
      this.root.add(new THREE.LineSegments(g, m));
    }
    this.pack = pack; this.disp = !!a.disp;
    const [lo, hi] = head.bbox, all = new THREE.Box3(new THREE.Vector3(...lo), new THREE.Vector3(...hi)), seen = new THREE.Box3(); this.extra = 0;
    for (const q of [a.position, a.line_position]) if (q?.length) for (let i = 0; i < q.length; i += 3) { if (q[i] < seen.min.x) seen.min.x = q[i]; if (q[i] > seen.max.x) seen.max.x = q[i]; if (q[i + 1] < seen.min.y) seen.min.y = q[i + 1]; if (q[i + 1] > seen.max.y) seen.max.y = q[i + 1]; if (q[i + 2] < seen.min.z) seen.min.z = q[i + 2]; if (q[i + 2] > seen.max.z) seen.max.z = q[i + 2]; }
    this.frame(!this.two && !seen.isEmpty() && seen.getSize(new THREE.Vector3()).length() < 0.7 * all.getSize(new THREE.Vector3()).length() ? seen : all, true, was);
    if (this.color) this.paint(...this.color); else this.paint(["#440154", "#fde725"], head.shown || [0, 1], 0);
  }
  paint(stops, range, bands = 0, flow = false) {                       // 只换颜色，不重新取数据
    this.color = [stops, range, bands, flow];
    this.table = lut(stops); this.tex.image = { data: this.table, width: 256, height: 1 }; this.tex.needsUpdate = true;
    for (const m of this.meshes) if (m.material.uniforms) { m.material.uniforms.uRange.value.set(...range); m.material.uniforms.uBands.value = bands; }
    this._streams(flow); this._band(); this._arrows(); this._grains(); this.wake();
  }
  _grains() {                                                          // 颗粒：每个画成一个小球，大小按粒径（太小的至少几个像素），颜色按选的量
    this._drop("grains");
    const { head, a } = this.pack, n = (a.point_position?.length || 0) / 3; if (!n) return;
    const hue = head.field === head.cloud.field, z0 = this.two ? (head.bbox[1][2] || 0) + 4e-3 * this.sphere.radius : 0, P = Float32Array.from(a.point_position, (v, i) => (i % 3 === 2 ? v + z0 : v)), C = new Float32Array(3 * n);
    for (let i = 0; i < n; i++) if (hue && a.point_value[i] === a.point_value[i]) this._hue(a.point_value[i], C, 3 * i); else C.set([0.13, 0.16, 0.18], 3 * i);
    const g = new THREE.BufferGeometry(); g.setAttribute("position", new THREE.BufferAttribute(P, 3)); g.setAttribute("color", new THREE.BufferAttribute(C, 3)); g.setAttribute("grain", new THREE.BufferAttribute(Float32Array.from(a.point_size), 1));
    const m = new THREE.PointsMaterial({ size: 3.4, sizeAttenuation: false, vertexColors: true, map: (this.disc ||= disc()), alphaTest: 0.4, clippingPlanes: this.clip }), H = { value: 800 };
    m.onBeforeCompile = (s) => {
      s.uniforms.uH = H; s.vertexShader = "attribute float grain; uniform float uH;\n" + s.vertexShader.replace("gl_PointSize = size;", "gl_PointSize = max(size, grain * projectionMatrix[1][1] * uH * 0.5 / gl_Position.w);");
      s.fragmentShader = s.fragmentShader.replace("outgoingLight = diffuseColor.rgb;", "vec2 pc = gl_PointCoord * 2.0 - 1.0; outgoingLight = diffuseColor.rgb * (0.62 + 0.46 * sqrt(max(0.0, 1.0 - dot(pc, pc))));");
    };
    this.grains = new THREE.Points(g, m); this.grains.frustumCulled = false; this.grains.renderOrder = 3; const size = new THREE.Vector2(); this.grains.onBeforeRender = (r) => { H.value = r.getDrawingBufferSize(size).y; }; this.root.add(this.grains);
  }
  _hue(v, out, i) {
    const [, [lo, hi], n] = this.color; let t = Math.min(Math.max((v - lo) / Math.max(hi - lo, 1e-30), 0), 1);
    if (n) t = (Math.min(Math.floor(t * n), n - 1) + 0.5) / n;
    const k = 4 * Math.round(t * 255); out[i] = this.table[k] / 255; out[i + 1] = this.table[k + 1] / 255; out[i + 2] = this.table[k + 2] / 255;
  }
  _drop(k) { const o = this[k]; if (o) { this.root.remove(o); o.traverse((x) => { x.geometry?.dispose(); x.material?.dispose(); }); this[k] = null; } }
  _streams(flow) {
    this._drop("slines"); this._drop("dots"); this.anim = this.pulse || null;
    const { a } = this.pack; if (!a.line_position?.length) return;
    const P = a.line_position, V = a.line_value, T = a.line_time, N = a.line_count, seg = [], col = [], at = [], c = [0, 0, 0], none = V[0] !== V[0], plain = none || this.two && !!this.pack.head.field, tone = this.two ? "#ffffff" : "#7b898e";  // 二维流线压在云图上，用白色才看得见；要看的量在流体里没有时也不上色
    let k = 0;
    for (const n of N) {
      at.push([k, n]);
      for (let i = k; i < k + n - 1; i++) for (const j of [i, i + 1]) { seg.push(P[3 * j], P[3 * j + 1], P[3 * j + 2] + (this.two ? (this.pack.head.bbox[1][2] || 0) + 1e-3 * this.sphere.radius : 0)); this._hue(V[j], c, 0); col.push(...c); }
      k += n;
    }
    this.slines = this._fat(seg, tone, plain ? 1.2 : flow ? 1.1 : 1.8, plain ? null : col);
    if (plain) { this.slines.material.transparent = true; this.slines.material.opacity = flow ? 0.42 : 0.7; }
    if (!flow) return;
    // 沿流线移动的小点：速度和真实流速成比例
    const span = at.map(([s, n]) => T[s + n - 1] - T[s]), mid = [...span].sort((x, y) => x - y)[span.length >> 1] || 1, per = plain ? 4 : 9, dot = new THREE.Color(tone), M = N.length * per, pos = new Float32Array(3 * M), cl = new Float32Array(3 * M);
    const g = new THREE.BufferGeometry(); g.setAttribute("position", new THREE.BufferAttribute(pos, 3)); g.setAttribute("color", new THREE.BufferAttribute(cl, 3));
    this.dots = new THREE.Points(g, new THREE.PointsMaterial({ size: plain ? 4 : 5, sizeAttenuation: false, vertexColors: true, map: (this.disc ||= disc()), alphaTest: 0.4, transparent: true, clippingPlanes: this.clip })); this.dots.frustumCulled = false; this.root.add(this.dots);
    const z0 = this.two ? (this.pack.head.bbox[1][2] || 0) + 2e-3 * this.sphere.radius : 0;
    this.anim = (t) => {
      this.pulse?.(t);
      at.forEach(([s, n], q) => {
        for (let j = 0; j < per; j++) {
          const x = T[s] + ((t / 5000 * mid + (j * span[q]) / per + q * 0.37 * span[q]) % (span[q] || 1)), o = 3 * (q * per + j);
          let l = s, h = s + n - 1; while (h - l > 1) { const m = (l + h) >> 1; if (T[m] <= x) l = m; else h = m; }
          const f = Math.min(Math.max((x - T[l]) / Math.max(T[h] - T[l], 1e-30), 0), 1);
          for (let d = 0; d < 3; d++) pos[o + d] = P[3 * l + d] * (1 - f) + P[3 * h + d] * f;
          pos[o + 2] += z0; if (plain) { cl[o] = dot.r; cl[o + 1] = dot.g; cl[o + 2] = dot.b; } else this._hue(V[l] * (1 - f) + V[h] * f, cl, o);
        }
      });
      g.attributes.position.needsUpdate = g.attributes.color.needsUpdate = true;
    };
  }
  _band() {                                                            // 二维里只在壁面上有的量：沿壁面的彩色粗线
    this._drop("rim");
    const { head, a } = this.pack, P = a.band_position, V = a.band_value; if (!P?.length) return;
    const seg = [], col = [], c = [0, 0, 0], z = (head.bbox[1][2] || 0) + 2e-3 * this.sphere.radius; let k = 0;
    for (const n of a.band_count) { for (let i = k; i < k + n - 1; i++) for (const j of [i, i + 1]) { seg.push(P[3 * j], P[3 * j + 1], P[3 * j + 2] + z); this._hue(V[j], c, 0); col.push(...c); } k += n; }
    this.rim = this._fat(seg, "#ffffff", 6, col);
  }
  _arrows() {                                                           // 深色箭头加白边：切面是什么颜色都看得清
    this._drop("arrows");
    const { head, a } = this.pack; if (!a.arrow_position?.length) return;
    const n = a.arrow_position.length / 3, h = head.arrow_spacing, A = a.arrow_vector, len = new Float32Array(n), z0 = this.two ? (head.bbox[1][2] || 0) + 3e-3 * this.sphere.radius : 0;
    let top = 0; for (let i = 0; i < n; i++) { len[i] = Math.hypot(A[3 * i], A[3 * i + 1], A[3 * i + 2]); top = Math.max(top, len[i]); }
    const shape = (w) => mergeGeometries([new THREE.CylinderGeometry(0.045 + w, 0.045 + w, 0.64 + w, 8).translate(0, 0.32, 0), new THREE.ConeGeometry(0.15 + 2 * w, 0.36 + 3 * w, 14).translate(0, 0.82 + w / 2, 0)]);
    const make = (w, color, order) => { const m = new THREE.InstancedMesh(shape(w), new THREE.MeshBasicMaterial({ color, clippingPlanes: this.clip, depthWrite: !w }), n); m.renderOrder = order; m.frustumCulled = false; return m; };
    const halo = make(0.035, "#ffffff", 1), body = make(0, "#14171c", 2), q = new THREE.Quaternion(), y = new THREE.Vector3(0, 1, 0), v = new THREE.Vector3(), p = new THREE.Vector3(), M = new THREE.Matrix4(), s = new THREE.Vector3();
    for (let i = 0; i < n; i++) {
      v.set(A[3 * i], A[3 * i + 1], A[3 * i + 2]).normalize(); q.setFromUnitVectors(y, v); p.set(a.arrow_position[3 * i], a.arrow_position[3 * i + 1], a.arrow_position[3 * i + 2] + z0);
      const L = h * (0.25 + 0.75 * Math.sqrt(len[i] / (top || 1))); s.set(h * 0.9, L, h * 0.9); M.compose(p, q, s); halo.setMatrixAt(i, M); body.setMatrixAt(i, M);
    }
    this.arrows = new THREE.Group(); this.arrows.add(halo, body); this.root.add(this.arrows);
  }
  deform(scale, swing = false) {                                       // 变形放大；振型来回摆动
    this.scaleU ||= { value: 0 };
    const put = (k) => { this.scaleU.value = k; for (const m of this.meshes) if (m.material.uniforms) m.material.uniforms.uScale.value = k; };
    this.scale = scale; this.posed = null;
    this.extra = (this.head?.disp_max || 0) * scale;
    this.pulse = swing && scale ? (t) => put(scale * Math.sin(t / 260)) : null;
    if (!this.dots) this.anim = this.pulse;
    put(scale); this.wake();
  }

  // ---- 拾取
  pick(e) {
    const b = this.r.domElement.getBoundingClientRect(), x = e.clientX - b.left, y = e.clientY - b.top, t0 = performance.now();
    const ray = new THREE.Raycaster(); ray.setFromCamera(new THREE.Vector2((x / b.width) * 2 - 1, 1 - (y / b.height) * 2), this.cam);
    ray.params.Line2 = { threshold: 6 };
    let P = null;
    if (this.kind === "result" && this.disp && this.scale) {
      if (!this.posed) { const a = this.pack.a; this.posed = new THREE.BufferAttribute(Float32Array.from(a.position, (v, i) => v + a.disp[i] * this.scale), 3); }
      P = this.posed;
    }
    let hits = [];
    for (const m of this.meshes) {
      if (!m.visible) continue;
      if (P) { const o = m.geometry.attributes.position; m.geometry.attributes.position = P; m.geometry.boundingSphere = null; hits.push(...ray.intersectObject(m, false)); m.geometry.attributes.position = o; m.geometry.boundingSphere = null; }
      else hits.push(...ray.intersectObject(m, false));
    }
    this.pickOk = performance.now() - t0 < 14;
    hits = hits.filter((h) => this.clip.every((c) => c.distanceToPoint(h.point) >= 0)).sort((p, q) => p.distance - q.distance);
    const solid = hits.filter((h) => !h.object.userData.clear && (h.object.material.opacity ?? 1) && (h.object.material.uniforms?.uOpacity.value ?? 1) > 0.5), h = solid[0] || hits[0];
    if (this.kind === "geometry" && this.two) { const l = hits.find((q) => q.object.userData.seg); if (l) return { x, y, name: l.object.userData.name, point: [l.point.x / this.root.scale.x, l.point.y / this.root.scale.y] }; }
    if (!h) return null;
    h.point.divide(this.root.scale);
    const out = { x, y, name: h.object.userData.name, part: h.object.userData.part, body: h.object.userData.body, point: h.point.toArray() };
    if (this.kind === "geometry" && h.face) out.face = this.faceOf[h.face.a];
    if (this.kind === "result" && h.face) {
      const a = this.pack.a, at = P || h.object.geometry.attributes.position, tri = [h.face.a, h.face.b, h.face.c], bc = new THREE.Vector3();
      THREE.Triangle.getBarycoord(h.point, ...tri.map((i) => new THREE.Vector3().fromBufferAttribute(at, i)), bc);
      const w = bc.toArray(); out.value = tri.reduce((s, i, k) => s + a.value[i] * w[k], 0);
      out.point = [0, 1, 2].map((d) => tri.reduce((s, i, k) => s + a.position[3 * i + d] * w[k], 0));  // 变形前的位置
      out.shown = h.point.toArray();
    }
    return out;
  }

  // ---- 标签
  _tag(name, p, color) {
    const e = document.createElement("div"); e.className = "v-tag"; e.innerHTML = "<i></i><span></span>"; e.firstChild.style.background = color || "#888"; e.lastChild.textContent = name; e.hidden = !this.showTags;
    e.onclick = () => this.on.pick?.({ name, point: p }, { shiftKey: false }); this.labels.appendChild(e); this.tags.push({ name, el: e, p: new THREE.Vector3(...p) });
  }
  setTags(on) { this.showTags = on; for (const t of this.tags) if (t.name) t.el.hidden = !on; this.wake(); }
  pins(list) {                                                         // 结果上的取值标记：[{p, text}]
    for (const t of this.tags.filter((q) => q.pin)) t.el.remove();
    this.tags = this.tags.filter((q) => !q.pin);
    for (const q of list) { const e = document.createElement("div"); e.className = "v-pin"; e.innerHTML = "<i></i><span></span>"; e.lastChild.textContent = q.text; this.labels.appendChild(e); this.tags.push({ pin: true, el: e, p: new THREE.Vector3(...q.p) }); }
    this.wake();
  }
  _tags() {
    const v = new THREE.Vector3(), used = [];
    for (const t of this.tags) {
      if (t.el.hidden) continue;
      v.copy(t.p).multiply(this.root.scale).project(this.cam); let x = ((v.x + 1) / 2) * this.w; const y = ((1 - v.y) / 2) * this.h;
      const cut = t.off || this.clip.some((c) => c.distanceToPoint(t.p) < 0) || x < 0 || y < 0 || x > this.w || y > this.h;
      let dy = 0;
      if (!t.pin && !cut) { const W = (t.wd ||= t.el.offsetWidth || 14 + 8 * t.name.length); x = Math.min(x, this.w - W); while (dy < 90 && used.some((u) => Math.abs(u[0] - x) < (u[2] + W) / 2 && Math.abs(u[1] - y - dy) < 21)) dy += 21; used.push([x, y + dy, W]); }
      t.el.style.transform = `translate(${x.toFixed(1)}px, ${(y + dy).toFixed(1)}px)`; t.el.style.visibility = cut ? "hidden" : "";
    }
  }

  // ---- 截图（带背景、色标）
  async shot({ bg = "#ffffff", bar = null, scale = 2, type = "image/png" } = {}) {
    const pr = this.r.getPixelRatio(); this.r.setPixelRatio(scale); this.r.setSize(this.w, this.h); this.dirty = true; this._tick(performance.now());
    const c = document.createElement("canvas"); c.width = this.w * scale; c.height = this.h * scale; const g = c.getContext("2d"); g.fillStyle = bg; g.fillRect(0, 0, c.width, c.height); g.drawImage(this.r.domElement, 0, 0, c.width, c.height);
    this.r.setPixelRatio(pr); this.r.setSize(this.w, this.h); this.wake();
    g.scale(scale, scale); bar?.(g, this.w, this.h);
    return new Promise((ok) => c.toBlob(ok, type, 0.95));
  }
  dispose() { cancelAnimationFrame(this.raf); clearTimeout(this.nap); this.ro.disconnect(); this.clear(); this.ctl.dispose(); this.r.dispose(); this.r.forceContextLoss?.(); this.el.textContent = ""; }
}

const card = (gl) => { const e = gl.getExtension("WEBGL_debug_renderer_info"); return gl.getParameter(e ? e.UNMASKED_RENDERER_WEBGL : gl.RENDERER); };
const soft = (gl) => /swiftshader|llvmpipe|softpipe|basic render|software/i.test(card(gl));      // 是不是没有显卡、用处理器画图
const weak = (gl) => soft(gl) || /virtual|vmware|svga|parallels|virgl|remote/i.test(card(gl));      // 虚拟机、远程桌面里模拟出来的显卡，画一帧也很费处理器

function mix(a, b, k) {                                                 // 两种颜色按比例混合
  if (!b) return a;
  const q = [1, 3, 5].map((i) => Math.round(parseInt(a.slice(i, i + 2), 16) * (1 - k) + parseInt(b.slice(i, i + 2), 16) * k));
  return "#" + q.map((v) => v.toString(16).padStart(2, "0")).join("");
}

function disc() {                                                      // 圆点
  const c = document.createElement("canvas"); c.width = c.height = 32; const g = c.getContext("2d"); g.fillStyle = "#fff"; g.beginPath(); g.arc(16, 16, 15, 0, 7); g.fill();
  return new THREE.CanvasTexture(c);
}

function split(idx, k, group, n) {                                     // 按分组拆开序号
  const c = new Uint32Array(n);
  for (let i = 0; i < idx.length; i += k) c[group[idx[i]]] += k;
  const out = Array.from(c, (m) => new Uint32Array(m)), at = new Uint32Array(n);
  for (let i = 0; i < idx.length; i += k) { const g = group[idx[i]]; for (let j = 0; j < k; j++) out[g][at[g]++] = idx[i + j]; }
  return out;
}
