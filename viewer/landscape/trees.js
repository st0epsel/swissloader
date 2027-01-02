// Trees: a few grown shapes. Near by as a mesh, then a simpler mesh, far away as pictures of
// themselves. All three get their light from the same formula.
import * as THREE from "three";
import { BEHIND, COPY, Copies, END, SHOWN, SOFT, STEM, U, material } from "./common.js";

export const LEVELS = { full: [42, 56], simple: [125, 155] }; // [m] where one level passes into the next
const CELL = 32, FARCELL = 128; // [m] trees are decided on in cells; outside the area in larger ones
const WAYS = 8, RISE = 0.6, WIDE = 0.56, TALL = [0.56, 0.76], MIDDLE = 0.52; // the pictures: directions, second angle from above [rad], half sizes

function random(seed) { return () => { seed |= 0; seed = (seed + 0x6d2b79f5) | 0; let t = Math.imul(seed ^ (seed >>> 15), 1 | seed); t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t; return ((t ^ (t >>> 14)) >>> 0) / 4294967296; }; }

class Shape {
  constructor() { this.pos = []; this.nor = []; this.uv = []; this.idx = []; this.sway = []; }
  vertex(p, n, u, v, sway) { this.pos.push(p.x, p.y, p.z); this.nor.push(n.x, n.y, n.z); this.uv.push(u, v); this.sway.push(sway); return this.pos.length / 3 - 1; }
  geometry() {
    const g = new THREE.BufferGeometry(), f = (a, k) => new THREE.Float32BufferAttribute(a, k);
    g.setAttribute("position", f(this.pos, 3)); g.setAttribute("normal", f(this.nor, 3)); g.setAttribute("uv", f(this.uv, 2)); g.setAttribute("sway", f(this.sway, 1));
    g.setIndex(this.idx); return g;
  }
  limb(points, radii, sides, scale) { // a round stick through points
    let before = null, along = 0;
    points.forEach((p, i) => {
      const d = (points[i + 1] || p).clone().sub(points[i - 1] || p).normalize(), a = new THREE.Vector3(1, 0, 0.3).cross(d).normalize(), b = d.clone().cross(a), ring = [];
      if (i) along += p.distanceTo(points[i - 1]);
      for (let k = 0; k <= sides; k++) {
        const t = 2 * Math.PI * k / sides, n = a.clone().multiplyScalar(Math.cos(t)).addScaledVector(b, Math.sin(t));
        ring.push(this.vertex(p.clone().addScaledVector(n, radii[i]), n, k / sides * Math.max(1, Math.round(scale * radii[0] * 5)), along * scale * 0.8, 0));
      }
      if (before) for (let k = 0; k < sides; k++) this.idx.push(before[k], ring[k], before[k + 1], ring[k], ring[k + 1], before[k + 1]);
      before = ring;
    });
  }
  card(foot, up, side, w, h, half, normal, bend, sway) { // a picture of a branch, bent once
    const v = (this.simple ? [0, 1] : [0, 0.5, 1]).map((t) => [-0.5, 0.5].map((s) => this.vertex(foot.clone().addScaledVector(up, h * t).addScaledVector(side, w * s).add(new THREE.Vector3(0, -bend * t * t, 0)), normal, half * 0.5 + (s + 0.5) * 0.5, t, sway * (0.4 + t))));
    for (let i = 0; i < v.length - 1; i++) this.idx.push(v[i][0], v[i][1], v[i + 1][0], v[i][1], v[i + 1][1], v[i + 1][0]);
  }
}

// How much light reaches each leaf: the less, the more leaves are above it. Kept with the shape,
// so that no shadow picture runs over moving leaves.
function shaded(g, like) { // like: the full shape, if this one is simplified
  const p = g.attributes.position.array, n = p.length / 3, s = (like || g).attributes.position.array, cell = 0.07, grid = new Map(), key = (x, y, z) => `${Math.floor(x / cell)},${Math.floor(y / cell)},${Math.floor(z / cell)}`, out = new Float32Array(n);
  for (let i = 0; i < s.length / 3; i++) { const k = key(s[3 * i], s[3 * i + 1], s[3 * i + 2]); grid.set(k, (grid.get(k) || 0) + 1); }
  const usual = s.length / 3 / grid.size, rays = [[0, 1, 0]]; for (let k = 0; k < 6; k++) rays.push([0.65 * Math.cos(k * 1.047), 0.76, 0.65 * Math.sin(k * 1.047)]);
  for (let i = 0; i < n; i++) {
    let open = 0;
    for (const [x, y, z] of rays) { let hit = 0; for (let t = 1; t < 9; t++) hit += (grid.get(key(p[3 * i] + x * t * cell, p[3 * i + 1] + y * t * cell, p[3 * i + 2] + z * t * cell)) || 0) / usual; open += Math.exp(-0.3 * hit); }
    out[i] = open / rays.length;
  }
  g.setAttribute("open", new THREE.BufferAttribute(out, 1)); return g;
}

// More rings in the lower part of a trunk, where it bends on steep ground.
function denser(points, radii) {
  const p = [], r = []; points.forEach((q, i) => { if (i) { const o = points[i - 1], n = o.y < 0.3 ? Math.max(1, Math.round((q.y - o.y) / 0.045)) : 1; for (let k = 1; k < n; k++) { p.push(o.clone().lerp(q, k / n)); r.push(radii[i - 1] + (radii[i] - radii[i - 1]) * k / n); } } p.push(q); r.push(radii[i]); });
  return [p, r];
}

// All shapes are 1 high. big: for tall trees, with more and smaller branches.
// simple: every third branch, but larger, for trees further away.
function broadleaf(seed, big, simple = false) {
  const r = random(seed), wood = new Shape(), leaves = new Shape(); leaves.simple = simple;
  const every = simple ? 3 : 1, grow = simple ? 1.6 : 1, round = simple ? 5 : 9, V = (x, y, z) => new THREE.Vector3(x, y, z);
  const lean = V((r() - 0.5) * 0.08, 0, (r() - 0.5) * 0.08), low = big ? 0.24 : 0.2, tr = big ? 0.013 : 0.02, middle = V(lean.x, 0.6, lean.z), wide = big ? 0.27 : 0.36, high = 0.4;
  const trunk = [0, 0.03, 0.15, 0.32, 0.55, 0.8].map((y) => V(lean.x * y + (r() - 0.5) * 0.02 * (y > 0.1), y - 0.01, lean.z * y + (r() - 0.5) * 0.02 * (y > 0.1)));
  wood.limb(...denser(trunk, [1.7, 1.15, 1, 0.8, 0.5, 0.15].map((k) => k * tr)), round, big ? 20 : 9);
  const lobes = Array.from({ length: big ? 13 : 9 }, (_, i) => { // the crown is a heap of rounded parts
    const a = i * 2.4 + r(), y = (i + 0.5) / (big ? 13 : 9), rad = wide * Math.sqrt(Math.max(0, 1 - (2 * y - 0.85) ** 2 * 0.9)) * (0.45 + 0.35 * r());
    return { c: V(middle.x + Math.cos(a) * rad, low + 0.1 + (0.98 - low - 0.18) * y, middle.z + Math.sin(a) * rad), s: (big ? 0.105 : 0.15) * (0.85 + 0.4 * r()) };
  });
  for (const { c } of lobes) {
    const t = Math.max(0.18, c.y - 0.16 - 0.1 * r()), at = V(lean.x * t, t, lean.z * t), knee = at.clone().lerp(c, 0.5).add(V(0, -0.025, 0));
    wood.limb([at, knee, c], [0.45 * tr, 0.3 * tr, 0.08 * tr], simple ? 3 : 5, big ? 20 : 9);
  }
  const total = big ? 1500 : 420, size = big ? 0.075 : 0.165;
  for (let i = 0; i < total; i++) {
    const l = lobes[i % lobes.length], d = V(r() - 0.5, r() - 0.42, r() - 0.5).normalize(), p = l.c.clone().add(d.clone().multiply(V(1.15, 0.85, 1.15)).multiplyScalar(l.s * Math.cbrt(0.25 + 0.75 * r())));
    const up = d.clone().add(V((r() - 0.5) * 1.1, (r() - 0.3) * 0.9, (r() - 0.5) * 1.1)).normalize(), side = up.clone().cross(V(r() - 0.5, r() - 0.5, r() - 0.5)).normalize();
    const n = p.clone().sub(middle).normalize().multiplyScalar(0.8).add(d).add(V(0, 0.35, 0)).normalize(), h = size * grow * (0.75 + 0.5 * r());
    if (i % every) continue;
    leaves.card(p.addScaledVector(up, -0.4 * h), up, side, h, h, i & 1, n, 0.15 * h, 1);
  }
  return [wood.geometry(), leaves.geometry()];
}

function fir(seed, simple = false) {
  const r = random(seed), wood = new Shape(), boughs = new Shape(); boughs.simple = simple;
  const round = simple ? 5 : 9, grow = simple ? 1.5 : 1, V = (x, y, z) => new THREE.Vector3(x, y, z);
  wood.limb(...denser([0, 0.03, 0.3, 0.7, 0.99].map((y) => V(0, y - 0.01, 0)), [0.02, 0.013, 0.01, 0.005, 0.001]), round, 20);
  const rows = 38;
  for (let i = 0; i < rows; i++) {
    const t = i / (rows - 1), y = 0.1 + 0.86 * t ** 0.92, len = (0.17 * (1 - t) ** 0.8 + 0.018) * (0.85 + 0.3 * r()), count = Math.round(9 - 4 * t);
    for (let k = 0; k < count; k++) {
      const a = 2 * Math.PI * (k + 0.6 * r()) / count + i * 1.3, rise = 0.55 * t - 0.12 + 0.12 * (r() - 0.5), up = V(Math.cos(a), rise, Math.sin(a)).normalize(), flat = V(-Math.sin(a), 0, Math.cos(a)), l = len * (0.8 + 0.4 * r());
      const n = V(Math.cos(a) * 0.6, 0.8, Math.sin(a) * 0.6).normalize(), foot = V(0, y, 0);
      if (simple && (i + k) % 2) continue;
      for (const roll of [0.45, -0.45]) { // two halves like a roof, so that it is never seen edge-on
        const side = flat.clone().multiplyScalar(Math.cos(roll)).add(V(0, Math.sin(roll), 0));
        boughs.card(foot, up, side, l * 0.85 * grow, l, (k + i) & 1, n, 0.22 * l * (1 - t), 0.6);
      }
    }
  }
  return [wood.geometry(), boughs.geometry()];
}

// A conifer in the open, near the end of the trees or on a ridge: a crooked stem, boughs of all lengths with gaps between
// them, longer to the lee (+x), and a blunt or forked top in place of a tip.
function beaten(seed, simple = false) {
  const r = random(seed), wood = new Shape(), boughs = new Shape(); boughs.simple = simple; const round = simple ? 5 : 9, V = (x, y, z) => new THREE.Vector3(x, y, z);
  const w = [0.03 + 0.025 * r(), 0.025 + 0.025 * r()], a = [6.3 * r(), 6.3 * r()], lean = 0.07 + 0.08 * r(), fork = 0.62 + 0.12 * r(), side = r() < 0.5 ? 1 : -1;
  const stem = (y) => V(lean * y ** 1.4 + w[0] * (Math.sin(6 * y + a[0]) - Math.sin(a[0])) * Math.min(1, 3 * y), y - 0.01, w[1] * (Math.sin(5 * y + a[1]) - Math.sin(a[1])) * Math.min(1, 3 * y));
  const arm = (y) => stem(fork).add(V(0.09 * (y - fork) / 0.3, y - fork, side * 0.17 * Math.sqrt(Math.max(0, y - fork) / 0.3)));
  const ys = [0, 0.03, 0.09, 0.16, 0.24, 0.33, 0.43, 0.54, 0.66, 0.78, 0.9, 0.98]; wood.limb(ys.map(stem), ys.map((y) => (0.021 + (y < 0.02 ? 0.012 : 0)) * (1 - y) ** 0.8 + 0.0015), round, 16);
  wood.limb([fork, fork + 0.06, fork + 0.14, fork + 0.24].map(arm), [0.009, 0.007, 0.005, 0.0015], simple ? 3 : 5, 16);
  const rows = 34, turn = (k) => 2.4 * k;
  for (let i = 0; i < rows; i++) {
    const t = i / (rows - 1), y = 0.17 + 0.79 * t, gap = r() < 0.14, len = (0.17 * (1 - t) ** 0.5 + 0.035) * (0.5 + 0.8 * r()), count = Math.round(8 - 2 * t);
    for (let k = 0; k < count; k++) {
      const q = turn(k + 3 * i) + 0.9 * r(), c = Math.cos(q), s = Math.sin(q), rise = 0.1 + 0.4 * t + 0.5 * (r() - 0.5), drop = r(), size = r(), up = V(c, rise, s).normalize(), l = len * (1 + 0.45 * c) * (0.6 + 0.8 * size); // shorter to windward
      const second = y > fork + 0.03 && y < fork + 0.25 && k % 2, foot = second ? arm(y) : stem(y), n = V(c * 0.6, 0.8, s * 0.6).normalize();
      if (gap || drop < 0.18 || (simple && (i + k) % 2)) continue;
      for (const roll of [0.5, -0.5]) boughs.card(foot, up, V(-s, 0, c).multiplyScalar(Math.cos(roll)).add(V(0, Math.sin(roll), 0)), l * 0.95 * (simple ? 1.5 : 1), l, (k + i) & 1, n, 0.12 * l, 0.6);
    }
  }
  return [wood.geometry(), boughs.geometry()];
}

// In a closed stand little light reaches the lower part of a crown; a tree with room (wide) is lit all over.
const DEEP = "float deep(float high, float wide) { return mix(1.0, 0.42 + 0.58 * smoothstep(0.3, 0.92, high), 1.0 - smoothstep(0.85, 1.25, wide)); }";
// Brightness and warmth of one tree against its neighbours, as one number.
const pack = (tone, warm) => Math.round(Math.min(2, tone) * 127) * 256 + Math.round((Math.max(-1, Math.min(1, warm)) * 0.5 + 0.5) * 255);
// Light on leaves: it wraps around the crown, and some comes through from behind.
// Every tree is a little lighter or darker than the next.
const LEAF = `vec3 own(float turn, float tint) { float t = floor(tint / 256.0) / 127.0, w = (tint - floor(tint / 256.0) * 256.0) / 127.5 - 1.0; w = w * 0.35 + 0.14 * (fract(turn * 3.31) - 0.5); return (0.88 + 0.24 * fract(turn * 5.77)) * t * vec3(1.0 + w, 1.0 + 0.25 * w, 1.0 - 0.8 * w); }
vec3 leaf(vec3 c, vec3 n, float open, vec3 p) { float wrap = clamp((dot(n, uSun) + 0.35) / 1.35, 0.0, 1.0), direct = cloud(p), back = pow(max(0.0, dot(normalize(p - cameraPosition), uSun)), 3.0);
  return c * (skylight(n) * mix(0.42, 1.0, open) + uBeam * direct * (wrap * mix(0.12, 1.0, open) + 0.5 * back * open * vec3(1.0, 1.15, 0.45))); }`;
const SWAY = `vec3 sway(vec3 p, vec3 root, float k) { float gust = sin(uTime * 1.1 + root.x * 0.13 + root.z * 0.09) * 0.5 + 0.5;
  return p + vec3(sin(uTime * 2.3 + p.x + p.y * 1.7), 0.5 * sin(uTime * 3.1 + p.z * 1.3), cos(uTime * 1.9 + p.z + p.y)) * 0.045 * k * (0.35 + gust); }`;

// fir: on steep ground its crown begins higher.
const LIFT = "vec3 lifted(vec3 v) { v.y = mix(bare(stem, a.w), 1.0, v.y); return v; }";
export function leafy(map, tint, wind = 1, toned = false, fir = false) {
  const at = fir ? "lifted(position)" : "position";
  return material({ side: THREE.DoubleSide, ...SOFT, uniforms: { map: { value: map }, tint: { value: new THREE.Color(tint) } },
    vertex: `${COPY} ${LIFT} attribute float sway1, open; ${toned ? `attribute float tone; ${DEEP}` : ""} varying vec2 vU; varying vec3 vP, vN; varying float vO, vS; flat varying float vT, vTone; ${SWAY}
      void main() { vU = uv; vP = sway(placed(${at}), a.xyz, sway1 * ${wind.toFixed(2)}); vN = aimed(normal, ${at}); vO = open${toned ? " * deep(position.y, b.y)" : ""}; vS = b.w; vT = b.x; vTone = ${toned ? "tone" : "32639.0"}; gl_Position = projectionMatrix * viewMatrix * vec4(vP, 1.0); }`,
    fragment: `uniform sampler2D map; uniform vec3 tint; varying vec2 vU; varying vec3 vP, vN; varying float vO, vS; flat varying float vT, vTone; ${SHOWN} ${LEAF}
      void main() { vec4 t = texture2D(map, vU); float k = cutout(t.a, vU, vec2(textureSize(map, 0))); if (k < 0.02 || hidden(vS)) discard;
        gl_FragColor = vec4(haze(leaf(t.rgb * tint * own(vT, vTone), normalize(vN), vO, vP), vP), k);${END}}` });
}
export function solid(map, bump, tint = "#ffffff", dim = 1, ground = null) { // bark and stone. ground: photo of the area and its size, whose colour a stone takes
  return material({ uniforms: { map: { value: map }, uGround: { value: ground && ground.photo }, tint: { value: new THREE.Color(tint) } },
    vertex: `${COPY} uniform sampler2D uGround; flat varying vec3 vC; varying vec2 vU; varying vec3 vP, vN; varying float vS; void main() { vC = ${ground ? `textureLod(uGround, vec2(a.x, -a.z) / ${ground.size.toFixed(1)} + 0.5, 1.5).rgb` : "vec3(1.0)"}; vU = uv; vP = placed(position); vN = aimed(normal, position); vS = b.w; gl_Position = projectionMatrix * viewMatrix * vec4(vP, 1.0); }`,
    fragment: `uniform sampler2D map; uniform vec3 tint; flat varying vec3 vC; varying vec2 vU; varying vec3 vP, vN; varying float vS; ${SHOWN}
      void main() { if (hidden(vS)) discard; vec3 n = normalize(vN), t = texture2D(map, vU).rgb; ${ground ? "t = vC * mix(1.0, dot(t, vec3(0.3, 0.5, 0.2)) / max(dot(textureLod(map, vec2(0.5), 20.0).rgb, vec3(0.3, 0.5, 0.2)), 0.01), 0.85);" : ""} gl_FragColor = vec4(haze(lit(t * tint * ${dim.toFixed(2)}, n, sunlit(vP, n) * cloud(vP)), vP), 1.0);${END}}` });
}
export function dark(map, fir = false) { // for shadow pictures
  return material({ light: false, side: THREE.DoubleSide, uniforms: { map: { value: map } }, vertex: `${COPY} ${LIFT} varying vec2 vU; void main() { vU = uv; gl_Position = projectionMatrix * viewMatrix * vec4(placed(${fir ? "lifted(position)" : "position"}), 1.0); }`,
    fragment: `uniform sampler2D map; varying vec2 vU; void main() { ${map ? "if (texture2D(map, vU).a < 0.4) discard;" : ""} gl_FragColor = vec4(1.0); }` });
}

// Pictures of all kinds from 8 directions and 2 heights: one of the colours, one of the surface.
function portraits(kinds, tex, renderer) {
  const w = 128, h = 256, cols = 2 * WAYS, target = () => new THREE.WebGLRenderTarget(w * cols, h * kinds.length, { samples: 4, generateMipmaps: true, minFilter: THREE.LinearMipmapLinearFilter, anisotropy: 4 }), colour = target(), shape = target();
  const cam = new THREE.OrthographicCamera(), stage = new THREE.Scene(), keep = [renderer.getRenderTarget(), renderer.toneMapping, renderer.autoClear, renderer.getClearColor(new THREE.Color()), renderer.getClearAlpha()];
  const paint = (map, tint, out, leaves) => new THREE.ShaderMaterial({ side: THREE.DoubleSide, uniforms: { map: { value: map }, tint: { value: new THREE.Color(tint) } },
    vertexShader: `${leaves ? "attribute float open;" : ""} varying vec2 vU; varying vec3 vN; varying float vO; void main() { vU = uv; vN = normal; vO = ${leaves ? "open" : "0.3 + 0.3 * (1.0 - position.y)"}; gl_Position = projectionMatrix * modelViewMatrix * vec4(position, 1.0); }`,
    fragmentShader: `uniform sampler2D map; uniform vec3 tint; varying vec2 vU; varying vec3 vN; varying float vO; void main() { vec4 t = texture2D(map, vU); ${leaves ? "if (t.a < 0.4) discard;" : ""} gl_FragColor = ${out ? "vec4(normalize(vN) * 0.5 + 0.5, vO)" : "vec4(sqrt(t.rgb * tint), 1.0)"}; }` });
  renderer.toneMapping = THREE.NoToneMapping; renderer.autoClear = false;
  for (const [t, out] of [[colour, 0], [shape, 1]]) {
    if (out) renderer.setClearColor(new THREE.Color().setRGB(0.5, 0.9, 0.5, THREE.LinearSRGBColorSpace), 0.6); else renderer.setClearColor("#000000", 0);
    renderer.setRenderTarget(t); renderer.clear();
    kinds.forEach((k, row) => {
      const g = new THREE.Group(); g.add(new THREE.Mesh(k.full[0], paint(tex.bark, "#ffffff", out, false)), new THREE.Mesh(k.full[1], paint(k.map, k.tint, out, true))); stage.add(g);
      for (let up = 0; up < 2; up++) for (let i = 0; i < WAYS; i++) {
        const t2 = 2 * Math.PI * i / WAYS, e = up * RISE; Object.assign(cam, { left: -WIDE, right: WIDE, top: TALL[up], bottom: -TALL[up], near: 0.1, far: 10 }); cam.updateProjectionMatrix();
        cam.position.set(4 * Math.cos(t2) * Math.cos(e), MIDDLE + 4 * Math.sin(e), 4 * Math.sin(t2) * Math.cos(e)); cam.lookAt(0, MIDDLE, 0);
        t.viewport.set(w * (up * WAYS + i), h * row, w, h); t.scissor.copy(t.viewport); t.scissorTest = true; renderer.setRenderTarget(t); renderer.render(stage, cam);
      }
      stage.remove(g);
    });
    t.viewport.set(0, 0, w * cols, h * kinds.length); t.scissorTest = false;
  }
  renderer.setRenderTarget(keep[0]); renderer.toneMapping = keep[1]; renderer.autoClear = keep[2]; renderer.setClearColor(keep[3], keep[4]);
  return { colour: colour.texture, shape: shape.texture };
}

export function buildTrees(info, d, tex, renderer) {
  const W = 11, inner = d.trees.length / W, beyond = d.beyond || new Float32Array(0), count = inner + beyond.length / W, rows = new Float32Array(W * count), stems = new Map(); rows.set(d.trees); rows.set(beyond, W * inner); // first those of the area, then those outside it
  for (let i = 0, s = d.stems || []; i < s.length; i += 4) stems.set(s[i], [s[i + 1], -s[i + 2], s[i + 3]]);
  const group = new THREE.Group(), kinds = info.tree_kinds.map(({ shape, seed, tall, tint, worn }) => {
    const grown = (simple) => worn ? beaten(seed, simple) : shape === "fir" ? fir(seed, simple) : broadleaf(seed, tall, simple); const full = grown(false), low = grown(true); shaded(low[1], full[1]); shaded(full[1]); return { full, low, map: shape === "fir" ? tex.fir : tex.leaves, tint, fir: shape === "fir" };
  });
  for (const k of kinds) for (const g of [...k.full, ...k.low]) { g.setAttribute("sway1", g.attributes.sway); }
  // Sorted into cells, so that most of them are decided on together.
  let reach = 0; for (let i = inner; i < count; i++) reach = Math.max(reach, Math.abs(rows[W * i]), Math.abs(rows[W * i + 1]));
  const grid = (half, cell) => { const side = Math.max(1, Math.ceil(2 * half / cell)), k = (v) => Math.min(side - 1, Math.max(0, Math.floor((v + half) / cell))); return { half, cell, side, of: (i) => k(rows[W * i + 1]) * side + k(rows[W * i]) }; };
  const near = grid(info.size / 2, CELL), wider = grid(reach, FARCELL), first = near.side ** 2, cellOf = (i) => i < inner ? near.of(i) : first + wider.of(i);
  const places = Float64Array.from({ length: count }, (_, i) => cellOf(i)), order = Uint32Array.from({ length: count }, (_, i) => i).sort((p, q) => places[p] - places[q]), T = new Float32Array(12 * count), cells = [];
  order.forEach((o, i) => { const r = rows.subarray(W * o, W * o + W); T.set([r[0], r[2] - 0.12, -r[1], r[3], r[5], r[6], r[4], pack(r[9], r[10]), ...(o < inner && stems.get(o) || [0, 0, 0]), o < inner ? 0 : 1], 12 * i); });
  for (let i = 0, c = null; i < count; i++) {
    const id = places[order[i]]; if (!c || c.id !== id) { c = { id, from: i, to: i, low: 1e9, high: -1e9 }; cells.push(c); }
    c.to = i + 1; c.low = Math.min(c.low, T[12 * i + 1]); c.high = Math.max(c.high, T[12 * i + 1] + 1.04 * T[12 * i + 3]);
  }
  for (const c of cells) { const { half, cell, side } = c.id < first ? near : wider, id = c.id < first ? c.id : c.id - first; c.x = (id % side + 0.5) * cell - half; c.z = half - (Math.floor(id / side) + 0.5) * cell; c.half = cell / 2; c.y = 0.5 * (c.low + c.high); c.r = Math.hypot(0.71 * cell + (c.id < first ? 5 : 15), 0.5 * (c.high - c.low)); }
  const bark = solid(tex.bark, null, "#ffffff", 1.15), most = 700, shade = new THREE.Group();
  for (const k of kinds) {
    k.map.anisotropy = 4; const leaf = leafy(k.map, k.tint, 1, true, k.fir); k.near = new Copies([[k.full[0], bark], [k.full[1], leaf]], most); k.mid = new Copies([[k.low[0], bark], [k.low[1], leaf]], 6000); k.cast = new Copies([[k.low[0], dark(null)], [k.low[1], dark(k.map, k.fir)]], 6000);
    group.add(k.near.group, k.mid.group); shade.add(k.cast.group); for (const m of [...k.near.meshes, ...k.mid.meshes]) m.renderOrder = 2;
  }
  // The pictures: one square for each tree, of which only the number is sent.
  const atlas = portraits(kinds, tex, renderer), wide = 1024, deep = Math.max(1, Math.ceil(3 * count / wide)), data = new THREE.DataTexture(new Float32Array(4 * wide * deep), wide, deep, THREE.RGBAFormat, THREE.FloatType); data.image.data.set(T); data.needsUpdate = true;
  const ids = new THREE.InstancedBufferAttribute(new Float32Array(2 * count), 2).setUsage(THREE.DynamicDrawUsage), g = new THREE.InstancedBufferGeometry(); g.setAttribute("position", new THREE.Float32BufferAttribute([-1, -1, 0, 1, -1, 0, 1, 1, 0, -1, 1, 0], 3)); g.setIndex([0, 1, 2, 0, 2, 3]); g.setAttribute("id", ids);
  const N = kinds.length.toFixed(1), fetch = `uniform sampler2D uTrees; vec4 tree(int i, int k) { int n = 3 * i + k; return texelFetch(uTrees, ivec2(n % ${wide}, n / ${wide}), 0); }`;
  const cards = new THREE.Mesh(g, material({ side: THREE.DoubleSide, ...SOFT, uniforms: { uTrees: { value: data }, uColour: { value: atlas.colour }, uShape: { value: atlas.shape } },
    vertex: `attribute vec2 id; ${fetch} ${DEEP} ${BEHIND} ${STEM} flat varying float vBow; varying float vUp; varying vec2 vU; varying vec3 vP; flat varying vec4 vWay; flat varying float vS, vMix, vTone; varying float vO;
      void main() { vTone = 0.0; vec4 p = tree(int(id.x), 0), q = tree(int(id.x), 1); vec3 to = cameraPosition - p.xyz; vec2 f = normalize(to.xz); float c = cos(q.x), s = sin(q.x), rnd = fract(q.x * 7.31);
        float e = atan(to.y - 0.5 * p.w, length(to.xz)) > 0.3 + 0.14 * (rnd - 0.5) ? 1.0 : 0.0, way = fract(atan(s * f.x + c * f.y, c * f.x - s * f.y) / 6.2831853) * ${WAYS}.0; // the direction as the tree sees it
        vec3 up = e > 0.5 ? vec3(-f.x * ${Math.sin(RISE).toFixed(4)}, ${Math.cos(RISE).toFixed(4)}, -f.y * ${Math.sin(RISE).toFixed(4)}) : vec3(0.0, 1.0, 0.0);
        vP = p.xyz + p.w * (vec3(0.0, ${MIDDLE}, 0.0) + vec3(f.y, 0.0, -f.x) * position.x * ${WIDE} * q.y + up * position.y * mix(${TALL[0]}, ${TALL[1]}, e));
        vU = position.xy * 0.5 + 0.5; vWay = vec4(floor(way) + e * ${WAYS}.0, mod(floor(way) + 1.0, ${WAYS}.0) + e * ${WAYS}.0, q.z, q.x); vMix = fract(way); vS = id.y; vTone = q.w; vO = deep((vP.y - p.y) / p.w, q.y); gl_Position = projectionMatrix * viewMatrix * vec4(vP, 1.0);
        vec4 o = tree(int(id.x), 2); if (o.w > 0.5) gl_Position.z = gl_Position.w * behind(0.985 * length(to) - 12.0); // before the ground outside the area on which it stands
        vBow = 0.0; vUp = 2.0; if (dot(o.xy, o.xy) > 1e-4) { // on steep ground: the same bend and the same crown as in the meshes
          float t = mix(${TALL[0]}, ${TALL[1]}, e), y = ${MIDDLE} + position.y * t; vBow = dot(o.xy, vec2(f.y, -f.x)) / (${WIDE} * q.y * p.w) * 0.5; vUp = p.w * y / bowEnd(o.xyz);
          if (q.z > 7.5) { float b = bare(o.xyz, p.w); vU.y = 0.5 + 0.5 * ((y - b) / (1.0 - b) - ${MIDDLE}) / t; } } }`,
    fragment: `uniform sampler2D uColour, uShape; flat varying float vBow; varying float vUp; varying vec2 vU; varying vec3 vP; flat varying vec4 vWay; flat varying float vS, vMix, vTone; varying float vO; ${SHOWN} ${LEAF}
      void main() { if (hidden(vS)) discard; vec2 q = clamp(vec2(vU.x - vBow * pow(1.0 - clamp(vUp, 0.0, 1.0), 2.0), vU.y), 0.012, 0.988), size = vec2(${2 * WAYS}.0, ${N}), dx = 0.6 * dFdx(vU) / size, dy = 0.6 * dFdy(vU) / size, u = vec2(vWay.x + q.x, vWay.z + q.y) / size, v = vec2(vWay.y + q.x, vWay.z + q.y) / size;
        vec4 c = mix(textureGrad(uColour, u, dx, dy), textureGrad(uColour, v, dx, dy), vMix), m = mix(textureGrad(uShape, u, dx, dy), textureGrad(uShape, v, dx, dy), vMix);
        float k = cutout(c.a, vU, vec2(128.0, 256.0)); if (k < 0.02) discard; vec3 n = normalize(m.xyz * 2.0 - 1.0), t = c.rgb / max(c.a, 0.05); float s = sin(vWay.w), o = cos(vWay.w);
        n = vec3(o * n.x + s * n.z, n.y, o * n.z - s * n.x); gl_FragColor = vec4(haze(leaf(t * t * own(vWay.w, vTone), n, m.a * vO, vP), vP), k);${END}}` }));
  cards.frustumCulled = false; cards.renderOrder = 3; group.add(cards);
  // For the coarse shadow picture: a disc towards the sun for each tree.
  const disc = new THREE.InstancedBufferGeometry(), ring = [0, 0, 0]; for (let i = 0; i < 7; i++) ring.push(Math.cos(i * 0.8976), Math.sin(i * 0.8976), 0); disc.setAttribute("position", new THREE.Float32BufferAttribute(ring, 3)); disc.setIndex(Array.from({ length: 7 }, (_, i) => [0, 1 + i, 1 + (i + 1) % 7]).flat());
  disc.setAttribute("id", new THREE.InstancedBufferAttribute(Float32Array.from({ length: inner }, (_, i) => i), 1)); disc.instanceCount = inner;
  const discs = new THREE.Mesh(disc, new THREE.ShaderMaterial({ side: THREE.DoubleSide, uniforms: { uTrees: { value: data }, uSun: U.uSun }, vertexShader: `attribute float id; ${fetch} uniform vec3 uSun; void main() { vec4 p = tree(int(id), 0), q = tree(int(id), 1); float w = q.z > 7.5 ? 0.13 : 0.3; vec3 r = normalize(cross(uSun, vec3(0.0, 1.0, 0.0))), u = cross(r, uSun);
    gl_Position = projectionMatrix * viewMatrix * vec4(p.xyz + p.w * (vec3(0.0, 0.58, 0.0) + r * position.x * w * q.y + u * position.y * 0.36), 1.0); }`, fragmentShader: "void main() { gl_FragColor = vec4(1.0); }" })); discs.frustumCulled = false;

  const seen = [];
  return { group, shade, discs, cells, update(view) {
    const p = view.at, FULL = LEVELS.full, SIMPLE = LEVELS.simple; let far = 0; const id = ids.array; seen.length = 0;
    for (const k of kinds) k.near.count = k.mid.count = 0;
    for (const c of cells) if (view.sees(c.x, c.y, c.z, c.r, c.high)) { c.d = Math.hypot(c.x - p.x, c.y - p.y, c.z - p.z); seen.push(c); }
    seen.sort((q, r) => q.d - r.d); // near ones first: they cover others
    for (const c of seen) {
      if (c.d - c.r > SIMPLE[1]) { for (let i = c.from; i < c.to; i++) { id[2 * far] = i; id[2 * far++ + 1] = 1; } continue; }
      for (let i = c.from; i < c.to; i++) {
        const o = 12 * i, x = T[o], y = T[o + 1], z = T[o + 2], h = T[o + 3], d = Math.hypot(x - p.x, Math.max(0, p.y - y - h, y - p.y), z - p.z), k = kinds[T[o + 6]];
        const first = Math.min(1, Math.max(0, (FULL[1] - d) / (FULL[1] - FULL[0]))), second = Math.min(1, Math.max(0, (SIMPLE[1] - d) / (SIMPLE[1] - SIMPLE[0])));
        if (d < SIMPLE[1] && !view.sees(x, y + 0.5 * h, z, 0.62 * h, 1e9)) continue;
        if (first > 0) k.near.add(x, y, z, h, T[o + 4], T[o + 5], 0, first >= 1 ? 1 : first, T[o + 7], T[o + 8], T[o + 9], T[o + 10]);
        if (first < 1 && second > 0) k.mid.add(x, y, z, h, T[o + 4], T[o + 5], 0, first > 0 ? 2 + first : second >= 1 ? 1 : second, T[o + 7], T[o + 8], T[o + 9], T[o + 10]);
        if (second < 1) { id[2 * far] = i; id[2 * far++ + 1] = second > 0 ? 2 + second : 1; }
      }
    }
    for (const k of kinds) { k.near.done(); k.mid.done(); }
    g.instanceCount = far; cards.visible = far > 0; ids.clearUpdateRanges(); ids.addUpdateRange(0, 2 * far); ids.needsUpdate = true; return far;
  }, cast(x, z, half) { // what stands around a place, in portions: each function sets up one
    const list = []; for (const c of cells) if (Math.max(Math.abs(c.x - x), Math.abs(c.z - z)) < half + c.half) for (let i = c.from; i < c.to; i++) list.push(i);
    const many = Math.max(200, Math.ceil(list.length / 24)), out = [];
    for (let a = 0; a < list.length; a += many) out.push(() => { for (const k of kinds) k.cast.count = 0; for (const i of list.slice(a, a + many)) { const o = 12 * i; kinds[T[o + 6]].cast.add(T[o], T[o + 1], T[o + 2], T[o + 3], T[o + 4], T[o + 5], 0, 1, 32639, T[o + 8], T[o + 9], T[o + 10]); } for (const k of kinds) k.cast.done(); });
    return out;
  } };
}
