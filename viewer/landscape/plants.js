// Grass ahead of the camera, and boulders, ferns and bushes at fixed places.
import * as THREE from "three";
import { COPY, Copies, END, NOISE, material } from "./common.js";
import { groundUniforms } from "./terrain.js";
import { dark, leafy, solid } from "./trees.js";

// One set of blades that is repeated over the ground: nothing has to be moved by the program.
function lawn(info, tex, { tile, tufts, blades, width, tall, simple = false }) {
  const pos = [], idx = [], n = Math.round(info.tiles.size / info.tiles.step) + 1, count = Math.round(info.size / info.tiles.size), S = info.size.toFixed(1), Q = info.tiles.size.toFixed(1), t1 = tile.toFixed(1);
  for (let b = 0; b < blades; b++) {
    const a = 2.4 * b + 0.5, lean = 0.25 + 0.55 * ((b * 0.37) % 1), h = 0.6 + 0.4 * ((b * 0.61) % 1), k = pos.length / 3;
    for (const [t, w] of simple ? [[0, 1], [1, 0]] : [[0, 1], [0.45, 0.8], [1, 0]]) for (const s of w ? [-1, 1] : [0]) {
      const out = 0.12 + lean * t * t; pos.push(Math.cos(a) * out - Math.sin(a) * s * w * width, h * t, Math.sin(a) * out + Math.cos(a) * s * w * width);
    }
    idx.push(k, k + 1, k + 2); if (!simple) idx.push(k + 1, k + 3, k + 2, k + 2, k + 3, k + 4);
  }
  const g = new THREE.InstancedBufferGeometry(), at = new Float32Array(4 * tufts); let seed = 7; const r = () => (seed = (seed * 16807) % 2147483647) / 2147483647;
  for (let i = 0; i < 4 * tufts; i++) at[i] = i % 4 < 2 ? r() * tile : r();
  g.setAttribute("position", new THREE.Float32BufferAttribute(pos, 3)); g.setIndex(idx); g.setAttribute("at", new THREE.InstancedBufferAttribute(at, 4)); g.instanceCount = tufts;
  const middle = { value: new THREE.Vector2() }, mat = material({ side: THREE.DoubleSide, uniforms: { ...groundUniforms(info, tex), uHeights: { value: tex.tileHeights }, uMiddle: middle },
    vertex: `attribute vec4 at; uniform highp sampler2DArray uHeights, uPhotoT, uKindsT; uniform sampler2D uTiles; uniform vec2 uMiddle; varying vec3 vC, vP, vN; varying float vT; ${NOISE}
      float h1(ivec2 p, int l) { return texelFetch(uHeights, ivec3(clamp(p, ivec2(0), ivec2(${n - 1})), l), 0).r; }
      void main() {
        vec2 cam = vec2(cameraPosition.x, -cameraPosition.z), p = at.xy + floor((uMiddle - at.xy) / ${t1} + 0.5) * ${t1}, e = (p + 0.5 * ${S}) / ${Q}; ivec2 t = ivec2(floor(e));
        float l = min(t.x, t.y) < 0 || max(t.x, t.y) >= ${count} ? -1.0 : texelFetch(uTiles, t, 0).r; vec2 q = fract(e); gl_Position = vec4(2.0, 2.0, 2.0, 1.0); vC = vP = vN = vec3(0.0); vT = 0.0; if (l < -0.5) return;
        vec2 off = abs(p - uMiddle) / ${t1}; float edge = (1.0 - smoothstep(0.42, 0.5, max(off.x, off.y))) * (1.0 - smoothstep(0.6, 0.8, distance(p, cam) / ${t1}));
        vec4 k = textureLod(uKindsT, vec3(q, l), 0.0); if (edge < 0.02 || at.w > k.r * (1.0 - 0.85 * k.b) * 1.15 - 0.1) return;
        vec2 f = q * ${(n - 1).toFixed(1)}; ivec2 i = ivec2(floor(f)); f = fract(f); int m = int(l); // the same two triangles as the ground
        float a = h1(i, m), b = h1(i + ivec2(1, 0), m), c = h1(i + ivec2(0, 1), m), d = h1(i + ivec2(1, 1), m), y = f.x + f.y < 1.0 ? a + (b - a) * f.x + (c - a) * f.y : d + (c - d) * (1.0 - f.x) + (b - d) * (1.0 - f.y);
        float patchy = noise(p * 0.22) * 0.6 + noise(p * 1.3) * 0.4, tall = ${tall.toFixed(3)} * (0.45 + 1.5 * patchy * patchy) * (0.7 + 0.6 * at.z) * edge, turn = at.w * 60.0, cs = cos(turn), sn = sin(turn); vec3 v = position;
        v.xz = mat2(cs, sn, -sn, cs) * v.xz * ${(tall * 0.8).toFixed(3)} * (0.7 + 0.6 * at.z); float wind = sin(uTime * 2.1 + p.x * 0.35 + p.y * 0.2) + 0.5 * sin(uTime * 5.3 + p.x * 1.7); v.x += wind * 0.10 * tall * position.y * position.y;
        vP = vec3(p.x + v.x, y + v.y * tall - 0.01, -p.y + v.z); vT = position.y; vN = normalize(vec3(v.x * 0.6 - (b - a) * 1.4, 1.0, v.z * 0.6 + (c - a) * 1.4));
        vC = textureLod(uPhotoT, vec3(q.x, 1.0 - q.y, l), 1.0).rgb * (0.75 + 0.7 * at.z) * mix(vec3(0.85, 1.08, 0.7), vec3(1.35, 1.15, 0.7), smoothstep(0.3, 1.0, at.w)); gl_Position = projectionMatrix * viewMatrix * vec4(vP, 1.0);
      }`,
    fragment: `varying vec3 vC, vP, vN; varying float vT; void main() { vec3 n = normalize(vN); gl_FragColor = vec4(haze(lit(vC, n, sunlit(vP, vec3(0.0, 1.0, 0.0)) * cloud(vP)) * mix(0.35, 1.7, vT), vP), 1.0);${END}}` });
  const mesh = new THREE.Mesh(g, mat); mesh.frustumCulled = false; mesh.renderOrder = 1.5; mesh.userData = { middle, tile }; return mesh;
}

function model(buf, { vertices: v, indices: n }) {
  const g = new THREE.BufferGeometry(), f = (at, k) => new THREE.BufferAttribute(new Float32Array(buf, at, k * v), k);
  g.setAttribute("position", f(0, 3)); g.setAttribute("normal", f(12 * v, 3)); g.setAttribute("uv", f(24 * v, 2)); g.setIndex(new THREE.BufferAttribute(new Uint32Array(buf, 32 * v, n), 1));
  g.setAttribute("sway1", new THREE.BufferAttribute(new Float32Array(v).fill(0.35), 1)); g.setAttribute("open", new THREE.BufferAttribute(new Float32Array(v).fill(0.8), 1)); return g;
}

export function buildPlants(info, d, tex) {
  const group = new THREE.Group(), shade = new THREE.Group(), lists = [], until = { rock: 110, fern: 45, shrub: 90 };
  const lawns = [lawn(info, tex, { tile: 15, tufts: 28000, blades: 7, width: 0.032, tall: 0.19 }), lawn(info, tex, { tile: 58, tufts: 40000, blades: 4, width: 0.12, tall: 0.24, simple: true })]; group.add(...lawns);
  for (const name of Object.keys(info.models)) {
    const rows = d[name], n = rows.length / 6, stone = info.models[name].solid, map = tex[`m_${name}`], geo = model(d[`m_${name}`], info.models[name]);
    const c = new Copies([[geo, stone ? solid(map, null, "#ffffff", 1, { photo: tex.area, size: info.size }) : leafy(map, name === "fern" ? "#a5b890" : "#aebf98", 0.5)]], n), s = new Copies([[geo, dark(stone ? null : map)]], n);
    for (const m of c.meshes) m.renderOrder = 1.6; group.add(c.group); shade.add(s.group); lists.push({ rows, n, c, s, until: until[name] || 100, cost: info.models[name].indices / 3 });
  }
  return { group, shade, update(view, forward) {
    const p = view.at; for (const l of lawns) { const { middle, tile } = l.userData; middle.value.set(p.x + forward.x * 0.3 * tile, -p.z - forward.z * 0.3 * tile); }
    for (const { rows, n, c, until } of lists) {
      c.count = 0;
      for (let i = 0; i < n; i++) { const o = 6 * i, x = rows[o], y = rows[o + 2], z = -rows[o + 1], k = rows[o + 3], far = Math.hypot(x - p.x, y - p.y, z - p.z), u = until * Math.min(1, Math.max(0.3, k / 1.8)); if (far < u && view.sees(x, y + 0.4 * k, z, 0.9 * k, 1e9)) c.add(x, y, z, k, rows[o + 4], 1, rows[o + 5], Math.min(1, (u - far) / (0.2 * u))); }
      c.done();
    }
  }, cast(x, z, half) { // in portions of at most 250 000 triangles, and only what can be seen from around there
    const out = [], clear = () => { for (const l of lists) { l.s.count = 0; l.s.done(); } };
    for (const { rows, n, s, until, cost } of lists) {
      const near = Math.min(half, until + 80), list = []; for (let i = 0; i < n; i++) if (Math.hypot(rows[6 * i] - x, -rows[6 * i + 1] - z) < near) list.push(6 * i);
      const many = Math.max(1, Math.floor(250000 / cost)); for (let a = 0; a < list.length; a += many) out.push(() => { clear(); for (const o of list.slice(a, a + many)) s.add(rows[o], rows[o + 2], -rows[o + 1], rows[o + 3], rows[o + 4], 1, rows[o + 5], 1); s.done(); });
    }
    return out;
  } };
}
