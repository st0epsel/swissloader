// Houses: real shapes. Fronts, roofs and windows are drawn by rules from the table of styles.
import * as THREE from "three";
import { END, NOISE, material } from "./common.js";

export const ROOFS = ["roof_clay", "roof_old", "roof_grey", "roof_slate", "roof_metal", "roof_gravel"]; // layers; in the order of homes.py
const SIZES = [2.1, 2.9, 5.6, 2.2, 2.0, 2.1]; // [m] of each sample; tiles a little smaller than real ones

export function styleTexture(rows) { // 16 numbers for each house
  const wide = 1024, n = Math.max(1, Math.ceil(rows.length / 4 / wide)), a = new Float32Array(4 * wide * n); a.set(rows);
  const t = new THREE.DataTexture(a, wide, n, THREE.RGBAFormat, THREE.FloatType); t.needsUpdate = true; return t;
}

// In squares of 250 m, so that only those in view are drawn.
export function buildHouses(rows, tex, means) {
  const look = houseMaterial(tex, means), cells = new Map(), group = new THREE.Group();
  for (let i = 0; i < rows.length; i += 24) { const k = Math.floor(rows[i] / 250) * 1000 + Math.floor(rows[i + 1] / 250); let c = cells.get(k); if (!c) cells.set(k, (c = [])); c.push(i); }
  for (const c of cells.values()) { const part = new Float32Array(24 * c.length); c.forEach((i, k) => part.set(rows.subarray(i, i + 24), 24 * k)); const m = new THREE.Mesh(geometry(part), look); m.renderOrder = 1; group.add(m); }
  return group;
}

function geometry(rows) {
  const n = rows.length / 8, g = new THREE.BufferGeometry(), pos = new Float32Array(3 * n), nor = new Int8Array(4 * n), uv = new Float32Array(2 * n), what = new Float32Array(3 * n);
  for (let i = 0; i < n; i++) { const r = 8 * i; pos[3 * i] = rows[r]; pos[3 * i + 1] = rows[r + 2]; pos[3 * i + 2] = -rows[r + 1]; uv[2 * i] = rows[r + 3]; uv[2 * i + 1] = rows[r + 4]; what[3 * i] = rows[r + 5]; what[3 * i + 1] = rows[r + 6]; what[3 * i + 2] = rows[r + 7]; }
  for (let i = 0; i + 2 < n; i += 3) {
    const p = 3 * i, ax = pos[p + 3] - pos[p], ay = pos[p + 4] - pos[p + 1], az = pos[p + 5] - pos[p + 2], bx = pos[p + 6] - pos[p], by = pos[p + 7] - pos[p + 1], bz = pos[p + 8] - pos[p + 2];
    const x = ay * bz - az * by, y = az * bx - ax * bz, z = ax * by - ay * bx, l = 127 / Math.max(1e-9, Math.hypot(x, y, z)); for (let k = 0; k < 3; k++) { nor[4 * (i + k)] = x * l; nor[4 * (i + k) + 1] = y * l; nor[4 * (i + k) + 2] = z * l; }
  }
  g.setAttribute("position", new THREE.BufferAttribute(pos, 3)); g.setAttribute("normal", new THREE.BufferAttribute(nor, 4, true)); g.setAttribute("uv", new THREE.BufferAttribute(uv, 2)); g.setAttribute("what", new THREE.BufferAttribute(what, 3));
  return g;
}

function houseMaterial(tex, means) {
  const mean = ROOFS.map((k) => new THREE.Vector3(...means[k]));
  return material({ side: THREE.DoubleSide, uniforms: { tPlaster: { value: tex.plaster }, tWood: { value: tex.wood }, nWood: { value: tex.wood_n }, tRoof: { value: tex.roofs }, nRoof: { value: tex.roofBumps }, uMean: { value: mean }, uStyle: { value: tex.styles } },
    vertex: "attribute vec3 what; flat varying vec3 vK; varying vec2 vU; varying vec3 vP, vN; void main() { vK = what; vU = uv; vP = position; vN = normal; gl_Position = projectionMatrix * viewMatrix * vec4(position, 1.0); }",
    fragment: `uniform sampler2D tPlaster, tWood, nWood; uniform highp sampler2DArray tRoof, nRoof; uniform highp sampler2D uStyle; uniform vec3 uMean[${ROOFS.length}]; flat varying vec3 vK; varying vec2 vU; varying vec3 vP, vN; ${NOISE}
      const float SIZE[${ROOFS.length}] = float[${ROOFS.length}](${SIZES.map((v) => v.toFixed(2)).join(", ")}); const vec3 GREY = vec3(0.3, 0.5, 0.2);
      vec4 style(int k) { int i = int(vK.y + 0.5) * 4 + k; return texelFetch(uStyle, ivec2(i & 1023, i >> 10), 0); }
      float box(vec2 q, vec2 size, vec2 w) { vec2 a = smoothstep(-w, w, q) * smoothstep(-w, w, size - q); return a.x * a.y; } // 1 inside a rectangle, with soft edges
      // One window from its lower left corner: colour and share of glass.
      vec4 window(vec2 q, vec2 size, vec2 w, float blinds, float chance, float own) {
        float half_ = size.x > 1.05 ? min(abs(q.x - size.x * 0.5), abs(q.x)) : 9.0, pane = box(q - 0.07, size - 0.14, w) * smoothstep(0.03 - w.x, 0.03 + w.x, half_);
        vec3 frame = own < 0.6 ? vec3(0.66, 0.65, 0.61) : own < 0.8 ? vec3(0.2, 0.12, 0.07) : vec3(0.11, 0.12, 0.13), behind = mix(vec3(0.02, 0.025, 0.03), vec3(0.16, 0.14, 0.11), step(0.6, chance) * step(0.25, abs(q.x / size.x - 0.5))); // some with curtains
        vec4 c = vec4(mix(frame, behind, pane), pane);
        if (blinds > 1.5) { float down = chance < 0.55 ? 0.12 : chance < 0.85 ? 0.45 : 0.97, k = smoothstep(-w.y, w.y, q.y - size.y * (1.0 - down)); c = mix(c, vec4(vec3(0.42, 0.42, 0.4) * (0.8 + 0.3 * smoothstep(0.0, 0.5, fract(q.y / 0.08)) * (1.0 - smoothstep(0.02, 0.06, w.y))), 0.0), k); }
        c.rgb *= mix(0.45, 1.0, smoothstep(0.0, 0.14, size.y - q.y)); return c; }
      void main() {
        int k = int(vK.x + 0.5); vec4 a = style(0), b = style(1), d = style(2), e = style(3); vec3 c, bump = vec3(0.0), n = normalize(vN), v = normalize(cameraPosition - vP); float glass = 0.0, own = d.w; if (dot(n, v) < 0.0) n = -n;
        vec2 w = max(fwidth(vU) * 0.7, vec2(0.004));
        if (k == 0) { // wall: plaster, on some houses wood above; and the windows of houses further away
          float edge = smoothstep(b.w - 0.01, b.w + 0.01, vU.y); vec3 plaster = mix(vec3(0.62, 0.61, 0.585), texture2D(tPlaster, vU / 3.0).rgb * 3.2, 0.35) * d.rgb, wood = texture2D(tWood, vU.yx / 1.9).rgb * vec3(1.5, 1.35, 1.2) * mix(0.7, 1.2, own);
          plaster *= (0.8 + 0.2 * smoothstep(0.0, 0.9, vU.y)) * (0.92 + 0.12 * noise(vU * vec2(0.9, 0.25) + own * 40.0)); // splashes at the bottom, streaks from rain
          c = mix(plaster, wood, edge) * (1.0 - 0.35 * edge * (1.0 - smoothstep(b.w, b.w + 0.12, vU.y))); bump = (texture2D(nWood, vU.yx / 1.9).rgb * 2.0 - 1.0) * edge;
          if (vK.z > 0.5) {
            float columns = mod(vK.z, 512.0), storeys = mod(floor(vK.z / 512.0), 64.0), low = floor(vK.z / 32768.0) - 4.0;
            if (b.z > 1.5) { // a front of glass: panes between thin bars, dark bands at the floors
              vec2 q = vec2(vU.x, mod(vU.y, a.x)), cell = floor(vec2(vU.x / 1.35, vU.y / a.x)); float bar = smoothstep(0.035 + w.x, 0.035 - w.x, abs(mod(q.x + 0.675, 1.35) - 0.675)) * (1.0 - smoothstep(0.2, 0.7, w.x)), band = smoothstep(0.55 + w.y, 0.55 - w.y, q.y) * (1.0 - smoothstep(0.6, 2.0, w.y));
              float r = hash(cell + own * 91.0); vec3 tint = mix(vec3(0.03, 0.045, 0.05), vec3(0.05, 0.05, 0.045), own); c = mix(tint * (0.7 + 0.9 * r), vec3(0.07, 0.08, 0.085), band * 0.7); c = mix(c, vec3(0.16), bar); glass = (1.0 - bar) * (1.0 - 0.45 * band); n = normalize(n + vec3(r - 0.5, 0.0, hash(cell.yx + 3.0) - 0.5) * 0.012);
            } else {
              float col = floor(vU.x / a.y), row = floor(vU.y / a.x);
              if (col >= 0.0 && col < columns && row >= low && row < low + storeys) {
                float by = floor(own * 997.0), chance = hash(vec2(col + by, row + 7.0 * by)); vec2 q = vec2(vU.x - (col + 0.5) * a.y - 0.3 * (a.y - a.z) * (hash(vec2(col, by)) - 0.5) + 0.5 * a.z, vU.y - row * a.x - b.x), size = vec2(a.z, a.w);
                if (chance > 0.06) {
                  float side = b.y > 0.5 && b.y < 1.5 ? box(q + vec2(0.5 * size.x + 0.02, 0.02), vec2(2.0 * size.x + 0.04, size.y + 0.04), w) : 0.0; vec3 shutter = own < 0.45 ? vec3(0.05, 0.1, 0.06) : own < 0.75 ? vec3(0.2, 0.08, 0.05) : vec3(0.23, 0.22, 0.2);
                  c = mix(c, shutter * (0.7 + 0.4 * step(0.2, fract(q.y * 12.0)) * (1.0 - smoothstep(0.01, 0.05, w.y))), side); vec4 f = window(q, size, w, b.y, fract(chance * 7.0), own); float in_ = box(q, size, w); c = mix(c, f.rgb, in_); glass = f.a * in_; bump *= 1.0 - in_;
                } } } }
        } else if (k == 1) { c = texture2D(tWood, vU / 1.6).rgb * vec3(1.1, 1.0, 0.9); bump = (texture2D(nWood, vU / 1.6).rgb * 2.0 - 1.0) * 0.5; }
        else if (k == 2 || k == 7) { // the roof: colour from the photo, tiles from a sample of the same kind
          int l = k == 7 ? 5 : int(e.w + 0.5); vec2 q = vec2(vU.x + own * 7.0, -vU.y) / SIZE[l]; vec3 t = texture(tRoof, vec3(q, float(l))).rgb / uMean[l]; float s = dot(t, GREY * uMean[l]) / dot(uMean[l], GREY);
          c = e.rgb * mix(vec3(s), t, 0.35) * (0.86 + 0.28 * noise(vU * 0.55 + own * 50.0)) * (0.93 + 0.14 * noise(vU * 3.1)); bump = (texture(nRoof, vec3(q, float(l))).rgb * 2.0 - 1.0) * (k == 7 ? 0.7 : 1.3); }
        else if (k == 3) { float o = floor(vK.z / 1e6), z = vK.z - o * 1e6; vec2 size = vec2(mod(z, 1000.0), floor(z / 1000.0)) / 100.0; vec4 f = window(vU, size, w, b.y, (o + 0.5) / 10.0, own); c = f.rgb; glass = f.a; }
        else if (k == 4) c = vec3(0.62, 0.6, 0.56);
        else if (k == 5) c = (own < 0.45 ? vec3(0.05, 0.1, 0.06) : own < 0.75 ? vec3(0.2, 0.08, 0.05) : vec3(0.23, 0.22, 0.2)) * (0.7 + 0.4 * step(0.2, fract(vU.y * 12.0)) * (1.0 - smoothstep(0.01, 0.05, w.y)));
        else if (k == 6) c = vec3(0.3, 0.29, 0.27) * (0.85 + 0.3 * noise(vU * 4.0));
        else if (k == 8) { float line = smoothstep(0.0, 0.025, abs(fract(vU.y / 0.5) - 0.5) * 0.5) ; c = (own < 0.5 ? vec3(0.5, 0.49, 0.46) : own < 0.8 ? vec3(0.17, 0.1, 0.06) : vec3(0.14, 0.15, 0.16)) * mix(0.45, 1.0, line); }
        else if (k == 10) { // solar panels: u and v count panels; cells, bright lines and a frame
          bool old = mod(vK.z, 2.0) > 0.5, lying = vK.z > 1.5; vec2 q = fract(vU), size = lying ? vec2(1.76, 1.04) : vec2(1.04, 1.76), cells = lying ? vec2(10.0, 6.0) : vec2(6.0, 10.0), m = min(q, 1.0 - q) * size, ww = fwidth(vU) * size;
          vec2 g = abs(fract(q * cells) - 0.5) / cells * size, lw = max(ww, vec2(0.002)); float fade = 1.0 - smoothstep(0.02, 0.12, max(ww.x, ww.y)), gap = max(smoothstep(0.5 / cells.x * size.x - 0.006 - lw.x, 0.5 / cells.x * size.x - 0.002, g.x), smoothstep(0.5 / cells.y * size.y - 0.006 - lw.y, 0.5 / cells.y * size.y - 0.002, g.y)) * fade;
          float rim = 1.0 - min(smoothstep(0.02 - ww.x, 0.03 + ww.x, m.x), smoothstep(0.02 - ww.y, 0.03 + ww.y, m.y)), r = hash(floor(vU) + own * 77.0); rim *= 1.0 - 0.6 * smoothstep(0.1, 0.6, max(ww.x, ww.y));
          c = old ? vec3(0.012, 0.025, 0.075) : vec3(0.010, 0.012, 0.020); c *= 0.85 + 0.3 * r; c = mix(c, old ? vec3(0.2, 0.22, 0.26) : vec3(0.035, 0.04, 0.05), 0.7 * gap); c = mix(c, old ? vec3(0.42) : vec3(0.05), rim); glass = 0.75 * (1.0 - rim); }
        else { c = own < 0.5 ? vec3(0.16, 0.08, 0.045) : own < 0.8 ? vec3(0.08, 0.1, 0.11) : vec3(0.4, 0.39, 0.36); vec2 q = abs(vU - vec2(0.52, 1.55)); float pane = step(q.x, 0.28) * step(q.y, 0.35); c = mix(c, vec3(0.03), pane); glass = pane; }
        vec3 tx = normalize(cross(vec3(0.0, 1.0, 0.001), n)), ty = cross(n, tx), m = normalize(n + (tx * bump.x + ty * bump.y) * 0.8);
        float direct = dot(n, uSun) > 0.0 ? sunlit(vP, n) * cloud(vP) : 0.0; c = lit(c, m, direct);
        if (glass > 0.0) { vec3 r = reflect(-v, n); float f = (vK.x < 0.5 && b.z > 1.5 ? 0.22 : 0.06), mirror_ = f + (1.0 - f) * pow(1.0 - max(dot(n, v), 0.0), 5.0); c += glass * (r.y < 0.0 ? vec3(0.10, 0.13, 0.07) : mirror(r)) * mirror_ * (vK.x < 0.5 && b.z > 1.5 ? 1.1 : 1.6); }
        gl_FragColor = vec4(haze(c, vP), 1.0);${END}}` });
}
