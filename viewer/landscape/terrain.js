// The ground: a coarse grid for the whole area, fine tiles along the course, and a wheel of
// rings out to the horizon.
import * as THREE from "three";
import { BEHIND, END, MEADOW, NOISE, U, material } from "./common.js";

// For each kind of rock the layers of its textures: rough, with beds, from near; and how much it has beds.
export const stoneLayers = (info, names) => info.stones.kinds.map((k) => new THREE.Vector4(names.indexOf(k.rough), names.indexOf(k.beds), names.indexOf(k.grain), k.bedded));
export const surfacesOf = (info) => [...new Set([...SURFACES, ...info.stones.kinds.flatMap((k) => [k.rough, k.beds, k.grain])])];
export const SURFACES = ["grass", "gravel", "forest", "rock", "cliff", "scree", "soil", "snow", "asphalt"]; // layers of the close-up textures
const BLUR = 0.0035; // height error per distance that nobody sees: one or two pixels
const shared = new Map();
function indices(cells, stride) { // of a square piece with skirts; the same for all pieces of this size
  const key = `${cells} ${stride}`; if (shared.has(key)) return shared.get(key);
  const w = cells + 1, idx = [], at = (i, j) => i * w + j, skirt = (e, k) => w * w + e * w + k;
  for (let i = 0; i < cells; i += stride) for (let j = 0; j < cells; j += stride) { const a = at(i, j), b = at(i, j + stride), c = at(i + stride, j), d = at(i + stride, j + stride); idx.push(a, b, c, b, d, c); }
  for (let k = 0; k < cells; k += stride) for (const [e, f, flip] of [[0, (q) => at(0, q), 0], [1, (q) => at(cells, q), 1], [2, (q) => at(q, 0), 1], [3, (q) => at(q, cells), 0]]) {
    const a = f(k), b = f(k + stride), c = skirt(e, k), d = skirt(e, k + stride); idx.push(...(flip ? [a, b, c, b, d, c] : [a, c, b, b, c, d]));
  }
  const t = new THREE.BufferAttribute(cells * cells > 60000 ? new Uint32Array(idx) : new Uint16Array(idx), 1); shared.set(key, t); return t;
}

function piece(h, n, step, i0, j0, cells, x0, z0, layer, deep) { // rows go north; (x0, z0): place of the first value
  const w = cells + 1, count = w * w + 4 * w, pos = new Float32Array(3 * count), nor = new Int8Array(4 * count); let low = 1e9, high = -1e9;
  const at = (i, j) => h[Math.min(n - 1, Math.max(0, i)) * n + Math.min(n - 1, Math.max(0, j))];
  const put = (k, i, j, down) => { const y = at(i, j), gx = (at(i, j + 1) - at(i, j - 1)) / (2 * step), gz = -(at(i + 1, j) - at(i - 1, j)) / (2 * step), l = 127 / Math.hypot(gx, 1, gz);
    pos[3 * k] = x0 + j * step; pos[3 * k + 1] = y - down; pos[3 * k + 2] = z0 - i * step; nor[4 * k] = -gx * l; nor[4 * k + 1] = l; nor[4 * k + 2] = -gz * l; nor[4 * k + 3] = layer; if (!down) { low = Math.min(low, y); high = Math.max(high, y); } };
  for (let i = 0; i <= cells; i++) for (let j = 0; j <= cells; j++) put(i * w + j, i0 + i, j0 + j, 0);
  for (let k = 0; k <= cells; k++) { put(w * w + k, i0, j0 + k, deep); put(w * w + w + k, i0 + cells, j0 + k, deep); put(w * w + 2 * w + k, i0 + k, j0, deep); put(w * w + 3 * w + k, i0 + k, j0 + cells, deep); }
  const g = new THREE.BufferGeometry(); g.setAttribute("position", new THREE.BufferAttribute(pos, 3)); g.setAttribute("shape", new THREE.BufferAttribute(nor, 4));
  return { g, low, high, x: x0 + (j0 + cells / 2) * step, z: z0 - (i0 + cells / 2) * step, half: cells * step / 2 };
}

// How far the ground lies from a mesh that only uses every stride-th point: 2.5 times the usual distance. Not the largest
// one, or a single notch would keep a whole piece fine; its light and shade are drawn per pixel anyway.
function errorOf(h, n, i0, j0, cells, stride) {
  let sum = 0, n2 = 0; if (stride === 1) return 0;
  for (let i = 0; i < cells; i += stride) for (let j = 0; j < cells; j += stride) {
    const o = (i0 + i) * n + j0 + j, a = h[o], b = h[o + stride], c = h[o + stride * n], d = h[o + stride * n + stride];
    for (let p = 0; p <= stride; p++) for (let q = 0; q <= stride; q++) { const f = q / stride, g = p / stride, y = f + g < 1 ? a + (b - a) * f + (c - a) * g : d + (c - d) * (1 - f) + (b - d) * (1 - g); sum += (h[o + p * n + q] - y) ** 2; n2++; }
  }
  return 2.5 * Math.sqrt(sum / n2);
}

export function groundUniforms(info, tex) { // for everything that looks up the ground: also grass
  return { uTiles: { value: tex.lookup }, uPhotoT: { value: tex.tilePhoto }, uKindsT: { value: tex.tileKinds }, uPhotoA: { value: tex.area }, uKindsA: { value: tex.areaKinds }, uCoverT: { value: tex.tileCover }, uCoverA: { value: tex.areaCover }, uShapeT: { value: tex.tileShape }, uShapeA: { value: tex.areaShape }, uWaterA: { value: tex.areaWater }, uStreet: { value: tex.streets } };
}

export function buildTerrain(info, d, tex) {
  const S = info.size, group = new THREE.Group(), T = info.tiles, names = surfacesOf(info), pieces = [];
  const mat = material({ side: THREE.FrontSide, uniforms: { ...groundUniforms(info, tex), uSurface: { value: tex.surfaces }, uBump: { value: tex.bumps }, uAt: { value: T.list.map((t) => new THREE.Vector2(...t.at)) }, uMean: { value: names.map((k) => new THREE.Vector3(...info.textures[k])) }, uStone: { value: stoneLayers(info, names) } },
    vertex: "attribute vec4 shape; varying vec3 vP; flat varying float vL; void main() { vP = position; vL = shape.w; gl_Position = projectionMatrix * viewMatrix * vec4(position, 1.0); }",
    fragment: `varying vec3 vP; flat varying float vL; uniform highp sampler2DArray uPhotoT, uKindsT, uCoverT, uShapeT, uSurface, uBump; uniform sampler2D uPhotoA, uKindsA, uCoverA, uShapeA, uWaterA, uStreet; uniform vec3 uMean[${names.length}]; uniform vec2 uAt[${T.list.length}]; uniform vec4 uStone[${info.stones.kinds.length}]; ${NOISE} ${MEADOW}
      const vec3 GREY = vec3(0.3, 0.5, 0.2);
      vec3 tx(int k, vec2 p) { return texture(uSurface, vec3(p, float(k))).rgb; }
      float lum(int k, vec2 p) { return dot(tx(k, p), GREY) / dot(uMean[k], GREY); } // structure of a texture without its colour, 1 on average
      vec3 bump(int k, vec2 p) { return texture(uBump, vec3(p, float(k))).rgb * 2.0 - 1.0; }
      // The same texture at two turned places, mixed in patches: no visible repetition.
      vec4 patches(int k, vec2 p) { // structure, and its slopes
        float m = smoothstep(0.35, 0.65, noise(p * 0.45)); vec2 q = mat2(0.8, 0.6, -0.6, 0.8) * p * 0.83 + 0.37; vec3 a = bump(k, p), b = bump(k, q); b.xy = mat2(0.8, -0.6, 0.6, 0.8) * b.xy;
        return vec4(mix(lum(k, p), lum(k, q), m), mix(a, b, m).xy, 1.0); }
      // A texture in irregular pieces, each from another place of it and tilted a little: the layers of a rock photo would
      // otherwise join to stripes across a whole wall, one for each repetition. Two sets of pieces take turns; each changes
      // its place only where the other one covers it. x: structure, yz: its slopes.
      vec3 one(int k, vec2 p, float h) { float t = 0.7 * (hash(vec2(h, 3.0)) - 0.5); mat2 m = mat2(cos(t), sin(t), -sin(t), cos(t)); vec2 q = m * p + vec2(hash(vec2(h, 5.0)), hash(vec2(h, 9.0))); return vec3(lum(k, q), bump(k, q).xy * m); }
      vec3 loose(int k, vec2 p) { float l = noise(p * 0.9 + 17.0) * 7.0, i = floor(l), f = smoothstep(0.35, 0.65, l - i), odd = mod(i, 2.0); f = mix(f, 1.0 - f, odd); // f: share of the odd ones
        if (f < 0.01) return one(k, p, i + odd); if (f > 0.99) return one(k, p, i + 1.0 - odd); return mix(one(k, p, i + odd), one(k, p, i + 1.0 - odd), f); }
      // Rock from three sides, at the sizes given by s [m]: structure and the push of the surface.
      vec4 stone(int k, vec3 p, vec3 w, float s) { vec3 v = p / s;
        vec4 r = vec4(0.0); if (w.x > 0.02) { vec3 b = bump(k, v.zy); r += vec4(lum(k, v.zy), 0.0, b.y, b.x) * w.x; } if (w.z > 0.02) { vec3 b = bump(k, v.xy); r += vec4(lum(k, v.xy), b.x, b.y, 0.0) * w.z; } if (w.y > 0.02) { vec3 b = bump(k, v.xz); r += vec4(lum(k, v.xz), b.x, 0.0, b.y) * w.y; } return r; }
      vec4 stones(int k, vec3 p, vec3 w, float s) { vec3 v = p / s; w = max(w - 0.08, 0.0); w /= w.x + w.y + w.z; // the same in irregular pieces
        vec4 r = vec4(0.0); if (w.x > 0.0) { vec3 b = loose(k, v.zy); r += vec4(b.x, 0.0, b.z, b.y) * w.x; } if (w.z > 0.0) { vec3 b = loose(k, v.xy); r += vec4(b.x, b.y, b.z, 0.0) * w.z; } if (w.y > 0.0) { vec3 b = loose(k, v.xz); r += vec4(b.x, b.y, 0.0, b.z) * w.y; } return r; }
      // Crags of a steep wall from noise: nothing repeats and nothing lies in rows. q: along the wall and up [m]. Each size has its
      // own direction: ribs and gullies that run down, ledges that run along, blocks. x: tone, y: cracks between them, zw: slopes
      // along and up. Those that get too small for a pixel fade.
      void crag(inout vec4 c, vec2 q, vec2 size, float turn, float deep, float foot) { float show = smoothstep(2.5, 7.0, min(size.x, size.y) / foot); if (show <= 0.0) return;
        float co = cos(turn), si = sin(turn); mat2 m = mat2(co, si, -si, co); vec3 w = waves(m * q / size); float a = abs(w.x), way = w.x < 0.0 ? -1.0 : 1.0; vec2 g = (way * w.yz * min(vec2(1.0), size.yx / size)) * m;
        float broken = smoothstep(0.4, 0.65, noise(q / (1.7 * size.x + size.y) + turn * 9.0)); // no crack runs on for ever
        c += show * vec4(1.4 * (a - 0.17), 0.0, deep * g * smoothstep(0.0, 0.08, a)); c.y = max(c.y, show * broken * (1.0 - smoothstep(0.0, 0.035 + 0.6 * foot / min(size.x, size.y), a))); }
      vec4 crags(vec2 q, float foot) { q += 5.0 * vec2(noise(q * 0.05) - 0.5, noise(q * 0.05 + 7.3) - 0.5) + 1.3 * vec2(noise(q * 0.23 + 3.1) - 0.5, noise(q * 0.23 + 11.7) - 0.5); vec4 c = vec4(0.0);
        crag(c, q, vec2(11.0, 27.0), 0.13, 0.5, foot); crag(c, q + 31.0, vec2(15.0, 6.5), -0.16, 0.45, foot); crag(c, q + 57.0, vec2(4.1, 3.1), 0.5, 0.4, foot); crag(c, q + 83.0, vec2(1.7, 1.1), -0.35, 0.35, foot); return c; }
      void main() {
        vec2 e = vec2(vP.x, -vP.z) / ${S.toFixed(1)} + 0.5, at = (e * ${(info.nArea - 1).toFixed(1)} + 0.5) / ${info.nArea.toFixed(1)}; vec4 k, more, shape; vec3 photo, around; bool fine = vL > -0.5;
        if (fine) { vec2 q = e * ${(S / T.size).toFixed(1)}, t = clamp(q - uAt[int(vL + 0.5)], 0.0, 1.0), dx = dFdx(q), dy = dFdy(q); vec3 u = vec3((t * ${(info.nKinds - 1).toFixed(1)} + 0.5) / ${info.nKinds.toFixed(1)}, vL);
          k = textureGrad(uKindsT, u, dx, dy); more = textureGrad(uCoverT, u, dx, dy); shape = textureGrad(uShapeT, vec3((t * ${(T.size / T.step).toFixed(1)} + 0.5) / ${(T.size / T.step + 1).toFixed(1)}, vL), dx, dy); photo = textureGrad(uPhotoT, vec3(t.x, 1.0 - t.y, vL), dx, dy).rgb; }
        else { k = texture2D(uKindsA, at); more = texture2D(uCoverA, at); shape = texture2D(uShapeA, at); photo = texture2D(uPhotoA, e, 2.2 * uDetail * (1.0 - smoothstep(40.0, 160.0, distance(cameraPosition, vP)))).rgb; } // close up its pixels would only be a blur: the textures below take over
        around = textureLod(uPhotoA, e, 5.0).rgb; // its mean over about 25 m
        vec3 n = normalize(shape.xyz * 2.0 - 1.0); float upright = 1.0 - smoothstep(0.3, 0.5, n.y);
        if (upright > 0.0) { vec4 wide = textureLod(uShapeA, at, 2.0); shape = mix(shape, wide, 0.85 * upright); n = normalize(shape.xyz * 2.0 - 1.0); } // a wall is only a few points wide: their steps would be bars
        if (upright > 0.0) { // it is also only a few pixels of the photo wide, which would run down it as stripes: its colour in large, from places that wander with the height
          vec2 q = mix(vec2(vP.x, vP.y), vec2(vP.z + 400.0, vP.y), smoothstep(0.35, 0.65, abs(n.x) / max(abs(n.x) + abs(n.z), 0.01))), wander = vec2(noise(q * 0.09) + 0.5 * noise(q * 0.31), noise(q * 0.09 + 5.0) + 0.5 * noise(q * 0.31 + 9.0)) - 0.75;
          photo = mix(photo, mix(textureLod(uPhotoA, e + wander * 11.0 / ${S.toFixed(1)}, 2.5).rgb, textureLod(uPhotoA, e, 4.0).rgb, 0.4), 0.92 * upright); }
        vec3 plain = n; float far = distance(cameraPosition, vP), wet = texture2D(uWaterA, at).r * smoothstep(0.9, 0.97, n.y), direct = sunlit(vP + 1.6 * upright * n, n) * cloud(vP); vec3 c;
        if (wet > 0.99) c = water(vP, photo * 0.55, direct);
        else {
          float close = uDetail * (1.0 - smoothstep(60.0, 220.0, far)); vec2 p = vP.xz; float hollow = smoothstep(0.15, 0.55, shape.a);
          vec2 rag = n.y > 0.6 ? p : vec2(abs(n.x) > abs(n.z) ? vP.z : vP.x, vP.y); float edge = (noise(rag * 2.3) + noise(rag * 7.0) - 1.0) * 0.5 * close; // the border between two kinds is ragged
          #define SHARE(x) smoothstep(0.3, 0.7, (x) + edge * step(0.02, x))
          float fF = SHARE(k.b) * (1.0 - upright), fR = max(SHARE(k.a), upright), fG = SHARE(k.g), fC = SHARE(more.r), fD = SHARE(more.g), fS = SHARE(more.b); vec3 push = vec3(0.0); float form = 1.0;
          vec3 made = photo; k.r *= 1.0 - upright; float open = mix(1.0, more.a, 0.85); // what the crowns above leave of the sky
          vec3 w = pow(abs(n), vec3(5.0)); w /= w.x + w.y + w.z; float lean = 1.0 - smoothstep(0.6, 0.82, n.y); // on slopes, structures seen from the side
          float turf = uDetail * k.r * (1.0 - fF) * (1.0 - fR) * (1.0 - fC);
          if (turf > 0.01) { // what the photo has of paths, damp hollows and mown strips, but stronger; and bumps, which the terrain is too smooth for
            made *= mix(vec3(1.0), clamp(pow(max(photo, 0.002) / max(around, 0.002), vec3(0.55)), 0.6, 1.5), turf);
            vec4 m = meadow(p + vP.y * 0.7, pixel(p)); m.y += 0.9 * (shape.a - 0.5); made = mix(made, grown(made, m), turf); push -= vec3(m.z, 0.0, m.w) * turf; }
          if (uDetail > 0.5 && k.r > 0.01 && far < 1500.0) { // tufts and patches of a meadow, which the photo no longer resolves
            float show = k.r * (1.0 - smoothstep(500.0, 1500.0, far)), a = noise(p * 0.55 + vP.y * 0.4) * 0.5 + noise(p * 1.4 + vP.y) * 0.3 + noise(p * 4.1 + vP.y * 2.0) * 0.2; vec4 tuft = patches(0, p / 7.0); tuft = vec4(tuft.x, tuft.y, 0.0, -tuft.z); if (lean > 0.01) tuft = mix(tuft, stone(0, vP, w, 7.0), lean); float s = 1.0 + 1.1 * (tuft.x - 1.0) + 1.7 * (patches(0, (p + vP.y * 0.7) / 33.0).x - 1.0); s = clamp(s, 0.35, 1.8); push += tuft.yzw * 0.9 * show * (1.0 - smoothstep(200.0, 600.0, far));
            made *= mix(vec3(1.0), mix(vec3(1.24, 1.16, 0.98), vec3(0.66, 0.78, 0.64), smoothstep(0.2, 0.8, a)) * mix(1.0, s, 0.95), show); }
          if (close > 0.0) { // small structure of the soft ground
            float s = 1.0; vec2 b = vec2(0.0); vec4 a;
            if (k.r > 0.01) { a = patches(0, p / 1.7); if (lean > 0.01) a.x = mix(a.x, stone(0, vP, w, 1.7).x, lean); s = mix(s, mix(1.0, a.x, 0.75) * (0.8 + 0.4 * noise(p * 0.35)), k.r); b += k.r * a.yz; }
            if (fG > 0.01) { a = patches(1, p / 2.2); s = mix(s, mix(1.0, a.x, 0.8), fG); b = mix(b, a.yz, fG); }
            if (fD > 0.01) { a = patches(6, p / 1.6); s = mix(s, mix(1.0, a.x, 0.9), fD); b = mix(b, 1.5 * a.yz, fD); }
            made = mix(made, made * s, close); push += vec3(b.x, 0.0, -b.y) * close;
          }
          if (uDetail > 0.5) {
            if (fF > 0.01) { float f = fF * (fine ? 1.0 : close); vec4 a = patches(2, p / 2.4); // under trees: litter and needles where it is dark, moss and herbs where light falls in
              vec3 litter = uMean[2] * a.x * vec3(0.8, 0.8, 0.62), herbs = vec3(0.05, 0.085, 0.022) * (0.5 + a.x * 0.8); float light = smoothstep(0.1, 0.6, more.a + 0.5 * (noise(p * 0.13) - 0.5) + 0.35 * (noise(p * 0.9) - 0.5));
              made = mix(made, mix(litter, herbs, light) * (0.75 + 0.5 * noise(p * 0.4)), f); push = mix(push, vec3(a.y, 0.0, -a.z) * close, f); }
            if (fC > 0.01) { // scree: stones of two sizes
              vec4 a = patches(5, p / 2.6), b = patches(5, p / 9.0 + 0.4); float s = mix(1.0, a.x, 0.85 * close + 0.1) * mix(1.0, b.x, 0.55); made = mix(made, photo * s, fC); push = mix(push, vec3(a.y, 0.0, -a.z) * 1.5 * close + vec3(b.y, 0.0, -b.z) * 0.8, fC); form = mix(form, 0.75 + 0.35 * hollow, fC); }
            if (fR > 0.01) { // rock: crags that catch light and shade, three sizes of surface, its hue from the photo
              vec2 border = e + (vec2(noise(p * 0.06), noise(p * 0.06 + 9.0)) + 0.35 * vec2(noise(p * 0.4), noise(p * 0.4 + 5.0)) - 0.675) * ${(14 / info.size).toFixed(6)}; vec4 sort = uStone[int(texelFetch(uWaterA, ivec2(clamp(border, 0.0, 1.0) * ${(info.nArea - 1).toFixed(1)} + 0.5), 0).g * 255.0 + 0.5)]; int A = int(sort.x + 0.5), B = int(sort.y + 0.5), C = int(sort.z + 0.5); // kind of rock from the geological map
              vec3 bent = vP + vec3(0.0, 2.5 * (noise(p * 0.045) - 0.5) + 6.0 * (noise(p * 0.011 + 7.0) - 0.5), 0.0); float steep = 1.0 - smoothstep(0.5, 0.8, n.y), foot = pixel(p) + abs(dFdx(vP.y)) + abs(dFdy(vP.y));
              float turned = smoothstep(0.35, 0.65, abs(plain.x) / max(abs(plain.x) + abs(plain.z), 0.01)); vec2 ux = vec2(vP.x, vP.y), uz = vec2(vP.z + 400.0, vP.y); // the wall seen from its two sides, mixed without a seam
              float side = (1.0 - smoothstep(0.55, 0.8, n.y)) * mix(0.35, 1.0, smoothstep(0.3, 0.7, noise(p * 0.007 + 3.0))) * sort.w, patch_ = smoothstep(0.38, 0.62, noise(vec2(vP.x + vP.z, vP.y) * 0.07)); vec4 big = mix(stone(A, bent.zyx + 5.0, w.zyx, 34.0).xwzy, stone(B, bent, w, 29.0), side), mid = side > 0.3 ? patch_ < 0.01 ? stones(B, bent, w, 7.0) : patch_ > 0.99 ? stone(A, bent.zyx * 0.9 + 3.1, w.zyx, 11.3).xwzy : mix(stones(B, bent, w, 7.0), stone(A, bent.zyx * 0.9 + 3.1, w.zyx, 11.3).xwzy, patch_) : stone(A, vP.zyx + 3.1, w.zyx, 9.0).xwzy;
              float s = mix(1.0, big.x, 0.85) * mix(1.0, mid.x, 0.8 - 0.55 * smoothstep(250.0, 1100.0, far)); push = mix(push, big.yzw * 0.9 + mid.yzw * 1.0, fR);
              if (steep > 0.01) { vec4 cx = turned < 0.99 ? crags(ux, foot) : vec4(0.0), cz = turned > 0.01 ? crags(uz, foot) : vec4(0.0), c4 = mix(cx, cz, turned); s *= (1.0 + 0.5 * steep * c4.x) * (1.0 - 0.36 * steep * c4.y);
                push -= fR * steep * vec3(cx.z * (1.0 - turned), c4.w, cz.z * turned); }
              if (close > 0.0) { vec4 small = stone(C, vP, w, 2.3); s *= mix(1.0, small.x, 0.8 * close); push += small.yzw * 1.0 * close * fR; }
              // Water leaves dark streaks below the edges, iron an ochre tint; both only on steep walls.
              #define DOWN(a, b, c) mix(noise(vec2(vP.x * a, vP.y * b) + c), noise(vec2(vP.z * a, vP.y * b) + c), turned)
              float run = DOWN(0.16, 0.022, 0.0) * 0.65 + DOWN(0.5, 0.05, 3.0) * 0.35, wetness = steep * smoothstep(0.52, 0.72, run) * smoothstep(0.35, 0.65, noise(p * 0.02 + 2.0)), iron = steep * smoothstep(0.58, 0.78, noise(p * 0.028 + vP.y * 0.03 + 11.0) * 0.7 + run * 0.3);
              float lichen = smoothstep(0.5, 0.75, noise(p * 0.21 + vP.y * 0.17) * 0.6 + noise(p * 1.7 + vP.y) * 0.4), patchy = 0.8 + 0.4 * noise(vec2(p.x + p.y, vP.y) * 0.06);
              vec3 face = photo * mix(1.0, 0.86, steep) * clamp(s, 0.2, 2.2) * patchy * mix(vec3(1.0), vec3(0.6, 0.62, 0.55), 0.5 * lichen) * mix(vec3(1.0), vec3(0.56, 0.57, 0.58), 0.6 * wetness) * mix(vec3(1.0), vec3(1.14, 0.96, 0.72), 0.45 * iron);
              // Where the photo is green, plants grow on what lies flat enough: ledges and cracks.
              float leafy = smoothstep(0.03, 0.16, (photo.g - max(photo.r, photo.b)) / max(photo.g, 0.01)) * smoothstep(0.3, 0.62, n.y + 0.35 * push.y / max(fR, 0.1) + 0.3 * (noise(p * 0.8 + vP.y * 0.9) - 0.5));
              if (leafy > 0.01) face = mix(face, photo * vec3(0.72, 0.9, 0.5) * (0.6 + 0.4 * patches(0, p / 2.0 + vP.y * 0.3).x), leafy);
              made = mix(made, face, fR); form = mix(form, 0.6 + 0.5 * hollow, fR); }
            if (fS > 0.01) { vec4 a = patches(7, p / 3.0); made = mix(made, max(photo, vec3(0.6, 0.63, 0.68)) * mix(1.0, a.x, 0.5), fS); push = mix(push, vec3(a.y, 0.0, -a.z) * 0.5 * close, fS); form = mix(form, 1.0, fS); }
          }
          { // streets: edge, surface and line in the middle from a picture of distances; colour from the photo, structure from samples
            vec3 st = texture2D(uStreet, e).rgb * 255.0; float in_ = (st.r - 128.0) / ${info.streets.edge.toFixed(1)};
            if (in_ > -1.0) {
              float paved = smoothstep(0.45, 0.55, st.g / 255.0), w = max(0.05, 0.6 * max(length(dFdx(p)), length(dFdy(p)))), worn = (noise(p * 1.1) - 0.5) * 0.5 + (noise(p * 5.0) - 0.5) * 0.25; in_ += worn * mix(1.0, 0.18, paved) * close; float f = smoothstep(-w, w, in_) * mix(0.8, 1.0, paved);
              if (f > 0.0) {
                vec4 s = paved > 0.5 ? patches(8, p / 2.5) : patches(1, p / 2.0); vec3 base = photo * mix(1.0, s.x, close * mix(0.9, 0.7, paved));
                if (paved > 0.5) { float old = noise(p * 0.09 + 3.0), mend = smoothstep(0.7, 0.72, noise(p * 0.35 + 11.0)) * step(0.55, old); base *= (0.93 + 0.14 * old) * (1.0 - 0.2 * mend) * mix(0.8, 1.0, smoothstep(0.0, 0.45, in_ + 0.2 * noise(p * 3.0))); // mended places, dirt along the edges
                  float side = abs(st.b - 128.0) / ${info.streets.middle.toFixed(1)}, dash = smoothstep(0.38, 0.34, (st.g / 255.0 - 0.6) / 0.4), line = smoothstep(0.075 + w, max(0.0, 0.075 - w), side) * min(1.0, 0.15 / w) * dash * smoothstep(1.6, 2.0, in_); base = mix(base, vec3(0.62) * (0.8 + 0.3 * noise(p * 9.0)), 0.85 * line); }
                else base *= mix(0.82, 1.08, smoothstep(0.1, 0.5, in_)); // worn tracks
                made = mix(made, base, f); push = mix(push, vec3(s.y, 0.0, -s.z) * close * mix(0.9, 0.5, paved), f); form = mix(form, 1.0, f); } } }
          push -= n * dot(push, n); n = normalize(n + push * mix(0.8, 1.15, fR)); c = made;
          float seen = mix(1.0, form, uDetail) * mix(0.65, 1.0, open);
          c = c * (skylight(n) * seen + uBeam * max(0.0, dot(n, uSun)) * smoothstep(-0.05, 0.1, dot(plain, uSun)) * direct * mix(1.0, form, 0.4));
          if (turf > 0.01) c *= mix(vec3(1.0), blades(n, normalize(cameraPosition - vP), direct), turf);
          if (wet > 0.01) c = mix(c, water(vP, photo * 0.55, direct), wet);
        }
        gl_FragColor = vec4(haze(c, vP), 1.0);${END}}` });
  const add = (p, levels) => { const m = new THREE.Mesh(p.g, mat); m.frustumCulled = false; m.visible = false; group.add(m); pieces.push({ ...p, m, levels, r: Math.hypot(p.half * Math.SQRT2, (p.high - p.low) / 2) }); };
  // Coarser with distance: as soon as nothing would move by more than about a pixel. So a wall of rock keeps its edges
  // for longer than a meadow.
  const levelsOf = (h, n, i0, j0, cells, strides) => strides.map((s) => [errorOf(h, n, i0, j0, cells, s) / BLUR, indices(cells, s)]).reverse();
  const k = Math.round(T.size / info.area.step), n = info.nArea, side = Math.round(S / T.size), fine = new Set(T.list.map((t) => `${t.at}`));
  for (let i = 0; i < side; i++) for (let j = 0; j < side; j++) if (!fine.has(`${[j, i]}`)) add(piece(d.area, n, info.area.step, i * k, j * k, k, -S / 2, S / 2, -1, i && j && i < side - 1 && j < side - 1 ? 12 : 30), levelsOf(d.area, n, i * k, j * k, k, [1, 5, 25]));
  const cells = Math.round(T.size / T.step), P = 5, c = cells / P;
  T.list.forEach((t, l) => { const [j, i] = t.at; for (let a = 0; a < P; a++) for (let b = 0; b < P; b++) add(piece(d.tiles[l], cells + 1, T.step, a * c, b * c, c, -S / 2 + j * T.size, S / 2 - i * T.size, l, 4), levelsOf(d.tiles[l], cells + 1, a * c, b * c, c, [1, 2, 4, 20])); });
  return { group, pieces, update(view) {
    const p = view.at; let shown = 0;
    for (const q of pieces) {
      q.m.visible = view.sees(q.x, 0.5 * (q.low + q.high), q.z, q.r, q.high); if (!q.m.visible) continue; shown++;
      const dist = Math.hypot(Math.max(0, Math.abs(p.x - q.x) - q.half), Math.max(0, p.y - q.high, q.low - p.y), Math.max(0, Math.abs(p.z - q.z) - q.half));
      q.g.setIndex(q.levels.find((l) => dist >= l[0])[1]); q.m.renderOrder = 1 + dist / 1e4; // near ones first: they cover others
    }
    return shown;
  } };
}

export function buildHorizon(info, d, tex) {
  const H = info.horizon, W = H.spokes, R = H.rings, w = W + 1, pos = new Float32Array(3 * w * R), nor = new Float32Array(3 * w * R), uv = new Float32Array(2 * w * R), group = new THREE.Group(), grow = Math.log(H.outer / H.inner);
  const rad = Array.from({ length: R }, (_, i) => H.inner * Math.exp(grow * i / (R - 1))), at = (i, j) => d.horizon[Math.min(R - 1, Math.max(0, i)) * W + ((j % W) + W) % W];
  for (let i = 0; i < R; i++) for (let j = 0; j <= W; j++) {
    const k = i * w + j, t = 2 * Math.PI * j / W, s = Math.sin(t), c = Math.cos(t), i0 = Math.max(0, i - 1), i1 = Math.min(R - 1, i + 1), out = (at(i1, j) - at(i0, j)) / (rad[i1] - rad[i0]), along = (at(i, j + 1) - at(i, j - 1)) / (rad[i] * 4 * Math.PI / W);
    pos.set([rad[i] * s, at(i, j), -rad[i] * c], 3 * k); const x = -(out * s + along * c), z = out * c - along * s, l = Math.hypot(x, 1, z); nor.set([x / l, 1 / l, z / l], 3 * k); uv.set([j / W, i / (R - 1)], 2 * k);
  }
  const mat = material({ uniforms: { uPhoto: { value: tex.horizon }, uWet: { value: tex.horizonWater } },
    vertex: `${BEHIND} varying vec3 vP, vN; varying vec2 vU; void main() { vP = position; vN = normal; vU = uv; gl_Position = projectionMatrix * viewMatrix * vec4(position, 1.0); gl_Position.z = gl_Position.w * behind(distance(position, cameraPosition)); }`, // always behind the area
    fragment: `varying vec3 vP, vN; varying vec2 vU; uniform sampler2D uPhoto, uWet; ${NOISE} ${MEADOW}
      void main() { if (max(abs(vP.x), abs(vP.z)) < ${(info.size / 2 - 14).toFixed(1)}) discard;
        vec3 photo = texture2D(uPhoto, vU).rgb, n = normalize(mix(normalize(vN), vec3(0.0, 1.0, 0.0), 0.35)); float wet = smoothstep(0.35, 0.65, texture2D(uWet, vU).r), direct = cloud(vP);
        float bright = max(photo.g, 0.002), green = uDetail * smoothstep(0.0, 0.12, (photo.g - photo.b) / bright) * smoothstep(0.9, 1.05, photo.g / max(photo.r, 0.002)), open = smoothstep(0.025, 0.07, bright), foot = pixel(vP.xz); vec3 view = normalize(cameraPosition - vP);
        if (green > 0.01) { vec4 m = meadow(vP.xz + vP.y * 0.7, foot); // meadows as in the area; in woods the crowns, which the photo is too coarse for
          float show = smoothstep(2.0, 5.0, 9.0 / foot); vec3 w = show > 0.0 ? waves(vP.xz / 9.0) * show : vec3(0.0); photo *= mix(vec3(1.0), mix(vec3(1.0 + 1.5 * w.x), grown(vec3(1.0), m), open), green);
          n = normalize(n - green * mix(vec3(w.y, 0.0, w.z) * 0.7, vec3(m.z, 0.0, m.w), open)); }
        vec3 c = lit(photo, n, direct); c *= mix(vec3(1.0), blades(n, view, direct), green * open); if (wet > 0.01) c = mix(c, water(vP, photo * 0.55, direct), wet);
        gl_FragColor = vec4(haze(c, vP), 1.0);${END}}` });
  const P = new THREE.BufferAttribute(pos, 3), N = new THREE.BufferAttribute(nor, 3), V = new THREE.BufferAttribute(uv, 2), edge = info.size / 2 - 20, inside = (i, j) => { const k = 3 * (i * w + j); return Math.max(Math.abs(pos[k]), Math.abs(pos[k + 2])) < edge; }, parts = 8; let triangles = 0;
  for (let s = 0; s < parts; s++) {
    const idx = []; let low = 1e9, high = -1e9;
    for (let i = 0; i < R - 1; i++) for (let j = s * W / parts; j < (s + 1) * W / parts; j++) {
      const a = i * w + j, b = a + 1, c = a + w, e = c + 1, seen = (q, r) => d.horizonSeen[q * W + (r % W)];
      if (!(seen(i, j) || seen(i, j + 1) || seen(i + 1, j) || seen(i + 1, j + 1)) || (inside(i, j) && inside(i, j + 1) && inside(i + 1, j) && inside(i + 1, j + 1))) continue;
      idx.push(a, b, c, b, e, c); low = Math.min(low, pos[3 * a + 1]); high = Math.max(high, pos[3 * a + 1]);
    }
    if (!idx.length) continue;
    const g = new THREE.BufferGeometry(); g.setAttribute("position", P); g.setAttribute("normal", N); g.setAttribute("uv", V); g.setIndex(new THREE.BufferAttribute(new Uint32Array(idx), 1)); triangles += idx.length / 3;
    const box = new THREE.Box3(); for (const k of idx) box.expandByPoint(new THREE.Vector3().fromArray(pos, 3 * k)); g.boundingBox = box; g.boundingSphere = box.getBoundingSphere(new THREE.Sphere());
    const m = new THREE.Mesh(g, mat); m.renderOrder = 5; group.add(m);
  }
  for (let k = 0; k < 32; k++) { let top = 0; for (let j = k * W / 32 - 8; j < k * W / 32 + 8; j++) for (let i = 0; i < R; i++) top = Math.max(top, (at(i, j) - (info.lift || 0) + 100) / rad[i]); U.uRidge.value[k] = top / Math.hypot(1, top); }
  return { group, triangles };
}
