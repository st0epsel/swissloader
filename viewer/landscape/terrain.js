// The ground: a coarse grid for the whole area, fine tiles along the course, and a wheel of
// rings out to the horizon.
import * as THREE from "three";
import { END, NOISE, U, material } from "./common.js";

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

export function groundUniforms(info, tex) { // for everything that looks up the ground: also grass
  return { uTiles: { value: tex.lookup }, uPhotoT: { value: tex.tilePhoto }, uKindsT: { value: tex.tileKinds }, uPhotoA: { value: tex.area }, uKindsA: { value: tex.areaKinds }, uWaterA: { value: tex.areaWater } };
}

export function buildTerrain(info, d, tex) {
  const S = info.size, group = new THREE.Group(), T = info.tiles, names = ["grass", "gravel", "forest", "rock"], pieces = [];
  const mat = material({ side: THREE.FrontSide, uniforms: { ...groundUniforms(info, tex), uSurface: { value: tex.surfaces }, uBump: { value: tex.bumps }, uAt: { value: T.list.map((t) => new THREE.Vector2(...t.at)) }, uMean: { value: names.map((k) => new THREE.Vector3(...info.textures[k])) } },
    vertex: "attribute vec4 shape; varying vec3 vP, vN; flat varying float vL; void main() { vP = position; vN = shape.xyz; vL = shape.w; gl_Position = projectionMatrix * viewMatrix * vec4(position, 1.0); }",
    fragment: `varying vec3 vP, vN; flat varying float vL; uniform highp sampler2DArray uPhotoT, uKindsT, uSurface, uBump; uniform sampler2D uPhotoA, uKindsA, uWaterA; uniform vec3 uMean[4]; uniform vec2 uAt[${T.list.length}]; ${NOISE}
      vec3 tx(float k, vec2 p) { return texture(uSurface, vec3(p, k)).rgb; }
      vec3 two(float k, vec2 p) { return mix(tx(k, p), tx(k, p.yx * 0.37 + 0.31), 0.45); } // two sizes, so that it doesn't repeat visibly
      void main() {
        vec2 e = vec2(vP.x, -vP.z) / ${S.toFixed(1)} + 0.5, at = (e * ${(info.nArea - 1).toFixed(1)} + 0.5) / ${info.nArea.toFixed(1)}; vec4 k; vec3 photo; bool fine = vL > -0.5;
        if (fine) { vec2 q = e * ${(S / T.size).toFixed(1)}, t = clamp(q - uAt[int(vL + 0.5)], 0.0, 1.0);
          k = textureGrad(uKindsT, vec3((t * ${(info.nKinds - 1).toFixed(1)} + 0.5) / ${info.nKinds.toFixed(1)}, vL), dFdx(q), dFdy(q)); photo = textureGrad(uPhotoT, vec3(t.x, 1.0 - t.y, vL), dFdx(q), dFdy(q)).rgb; }
        else { k = texture2D(uKindsA, at); photo = texture2D(uPhotoA, e).rgb; }
        float wet = texture2D(uWaterA, at).r * smoothstep(0.9, 0.97, normalize(vN).y), far = distance(cameraPosition, vP), direct = mix(1.0, sunlit(vP, normalize(vN)), fine ? 0.92 : far < 220.0 ? 0.7 : 0.45) * cloud(vP);
        vec3 c, n = normalize(vN);
        if (wet > 0.99) c = water(vP, photo * 0.55, direct);
        else {
          float close = uDetail * (1.0 - smoothstep(40.0, 170.0, far)); vec2 p = vP.xz; vec3 made = photo, nn = vec3(0.0); float fF = 0.0, fR = 0.0;
          float edge = (noise(p * 2.3) + noise(p * 7.0) - 1.0) * 0.45; // the texture decides where the border between two kinds runs
          fF = smoothstep(0.35, 0.65, k.b + edge * step(0.02, k.b)); fR = smoothstep(0.3, 0.7, k.a + edge * step(0.02, k.a)); float fG = smoothstep(0.3, 0.7, k.g + edge * step(0.02, k.g));
          if (far < 170.0 || fF + fR > 0.01) {
            vec3 grass = photo * mix(vec3(1.0), two(0.0, p / 1.7) / uMean[0], 0.75) * (0.86 + 0.28 * noise(p * 0.35)), gravel = photo * mix(vec3(1.0), two(1.0, p / 2.2) / uMean[1], 0.8);
            vec3 forest = two(2.0, p / 2.4) * vec3(0.75, 0.82, 0.62) * (0.7 + 0.6 * noise(p * 0.4)); forest = mix(forest, vec3(0.045, 0.075, 0.02), 0.65 * smoothstep(0.45, 0.75, noise(p * 0.7) * 0.6 + noise(p * 3.1) * 0.4));
            made = mix(mix(grass, forest, fF), gravel, fG); vec3 rn = vec3(0.0);
            if (k.a > 0.01) { vec3 w = pow(abs(n), vec3(4.0)); w /= w.x + w.y + w.z; vec3 v = vP / 5.0; vec3 r = tx(3.0, v.zy) * w.x + two(3.0, v.xz) * w.y + tx(3.0, v.xy) * w.z; float lum = dot(r, vec3(0.4, 0.4, 0.2)) / dot(uMean[3], vec3(0.4, 0.4, 0.2));
              float big = dot(tx(3.0, vec2(v.x + v.z, v.y) * 0.13), vec3(0.4, 0.4, 0.2)) / dot(uMean[3], vec3(0.4, 0.4, 0.2)); // a second, large structure for walls of rock
              vec3 rock = mix(vec3(0.27, 0.265, 0.24), vec3(0.10, 0.12, 0.06), smoothstep(0.5, 0.8, noise(p * 0.5 + vP.y * 0.3))) * mix(1.0, lum, 0.9) * mix(1.0, big, 0.6);
              rn = (texture(uBump, vec3(v.zy, 3.0)).rgb * w.x + texture(uBump, vec3(v.xz, 3.0)).rgb * w.y + texture(uBump, vec3(v.xy, 3.0)).rgb * w.z) * 2.0 - 1.0; made = mix(made, mix(photo, rock, fine ? 1.0 : 0.6), fR); }
            if (far < 170.0) nn = mix(mix(mix(texture(uBump, vec3(p / 1.7, 0.0)).rgb, texture(uBump, vec3(p / 2.4, 2.0)).rgb, fF), texture(uBump, vec3(p / 2.2, 1.0)).rgb, fG) * 2.0 - 1.0, rn, fR) * close * mix(1.0, 1.6, fR);
          }
          c = mix(photo, made, max(close, uDetail * max(fF, fR) * (fine ? 1.0 : 1.0 - smoothstep(120.0, 420.0, far))));
          n = normalize(n + vec3(nn.x, 0.0, -nn.y)); if (!fine) n = normalize(mix(n, vec3(0.0, 1.0, 0.0), 0.45)); // the photo has its own shading
          c = lit(c, n, direct); if (wet > 0.01) c = mix(c, water(vP, photo * 0.55, direct), wet);
        }
        gl_FragColor = vec4(haze(c, vP), 1.0);${END}}` });
  const add = (p, levels) => { const m = new THREE.Mesh(p.g, mat); m.frustumCulled = false; m.visible = false; group.add(m); pieces.push({ ...p, m, levels: levels.map(([until, i]) => [until, i]), r: Math.hypot(p.half * Math.SQRT2, (p.high - p.low) / 2) }); };
  const k = Math.round(T.size / info.area.step), n = info.nArea, side = Math.round(S / T.size), fine = new Set(T.list.map((t) => `${t.at}`));
  for (let i = 0; i < side; i++) for (let j = 0; j < side; j++) if (!fine.has(`${[j, i]}`)) add(piece(d.area, n, info.area.step, i * k, j * k, k, -S / 2, S / 2, -1, i && j && i < side - 1 && j < side - 1 ? 4 : 30), [[500, indices(k, 1)], [1500, indices(k, 5)], [1e9, indices(k, 25)]]);
  const cells = Math.round(T.size / T.step), P = 5, c = cells / P;
  T.list.forEach((t, l) => { const [j, i] = t.at; for (let a = 0; a < P; a++) for (let b = 0; b < P; b++) add(piece(d.tiles[l], cells + 1, T.step, a * c, b * c, c, -S / 2 + j * T.size, S / 2 - i * T.size, l, 1.5), [[70, indices(c, 1)], [170, indices(c, 2)], [450, indices(c, 4)], [1e9, indices(c, 20)]]); });
  return { group, pieces, update(view) {
    const p = view.at; let shown = 0;
    for (const q of pieces) {
      q.m.visible = view.sees(q.x, 0.5 * (q.low + q.high), q.z, q.r, q.high); if (!q.m.visible) continue; shown++;
      const dist = Math.hypot(Math.max(0, Math.abs(p.x - q.x) - q.half), Math.max(0, p.y - q.high, q.low - p.y), Math.max(0, Math.abs(p.z - q.z) - q.half));
      q.g.setIndex(q.levels.find((l) => dist < l[0])[1]); q.m.renderOrder = 1 + dist / 1e4; // near ones first: they cover others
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
    vertex: "attribute vec3 position1; varying vec3 vP, vN; varying vec2 vU; void main() { vP = position; vN = normal; vU = uv; gl_Position = projectionMatrix * viewMatrix * vec4(position, 1.0); float s = clamp(log(distance(position, cameraPosition) / 1000.0) / 4.0, 0.0, 1.0); gl_Position.z = gl_Position.w * mix(0.99996, 0.999998, s); }".replace("attribute vec3 position1; ", ""), // always behind the area
    fragment: `varying vec3 vP, vN; varying vec2 vU; uniform sampler2D uPhoto, uWet;
      void main() { if (max(abs(vP.x), abs(vP.z)) < ${(info.size / 2 - 14).toFixed(1)}) discard;
        vec3 photo = texture2D(uPhoto, vU).rgb, n = normalize(mix(normalize(vN), vec3(0.0, 1.0, 0.0), 0.35)); float wet = smoothstep(0.35, 0.65, texture2D(uWet, vU).r), direct = cloud(vP);
        vec3 c = lit(photo, n, direct); if (wet > 0.01) c = mix(c, water(vP, photo * 0.55, direct), wet);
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
