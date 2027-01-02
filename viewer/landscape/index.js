// Draws a landscape (docs/format.md). Only needs three.js:
//   const land = await Landscape.load(renderer, (name) => fetch(`/data/${name}`));
//   scene.add(land.group);  land.update(camera, dt);  renderer.render(scene, camera);
// Camera: near 0.15, far 60000. Heights: land.ground(x, z). At the end: land.dispose().
import * as THREE from "three";
import { U } from "./common.js";
import { ROOFS, buildHouses, styleTexture } from "./houses.js";
import { buildPlants } from "./plants.js";
import { Shadows } from "./shadows.js";
import { Sky } from "./sky.js";
import { buildHorizon, buildTerrain, surfacesOf } from "./terrain.js";
import { buildTrees } from "./trees.js";
import { View } from "./view.js";

export const FORMAT = 4, NEAR = 0.15, FAR = 60000;
const FOG = U.uFog.value.toArray();

// The direction of the ground at each value of a grid as a picture, and in its last channel how
// far it lies below its surroundings (dark: a hollow, bright: a ridge). So that the relief stays
// when the mesh gets coarse with distance.
function shapeOf(h, n, step) {
  const out = new Uint8Array(4 * n * n), at = (i, j) => h[Math.min(n - 1, Math.max(0, i)) * n + Math.min(n - 1, Math.max(0, j))];
  for (let i = 0, k = 0; i < n; i++) for (let j = 0; j < n; j++, k += 4) {
    const gx = (at(i, j + 1) - at(i, j - 1)) / (2 * step), gz = -(at(i + 1, j) - at(i - 1, j)) / (2 * step), l = 1 / Math.hypot(gx, 1, gz), y = at(i, j);
    let around = 0; for (const r of [2, 5]) around += at(i + r, j) + at(i - r, j) + at(i, j + r) + at(i, j - r); // across the slope this is 0
    out[k] = 127.5 - 127.5 * gx * l; out[k + 1] = 127.5 + 127.5 * l; out[k + 2] = 127.5 - 127.5 * gz * l; out[k + 3] = Math.min(255, Math.max(0, 128 + 90 * (y - around / 8) * l / step));
  }
  return out;
}

export class Landscape {
  // get(name): a Response. options: sky (name), skyPixels, shadowPixels, lift (everything is drawn so many metres higher)
  static async load(renderer, get, options = {}) { const l = new Landscape(); await l.#load(renderer, get, options); return l; }

  async #load(renderer, get, { sky, skyPixels = 8192, shadowPixels = 4096, lift = 0 }) {
    const up = (a, of = 1, at = 0) => { if (lift) for (let i = at; i < a.length; i += of) a[i] += lift; return a; }; U.uFog.value.set(FOG[0] * Math.exp(lift / FOG[1]), FOG[1]);
    const file = async (name) => { const r = await get(name); if (!r.ok) throw new Error(`${name}: ${r.status}`); return r; }, bytes = async (name) => new Uint8Array(await (await file(name)).arrayBuffer()), floats = async (name) => new Float32Array(await (await file(name)).arrayBuffer());
    const image = async (name) => createImageBitmap(await (await file(name)).blob(), { colorSpaceConversion: "none", premultiplyAlpha: "none" });
    const info = this.info = await (await file("landscape.json")).json(); info.lift = lift; if (info.format !== FORMAT) throw new Error(`This landscape has the format ${info.format}, needed is ${FORMAT}`);
    const T = info.tiles, N = T.list.length, side = Math.round(info.size / T.size), aniso = Math.min(8, renderer.capabilities.getMaxAnisotropy()), d = {}, tex = {};
    info.nArea = Math.round(info.size / info.area.step) + 1; info.nKinds = Math.round(T.size / T.ground_step) + 1; const nT = Math.round(T.size / T.step) + 1;
    const smooth = (t, mips = true) => { t.magFilter = THREE.LinearFilter; t.minFilter = mips ? THREE.LinearMipmapLinearFilter : THREE.LinearFilter; t.generateMipmaps = mips; t.anisotropy = mips ? aniso : 1; t.needsUpdate = true; return t; };
    const picture = async (name, { colour = true, tile = false, flip = true, wide = 0 } = {}) => { // through a canvas: rows from top to bottom become bottom to top
      const im = await image(name), c = document.createElement("canvas"); c.width = wide || im.width; c.height = wide ? im.height * wide / im.width : im.height; c.getContext("2d").drawImage(im, 0, 0, c.width, c.height); im.close();
      const t = new THREE.CanvasTexture(c); if (colour) t.colorSpace = THREE.SRGBColorSpace; if (tile) t.wrapS = t.wrapT = THREE.RepeatWrapping; t.flipY = flip; return smooth(t);
    };
    const cutout = async (name, flip) => { // pictures with transparency keep the colour under it
      const im = await image(name), t = new THREE.Texture(im); if (flip) { im.close(); t.image = await createImageBitmap(await (await file(name)).blob(), { colorSpaceConversion: "none", premultiplyAlpha: "none", imageOrientation: "flipY" }); } t.flipY = false; t.colorSpace = THREE.SRGBColorSpace; return smooth(t);
    };
    const stack = async (names, colour) => { // several pictures of the same size as layers
      let w = 0, h = 0, out = null; const c = document.createElement("canvas"), x = c.getContext("2d", { willReadFrequently: true });
      for (const [i, name] of names.entries()) { const im = await image(name); if (!i) { c.width = w = im.width; c.height = h = im.height; out = new Uint8Array(4 * w * h * names.length); } x.drawImage(im, 0, 0, w, h); im.close(); out.set(x.getImageData(0, 0, w, h).data, 4 * w * h * i); }
      const t = new THREE.DataArrayTexture(out, w, h, names.length); if (colour) t.colorSpace = THREE.SRGBColorSpace; return smooth(t);
    };
    const layers = async (names, n, k) => { const out = new Uint8Array(k * n * n * names.length); await Promise.all(names.map(async (v, i) => out.set(await bytes(v), k * n * n * i))); return smooth(new THREE.DataArrayTexture(out, n, n, names.length)); };
    const grey = (a, w, h) => smooth(Object.assign(new THREE.DataTexture(a, w, h, THREE.RedFormat), { unpackAlignment: 1 })), names = surfacesOf(info), H = info.horizon;
    await Promise.all([
      floats(info.area.heights).then((a) => { d.area = up(a); tex.areaShape = smooth(new THREE.DataTexture(shapeOf(a, info.nArea, info.area.step), info.nArea, info.nArea)); }), bytes(info.area.cover).then((a) => { tex.areaCover = smooth(new THREE.DataTexture(a, info.nArea, info.nArea)); }), bytes(info.area.ground).then((a) => { tex.areaKinds = smooth(new THREE.DataTexture(a, info.nArea, info.nArea)); }), picture(info.area.photo).then((t) => { tex.area = t; }),
      (info.area.water ? bytes(info.area.water) : Promise.resolve(new Uint8Array(info.nArea ** 2))).then((a) => { d.water = a; }),
      Promise.all(T.list.map((t) => floats(t.heights).then((a) => up(a)))).then((a) => { d.tiles = a; const shapes = new Uint8Array(4 * nT * nT * N); a.forEach((v, i) => shapes.set(shapeOf(v, nT, T.step), 4 * nT * nT * i)); tex.tileShape = smooth(new THREE.DataArrayTexture(shapes, nT, nT, N)); const all = new Float32Array(nT * nT * N); a.forEach((v, i) => all.set(v, nT * nT * i)); tex.tileHeights = new THREE.DataArrayTexture(all, nT, nT, N); Object.assign(tex.tileHeights, { format: THREE.RedFormat, type: THREE.FloatType, needsUpdate: true }); }),
      layers(T.list.map((t) => t.ground), info.nKinds, 4).then((t) => { tex.tileKinds = t; }), layers(T.list.map((t) => t.cover), info.nKinds, 4).then((t) => { tex.tileCover = t; }), stack(T.list.map((t) => t.photo), true).then((t) => { tex.tilePhoto = t; }),
      stack(names.map((k) => `${k}.jpg`), true).then((t) => { t.wrapS = t.wrapT = THREE.RepeatWrapping; tex.surfaces = t; }), stack(names.map((k) => `${k}_n.jpg`), false).then((t) => { t.wrapS = t.wrapT = THREE.RepeatWrapping; tex.bumps = t; }),
      ...["wood", "plaster", "bark"].map((k) => picture(`${k}.jpg`, { tile: true }).then((t) => { tex[k] = t; })), ...["wood"].map((k) => picture(`${k}_n.jpg`, { tile: true, colour: false }).then((t) => { tex[`${k}_n`] = t; })),
      bytes(info.stones.kind).then((a) => { d.stones = a; }),
      picture(info.streets.picture, { colour: false }).then((t) => { t.wrapS = t.wrapT = THREE.ClampToEdgeWrapping; tex.streets = t; }), stack(ROOFS.map((k) => `${k}.jpg`), true).then((t) => { t.wrapS = t.wrapT = THREE.RepeatWrapping; tex.roofs = t; }), stack(ROOFS.map((k) => `${k}_n.jpg`), false).then((t) => { t.wrapS = t.wrapT = THREE.RepeatWrapping; tex.roofBumps = t; }),
      ...["leaves", "fir"].map((k) => cutout(`${k}.png`, true).then((t) => { tex[k] = t; })),
      ...Object.entries(info.models).flatMap(([k, m]) => [cutout(m.picture, false).then((t) => { tex[`m_${k}`] = t; }), file(m.file).then((r) => r.arrayBuffer()).then((b) => { d[`m_${k}`] = b; })]),
      ...Object.entries({ ...info.tables, ...info.meshes }).map(([k, t]) => floats(t.file).then((a) => { const c = t.columns.indexOf("up"); d[k] = c < 0 ? a : up(a, t.columns.length, c); })), info.course ? floats(info.course.file).then((a) => { this.course = up(a, 3, 2); }) : null,
      ...(H ? [floats(H.heights).then((a) => { d.horizon = up(a); }), bytes(H.seen).then((a) => { d.horizonSeen = a; }), picture(H.photo).then((t) => { t.wrapS = THREE.RepeatWrapping; tex.horizon = t; }), (H.water ? bytes(H.water.file).then((a) => grey(a, H.water.width, H.water.height)) : Promise.resolve(grey(new Uint8Array(4), 2, 2))).then((t) => { t.wrapS = THREE.RepeatWrapping; tex.horizonWater = t; })] : []),
    ]);
    { // water and kind of rock share a picture: a graphics card may allow only 16 for the ground
      const n = info.nArea, m = Math.round(info.size / info.stones.step), both = new Uint8Array(2 * n * n), at = Uint32Array.from({ length: n }, (_, i) => Math.min(m - 1, Math.floor(i * info.area.step / info.stones.step)));
      for (let i = 0, k = 0; i < n; i++) for (let j = 0; j < n; j++, k++) { both[2 * k] = d.water[k]; both[2 * k + 1] = d.stones[at[i] * m + at[j]]; }
      tex.areaWater = smooth(Object.assign(new THREE.DataTexture(both, n, n, THREE.RGFormat), { unpackAlignment: 1 }));
    }
    const look = new Float32Array(side * side).fill(-1); T.list.forEach((t, i) => { look[t.at[1] * side + t.at[0]] = i; }); tex.lookup = new THREE.DataTexture(look, side, side, THREE.RedFormat, THREE.FloatType); tex.lookup.needsUpdate = true;
    this.d = d; this.tex = tex; this.nT = nT; this.look = look; this.side = side;
    this.sky = new Sky(info.skies, image, Math.min(skyPixels, renderer.capabilities.maxTextureSize)); await this.sky.use(sky);
    let low = 1e9, high = -1e9; for (const h of d.area) { if (h < low) low = h; if (h > high) high = h; }
    this.view = new View(info.size, info.area.step, d.area); this.terrain = buildTerrain(info, d, tex); this.trees = buildTrees(info, d, tex, renderer); this.plants = buildPlants(info, d, tex); this.shadows = new Shadows(renderer, info.size, low, high, shadowPixels);
    this.group = new THREE.Group(); tex.styles = styleTexture(d.styles); this.houses = Object.keys(info.meshes).map((k) => buildHouses(d[k], tex, info.textures)); this.group.add(this.terrain.group, this.trees.group, this.plants.group, ...this.houses, this.sky.mesh); if (H) this.group.add((this.horizon = buildHorizon(info, d, tex)).group);
    const plain = new THREE.MeshBasicMaterial({ side: THREE.DoubleSide }), copy = (g) => { const c = new THREE.Group(); for (const m of g.children) c.add(new THREE.Mesh(m.geometry, plain)); return c; };
    for (const o of [this.trees, this.plants, ...this.houses.map((h) => ({ shade: copy(h), cast: () => [() => {}] }))]) this.shadows.cast(o); this.shadows.far.add(this.trees.discs, ...this.houses.map(copy)); this.shadows.whole(); this.#warm(renderer);
  }

  // Draws a corner of everything once. Otherwise three.js hands each thing to the graphics card
  // when it first comes into view: behind a ridge that is a hundred at once, and the picture stops.
  #warm(renderer) {
    const all = new THREE.Scene(), camera = new THREE.PerspectiveCamera(75, 1, NEAR, FAR), target = new THREE.WebGLRenderTarget(4, 4), was = [], before = renderer.getRenderTarget(); this.shadows.first(); all.add(this.group); this.view.update(camera);
    this.group.traverse((o) => { was.push([o, o.visible, o.frustumCulled, o.count, o.geometry && { ...o.geometry.drawRange }]); o.visible = true; o.frustumCulled = false; if (o.isInstancedMesh) o.count = Math.max(1, o.count); if (o.geometry) o.geometry.setDrawRange(0, 3); });
    renderer.setRenderTarget(target); for (let k = 0; k < 4; k++) { for (const q of this.terrain.pieces) q.g.setIndex(q.levels[k % q.levels.length][1]); renderer.render(all, camera); }
    renderer.readRenderTargetPixels(target, 0, 0, 1, 1, new Uint8Array(4)); renderer.setRenderTarget(before); target.dispose(); all.remove(this.group);
    for (const [o, visible, culled, count, range] of was) { o.visible = visible; o.frustumCulled = culled; if (o.isInstancedMesh) o.count = count; if (range) o.geometry.setDrawRange(range.start, range.count); }
  }

  ground(x, z) { // height under a point
    const T = this.info.tiles, S = this.info.size, e = Math.min(S - 1e-3, Math.max(0, x + S / 2)), f = Math.min(S - 1e-3, Math.max(0, S / 2 - z)), l = this.look[Math.floor(f / T.size) * this.side + Math.floor(e / T.size)], fine = l >= 0;
    const h = fine ? this.d.tiles[l] : this.d.area, n = fine ? this.nT : this.info.nArea, s = fine ? T.step : this.info.area.step, i = (fine ? f % T.size : f) / s, j = (fine ? e % T.size : e) / s, a = Math.min(n - 2, Math.floor(i)), b = Math.min(n - 2, Math.floor(j)), p = i - a, q = j - b;
    return (h[a * n + b] * (1 - q) + h[a * n + b + 1] * q) * (1 - p) + (h[(a + 1) * n + b] * (1 - q) + h[(a + 1) * n + b + 1] * q) * p;
  }
  async setSky(name) { await this.sky.use(name); this.shadows.whole(); }
  dispose() { // frees the memory of the graphics card
    const own = new Set(Object.values(this.tex)), free = (o) => { o.geometry?.dispose(); for (const m of [o.material || []].flat()) { for (const [k, u] of Object.entries(m.uniforms || {})) if (!(k in U) && u.value?.isTexture) own.add(u.value); m.dispose(); } };
    for (const g of [this.group, this.shadows.near, this.shadows.far]) g.traverse(free);
    for (const t of own) t.dispose(); for (const t of [this.shadows.a, this.shadows.b, this.shadows.spare]) { t.depthTexture.dispose(); t.dispose(); } U.uMirror.value?.dispose(); U.uClouds.value?.dispose();
  }
  setDetail(on) { U.uDetail.value = on ? 1 : 0; this.plants.group.visible = on; }

  update(camera, dt) { // before each picture
    U.uTime.value += dt; this.view.update(camera); const f = camera.getWorldDirection(new THREE.Vector3()).setY(0).normalize();
    this.pieces = this.terrain.update(this.view); this.pictures = this.trees.update(this.view); if (this.plants.group.visible) this.plants.update(this.view, f);
    // Where the camera will be: shadows are drawn ahead of it, a part in each picture.
    const p = camera.position, v = this.speed ??= new THREE.Vector3(); if (this.was && dt > 0) { const now = p.clone().sub(this.was).divideScalar(dt); if (now.length() < 150) v.lerp(now, Math.min(1, 4 * dt)); else v.set(0, 0, 0); } (this.was ??= new THREE.Vector3()).copy(p);
    this.shadows.update(camera, v, dt);
  }
}
