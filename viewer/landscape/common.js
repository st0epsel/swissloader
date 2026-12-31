// One formula for light, haze and shadow, used by everything in the landscape.
// The world: x east, y up, z south [m].
import * as THREE from "three";

export const U = {
  uTime: { value: 0 }, uDetail: { value: 1 },
  uSun: { value: new THREE.Vector3(0, 1, 0) }, uBeam: { value: new THREE.Vector3() }, // towards the sun; its light / pi
  uLight: { value: Array.from({ length: 9 }, () => new THREE.Vector3()) }, uHaze: { value: Array.from({ length: 32 }, () => new THREE.Vector3()) },
  uFog: { value: new THREE.Vector2(5.5e-5, 1300) }, // per metre at the height 0; height over which it falls to 1/e
  uNear: { value: null }, uNearM: { value: new THREE.Matrix4() }, uFar: { value: null }, uFarM: { value: new THREE.Matrix4() },
  uClouds: { value: null }, uCloudy: { value: 0 }, uMirror: { value: null }, uTurn: { value: 0 }, uWhite: { value: 3 },
  uRidge: { value: new Float32Array(32) },
};

export const NOISE = `
float hash(vec2 p) { p = fract(p * vec2(123.34, 456.21)); p += dot(p, p + 45.32); return fract(p.x * p.y); }
float noise(vec2 p) { vec2 i = floor(p), f = fract(p); f = f * f * (3.0 - 2.0 * f);
  return mix(mix(hash(i), hash(i + vec2(1, 0)), f.x), mix(hash(i + vec2(0, 1)), hash(i + vec2(1, 1)), f.x), f.y); }`;

// Meadows from afar. Waves of fixed sizes [m], each shown as long as it covers a few pixels (foot: size of a pixel on the
// ground), so nothing swims and nothing flickers. x: lighter or darker, y: drier or lusher, zw: slope of the bumps.
export const MEADOW = `
vec3 waves(vec2 p) { vec2 i = floor(p), f = fract(p), u = f * f * (3.0 - 2.0 * f), du = 6.0 * f * (1.0 - f); float a = hash(i), b = hash(i + vec2(1, 0)), c = hash(i + vec2(0, 1)), d = hash(i + vec2(1, 1));
  return vec3(a + (b - a) * u.x + (c - a) * u.y + (a - b - c + d) * u.x * u.y - 0.5, du * (vec2(b - a, c - a) + (a - b - c + d) * u.yx)); }
float pixel(vec2 p) { return sqrt(max(length(dFdx(p)) * length(dFdy(p)), 1e-8)); }
vec4 meadow(vec2 p, float foot) { vec4 m = vec4(0.0); mat2 r = mat2(0.8, 0.6, -0.6, 0.8); vec2 q = p;
  float show = smoothstep(2.5, 6.0, 4.5 / foot); if (show > 0.0) { vec3 w = waves(q / 4.5); m += show * vec4(0.55 * w.x, 0.2 * w.x, 0.16 * w.yz); }
  q = r * q; show = smoothstep(2.5, 6.0, 14.0 / foot); if (show > 0.0) { vec3 w = waves(q / 14.0); m += show * vec4(0.4 * w.x, 0.4 * w.x, 0.15 * (w.yz * r)); }
  q = r * q; show = smoothstep(2.5, 6.0, 45.0 / foot); if (show > 0.0) { vec3 w = waves(q / 45.0); m += show * vec4(0.35 * w.x, 0.8 * w.x, 0.12 * ((w.yz * r) * r)); }
  q = r * q; vec3 w = waves(q / 170.0); m += vec4(0.2 * w.x, 0.7 * w.x, 0.05 * (((w.yz * r) * r) * r)); return m; }
// Dry grass is paler and yellower, lush grass darker and bluer.
// The photo's green is a little too rich for the light it gets here.
vec3 grown(vec3 c, vec4 m) { c = mix(vec3(dot(c, vec3(0.3, 0.6, 0.1))), c, 0.84); return c * (1.0 + m.x) * mix(vec3(1.0), m.y > 0.0 ? vec3(1.24, 1.08, 0.8) : vec3(0.78, 0.88, 0.86), min(1.0, abs(m.y) * 1.2)); }
// From the side one sees the bright tips of the blades, from above the shade between them; against the sun they glow.
vec3 blades(vec3 n, vec3 v, float direct) { float flat_ = 1.0 - abs(dot(n, v)), back = pow(max(0.0, -dot(v, uSun)), 3.0); return vec3(mix(0.84, 1.16, flat_)) + direct * vec3(0.5, 0.55, 0.12) * back * flat_; }`;

export const LIGHT = `
uniform float uTime, uDetail, uCloudy, uTurn, uWhite; uniform vec3 uSun, uBeam, uLight[9], uHaze[32]; uniform vec2 uFog; uniform float uRidge[32];
uniform highp sampler2DShadow uNear, uFar; uniform mat4 uNearM, uFarM; uniform sampler2D uClouds, uMirror;
vec3 skylight(vec3 n) { float x = n.x, y = -n.z, z = n.y;
  return max(vec3(0.0), uLight[0] * 0.282095 + (uLight[1] * x + uLight[2] * y + uLight[3] * z) * 0.488603 + (uLight[4] * x * y + uLight[5] * y * z + uLight[7] * x * z) * 1.092548
    + uLight[6] * 0.315392 * (3.0 * z * z - 1.0) + uLight[8] * 0.546274 * (x * x - y * y)); }
float bearing(vec3 d) { return fract(atan(d.x, -d.z) / 6.2831853) * 32.0; }
vec3 hazeColour(vec3 d) { float a = bearing(d); int i = int(a); return mix(uHaze[i & 31], uHaze[(i + 1) & 31], fract(a)); }
vec3 haze(vec3 c, vec3 p) { vec3 v = p - cameraPosition; float s = length(v), h = v.y / uFog.y, k = abs(h) > 1e-3 ? (1.0 - exp(-h)) / h : 1.0 - 0.5 * h;
  vec3 a = exp(-uFog.x * s * exp(-cameraPosition.y / uFog.y) * k * vec3(0.72, 1.0, 1.4)); return c * a + hazeColour(v) * (1.0 - a); }
float cloud(vec3 p) { if (uCloudy < 0.01) return 1.0; vec2 q = p.xz - uSun.xz / uSun.y * (p.y - 900.0); return 1.0 - uCloudy * texture2D(uClouds, q / 2600.0 + uTime * vec2(0.0016, 0.0007)).r; }
float shadowFar(vec3 p) { vec3 q = (uFarM * vec4(p, 1.0)).xyz; vec2 e = abs(q.xy - 0.5); return max(e.x, e.y) > 0.499 ? 1.0 : texture(uFar, q); }
float sunlit(vec3 p, vec3 n) { // near by a fine shadow picture, further away a coarse one
  vec3 q = (uNearM * vec4(p + n * 0.07, 1.0)).xyz; vec2 e = abs(q.xy - 0.5); float w = smoothstep(0.42, 0.49, max(max(e.x, e.y), abs(q.z - 0.5))), s = 1.0;
  if (w < 1.0) { const float t = 0.9 / 4096.0; s = 0.25 * (texture(uNear, q + vec3(-t, -0.4 * t, 0.0)) + texture(uNear, q + vec3(0.4 * t, -t, 0.0)) + texture(uNear, q + vec3(t, 0.4 * t, 0.0)) + texture(uNear, q + vec3(-0.4 * t, t, 0.0))); }
  return w > 0.0 ? mix(s, shadowFar(p + n * 0.6), w) : s; }
vec3 lit(vec3 albedo, vec3 n, float direct) { return albedo * (skylight(n) + uBeam * max(0.0, dot(n, uSun)) * direct); }
vec3 mirror(vec3 d) { // what a surface reflects: the sky, and the mountains as a dark band
  vec2 uv = vec2(fract((atan(d.x, -d.z) - uTurn) / 6.2831853), clamp(asin(clamp(d.y, 0.0, 1.0)) / 1.5707963, 0.01, 0.99));
  vec3 s = textureLod(uMirror, uv, 1.0).rgb * uWhite; float a = bearing(d); int i = int(a); float r = mix(uRidge[i & 31], uRidge[(i + 1) & 31], fract(a));
  return mix(hazeColour(d) * 0.45 + vec3(0.02, 0.035, 0.03), mix(hazeColour(d), s, smoothstep(0.0, 0.1, d.y)), smoothstep(-0.02, 0.03, d.y - r)); }
vec3 water(vec3 p, vec3 deep, float sun) {
  vec3 v = cameraPosition - p; float s = length(v); v /= s; vec2 q = p.xz; float near = 1.0 / (1.0 + s * 0.004);
  float wide = max(length(dFdx(q)), length(dFdy(q))); vec2 w = vec2(0.0); // slopes of a few waves; those too small for a pixel are left out
  for (int i = 0; i < 5; i++) { float l = 37.0 * pow(0.47, float(i)), a = float(i) * 2.1 + 0.7, show = 1.0 - smoothstep(0.12, 0.4, wide / l); vec2 d = vec2(cos(a), sin(a));
    w += d * cos(dot(q, d) * 6.2832 / l + uTime * sqrt(61.6 / l) + 2.0 * sin(dot(q, d.yx) * 1.7 / l)) * 0.035 * show; }
  vec3 n = normalize(vec3(w.x, 1.0, w.y)), r = reflect(-v, n); r.y = abs(r.y); float f = 0.02 + 0.98 * pow(1.0 - max(dot(n, v), 0.0), 5.0) * (0.55 + 0.45 * near);
  float shine = max(dot(r, uSun), 0.0), tight = mix(60.0, 900.0, near);
  return deep * (skylight(n) + uBeam * 0.6 * sun) + mirror(r) * f + uBeam * sun * (pow(shine, tight) * tight * 0.02) * f * 12.0; }`;

// For soft edges of leaves: their share must only decide how many samples of a pixel are covered.
// Written into the image itself, the page behind it would shine through as sparkling dots.
export const SOFT = { alphaToCoverage: true, blending: THREE.CustomBlending, blendSrc: THREE.OneFactor, blendDst: THREE.ZeroFactor, blendSrcAlpha: THREE.ZeroFactor, blendDstAlpha: THREE.OneFactor };

export const END = "\n#include <tonemapping_fragment>\n#include <colorspace_fragment>\n";

export function material({ vertex, fragment, uniforms = {}, light = true, ...rest }) {
  return new THREE.ShaderMaterial({ vertexShader: `${light ? "uniform float uTime; uniform vec3 uSun;" : ""}\n${vertex}`, fragmentShader: `#include <common>\n${light ? LIGHT : ""}\n${fragment}`, uniforms: { ...(light ? U : {}), ...uniforms }, ...rest });
}

// What lies outside the area shares a thin range of depths behind everything inside it.
export const BEHIND = "float behind(float d) { return mix(0.999932, 0.999998, clamp(log(max(d, 1.0) / 100.0) / 6.4, 0.0, 1.0)); }";

// The stem of a tree on steep ground: a curve from the foot, at a right angle to the ground, up to the upright part.
// stem: way from the upright part to the foot (x, z) and height by which that right angle rises on it [m]. Below the foot the root goes on into the ground.
export const STEM = `float bowEnd(vec3 stem) { return stem.z + 1.4 * length(stem.xy); } // height where it is upright
void bow(vec3 stem, float y, out vec2 at, out vec2 along) { // at height y of a straight tree: place and direction, each towards the foot and up
  float d = length(stem.xy), h = bowEnd(stem), t = min(y / h, 1.0), k = max(t, 0.0); at = vec2(d * (1.0 - k) * (1.0 - k), 2.0 * k * (1.0 - k) * stem.z + k * k * h); along = vec2(-d * (1.0 - k), (1.0 - 2.0 * k) * stem.z + k * h);
  if (t < 0.0) at += 12.0 * t * along; along = normalize(along); }
float bare(vec3 stem, float size) { return min(0.42, 0.85 * bowEnd(stem) / size); } // share of a fir without branches there, or they would hide the curve
`;

// Copies of a shape. a: place and size, b: turn, width, tilt, share that is shown (see SHOWN).
export const COPY = `attribute vec4 a, b; attribute vec3 stem; ${STEM}
vec3 turned(vec3 v) { float c = cos(b.z), s = sin(b.z); v.yz = vec2(c * v.y - s * v.z, s * v.y + c * v.z); c = cos(b.x); s = sin(b.x); return vec3(c * v.x + s * v.z, v.y, c * v.z - s * v.x); }
vec3 placed(vec3 v) { vec3 w = turned(v * vec3(b.y, 1.0, b.y) * a.w); if (dot(stem.xy, stem.xy) < 1e-4 || w.y >= bowEnd(stem)) return a.xyz + w;
  vec2 at, along, u = normalize(stem.xy); bow(stem, w.y, at, along); float k = dot(w.xz, u); vec2 side = w.xz - k * u + u * (at.x + k * along.y); return a.xyz + vec3(side.x, at.y - k * along.x, side.y); }
vec3 aimed(vec3 n, vec3 v) { vec3 w = turned(n); float y = v.y * a.w; if (dot(stem.xy, stem.xy) < 1e-4 || y >= bowEnd(stem)) return w; // the direction of the surface there
  vec2 at, along, u = normalize(stem.xy); bow(stem, y, at, along); float k = dot(w.xz, u); vec2 side = w.xz - k * u + u * (k * along.y + w.y * along.x); return vec3(side.x, w.y * along.y - k * along.x, side.y); }`;
// From one level to the next: the one keeps the pixels that the other leaves out.
export const SHOWN = `
bool hidden(float share) { float h = fract(52.9829189 * fract(dot(gl_FragCoord.xy, vec2(0.06711056, 0.00583715)))); return share < 1.5 ? h >= share : h < share - 2.0; }
// Smaller versions of a cut-out picture lose their thin parts: this keeps their share, and
// makes the edge one pixel wide. size: of the picture in pixels.
float cutout(float alpha, vec2 uv, vec2 size) { vec2 x = dFdx(uv) * size, y = dFdy(uv) * size; float level = max(0.0, 0.5 * log2(max(dot(x, x), dot(y, y))));
  alpha *= 1.0 + 0.25 * level; return clamp((alpha - 0.45) / max(fwidth(alpha), 1e-4) + 0.5, 0.0, 1.0); }`;

export class Copies {
  constructor(parts, most) { // parts: [[geometry, material]]
    this.most = most; this.count = 0; this.group = new THREE.Group();
    this.a = new THREE.InstancedBufferAttribute(new Float32Array(4 * most), 4).setUsage(THREE.DynamicDrawUsage);
    this.b = new THREE.InstancedBufferAttribute(new Float32Array(4 * most), 4).setUsage(THREE.DynamicDrawUsage);
    this.tone = new THREE.InstancedBufferAttribute(new Float32Array(most), 1).setUsage(THREE.DynamicDrawUsage);
    this.stem = new THREE.InstancedBufferAttribute(new Float32Array(3 * most), 3).setUsage(THREE.DynamicDrawUsage);
    this.meshes = parts.map(([geo, mat]) => {
      const g = new THREE.InstancedBufferGeometry(); for (const k of Object.keys(geo.attributes)) g.setAttribute(k, geo.attributes[k]);
      g.setIndex(geo.index); g.setAttribute("a", this.a); g.setAttribute("b", this.b); g.setAttribute("tone", this.tone); g.setAttribute("stem", this.stem); g.instanceCount = 0;
      const m = new THREE.Mesh(g, mat); m.frustumCulled = false; this.group.add(m); return m;
    });
  }
  add(x, y, z, size, turn, wide, tilt, share, tone = 32639, sx = 0, sz = 0, rise = 0) {
    if (this.count >= this.most) return;
    this.tone.array[this.count] = tone; const o = 3 * this.count, s = this.stem.array; s[o] = sx; s[o + 1] = sz; s[o + 2] = rise; const k = 4 * this.count++, a = this.a.array, b = this.b.array;
    a[k] = x; a[k + 1] = y; a[k + 2] = z; a[k + 3] = size; b[k] = turn; b[k + 1] = wide; b[k + 2] = tilt; b[k + 3] = share;
  }
  done() {
    for (const t of [this.a, this.b, this.tone, this.stem]) { t.clearUpdateRanges(); t.addUpdateRange(0, t.itemSize * this.count); t.needsUpdate = true; }
    for (const m of this.meshes) { m.geometry.instanceCount = this.count; m.visible = this.count > 0; }
  }
}
