// The photographed sky, and all light that comes from it.
import * as THREE from "three";
import { END, U, material } from "./common.js";

export class Sky {
  constructor(list, picture, pixels) {
    this.list = list; this.picture = picture; this.pixels = pixels; this.uniforms = { uSky: { value: null } };
    const g = new THREE.BufferGeometry(); g.setAttribute("position", new THREE.Float32BufferAttribute([-1, -1, 0, 3, -1, 0, -1, 3, 0], 3));
    this.mesh = new THREE.Mesh(g, material({ depthWrite: false, uniforms: this.uniforms,
      vertex: "varying vec3 vD; void main() { vec4 v = inverse(projectionMatrix) * vec4(position.xy, 1.0, 1.0); vD = transpose(mat3(viewMatrix)) * (v.xyz / v.w); gl_Position = vec4(position.xy, 0.9999995, 1.0); }",
      fragment: `uniform sampler2D uSky; varying vec3 vD;
        void main() { vec3 d = normalize(vD); vec2 uv = vec2(fract((atan(d.x, -d.z) - uTurn) / 6.2831853), clamp(asin(clamp(d.y, -1.0, 1.0)) / 1.5707963, 0.0005, 0.9995));
          vec3 c = mix(hazeColour(d), textureLod(uSky, uv, 0.0).rgb * uWhite, smoothstep(0.0, 0.045, d.y));
          gl_FragColor = vec4(c, 1.0);${END}}` }));
    this.mesh.frustumCulled = false; this.mesh.renderOrder = 10; // after everything that covers it
    const n = 256, a = new Uint8Array(n * n), waves = Array.from({ length: 60 }, (_, i) => { const f = 1 + Math.floor(i / 6), t = i * 2.4; return [Math.round(f * Math.cos(t)), Math.round(f * Math.sin(t)), i * 1.7, 1 / f]; });
    for (let i = 0; i < n; i++) for (let j = 0; j < n; j++) { let s = 0; for (const [p, q, o, w] of waves) s += w * Math.cos(2 * Math.PI * (p * i + q * j) / n + o); a[i * n + j] = 255 * THREE.MathUtils.smoothstep(s, 0.6, 3.4); }
    const t = U.uClouds.value = new THREE.DataTexture(a, n, n, THREE.RedFormat); t.wrapS = t.wrapT = THREE.RepeatWrapping; t.magFilter = THREE.LinearFilter; t.minFilter = THREE.LinearMipmapLinearFilter; t.generateMipmaps = true; t.needsUpdate = true;
  }
  async use(name) {
    const s = this.list.find((v) => v.name === name) || this.list[0], im = await this.picture(s.picture);
    const drawn = (w, h, mips) => { // the picture in the size that is needed
      const c = document.createElement("canvas"); c.width = w; c.height = h; c.getContext("2d").drawImage(im, 0, 0, w, h);
      const t = new THREE.CanvasTexture(c); t.colorSpace = THREE.SRGBColorSpace; t.wrapS = THREE.RepeatWrapping; t.generateMipmaps = mips; t.minFilter = mips ? THREE.LinearMipmapLinearFilter : THREE.LinearFilter; return t;
    };
    this.uniforms.uSky.value?.dispose(); U.uMirror.value?.dispose();
    const w = Math.min(this.pixels, im.width); this.uniforms.uSky.value = drawn(w, w / 4, false); U.uMirror.value = drawn(1024, 256, true);
    const [e, n, u] = s.sun; U.uSun.value.set(e, u, -n).normalize(); U.uBeam.value.fromArray(s.beam).divideScalar(Math.PI);
    s.light.forEach((v, i) => U.uLight.value[i].fromArray(v)); s.haze.forEach((v, i) => U.uHaze.value[i].fromArray(v));
    U.uTurn.value = s.turn; U.uWhite.value = s.white; U.uCloudy.value = s.shadows; this.now = s;
  }
}
