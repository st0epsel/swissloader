// Houses: real shapes; plaster, wood, tiles and windows are made up.
import * as THREE from "three";
import { END, material } from "./common.js";

export function buildHouses(rows, tex) {
  const n = rows.length / 9, g = new THREE.BufferGeometry(), pos = new Float32Array(3 * n), nor = new Float32Array(3 * n), uv = new Float32Array(2 * n), kind = new Float32Array(n);
  for (let i = 0; i < n; i++) {
    const r = rows.subarray(9 * i, 9 * i + 9);
    pos.set([r[0], r[2], -r[1]], 3 * i); nor.set([r[3], r[5], -r[4]], 3 * i); uv.set([r[6], r[7]], 2 * i); kind[i] = r[8];
  }
  g.setAttribute("position", new THREE.BufferAttribute(pos, 3)); g.setAttribute("normal", new THREE.BufferAttribute(nor, 3)); g.setAttribute("uv", new THREE.BufferAttribute(uv, 2)); g.setAttribute("kind", new THREE.BufferAttribute(kind, 1));
  const mat = material({ side: THREE.DoubleSide, uniforms: { tPlaster: { value: tex.plaster }, tWood: { value: tex.wood }, tTiles: { value: tex.tiles }, nTiles: { value: tex.tiles_n }, nWood: { value: tex.wood_n } },
    vertex: "attribute float kind; flat varying float vK; varying vec2 vU; varying vec3 vP, vN; void main() { vK = kind; vU = uv; vP = position; vN = normal; gl_Position = projectionMatrix * viewMatrix * vec4(position, 1.0); }",
    fragment: `uniform sampler2D tPlaster, tWood, tTiles, nTiles, nWood; flat varying float vK; varying vec2 vU; varying vec3 vP, vN;
      void main() { float k = floor(vK + 0.001), base = (vK - k) * 100.0; vec3 c, bump = vec3(0.0), n = normalize(vN), v = normalize(cameraPosition - vP); bool glass = false; if (dot(n, v) < 0.0) n = -n;
        if (k < 0.5) { // wall: plaster below, wood above
          float edge = smoothstep(base - 0.01, base + 0.01, vU.y); vec3 plaster = texture2D(tPlaster, vU / 3.0).rgb * vec3(3.3, 3.25, 3.1) * (0.82 + 0.18 * smoothstep(0.0, 1.0, vU.y)), wood = texture2D(tWood, vU / 1.9).rgb * vec3(1.5, 1.35, 1.2);
          c = mix(plaster, wood, edge) * (1.0 - 0.35 * edge * (1.0 - smoothstep(base, base + 0.12, vU.y))); bump = (texture2D(nWood, vU / 1.9).rgb * 2.0 - 1.0) * edge; }
        else if (k < 1.5) c = texture2D(tWood, vU / 1.6).rgb * vec3(1.1, 1.0, 0.9);
        else if (k < 2.5) { // the roof's own colour from the photo; grey ones are slate, metal or concrete and flatter
          float q = floor((vK - k) * 4096.0); vec3 own = vec3(floor(q / 256.0), mod(floor(q / 16.0), 16.0), mod(q, 16.0)) / 15.0; own = q < 0.5 ? vec3(0.35, 0.16, 0.09) : max(own * own, vec3(0.012));
          float red = smoothstep(0.1, 0.35, (own.r - own.b) / max(own.r, 0.01)), s = dot(texture2D(tTiles, vU / 2.6).rgb, vec3(0.3, 0.5, 0.2)) / 0.2; c = own * mix(1.0, s, mix(0.35, 0.8, red)); bump = (texture2D(nTiles, vU / 2.6).rgb * 2.0 - 1.0) * mix(0.35, 0.9, red); }
        else if (k < 3.5) { c = vec3(0.025, 0.035, 0.045); glass = true; }
        else if (k < 4.5) c = vec3(0.68, 0.66, 0.61);
        else if (k < 5.5) c = vec3(0.11, 0.2, 0.12) * (0.75 + 0.25 * step(0.16, fract(vU.y * 14.0)));
        else c = vec3(0.32, 0.31, 0.29);
        vec3 tx = normalize(cross(vec3(0.0, 1.0, 0.001), n)), ty = cross(n, tx), m = normalize(n + (tx * bump.x + ty * bump.y) * 0.8);
        float direct = dot(n, uSun) > 0.0 ? sunlit(vP, n) * cloud(vP) : 0.0; c = lit(c, m, direct);
        if (glass) { vec3 r = reflect(-v, n); c += (r.y < 0.0 ? vec3(0.10, 0.13, 0.07) : mirror(r)) * (0.06 + 0.94 * pow(1.0 - max(dot(n, v), 0.0), 5.0)) * 1.6; }
        gl_FragColor = vec4(haze(c, vP), 1.0);${END}}` });
  const m = new THREE.Mesh(g, mat); m.renderOrder = 1; return m;
}
