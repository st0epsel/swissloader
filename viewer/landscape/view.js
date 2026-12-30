// What the camera can see: its four sides, and the skyline of the terrain.
import * as THREE from "three";

const BINS = 256, STEPS = 56, GRID = 16, both = new THREE.Matrix4();

export class View {
  constructor(size, step, heights) {
    this.size = size; this.frustum = new THREE.Frustum(); this.sky = new Float32Array(BINS * STEPS); this.on = true;
    this.dist = Array.from({ length: STEPS }, (_, k) => 24 * (1.4 * size / 24) ** (k / (STEPS - 1)));
    const n = Math.round(size / step) + 1, m = this.m = Math.ceil(size / GRID), r = Math.round(GRID / step); // the lowest height in each cell, so that nothing is hidden by mistake
    this.low = new Float32Array(m * m).fill(1e9);
    for (let i = 0; i < n; i++) for (let j = 0; j < n; j++) { const k = Math.min(m - 1, Math.floor(i / r)) * m + Math.min(m - 1, Math.floor(j / r)); if (heights[i * n + j] < this.low[k]) this.low[k] = heights[i * n + j]; }
  }
  update(camera) {
    const p = this.at = camera.position, h = this.size / 2; camera.updateMatrixWorld();
    this.frustum.setFromProjectionMatrix(both.multiplyMatrices(camera.projectionMatrix, camera.matrixWorldInverse));
    for (let b = 0; b < BINS; b++) {
      const t = 2 * Math.PI * b / BINS, dx = Math.sin(t), dz = -Math.cos(t); let top = -9;
      for (let k = 0; k < STEPS; k++) {
        const d = this.dist[k], j = Math.floor((p.x + dx * d + h) / GRID), i = Math.floor((h - p.z - dz * d) / GRID);
        if (i >= 0 && j >= 0 && i < this.m && j < this.m) top = Math.max(top, (this.low[i * this.m + j] - p.y) / d);
        this.sky[b * STEPS + k] = top;
      }
    }
  }
  // A ball around (x, y, z), of which nothing is higher than `top`.
  sees(x, y, z, r, top) {
    const f = this.frustum.planes; for (let i = 0; i < 6; i++) { const q = f[i], n = q.normal; if (n.x * x + n.y * y + n.z * z + q.constant < -r) return false; }
    if (!this.on) return true;
    const dx = x - this.at.x, dz = z - this.at.z, d = Math.hypot(dx, dz), near = d - r; if (near < 60) return true;
    let k = 0; while (k < STEPS - 1 && this.dist[k + 1] < near) k++;
    const rise = top - this.at.y, goal = rise / (rise > 0 ? near : d + r), mid = Math.atan2(dx, -dz) / (2 * Math.PI) * BINS, half = Math.asin(Math.min(1, r / d)) / (2 * Math.PI) * BINS + 1;
    for (let b = Math.floor(mid - half); b <= Math.ceil(mid + half); b++) if (goal >= this.sky[((b % BINS) + BINS) % BINS * STEPS + k]) return true;
    return false;
  }
}
