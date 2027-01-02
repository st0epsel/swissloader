// Two shadow pictures: a fine one around the camera, drawn again only when it has moved on,
// and a coarse one of the whole area, drawn once. The next fine one is made for the place where
// the camera will be, in a spare picture and a part at a time, so that no single frame waits for it.
import * as THREE from "three";
import { U } from "./common.js";

const HALF = 150, AHEAD = 2, // [m], [s]
  bias = new THREE.Matrix4().set(0.5, 0, 0, 0.5, 0, 0.5, 0, 0.5, 0, 0, 0.5, 0.5, 0, 0, 0, 1);

export class Shadows {
  constructor(renderer, size, low, high, side = 4096) {
    this.renderer = renderer; this.size = size; this.low = low; this.high = high; this.at = null; this.drawn = 0;
    this.near = new THREE.Scene(); this.far = new THREE.Scene(); side = Math.min(side, renderer.capabilities.maxTextureSize);
    const target = () => { const t = new THREE.WebGLRenderTarget(side, side, { format: THREE.RedFormat, depthBuffer: true }), d = t.depthTexture = new THREE.DepthTexture(side, side, THREE.UnsignedIntType); d.compareFunction = THREE.LessEqualCompare; d.minFilter = d.magFilter = THREE.LinearFilter; return t; };
    this.a = target(); this.b = target(); this.spare = target(); this.job = null; this.things = []; this.next = new THREE.Matrix4(); U.uNear.value = this.a.depthTexture; U.uFar.value = this.b.depthTexture; this.cam = new THREE.OrthographicCamera(); this.side = side;
  }
  aim(middle, half, deep, matrix) {
    const c = this.cam, s = U.uSun.value; Object.assign(c, { left: -half, right: half, top: half, bottom: -half, near: 0, far: 2 * deep });
    c.position.copy(middle).addScaledVector(s, deep); c.up.set(0, 1, 0); c.lookAt(middle); c.updateMatrixWorld(); c.updateProjectionMatrix();
    matrix.multiplyMatrices(bias, c.projectionMatrix).multiply(c.matrixWorldInverse);
    matrix.elements[14] -= 0.12 * (half > HALF ? 6 : 1) / (2 * deep); // against a surface shading itself
  }
  draw(scene, target, middle, half, deep, matrix) { this.aim(middle, half, deep, matrix); this.paint(scene, target, true); this.drawn++; }
  paint(scene, target, fresh) {
    const c = this.cam, r = this.renderer, auto = r.autoClear;
    const keep = r.getRenderTarget(), dark = r.getClearAlpha(); r.setRenderTarget(target); if (fresh) r.clear(); r.autoClear = false; r.render(scene, c); r.autoClear = auto; r.setRenderTarget(keep); r.setClearAlpha(dark);
  }
  whole() { this.draw(this.far, this.b, new THREE.Vector3(0, 0.5 * (this.low + this.high), 0), 0.72 * this.size, 0.75 * this.size + (this.high - this.low), U.uFarM.value); this.at = null; }
  // things: { shade: a group, cast(x, z, half): functions, each of which fills it with the next portion }
  cast(things) { this.things.push(things); this.near.add(things.shade); }
  steps(at, target, matrix) { // to make a picture for a place: each step draws one portion
    const texel = 2 * HALF / this.side, middle = new THREE.Vector3(Math.round(at.x / texel) * texel, at.y, Math.round(at.z / texel) * texel); let fresh = true;
    return this.things.flatMap((o) => o.cast(at.x, at.z, HALF * 1.35).map((fill) => () => {
      fill(); for (const q of this.things) q.shade.visible = q === o; this.aim(middle, HALF, 260, matrix); this.paint(this.near, target, fresh); fresh = false; }));
  }
  first() { for (const t of [this.spare, this.a]) this.draw(this.near, t, new THREE.Vector3(), HALF, 260, U.uNearM.value); this.at = null; } // so that both exist
  update(camera, speed, dt) {
    const f = camera.getWorldDirection(new THREE.Vector3()).setY(0).normalize(), p = camera.position.clone().addScaledVector(f, 45);
    if (!this.at || this.at.distanceTo(p) > 100) { // at the start, or after a jump: at once
      this.job = null; this.at = p; for (const step of this.steps(p, this.a, U.uNearM.value)) step(); this.drawn++; return;
    }
    if (!this.job) {
      const ahead = speed.clone().multiplyScalar(AHEAD / 2).clampLength(0, 60); ahead.y = 0; p.add(ahead); if (p.distanceTo(this.at) < 36) return;
      this.job = { at: p, steps: this.steps(p, this.spare, this.next) };
    }
    // As many portions as it takes to be ready before the camera leaves the old picture.
    const frames = 0.6 * (100 - this.at.distanceTo(camera.position.clone().addScaledVector(f, 45))) / Math.max(0.05, speed.length() * dt), portions = Math.ceil(this.job.steps.length / Math.max(1, frames));
    for (let k = 0; k < portions; k++) this.job.steps.shift()();
    if (!this.job.steps.length) { [this.a, this.spare] = [this.spare, this.a]; U.uNear.value = this.a.depthTexture; U.uNearM.value.copy(this.next); this.at = this.job.at; this.job = null; this.drawn++; }
  }
}
