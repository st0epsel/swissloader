// Two shadow pictures: a fine one around the camera, drawn again only when it has moved on,
// and a coarse one of the whole area, drawn once.
import * as THREE from "three";
import { U } from "./common.js";

const HALF = 150, bias = new THREE.Matrix4().set(0.5, 0, 0, 0.5, 0, 0.5, 0, 0.5, 0, 0, 0.5, 0.5, 0, 0, 0, 1);

export class Shadows {
  constructor(renderer, size, low, high, side = 4096) {
    this.renderer = renderer; this.size = size; this.low = low; this.high = high; this.at = null; this.drawn = 0;
    this.near = new THREE.Scene(); this.far = new THREE.Scene(); side = Math.min(side, renderer.capabilities.maxTextureSize);
    const target = () => { const t = new THREE.WebGLRenderTarget(side, side, { format: THREE.RedFormat, depthBuffer: true }), d = t.depthTexture = new THREE.DepthTexture(side, side, THREE.UnsignedIntType); d.compareFunction = THREE.LessEqualCompare; d.minFilter = d.magFilter = THREE.LinearFilter; return t; };
    this.a = target(); this.b = target(); U.uNear.value = this.a.depthTexture; U.uFar.value = this.b.depthTexture; this.cam = new THREE.OrthographicCamera(); this.side = side;
  }
  draw(scene, target, middle, half, deep, matrix) {
    const c = this.cam, r = this.renderer, s = U.uSun.value; Object.assign(c, { left: -half, right: half, top: half, bottom: -half, near: 0, far: 2 * deep });
    c.position.copy(middle).addScaledVector(s, deep); c.up.set(0, 1, 0); c.lookAt(middle); c.updateMatrixWorld(); c.updateProjectionMatrix();
    matrix.multiplyMatrices(bias, c.projectionMatrix).multiply(c.matrixWorldInverse);
    matrix.elements[14] -= 0.12 * (half > HALF ? 6 : 1) / (2 * deep); // against a surface shading itself
    const keep = r.getRenderTarget(), dark = r.getClearAlpha(); r.setRenderTarget(target); r.clear(); r.render(scene, c); r.setRenderTarget(keep); r.setClearAlpha(dark); this.drawn++;
  }
  whole() { this.draw(this.far, this.b, new THREE.Vector3(0, 0.5 * (this.low + this.high), 0), 0.72 * this.size, 0.75 * this.size + (this.high - this.low), U.uFarM.value); this.at = null; }
  // collect(x, z, half): fills the near scene with what stands there.
  update(camera, collect) {
    const f = camera.getWorldDirection(new THREE.Vector3()).setY(0).normalize(), p = camera.position.clone().addScaledVector(f, 45);
    if (this.at && Math.hypot(p.x - this.at.x, p.y - this.at.y, p.z - this.at.z) < 42) return;
    const texel = 2 * HALF / this.side; this.at = p; collect(p.x, p.z, HALF * 1.35); this.draw(this.near, this.a, new THREE.Vector3(Math.round(p.x / texel) * texel, p.y, Math.round(p.z / texel) * texel), HALF, 260, U.uNearM.value);
  }
}
