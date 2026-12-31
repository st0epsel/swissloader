// Preview of a landscape: flies along its course and measures how fast it is drawn.
import * as THREE from "three";
import { FAR, Landscape, NEAR } from "./landscape/index.js";
import { LEVELS } from "./landscape/trees.js";
import { buildGates, courseLine } from "./gates.js";

const query = new URLSearchParams(location.search), $ = (id) => document.getElementById(id);
const renderer = new THREE.WebGLRenderer({ antialias: true, powerPreference: "high-performance" });
const SHARP = Math.min(devicePixelRatio, 2); let sharp = SHARP;
renderer.setPixelRatio(sharp);
const gl = renderer.getContext(), card = gl.getParameter((gl.getExtension("WEBGL_debug_renderer_info") || {}).UNMASKED_RENDERER_WEBGL || gl.RENDERER);
renderer.toneMapping = THREE.ACESFilmicToneMapping; renderer.toneMappingExposure = 0.95;
document.body.prepend(renderer.domElement);
const scene = new THREE.Scene(), camera = new THREE.PerspectiveCamera(75, 1, NEAR, FAR);

const state = { fly: !query.has("free"), height: +(query.get("height") || 2), speed: +(query.get("speed") || 20), at: +(query.get("at") || 0), detail: query.get("detail") !== "0", auto: query.get("auto") !== "0", keys: new Set(), yaw: 0, pitch: 0, frames: [], measure: null, result: "" };
let land, ground, curve, length = 1, course = null, gates = null; // course: with gates, else the line of the landscape is flown near the ground

async function load() {
  land = await Landscape.load(renderer, (name) => fetch(`/data/${name}`), { sky: query.get("sky"), skyPixels: +(query.get("skypixels") || 8192), shadowPixels: +(query.get("shadow") || 4096) });
  ground = (x, z) => land.ground(x, z); land.view.on = query.get("skyline") !== "0"; scene.add(land.group);
  const pts = [], c = land.course || [0, 0, 0, 100, 0, 0, 0, 100, 0]; for (let i = 0; i < c.length; i += land.course ? 3 * 6 : 3) pts.push(new THREE.Vector3(c[i], 0, -c[i + 1]));
  const found = await fetch("/course.json"); if (found.ok) { course = await found.json(); pts.splice(0, pts.length, ...courseLine(course.gates, 6)); scene.add(gates = buildGates(course)); state.speed = +(query.get("speed") || 25); }
  if (pts[0].distanceTo(pts.at(-1)) < 4) pts.pop();
  curve = new THREE.CatmullRomCurve3(pts, true); curve.arcLengthDivisions = 1000; length = curve.getLength();
  $("source").textContent = land.info.sources.join(" · "); detail(state.detail); place(0);
}
function detail(on) { state.detail = on; land.setDetail(on); }

const look = new THREE.Vector3(), eye = new THREE.Vector3(), level = { y: null };
function place(dt) {
  const k = state.keys, fast = k.has("Shift") ? 4 : 1;
  if (state.fly) {
    state.at = (state.at + state.speed * dt / length) % 1;
    curve.getPointAt(state.at, eye); curve.getPointAt((state.at + 14 / length) % 1, look);
    if (course) {
      camera.position.copy(eye); camera.up.set(0, 1, 0); camera.lookAt(look);
      const a = curve.getTangentAt(state.at), b = curve.getTangentAt((state.at + 12 / length) % 1), turn = Math.atan2(a.x * b.z - a.z * b.x, a.x * b.x + a.z * b.z) / 12;
      const e = new THREE.Euler().setFromQuaternion(camera.quaternion, "YXZ"); state.yaw = e.y; state.pitch = e.x;
      camera.rotateZ(-Math.atan(turn * state.speed ** 2 / 9.81)); return; // banked as in a level turn
    }
    // Height over the highest ground just ahead, like a pilot who looks forward.
    let low = -1e9, there = ground(look.x, look.z);
    for (let s = 0; s <= 8; s += 2) { const p = curve.getPointAt((state.at + s / length) % 1); low = Math.max(low, ground(p.x, p.z) - 0.12 * s); }
    const goal = low + state.height;
    level.y = level.y === null || !dt ? goal : Math.max(level.y + (goal - level.y) * Math.min(1, 5 * dt), ground(eye.x, eye.z) + 0.5 * state.height);
    eye.y = level.y; camera.position.copy(eye);
    const a = curve.getTangentAt(state.at), b = curve.getTangentAt((state.at + 12 / length) % 1), turn = a.x * b.z - a.z * b.x;
    camera.up.set(0, 1, 0); camera.lookAt(look.x, 0.5 * (there + state.height) + 0.5 * eye.y, look.z); camera.rotateZ(-Math.max(-0.35, Math.min(0.35, 0.6 * turn)));
    const e = new THREE.Euler().setFromQuaternion(camera.quaternion, "YXZ"); state.yaw = e.y; state.pitch = e.x;
  } else {
    camera.rotation.set(state.pitch, state.yaw, 0, "YXZ");
    const v = 8 * fast * dt, m = new THREE.Vector3((k.has("d") - k.has("a")) * v, 0, (k.has("s") - k.has("w")) * v).applyQuaternion(camera.quaternion);
    camera.position.add(m); camera.position.y += (k.has("e") - k.has("q")) * v;
    camera.position.y = Math.max(camera.position.y, ground(camera.position.x, camera.position.z) + 0.3);
  }
}

addEventListener("keydown", (e) => {
  const key = e.key.length === 1 ? e.key.toLowerCase() : e.key;
  if (!land || e.ctrlKey || e.metaKey) return;
  state.keys.add(key);
  if (e.repeat && key.length > 1 === false) return;
  if (key === " ") { state.fly = !state.fly; level.y = null; }
  else if (key === "x") detail(!state.detail);
  else if (key === "k") { const l = land.info.skies; land.setSky(l[(l.indexOf(land.sky.now) + 1) % l.length].name); }
  else if (key === "r") { state.auto = !state.auto; if (!state.auto) { sharp = SHARP; renderer.setPixelRatio(sharp); } }
  else if (key === "m") { state.fly = true; state.measure = { left: length / state.speed, list: [] }; state.result = ""; }
  else if (key === "g" && gates) gates.visible = !gates.visible;
  else if (key === "h") for (const id of ["info", "keys"]) $(id).hidden = !$(id).hidden;
  else if (key === "ArrowUp") state.height = Math.min(60, state.height * 1.25);
  else if (key === "ArrowDown") state.height = Math.max(0.6, state.height / 1.25);
  else if (key === "ArrowRight") state.speed = Math.min(60, state.speed + 2.5);
  else if (key === "ArrowLeft") state.speed = Math.max(0, state.speed - 2.5);
  else return;
  e.preventDefault();
});
addEventListener("keyup", (e) => state.keys.delete(e.key.length === 1 ? e.key.toLowerCase() : e.key));
addEventListener("blur", () => state.keys.clear());
renderer.domElement.addEventListener("pointerdown", (e) => { renderer.domElement.setPointerCapture(e.pointerId); });
renderer.domElement.addEventListener("pointermove", (e) => {
  if (!e.buttons || state.fly) return;
  state.yaw -= e.movementX * 0.003; state.pitch = Math.min(1.5, Math.max(-1.5, state.pitch - e.movementY * 0.003));
});
function resize() { renderer.setSize(innerWidth, innerHeight); camera.aspect = innerWidth / innerHeight; camera.updateProjectionMatrix(); }
addEventListener("resize", resize); resize();

// Keeps 60 pictures per second by drawing fewer pixels when the card can't follow (key R).
let judged = 0, good = 0;
function adapt(now) {
  if (now - judged < 1000 || state.frames.length < 20) return;
  const ms = middle(state.frames.slice(-30), 0.6); judged = now;
  good = ms < 17.5 ? good + 1 : 0;
  const goal = ms > 19 ? Math.max(0.5, sharp * Math.max(0.75, Math.sqrt(16.7 / ms))) : good > 5 ? Math.min(SHARP, sharp * 1.1) : sharp;
  if (Math.abs(goal - sharp) > 0.02) { sharp = goal; good = 0; renderer.setPixelRatio(sharp); state.frames.length = 0; }
}

let last = null, shown = 0;
const middle = (a, q) => [...a].sort((x, y) => x - y)[Math.floor(q * (a.length - 1))];
function frame(now) {
  const ms = last === null ? 0 : Math.max(0, now - last); // the first time stamp can lie before the start
  last = now;
  const dt = Math.min(0.1, ms / 1000);
  place(dt);
  const t0 = performance.now(); land.update(camera, dt); state.work = 0.95 * (state.work || 0) + 0.05 * (performance.now() - t0); renderer.render(scene, camera);
  if (state.auto && ms) adapt(now);
  if (ms) { state.frames.push(ms); if (state.frames.length > 240) state.frames.shift(); }
  if (state.measure && ms) {
    state.measure.list.push(ms); state.measure.left -= dt;
    if (state.measure.left <= 0) {
      const l = state.measure.list, mean = l.reduce((a, b) => a + b, 0) / l.length;
      state.result = `\nOne round, ${l.length} frames: ${(1000 / mean).toFixed(0)} per second at ${renderer.domElement.width} × ${renderer.domElement.height},\n95 % of the frames below ${middle(l, 0.95).toFixed(1)} ms, slowest ${Math.max(...l).toFixed(0)} ms`; state.measure = null;
    }
  }
  if (now - shown > 250 && state.frames.length > 5) {
    shown = now; const f = state.frames, r = renderer.info.render, mean = f.reduce((a, b) => a + b, 0) / f.length;
    $("info").textContent = `${(1000 / mean).toFixed(0)} frames per second (95 % below ${middle(f, 0.95).toFixed(1)} ms)\n${renderer.domElement.width} × ${renderer.domElement.height}, ${(r.triangles / 1e6).toFixed(1)} million triangles, ${r.calls} draw calls\nsharpness ${(100 * sharp / SHARP).toFixed(0)} %${state.auto ? " (automatic)" : ""}, ${card}\n${course ? `${course.title}: ` : ""}${(course ? camera.position.y - ground(camera.position.x, camera.position.z) : state.height).toFixed(course ? 0 : 1)} m high, ${state.speed.toFixed(0)} m/s, ${land.sky.now.title.toLowerCase()}, detail ${state.detail ? "on" : "off"}, ${state.work.toFixed(1)} ms preparation${state.measure ? "\nmeasuring …" : ""}${state.result}`;
  }
  if (!query.has("still")) requestAnimationFrame(frame);
}

load().then(() => {
  if (query.has("pos")) { state.fly = false; const [x, y, z, yaw, pitch] = query.get("pos").split(",").map(Number); camera.position.set(x, ground(x, z) + y, z); state.yaw = yaw; state.pitch = pitch; }
  // For pictures without a person: show a place and wait.
  if (query.has("still")) globalThis.piece = { count: () => `${land.pieces} pieces, ${land.pictures} tree pictures, ${(renderer.info.render.triangles / 1e6).toFixed(2)} M triangles, ${renderer.info.render.calls} calls`, state, camera, ground, land, renderer, scene, THREE, LEVELS, show: (o) => { Object.assign(state, o); level.y = null; if (land) detail(state.detail); last = null; frame(performance.now()); } };
  frame(performance.now()); document.title = "done";
}).catch((e) => { $("info").textContent = `It could not be loaded: ${e.message}`; console.error(e); document.title = "failed"; });
