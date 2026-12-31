// Gates of a course (a map file of AircraftSim) and the line through them, as sim/race.py has it.
import * as THREE from "three";

// Heading, and tilt: by how many degrees the way through a gate climbs.
const leaning = (g) => new THREE.Euler((g.tilt || 0) * Math.PI / 180, -g.heading * Math.PI / 180, 0, "YXZ");

export function courseLine(gates, step = 1) { // closed; points in three.js axes: x east, y up, z south
  const out = [];
  gates.forEach((a, k) => {
    const b = gates[(k + 1) % gates.length], [p, q] = [a, b].map((g) => new THREE.Vector3(g.at[1], g.at[2], -g.at[0])), [d, e] = [a, b].map((g) => new THREE.Vector3(0, 0, -1).applyEuler(leaning(g)));
    const chord = q.clone().sub(p), c = chord.length(), half = (Math.acos(Math.min(1, Math.max(-1, d.dot(chord) / c))) + Math.acos(Math.min(1, Math.max(-1, e.dot(chord) / c)))) / 2, size = c / Math.cos(Math.min(half, 1.4) / 2) ** 2, n = Math.max(8, Math.ceil(size / step));
    for (let i = 0; i < n; i++) { const s = i / n, h = 2 * s ** 3 - 3 * s ** 2 + 1; out.push(new THREE.Vector3().addScaledVector(p, h).addScaledVector(d, (s ** 3 - 2 * s ** 2 + s) * size).addScaledVector(q, 1 - h).addScaledVector(e, (s ** 3 - s ** 2) * size)); }
  });
  return out;
}

export function buildGates(course) { // the frames are those of the simulator: 8 % of the smaller side
  const group = new THREE.Group(), box = new THREE.BoxGeometry(1, 1, 1), mats = ["#19a35b", "#f07818"].map((color) => new THREE.MeshBasicMaterial({ color }));
  course.gates.forEach((g, k) => {
    const [w, h] = g.size || course.gate_size, t = 0.08 * Math.min(w, h), one = new THREE.Group();
    for (const [x, y, a, b] of [[0, (h + t) / 2, w + 2 * t, t], [0, -(h + t) / 2, w + 2 * t, t], [-(w + t) / 2, 0, t, h], [(w + t) / 2, 0, t, h]]) { const m = new THREE.Mesh(box, mats[k ? 1 : 0]); m.position.set(x, y, 0); m.scale.set(a, b, t); one.add(m); }
    one.position.set(g.at[1], g.at[2], -g.at[0]); one.rotation.copy(leaning(g)); group.add(one);
  });
  const line = courseLine(course.gates, 3); line.push(line[0]);
  group.add(new THREE.Line(new THREE.BufferGeometry().setFromPoints(line), new THREE.LineBasicMaterial({ color: "#ffe14a", transparent: true, opacity: 0.6 })));
  return group;
}
