// Unit tests for the free-flight camera maths. Run with: node --test web/tests
// (tests/test_dashboard_js.py runs them from pytest when Node is installed).
import { test } from "node:test";
import assert from "node:assert/strict";
import {
  EARTH_KM, altitudeKm, chaseView, clampRadius, cross, dot, flySpeed, flyStep, fromFrame, localUp, norm,
  orbitFrame, rightOf, toFrame, turn, velocityAt,
} from "../flight-math.js";

const close = (a, b, tol = 1e-9) => assert.ok(Math.abs(a - b) <= tol, `${a} != ${b} (tol ${tol})`);
const closeVec = (a, b, tol = 1e-9) => a.forEach((x, i) => close(x, b[i], tol));
const deg = (d) => (d * Math.PI) / 180;
const elevation = (f, up) => Math.asin(dot(f, up));

test("local up points away from Earth's centre", () => {
  closeVec(localUp([0, 2, 0]), [0, 1, 0]);
  closeVec(localUp([3, 0, 4]), [0.6, 0, 0.8]);
  close(altitudeKm([0, 1 + 550 / EARTH_KM, 0]), 550, 1e-6);
});

test("turn: pitch looks up, towards the local vertical", () => {
  const up = [0, 1, 0];
  const f = turn([1, 0, 0], up, 0, deg(30));
  close(elevation(f, up), deg(30));
  close(norm(f), 1);
});

test("turn: pitch is clamped short of straight up and down, so the view never flips", () => {
  const up = [0, 1, 0];
  let f = [1, 0, 0];
  for (let i = 0; i < 20; i++) f = turn(f, up, 0, deg(20));
  close(elevation(f, up), deg(88));
  for (let i = 0; i < 40; i++) f = turn(f, up, 0, deg(-20));
  close(elevation(f, up), deg(-88));
  // Horizontal heading survives the clamping.
  assert.ok(f[0] > 0 && Math.abs(f[2]) < 1e-9);
});

test("turn: positive yaw turns right and keeps the elevation", () => {
  const up = [0, 1, 0];
  const f0 = turn([1, 0, 0], up, 0, deg(10));
  const f = turn(f0, up, deg(90), 0);
  // Facing +x with +y up, right is +x cross +y = +z.
  closeVec(rightOf([1, 0, 0], up), [0, 0, 1]);
  assert.ok(f[2] > 0.9);
  close(elevation(f, up), deg(10));
});

test("turn works whatever the local vertical is (e.g. over the South Pole)", () => {
  const up = [0, -1, 0];
  const f = turn([1, 0, 0], up, deg(45), deg(45));
  close(elevation(f, up), deg(45));
  close(norm(f), 1);
});

test("flySpeed scales with height and has a floor near the ground", () => {
  const low = flySpeed([0, 1 + 550 / EARTH_KM, 0]);
  const high = flySpeed([0, 1 + 5500 / EARTH_KM, 0]);
  close(high / low, 10, 1e-9);
  close(flySpeed([0, 1, 0]), 0.004);
});

test("flyStep moves along the view, sideways and vertically", () => {
  const pos = [0, 2, 0];
  const speed = 0.1;
  closeVec(flyStep(pos, [1, 0, 0], [1, 0, 0], 1, { speed }), [0.1, 2, 0]);
  closeVec(flyStep(pos, [1, 0, 0], [0, 1, 0], 1, { speed }), [0, 2, 0.1]);
  closeVec(flyStep(pos, [1, 0, 0], [0, 0, 1], 1, { speed }), [0, 2.1, 0]);
  closeVec(flyStep(pos, [1, 0, 0], [0, 0, 0], 1, { speed }), pos);
  // Diagonal input is not faster than straight input.
  const d = flyStep(pos, [1, 0, 0], [1, 1, 0], 1, { speed });
  close(norm([d[0] - pos[0], d[1] - pos[1], d[2] - pos[2]]), 0.1);
});

test("flyStep cannot go underground or too far out", () => {
  const minRadius = 1 + 15 / EARTH_KM;
  const p = flyStep([0, 1.01, 0], [0, -1, 0], [1, 0, 0], 100, { speed: 1 });
  close(norm(p), minRadius, 1e-12);
  const q = flyStep([0, 19, 0], [0, 1, 0], [1, 0, 0], 100, { speed: 1 });
  close(norm(q), 20, 1e-12);
  closeVec(clampRadius([0, 0, 0], 1.5, 2), [0, 1.5, 0]);
  // A long step towards the Earth stops at the ground instead of coming out the far side.
  const r = flyStep([0, 3, 0], [0, -1, 0], [1, 0, 0], 100, { speed: 1 });
  closeVec(r, [0, minRadius, 0], 1e-12);
});

test("orbitFrame: radial out, along-track in the velocity's horizontal direction, right-handed", () => {
  // A satellite over the equator moving north and slightly outwards.
  const f = orbitFrame([1.1, 0, 0], [0.05, 1, 0]);
  closeVec(f.radial, [1, 0, 0]);
  closeVec(f.along, [0, 1, 0]);
  closeVec(f.cross, cross(f.radial, f.along));
  close(dot(f.radial, f.along), 0);
  // Round trip through frame components.
  const v = [0.3, -0.2, 0.7];
  closeVec(fromFrame(toFrame(v, f), f), v);
});

test("velocityAt differences positions per frame, centrally where it can", () => {
  // 2 satellites, 3 frames; satellite 1 moves +10 km in x per frame.
  const pos = new Float32Array([
    0, 0, 0, 7000, 0, 0,
    0, 0, 0, 7010, 0, 0,
    0, 0, 0, 7020, 0, 0,
  ]);
  closeVec(velocityAt(pos, 2, 3, 1, 1), [10, 0, 0]);
  closeVec(velocityAt(pos, 2, 3, 0, 1), [10, 0, 0]);
  closeVec(velocityAt(pos, 2, 3, 2, 1), [10, 0, 0]);
  closeVec(velocityAt(pos, 2, 1, 0, 1), [0, 0, 0]);
});

test("chaseView sits behind and above the satellite, looking ahead and down past it", () => {
  const { offset, forward } = chaseView(0.05, 0.01);
  closeVec(offset, [0.01, -0.05, 0]);
  assert.ok(forward[1] > 0.95, "mostly along the direction of travel");
  assert.ok(forward[0] < 0, "tilted down towards the satellite");
  // The satellite (at the origin of the offset) is below the centre of the view but inside a
  // 40 degree field of view.
  const toSat = [-offset[0] / norm(offset), -offset[1] / norm(offset), 0];
  const angle = Math.acos(dot(forward, toSat));
  assert.ok(angle > deg(2) && angle < deg(20), `satellite ${angle * 180 / Math.PI} deg off-centre`);
});
