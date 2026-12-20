// Pure vector maths for the free-flight camera. No three.js and no DOM, so Node can test it
// (web/tests/flight-math.test.mjs). Vectors are plain [x, y, z] arrays in scene units:
// Earth radius 1, Earth's centre at the origin, Earth-fixed axes (see toScene in app.js).

export const EARTH_KM = 6371.0;

export const add = (a, b) => [a[0] + b[0], a[1] + b[1], a[2] + b[2]];
export const sub = (a, b) => [a[0] - b[0], a[1] - b[1], a[2] - b[2]];
export const scale = (a, k) => [a[0] * k, a[1] * k, a[2] * k];
export const dot = (a, b) => a[0] * b[0] + a[1] * b[1] + a[2] * b[2];
export const cross = (a, b) => [
  a[1] * b[2] - a[2] * b[1],
  a[2] * b[0] - a[0] * b[2],
  a[0] * b[1] - a[1] * b[0],
];
export const norm = (a) => Math.hypot(a[0], a[1], a[2]);
export function normalize(a) {
  const n = norm(a);
  return n > 0 ? [a[0] / n, a[1] / n, a[2] / n] : [0, 0, 0];
}

/** Any unit vector perpendicular to the unit vector `u`. */
export function perpendicular(u) {
  const helper = Math.abs(u[1]) < 0.9 ? [0, 1, 0] : [1, 0, 0];
  return normalize(cross(helper, u));
}

/** Local vertical ("up") at a point: straight away from Earth's centre. */
export function localUp(pos) {
  const u = normalize(pos);
  return norm(u) > 0 ? u : [0, 1, 0];
}

/** Altitude above a spherical Earth, in km, of a point in scene units. */
export const altitudeKm = (pos) => (norm(pos) - 1) * EARTH_KM;

/**
 * Turn a view direction by a yaw about `up` and a pitch towards `up`, in radians.
 * Positive yaw turns right (as seen by a viewer whose head points along `up`), positive
 * pitch looks up. Pitch is clamped to +/- maxPitch from the horizon so the view never
 * flips over the vertical.
 */
export function turn(forward, up, yaw, pitch, maxPitch = (88 * Math.PI) / 180) {
  const f = normalize(forward);
  const elevation = Math.asin(Math.max(-1, Math.min(1, dot(f, up))));
  let h = sub(f, scale(up, dot(f, up)));
  h = norm(h) > 1e-9 ? normalize(h) : perpendicular(up);
  // Yaw: rotate the horizontal part about up. right = h x up, so turning right is -yaw about up.
  const right = cross(h, up);
  const hYaw = normalize(add(scale(h, Math.cos(yaw)), scale(right, Math.sin(yaw))));
  const el = Math.max(-maxPitch, Math.min(maxPitch, elevation + pitch));
  return normalize(add(scale(hYaw, Math.cos(el)), scale(up, Math.sin(el))));
}

/** Camera right vector for a view direction and up; well defined because turn() avoids |pitch| = 90 deg. */
export function rightOf(forward, up) {
  const r = cross(forward, up);
  return norm(r) > 1e-9 ? normalize(r) : perpendicular(up);
}

/**
 * Fly speed in scene units per second. It scales with height above the surface, so close to a
 * satellite you creep and far out you cover distance quickly; `minSpeed` keeps you moving
 * near the ground.
 */
export function flySpeed(pos, { perAltitude = 0.8, minSpeed = 0.004 } = {}) {
  return Math.max(minSpeed, perAltitude * Math.max(0, norm(pos) - 1));
}

/**
 * One step of free flight. `move` is [forward, right, up] in -1..1 (from keys), `dt` seconds.
 * "Up" here is the local vertical, so Q/E change altitude whichever way you are looking.
 * `speed` (scene units/s) overrides the altitude-based speed, e.g. to scale by the distance to
 * a satellite you are riding along with. The result stays between `minRadius` (just above the ground) and `maxRadius`.
 */
export function flyStep(pos, forward, move, dt, {
  boost = 1, speed = null, minRadius = 1 + 15 / EARTH_KM, maxRadius = 20, ...speedOpts
} = {}) {
  const up = localUp(pos);
  const right = rightOf(forward, up);
  let dir = add(add(scale(normalize(forward), move[0]), scale(right, move[1])), scale(up, move[2]));
  if (norm(dir) < 1e-12) return pos.slice();
  dir = normalize(dir);
  let step = (speed ?? flySpeed(pos, speedOpts)) * boost * dt;
  // Stop at the ground rather than tunnel through the Earth on a long step.
  const hit = sphereHit(pos, dir, minRadius);
  if (hit !== null && hit < step) step = hit;
  return clampRadius(add(pos, scale(dir, step)), minRadius, maxRadius);
}

/** Distance along unit `dir` from `p` to the sphere of radius r about the origin, or null if missed. */
export function sphereHit(p, dir, r) {
  const b = dot(p, dir);
  const c = dot(p, p) - r * r;
  const disc = b * b - c;
  if (disc < 0) return null;
  const s = Math.sqrt(disc);
  const t = -b - s >= 0 ? -b - s : -b + s;
  return t >= 0 ? t : null;
}

/** Pull a point back inside the shell minRadius <= |p| <= maxRadius. */
export function clampRadius(p, minRadius, maxRadius) {
  const r = norm(p);
  if (r === 0) return [0, minRadius, 0];
  const k = Math.min(maxRadius, Math.max(minRadius, r)) / r;
  return k === 1 ? p.slice() : scale(p, k);
}

/**
 * Local orbital frame of a satellite (often called LVLH or RSW): `radial` points away from
 * Earth, `along` is the horizontal part of the velocity (direction of travel), `cross`
 * completes a right-handed set (radial x along), pointing along the orbit normal.
 */
export function orbitFrame(pos, vel) {
  const radial = localUp(pos);
  let along = sub(vel, scale(radial, dot(vel, radial)));
  along = norm(along) > 1e-12 ? normalize(along) : perpendicular(radial);
  return { radial, along, cross: cross(radial, along) };
}

/** World vector -> components in an orbit frame, and back. */
export const toFrame = (v, f) => [dot(v, f.radial), dot(v, f.along), dot(v, f.cross)];
export const fromFrame = (c, f) =>
  add(add(scale(f.radial, c[0]), scale(f.along, c[1])), scale(f.cross, c[2]));

/**
 * Direction of motion of satellite `s` at frame `f` from stored positions (flat xyz per frame
 * per satellite), by a central difference where it can. Positions are Earth-fixed, so this is
 * motion over the ground (it includes Earth's rotation), not the inertial velocity.
 */
export function velocityAt(positions, nSat, nFrames, f, s) {
  const at = (k) => {
    const i = 3 * (k * nSat + s);
    return [positions[i], positions[i + 1], positions[i + 2]];
  };
  const a = Math.max(0, f - 1), b = Math.min(nFrames - 1, f + 1);
  if (a === b) return [0, 0, 0];
  return scale(sub(at(b), at(a)), 1 / (b - a));
}

/**
 * Where to put a chase camera: `back` behind the satellite and `above` it, in scene units,
 * looking forward along the direction of travel and slightly down past the satellite.
 * Returns offset and view direction in orbit-frame components, so they can be replayed
 * each frame as the satellite moves.
 */
export function chaseView(back = 300 / EARTH_KM, above = 60 / EARTH_KM) {
  const offset = [above, -back, 0];
  const lookAt = [0, back, 0]; // a point as far ahead of the satellite as the camera is behind
  return { offset, forward: normalize(sub(lookAt, offset)) };
}
