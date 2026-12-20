// Free-flight camera for the dashboard: look in any direction, fly anywhere around the Earth,
// or ride along with a satellite. The orbit-the-globe view (OrbitControls) stays the default;
// app.js switches between the two. Maths lives in flight-math.js so it can be unit tested.
//
// "Up" is always the local vertical (away from Earth's centre) at the camera, like a pilot's
// horizon: looking up means looking out to higher orbits, looking down means looking at the
// ground, and the horizon stays level as you fly around the planet.

import * as THREE from "three";
import {
  EARTH_KM, altitudeKm, chaseView, flyStep, fromFrame, localUp, norm, normalize, orbitFrame, sub,
  toFrame, turn,
} from "./flight-math.js";

const KEYS = {
  KeyW: [1, 0, 0], KeyS: [-1, 0, 0], KeyD: [0, 1, 0], KeyA: [0, -1, 0], KeyE: [0, 0, 1], KeyQ: [0, 0, -1],
};
const ORBIT_NEAR = 0.01;

export class FreeFlight {
  /**
   * @param {THREE.PerspectiveCamera} camera
   * @param {HTMLElement} dom element that receives drag and wheel input (the canvas)
   * @param {object} opts
   *   points: THREE.Points whose screen size is fixed in pixels while flying, and which
   *           `pick` searches; the first is used to keep the near plane in front of the closest point.
   *   pointPx: their size in pixels.
   */
  constructor(camera, dom, { points = [], pointPx = [] } = {}) {
    this.camera = camera;
    this.dom = dom;
    this.points = points;
    this.pointPx = pointPx;
    this.enabled = false;
    this.forward = [0, 0, -1];
    this.pos = [0, 0, 3];
    this.keys = new Set();
    this.look = [0, 0]; // pending drag, pixels
    this.wheel = 0; // pending wheel, notches (positive = forward)
    this.follow = null; // { get: () => ({pos, vel}) | null, offset, forward } in orbit-frame components
    this.onChange = () => {};
    this._saved = null;

    let drag = null;
    dom.addEventListener("pointerdown", (ev) => {
      if (!this.enabled || ev.button !== 0) return;
      drag = [ev.clientX, ev.clientY];
      dom.setPointerCapture?.(ev.pointerId);
    });
    dom.addEventListener("pointermove", (ev) => {
      if (!drag) return;
      this.look[0] += ev.clientX - drag[0];
      this.look[1] += ev.clientY - drag[1];
      drag = [ev.clientX, ev.clientY];
    });
    const endDrag = () => { drag = null; };
    dom.addEventListener("pointerup", endDrag);
    dom.addEventListener("pointercancel", endDrag);
    dom.addEventListener("wheel", (ev) => {
      if (!this.enabled) return;
      ev.preventDefault();
      this.wheel -= Math.sign(ev.deltaY) * Math.min(3, Math.abs(ev.deltaY) / 100 || 1);
    }, { passive: false });
    window.addEventListener("keydown", (ev) => {
      if (!this.enabled || ev.target.tagName === "INPUT" || ev.target.tagName === "SELECT") return;
      if (ev.code in KEYS || ev.code.startsWith("Shift")) { this.keys.add(ev.code); ev.preventDefault(); }
      if (ev.code === "Escape" && this.follow) this.stopFollowing();
    });
    window.addEventListener("keyup", (ev) => this.keys.delete(ev.code));
    window.addEventListener("blur", () => this.keys.clear());
  }

  /** Start flying from wherever the camera is now, looking where it looks now. */
  enable() {
    if (this.enabled) return;
    const c = this.camera;
    this._saved = { up: c.up.clone(), near: c.near };
    this.pos = c.position.toArray();
    this.forward = c.getWorldDirection(new THREE.Vector3()).toArray();
    this.points.forEach((p, i) => {
      p.userData.worldSize = p.material.size;
      p.material.sizeAttenuation = false;
      p.material.size = this.pointPx[i] ?? 6;
      p.material.needsUpdate = true;
    });
    this.enabled = true;
    this._apply();
    this.onChange();
  }

  /** Stop flying; the caller hands the camera back to OrbitControls. */
  disable() {
    if (!this.enabled) return;
    this.stopFollowing();
    this.enabled = false;
    this.keys.clear();
    this.look = [0, 0];
    this.wheel = 0;
    const c = this.camera;
    c.up.copy(this._saved.up);
    c.near = this._saved.near ?? ORBIT_NEAR;
    c.updateProjectionMatrix();
    this.points.forEach((p) => {
      p.material.sizeAttenuation = true;
      p.material.size = p.userData.worldSize ?? p.material.size;
      p.material.needsUpdate = true;
    });
    this.onChange();
  }

  /**
   * Ride along with a satellite: the camera keeps its place and view direction relative to the
   * satellite's direction of travel, so the view stays put as time plays. `get` returns the
   * satellite's {pos, vel} in scene units, or null when it has no valid position.
   */
  startFollowing(get, label = "") {
    const sat = get();
    if (!sat) return false;
    this.enable();
    const view = chaseView();
    this.follow = { get, label, offset: view.offset, forward: view.forward };
    this._syncFollow(sat);
    this._apply();
    this.onChange();
    return true;
  }

  stopFollowing() {
    if (!this.follow) return;
    this.follow = null;
    this.onChange();
  }

  /** Advance by dt seconds of wall-clock time. */
  update(dt) {
    if (!this.enabled) return;
    const sat = this.follow ? this.follow.get() : null;
    if (this.follow && !sat) this.stopFollowing();
    if (sat) this._syncFollow(sat);

    // Look: dragging moves the scene with the pointer, about 1 screen height = 1 field of view.
    if (this.look[0] || this.look[1]) {
      const radPerPx = THREE.MathUtils.degToRad(this.camera.fov) / Math.max(1, this.dom.clientHeight);
      this.forward = turn(this.forward, localUp(this.pos), -this.look[0] * radPerPx, this.look[1] * radPerPx);
      this.look = [0, 0];
    }

    // Move: keys at a speed set by height (or by distance to the satellite when riding along).
    const move = [0, 0, 0];
    for (const k of this.keys) if (KEYS[k]) KEYS[k].forEach((v, i) => { move[i] += v; });
    const boost = this.keys.has("ShiftLeft") || this.keys.has("ShiftRight") ? 5 : 1;
    const speed = sat ? Math.max(5 / EARTH_KM, 0.8 * norm(sub(this.pos, sat.pos))) : undefined;
    if (move.some((v) => v !== 0)) this.pos = flyStep(this.pos, this.forward, move, dt, { boost, speed });
    if (this.wheel) {
      // Each wheel notch moves about 1/8 of a second at full speed.
      this.pos = flyStep(this.pos, this.forward, [Math.sign(this.wheel), 0, 0], 0.12 * Math.abs(this.wheel), { boost, speed });
      this.wheel = 0;
    }
    if (sat) {
      const f = orbitFrame(sat.pos, sat.vel);
      this.follow.offset = toFrame(sub(this.pos, sat.pos), f);
      this.follow.forward = toFrame(this.forward, f);
    }
    this._apply();
  }

  /** Camera position and view from the satellite's current orbit frame. */
  _syncFollow(sat) {
    const f = orbitFrame(sat.pos, sat.vel);
    const off = fromFrame(this.follow.offset, f);
    this.pos = [sat.pos[0] + off[0], sat.pos[1] + off[1], sat.pos[2] + off[2]];
    this.forward = normalize(fromFrame(this.follow.forward, f));
  }

  _apply() {
    const c = this.camera;
    const up = localUp(this.pos);
    c.position.fromArray(this.pos);
    c.up.fromArray(up);
    c.lookAt(this.pos[0] + this.forward[0], this.pos[1] + this.forward[1], this.pos[2] + this.forward[2]);
    // Near plane: well in front of the closest thing (ground or a satellite), so nothing you fly
    // up to gets clipped, but no closer than needed (depth precision).
    let closest = Math.max(1e-4, norm(this.pos) - 1);
    const pts = this.points[0]?.geometry.attributes.position;
    if (pts) {
      const a = pts.array;
      for (let i = 0; i < pts.count; i++) {
        const d = Math.hypot(a[3 * i] - this.pos[0], a[3 * i + 1] - this.pos[1], a[3 * i + 2] - this.pos[2]);
        if (d > 0 && d < closest) closest = d;
      }
    }
    const near = THREE.MathUtils.clamp(0.3 * closest, 1e-4, ORBIT_NEAR);
    if (Math.abs(near - c.near) > 1e-6) { c.near = near; c.updateProjectionMatrix(); }
  }

  /** Camera altitude above a spherical Earth, km. */
  altitudeKm() { return altitudeKm(this.pos); }

  /**
   * Screen-space picking for fixed-size points: the nearest point within `radiusPx` of the
   * pointer that the Earth does not hide. Returns {object, index} or null.
   */
  pick(ev, objects, radiusPx = 10) {
    const r = this.dom.getBoundingClientRect();
    const px = ev.clientX - r.left, py = ev.clientY - r.top;
    const cam = this.camera.position;
    const v = new THREE.Vector3(), toPt = new THREE.Vector3();
    const ray = new THREE.Ray(), earth = new THREE.Sphere(new THREE.Vector3(), 1), hit = new THREE.Vector3();
    let best = null, bestD = radiusPx;
    for (const obj of objects) {
      const a = obj.geometry.attributes.position.array;
      const n = obj.geometry.drawRange.count === Infinity ? a.length / 3 : obj.geometry.drawRange.count;
      for (let i = 0; i < n; i++) {
        v.set(a[3 * i], a[3 * i + 1], a[3 * i + 2]);
        if (v.lengthSq() === 0) continue; // no valid position
        const world = v.clone();
        v.project(this.camera);
        if (v.z < -1 || v.z > 1) continue; // behind the camera or out of depth range
        const d = Math.hypot((v.x + 1) / 2 * r.width - px, (1 - v.y) / 2 * r.height - py);
        if (d >= bestD) continue;
        toPt.subVectors(world, cam);
        const dist = toPt.length();
        ray.set(cam, toPt.normalize());
        if (ray.intersectSphere(earth, hit) && hit.distanceTo(cam) < dist - 0.002) continue; // behind Earth
        best = { object: obj, index: i };
        bestD = d;
      }
    }
    return best;
  }
}
