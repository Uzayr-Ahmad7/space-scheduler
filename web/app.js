// Orbital Compute Scheduler dashboard: a 3D globe and timeline for one exported run.
// Data comes from `orbsched schedule ... --export DIR` (run.json + run.bin); see
// src/orbsched/export.py for the format. ?run=<folder> picks another run folder.

import * as THREE from "three";
import { OrbitControls } from "./vendor/OrbitControls.js";
import { FreeFlight } from "./flight.js";
import { velocityAt } from "./flight-math.js";

const EARTH_KM = 6371.0;
const runDir = new URLSearchParams(location.search).get("run") || "run";

// --- Colours (dark surface) ------------------------------------------------------------

const RAMP_BLUE = ["#5a6472", "#1b64be", "#338ced", "#84b9f3", "#e3f0ff"];
const RAMP_ORANGE = ["#3b2216", "#8a3a12", "#e76624", "#f4a273", "#ffd9c2"];
const ROUTED = "#00a888";
const NO_ROUTE = "#5c6470";
const STATION = "#00a888";
const ISL = "#338ced";

function hexToRgb(hex) {
  const n = parseInt(hex.slice(1), 16);
  return [(n >> 16) / 255, ((n >> 8) & 255) / 255, (n & 255) / 255];
}
const rampRgb = (ramp) => ramp.map(hexToRgb);
function sampleRamp(ramp, x, out) {
  const t = Math.min(1, Math.max(0, x)) * (ramp.length - 1);
  const i = Math.min(ramp.length - 2, Math.floor(t));
  const f = t - i;
  for (let c = 0; c < 3; c++) out[c] = ramp[i][c] + (ramp[i + 1][c] - ramp[i][c]) * f;
  return out;
}
const blue = rampRgb(RAMP_BLUE);
const orange = rampRgb(RAMP_ORANGE);

// --- Load the run ----------------------------------------------------------------------

async function loadRun(dir) {
  const metaResp = await fetch(`${dir}/run.json`);
  if (!metaResp.ok) throw new Error(`No run found at ${dir}/run.json`);
  const meta = await metaResp.json();
  const binResp = await fetch(`${dir}/run.bin`);
  if (!binResp.ok) throw new Error(`Missing ${dir}/run.bin`);
  const buf = await binResp.arrayBuffer();
  const types = {
    int8: Int8Array, uint8: Uint8Array, int16: Int16Array, uint16: Uint16Array,
    int32: Int32Array, uint32: Uint32Array, float32: Float32Array, float64: Float64Array,
  };
  const arrays = {};
  for (const [name, a] of Object.entries(meta.arrays)) {
    const T = types[a.dtype];
    if (!T) throw new Error(`Unsupported dtype ${a.dtype} for ${name}`);
    arrays[name] = new T(buf, a.offset, a.bytes / T.BYTES_PER_ELEMENT);
  }
  return { meta, arrays };
}

const land = fetch("data/land.json").then((r) => (r.ok ? r.json() : { rings: [] })).catch(() => ({ rings: [] }));

// Optional list of runs to choose from (the published site has one; a local run doesn't).
fetch("runs.json")
  .then((r) => (r.ok ? r.json() : []))
  .then((runs) => {
    if (!Array.isArray(runs) || runs.length < 2) return;
    const pick = document.getElementById("run-pick");
    pick.innerHTML = runs.map((r) => `<option value="${r.dir}">${r.label}</option>`).join("");
    pick.value = runs.some((r) => r.dir === runDir) ? runDir : runs[0].dir;
    pick.addEventListener("change", () => { location.search = `?run=${encodeURIComponent(pick.value)}`; });
    document.getElementById("run-pick-wrap").hidden = false;
  })
  .catch(() => {});

// --- Helpers ---------------------------------------------------------------------------

// Earth-fixed km (x towards 0° lon, z north) to scene units (Earth radius 1, y up).
function toScene(x, y, z, out, o = 0) {
  out[o] = x / EARTH_KM;
  out[o + 1] = z / EARTH_KM;
  out[o + 2] = -y / EARTH_KM;
}
function latLonToScene(latDeg, lonDeg, r = 1) {
  const la = (latDeg * Math.PI) / 180, lo = (lonDeg * Math.PI) / 180;
  return [r * Math.cos(la) * Math.cos(lo), r * Math.sin(la), -r * Math.cos(la) * Math.sin(lo)];
}
const fmt = (x, d = 1) => (x == null || !Number.isFinite(x) ? "–" : x.toFixed(d));
const pad2 = (n) => String(n).padStart(2, "0");
function utcLabel(date) {
  return `${date.getUTCFullYear()}-${pad2(date.getUTCMonth() + 1)}-${pad2(date.getUTCDate())} ` +
    `${pad2(date.getUTCHours())}:${pad2(date.getUTCMinutes())} UTC`;
}
function hhmm(date) { return `${pad2(date.getUTCHours())}:${pad2(date.getUTCMinutes())}`; }

function sizeCanvas(canvas) {
  const dpr = Math.min(window.devicePixelRatio || 1, 2);
  const w = canvas.clientWidth, h = canvas.clientHeight;
  if (canvas.width !== Math.round(w * dpr) || canvas.height !== Math.round(h * dpr)) {
    canvas.width = Math.round(w * dpr);
    canvas.height = Math.round(h * dpr);
  }
  const ctx = canvas.getContext("2d");
  ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
  return { ctx, w, h };
}

// --- Main ------------------------------------------------------------------------------

async function main() {
  const loading = document.getElementById("loading");
  let run;
  try {
    run = await loadRun(runDir);
  } catch (err) {
    loading.classList.add("error");
    loading.textContent = `${err.message}\n\nExport a run with:\n` +
      "orbsched schedule --source walker --walker 53:288/24/1 --export outputs/dashboard\n" +
      "then: orbsched dashboard outputs/dashboard";
    return;
  }
  const { meta, arrays } = run;
  const nSat = meta.satellites.length;
  const nFrames = meta.frames;
  const start = new Date(meta.start_utc);
  // Rounded to the second: steps are stored as float32, so 600 x "60 s" can be 35,999.99 s.
  const frameDate = (f) => new Date(start.getTime() + Math.round(f * meta.frame_step_s) * 1000);
  const linkIndex = (f) =>
    Math.min(meta.link_snapshots - 1, Math.floor((f * meta.frame_step_s + 1e-6) / meta.link_step_s));

  // Header.
  document.getElementById("run-title").textContent =
    `${meta.title || `${nSat} satellites`} · policy: ${meta.policy} · ${utcLabel(start)} – ${utcLabel(new Date(meta.end_utc))}`;
  const card = meta.scorecard;
  const tiles = [
    ["Jobs on time", `${fmt(100 * card.on_time_frac, 1)}%`],
    ["Jobs", card.jobs.toLocaleString()],
    ["Compute delivered", `${fmt(card.compute_delivered_kwh / 1000, 1)} MWh`],
    ["Median wait", `${fmt(card.median_wait_min, 1)} min`],
    ["Finished jobs paused", `${fmt(100 * card.jobs_paused_frac, 0)}%`],
  ];
  document.getElementById("tiles").innerHTML = tiles
    .map(([k, v]) => `<div><dt>${k}</dt><dd>${v}</dd></div>`).join("");

  // --- Scene --------------------------------------------------------------------------
  const canvas = document.getElementById("globe");
  const renderer = new THREE.WebGLRenderer({ canvas, antialias: true, preserveDrawingBuffer: true });
  renderer.setPixelRatio(Math.min(window.devicePixelRatio || 1, 2));
  const scene = new THREE.Scene();
  scene.background = new THREE.Color("#0d1117");
  const camera = new THREE.PerspectiveCamera(40, 1, 0.01, 100);
  camera.position.set(...latLonToScene(25, 20, 3.6));
  const controls = new OrbitControls(camera, canvas);
  controls.enableDamping = true;
  controls.minDistance = 1.3;
  controls.maxDistance = 10;
  controls.enablePan = false;

  // Earth: day/night from the Sun direction, in the shader.
  const sunUniform = { value: new THREE.Vector3(1, 0, 0) };
  const earth = new THREE.Mesh(
    new THREE.SphereGeometry(1, 96, 64),
    new THREE.ShaderMaterial({
      uniforms: { sunDir: sunUniform },
      vertexShader: `varying vec3 vN; void main(){ vN = normalize(position);
        gl_Position = projectionMatrix * modelViewMatrix * vec4(position, 1.0); }`,
      fragmentShader: `uniform vec3 sunDir; varying vec3 vN;
        void main(){ float d = dot(normalize(vN), sunDir);
          float day = smoothstep(-0.08, 0.12, d);
          vec3 night = vec3(0.035, 0.055, 0.09);
          vec3 lit = vec3(0.09, 0.17, 0.29) * (0.65 + 0.35 * max(d, 0.0));
          gl_FragColor = vec4(mix(night, lit, day), 1.0); }`,
    }),
  );
  scene.add(earth);

  // Coastlines and a 30° graticule, drawn just above the surface.
  const graticule = [];
  for (let lat = -60; lat <= 60; lat += 30)
    for (let lon = -180; lon < 180; lon += 3) graticule.push(lat, lon, lat, lon + 3);
  for (let lon = -180; lon < 180; lon += 30)
    for (let lat = -90; lat < 90; lat += 3) graticule.push(lat, lon, lat + 3, lon);
  const segs = (pairs, r) => {
    const pos = new Float32Array((pairs.length / 2) * 3);
    for (let i = 0; i < pairs.length / 2; i++) pos.set(latLonToScene(pairs[2 * i], pairs[2 * i + 1], r), 3 * i);
    const g = new THREE.BufferGeometry();
    g.setAttribute("position", new THREE.BufferAttribute(pos, 3));
    return g;
  };
  scene.add(new THREE.LineSegments(segs(graticule, 1.001),
    new THREE.LineBasicMaterial({ color: "#2a3a52", transparent: true, opacity: 0.5 })));
  land.then(({ rings }) => {
    const pairs = [];
    for (const ring of rings)
      for (let i = 0; i + 3 < ring.length; i += 2) pairs.push(ring[i + 1], ring[i], ring[i + 3], ring[i + 2]);
    scene.add(new THREE.LineSegments(segs(pairs, 1.0015),
      new THREE.LineBasicMaterial({ color: "#6f8db5", transparent: true, opacity: 0.8 })));
  });

  // Round point sprite.
  const dot = (() => {
    const c = document.createElement("canvas");
    c.width = c.height = 64;
    const g = c.getContext("2d");
    g.beginPath(); g.arc(32, 32, 28, 0, 2 * Math.PI); g.fillStyle = "#fff"; g.fill();
    return new THREE.CanvasTexture(c);
  })();

  // Ground stations.
  const stationPos = new Float32Array(meta.stations.length * 3);
  meta.stations.forEach((s, i) => stationPos.set(latLonToScene(s.lat_deg, s.lon_deg, 1.003), 3 * i));
  const stationGeom = new THREE.BufferGeometry();
  stationGeom.setAttribute("position", new THREE.BufferAttribute(stationPos, 3));
  const stations = new THREE.Points(stationGeom, new THREE.PointsMaterial({
    color: STATION, size: 0.05, map: dot, alphaTest: 0.5, sizeAttenuation: true,
  }));
  scene.add(stations);

  // Station coverage: where a satellite at the fleet's median altitude sees the station
  // above its elevation mask. A translucent cap on the globe, with an outline.
  const coverage = new THREE.Group();
  {
    const SEG = 72;
    const fillPos = [], linePos = [];
    meta.stations.forEach((st) => {
      const lam = ((st.coverage_deg ?? 8.5) * Math.PI) / 180;
      const c = new THREE.Vector3(...latLonToScene(st.lat_deg, st.lon_deg, 1));
      // Two unit vectors perpendicular to the station's vertical.
      const a = new THREE.Vector3(0, 1, 0).cross(c);
      if (a.lengthSq() < 1e-9) a.set(1, 0, 0);
      a.normalize();
      const b = c.clone().cross(a).normalize();
      const rim = [];
      for (let i = 0; i <= SEG; i++) {
        const t = (2 * Math.PI * i) / SEG;
        const dir = a.clone().multiplyScalar(Math.cos(t)).add(b.clone().multiplyScalar(Math.sin(t)));
        rim.push(c.clone().multiplyScalar(Math.cos(lam)).add(dir.multiplyScalar(Math.sin(lam))));
      }
      const cf = c.clone().multiplyScalar(1.0008);
      for (let i = 0; i < SEG; i++) {
        const p = rim[i].clone().multiplyScalar(1.0008), q = rim[i + 1].clone().multiplyScalar(1.0008);
        fillPos.push(cf.x, cf.y, cf.z, p.x, p.y, p.z, q.x, q.y, q.z);
        const p2 = rim[i].clone().multiplyScalar(1.001), q2 = rim[i + 1].clone().multiplyScalar(1.001);
        linePos.push(p2.x, p2.y, p2.z, q2.x, q2.y, q2.z);
      }
    });
    const fg = new THREE.BufferGeometry();
    fg.setAttribute("position", new THREE.Float32BufferAttribute(fillPos, 3));
    coverage.add(new THREE.Mesh(fg, new THREE.MeshBasicMaterial({
      color: STATION, transparent: true, opacity: 0.1, depthWrite: false, side: THREE.DoubleSide,
    })));
    const lg = new THREE.BufferGeometry();
    lg.setAttribute("position", new THREE.Float32BufferAttribute(linePos, 3));
    coverage.add(new THREE.LineSegments(lg, new THREE.LineBasicMaterial({ color: STATION, transparent: true, opacity: 0.55 })));
  }
  scene.add(coverage);
  if (meta.coverage_altitude_km) {
    document.getElementById("coverage-label").textContent =
      `Station coverage (satellite at ${Math.round(meta.coverage_altitude_km)} km)`;
  }

  // Satellites.
  const satPos = new Float32Array(nSat * 3);
  const satCol = new Float32Array(nSat * 3);
  const satGeom = new THREE.BufferGeometry();
  satGeom.setAttribute("position", new THREE.BufferAttribute(satPos, 3));
  satGeom.setAttribute("color", new THREE.BufferAttribute(satCol, 3));
  const satSize = nSat > 2000 ? 0.025 : nSat > 600 ? 0.035 : 0.05;
  const sats = new THREE.Points(satGeom, new THREE.PointsMaterial({
    size: satSize, map: dot, alphaTest: 0.5, vertexColors: true, sizeAttenuation: true,
  }));
  scene.add(sats);

  // Selected-satellite ring.
  const ringTex = (() => {
    const c = document.createElement("canvas");
    c.width = c.height = 64;
    const g = c.getContext("2d");
    g.beginPath(); g.arc(32, 32, 26, 0, 2 * Math.PI); g.lineWidth = 5; g.strokeStyle = "#fff"; g.stroke();
    return new THREE.CanvasTexture(c);
  })();
  const ring = new THREE.Sprite(new THREE.SpriteMaterial({ map: ringTex, depthTest: false }));
  ring.scale.setScalar(satSize * 3);
  ring.visible = false;
  scene.add(ring);

  // Links.
  const maxIsl = Math.max(1, ...Array.from({ length: meta.link_snapshots },
    (_, i) => arrays.isl_start[i + 1] - arrays.isl_start[i]));
  const maxGnd = Math.max(1, ...Array.from({ length: meta.link_snapshots },
    (_, i) => arrays.ground_start[i + 1] - arrays.ground_start[i]));
  const makeLines = (n, color, opacity) => {
    const g = new THREE.BufferGeometry();
    g.setAttribute("position", new THREE.BufferAttribute(new Float32Array(n * 6), 3));
    g.setDrawRange(0, 0);
    const l = new THREE.LineSegments(g, new THREE.LineBasicMaterial({ color, transparent: true, opacity }));
    scene.add(l);
    return l;
  };
  // Trails: each satellite's last ~15 minutes as segments fading towards the past.
  const trailFrames = Math.max(2, Math.round(900 / meta.frame_step_s));
  const trailGeom = new THREE.BufferGeometry();
  trailGeom.setAttribute("position", new THREE.BufferAttribute(new Float32Array(nSat * trailFrames * 6), 3));
  trailGeom.setAttribute("color", new THREE.BufferAttribute(new Float32Array(nSat * trailFrames * 8), 4));
  trailGeom.setDrawRange(0, 0);
  const trails = new THREE.LineSegments(trailGeom, new THREE.LineBasicMaterial({
    vertexColors: true, transparent: true, depthWrite: false,
  }));
  scene.add(trails);
  const islLines = makeLines(maxIsl, ISL, 0.28);
  const gndLines = makeLines(maxGnd, STATION, 0.75);

  // --- State and UI -------------------------------------------------------------------
  const state = { frame: 0, playing: false, mode: "load", selected: -1, speed: 300 };
  const loadScale = (() => {
    // Scale compute colours to the 99th percentile of busy satellites, so one outlier doesn't wash them out.
    const busy = [];
    for (let i = 0; i < arrays.compute_hw.length; i += 7) if (arrays.compute_hw[i] > 0) busy.push(arrays.compute_hw[i]);
    busy.sort((a, b) => a - b);
    return busy.length ? busy[Math.floor(0.99 * (busy.length - 1))] : 1;
  })();
  const flags = meta.flags;
  const maxTemp = meta.max_temp_c ?? 45;
  const minTemp = maxTemp - 60;

  function renderLegend() {
    const el = document.getElementById("legend");
    const grad = (r) => `linear-gradient(90deg, ${r.join(",")})`;
    const eclipse = document.getElementById("dim-eclipse").checked
      ? '<div class="note">Dimmer dots are in Earth\'s shadow.</div>' : "";
    if (state.mode === "load") {
      el.innerHTML = `Compute running, kW<div class="ramp" style="background:${grad(RAMP_BLUE)}"></div>
        <div class="ends"><span>idle</span><span>${fmt((loadScale * 100) / 1000, 1)}+</span></div>${eclipse}`;
    } else if (state.mode === "battery") {
      el.innerHTML = `Battery charge, % of capacity<div class="ramp" style="background:${grad(RAMP_BLUE)}"></div>
        <div class="ends"><span>50</span><span>75</span><span>100</span></div>${eclipse}`;
    } else if (state.mode === "temp") {
      el.innerHTML = meta.has_thermal
        ? `Radiator temperature, °C<div class="ramp" style="background:${grad(RAMP_ORANGE)}"></div>
           <div class="ends"><span>${minTemp}</span><span>${maxTemp} (limit)</span></div>${eclipse}`
        : "This run has no thermal model.";
    } else {
      el.innerHTML = `<div class="swatches">
        <span><i class="sw" style="background:${ROUTED}"></i>Route to the ground</span>
        <span><i class="sw" style="background:${NO_ROUTE}"></i>No route</span></div>${eclipse}`;
    }
  }

  const tmp = [0, 0, 0];
  const routedRgb = hexToRgb(ROUTED), noRouteRgb = hexToRgb(NO_ROUTE);
  function updateFrame() {
    const f = state.frame;
    const base = f * nSat;
    const pos = arrays.position_km;
    const dim = document.getElementById("dim-eclipse").checked;
    for (let s = 0; s < nSat; s++) {
      const i = base + s;
      toScene(pos[3 * i], pos[3 * i + 1], pos[3 * i + 2], satPos, 3 * s);
      const fl = arrays.flags[i];
      let c;
      if (!(fl & flags.valid)) c = [0, 0, 0];
      else if (state.mode === "load") c = sampleRamp(blue, arrays.compute_hw[i] / loadScale, tmp);
      else if (state.mode === "battery") c = sampleRamp(blue, (arrays.soc[i] / 200 - 0.5) / 0.5, tmp);
      else if (state.mode === "temp" && arrays.temp_c) c = sampleRamp(orange, (arrays.temp_c[i] - minTemp) / (maxTemp - minTemp), tmp);
      else c = fl & flags.routed ? routedRgb : noRouteRgb;
      const k = dim && !(fl & flags.sunlit) ? 0.5 : 1;
      satCol[3 * s] = c[0] * k; satCol[3 * s + 1] = c[1] * k; satCol[3 * s + 2] = c[2] * k;
    }
    satGeom.attributes.position.needsUpdate = true;
    satGeom.attributes.color.needsUpdate = true;
    satGeom.computeBoundingSphere();
    updateTrails(f);
    const sd = arrays.sun_dir;
    sunUniform.value.set(sd[3 * f], sd[3 * f + 2], -sd[3 * f + 1]);

    // Links from the nearest snapshot at or before this frame, drawn at current positions.
    const li = linkIndex(f);
    const fill = (lines, edges, a, b, show, ends) => {
      const arr = lines.geometry.attributes.position.array;
      let n = 0;
      if (show) for (let e = a; e < b; e++) { ends(edges[2 * e], edges[2 * e + 1], arr, 6 * n); n++; }
      lines.geometry.setDrawRange(0, 2 * n);
      lines.geometry.attributes.position.needsUpdate = true;
    };
    fill(islLines, arrays.isl_edges, arrays.isl_start[li], arrays.isl_start[li + 1],
      document.getElementById("show-isl").checked, (u, v, arr, o) => {
        arr.set(satPos.subarray(3 * u, 3 * u + 3), o);
        arr.set(satPos.subarray(3 * v, 3 * v + 3), o + 3);
      });
    fill(gndLines, arrays.ground_edges, arrays.ground_start[li], arrays.ground_start[li + 1],
      document.getElementById("show-ground").checked, (st, s, arr, o) => {
        arr.set(stationPos.subarray(3 * st, 3 * st + 3), o);
        arr.set(satPos.subarray(3 * s, 3 * s + 3), o + 3);
      });

    if (state.selected >= 0) {
      const s = state.selected;
      ring.position.set(satPos[3 * s], satPos[3 * s + 1], satPos[3 * s + 2]);
      ring.visible = !!(arrays.flags[base + s] & flags.valid);
    }
    document.getElementById("clock").textContent = utcLabel(frameDate(f));
    document.getElementById("scrub").value = String(f);
    drawCharts();
    updateSatPanel();
  }

  const pA = [0, 0, 0], pB = [0, 0, 0];
  function updateTrails(f) {
    if (!document.getElementById("show-trails").checked) { trailGeom.setDrawRange(0, 0); return; }
    const pos = arrays.position_km, fl = arrays.flags;
    const tp = trailGeom.attributes.position.array, tc = trailGeom.attributes.color.array;
    let n = 0;
    for (let s = 0; s < nSat; s++) {
      const r = satCol[3 * s], g = satCol[3 * s + 1], b = satCol[3 * s + 2];
      for (let k = 0; k < trailFrames && f - k - 1 >= 0; k++) {
        const i1 = (f - k) * nSat + s, i0 = (f - k - 1) * nSat + s;
        if (!(fl[i1] & flags.valid) || !(fl[i0] & flags.valid)) break;
        toScene(pos[3 * i1], pos[3 * i1 + 1], pos[3 * i1 + 2], pA);
        toScene(pos[3 * i0], pos[3 * i0 + 1], pos[3 * i0 + 2], pB);
        tp.set(pA, 6 * n); tp.set(pB, 6 * n + 3);
        // Fade linearly from 60% at the satellite to nothing 15 minutes back.
        const a1 = 0.6 * (1 - k / trailFrames), a0 = 0.6 * (1 - (k + 1) / trailFrames);
        tc.set([r, g, b, a1, r, g, b, a0], 8 * n);
        n++;
      }
    }
    trailGeom.setDrawRange(0, 2 * n);
    trailGeom.attributes.position.needsUpdate = true;
    trailGeom.attributes.color.needsUpdate = true;
    trailGeom.computeBoundingSphere();
  }

  // --- Timeline charts ----------------------------------------------------------------
  const tl = meta.timeline;
  const tlTimes = tl.time_s;
  const series = {
    compute: { canvas: document.getElementById("chart-compute"), values: tl.compute_kw.map((v) => v / 1000),
               color: getComputedStyle(document.documentElement).getPropertyValue("--series-1").trim(), unit: "MW", digits: 2 },
    waiting: { canvas: document.getElementById("chart-waiting"), values: tl.waiting,
               color: getComputedStyle(document.documentElement).getPropertyValue("--series-2").trim(), unit: "jobs", digits: 0 },
  };
  const totalS = (nFrames - 1) * meta.frame_step_s || 1;
  const PAD = { l: 44, r: 8, t: 6, b: 18 };

  function niceMax(v) {
    if (!(v > 0)) return 1;
    const p = 10 ** Math.floor(Math.log10(v));
    for (const m of [1, 2, 2.5, 5, 10]) if (m * p >= v) return m * p;
    return 10 * p;
  }
  function drawSeries(sr, cursorS, hoverS) {
    const { ctx, w, h } = sizeCanvas(sr.canvas);
    ctx.clearRect(0, 0, w, h);
    // Whole-number series (job counts) get a top of at least 2, so the midline is a whole number.
    const vmax = niceMax(Math.max(sr.digits ? 0 : 2, ...sr.values.filter(Number.isFinite)));
    const x = (s) => PAD.l + (s / totalS) * (w - PAD.l - PAD.r);
    const y = (v) => h - PAD.b - (v / vmax) * (h - PAD.t - PAD.b);
    ctx.font = "11px system-ui, sans-serif";
    ctx.fillStyle = "#9c9c9c";
    ctx.strokeStyle = "#30363d";
    ctx.lineWidth = 1;
    for (const v of [0, vmax / 2, vmax]) {
      ctx.beginPath(); ctx.moveTo(PAD.l, y(v) + 0.5); ctx.lineTo(w - PAD.r, y(v) + 0.5); ctx.stroke();
      ctx.textAlign = "right"; ctx.textBaseline = "middle";
      ctx.fillText(sr.digits ? v.toFixed(v < 10 ? 1 : 0) : Math.round(v).toLocaleString(), PAD.l - 6, y(v));
    }
    ctx.textAlign = "center"; ctx.textBaseline = "top";
    const hours = totalS / 3600;
    const tickH = hours > 12 ? 6 : hours > 4 ? 2 : 1;
    for (let hh = 0; hh <= hours + 1e-9; hh += tickH) {
      ctx.fillText(hhmm(new Date(start.getTime() + hh * 3600e3)), x(hh * 3600), h - PAD.b + 4);
    }
    ctx.strokeStyle = sr.color; ctx.lineWidth = 2; ctx.lineJoin = "round";
    ctx.beginPath();
    sr.values.forEach((v, i) => { const px = x(tlTimes[i]), py = y(v ?? 0); i ? ctx.lineTo(px, py) : ctx.moveTo(px, py); });
    ctx.stroke();
    // Playback cursor.
    ctx.strokeStyle = "#efefef"; ctx.lineWidth = 1;
    ctx.beginPath(); ctx.moveTo(x(cursorS) + 0.5, PAD.t); ctx.lineTo(x(cursorS) + 0.5, h - PAD.b); ctx.stroke();
    if (hoverS != null) {
      ctx.strokeStyle = "#9c9c9c"; ctx.setLineDash([3, 3]);
      ctx.beginPath(); ctx.moveTo(x(hoverS) + 0.5, PAD.t); ctx.lineTo(x(hoverS) + 0.5, h - PAD.b); ctx.stroke();
      ctx.setLineDash([]);
      const i = nearestIndex(hoverS);
      ctx.fillStyle = sr.color; ctx.strokeStyle = "#161b22"; ctx.lineWidth = 2;
      ctx.beginPath(); ctx.arc(x(tlTimes[i]), y(sr.values[i] ?? 0), 4, 0, 2 * Math.PI); ctx.fill(); ctx.stroke();
    }
  }
  function nearestIndex(s) {
    const step = tlTimes.length > 1 ? tlTimes[1] - tlTimes[0] : 1;
    return Math.max(0, Math.min(tlTimes.length - 1, Math.round(s / step)));
  }
  let hoverS = null;
  function drawCharts() {
    const cursorS = state.frame * meta.frame_step_s;
    for (const sr of Object.values(series)) drawSeries(sr, cursorS, hoverS);
  }
  const chartTip = document.getElementById("chart-tip");
  for (const sr of Object.values(series)) {
    const sToX = (ev) => {
      const r = sr.canvas.getBoundingClientRect();
      const frac = (ev.clientX - r.left - PAD.l) / (r.width - PAD.l - PAD.r);
      return Math.min(totalS, Math.max(0, frac * totalS));
    };
    sr.canvas.addEventListener("pointermove", (ev) => {
      hoverS = sToX(ev);
      const i = nearestIndex(hoverS);
      const d = new Date(start.getTime() + tlTimes[i] * 1000);
      chartTip.innerHTML = `${hhmm(d)} UTC · compute <b>${fmt(series.compute.values[i], 2)} MW</b> · waiting <b>${(series.waiting.values[i] ?? 0).toLocaleString()}</b>`;
      const box = sr.canvas.parentElement.parentElement.getBoundingClientRect();
      chartTip.hidden = false;
      chartTip.style.left = `${Math.min(ev.clientX - box.left + 12, box.width - chartTip.offsetWidth)}px`;
      chartTip.style.top = `${ev.clientY - box.top - 34}px`;
      drawCharts();
    });
    sr.canvas.addEventListener("pointerleave", () => { hoverS = null; chartTip.hidden = true; drawCharts(); });
    sr.canvas.addEventListener("click", (ev) => { seek(Math.round(sToX(ev) / meta.frame_step_s)); });
  }

  // Hourly table view.
  (() => {
    const step = tlTimes.length > 1 ? tlTimes[1] - tlTimes[0] : 60;
    const per = Math.max(1, Math.round(3600 / step));
    const rows = [];
    for (let i = 0; i < tlTimes.length; i += per) {
      const d = new Date(start.getTime() + tlTimes[i] * 1000);
      rows.push(`<tr><td>${utcLabel(d).slice(5)}</td><td>${fmt(tl.compute_kw[i] / 1000, 2)}</td>
        <td>${tl.waiting[i]}</td><td>${tl.running[i]}</td><td>${tl.paused[i]}</td>
        <td>${tl.done[i]}</td><td>${tl.dropped[i]}</td></tr>`);
    }
    document.getElementById("table-wrap").innerHTML = `<table><thead><tr><th>Time</th>
      <th>Compute, MW</th><th>Waiting</th><th>Running</th><th>Paused</th><th>Done</th><th>Dropped</th>
      </tr></thead><tbody>${rows.join("")}</tbody></table>`;
  })();

  // --- Satellite panel ----------------------------------------------------------------
  const jobsBySat = new Map();
  for (let j = 0; j < arrays.job_satellite.length; j++) {
    const s = arrays.job_satellite[j];
    if (!jobsBySat.has(s)) jobsBySat.set(s, []);
    jobsBySat.get(s).push(j);
  }
  const doneCode = meta.status_names.indexOf("done");

  function satSeries(s, arr, scale = 1, offset = 0) {
    const out = new Float32Array(nFrames);
    for (let f = 0; f < nFrames; f++) out[f] = arr[f * nSat + s] * scale + offset;
    return out;
  }
  let sparkCache = null;
  function drawSpark(canvas, values, color, cursor, lo, hi, limit) {
    const { ctx, w, h } = sizeCanvas(canvas);
    ctx.clearRect(0, 0, w, h);
    const x = (f) => 30 + (f / Math.max(1, nFrames - 1)) * (w - 34);
    const y = (v) => h - 4 - ((v - lo) / (hi - lo || 1)) * (h - 10);
    ctx.font = "10px system-ui, sans-serif"; ctx.fillStyle = "#9c9c9c";
    ctx.textAlign = "right"; ctx.textBaseline = "middle";
    ctx.fillText(String(Math.round(hi)), 26, y(hi)); ctx.fillText(String(Math.round(lo)), 26, y(lo));
    if (limit != null) {
      ctx.strokeStyle = "#eb6263"; ctx.setLineDash([3, 3]); ctx.lineWidth = 1;
      ctx.beginPath(); ctx.moveTo(30, y(limit) + 0.5); ctx.lineTo(w - 4, y(limit) + 0.5); ctx.stroke();
      ctx.setLineDash([]);
    }
    ctx.strokeStyle = color; ctx.lineWidth = 1.5; ctx.beginPath();
    for (let f = 0; f < nFrames; f++) { const px = x(f), py = y(values[f]); f ? ctx.lineTo(px, py) : ctx.moveTo(px, py); }
    ctx.stroke();
    ctx.strokeStyle = "#efefef"; ctx.lineWidth = 1;
    ctx.beginPath(); ctx.moveTo(x(cursor) + 0.5, 2); ctx.lineTo(x(cursor) + 0.5, h - 2); ctx.stroke();
  }

  function updateSatPanel() {
    const s = state.selected;
    document.getElementById("sat-hint").hidden = s >= 0;
    document.getElementById("sat-body").hidden = s < 0;
    if (s < 0) return;
    const f = state.frame, i = f * nSat + s;
    const p = arrays.position_km;
    const X = p[3 * i], Y = p[3 * i + 1], Z = p[3 * i + 2];
    const r = Math.hypot(X, Y, Z);
    const lat = (Math.asin(Z / r) * 180) / Math.PI, lon = (Math.atan2(Y, X) * 180) / Math.PI;
    const fl = arrays.flags[i];
    const now = f * meta.frame_step_s;
    const js = jobsBySat.get(s) || [];
    let running = 0, onTime = 0;
    for (const j of js) {
      if (arrays.job_start_s[j] <= now && !(arrays.job_finish_s[j] <= now)) running++;
      if (arrays.job_status[j] === doneCode) onTime++;
    }
    document.getElementById("sat-name").textContent = meta.satellites[s];
    const facts = [
      ["Position", `${fmt(Math.abs(lat), 1)}°${lat >= 0 ? "N" : "S"} ${fmt(Math.abs(lon), 1)}°${lon >= 0 ? "E" : "W"}`],
      ["Altitude", `${fmt(r - EARTH_KM, 0)} km (spherical)`],
      ["Sunlight", fl & flags.sunlit ? "in sunlight" : "in eclipse"],
      ["Ground route", fl & flags.routed ? "yes" : "no"],
      ["Compute", `${fmt((arrays.compute_hw[i] * 100) / 1000, 1)} kW`],
      ["Battery", `${fmt(arrays.soc[i] / 2, 1)}%`],
    ];
    if (arrays.temp_c) facts.push(["Radiator", `${arrays.temp_c[i]} °C`]);
    facts.push(["Jobs running", String(running)], ["Jobs placed (day)", `${js.length} (${onTime} on time)`]);
    document.getElementById("sat-facts").innerHTML = facts.map(([k, v]) => `<dt>${k}</dt><dd>${v}</dd>`).join("");

    if (!sparkCache || sparkCache.s !== s) {
      sparkCache = {
        s,
        compute: satSeries(s, arrays.compute_hw, 0.1),
        battery: satSeries(s, arrays.soc, 0.5),
        temp: arrays.temp_c ? satSeries(s, arrays.temp_c) : null,
      };
    }
    const c = sparkCache;
    const cmax = Math.max(1, ...c.compute);
    drawSpark(document.getElementById("spark-compute"), c.compute, RAMP_BLUE[3], f, 0, Math.ceil(cmax));
    drawSpark(document.getElementById("spark-battery"), c.battery, RAMP_BLUE[3], f, 0, 100, 70);
    document.getElementById("spark-temp-wrap").hidden = !c.temp;
    if (c.temp) {
      const tmin = Math.floor(Math.min(...c.temp) / 5) * 5;
      drawSpark(document.getElementById("spark-temp"), c.temp, RAMP_ORANGE[2], f, tmin, Math.max(maxTemp, ...c.temp), maxTemp);
    }
  }

  // --- Interaction --------------------------------------------------------------------
  const raycaster = new THREE.Raycaster();
  raycaster.params.Points.threshold = satSize * 0.6;
  const mouse = new THREE.Vector2();
  function pick(ev, objects) {
    if (flight.enabled) return flight.pick(ev, objects);
    const r = canvas.getBoundingClientRect();
    mouse.set(((ev.clientX - r.left) / r.width) * 2 - 1, -((ev.clientY - r.top) / r.height) * 2 + 1);
    raycaster.setFromCamera(mouse, camera);
    const hits = raycaster.intersectObjects(objects, false);
    // Ignore points hidden behind the Earth.
    const earthHit = raycaster.ray.intersectSphere(new THREE.Sphere(new THREE.Vector3(), 1), new THREE.Vector3());
    const earthDist = earthHit ? earthHit.distanceTo(raycaster.ray.origin) : Infinity;
    return hits.find((h) => h.distance <= earthDist + 0.01) || null;
  }
  let downAt = null;
  canvas.addEventListener("pointerdown", (ev) => { downAt = [ev.clientX, ev.clientY]; });
  canvas.addEventListener("pointerup", (ev) => {
    if (!downAt || Math.hypot(ev.clientX - downAt[0], ev.clientY - downAt[1]) > 4) return;
    const hit = pick(ev, [sats]);
    state.selected = hit ? hit.index : -1;
    ring.visible = state.selected >= 0;
    sparkCache = null;
    updateFrame();
  });
  const globeTip = document.getElementById("globe-tip");
  canvas.addEventListener("pointermove", (ev) => {
    const hit = pick(ev, [sats, stations]);
    if (!hit) { globeTip.hidden = true; canvas.style.cursor = "grab"; return; }
    const label = hit.object === sats
      ? `${meta.satellites[hit.index]} · ${fmt((arrays.compute_hw[state.frame * nSat + hit.index] * 100) / 1000, 1)} kW` +
        ` · ${fmt(Math.hypot(satPos[3 * hit.index], satPos[3 * hit.index + 1], satPos[3 * hit.index + 2]) * EARTH_KM - EARTH_KM, 0)} km up`
      : `${meta.stations[hit.index].name} (ground station)`;
    const r = canvas.getBoundingClientRect();
    globeTip.textContent = label;
    globeTip.hidden = false;
    globeTip.style.left = `${ev.clientX - r.left + 14}px`;
    globeTip.style.top = `${ev.clientY - r.top + 10}px`;
    canvas.style.cursor = "pointer";
  });
  canvas.addEventListener("pointerleave", () => { globeTip.hidden = true; });

  // --- Camera: orbit the globe, or free flight ----------------------------------------
  const flight = new FreeFlight(camera, canvas, { points: [sats, stations], pointPx: [7, 8] });
  const viewButtons = document.querySelectorAll("#view-mode button");
  const rideBtn = document.getElementById("ride-along");
  const flightHud = document.getElementById("flight-hud");
  const flightAlt = document.getElementById("flight-alt");
  function satState(s) {
    const i = state.frame * nSat + s;
    if (!(arrays.flags[i] & flags.valid)) return null;
    const v = velocityAt(arrays.position_km, nSat, nFrames, state.frame, s);
    const vel = [0, 0, 0];
    toScene(v[0], v[1], v[2], vel);
    return { pos: [satPos[3 * s], satPos[3 * s + 1], satPos[3 * s + 2]], vel };
  }
  let orbitFrom = null; // where the orbit view was when free flight started
  function setView(mode) {
    if (mode === "free" && !flight.enabled) {
      orbitFrom = camera.position.clone();
      flight.enable();
    } else if (mode !== "free" && flight.enabled) {
      // Back to orbiting the globe from where it was left, or failing that from the same side of the Earth.
      const fallback = camera.position.clone();
      flight.disable();
      const p = orbitFrom ?? fallback;
      camera.position.copy(p).setLength(THREE.MathUtils.clamp(p.length(), controls.minDistance, controls.maxDistance));
      controls.target.set(0, 0, 0);
      controls.update();
    }
  }
  function sizeRing() {
    // While flying the ring keeps a fixed size on screen, like the satellites.
    ring.material.sizeAttenuation = !flight.enabled;
    ring.material.needsUpdate = true;
    if (!flight.enabled) ring.scale.setScalar(satSize * 3);
    else ring.scale.setScalar((22 / Math.max(1, canvas.clientHeight)) * 2 * Math.tan(THREE.MathUtils.degToRad(camera.fov / 2)));
  }
  flight.onChange = () => {
    const free = flight.enabled;
    viewButtons.forEach((b) => b.setAttribute("aria-checked", String((b.dataset.view === "free") === free)));
    controls.enabled = !free;
    flightHud.hidden = !free;
    rideBtn.textContent = flight.follow ? `Stop riding with ${flight.follow.label}` : "Ride along with selected satellite";
    sizeRing();
  };
  viewButtons.forEach((b) => b.addEventListener("click", () => setView(b.dataset.view)));
  rideBtn.addEventListener("click", () => {
    if (flight.follow) { flight.stopFollowing(); return; }
    const s = state.selected;
    if (s < 0) return;
    if (!flight.enabled) setView("free");
    flight.startFollowing(() => satState(s), meta.satellites[s]);
  });
  let hudText = "";
  function updateFlightHud() {
    rideBtn.disabled = !flight.follow && state.selected < 0;
    if (!flight.enabled) return;
    const t = `Camera ${fmt(flight.altitudeKm(), 0)} km above the ground`;
    if (t !== hudText) { flightAlt.textContent = t; hudText = t; }
  }

  const scrub = document.getElementById("scrub");
  scrub.max = String(nFrames - 1);
  function seek(f) {
    state.frame = Math.max(0, Math.min(nFrames - 1, f));
    accum = 0;
    updateFrame();
  }
  scrub.addEventListener("input", () => seek(Number(scrub.value)));
  const playBtn = document.getElementById("play");
  function setPlaying(p) {
    state.playing = p;
    playBtn.textContent = p ? "❚❚" : "▶";
    playBtn.setAttribute("aria-label", p ? "Pause" : "Play");
  }
  playBtn.addEventListener("click", () => {
    if (!state.playing && state.frame >= nFrames - 1) seek(0);
    setPlaying(!state.playing);
  });
  document.getElementById("speed").addEventListener("change", (e) => { state.speed = Number(e.target.value); });
  document.querySelectorAll("#colour-by button").forEach((b) => b.addEventListener("click", () => {
    document.querySelectorAll("#colour-by button").forEach((o) => o.setAttribute("aria-checked", String(o === b)));
    state.mode = b.dataset.mode;
    renderLegend();
    updateFrame();
  }));
  document.getElementById("show-coverage").addEventListener("change", (e) => { coverage.visible = e.target.checked; });
  for (const id of ["show-isl", "show-ground", "show-trails", "dim-eclipse"])
    document.getElementById(id).addEventListener("change", () => { renderLegend(); updateFrame(); });
  window.addEventListener("keydown", (e) => {
    if (e.target.tagName === "INPUT" || e.target.tagName === "SELECT") return;
    if (e.code === "Space") { e.preventDefault(); playBtn.click(); }
    if (e.code === "ArrowRight") seek(state.frame + 1);
    if (e.code === "ArrowLeft") seek(state.frame - 1);
  });

  function resize() {
    const w = canvas.clientWidth, h = canvas.clientHeight;
    renderer.setSize(w, h, false);
    camera.aspect = w / Math.max(1, h);
    camera.updateProjectionMatrix();
    drawCharts();
    if (state.selected >= 0) { sparkCache = null; updateSatPanel(); }
    sizeRing();
  }
  window.addEventListener("resize", resize);

  // Expose a small hook for scripted checks (screenshots, tests).
  window.dashboard = {
    meta, seek, select: (s) => { state.selected = s; sparkCache = null; updateFrame(); },
    setMode: (m) => document.querySelector(`#colour-by button[data-mode="${m}"]`).click(),
    render: () => { if (flight.enabled) flight.update(0); else controls.update(); renderer.render(scene, camera); },
    lookAt: (lat, lon, dist = 3.6) => { setView("orbit"); camera.position.set(...latLonToScene(lat, lon, dist)); controls.update(); },
    setView,
    flight,
    rideAlong: (s) => { setView("free"); return flight.startFollowing(() => satState(s), meta.satellites[s]); },
  };

  let accum = 0, last = performance.now();
  function loop(t) {
    const dt = Math.min(0.25, (t - last) / 1000);
    last = t;
    if (state.playing) {
      accum += (dt * state.speed) / meta.frame_step_s;
      if (accum >= 1) {
        const steps = Math.floor(accum);
        accum -= steps;
        if (state.frame + steps >= nFrames - 1) { state.frame = nFrames - 1; setPlaying(false); }
        else state.frame += steps;
        updateFrame();
      }
    }
    if (flight.enabled) flight.update(dt);
    else controls.update();
    updateFlightHud();
    renderer.render(scene, camera);
    requestAnimationFrame(loop);
  }

  renderLegend();
  resize();
  updateFrame();
  loading.remove();
  requestAnimationFrame(loop);
  document.body.dataset.ready = "true";
}

main();
