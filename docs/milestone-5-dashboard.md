# Milestone 5: the dashboard

A 3D view of a scheduling run, in the browser. The globe shows every satellite,
coloured by the compute it is running, its battery, its radiator temperature or
whether it can reach the ground. It also shows the laser and ground links, with
day and night from the Sun's actual direction. Each satellite has a fading
trail of its last 15 minutes, which makes the orbital planes and the direction
of travel readable. Each ground station has a coverage circle: a satellite
inside it sees the station above its elevation mask. Under the globe are a time
slider and the fleet's compute and job queue over the day. Clicking a
satellite shows its state and its whole day of compute, battery and
temperature.

![Dashboard](img/dashboard.jpg)

*288 satellites at 2,500 jobs an hour, 10:00 UTC on 20 December. Brighter dots
run more compute. The selected satellite (ringed, far south) is in sunlight but
its radiator is at 44 °C, just under its 45 °C limit: with the battery at 85%,
heat rather than power is what caps its compute.*

## Running it

```bash
# 1. Export a run: the usual schedule command, plus --export
orbsched schedule --source walker --walker 53:288/24/1 --jobs-per-hour 2500 \
    --export outputs/dashboard

# 2. Open it (starts a local web server and a browser tab)
orbsched dashboard outputs/dashboard
```

With `--policy both` or `all`, each policy gets its own folder:
`orbsched dashboard outputs/dashboard/cpsat`.

Controls:
- Drag to rotate and scroll to zoom.
- Space plays and pauses; the arrow keys step one frame.
- Click a satellite to select it.
- Click either chart to jump to that time.

The published version (below) also has a menu to switch between runs.

## Publishing it on GitHub Pages

`.github/workflows/pages.yml` builds the site on every push to `main`. It has
three demo runs:
- the laser mesh at capacity;
- no laser links with plain greedy;
- no laser links with greedy plus the delivery check.

Switching between the last two shows milestone 4's main result: without the
delivery check, results sit on satellites with no way home.

To turn it on once, go to the repository's **Settings › Pages ›
Build and deployment** and set **Source** to **GitHub Actions**. The site
then appears at `https://<user>.github.io/space-scheduler/`.

## How it works

**No backend.** The page is static HTML and JavaScript with
[three.js](https://threejs.org) (MIT licence, vendored in `web/vendor/`), so it
runs from any static host. `orbsched dashboard` is just a small local server.

**The data format** (`src/orbsched/export.py`). A run is two files:
- `run.json` holds the metadata, stations, scorecard, fleet timeline and a
  table of contents for the binary file.
- `run.bin` holds the big arrays, packed so the browser can use them in place
  without parsing or copying.

Values are rounded to what a screen can show:
- positions to 1 km;
- compute to 100 W;
- battery to 0.5%;
- temperature to 1 °C.

A day of 288 satellites at one-minute steps comes to about 6.5 MB.
`--frame-every N` keeps every N-th step, for big constellations or long runs.
The exporter refuses anything over about 300 MB and says what to change.

**Frames.** Positions are Earth-fixed (ITRS), so the continents are drawn once
and the satellites move over them. The Sun's direction is stored per frame,
also Earth-fixed, and lights the globe in a shader. Links come from the same
network snapshots as the scheduler (every `--route-step`, 10 minutes by
default) and are drawn at the satellites' current positions.

**Coverage circles.** For a satellite at altitude *h* and a station with
minimum elevation *ε*, the circle's radius, as an angle at the Earth's centre,
is λ = arccos(R cos ε / (R + h)) − ε. This comes from the triangle formed by
the Earth's centre, the station and the satellite. With the built-in stations'
25° mask and a 550 km shell that's 8.5°, about 940 km on the ground. Ten such
circles cover a small part of the planet, which is why the no-laser runs
struggle. The circle is drawn for the fleet's median altitude, on a spherical
Earth.

## How it's checked

`tests/test_export.py` reads every exported file back, the way the browser
does, and compares it with the simulation:

- **Rounding.** Positions are within 0.5 km of the propagated ones.
  Compute, battery, temperature and the sunlit, routed and valid flags match
  to within their rounding.
- **Sunlight.** Every satellite on the Sun's side of the Earth is flagged
  sunlit, so the stored Sun direction and the eclipse model agree.
- **Links.** The stored edges match a fresh network snapshot, and every
  index points at a real satellite or station.
- **Jobs and timeline.** They match the scheduler's output.
- **Coverage circles.** A satellite placed on the circle's edge sees the
  station at exactly the minimum elevation; one just inside sees it higher,
  and one just outside lower. Checked for four masks and three altitudes.
- **File layout.** Arrays are 8-byte aligned, fill the file exactly, and
  the JSON has no NaN, which browsers reject.
- **The page.** Every file the page loads exists, and every array it reads
  is one the exporter writes.
- **The commands.** The local server serves the page and the run, and the
  CLI explains what to do when a run is missing.

The page itself was checked in headless Chromium: no console errors,
playback advances, the charts' hover tooltips, the layer toggles and the run
menu work.
Those browser checks aren't part of CI.

## What this leaves out

- **Altitude in the panel uses a spherical Earth** (6,371 km). It can differ
  from the true WGS84 altitude by ten kilometres or more, because the Earth's
  radius varies by 21 km from equator to pole. It's a display value; the
  simulation uses WGS84 throughout.
- **Links are shown as they were at the last snapshot.** Between snapshots
  a laser link may be drawn a few minutes after it has really gone.
- **One run at a time.** Comparing policies side by side on the globe
  would need a split view; for now there's a menu.
- **Satellites are dots**, all the same size whatever the zoom, to stay
  readable at 1,584 satellites. Solar arrays and radiators aren't modelled
  geometrically.
