# Orbital Compute Scheduler

An open-source simulator that schedules compute jobs across a satellite
constellation, respecting power, thermal and communication-link constraints.
It answers the question every orbital data center has to solve: which
satellite runs which job, and when?

**Status: milestones 1-5 of 6 (orbits, links, resources, scheduler,
dashboard) done.** The simulator propagates a real or
synthetic constellation with SGP4, works out when each satellite is in
sunlight, finds every ground-station pass, builds the inter-satellite laser
network over time, steps each satellite's solar array, battery and radiator,
and schedules a stream of compute jobs across the fleet under all of those
constraints.

![Dashboard](docs/img/dashboard.jpg)

*The web dashboard: 288 satellites coloured by the compute they're running,
the laser mesh and ground links, day and night, the fleet's compute and job
queue over the day, and one satellite's battery and radiator.*

![Constellation snapshot](docs/img/sunlit_snapshot.png)

*A Starlink-like shell (53°, 1584 satellites, 550 km) at one instant. Orange
satellites are in sunlight, blue ones in Earth's shadow. Note the band of
orange satellites over the grey night side: at 550 km a satellite still sees
the Sun for a while after the ground below it has gone dark.*

## Quick start

```bash
python -m venv .venv && source .venv/bin/activate
pip install -e ".[dev]"
pip install -e ".[cpsat]"   # optional: the CP-SAT scheduler (on Python 3.15: pip install --pre ortools)

# Real Starlink data from CelesTrak (cached for 2 hours, as CelesTrak asks;
# falls back to the cached copy if a download fails)
orbsched orbits --source celestrak --group starlink

# Offline: a synthetic Walker-delta shell shaped like Starlink shell 1
orbsched orbits --source walker --walker 53:1584/72/17 --altitude 550

# Links: ground-station passes and the laser-link network
orbsched links --source celestrak                     # 10 built-in ground stations
orbsched links --source walker --stations satnogs     # SatNOGS volunteer stations
orbsched links --source walker --stations my_sites.csv --min-elevation 10

# Resources: solar array, battery, radiator and the compute they sustain
orbsched power --source celestrak --compute-load 5000

# Scheduler: a seeded stream of jobs, placed greedily, scored
orbsched schedule --source walker --jobs-per-hour 14000

# The CP-SAT look-ahead scheduler against greedy (pip install -e ".[cpsat]")
orbsched schedule --source walker --walker 53:288/24/1 --jobs-per-hour 400 \
    --isl-links 0 --policy all

# Dashboard: export a run, then open it in the browser
orbsched schedule --source walker --walker 53:288/24/1 --jobs-per-hour 2500 \
    --export outputs/dashboard
orbsched dashboard outputs/dashboard

pytest  # unit, Hypothesis property and physics tests
```

`orbsched links` writes `contacts.csv` (one row per pass: station, satellite,
start, end, peak elevation, closest range), `contact_summary.csv` (per
satellite: passes, contact minutes, longest wait for a station),
`network_timeseries.csv` (per snapshot: laser links, connectivity, share of
satellites with a route to the ground, for the whole fleet and for
satellites in working shells, latency) and two figures to
`outputs/links/`. `--save-graph` also stores every snapshot's edges in
`network.npz` for the scheduler milestones.

![Link network](docs/img/network_map.png)

*Starlink-like shell 1 with up to four laser links per satellite. Colour is the
number of links on the shortest route to a ground station. The four
high-latitude stations never see a 53° shell above a 25° mask, which is why
real polar ground stations serve polar orbits.*

`orbsched power` writes `power_summary.csv` (per satellite: generation,
power and thermal limits on compute and which binds, compute delivered,
lowest battery charge, radiator temperatures) and two figures to
`outputs/power/`.

![Power and thermal limits vs beta angle](docs/img/compute_limits_vs_beta.png)

*How much compute an illustrative 10 kW satellite can run, orbit after orbit,
against its beta angle. Power (blue) lands on the closed-form energy-balance
curve and rises as eclipses shorten; the radiator (orange) caps every
satellite near 4.8 kW. Above |beta| ≈ 33°, heat, not power, is the limit.*

`orbsched schedule` writes `jobs.csv` (every job's satellite, timing,
status and reason if dropped), `schedule_timeline.csv`, `scorecard.json`
(jobs on time, drops by reason, waiting time, compute delivered) and
`schedule.png` to `outputs/schedule/`.

| Greedy on Starlink-like shell 1, 24 h | Jobs on time |
| --- | --- |
| 2,000 jobs/h | 100% |
| 14,000 jobs/h (about the fleet's capacity) | 99.97%, but a third of jobs paused by eclipses |
| 20,000 jobs/h (overloaded) | 91.8% |
| 2,000 jobs/h, no laser links | 81.2%: results stranded until the next pass |

`orbsched orbits` writes `eclipse_summary.csv` (one row per satellite: time in
eclipse, number and length of eclipses, beta angle) and three figures to
`outputs/orbits/`. A full Starlink day (about 10,000 satellites at 60 s steps)
propagates in well under a minute on a laptop.

## How it is verified

Space software is judged by how it is checked, so every number here is
tested against an independent source:

| Check | Against |
| --- | --- |
| Sunlit/eclipse flags | Skyfield's `is_sunlit()`, sample-for-sample |
| Latitude, longitude, altitude | Skyfield's WGS84 subpoint, to 1e-4° and 5 m |
| Time in eclipse vs. beta angle | The analytic cylindrical-shadow formula, for random orbits, altitudes and dates (Hypothesis) |
| Dawn-dusk sun-synchronous orbit | Never enters shadow |
| Ground-track latitude | Never exceeds the orbit inclination |
| Eclipse interval extraction | Property tests on arbitrary boolean series |
| CelesTrak loader | Caching and error handling, without touching the network |
| Elevation angle | An explicit east-north-up rotation; 90° straight overhead, 0° on the horizon |
| Overhead pass | Peak elevation near 90° and pass length within 0.6 min of the two-body prediction |
| Coverage limit | A station at 78° N never sees a 53° orbit above a 25° mask |
| Inter-satellite line of sight | The central-angle limit `2 arccos((R + h_graze) / r)`, for random positions (Hypothesis); symmetric |
| Laser links | Never more than four per satellite, never beyond range, never through the atmosphere, never between shells; a Walker shell forms a +grid |
| Routes to the ground | Each hop count is one more than the best neighbour's; no path is shorter than the straight line |
| Vectorised pass finder | Matches the one-dimensional run finder on random masks (Hypothesis) |
| Power bus | Energy balances at every step and the battery holds exactly what went in minus losses, for random generation and demand (Hypothesis); compute never draws the battery below its floor |
| Sustainable compute | Hand-derived energy, battery and charge-rate limits; a day's simulation serves 97% of the limit in full and curtails 110% |
| Solar input | cos(beta) loss for a single-axis array; Sun distance factor 1.034 in January and 0.967 in July |
| Radiator node | Settles at the radiative equilibrium for random loads (Hypothesis); heat stored equals heat in minus out over a day; never exceeds its limit |
| Earth view factor | Numerical integration over the radiator's hemisphere, at four altitudes |
| CP-SAT planner | "Plan nothing" is always feasible, so no plan is ever infeasible; plans every 5 min on the dot; backfill never touches reserved satellites; beats greedy with no laser links; the delivery-check greedy's route forecast matches a brute-force search |
| Dashboard export | Read back as the browser does: positions within 0.5 km, every value and flag within its rounding; satellites on the Sun's side are always sunlit; link edges match a fresh network snapshot |
| Scheduler | No satellite exceeds its power or thermal headroom; every finished job started after arrival over a route, ran its full time and was delivered over a route by its deadline; same seed, same schedule |

![Eclipse fraction vs beta angle](docs/img/eclipse_vs_beta.png)

*Every satellite's simulated time in shadow lands on the textbook curve.*

![Ground tracks](docs/img/ground_tracks.png)

## Modelling assumptions

Simplifications an expert reviewer would ask about, and why they are
acceptable at this stage:

- **SGP4 accuracy.** Public element sets are good to about 1 km at epoch and
  degrade by a few km per day. Starlink satellites also manoeuvre often. Fine
  for power and contact-window planning over a day; the CLI warns when
  element sets are more than 3 days from the window.
- **Spherical Earth, point Sun, no atmosphere** for the shadow test. Ignoring
  the penumbra and refraction shifts each eclipse edge by about 10 seconds in
  LEO, less than the time step.
- **Time-step resolution.** Eclipse entry and exit are only known to within
  one step (60 s by default). Root-finding the exact crossings is a later
  refinement if the scheduler needs it.
- **Synthetic shells are idealised.** Circular, drag-free, evenly phased.
  Real constellations have orbit-raising and deorbiting satellites at other
  altitudes.

- **Links are geometry only.** A link exists when both ends can see each
  other within the limits. There is no link budget (signal strength, data
  rate), no antenna or laser slew limits and no acquisition time.
- **Laser links follow a model grid, not Starlink's real one.** Each satellite
  links to its nearest partner ahead, behind, left and right within its own
  shell (same inclination and altitude), re-chosen at every snapshot.
  SpaceX doesn't publish its link topology, and real terminals keep fixed
  partners because re-pointing a laser takes time.
- **"Operational" is a heuristic.** Satellites below 400 km or outside a
  crowded shell (raising, decaying, early v1.0 without lasers) are reported
  separately. On the real catalogue 99.7-100% of operational satellites route
  to the ground, against 85-88% of the whole fleet.
- **Latency is one-way light time** along the route, with no switching,
  queuing or ground-to-internet leg.
- **The power and thermal systems are illustrative.** A 10 kW array, 15 kWh
  battery held above 70% charge for cycle life, a 2 kW bus and a 16 m²
  radiator limited to 45 °C. Not any real spacecraft. No array or coating
  degradation, no penumbra.
- **The scheduler moves data instantly** once a route exists (no link
  bandwidth), never migrates a job, and lets any number of satellites use a
  ground station at once.
- **Heat is one node.** Radiator and electronics share one temperature, with
  average Earth infrared and albedo and no direct sunlight on the radiator.
  No cold case or heaters.
- **The built-in stations are Earth-observation and science sites**, not
  Starlink gateways, and SatNOGS stations are amateur receivers. Both give
  realistic geography; neither could actually talk to Starlink.

See [docs/milestone-1-orbits.md](docs/milestone-1-orbits.md),
[docs/milestone-2-links.md](docs/milestone-2-links.md),
[docs/milestone-3-power.md](docs/milestone-3-power.md),
[docs/milestone-3-thermal.md](docs/milestone-3-thermal.md),
[docs/milestone-4-scheduler.md](docs/milestone-4-scheduler.md),
[docs/milestone-4-cpsat.md](docs/milestone-4-cpsat.md) and
[docs/milestone-5-dashboard.md](docs/milestone-5-dashboard.md) for the
physics and the scheduling behind all of this.

## Roadmap

1. ~~**Orbits.** Load TLEs/OMM, propagate 24 h, sunlight and eclipse, ground tracks.~~
2. ~~**Links.** Ground-station contact windows and inter-satellite line of sight, as a time-varying network graph.~~
3. ~~**Resources.** Battery, solar input and a simple thermal cap; available compute over time.~~
4. ~~**Scheduler v1.** Greedy baseline, then OR-Tools CP-SAT; compare throughput, energy and dropped jobs.~~
5. ~~**Dashboard.** 3D globe with satellites coloured by load, plus a job timeline.~~
6. **Polish and publish.** Results write-up and demo video.

## Layout

```
src/orbsched/
  constellation.py  CelesTrak OMM loader with caching, Walker-delta generator
  propagate.py      Vectorised SGP4 propagation of a whole constellation
  geometry.py       TEME/ITRS frames, WGS84 geodetic, shadow test, beta angle
  eclipse.py        Eclipse intervals and per-satellite statistics
  stations.py       Built-in ground stations, CSV loader, SatNOGS download
  links.py          Ground passes, laser links, network snapshots, routes to ground
  plotting.py       Ground tracks, sunlit snapshot, eclipse vs. beta
  power.py          Solar generation, battery and bus, sustainable compute
  thermal.py        Radiator heat balance, Earth infrared and albedo, hot-case limit
  plot_links.py     Link network map, network health over time
  scheduler.py      Jobs, workload generator, routes, scheduling loop, greedy policy, scorecard
  cpsat.py          Rolling-horizon CP-SAT policy with backfill (optional OR-Tools)
  export.py         Packs a run into run.json + run.bin for the dashboard
  plot_power.py     Power, battery and radiator timeline; compute limits vs. beta
  plot_schedule.py  Job queue, compute in use and outcomes over time
  cli.py            `orbsched orbits`, `links`, `power`, `schedule`, `dashboard`
web/                The dashboard: static HTML/JS with three.js (vendored), coastlines
tests/              pytest + Hypothesis
```
