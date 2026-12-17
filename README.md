# Orbital Compute Scheduler

An open-source simulator that schedules compute jobs across a satellite
constellation, respecting power, thermal and communication-link constraints.
It answers the question every orbital data center has to solve: which
satellite runs which job, and when?

**Status: milestone 1 of 6 (orbits) done.** The simulator propagates a real or
synthetic constellation with SGP4 and works out when each satellite is in
sunlight, which is the first input to any power model.

![Constellation snapshot](docs/img/sunlit_snapshot.png)

*A Starlink-like shell (53°, 1584 satellites, 550 km) at one instant. Orange
satellites are in sunlight, blue ones in Earth's shadow. Note the band of
orange satellites over the grey night side: at 550 km a satellite still sees
the Sun for a while after the ground below it has gone dark.*

## Quick start

```bash
python -m venv .venv && source .venv/bin/activate
pip install -e ".[dev]"

# Real Starlink data from CelesTrak (cached for 2 hours, as CelesTrak asks;
# falls back to the cached copy if a download fails)
orbsched orbits --source celestrak --group starlink

# Offline: a synthetic Walker-delta shell shaped like Starlink shell 1
orbsched orbits --source walker --walker 53:1584/72/17 --altitude 550

pytest  # unit, Hypothesis property and physics tests
```

Each run writes `eclipse_summary.csv` (one row per satellite: time in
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

See [docs/milestone-1-orbits.md](docs/milestone-1-orbits.md) for the
orbital mechanics behind all of this.

## Roadmap

1. ~~**Orbits.** Load TLEs/OMM, propagate 24 h, sunlight and eclipse, ground tracks.~~
2. **Links.** Ground-station contact windows and inter-satellite line of sight, as a time-varying network graph.
3. **Resources.** Battery, solar input and a simple thermal cap; available compute over time.
4. **Scheduler v1.** Greedy baseline, then OR-Tools CP-SAT; compare throughput, energy and dropped jobs.
5. **Dashboard.** 3D globe with satellites coloured by load, plus a job timeline.
6. **Polish and publish.** Results write-up and demo video.

## Layout

```
src/orbsched/
  constellation.py  CelesTrak OMM loader with caching, Walker-delta generator
  propagate.py      Vectorised SGP4 propagation of a whole constellation
  geometry.py       TEME/ITRS frames, WGS84 geodetic, shadow test, beta angle
  eclipse.py        Eclipse intervals and per-satellite statistics
  plotting.py       Ground tracks, sunlit snapshot, eclipse vs. beta
  cli.py            `orbsched orbits ...`
tests/              pytest + Hypothesis
```
