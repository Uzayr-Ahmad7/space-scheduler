# Milestone 3a: power and battery

How much compute can a satellite run, and when? In orbit the answer is set by
electricity first. This milestone turns milestone 1's sunlight and eclipse
flags into solar generation, battery charge and the compute the power system
can sustain.

```bash
orbsched power --source celestrak --no-thermal          # power only, defaults below
orbsched power --source walker --no-thermal --compute-load 6000 --battery-wh 20000
orbsched power --source walker --no-thermal --pointing single-axis   # no yaw steering
```

It writes `power_summary.csv` (one row per satellite), `power_timeline.png`,
`compute_vs_beta.png` and, with `--save-timeseries`, `power.npz` with every
satellite's state of charge, generation and compute served at each step.

## The satellite

The default `PowerSystem` is an illustrative compute satellite, not any real
spacecraft. The sizes are chosen so the proportions are realistic:

| Part | Default | Notes |
| --- | --- | --- |
| Solar array | 30 m², 30% cells, 85% kept after losses | 10.4 kW facing the Sun at 1 AU |
| Battery | 15 kWh lithium-ion | charges at up to 0.5 C, discharges at up to 1 C, 95% efficient each way |
| Battery floor | 70% | compute stops drawing on the battery below this |
| Bus load | 2 kW | avionics, radios, attitude control, heaters; always on |
| Compute asked | 5 kW | `--compute-load`; constant for now, the scheduler will vary it |

## Solar generation

    P = 1361 W/m² × area × cell efficiency × losses × (1 AU / d)² × cos(incidence)

- **1361 W/m²** is the total solar irradiance at 1 AU.
- **(1 AU / d)²**: the Earth's orbit is slightly elliptical, so sunlight is
  3.4% stronger in early January than on average and 3.3% weaker in early
  July. That's a 7% swing over the year, worth keeping.
- **Incidence.** With `--pointing tracking` (default) the array faces the Sun
  whenever lit. A two-axis gimbal does this, and a one-axis array gets close
  if the whole satellite yaws to keep the drive axis perpendicular to the
  Sun. With `--pointing single-axis` the wing rotates about the orbit normal
  only, so it follows the Sun round the orbit but not out of the orbit plane.
  Its output falls as cos(beta): half power at a beta angle of 60°.
- **Zero in eclipse**, using the shadow test from milestone 1.

## The battery and the bus

Each time step balances one bus:

1. The **bus load** is served first: from the array, then from the battery.
2. **Compute** comes next: from what the array has left, then from the
   battery, but only down to the floor.
3. **Surplus** charges the battery, up to its charge rate and capacity. The
   rest is **shunted**: dumped as heat in the array regulators.
4. Below the floor, compute is **curtailed** and the battery carries the bus
   alone, dipping under the floor if it must. A real satellite would rather
   lose depth of discharge than brown out.

**Why a 70% floor?** A LEO satellite goes through about 15 eclipses a day,
over 5,000 charge cycles a year. Lithium-ion cells only survive that if each
cycle is shallow, so depth of discharge is usually held to 20-30%. In
practice only a third or less of the battery is usable each orbit.

## What one orbit can sustain

For a circular orbit with sunlit array power P, eclipse fraction f and
period T, the largest constant total load is the smallest of three limits:

- **Energy.** Sunlit collection covers the sunlit load plus the eclipse load
  grossed up for charge and discharge losses:
  `P_load = P (1 - f) / ((1 - f) + f / (η_c η_d))`.
- **Battery.** The eclipse load must fit above the floor:
  `P_load f T / η_d ≤ usable capacity`.
- **Charge rate.** The battery must refill in sunlight within its charge
  limit: `P_load f T / (η_c η_d) ≤ P_charge (1 - f) T`.

Sustainable compute is that load minus the bus load. `power_summary.csv`
gives it for each satellite, with the limit that binds.

![Sustainable compute vs beta angle](img/compute_vs_beta.png)

*Starlink-like shell 1 on 20 December 2026. Each satellite's sustainable
compute, measured from its simulated generation and eclipses, lands on the
orbit-average curve. Satellites near beta 0 have the longest eclipses (36% of
the orbit) and can sustain about 4.5 kW of compute. Above about 67° there is
no eclipse, and the whole array output minus the bus (8.8 kW) is available.*

The tests run the simulation at 97% and 110% of each satellite's
theoretical limit for a day. The first is served in full; the second is
curtailed wherever there are eclipses. That ties the time-stepped model to
the closed-form one.

![Power and battery over four orbits](img/power_timeline.png)

*A low-beta satellite asked for 5 kW of compute. The battery drains in each
eclipse and refills in sunlight. Near the end of the longest eclipses it
reaches the floor and compute is shed for a few minutes, then the bus alone
takes it just under the floor. Over the shell, 95% of the compute asked for
was delivered.*

That last point is the scheduler's job in milestone 4. This greedy model
runs compute until the battery hits the floor, then cuts it. A scheduler
that knows an eclipse is coming can run less before it, or move work to a
satellite in sunlight.

## What this leaves out

- **Heat.** Compute turns almost all its power into heat, and the radiator
  sets a cap that can bind before power does. See
  [milestone-3-thermal.md](milestone-3-thermal.md); `orbsched power` runs
  both unless given `--no-thermal`.
- **No albedo or Earth infrared** on the array. Sunlight reflected off Earth
  adds a few percent at best, on a body-mounted array.
- **No degradation over life.** Cells lose a few percent a year to radiation,
  and battery capacity fades. Use `--array-losses` and `--battery-wh` for
  end-of-life studies.
- **No penumbra.** Generation switches off at the shadow edge; the real
  ramp lasts about 10 seconds in LEO.
- **Constant loads.** Real buses have peaks (radio bursts, thruster firings,
  heaters cycling) and compute load varies job by job.
- **Charge efficiency is a constant.** Real lithium-ion efficiency falls at
  high charge rates and low temperatures.
