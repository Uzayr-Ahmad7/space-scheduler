# Milestone 3b: heat

Nearly every watt a satellite uses ends up as heat: the processors, the
radios, the battery's losses. On Earth a data centre blows air or pumps water
over its servers. In orbit there is no air, so the heat has to be carried to
a radiator and emitted to deep space as infrared light. For an orbital data
centre the radiator, not the solar array, is often the real limit on how much
compute a satellite can run.

`orbsched power` now runs a heat model alongside the power model by default.
Use `--no-thermal` to switch it off.

```bash
orbsched power --source celestrak
orbsched power --source walker --radiator-area 25 --max-temp 50
```

## The model

One thermal node stands for the radiator and the electronics bolted to it:

    C dT/dt = Q_environment + Q_internal - ε σ A T⁴

| Term | Default | Meaning |
| --- | --- | --- |
| C | 90 kJ/K | thermal mass, about 100 kg of aluminium |
| A | 16 m² | radiator area facing space |
| ε | 0.85 | infrared emissivity: white paint or optical solar reflectors |
| α | 0.20 | absorptance for sunlight, same surface |
| T_max | 45 °C | the node's upper limit; compute is throttled to stay below it |

- **Q_internal**: the bus load and compute actually served, plus the
  battery's charge and discharge losses, all from the power model. Shunted
  array power is left out, because shunt regulators keep that heat on the
  array.
- **Q_environment**: Earth's infrared glow (237 W/m², Earth's average
  outgoing longwave radiation) and sunlight reflected off Earth (albedo 0.3),
  each times the radiator's **view factor** to Earth. Albedo scales with the
  Sun's angle at the point below the satellite and is zero over the night
  side.
- **No direct sunlight on the radiator.** Radiators sit on faces kept
  edge-on to the Sun, as on the ISS and on yaw-steered satellites. A
  radiator that sees the Sun absorbs α × 1361 = 270 W/m², about half of what
  it can emit at 45 °C.
- **ε σ A T⁴**: what the radiator emits. At 45 °C this is 7.9 kW for 16 m².

### View factor

The radiator is a flat plate perpendicular to the local horizontal, like a
panel on the side of a nadir-pointing satellite. The share of its view filled
by Earth is

    F = (arctan(1/x) − x / H²) / π,  with H = r / R and x = √(H² − 1)

That's about 0.26 at 550 km. A test checks this formula against a numerical
integration over the plate's hemisphere at four altitudes.

### Stepping and throttling

The node is stepped with the power bus. Before each step, the model works out
the heat that would take the node exactly to T_max by the end of the step,
and throttles compute to fit. The time constant C / (4 ε σ A T³) is about
15 minutes at the defaults, so the radiator temperature swings within an
orbit. The model refuses time steps longer than half that.

## What heat allows

The classic **hot-case** sizing asks what the radiator can reject in the worst
environment it meets:

    compute_thermal = ε σ A T_max⁴ − max(Q_environment) − bus load

The worst environment is over the day side near the subsolar point, at
about 1.1 kW for these defaults. Each satellite can sustain the **lower** of
its power limit (milestone 3a) and this thermal limit.

![Power and thermal limits vs beta angle](img/compute_limits_vs_beta.png)

*Starlink-like shell 1 on 20 December 2026. The power limit (blue) rises
steeply with beta angle, because eclipses get shorter. The thermal limit
(orange) stays near 4.8 kW, because the radiator doesn't care how long the
eclipse is. Below |beta| ≈ 33° power binds; above it heat binds. Without the
heat model, high-beta satellites looked as if they could run 8.8 kW of
compute; their radiators can't reject that.*

![Power, battery and radiator temperature over four orbits](img/resources_timeline.png)

*A low-beta satellite asked for 5 kW of compute. The radiator warms to its
45 °C limit within half an hour and stays there, so compute is held at about
4.5-4.8 kW for most of the orbit, more over the night side, where there is
no albedo. At the end of the longest eclipse the battery reaches its floor,
compute stops, and the radiator cools by 9 °C in a few minutes.*

With heat included, a 5 kW request is 94% delivered across the shell. With
power alone it was 95%.

## How it's checked

- **Equilibrium:** for random heat loads, the node settles at
  T = ((Q_env + Q_int) / ε σ A)^¼ (Hypothesis).
- **Energy conservation:** heat stored, C ΔT, equals the sum of heat in minus
  heat out over a day, for every satellite.
- **Internal heat** is exactly the loads served plus battery losses.
- **Throttle:** the node never exceeds T_max, and the heat allowance lands
  exactly on it.
- **Environment:** in eclipse it is Earth infrared only; albedo never exceeds
  its maximum.
- **Sizing:** a bigger radiator serves more compute. Asking 95% of the
  combined power-and-thermal limit is served in full for a day.
- **View factor:** matches numerical integration at four altitudes.

## What this leaves out

- **One node.** A real thermal design has many nodes: processor junctions run
  20-40 °C above the radiator, connected through heat pipes or a pumped
  fluid loop. T_max here is the radiator-side limit that keeps the chips
  within their own.
- **Average Earth.** Earth's infrared and albedo vary by a third or more
  between oceans, deserts and cloud. Hot-case designs use the high end; this
  uses averages.
- **No cold case.** With compute off, a radiator this size would drop well
  below freezing in eclipse. Real satellites run heaters, which use more
  power. The model reports the minimum temperature but doesn't add heaters.
- **No degradation.** White paint darkens in the space environment over
  years. Its α can double, adding heat over the day side.
- **No radiator deployment or two-sided panels.** A deployable panel that
  sees space on both faces could reject nearly twice as much heat per square
  metre.
