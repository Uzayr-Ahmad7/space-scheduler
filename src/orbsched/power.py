"""Electrical power: solar generation, battery state of charge and the compute it can sustain.

The model is an energy balance on a single bus, stepped through time:

- the solar array produces power whenever the satellite is sunlit, scaled by
  how squarely it can face the Sun and by the Earth-Sun distance;
- the bus load (avionics, radios, heaters, attitude control) is always served
  first; the compute payload is served next;
- surplus charges the battery, up to its charge-rate limit and capacity, and
  anything left over is shunted (dumped as heat in the array regulators);
- a deficit is drawn from the battery. Compute may only use it down to a
  minimum state of charge set by cycle life; below that, compute is curtailed
  and the battery carries the bus load alone (dipping under the floor if it
  must, as a real satellite would rather than brown out).

The default ``PowerSystem`` is an illustrative compute satellite, sized so the
numbers are realistic in proportion. It is not any real spacecraft.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import pandas as pd

from orbsched import geometry
from orbsched.propagate import OrbitTrack

SOLAR_CONSTANT_W_M2 = 1361.0  # total solar irradiance at 1 AU (TSIS-1, 2017 onward)
AU_KM = 149_597_870.7
POINTING_MODES = ("tracking", "single-axis")


@dataclass(frozen=True)
class PowerSystem:
    """Solar array, battery and loads of one satellite.

    ``pointing`` describes the array:

    - ``"tracking"`` (default): the array faces the Sun squarely whenever lit.
      Two-axis gimbals do this, and satellites with a one-axis drive get close
      by yaw steering, turning the whole body so the drive axis stays
      perpendicular to the Sun. An upper bound.
    - ``"single-axis"``: a wing that rotates about the orbit normal with no yaw
      steering. It follows the Sun round the orbit but not out of the orbit
      plane, so output falls as cos(beta): half power at 60 degrees.

    ``min_state_of_charge`` is the floor below which the battery no longer feeds
    compute; only the bus load may take it lower. A LEO
    satellite goes through about 15 charge cycles a day, over 5,000 a year, and
    lithium-ion cells only survive that if each cycle is shallow, so depth of
    discharge is usually held to 20-30%: a floor of 0.7-0.8.
    """

    array_area_m2: float = 30.0
    cell_efficiency: float = 0.30  # triple-junction GaAs, beginning of life
    array_losses: float = 0.85  # kept after packing, wiring, temperature and ageing
    pointing: str = "tracking"
    battery_capacity_wh: float = 15_000.0
    min_state_of_charge: float = 0.7
    initial_state_of_charge: float = 1.0
    charge_efficiency: float = 0.95
    discharge_efficiency: float = 0.95
    max_charge_w: float | None = None  # default 0.5 C
    max_discharge_w: float | None = None  # default 1 C
    base_load_w: float = 2_000.0
    _limits: tuple[float, float] = field(init=False, repr=False, compare=False)

    def __post_init__(self) -> None:
        if self.pointing not in POINTING_MODES:
            raise ValueError(f"pointing must be one of {POINTING_MODES}, not {self.pointing!r}")
        for name in ("array_area_m2", "battery_capacity_wh", "base_load_w"):
            if getattr(self, name) < 0:
                raise ValueError(f"{name} must not be negative")
        for name in (
            "cell_efficiency",
            "array_losses",
            "charge_efficiency",
            "discharge_efficiency",
        ):
            if not 0 < getattr(self, name) <= 1:
                raise ValueError(f"{name} must be in (0, 1]")
        if not 0 <= self.min_state_of_charge <= self.initial_state_of_charge <= 1:
            raise ValueError("need 0 <= min_state_of_charge <= initial_state_of_charge <= 1")
        charge = 0.5 * self.battery_capacity_wh if self.max_charge_w is None else self.max_charge_w
        discharge = (
            self.battery_capacity_wh if self.max_discharge_w is None else self.max_discharge_w
        )
        if charge < 0 or discharge < 0:
            raise ValueError("charge and discharge limits must not be negative")
        object.__setattr__(self, "_limits", (float(charge), float(discharge)))

    @property
    def peak_array_w(self) -> float:
        """Array output facing the Sun squarely at 1 AU."""
        return SOLAR_CONSTANT_W_M2 * self.array_area_m2 * self.cell_efficiency * self.array_losses

    @property
    def charge_limit_w(self) -> float:
        return self._limits[0]

    @property
    def discharge_limit_w(self) -> float:
        return self._limits[1]

    @property
    def usable_battery_wh(self) -> float:
        return self.battery_capacity_wh * (1.0 - self.min_state_of_charge)


@dataclass(frozen=True)
class PowerResult:
    """Power flows at each time step, all (N, T) in watts except ``state_of_charge``.

    ``state_of_charge`` is the fraction of capacity at the end of each step.
    ``battery_w`` is positive while charging and negative while discharging, as
    seen from the bus (before charge and discharge losses).
    """

    generated_w: np.ndarray
    base_load_w: np.ndarray
    compute_demand_w: np.ndarray
    compute_w: np.ndarray
    battery_w: np.ndarray
    shunt_w: np.ndarray
    state_of_charge: np.ndarray
    initial_state_of_charge: float
    step_h: float

    @property
    def curtailed_compute_w(self) -> np.ndarray:
        return self.compute_demand_w - self.compute_w


def sun_distance_factor(track: OrbitTrack) -> np.ndarray:
    """(T,) irradiance relative to 1 AU: about 1.034 in early January, 0.967 in early July."""
    return (AU_KM / np.linalg.norm(track.sun_teme_km, axis=-1)) ** 2


def incidence_factor(track: OrbitTrack, pointing: str) -> np.ndarray:
    """(N, T) cosine of the angle between the array normal and the Sun."""
    if pointing == "tracking":
        return np.ones(track.valid.shape)
    if pointing == "single-axis":
        beta = geometry.beta_angle_deg(
            track.r_teme_km, track.v_teme_km_s, track.sun_teme_km[None, :, :]
        )
        return np.nan_to_num(np.cos(np.radians(beta)))
    raise ValueError(f"pointing must be one of {POINTING_MODES}, not {pointing!r}")


def solar_power_w(track: OrbitTrack, system: PowerSystem) -> np.ndarray:
    """(N, T) array output in watts; zero in eclipse and where propagation failed."""
    factor = incidence_factor(track, system.pointing) * sun_distance_factor(track)[None, :]
    return np.where(track.valid & track.sunlit, system.peak_array_w * factor, 0.0)


def _bus_step(energy, g, b, w, system: PowerSystem, step_h: float):
    """One time step of the bus for all satellites: returns compute served, charge,
    discharge and shunt power (W) and the battery energy (Wh) after the step."""
    cap = system.battery_capacity_wh
    e_min = system.min_state_of_charge * cap
    eta_c, eta_d = system.charge_efficiency, system.discharge_efficiency
    # The bus is served first: from the array, then from the battery, which it may
    # drain below the floor (down to empty) rather than let the satellite brown out.
    bus_from_battery = np.minimum(
        np.minimum(np.maximum(b - g, 0.0), system.discharge_limit_w), energy * eta_d / step_h
    )
    energy_after_bus = energy - bus_from_battery * step_h / eta_d
    # Compute comes next: from what the array has left, then from the battery,
    # but only down to the floor.
    left = np.maximum(g - b, 0.0)
    from_array = np.minimum(w, left)
    compute_from_battery = np.minimum(
        np.minimum(w - from_array, system.discharge_limit_w - bus_from_battery),
        np.maximum(energy_after_bus - e_min, 0.0) * eta_d / step_h,
    )
    # Surplus charges the battery up to its rate limit and the room left.
    surplus = left - from_array
    room_w = np.maximum(cap - energy, 0.0) / (eta_c * step_h)
    charge = np.minimum(np.minimum(surplus, system.charge_limit_w), room_w)
    discharge = bus_from_battery + compute_from_battery
    new_energy = np.clip(energy + (charge * eta_c - discharge / eta_d) * step_h, 0.0, cap)
    return from_array + compute_from_battery, charge, discharge, surplus - charge, new_energy


def bus_heat_w(system: PowerSystem, base_served, compute, charge, discharge):
    """Heat dissipated inside the satellite: every watt the loads use, plus battery losses.

    Shunted power is left out: shunt regulators usually short array strings, so
    that heat stays on the array, outside the body.
    """
    return (
        base_served
        + compute
        + charge * (1.0 - system.charge_efficiency)
        + discharge * (1.0 / system.discharge_efficiency - 1.0)
    )


def simulate_bus(
    generated_w: np.ndarray,
    compute_demand_w: np.ndarray,
    valid: np.ndarray,
    step_h: float,
    system: PowerSystem,
    heat_limit=None,
) -> PowerResult:
    """Step the energy balance through time for N satellites at once.

    Arrays are (N, T). Where ``valid`` is False nothing flows and the battery
    holds its charge. Power is assumed constant over each step.

    ``heat_limit``, if given, caps the heat the satellite may dissipate at each
    step: an object with ``max_heat_w(k)`` returning (N,) watts before step
    ``k`` and ``advance(k, heat_w)`` called with the heat dissipated (see
    :mod:`orbsched.thermal`). Compute is throttled to stay within it.
    """
    generated_w = np.asarray(generated_w, dtype=float)
    n, t = generated_w.shape
    demand = np.broadcast_to(np.asarray(compute_demand_w, dtype=float), (n, t))
    valid = np.broadcast_to(np.asarray(valid, dtype=bool), (n, t))
    if (generated_w < 0).any() or (demand < 0).any():
        raise ValueError("generation and demand must not be negative")
    if step_h <= 0:
        raise ValueError("step_h must be positive")

    cap = system.battery_capacity_wh
    energy = np.full(n, system.initial_state_of_charge * cap)
    base = np.where(valid, system.base_load_w, 0.0)
    gen = np.where(valid, generated_w, 0.0)
    want = np.where(valid, demand, 0.0)
    compute = np.zeros((n, t))
    battery = np.zeros((n, t))
    shunt = np.zeros((n, t))
    soc = np.zeros((n, t))
    zero = np.zeros(n)

    for k in range(t):
        g, b, w = gen[:, k], base[:, k], want[:, k]
        if heat_limit is not None:
            # Heat with no compute, then allow compute up to the cap. A watt of compute
            # adds at most 1 / eta_d watts of heat (when it comes from the battery), so
            # scaling the headroom by eta_d never overshoots.
            c0, ch0, dis0, sh0, _ = _bus_step(energy, g, b, zero, system, step_h)
            base0 = g + dis0 - ch0 - sh0 - c0
            heat0 = bus_heat_w(system, base0, c0, ch0, dis0)
            headroom = np.maximum(heat_limit.max_heat_w(k) - heat0, 0.0)
            w = np.minimum(w, headroom * system.discharge_efficiency)
        c, ch, dis, sh, energy = _bus_step(energy, g, b, w, system, step_h)
        compute[:, k], shunt[:, k], battery[:, k] = c, sh, ch - dis
        soc[:, k] = energy / cap if cap > 0 else 0.0
        if heat_limit is not None:
            heat_limit.advance(k, bus_heat_w(system, g + dis - ch - sh - c, c, ch, dis))

    # Base load the bus couldn't serve: a sizing failure, reported rather than hidden.
    base_served = gen + np.maximum(-battery, 0.0) - compute - np.maximum(battery, 0.0) - shunt
    return PowerResult(
        generated_w=gen,
        base_load_w=np.minimum(base, np.maximum(base_served, 0.0)),
        compute_demand_w=want,
        compute_w=compute,
        battery_w=battery,
        shunt_w=shunt,
        state_of_charge=soc,
        initial_state_of_charge=system.initial_state_of_charge,
        step_h=step_h,
    )


def simulate(
    track: OrbitTrack, system: PowerSystem, compute_demand_w: float | np.ndarray = 0.0
) -> PowerResult:
    """Run the power model over a propagated track with a compute demand in watts.

    ``compute_demand_w`` is a scalar or anything broadcastable to (N, T).
    """
    return simulate_bus(
        solar_power_w(track, system),
        compute_demand_w,
        track.valid,
        track.step_s / 3600.0,
        system,
    )


def orbit_average_load_limits(
    system: PowerSystem,
    sunlit_power_w: np.ndarray | float,
    eclipse_fraction: np.ndarray | float,
    period_min: np.ndarray | float,
) -> dict[str, np.ndarray]:
    """The largest constant total load (bus plus compute) one orbit can sustain.

    Three limits, each for a circular orbit with one eclipse per revolution:

    - ``energy``: what the array collects in sunlight must cover the load in
      sunlight, plus the eclipse load grossed up for charge and discharge
      losses: P_load = P_sun f_sun / (f_sun + f_ecl / (eta_c eta_d)).
    - ``battery``: the eclipse load must fit in the usable capacity above the
      floor: P_load t_ecl / eta_d <= usable.
    - ``charge_rate``: the battery must refill within the sunlit part at no more
      than its charge limit: P_load t_ecl / (eta_c eta_d) <= P_charge t_sun.
    """
    p_sun = np.asarray(sunlit_power_w, dtype=float)
    f_ecl = np.clip(np.asarray(eclipse_fraction, dtype=float), 0.0, 1.0)
    f_sun = 1.0 - f_ecl
    period_h = np.asarray(period_min, dtype=float) / 60.0
    eta = system.charge_efficiency * system.discharge_efficiency
    t_ecl = f_ecl * period_h
    t_sun = f_sun * period_h
    with np.errstate(divide="ignore", invalid="ignore"):
        energy = p_sun * f_sun / (f_sun + f_ecl / eta)
        battery = np.where(
            t_ecl > 0, system.usable_battery_wh * system.discharge_efficiency / t_ecl, np.inf
        )
        rate = np.where(t_ecl > 0, system.charge_limit_w * t_sun * eta / t_ecl, np.inf)
    return {"energy": energy, "battery": battery, "charge_rate": rate}


def sustainable_compute_w(
    system: PowerSystem,
    sunlit_power_w: np.ndarray | float,
    eclipse_fraction: np.ndarray | float,
    period_min: np.ndarray | float,
) -> tuple[np.ndarray, np.ndarray]:
    """Constant compute power one orbit can sustain, and which limit binds.

    Returns ``(watts, limit)`` where ``limit`` names the binding constraint
    ("energy", "battery" or "charge_rate"). Zero when the bus load alone can't
    be sustained.
    """
    limits = orbit_average_load_limits(system, sunlit_power_w, eclipse_fraction, period_min)
    names = np.array(list(limits))
    stacked = np.stack([np.broadcast_to(v, np.shape(limits["energy"])) for v in limits.values()])
    load = stacked.min(axis=0)
    binding = names[stacked.argmin(axis=0)]
    return np.maximum(load - system.base_load_w, 0.0), binding


def power_summary(track: OrbitTrack, system: PowerSystem, result: PowerResult) -> pd.DataFrame:
    """One row per satellite: generation, the compute it can sustain, and how the run went."""
    valid = track.valid
    n_valid = np.maximum(valid.sum(axis=1), 1)
    sunlit = valid & track.sunlit
    gen = result.generated_w
    sunlit_power = np.divide(
        gen.sum(axis=1), sunlit.sum(axis=1), out=np.zeros(len(gen)), where=sunlit.any(axis=1)
    )
    eclipse_fraction = (valid & ~track.sunlit).sum(axis=1) / n_valid
    period_min = np.array([2 * np.pi / s.no_kozai for s in track.constellation.satrecs])
    compute, limit = sustainable_compute_w(system, sunlit_power, eclipse_fraction, period_min)

    mid = len(track.t.tt) // 2
    beta = geometry.beta_angle_deg(
        track.r_teme_km[:, mid], track.v_teme_km_s[:, mid], track.sun_teme_km[mid]
    )
    h = result.step_h
    demand_wh = result.compute_demand_w.sum(axis=1) * h
    any_valid = valid.any(axis=1)
    min_soc = np.where(
        any_valid, np.min(np.where(valid, result.state_of_charge, np.inf), axis=1), np.nan
    )
    last_valid = valid.shape[1] - 1 - np.argmax(valid[:, ::-1], axis=1)
    end_soc = np.where(any_valid, result.state_of_charge[np.arange(len(valid)), last_valid], np.nan)
    return pd.DataFrame(
        {
            "name": list(track.constellation.names),
            "valid_fraction": valid.mean(axis=1),
            "beta_mid_deg": beta,
            "eclipse_fraction": eclipse_fraction,
            "period_min": period_min,
            "mean_generation_w": gen.sum(axis=1) / n_valid,
            "sunlit_generation_w": sunlit_power,
            "sustainable_compute_w": compute,
            "limited_by": limit,
            "compute_delivered_frac": np.divide(
                result.compute_w.sum(axis=1) * h,
                demand_wh,
                out=np.full(len(gen), np.nan),
                where=demand_wh > 0,
            ),
            "min_state_of_charge": min_soc,
            "end_state_of_charge": end_soc,
            "shunted_kwh": result.shunt_w.sum(axis=1) * h / 1000.0,
            "base_load_shortfall_wh": (
                np.where(valid, system.base_load_w, 0.0) - result.base_load_w
            ).sum(axis=1)
            * h,
        }
    )
