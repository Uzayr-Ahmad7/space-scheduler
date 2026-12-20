"""Heat: the radiator, the space environment, and the compute it lets a satellite run.

Nearly every watt a satellite uses ends up as heat, and in vacuum the only way
to shed it is to radiate it. The model is one thermal node, the radiator and
the electronics bolted to it, stepped with the power model:

    C dT/dt = Q_environment + Q_internal - emissivity * sigma * A * T^4

- ``Q_internal`` is the bus load and compute actually served, plus battery
  losses, from :mod:`orbsched.power`;
- ``Q_environment`` is Earth's infrared glow and sunlight reflected off Earth
  (albedo) falling on the radiator. The radiator is assumed kept edge-on to
  the Sun, as radiators on yaw-steered satellites and the ISS are, so direct
  sunlight never reaches it;
- compute is throttled whenever it would push the node over ``max_temp_c``.

The default ``ThermalSystem`` is illustrative, sized to pair with the default
:class:`orbsched.power.PowerSystem`. It is not any real spacecraft.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

from orbsched import geometry, power
from orbsched.propagate import OrbitTrack

STEFAN_BOLTZMANN = 5.670374419e-8  # W m^-2 K^-4
KELVIN = 273.15
EARTH_RADIUS_KM = geometry.WGS84_A_KM


@dataclass(frozen=True)
class ThermalSystem:
    """One radiator node.

    ``radiator_area_m2`` is the emitting area facing space (one side of a
    panel). ``heat_capacity_j_k`` is the node's thermal mass: 90 kJ/K is about
    100 kg of aluminium. Earth infrared (237 W/m^2, Earth's mean outgoing
    longwave radiation) and albedo (30%) are orbit averages; real values swing
    by a third or more between deserts, oceans and cloud.
    """

    radiator_area_m2: float = 16.0
    emissivity: float = 0.85  # white paint or optical solar reflector, infrared
    solar_absorptance: float = 0.20  # same surface, visible light, early life
    heat_capacity_j_k: float = 90_000.0
    max_temp_c: float = 45.0
    initial_temp_c: float = 20.0
    earth_ir_w_m2: float = 237.0
    albedo: float = 0.30

    def __post_init__(self) -> None:
        if self.radiator_area_m2 <= 0 or self.heat_capacity_j_k <= 0:
            raise ValueError("radiator area and heat capacity must be positive")
        for name in ("emissivity", "solar_absorptance", "albedo"):
            if not 0 <= getattr(self, name) <= 1:
                raise ValueError(f"{name} must be in [0, 1]")
        if self.emissivity == 0:
            raise ValueError("emissivity must be positive")
        if self.earth_ir_w_m2 < 0:
            raise ValueError("earth_ir_w_m2 must not be negative")
        if self.initial_temp_c <= -KELVIN or self.max_temp_c <= -KELVIN:
            raise ValueError("temperatures must be above absolute zero")

    @property
    def max_temp_k(self) -> float:
        return self.max_temp_c + KELVIN

    def radiated_w(self, temp_k):
        """Heat the radiator emits to deep space at ``temp_k``."""
        return self.emissivity * STEFAN_BOLTZMANN * self.radiator_area_m2 * np.asarray(temp_k) ** 4

    @property
    def max_rejection_w(self) -> float:
        """Heat the radiator emits at its temperature limit."""
        return float(self.radiated_w(self.max_temp_k))

    def time_constant_s(self, temp_k: float | None = None) -> float:
        """How fast the node settles near ``temp_k``: C / (4 emissivity sigma A T^3)."""
        t = self.max_temp_k if temp_k is None else temp_k
        return self.heat_capacity_j_k / (
            4 * self.emissivity * STEFAN_BOLTZMANN * self.radiator_area_m2 * t**3
        )


def earth_view_factor(radius_km):
    """View factor from a flat plate perpendicular to the local horizontal (a
    "vertical" plate, like a radiator on the side of a nadir-pointing satellite)
    to a spherical Earth.

    F = (arctan(1/x) - x / H^2) / pi with H = r / R and x = sqrt(H^2 - 1):
    about 0.26 at 550 km.
    """
    h = np.asarray(radius_km, dtype=float) / EARTH_RADIUS_KM
    x = np.sqrt(np.maximum(h**2 - 1.0, 1e-12))
    return (np.arctan(1.0 / x) - x / h**2) / np.pi


def environment_heat_w(track: OrbitTrack, system: ThermalSystem) -> np.ndarray:
    """(N, T) heat absorbed by the radiator from Earth's infrared and albedo.

    Albedo scales with the cosine of the Sun's angle at the point below the
    satellite, a standard first-order approximation; it is zero over the
    night side.
    """
    r = track.r_teme_km.astype(float)
    radius = np.linalg.norm(r, axis=-1)
    f = earth_view_factor(radius)
    sun_hat = track.sun_teme_km / np.linalg.norm(track.sun_teme_km, axis=-1, keepdims=True)
    with np.errstate(invalid="ignore"):
        cos_sun = np.sum(r / radius[..., None] * sun_hat[None], axis=-1)
    solar = power.SOLAR_CONSTANT_W_M2 * power.sun_distance_factor(track)[None, :]
    per_m2 = system.emissivity * system.earth_ir_w_m2 + (
        system.solar_absorptance * system.albedo * solar * np.clip(cos_sun, 0.0, 1.0)
    )
    heat = system.radiator_area_m2 * f * per_m2
    return np.where(track.valid, np.nan_to_num(heat), 0.0)


class RadiatorNode:
    """The thermal node stepped alongside the power bus (``heat_limit`` in
    :func:`orbsched.power.simulate_bus`)."""

    def __init__(self, system: ThermalSystem, environment_w: np.ndarray, valid, step_s: float):
        tau = system.time_constant_s()
        if step_s > 0.5 * tau:
            raise ValueError(
                f"time step {step_s:.0f} s is too long for the thermal model; use at most "
                f"{0.5 * tau:.0f} s (half the radiator's {tau:.0f} s time constant)"
            )
        self.system = system
        self.environment_w = environment_w
        self.valid = np.asarray(valid, dtype=bool)
        self.step_s = step_s
        n, t = environment_w.shape
        self.temp_k = np.full(n, system.initial_temp_c + KELVIN)
        self.temperature_c = np.zeros((n, t))
        self.internal_w = np.zeros((n, t))

    def max_heat_w(self, k: int) -> np.ndarray:
        """Internal heat that would bring the node exactly to its limit by step's end."""
        s = self.system
        return (s.max_temp_k - self.temp_k) * s.heat_capacity_j_k / self.step_s + (
            s.radiated_w(self.temp_k) - self.environment_w[:, k]
        )

    def advance(self, k: int, heat_w: np.ndarray) -> None:
        s = self.system
        net = self.environment_w[:, k] + heat_w - s.radiated_w(self.temp_k)
        self.temp_k = np.where(
            self.valid[:, k], self.temp_k + net * self.step_s / s.heat_capacity_j_k, self.temp_k
        )
        self.temperature_c[:, k] = self.temp_k - KELVIN
        self.internal_w[:, k] = heat_w


@dataclass(frozen=True)
class ThermalResult:
    """(N, T) node temperature at the end of each step, and the heat flows in watts."""

    temperature_c: np.ndarray
    environment_w: np.ndarray
    internal_w: np.ndarray
    radiated_w: np.ndarray
    initial_temp_c: float


def simulate(
    track: OrbitTrack,
    power_system: power.PowerSystem,
    thermal_system: ThermalSystem,
    compute_demand_w: float | np.ndarray = 0.0,
) -> tuple[power.PowerResult, ThermalResult]:
    """Run the power and thermal models together: compute is served only when there
    is both the energy and the room to reject its heat."""
    env = environment_heat_w(track, thermal_system)
    node = RadiatorNode(thermal_system, env, track.valid, track.step_s)
    result = power.simulate_bus(
        power.solar_power_w(track, power_system),
        compute_demand_w,
        track.valid,
        track.step_s / 3600.0,
        power_system,
        heat_limit=node,
    )
    temp_start = np.concatenate(
        [np.full((len(env), 1), thermal_system.initial_temp_c), node.temperature_c[:, :-1]],
        axis=1,
    )
    radiated = np.where(track.valid, thermal_system.radiated_w(temp_start + KELVIN), 0.0)
    return result, ThermalResult(
        temperature_c=node.temperature_c,
        environment_w=env,
        internal_w=node.internal_w,
        radiated_w=radiated,
        initial_temp_c=thermal_system.initial_temp_c,
    )


def hot_case_compute_w(
    thermal_system: ThermalSystem,
    power_system: power.PowerSystem,
    max_environment_w: np.ndarray | float,
) -> np.ndarray:
    """Compute the radiator can reject indefinitely in the worst environment it meets.

    The classic hot-case sizing: at the temperature limit the radiator emits
    emissivity * sigma * A * T_max^4; subtract the peak environmental load and
    the bus load. Battery losses (a few percent of the power flowing through
    it) are left out, so this is slightly optimistic; the time-stepped model
    includes them.
    """
    available = thermal_system.max_rejection_w - np.asarray(max_environment_w, dtype=float)
    return np.maximum(available - power_system.base_load_w, 0.0)


def resource_summary(
    track: OrbitTrack,
    power_system: power.PowerSystem,
    thermal_system: ThermalSystem,
    result: power.PowerResult,
    thermal: ThermalResult,
) -> pd.DataFrame:
    """Per-satellite power summary plus temperatures and the combined compute limit."""
    summary = power.power_summary(track, power_system, result)
    valid = track.valid
    env_max = np.where(valid, thermal.environment_w, -np.inf).max(axis=1)
    env_max = np.where(valid.any(axis=1), env_max, np.nan)
    hot = hot_case_compute_w(thermal_system, power_system, env_max)
    temp = np.where(valid, thermal.temperature_c, np.nan)
    any_valid = valid.any(axis=1)
    summary = summary.rename(
        columns={"sustainable_compute_w": "power_limit_w", "limited_by": "power_limited_by"}
    )
    summary["thermal_limit_w"] = hot
    summary["sustainable_compute_w"] = np.minimum(summary.power_limit_w.to_numpy(), hot)
    summary["limited_by"] = np.where(
        hot < summary.power_limit_w.to_numpy(), "thermal", summary.power_limited_by.to_numpy()
    )
    summary["min_temp_c"] = np.where(
        any_valid, np.nanmin(np.where(valid, temp, np.inf), axis=1), np.nan
    )
    summary["max_temp_c"] = np.where(
        any_valid, np.nanmax(np.where(valid, temp, -np.inf), axis=1), np.nan
    )
    summary["max_environment_w"] = env_max
    return summary
