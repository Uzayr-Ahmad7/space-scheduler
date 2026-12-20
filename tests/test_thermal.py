import numpy as np
import pytest
from hypothesis import given
from hypothesis import strategies as st

from orbsched import geometry, power, propagate, thermal, walker_delta
from tests.conftest import START

POWER = power.PowerSystem()
HEAT = thermal.ThermalSystem()


def test_view_factor_textbook_values():
    # A vertical plate sees about a quarter of its hemisphere filled by Earth in LEO,
    # and the view factor falls with altitude.
    f550 = thermal.earth_view_factor(geometry.WGS84_A_KM + 550)
    assert f550 == pytest.approx(0.258, abs=0.002)
    assert thermal.earth_view_factor(geometry.WGS84_A_KM + 1200) < f550


@pytest.mark.parametrize("alt_km", [300.0, 550.0, 1200.0, 5000.0])
def test_view_factor_matches_numerical_integration(alt_km):
    """Integrate cos(theta) / pi over the plate's hemisphere, counting rays that hit Earth."""
    r = geometry.WGS84_A_KM + alt_km
    # Plate normal along x; Earth's centre at -z (straight down, in the plate's plane).
    theta = (np.arange(1500) + 0.5) * (np.pi / 2) / 1500  # from the normal
    phi = (np.arange(3000) + 0.5) * 2 * np.pi / 3000
    th, ph = np.meshgrid(theta, phi, indexing="ij")
    d = np.stack([np.cos(th), np.sin(th) * np.cos(ph), np.sin(th) * np.sin(ph)], axis=-1)
    # A ray from (0, 0, r) relative to Earth's centre hits Earth if it passes within R.
    b = r * d[..., 2]
    hits = (b < 0) & (r**2 - b**2 < geometry.WGS84_A_KM**2)
    d_omega = np.sin(th) * (np.pi / 2 / 1500) * (2 * np.pi / 3000)
    numeric = np.sum(hits * np.cos(th) * d_omega) / np.pi
    assert thermal.earth_view_factor(r) == pytest.approx(numeric, rel=0.005)


def test_radiated_power_and_time_constant():
    t = 300.0
    assert HEAT.radiated_w(t) == pytest.approx(0.85 * 5.670374419e-8 * 16 * t**4)
    tau = HEAT.time_constant_s(t)
    assert tau == pytest.approx(90_000 / (4 * 0.85 * 5.670374419e-8 * 16 * t**3))


@pytest.mark.parametrize(
    "kwargs",
    [
        {"radiator_area_m2": 0},
        {"emissivity": 0},
        {"albedo": 1.5},
        {"heat_capacity_j_k": -1},
        {"max_temp_c": -300},
    ],
)
def test_thermal_system_rejects_bad_values(kwargs):
    with pytest.raises(ValueError):
        thermal.ThermalSystem(**kwargs)


class _ConstantEnv:
    """A RadiatorNode with a fixed environment, for isolated tests."""

    @staticmethod
    def node(env_w, t=400, step_s=60.0, system=HEAT, n=1):
        return thermal.RadiatorNode(
            system, np.full((n, t), env_w), np.ones((n, t), dtype=bool), step_s
        )


@given(heat=st.floats(1_000, 8_000), env=st.floats(0, 1_500))
def test_node_settles_at_radiative_equilibrium(heat, env):
    node = _ConstantEnv.node(env, t=1500)
    for k in range(1500):
        node.advance(k, np.array([heat]))
    expected = ((heat + env) / (0.85 * 5.670374419e-8 * 16)) ** 0.25 - thermal.KELVIN
    assert node.temperature_c[0, -1] == pytest.approx(expected, abs=0.05)


def test_node_conserves_energy():
    node = _ConstantEnv.node(800.0, t=100)
    rng = np.random.default_rng(1)
    heat = rng.uniform(0, 8_000, 100)
    temps = [node.temp_k.copy()]
    for k in range(100):
        node.advance(k, heat[k : k + 1])
        temps.append(node.temp_k.copy())
    temps = np.array(temps)[:, 0]
    radiated = HEAT.radiated_w(temps[:-1])
    stored = HEAT.heat_capacity_j_k * (temps[-1] - temps[0])
    assert stored == pytest.approx(np.sum((800 + heat - radiated) * 60.0), rel=1e-9)


def test_max_heat_lands_exactly_on_the_limit():
    node = _ConstantEnv.node(900.0)
    cap = node.max_heat_w(0)
    node.advance(0, cap)
    assert node.temperature_c[0, 0] == pytest.approx(HEAT.max_temp_c)


def test_long_steps_are_refused():
    with pytest.raises(ValueError, match="too long"):
        _ConstantEnv.node(0.0, step_s=HEAT.time_constant_s())


# --- On a propagated shell ---------------------------------------------------------------


def test_environment_heat_is_infrared_only_in_eclipse(walker_track):
    env = thermal.environment_heat_w(walker_track, HEAT)
    radius = np.linalg.norm(walker_track.r_teme_km, axis=-1)
    ir = HEAT.radiator_area_m2 * thermal.earth_view_factor(radius) * 0.85 * 237
    dark = ~walker_track.sunlit
    np.testing.assert_allclose(env[dark], ir[dark], rtol=1e-5)
    # Over the day side albedo adds up to a = 0.3 of sunlight, times absorptance 0.2.
    lit = walker_track.sunlit
    assert (env[lit] >= ir[lit] * (1 - 1e-5)).all()
    max_albedo = HEAT.radiator_area_m2 * thermal.earth_view_factor(radius) * 0.2 * 0.3 * 1410
    assert (env - ir <= max_albedo + 1e-6).all()


def test_combined_model_never_exceeds_the_limit(walker_track):
    result, temps = thermal.simulate(walker_track, POWER, HEAT, 8_000)
    assert temps.temperature_c.max() <= HEAT.max_temp_c + 1e-6
    assert (result.compute_w <= 8_000 + 1e-9).all()
    # It runs as hot as it is allowed to: heat is the binding limit here.
    assert temps.temperature_c.max() == pytest.approx(HEAT.max_temp_c, abs=0.01)


def test_combined_model_energy_balance(walker_track):
    result, temps = thermal.simulate(walker_track, POWER, HEAT, 5_000)
    start = np.concatenate(
        [np.full((len(temps.temperature_c), 1), HEAT.initial_temp_c), temps.temperature_c],
        axis=1,
    )
    stored = HEAT.heat_capacity_j_k * (start[:, -1] - start[:, 0])
    flows = (temps.environment_w + temps.internal_w - temps.radiated_w).sum(axis=1)
    np.testing.assert_allclose(stored, flows * walker_track.step_s, rtol=1e-6)
    # Internal heat is the loads served plus battery losses.
    charge = np.maximum(result.battery_w, 0)
    discharge = np.maximum(-result.battery_w, 0)
    np.testing.assert_allclose(
        temps.internal_w,
        result.base_load_w + result.compute_w + 0.05 * charge + discharge * (1 / 0.95 - 1),
        atol=1e-6,
    )


def test_bigger_radiator_allows_more_compute(walker_track):
    small = thermal.ThermalSystem(radiator_area_m2=10)
    big = thermal.ThermalSystem(radiator_area_m2=25)
    r_small, _ = thermal.simulate(walker_track, POWER, small, 8_000)
    r_big, _ = thermal.simulate(walker_track, POWER, big, 8_000)
    assert r_big.compute_w.sum() > 1.2 * r_small.compute_w.sum()


def test_cools_when_compute_stops():
    track = propagate(walker_delta(1, 1, 0, 53.0, 550.0, START), START, hours=3, step_s=60)
    demand = np.full((1, len(track.t.tt)), 5_000.0)
    demand[:, 90:] = 0
    _, temps = thermal.simulate(track, POWER, HEAT, demand)
    assert temps.temperature_c[0, 150] < temps.temperature_c[0, 89] - 10


def test_hot_case_limit_and_summary(walker_track):
    result, temps = thermal.simulate(walker_track, POWER, HEAT, 5_000)
    s = thermal.resource_summary(walker_track, POWER, HEAT, result, temps)
    expected = HEAT.max_rejection_w - s.max_environment_w - POWER.base_load_w
    np.testing.assert_allclose(s.thermal_limit_w, expected)
    assert (s.sustainable_compute_w == np.minimum(s.power_limit_w, s.thermal_limit_w)).all()
    assert set(s.limited_by) <= {"energy", "battery", "charge_rate", "thermal"}
    assert (s.max_temp_c <= HEAT.max_temp_c + 1e-6).all()


def test_simulation_serves_just_under_the_combined_limit(walker_track):
    """Asking 95% of the lower of the power and hot-case thermal limits is served in full."""
    result, temps = thermal.simulate(walker_track, POWER, HEAT, 0.0)
    s = thermal.resource_summary(walker_track, POWER, HEAT, result, temps)
    target = s.sustainable_compute_w.to_numpy()[:, None]
    result, temps = thermal.simulate(walker_track, POWER, HEAT, 0.95 * target)
    s = thermal.resource_summary(walker_track, POWER, HEAT, result, temps)
    assert (s.compute_delivered_frac > 0.999).all()
