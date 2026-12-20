from datetime import UTC, datetime

import numpy as np
import pytest
from hypothesis import given
from hypothesis import strategies as st
from hypothesis.extra.numpy import arrays

from orbsched import geometry, power, propagate, walker_delta
from tests.conftest import START

SYSTEM = power.PowerSystem()


# --- The power system --------------------------------------------------------------------


def test_peak_array_power():
    s = power.PowerSystem(array_area_m2=10, cell_efficiency=0.3, array_losses=0.8)
    assert s.peak_array_w == pytest.approx(1361 * 10 * 0.3 * 0.8)


def test_default_limits():
    s = power.PowerSystem(battery_capacity_wh=10_000, min_state_of_charge=0.75)
    assert s.charge_limit_w == 5_000  # 0.5 C
    assert s.discharge_limit_w == 10_000  # 1 C
    assert s.usable_battery_wh == pytest.approx(2_500)


@pytest.mark.parametrize(
    "kwargs",
    [
        {"pointing": "fixed"},
        {"cell_efficiency": 0},
        {"charge_efficiency": 1.1},
        {"array_area_m2": -1},
        {"min_state_of_charge": 0.9, "initial_state_of_charge": 0.8},
        {"max_charge_w": -5},
    ],
)
def test_power_system_rejects_bad_values(kwargs):
    with pytest.raises(ValueError):
        power.PowerSystem(**kwargs)


# --- The bus simulation ------------------------------------------------------------------

N, T = 3, 40
STEP_H = 1 / 60


def _check_invariants(gen, demand, valid, system):
    r = power.simulate_bus(gen, demand, valid, STEP_H, system)
    charge = np.maximum(r.battery_w, 0.0)
    discharge = np.maximum(-r.battery_w, 0.0)
    eps = 1e-6
    # Every flow is non-negative and within its limit.
    for flow in (r.compute_w, r.shunt_w, r.base_load_w, charge, discharge):
        assert (flow >= -eps).all()
    assert (r.compute_w <= r.compute_demand_w + eps).all()
    assert (charge <= system.charge_limit_w + eps).all()
    assert (discharge <= system.discharge_limit_w + eps).all()
    assert (r.state_of_charge >= -eps).all() and (r.state_of_charge <= 1 + eps).all()
    # The bus balances at every step: what comes in goes somewhere.
    np.testing.assert_allclose(
        r.generated_w + discharge,
        r.base_load_w + r.compute_w + charge + r.shunt_w,
        atol=1e-6,
    )
    # The battery holds exactly what went in minus what came out, after losses.
    e0 = system.initial_state_of_charge * system.battery_capacity_wh
    stored = np.cumsum(
        (charge * system.charge_efficiency - discharge / system.discharge_efficiency) * STEP_H,
        axis=1,
    )
    np.testing.assert_allclose(
        r.state_of_charge * system.battery_capacity_wh, e0 + stored, atol=1e-6
    )
    # Nothing flows where the satellite has no valid state.
    assert (r.generated_w[~valid] == 0).all() and (r.battery_w[~valid] == 0).all()
    # Compute never draws on the battery once it's below the floor.
    before = np.concatenate(
        [np.full((N, 1), system.initial_state_of_charge), r.state_of_charge[:, :-1]], axis=1
    )
    below = before < system.min_state_of_charge - eps
    from_array = np.minimum(r.compute_demand_w, np.maximum(r.generated_w - r.base_load_w, 0))
    assert (r.compute_w[below] <= from_array[below] + eps).all()
    return r


@given(
    gen=arrays(float, (N, T), elements=st.floats(0, 15_000)),
    demand=arrays(float, (N, T), elements=st.floats(0, 8_000)),
    valid=arrays(bool, (N, T)),
    initial=st.floats(0.5, 1.0),
)
def test_bus_conserves_energy_and_respects_limits(gen, demand, valid, initial):
    system = power.PowerSystem(
        battery_capacity_wh=500, min_state_of_charge=0.5, initial_state_of_charge=initial
    )
    _check_invariants(gen, demand, valid, system)


def test_eclipse_drains_then_sun_recharges():
    gen = np.zeros((1, 60))
    gen[:, 30:] = 10_000
    r = power.simulate_bus(gen, 3_000, np.ones((1, 60), bool), STEP_H, SYSTEM)
    soc = r.state_of_charge[0]
    assert (np.diff(soc[:30]) < 0).all()
    assert (np.diff(soc[30:]) >= 0).all()
    # 30 minutes at 5 kW from the battery, through the discharge efficiency.
    assert soc[29] == pytest.approx(1 - 5_000 * 0.5 / 0.95 / SYSTEM.battery_capacity_wh)


def test_full_battery_shunts_the_surplus():
    gen = np.full((1, 10), 10_000.0)
    r = power.simulate_bus(gen, 1_000, np.ones((1, 10), bool), STEP_H, SYSTEM)
    assert (r.state_of_charge == 1).all()
    np.testing.assert_allclose(r.shunt_w, 10_000 - 2_000 - 1_000)


def test_compute_is_shed_before_the_bus():
    system = power.PowerSystem(
        battery_capacity_wh=1_000, min_state_of_charge=0.7, max_discharge_w=10_000
    )
    r = power.simulate_bus(np.zeros((1, 120)), 3_000, np.ones((1, 120), bool), STEP_H, system)
    assert r.compute_w[0, 0] == 3_000
    assert r.compute_w[0, -1] == 0
    # The bus keeps running below the floor, until the battery is empty.
    assert r.state_of_charge[0].min() < 0.7
    assert r.base_load_w[0, 1] == SYSTEM.base_load_w


# --- Orbit-average limits ----------------------------------------------------------------


def test_sustainable_compute_without_eclipse_is_array_minus_bus():
    watts, limit = power.sustainable_compute_w(SYSTEM, 9_000.0, 0.0, 95.0)
    assert watts == pytest.approx(9_000 - SYSTEM.base_load_w)
    assert limit == "energy"


def test_sustainable_compute_energy_balance_by_hand():
    p_sun, f_ecl = 10_000.0, 0.36
    eta = 0.95 * 0.95
    load = p_sun * 0.64 / (0.64 + 0.36 / eta)
    watts, _ = power.sustainable_compute_w(SYSTEM, p_sun, f_ecl, 95.0)
    assert watts == pytest.approx(load - SYSTEM.base_load_w)


def test_small_battery_becomes_the_limit():
    small = power.PowerSystem(battery_capacity_wh=6_000)
    watts, limit = power.sustainable_compute_w(small, 10_000.0, 0.36, 95.0)
    t_ecl_h = 0.36 * 95 / 60
    assert limit == "battery"
    assert watts == pytest.approx(small.usable_battery_wh * 0.95 / t_ecl_h - small.base_load_w)


def test_bus_alone_too_big_gives_zero_compute():
    watts, _ = power.sustainable_compute_w(power.PowerSystem(base_load_w=9_000), 9_000, 0.36, 95)
    assert watts == 0


# --- On a propagated shell ---------------------------------------------------------------


def test_single_axis_array_loses_cos_beta(walker_track):
    single = power.incidence_factor(walker_track, "single-axis")
    beta = geometry.beta_angle_deg(
        walker_track.r_teme_km, walker_track.v_teme_km_s, walker_track.sun_teme_km[None]
    )
    np.testing.assert_allclose(single, np.cos(np.radians(beta)))
    assert (power.incidence_factor(walker_track, "tracking") == 1).all()


def test_sun_distance_factor_follows_the_seasons():
    def factor(when):
        c = walker_delta(1, 1, 0, 53.0, 550.0, when)
        return power.sun_distance_factor(propagate(c, when, hours=1, step_s=600)).mean()

    assert factor(datetime(2027, 1, 3, tzinfo=UTC)) == pytest.approx(1.034, abs=0.002)
    assert factor(datetime(2027, 7, 5, tzinfo=UTC)) == pytest.approx(0.967, abs=0.002)


def test_no_power_in_eclipse(walker_track):
    gen = power.solar_power_w(walker_track, SYSTEM)
    assert (gen[~walker_track.sunlit] == 0).all()
    assert (gen[walker_track.sunlit] > 0.9 * SYSTEM.peak_array_w).all()


def test_simulation_agrees_with_orbit_average_theory(walker_track):
    """Asking a little under the sustainable compute is served in full for a day;
    asking a little over runs into curtailment wherever there are eclipses."""
    first = power.power_summary(walker_track, SYSTEM, power.simulate(walker_track, SYSTEM))
    target = first.sustainable_compute_w.to_numpy()[:, None]

    under = power.simulate(walker_track, SYSTEM, 0.97 * target)
    s_under = power.power_summary(walker_track, SYSTEM, under)
    assert (s_under.compute_delivered_frac > 0.999).all()

    over = power.simulate(walker_track, SYSTEM, 1.1 * target)
    s_over = power.power_summary(walker_track, SYSTEM, over)
    eclipsed = s_over.eclipse_fraction > 0.1
    assert eclipsed.any()
    assert (s_over.compute_delivered_frac[eclipsed] < 0.999).all()


def test_power_summary_columns(walker_track):
    result = power.simulate(walker_track, SYSTEM, 4_000)
    summary = power.power_summary(walker_track, SYSTEM, result)
    assert len(summary) == len(walker_track.constellation)
    assert summary.period_min.between(95, 97).all()  # 550 km
    assert (summary.min_state_of_charge <= summary.end_state_of_charge + 1e-9).all()
    assert (summary.base_load_shortfall_wh >= -1e-6).all()
    assert set(summary.limited_by) <= {"energy", "battery", "charge_rate"}


def test_invalid_samples_hold_charge():
    track = propagate(walker_delta(2, 1, 0, 53.0, 550.0, START), START, hours=2, step_s=60)
    track.valid[0, 30:60] = False
    result = power.simulate(track, SYSTEM, 3_000)
    soc = result.state_of_charge[0]
    assert (soc[30:60] == soc[29]).all()
    summary = power.power_summary(track, SYSTEM, result)
    assert summary.valid_fraction[0] < 1
