"""Tests for the CP-SAT scheduler. Skipped when OR-Tools isn't installed."""

import numpy as np
import pytest

from orbsched import power, propagate, scheduler, thermal, walker_delta
from orbsched.stations import BUILTIN_STATIONS
from tests.conftest import START

pytest.importorskip("ortools")
from orbsched import cpsat  # noqa: E402

POWER = power.PowerSystem()
HEAT = thermal.ThermalSystem()
FAST = cpsat.CpSatSettings(time_limit_s=2.0, workers=2)


@pytest.fixture(scope="module")
def track():
    return propagate(walker_delta(36, 6, 1, 53.0, 550.0, START), START, hours=3, step_s=60)


@pytest.fixture(scope="module")
def direct(track):
    # No laser links: a satellite can only upload and deliver over a ground station.
    return scheduler.route_mask(track, BUILTIN_STATIONS, links_per_satellite=0)


@pytest.fixture(scope="module")
def jobs():
    return scheduler.generate_jobs(scheduler.Workload(jobs_per_hour=80), hours=3, seed=5)


@pytest.fixture(scope="module")
def result(track, direct, jobs):
    return cpsat.cpsat_schedule(track, jobs, direct, POWER, HEAT, FAST)


def test_available_reports_ortools():
    assert cpsat.available()


@pytest.mark.parametrize(
    "kwargs",
    [
        {"slot_s": 0},
        {"horizon_s": 100, "slot_s": 300},
        {"replan_s": 0},
        {"start_slots": 0},
        {"candidates": 0},
        {"max_jobs": 0},
        {"time_limit_s": 0},
        {"workers": 0},
    ],
)
def test_settings_validation(kwargs):
    with pytest.raises(ValueError):
        cpsat.CpSatSettings(**kwargs)


def test_no_plan_is_ever_infeasible(result):
    # "Plan nothing" is always feasible by construction, so the solver should never
    # prove a plan infeasible; that would mean the model and the bus disagree.
    statuses = {s["status"] for s in result.solves}
    assert "INFEASIBLE" not in statuses
    assert "MODEL_INVALID" not in statuses
    # One plan every replan_s, on the dot.
    n_steps = result.routed.shape[1]  # 181: both ends of the 3 h window
    assert len(result.solves) == (n_steps - 1) * 60 // FAST.replan_s + 1
    gaps = np.diff([s["time_s"] for s in result.solves])
    np.testing.assert_allclose(gaps, FAST.replan_s, atol=1e-3)
    assert result.policy == "cpsat"


def test_resources_respect_headroom_and_limits(result):
    # run_schedule rejects any placement over headroom; check the physical side too.
    r = result.resources
    assert np.all(r.temperature_c <= HEAT.max_temp_c + 1e-6)
    soc = r.state_of_charge
    assert np.all(soc >= -1e-9) and np.all(soc <= 1 + 1e-9)
    assert np.all(r.compute_w >= -1e-9)


def test_jobs_start_and_deliver_over_a_route_and_on_time(result, direct, track):
    jobs = result.jobs
    started = jobs[jobs.satellite >= 0]
    k_start = np.rint(started.start_s / track.step_s).astype(int)
    assert direct[started.satellite, k_start].all()
    done = jobs[jobs.on_time]
    k_done = np.rint(done.delivered_s / track.step_s).astype(int)
    assert direct[done.satellite, k_done].all()
    assert (done.delivered_s <= done.deadline_s + 1e-6).all()
    assert result.scorecard()["on_time"] == len(done)


def test_cpsat_beats_greedy_when_contacts_are_scarce(track, direct, jobs, result):
    greedy = scheduler.greedy_schedule(track, jobs, direct, POWER, HEAT)
    assert result.scorecard()["on_time_frac"] > greedy.scorecard()["on_time_frac"]


def test_backfill_leaves_reserved_satellites_alone(track, direct, jobs):
    policy = cpsat.CpSatPolicy(POWER, HEAT, FAST)
    # Reserve satellite 0 for a job that's not in the queue, then backfill the rest.
    policy.plan = {10**6: (0, 1e9)}
    m = len(jobs)
    sim = scheduler.SimState(
        track=track,
        routed=direct,
        resources=scheduler.ResourceStepper(track, POWER, HEAT),
        arrival=jobs.arrival_s.to_numpy(float),
        deadline=jobs.deadline_s.to_numpy(float),
        job_power=jobs.power_w.to_numpy(float),
        remaining=jobs.duration_s.to_numpy(float).copy(),
        status=np.full(m, scheduler.WAITING),
        sat=np.full(m, -1),
    )
    policy._prepare(sim)
    k = int(np.flatnonzero(direct.any(axis=0))[0])
    queue = np.flatnonzero(jobs.arrival_s.to_numpy() <= k * track.step_s + 3600)
    spare = np.full(direct.shape[0], 10_000.0)
    placed = list(policy._backfill(sim, k, queue, spare))
    assert placed, "expected some jobs to be backfilled"
    assert all(s != 0 for _, s in placed)
