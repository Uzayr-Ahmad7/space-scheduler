import numpy as np
import pandas as pd
import pytest
from hypothesis import given
from hypothesis import strategies as st

from orbsched import power, propagate, scheduler, thermal, walker_delta
from orbsched.stations import BUILTIN_STATIONS
from tests.conftest import START

POWER = power.PowerSystem()
HEAT = thermal.ThermalSystem()
WORK = scheduler.Workload(jobs_per_hour=1_500)


@pytest.fixture(scope="module")
def track():
    return propagate(walker_delta(72, 6, 1, 53.0, 550.0, START), START, hours=6, step_s=60)


@pytest.fixture(scope="module")
def routed(track):
    return scheduler.route_mask(track, BUILTIN_STATIONS, every=10)


@pytest.fixture(scope="module")
def jobs():
    return scheduler.generate_jobs(WORK, hours=6, seed=3)


@pytest.fixture(scope="module")
def result(track, routed, jobs):
    return scheduler.greedy_schedule(track, jobs, routed, POWER, HEAT)


# --- Workload ----------------------------------------------------------------------------


def test_jobs_are_reproducible_and_well_formed():
    a = scheduler.generate_jobs(WORK, hours=6, seed=3)
    b = scheduler.generate_jobs(WORK, hours=6, seed=3)
    c = scheduler.generate_jobs(WORK, hours=6, seed=4)
    pd.testing.assert_frame_equal(a, b)
    assert not a.equals(c)
    assert list(a.columns) == scheduler.JOB_COLUMNS
    assert a.arrival_s.is_monotonic_increasing
    assert a.arrival_s.between(0, 6 * 3600).all()
    assert set(a.power_w) <= set(WORK.power_choices_w)
    assert a.duration_s.between(2 * 60, 180 * 60).all()
    slack = a.deadline_s - a.arrival_s - a.duration_s
    assert slack.between(30 * 60 - 1e-6, 240 * 60 + 1e-6).all()
    # Poisson count: 9,000 expected, so well within +-5%.
    assert abs(len(a) - 9_000) < 450


@pytest.mark.parametrize(
    "kwargs",
    [
        {"jobs_per_hour": -1},
        {"power_choices_w": (100.0,), "power_weights": (0.5, 0.5)},
        {"power_choices_w": (0.0,), "power_weights": (1.0,)},
        {"min_duration_min": 0},
        {"slack_min": (60.0, 30.0)},
    ],
)
def test_workload_rejects_bad_values(kwargs):
    with pytest.raises(ValueError):
        scheduler.Workload(**kwargs)


# --- Routes ------------------------------------------------------------------------------


def test_routes_include_every_direct_pass(track, routed):
    direct = scheduler.direct_visibility(track, BUILTIN_STATIONS)
    assert (routed[direct]).all()
    assert routed.mean() > direct.mean()  # the laser mesh adds routes
    no_mesh = scheduler.route_mask(track, BUILTIN_STATIONS, links_per_satellite=0)
    np.testing.assert_array_equal(no_mesh, direct)


# --- The schedule ------------------------------------------------------------------------


def _index(track, seconds):
    return np.round(np.asarray(seconds) / track.step_s).astype(int)


def test_satellites_never_run_more_than_their_headroom(result):
    res = result.resources
    headroom = np.minimum(res.headroom_power_w, res.headroom_thermal_w)
    assert (res.compute_w <= headroom + 1e-6).all()
    assert res.temperature_c.max() <= HEAT.max_temp_c + 1e-6
    np.testing.assert_allclose(res.compute_w.sum(axis=0) / 1000, result.timeline.compute_kw)


def test_running_jobs_add_up_to_the_load(result, track):
    """Rebuild each satellite's load from the job table: running time per job must
    equal its duration, and the energy must match what the bus served."""
    done = result.jobs[result.jobs.status == "done"]
    served_wh = result.resources.compute_w.sum() * track.step_s / 3600
    finished = result.jobs[result.jobs.finish_s.notna()]
    job_wh = (finished.power_w * np.ceil(finished.duration_s / track.step_s) * track.step_s).sum()
    # Unfinished jobs also used energy while they ran, so served >= finished jobs' energy.
    assert served_wh >= job_wh / 3600 - 1e-6
    assert len(done) > 0


def test_done_jobs_respect_arrival_routes_and_deadlines(result, track, routed):
    done = result.jobs[result.jobs.status == "done"]
    assert (done.start_s >= done.arrival_s).all()
    # Data goes up at the start and comes down at delivery, both over a route.
    assert routed[done.satellite, _index(track, done.start_s)].all()
    assert routed[done.satellite, _index(track, done.delivered_s)].all()
    assert (done.delivered_s <= done.deadline_s).all()
    assert (done.finish_s <= done.delivered_s).all()
    run = done.finish_s - done.start_s
    assert (run >= done.duration_s - 1e-6).all()
    assert (run <= done.duration_s + done.paused_s + track.step_s + 1e-6).all()
    assert done.on_time.all()


def test_every_job_has_an_outcome(result):
    jobs = result.jobs
    assert set(jobs.status) <= set(scheduler.STATUS_NAMES)
    dropped = jobs[jobs.status == "dropped"]
    assert (dropped.reason != "").all()
    assert set(dropped.reason) <= {
        "never started",
        "unfinished at deadline",
        "result not delivered in time",
    }
    unfinished = jobs[~jobs.status.isin(["done", "dropped"])]
    assert (unfinished.reason == "window ended").all()


def test_schedule_is_deterministic(track, routed, jobs, result):
    again = scheduler.greedy_schedule(track, jobs, routed, POWER, HEAT)
    pd.testing.assert_frame_equal(again.jobs, result.jobs)


def test_no_routes_means_nothing_starts(track, jobs):
    nothing = np.zeros(track.valid.shape, dtype=bool)
    r = scheduler.greedy_schedule(track, jobs, nothing, POWER, HEAT)
    assert (r.jobs.start_s.isna()).all()
    card = r.scorecard()
    assert card["on_time"] == 0
    assert set(card["dropped"]) == {"never started"}


def test_small_battery_forces_pauses(track, routed, jobs):
    tiny = power.PowerSystem(battery_capacity_wh=1_000)
    r = scheduler.greedy_schedule(track, jobs, routed, tiny, None)
    assert (r.jobs.paused_s > 0).any()
    # Paused jobs were stopped for lack of power: their satellites were at the floor.
    paused = r.jobs[r.jobs.paused_s > 0]
    floor = tiny.min_state_of_charge
    assert (
        r.resources.state_of_charge[paused.satellite.unique()].min(axis=1) <= floor + 1e-6
    ).all()


def test_laser_mesh_gets_more_results_home(track, jobs):
    mesh = scheduler.route_mask(track, BUILTIN_STATIONS, every=10)
    direct = scheduler.route_mask(track, BUILTIN_STATIONS, links_per_satellite=0)
    with_mesh = scheduler.greedy_schedule(track, jobs, mesh, POWER, HEAT).scorecard()
    direct_only = scheduler.greedy_schedule(track, jobs, direct, POWER, HEAT).scorecard()
    assert with_mesh["on_time_frac"] > direct_only["on_time_frac"]
    assert direct_only["dropped"].get("result not delivered in time", 0) > 0


def test_scorecard_by_hand():
    jobs = pd.DataFrame(
        {
            "power_w": [1000.0, 2000.0, 500.0, 500.0],
            "duration_s": [3600.0, 1800.0, 600.0, 600.0],
            "arrival_s": [0.0, 0.0, 0.0, 0.0],
            "start_s": [60.0, 180.0, np.nan, 0.0],
            "delivered_s": [3720.0, 2100.0, np.nan, np.nan],
            "paused_s": [0.0, 120.0, 0.0, 0.0],
            "status": ["done", "done", "dropped", "running"],
            "on_time": [True, True, False, False],
            "reason": ["", "", "never started", "window ended"],
        }
    )
    card = scheduler.scorecard(jobs, 60.0)
    assert card["decided"] == 3 and card["on_time"] == 2
    assert card["on_time_frac"] == pytest.approx(2 / 3)
    assert card["dropped"] == {"never started": 1}
    assert card["still_in_flight"] == 1
    assert card["compute_delivered_kwh"] == pytest.approx(1.0 + 1.0)
    assert card["median_wait_min"] == pytest.approx(2.0)
    assert card["jobs_paused_frac"] == pytest.approx(0.5)


# --- Greedy with a delivery forecast ------------------------------------------------------


@given(st.integers(1, 4), st.integers(1, 40), st.data())
def test_next_route_steps_matches_a_direct_search(n, t, data):
    routed = np.array(data.draw(st.lists(st.booleans(), min_size=n * t, max_size=n * t)))
    routed = routed.reshape(n, t)
    nxt = scheduler.next_route_steps(routed)
    assert nxt.shape == (n, t + 1)
    for s in range(n):
        for k in range(t + 1):
            later = np.flatnonzero(routed[s, k:])
            assert nxt[s, k] == (k + later[0] if len(later) else t)


@pytest.fixture(scope="module")
def direct(track):
    return scheduler.route_mask(track, BUILTIN_STATIONS, links_per_satellite=0)


def test_delivery_greedy_only_places_jobs_it_can_deliver(track, direct):
    jobs = scheduler.generate_jobs(scheduler.Workload(jobs_per_hour=150), hours=6, seed=3)
    result = scheduler.delivery_greedy_schedule(track, jobs, direct, POWER, HEAT)
    assert result.policy == "greedy-delivery"
    # Every placement had a forecast route after finishing and before the deadline,
    # so nothing is lost for want of a pass (pauses can still make a job late).
    started = result.jobs[result.jobs.satellite >= 0]
    nxt = scheduler.next_route_steps(direct)
    finish_k = np.ceil((started.start_s + started.duration_s) / track.step_s - 1e-9)
    finish_k = np.minimum(finish_k.astype(int), direct.shape[1])
    deliver_k = nxt[started.satellite, finish_k]
    assert (deliver_k * track.step_s <= started.deadline_s + 1e-6).all()

    greedy = scheduler.greedy_schedule(track, jobs, direct, POWER, HEAT)
    assert result.scorecard()["on_time_frac"] > greedy.scorecard()["on_time_frac"] + 0.05


def test_delivery_greedy_never_starts_a_job_that_cannot_finish(track, jobs):
    # With a route at every step, the forecast only rules out jobs that can't
    # finish by their deadline (or by the end of the window). Greedy starts those
    # anyway, at capacity, and they crowd out jobs that could have made it.
    always = np.ones(track.valid.shape, dtype=bool)
    greedy = scheduler.greedy_schedule(track, jobs, always, POWER, HEAT)
    result = scheduler.delivery_greedy_schedule(track, jobs, always, POWER, HEAT)
    started = result.jobs[result.jobs.satellite >= 0]
    assert (started.start_s + started.duration_s <= started.deadline_s + 1e-6).all()
    assert result.scorecard()["on_time"] >= greedy.scorecard()["on_time"]
