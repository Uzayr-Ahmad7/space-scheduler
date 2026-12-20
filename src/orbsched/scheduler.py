"""Compute jobs and a greedy scheduler that runs them on the constellation.

A job arrives at a time, needs a fixed compute power for a fixed run time, and
must be finished and its result back on the ground by a deadline. The
scheduler steps through time with the real physics from milestones 2 and 3:

1. **Routes.** A satellite can take a job, or hand back a result, only while it
   has a route to a ground station: a direct pass or the laser mesh. Data moves
   instantly once a route exists (no link bandwidth yet).
2. **Headroom.** At each step every satellite has a compute headroom: the
   lower of what its bus can power (array, then battery above its floor) and
   what its radiator can shed without passing its temperature limit.
3. **Greedy policy.** Waiting jobs are taken earliest deadline first, each
   placed on the routed satellite with the most spare headroom. A placed job
   stays on its satellite. When headroom falls below the load already running
   (an eclipse, a hot radiator), the most recently started jobs are paused
   until it recovers.
4. **Physics.** The load actually run is stepped through the battery and
   radiator models, so a schedule can never cheat on charge or temperature.

The greedy policy only looks at the present. It will happily start a job just
before an eclipse; that is the baseline an optimising scheduler should beat.
``DeliveryGreedyPolicy`` adds one forecast, the next route to the ground, and
the CP-SAT policy (``orbsched.cpsat``) plans ahead in full; both plug into the
same ``run_schedule`` loop.
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np
import pandas as pd

from orbsched import links, power, thermal
from orbsched.propagate import OrbitTrack
from orbsched.stations import Station

# --- Jobs -------------------------------------------------------------------------------


@dataclass(frozen=True)
class Workload:
    """A synthetic stream of jobs.

    Arrivals are a Poisson process. Each job draws a power from
    ``power_choices_w`` (an inference batch on one accelerator up to a
    training shard on several), a run time from a lognormal around
    ``median_duration_min``, and a deadline ``slack`` after the earliest it
    could finish.
    """

    jobs_per_hour: float = 200.0
    power_choices_w: tuple[float, ...] = (500.0, 1_000.0, 2_000.0, 4_000.0)
    power_weights: tuple[float, ...] = (0.4, 0.3, 0.2, 0.1)
    median_duration_min: float = 20.0
    duration_sigma: float = 0.6
    min_duration_min: float = 2.0
    max_duration_min: float = 180.0
    slack_min: tuple[float, float] = (30.0, 240.0)

    def __post_init__(self) -> None:
        if self.jobs_per_hour < 0:
            raise ValueError("jobs_per_hour must not be negative")
        if len(self.power_choices_w) != len(self.power_weights) or not self.power_choices_w:
            raise ValueError("power_choices_w and power_weights must match and not be empty")
        if min(self.power_choices_w) <= 0 or min(self.power_weights) < 0:
            raise ValueError("job powers must be positive and weights non-negative")
        if not 0 < self.min_duration_min <= self.max_duration_min:
            raise ValueError("need 0 < min_duration_min <= max_duration_min")
        if not 0 <= self.slack_min[0] <= self.slack_min[1]:
            raise ValueError("slack_min must be (low, high) with 0 <= low <= high")


JOB_COLUMNS = ["job_id", "arrival_s", "power_w", "duration_s", "deadline_s"]


def generate_jobs(workload: Workload, hours: float, seed: int = 0) -> pd.DataFrame:
    """Draw jobs arriving over ``[0, hours)``; the same seed gives the same jobs."""
    rng = np.random.default_rng(seed)
    n = rng.poisson(workload.jobs_per_hour * hours)
    arrival = np.sort(rng.uniform(0.0, hours * 3600.0, n))
    weights = np.asarray(workload.power_weights, dtype=float)
    power_w = rng.choice(workload.power_choices_w, size=n, p=weights / weights.sum())
    duration_min = np.clip(
        workload.median_duration_min * np.exp(rng.normal(0.0, workload.duration_sigma, n)),
        workload.min_duration_min,
        workload.max_duration_min,
    )
    slack_min = rng.uniform(*workload.slack_min, n)
    duration_s = duration_min * 60.0
    return pd.DataFrame(
        {
            "job_id": np.arange(n),
            "arrival_s": arrival,
            "power_w": power_w,
            "duration_s": duration_s,
            "deadline_s": arrival + duration_s + slack_min * 60.0,
        }
    )


# --- Routes -----------------------------------------------------------------------------


def direct_visibility(track: OrbitTrack, stations: Sequence[Station]) -> np.ndarray:
    """(N, T) True where a satellite is above some station's elevation mask."""
    seen = np.zeros(track.valid.shape, dtype=bool)
    for st in stations:
        elevation, _ = links.station_visibility(track, st)
        seen |= elevation >= st.min_elevation_deg
    return seen & track.valid


def route_mask(
    track: OrbitTrack,
    stations: Sequence[Station],
    every: int = 10,
    **link_options,
) -> np.ndarray:
    """(N, T) True where a satellite has a route to the ground.

    Direct passes are checked at every step. Routes through the laser mesh come
    from a network snapshot every ``every`` steps and are held in between:
    rebuilding the mesh is the expensive part of a run on a large constellation,
    and a satellite deep in the mesh keeps some route as the network shifts.
    """
    routed = direct_visibility(track, stations)
    if link_options.get("links_per_satellite", links.DEFAULT_ISL_LINKS) == 0:
        return routed
    n, t = track.valid.shape
    for k in range(0, t, every):
        snap = links.snapshot(track, k, stations, **link_options)
        routed[:, k : k + every] |= (snap.hops_to_ground >= 2)[:, None]
    return routed & track.valid


# --- Resources, stepped one time step at a time -------------------------------------------


class ResourceStepper:
    """The power bus and radiator of every satellite, advanced one step at a time."""

    def __init__(
        self,
        track: OrbitTrack,
        power_system: power.PowerSystem,
        thermal_system: thermal.ThermalSystem | None,
    ):
        self.power_system = power_system
        self.valid = track.valid
        self.step_h = track.step_s / 3600.0
        self.generated_w = power.solar_power_w(track, power_system)
        n, t = self.valid.shape
        self.energy = np.full(
            n, power_system.initial_state_of_charge * power_system.battery_capacity_wh
        )
        self.node = (
            None
            if thermal_system is None
            else thermal.RadiatorNode(
                thermal_system,
                thermal.environment_heat_w(track, thermal_system),
                track.valid,
                track.step_s,
            )
        )
        self.state_of_charge = np.zeros((n, t))
        self.compute_w = np.zeros((n, t))
        self.headroom_power_w = np.zeros((n, t))
        self.headroom_thermal_w = np.full((n, t), np.inf)
        self._zero = np.zeros(n)

    def _inputs(self, k: int):
        valid = self.valid[:, k]
        g = np.where(valid, self.generated_w[:, k], 0.0)
        b = np.where(valid, self.power_system.base_load_w, 0.0)
        return g, b

    def headroom_w(self, k: int) -> np.ndarray:
        """Compute power each satellite could run during step ``k``."""
        ps = self.power_system
        g, b = self._inputs(k)
        big = np.full(len(g), np.inf)
        by_power, *_ = power._bus_step(self.energy, g, b, big, ps, self.step_h)
        self.headroom_power_w[:, k] = by_power
        headroom = by_power
        if self.node is not None:
            c0, ch0, dis0, sh0, _ = power._bus_step(self.energy, g, b, self._zero, ps, self.step_h)
            heat0 = power.bus_heat_w(ps, g + dis0 - ch0 - sh0 - c0, c0, ch0, dis0)
            by_heat = np.maximum(self.node.max_heat_w(k) - heat0, 0.0) * ps.discharge_efficiency
            self.headroom_thermal_w[:, k] = by_heat
            headroom = np.minimum(headroom, by_heat)
        return np.where(self.valid[:, k], headroom, 0.0)

    def step(self, k: int, compute_w: np.ndarray) -> np.ndarray:
        """Run ``compute_w`` on each satellite for step ``k``; returns what was served."""
        ps = self.power_system
        g, b = self._inputs(k)
        w = np.where(self.valid[:, k], compute_w, 0.0)
        c, ch, dis, sh, self.energy = power._bus_step(self.energy, g, b, w, ps, self.step_h)
        if self.node is not None:
            self.node.advance(k, power.bus_heat_w(ps, g + dis - ch - sh - c, c, ch, dis))
        self.compute_w[:, k] = c
        self.state_of_charge[:, k] = (
            self.energy / ps.battery_capacity_wh if ps.battery_capacity_wh > 0 else 0.0
        )
        return c

    @property
    def temperature_c(self) -> np.ndarray | None:
        return None if self.node is None else self.node.temperature_c


# --- The greedy scheduler ---------------------------------------------------------------

WAITING, RUNNING, PAUSED, AWAITING_DOWNLINK, DONE, DROPPED = range(6)
STATUS_NAMES = ["waiting", "running", "paused", "awaiting downlink", "done", "dropped"]


@dataclass
class ScheduleResult:
    """What happened to every job, and the fleet's state at every step."""

    jobs: pd.DataFrame
    timeline: pd.DataFrame
    resources: ResourceStepper
    routed: np.ndarray
    policy: str = "greedy"

    def scorecard(self) -> dict:
        return scorecard(self.jobs, self.resources.step_h * 3600.0)


class GreedyPolicy:
    """Earliest deadline first, each job on the routed satellite with the most room now."""

    name = "greedy"

    def place(self, sim: SimState, k: int, queue: np.ndarray, spare: np.ndarray):
        for j in queue:
            s = int(np.argmax(spare))
            if spare[s] + 1e-9 < sim.job_power[j]:
                continue  # nothing can take it now; a smaller job may still fit
            spare[s] -= sim.job_power[j]
            yield j, s


class DeliveryGreedyPolicy:
    """Greedy, but only onto satellites that can send the result down in time.

    The same earliest-deadline-first order and "most room now" choice as
    ``GreedyPolicy``, with one forecast added: a satellite qualifies only if
    its next route to the ground after the job would finish comes before the
    job's deadline. Orbits are predictable, so this is a lookup, not a guess.
    It's the cheapest fix for the greedy policy's main failure without laser
    links, and the baseline that shows what a full planner adds beyond it.
    """

    name = "greedy-delivery"

    def __init__(self) -> None:
        self._next_route: np.ndarray | None = None

    def place(self, sim: SimState, k: int, queue: np.ndarray, spare: np.ndarray):
        if self._next_route is None:
            self._next_route = next_route_steps(sim.routed)
        step_s, n_t = sim.track.step_s, sim.routed.shape[1]
        now = k * step_s
        for j in queue:
            fits = np.flatnonzero(spare + 1e-9 >= sim.job_power[j])
            if len(fits) == 0:
                continue  # nothing can take it now; a smaller job may still fit
            finish_k = min(n_t, math.ceil((now + sim.remaining[j]) / step_s - 1e-9))
            deliver_k = self._next_route[fits, finish_k]
            ok = fits[(deliver_k < n_t) & (deliver_k * step_s <= sim.deadline[j] + 1e-9)]
            if len(ok) == 0:
                continue  # leave it waiting: a later pass may still work
            s = int(ok[np.argmax(spare[ok])])
            spare[s] -= sim.job_power[j]
            yield j, s


def next_route_steps(routed: np.ndarray) -> np.ndarray:
    """``out[s, k]``: the first step at or after ``k`` when satellite ``s`` has a
    route to the ground, or the number of steps if it never does again. One extra
    column (``k`` = number of steps) holds that sentinel, so jobs finishing at the
    very end of the window can be looked up too."""
    n, t = routed.shape
    out = np.full((n, t + 1), t, dtype=np.int32)
    for k in range(t - 1, -1, -1):
        out[:, k] = np.where(routed[:, k], k, out[:, k + 1])
    return out


@dataclass
class SimState:
    """What a policy can see when it decides: the track, routes, resources and jobs."""

    track: OrbitTrack
    routed: np.ndarray
    resources: ResourceStepper
    arrival: np.ndarray
    deadline: np.ndarray
    job_power: np.ndarray
    remaining: np.ndarray
    status: np.ndarray
    sat: np.ndarray


def greedy_schedule(
    track: OrbitTrack,
    jobs: pd.DataFrame,
    routed: np.ndarray,
    power_system: power.PowerSystem,
    thermal_system: thermal.ThermalSystem | None = None,
) -> ScheduleResult:
    """Run the greedy policy (see the module docstring) over the whole track."""
    return run_schedule(track, jobs, routed, power_system, thermal_system, GreedyPolicy())


def delivery_greedy_schedule(
    track: OrbitTrack,
    jobs: pd.DataFrame,
    routed: np.ndarray,
    power_system: power.PowerSystem,
    thermal_system: thermal.ThermalSystem | None = None,
) -> ScheduleResult:
    """Run greedy with the delivery forecast (``DeliveryGreedyPolicy``)."""
    return run_schedule(track, jobs, routed, power_system, thermal_system, DeliveryGreedyPolicy())


def run_schedule(
    track: OrbitTrack,
    jobs: pd.DataFrame,
    routed: np.ndarray,
    power_system: power.PowerSystem,
    thermal_system: thermal.ThermalSystem | None,
    policy,
) -> ScheduleResult:
    """Step through time, letting ``policy`` place waiting jobs, and score the result.

    Everything except the choice of where and when to start a job is shared,
    so policies are compared on identical physics and rules. ``policy.place``
    gets the simulation state, the step, the waiting jobs (earliest deadline
    first) and each satellite's spare compute (minus infinity where it has no
    route); it yields ``(job, satellite)`` pairs to start now, and must keep
    each satellite's total within its spare compute.
    """
    step_s = track.step_s
    n_sat, n_t = track.valid.shape
    res = ResourceStepper(track, power_system, thermal_system)
    t_s = np.arange(n_t) * step_s

    m = len(jobs)
    arrival = jobs.arrival_s.to_numpy(float)
    deadline = jobs.deadline_s.to_numpy(float)
    job_power = jobs.power_w.to_numpy(float)
    remaining = jobs.duration_s.to_numpy(float).copy()
    status = np.full(m, WAITING)
    sat = np.full(m, -1)
    start = np.full(m, np.nan)
    finish = np.full(m, np.nan)
    delivered = np.full(m, np.nan)
    paused_s = np.zeros(m)
    reason = np.full(m, "", dtype=object)
    started_order = np.full(m, -1)  # placement sequence, to pause the newest first
    order_counter = 0
    by_deadline = np.argsort(deadline, kind="stable")
    sim = SimState(track, routed, res, arrival, deadline, job_power, remaining, status, sat)

    rows = []
    for k in range(n_t):
        now = t_s[k]
        end = now + step_s
        headroom = res.headroom_w(k)

        # Results waiting for a route go down as soon as one exists.
        waiting_down = np.flatnonzero(status == AWAITING_DOWNLINK)
        if len(waiting_down):
            ok = routed[sat[waiting_down], k] & (now <= deadline[waiting_down])
            delivered[waiting_down[ok]] = now
            status[waiting_down[ok]] = DONE

        # Anything that can no longer meet its deadline is dropped.
        live = np.isin(status, (WAITING, RUNNING, PAUSED))
        late = live & (now + remaining > deadline + 1e-9)
        for j in np.flatnonzero(late):
            reason[j] = "never started" if status[j] == WAITING else "unfinished at deadline"
            status[j] = DROPPED
        overdue = (status == AWAITING_DOWNLINK) & (now > deadline)
        reason[overdue] = "result not delivered in time"
        status[overdue] = DROPPED

        # Jobs already placed: run what fits, pause the newest that don't.
        placed = np.flatnonzero(np.isin(status, (RUNNING, PAUSED)))
        load = np.zeros(n_sat)
        if len(placed):
            placed = placed[np.argsort(started_order[placed], kind="stable")]
            for j in placed:
                s = sat[j]
                if load[s] + job_power[j] <= headroom[s] + 1e-9:
                    load[s] += job_power[j]
                    status[j] = RUNNING
                else:
                    status[j] = PAUSED

        # New jobs: the policy decides which start now, and where.
        spare = np.where(routed[:, k], headroom - load, -np.inf)
        queue = by_deadline[(status[by_deadline] == WAITING) & (arrival[by_deadline] <= now)]
        for j, s in policy.place(sim, k, queue, spare.copy()):
            if (
                status[j] != WAITING
                or not routed[s, k]
                or load[s] + job_power[j] > headroom[s] + 1e-6
            ):
                raise RuntimeError(f"policy {policy.name!r} made an invalid placement")
            sat[j], start[j], status[j] = s, now, RUNNING
            started_order[j], order_counter = order_counter, order_counter + 1
            load[s] += job_power[j]

        served = res.step(k, load)
        running = np.flatnonzero(status == RUNNING)
        remaining[running] -= step_s
        paused_s[status == PAUSED] += step_s
        finished = running[remaining[running] <= 1e-9]
        finish[finished] = end
        status[finished] = AWAITING_DOWNLINK

        rows.append(
            {
                "time_s": now,
                "waiting": int(((status == WAITING) & (arrival <= now)).sum()),
                "running": len(running),
                "paused": int((status == PAUSED).sum()),
                "done": int((status == DONE).sum()),
                "dropped": int((status == DROPPED).sum()),
                "compute_kw": served.sum() / 1000.0,
                "busy_satellites": int((served > 0).sum()),
                "routed_satellites": int(routed[:, k].sum()),
            }
        )

    # Results finished in the last step get one last chance at the final route state.
    last = np.flatnonzero(status == AWAITING_DOWNLINK)
    reason[last] = "window ended"
    left = np.isin(status, (WAITING, RUNNING, PAUSED))
    reason[left] = "window ended"

    out = jobs.copy()
    out["satellite"] = sat
    out["satellite_name"] = [track.constellation.names[s] if s >= 0 else "" for s in sat]
    out["start_s"] = start
    out["finish_s"] = finish
    out["delivered_s"] = delivered
    out["paused_s"] = paused_s
    out["status"] = [STATUS_NAMES[s] for s in status]
    out["on_time"] = status == DONE
    out["reason"] = reason
    return ScheduleResult(out, pd.DataFrame(rows), res, routed, policy.name)


def scorecard(jobs: pd.DataFrame, step_s: float) -> dict:
    """The numbers any scheduler is compared on."""
    # Jobs still in flight when the window closed are neither a success nor a failure.
    decided = jobs[jobs.reason != "window ended"]
    done = decided[decided.on_time]
    n = len(decided)
    energy_kwh = float((done.power_w * done.duration_s).sum() / 3.6e6)
    drops = decided[decided.status == "dropped"].reason.value_counts()
    wait = done.start_s - done.arrival_s
    turnaround = done.delivered_s - done.arrival_s
    return {
        "jobs": int(len(jobs)),
        "decided": int(n),
        "on_time": int(len(done)),
        "on_time_frac": float(len(done) / n) if n else float("nan"),
        "dropped": {str(k): int(v) for k, v in drops.items()},
        "still_in_flight": int(len(jobs) - n),
        "compute_delivered_kwh": energy_kwh,
        "median_wait_min": float(np.median(wait) / 60) if len(done) else float("nan"),
        "p95_wait_min": float(np.percentile(wait, 95) / 60) if len(done) else float("nan"),
        "median_turnaround_min": float(np.median(turnaround) / 60) if len(done) else float("nan"),
        "jobs_paused_frac": float((done.paused_s > 0).mean()) if len(done) else float("nan"),
        "step_s": float(step_s),
    }
