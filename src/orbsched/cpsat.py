"""A look-ahead scheduler: a rolling-horizon plan solved with OR-Tools CP-SAT.

Every ``replan_s`` seconds the policy builds a small optimisation model over
the next ``horizon_s`` seconds, in slots of ``slot_s``:

- **Decisions.** For each waiting job, a yes/no choice of starting it on one
  of a few candidate satellites, in one of the first ``start_slots`` slots.
  Choosing nothing is allowed: a job that can't be done well is deferred to
  the next plan, or never started (admission control).
- **Routes.** A choice is only offered if the satellite has a route to the
  ground at the start (to upload) and again after the job finishes, before
  its deadline (to deliver). Orbits are predictable, so these are forecasts,
  not guesses.
- **Battery.** Each candidate satellite's battery is tracked slot by slot,
  using its forecast sunlight and eclipses: charge in, discharge out, with
  efficiencies, rate limits and capacity. New jobs may not take it below its
  floor.
- **Heat.** In each slot the compute on a satellite may not exceed what its
  radiator can shed at its temperature limit in that slot's environment.
- **Objective.** Start as many jobs as possible, tighter deadlines first, and
  sooner rather than later.

The plan is then carried out by the same simulator as the greedy policy, so
the real battery and radiator have the final say: a planned job only starts
if it actually fits at that moment.

The model is deliberately simplified: slot-average power, efficiencies as
fixed ratios, and the radiator's steady state instead of its thermal mass.
Its job is to see eclipses and passes coming, not to replace the physics.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np

from orbsched import power, thermal
from orbsched.scheduler import PAUSED, RUNNING, SimState

try:
    from ortools.sat.python import cp_model
except ImportError:  # pragma: no cover - exercised only without the optional extra
    cp_model = None

POWER_UNIT_W = 10.0  # CP-SAT works in integers: powers in tens of watts


def available() -> bool:
    """True when OR-Tools is installed (``pip install -e ".[cpsat]"``)."""
    return cp_model is not None


@dataclass
class CpSatSettings:
    slot_s: float = 300.0
    horizon_s: float = 7200.0
    replan_s: float = 300.0
    start_slots: int = 2
    candidates: int = 4
    max_jobs: int = 1000
    backfill: bool = True
    time_limit_s: float = 5.0
    workers: int = 8
    seed: int = 0

    def __post_init__(self) -> None:
        if self.slot_s <= 0 or self.horizon_s < self.slot_s or self.replan_s <= 0:
            raise ValueError("need slot_s > 0, horizon_s >= slot_s and replan_s > 0")
        if self.start_slots < 1 or self.candidates < 1 or self.max_jobs < 1:
            raise ValueError("start_slots, candidates and max_jobs must be at least 1")
        if self.time_limit_s <= 0 or self.workers < 1:
            raise ValueError("time_limit_s must be positive and workers at least 1")


class CpSatPolicy:
    """Rolling-horizon CP-SAT planning; see the module docstring."""

    name = "cpsat"

    def __init__(
        self,
        power_system: power.PowerSystem,
        thermal_system: thermal.ThermalSystem | None,
        settings: CpSatSettings | None = None,
    ):
        if not available():
            raise RuntimeError(
                'CP-SAT needs OR-Tools: pip install -e ".[cpsat]" (or pip install ortools)'
            )
        self.power_system = power_system
        self.thermal_system = thermal_system
        self.settings = settings or CpSatSettings()
        self.plan: dict[int, tuple[int, float]] = {}
        self.last_plan_s = -math.inf
        self.solves: list[dict] = []
        self._next_route = None
        self._environment = None

    # --- Forecasts, computed once per run -------------------------------------------------

    def _prepare(self, sim: SimState) -> None:
        routed = sim.routed
        n, t = routed.shape
        # next_route[s, k]: first step >= k with a route, or t if none.
        nxt = np.full((n, t + 1), t, dtype=np.int32)
        for k in range(t - 1, -1, -1):
            nxt[:, k] = np.where(routed[:, k], k, nxt[:, k + 1])
        self._next_route = nxt
        if self.thermal_system is not None:
            self._environment = thermal.environment_heat_w(sim.track, self.thermal_system)

    # --- The policy interface -------------------------------------------------------------

    def place(self, sim: SimState, k: int, queue: np.ndarray, spare: np.ndarray):
        if self._next_route is None:
            self._prepare(sim)
        now = k * sim.track.step_s
        # Half a step of tolerance: track steps are float32 times, so 5 x "60 s" can
        # come to 299.9999 s and would otherwise push every replan one step late.
        if now - self.last_plan_s >= self.settings.replan_s - 0.5 * sim.track.step_s:
            self.plan = self._solve(sim, k, queue)
            self.last_plan_s = now
        started = set()
        for j in queue:
            planned = self.plan.get(int(j))
            if planned is None:
                continue
            s, when = planned
            if when <= now + 1e-9 and spare[s] + 1e-9 >= sim.job_power[j]:
                spare[s] -= sim.job_power[j]
                del self.plan[int(j)]
                started.add(int(j))
                yield int(j), s
        if self.settings.backfill:
            rest = np.array([j for j in queue if int(j) not in started], dtype=int)
            yield from self._backfill(sim, k, rest, spare)

    def _backfill(self, sim: SimState, k: int, queue: np.ndarray, spare: np.ndarray):
        """Between plans, start unplanned jobs on satellites the plan isn't using.

        The same idea as backfilling on HPC clusters: idle capacity is handed to
        waiting work as long as it doesn't touch reserved capacity. Here a
        satellite with planned jobs still to start is left alone, and a job is
        only backfilled where its result can be delivered by its deadline.
        """
        reserved = {s for s, _ in self.plan.values()}
        free = spare.copy()
        if reserved:
            free[list(reserved)] = -np.inf
        step_s, n_t = sim.track.step_s, sim.routed.shape[1]
        now = k * step_s
        for j in queue:
            if int(j) in self.plan:
                continue
            p = sim.job_power[j]
            fits = np.flatnonzero(free + 1e-9 >= p)
            if len(fits) == 0:
                break
            finish_k = min(n_t, math.ceil((now + sim.remaining[j]) / step_s - 1e-9))
            deliver_k = self._next_route[fits, finish_k]
            ok = fits[(deliver_k < n_t) & (deliver_k * step_s <= sim.deadline[j] + 1e-9)]
            if len(ok) == 0:
                continue
            s = int(ok[np.argmax(free[ok])])
            free[s] -= p
            spare[s] -= p
            yield int(j), s

    # --- Building and solving one plan ----------------------------------------------------

    def _solve(self, sim: SimState, k: int, queue: np.ndarray) -> dict[int, tuple[int, float]]:
        cfg, ps = self.settings, self.power_system
        track, routed = sim.track, sim.routed
        step_s = track.step_s
        n_sat, n_t = routed.shape
        per_slot = max(1, round(cfg.slot_s / step_s))
        slot_s = per_slot * step_s
        n_slots = max(1, min(round(cfg.horizon_s / slot_s), math.ceil((n_t - k) / per_slot)))
        now = k * step_s
        # Plan the most urgent jobs that can still make their deadline; the rest wait.
        queue = queue[now + sim.remaining[queue] <= sim.deadline[queue]][: cfg.max_jobs]
        if len(queue) == 0:
            self.solves.append({"time_s": now, "jobs": 0, "planned": 0, "status": "empty"})
            return {}

        slot_steps = [
            np.arange(k + i * per_slot, min(k + (i + 1) * per_slot, n_t)) for i in range(n_slots)
        ]
        valid_now = track.valid[:, k]

        # Committed load: jobs already placed keep running until they finish.
        placed = np.flatnonzero(np.isin(sim.status, (RUNNING, PAUSED)))
        base_load = np.zeros((n_sat, n_slots))
        for j in placed:
            slots = min(n_slots, math.ceil(sim.remaining[j] / slot_s))
            base_load[sim.sat[j], :slots] += sim.job_power[j]

        # Rank satellites by the energy they can spare over the horizon.
        gen = np.stack([sim.resources.generated_w[:, st].mean(axis=1) for st in slot_steps], 1)
        bus = ps.base_load_w
        surplus = gen - bus - base_load
        budget = (
            sim.resources.energy
            - ps.min_state_of_charge * ps.battery_capacity_wh
            + np.where(
                surplus > 0, surplus * ps.charge_efficiency, surplus / ps.discharge_efficiency
            ).sum(axis=1)
            * slot_s
            / 3600.0
        )
        # Only satellites that can take a job's data in one of the start slots qualify.
        start_steps = [k + tau * per_slot for tau in range(min(cfg.start_slots, n_slots))]
        start_steps = [st for st in start_steps if st < n_t]
        eligible = np.flatnonzero(valid_now & routed[:, start_steps].any(axis=1))
        if len(eligible) == 0:
            return {}
        ranked = eligible[np.argsort(-budget[eligible], kind="stable")]

        # Candidate (job, satellite, start slot) choices that can meet upload and delivery.
        choices = []
        nxt = self._next_route
        for i, j in enumerate(queue):
            p, dur, dl = sim.job_power[j], sim.remaining[j], sim.deadline[j]
            cands = ranked[(i * cfg.candidates + np.arange(cfg.candidates)) % len(ranked)]
            cands = np.unique(cands)
            for tau in range(min(cfg.start_slots, n_slots)):
                start_k = k + tau * per_slot
                if start_k >= n_t:
                    break
                start_t = start_k * step_s
                finish_t = start_t + dur
                if finish_t > dl:
                    continue
                finish_k = min(n_t, math.ceil(finish_t / step_s - 1e-9))
                ok = routed[cands, start_k]
                deliver_k = nxt[cands, finish_k]
                ok &= (deliver_k < n_t) & (deliver_k * step_s <= dl + 1e-9)
                for s in cands[ok]:
                    choices.append((int(j), int(s), tau))
        if not choices:
            self.solves.append({"time_s": now, "jobs": len(queue), "planned": 0, "status": "none"})
            return {}

        sats = np.unique([c[1] for c in choices])
        index = {int(s): i for i, s in enumerate(sats)}
        model = cp_model.CpModel()
        unit = POWER_UNIT_W
        energy_unit_wh = unit * slot_s / 3600.0

        x = [model.NewBoolVar(f"x{c}") for c in range(len(choices))]
        by_job: dict[int, list[int]] = {}
        load_terms = [[[] for _ in range(n_slots)] for _ in sats]
        for c, (j, s, tau) in enumerate(choices):
            by_job.setdefault(j, []).append(c)
            occupy = min(n_slots, tau + math.ceil(sim.remaining[j] / slot_s))
            p = int(math.ceil(sim.job_power[j] / unit))
            for slot in range(tau, occupy):
                load_terms[index[s]][slot].append((p, x[c]))
        for cs in by_job.values():
            model.AddAtMostOne(x[c] for c in cs)

        eta_c = math.floor(1000 * ps.charge_efficiency)
        inv_eta_d = math.ceil(1000 / ps.discharge_efficiency)
        cap_units = int(ps.battery_capacity_wh / energy_unit_wh)
        floor_units = ps.min_state_of_charge * ps.battery_capacity_wh / energy_unit_wh
        charge_max = int(ps.charge_limit_w / unit)
        discharge_max = int(ps.discharge_limit_w / unit)
        rejection = None if self.thermal_system is None else self.thermal_system.max_rejection_w

        for si, s in enumerate(sats):
            e0 = math.floor(sim.resources.energy[s] / energy_unit_wh)
            fixed_units = np.floor(surplus[s] / unit).astype(int)
            # Where even no new work would take the battery under its floor (the bus
            # carrying on through an eclipse), allow that much, but no further.
            baseline = _baseline_energy(
                e0, fixed_units, eta_c, inv_eta_d, cap_units, charge_max, discharge_max
            )
            energy = [model.NewConstant(int(e0))]
            for slot in range(n_slots):
                fixed = int(fixed_units[slot])
                new_load = sum(p * v for p, v in load_terms[si][slot])
                if rejection is not None:
                    env = self._environment[s, slot_steps[slot]].max()
                    heat_cap = (rejection - env - bus) * ps.discharge_efficiency
                    room = int(math.floor((heat_cap - base_load[s, slot]) / unit))
                    if load_terms[si][slot]:
                        model.Add(new_load <= max(room, 0))
                c = model.NewIntVar(0, charge_max, "")
                # Committed jobs (paused ones included) can ask for more than the
                # battery may deliver; the real bus pauses them, so don't let that
                # make the plan infeasible.
                d = model.NewIntVar(0, max(discharge_max, -fixed), "")
                shunt = model.NewIntVar(0, max(fixed, 0) + 1, "")
                model.Add(c + shunt - d == fixed - new_load)
                lower = int(math.floor(min(floor_units, baseline[slot + 1]))) - 2
                e = model.NewIntVar(min(lower, cap_units), cap_units, "")  # may dip < 0
                model.Add(1000 * e <= 1000 * energy[-1] + eta_c * c - inv_eta_d * d)
                energy.append(e)

        weights = []
        for c, (j, _s, tau) in enumerate(choices):
            slack_h = max(0.0, (sim.deadline[j] - now - sim.remaining[j]) / 3600.0)
            weights.append((1000 + int(500 / (1.0 + slack_h)) - 5 * tau, x[c]))
        model.Maximize(sum(w * v for w, v in weights))

        # Start the search from "plan nothing", which the bounds guarantee is feasible.
        for v in x:
            model.AddHint(v, 0)
        solver = cp_model.CpSolver()
        solver.parameters.max_time_in_seconds = cfg.time_limit_s
        solver.parameters.num_search_workers = cfg.workers
        solver.parameters.random_seed = cfg.seed
        status = solver.Solve(model)
        plan: dict[int, tuple[int, float]] = {}
        if status in (cp_model.OPTIMAL, cp_model.FEASIBLE):
            for c, (j, s, tau) in enumerate(choices):
                if solver.Value(x[c]):
                    plan[j] = (s, (k + tau * per_slot) * step_s)
        self.solves.append(
            {
                "time_s": now,
                "jobs": len(queue),
                "choices": len(choices),
                "satellites": len(sats),
                "planned": len(plan),
                "status": solver.StatusName(status),
                "wall_s": solver.WallTime(),
            }
        )
        return plan


def _baseline_energy(e0, surplus_units, eta_c, inv_eta_d, cap, charge_max, discharge_max):
    """Battery trajectory (in model units) with no new jobs, mirroring the model's
    integer rules step for step, so that "plan nothing" is always feasible."""
    e = [e0]
    for s in surplus_units:
        if s >= 0:
            e.append(min(cap, math.floor(e[-1] + eta_c * min(s, charge_max) / 1000)))
        else:
            # Not clipped at empty: if committed jobs would drain the battery, the real
            # bus will pause them; the plan just mustn't add to the deficit.
            e.append(math.floor(e[-1] - inv_eta_d * (-s) / 1000))
    return e


def cpsat_schedule(track, jobs, routed, power_system, thermal_system=None, settings=None):
    """Run the CP-SAT policy over the whole track; returns a ``ScheduleResult``."""
    from orbsched.scheduler import run_schedule

    policy = CpSatPolicy(power_system, thermal_system, settings)
    result = run_schedule(track, jobs, routed, power_system, thermal_system, policy)
    result.solves = policy.solves
    return result
