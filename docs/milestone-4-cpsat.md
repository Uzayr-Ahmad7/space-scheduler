# Milestone 4b: a look-ahead scheduler with CP-SAT

The greedy scheduler (milestone 4a) only looks at the present: it puts each
job on whichever satellite has the most spare compute right now. But almost
everything that goes wrong for it is predictable. Eclipses come at known
times, and so do ground-station passes. This milestone adds a scheduler that
plans ahead using those forecasts, solved with Google OR-Tools' CP-SAT
constraint solver, and compares it honestly with greedy.

```bash
pip install -e ".[cpsat]"      # on Python 3.15: pip install --pre ortools

orbsched schedule --source walker --walker 53:288/24/1 --jobs-per-hour 400 \
    --isl-links 0 --policy all           # no laser links: where planning pays off
orbsched schedule --source walker --walker 53:288/24/1 --jobs-per-hour 2500 \
    --slack-min 10 --slack-max 30 --policy all      # tight deadlines
```

`--policy greedy|greedy-delivery|cpsat|both|all`. `both` compares greedy
and CP-SAT; `all` adds greedy with the delivery check. With more than one
policy, each writes its usual files to its own folder (`greedy/`,
`cpsat/`, ...), and `comparison.csv` puts their scorecards side by side. CP-SAT also writes `plans.csv`: one row per
plan with the jobs considered, choices offered, satellites involved, jobs
planned, solver status and solve time. `--plan-every`, `--plan-horizon` and
`--plan-time-limit` tune the planner.

## How it works

**Same simulator, different decisions.** Both policies now plug into one
loop, `run_schedule`. It delivers results, drops jobs that can't make it,
pauses jobs when power or heat run short, and steps the battery and radiator
models. A policy only chooses which waiting jobs start now, and where. The
loop checks every choice (job waiting, satellite routed, enough headroom)
and stops with an error on an invalid one, so neither policy can cheat on
physics.

**A rolling-horizon plan.** Every 5 minutes, the CP-SAT policy builds a
model of the next 2 hours in 5-minute slots:

- **Decisions.** For each waiting job: start it on one of 4 candidate
  satellites, in the next slot or the one after, or don't start it yet.
  Leaving a job out is always allowed. That is admission control: a job
  that can't be done well waits for the next plan.
- **Routes.** A choice is offered only if the satellite can take the job's
  input at the start, and is forecast to have a route again after the job
  finishes and before its deadline, to send the result down.
- **Battery.** Each candidate satellite's battery is tracked slot by slot
  from its forecast sunlight: charge in and discharge out with their
  efficiencies, rate limits and capacity. New jobs may not take it below its
  70% floor.
- **Heat.** In each slot a satellite's compute may not exceed what its
  radiator can shed at 45 °C, in that slot's Earth infrared and albedo.
- **Objective.** Start as many jobs as possible, urgent ones first, sooner
  rather than later.

**Backfill.** Between plans, jobs that weren't planned may start on
satellites the plan isn't using, provided their result can be delivered in
time. HPC batch schedulers such as Slurm do the same: idle capacity goes to
waiting work, as long as it doesn't touch reserved capacity.

**The simulator has the final say.** A planned job starts only if it
actually fits at that moment. The plan is a forecast, not a promise.

### Keeping the model honest

CP-SAT works only in integers, so powers are in units of 10 W and battery
energy in whole units. One requirement shaped the model: **"plan nothing"
must always be feasible.** If the battery model with no new jobs disagrees
with the real bus, even by one unit of rounding, the solver can prove the
plan infeasible and the scheduler schedules nothing. Getting there took four
fixes, each found by a run where every plan came back infeasible:

1. The power balance had the shunt (surplus solar dumped as heat) on the wrong side.
2. The baseline battery forecast didn't round the way the model's integer constraint does.
3. The forecast was clipped at an empty battery, while the model wasn't.
4. Jobs already running can ask for more than the battery may deliver.
   The real bus pauses them, but the model needed room for that.

Over the four 24-hour runs below, 1,156 plans were solved and none was
infeasible.

## Results

288 satellites (Walker 53°: 288/24/1 at 550 km), 24 hours from
20 December 2026, the 10 built-in ground stations, default satellites,
seed 1, 5 s per solve on 4 cores. "On time" counts jobs with an outcome by
the end of the day. A smaller shell than milestone 4a keeps the solves short.

| Scenario | Policy | Jobs on time | Started but missed the deadline | Never started | Finished jobs paused | Run time |
| --- | --- | --- | --- | --- | --- | --- |
| At capacity: 2,500 jobs/h, laser mesh | greedy | **99.75%** | 147 | 0 | 48% | 4 s |
|  | greedy + delivery check | 99.73% | 147 | 12 | 48% | 6 s |
|  | CP-SAT | 99.66% | 189 | 12 | **45%** | 9 min |
| Overloaded: 3,600 jobs/h | greedy | 90.1% | 6,891 | 1,112 | 64% | 12 s |
|  | greedy + delivery check | **90.3%** | 6,596 | 1,299 | 64% | 21 s |
|  | CP-SAT | 88.5% | 7,143 | 2,041 | **45%** | 25 min |
| Tight deadlines: slack 10-30 min | greedy | 88.9% | 6,517 | 0 | 27% | 4 s |
|  | greedy + delivery check | 91.4% | 4,768 | 353 | 26% | 4 s |
|  | CP-SAT | **91.7%** | 4,576 | 353 | 25% | 3 min |
| No laser links: 400 jobs/h | greedy | 80.3% | 1,780 | 0 | 0.4% | 1 s |
|  | greedy + delivery check | 99.89% | 8 | 2 | 1.7% | 1 s |
|  | CP-SAT | **99.95%** | 3 | 2 | 1.5% | 15 s |

"Greedy + delivery check" (`--policy greedy-delivery`) is greedy with one
forecast added: a satellite only qualifies for a job if its next route to
the ground after the job would finish comes before the deadline. It's there
to answer the question an expert reviewer would ask first: how much of
CP-SAT's gain comes from optimising, and how much from simply knowing when
the next pass is?

What this shows:

- **With no laser links, the delivery forecast changes everything.** Greedy
  starts a job on a satellite that is over a ground station now. By the
  time the job is done, the satellite has moved on, and one result in five
  misses its deadline. Both look-ahead policies only use satellites whose
  next pass comes after the job finishes and before its deadline. Almost
  every job makes it, and the fleet delivers 25% more useful compute
  (about 4,750 vs 3,784 kWh).
- **Tight deadlines: the same story, smaller.** Checking the delivery route
  halves the results that come down too late (about 1,600 vs 3,209).
- **The forecast, not the optimiser, does the work.** Greedy with the
  delivery check gets within a third of a point of CP-SAT wherever CP-SAT wins,
  in seconds instead of minutes. CP-SAT's remaining edge (choosing among
  satellites with eclipses and battery in view, and leaving room for
  tighter jobs) is real but small at these loads.
- **At capacity with the mesh: a tie.** When every satellite can reach the
  ground within a few hops and jobs have hours of slack, "most spare
  headroom right now" is already close to the best. CP-SAT pauses fewer
  jobs, because it sees eclipses coming, but that doesn't change outcomes.
- **Overloaded: CP-SAT is worst.** The queue grows into the thousands, the
  planner takes the 1,000 most urgent, and the 5 s limit is hit: 45 of 289
  plans found no solution in time, so only backfill placed jobs. A plan
  that is 5 minutes old is also a worse guide than the present when the
  queue changes this fast. The delivery check helps here slightly too,
  because it never starts a job that can't finish by its deadline.

The overall lesson: **look-ahead helps exactly when the future differs from
the present in ways the schedule depends on, and most of that look-ahead is
a table lookup.** Sparse ground contact is the strongest case. That's also
the case that matters most for early orbital data centres, which won't have
a Starlink-sized laser mesh. An optimiser earns its cost when resources are
tight enough that choices interact: a few contact windows shared by many
satellites, ground stations with limited antennas, or link bandwidth.
These aren't modelled yet, and that's where CP-SAT should pull ahead.

## How it's checked

- `run_schedule` rejects any placement on a satellite without a route, over
  its headroom, or of a job that isn't waiting. Every run above passes.
- No plan is ever infeasible, and plans happen every 5 minutes on the dot.
  A test caught plans slipping by a step: time steps are stored as 32-bit
  floats, so five "60 s" steps can come to 299.99998 s.
- Every started job started over a route; every on-time job was delivered
  over a route, by its deadline. The radiator never passes 45 °C and the
  battery stays within its limits.
- On a small shell with no laser links, CP-SAT delivers more jobs on time than greedy.
- Greedy with the delivery check only ever starts a job on a satellite with a
  forecast route back by its deadline, and never starts a job that can't
  finish in time. Its route forecast matches a brute-force search on random
  route patterns (Hypothesis).
- Backfill never touches a satellite with planned jobs still to start.
- Bad settings are rejected, and the CLI explains how to install OR-Tools
  when it's missing.

## What this leaves out

- **It's a heuristic built on an exact solver.** Each plan is solved to
  optimality (or close to it) over 4 candidate satellites per job and 2
  start slots. That is a restriction chosen for speed, so the schedule as a
  whole is not optimal, and the results don't show an upper bound.
- **Simplified physics in the plan.** Slot-average power, fixed efficiency
  ratios, and the radiator's steady-state limit instead of its thermal mass.
  The simulator then applies the full models, so the plan can be wrong but
  the schedule can't break the physics.
- **One seed per scenario.** The differences between CP-SAT and greedy
  with the delivery check, and all the differences in the mesh scenarios,
  are small enough that another seed could flip them. The gains of both
  look-ahead policies over plain greedy without lasers and with tight
  deadlines are large enough to stand.
- **Run time.** Minutes rather than seconds for a simulated day. Real
  operations would plan in parallel by region and warm-start each plan from
  the last.
- Everything in milestone 4a's list still applies: no link bandwidth, no
  migration, rigid jobs, unlimited ground stations.
