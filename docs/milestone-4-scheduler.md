# Milestone 4a: jobs and a greedy scheduler

Everything so far comes together here. Orbits say where each satellite is,
links say when it can talk to the ground, power and heat say how much compute
it can run. The scheduler decides which satellite runs which job, and when.

```bash
orbsched schedule --source walker --jobs-per-hour 2000            # light load
orbsched schedule --source walker --jobs-per-hour 20000           # overloaded
orbsched schedule --source walker --isl-links 0                   # no laser links
orbsched schedule --source celestrak --route-step 1200            # real Starlink (slower)
```

It writes `jobs.csv` (every job's satellite, start, finish, delivery, time
paused, status and why it was dropped), `schedule_timeline.csv` (per step:
jobs waiting, running and paused, compute in use, satellites busy),
`scorecard.json` and `schedule.png`.

## Jobs

`generate_jobs` draws a synthetic workload. The same `--seed` always gives
the same jobs, so schedulers can be compared on identical inputs.

| Property | Distribution |
| --- | --- |
| Arrivals | Poisson process, `--jobs-per-hour` |
| Power | 0.5, 1, 2 or 4 kW, with weights 40/30/20/10% (one accelerator up to several) |
| Run time | lognormal, median 20 min, clipped to 2-180 min |
| Deadline | arrival + run time + slack of 30-240 min |

The average job uses about 0.5 kWh, so 14,000 jobs an hour is about 7 MW of
demand. That's roughly everything Starlink-like shell 1 can sustain with the
milestone 3 satellites (1,584 × about 4.7 kW).

A job needs a route to the ground when it starts, to upload its input, and
again after it finishes, to send its result down. It runs on one satellite
from start to finish.

## The greedy policy

At every time step:

1. **Deliver.** Finished results go down if their satellite has a route.
2. **Drop.** A job that can no longer finish and be delivered by its deadline
   is dropped, with the reason.
3. **Run or pause.** Each satellite's compute headroom is the lower of what
   its bus can power and what its radiator can shed (milestone 3). Jobs
   already placed run while they fit; when they don't (eclipse, battery at
   its floor, radiator at its limit), the most recently started are paused.
4. **Place.** Waiting jobs, earliest deadline first, each go to the routed
   satellite with the most spare headroom.
5. **Step the physics.** The load actually run goes through the battery and
   radiator models, so the schedule can't cheat on charge or temperature.

Routes: direct passes are checked at every step. Routes through the laser
mesh come from a network snapshot every `--route-step` seconds (default 600)
and are held in between, because building the mesh is the slow part on a
large constellation.

## Results on Starlink-like shell 1

24 hours from 20 December 2026, 10 built-in ground stations, default
satellites (10.4 kW array, 15 kWh battery, 16 m² radiator).

| Scenario | Jobs on time | Dropped, by reason | 95th-percentile wait | Finished jobs that were paused |
| --- | --- | --- | --- | --- |
| 2,000 jobs/h, laser mesh | 100% | none | 0.9 min | 0% |
| 14,000 jobs/h (at capacity) | 99.97% | 77 unfinished, 6 never started, 4 not delivered | 1.0 min | 34% |
| 20,000 jobs/h (overloaded) | 91.8% | 27,197 never started, 10,371 unfinished, 409 not delivered | 81 min | 46% |
| 2,000 jobs/h, **no laser links** | 81.2% | 8,543 results not delivered in time | 0.9 min | 0% |

What these show:

- **Light load is easy.** Any free satellite will do.
- **At capacity, a third of jobs get paused.** Greedy fills each satellite to
  its headroom now, then an eclipse arrives, the battery reaches its floor,
  and work stops. Jobs still make their deadlines thanks to the slack, but
  only just.
- **Overloaded, the queue grows without limit.** By the end of the day 8,000
  jobs are waiting. Greedy has no admission control, so it keeps accepting
  work it can't finish.
- **Without laser links, results get stranded.** Greedy places a job on a
  satellite that is over a ground station now. By the time the job finishes,
  that satellite is usually out of contact, and almost one job in five never
  gets its result home in time. The laser mesh is what makes in-orbit
  compute usable.

![Overloaded greedy schedule](img/schedule_overloaded.png)

*20,000 jobs an hour on Starlink-like shell 1. Compute in use sits at the
fleet's limit of about 7.4 MW. The waiting queue (grey) climbs all day, and
drops (red) grow steadily.*

## What a better scheduler should do

Each failure above points to information greedy ignores, and that the
CP-SAT scheduler (next) can use:

- **Eclipses are predictable.** Don't fill a satellite just before it enters
  shadow; prefer ones in long sunlight.
- **Contacts are predictable.** Without laser links, put a job on a satellite
  whose next pass comes after the job finishes and before its deadline.
- **Admission control.** Reject or defer jobs that can't be finished, rather
  than letting them sit in a queue and starve others.

## How it's checked

- No satellite ever runs more compute than its headroom. Radiators never
  pass their limit, and the compute served matches the timeline.
- Every finished job started after it arrived and over a route, ran for at
  least its run time, and was delivered over a route by its deadline.
- Every job ends with a status, and every dropped job with a reason.
- The same seed gives the same jobs and the same schedule.
- With no routes nothing starts. A small battery forces pauses on
  satellites at their floor. The laser mesh delivers more jobs on time than
  direct passes alone.
- The scorecard is checked against a hand-built job table.

These tests caught a real bug during development: results that came down
after their deadline had been counted as on time.

## What this leaves out

- **No link bandwidth.** Data moves instantly once a route exists. Real
  uplinks run at hundreds of Mbit/s to a few Gbit/s per gateway, shared by
  every satellite in view, so large inputs would queue.
- **No migration.** A placed job never moves to another satellite, even when
  its own is in eclipse.
- **Jobs are rigid.** Fixed power for a fixed time, pause or run. Real
  workloads can be throttled or checkpointed.
- **Ground stations are unlimited.** Any number of satellites can use a
  station at once. Real gateways have a handful of antennas.
- **Held mesh routes.** Between snapshots a satellite's laser route is
  assumed to persist. That's slightly optimistic as the network shifts.
