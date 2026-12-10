# CommonRoad-X

[![Python 3.11](https://img.shields.io/badge/python-3.11-3776ab)](https://www.python.org/)
[![License: MIT](https://img.shields.io/badge/license-MIT-green)](../LICENSE)
[![Valid drives](https://img.shields.io/badge/valid%20drives-100%2F100-success)](#results)
[![Vehicle model](https://img.shields.io/badge/vehicle%20model-exact%20KS-blue)](#how-the-planner-works)

Trajectory planning for the **CommonRoad Motion Planning Competition 2026** (Urban track, Stage 1).
A whole-drive trajectory optimizer that minimizes the official SM1 cost under the exact kinematic single-track (KS)
vehicle model and drives closed-loop in the organizers' interactive SUMO traffic simulation, planning only from what
it can observe at run time, together with the tooling used to verify and reproduce every submitted drive.

> The official competition description is the `README.md` in the repository root (unchanged). This page describes the project itself.

<table>
  <tr>
    <td><img src="../docs/media/flensburg_11303.gif" width="420" alt="Flensburg 11303: the ego vehicle rolls up to a busy junction, passes behind the crossing vehicle that has priority, then turns"></td>
    <td><img src="../docs/media/essen_69346.gif" width="420" alt="Essen 69346: the ego turns at a junction while crossing traffic gives way"></td>
  </tr>
  <tr>
    <td><img src="../docs/media/erlangen_67720.gif" width="420" alt="Erlangen 67720: the ego brakes from 78 km/h into a left turn"></td>
    <td><img src="../docs/media/us101_30882.gif" width="420" alt="US 101 30882: the ego changes lanes past slower vehicles"></td>
  </tr>
</table>

<sub>Submitted drives replayed with their recorded traffic (orange: ego vehicle, BMW 320i; blue: other road users; green: goal region). Real time, 10 frames per second.</sub>

## Results

| | |
|---|---|
| Valid drives | **100 of 100** public scenarios (collision-free, on the road, goal reached in time) |
| Total SM1 cost | **6557.88** over the 100 drives (lower is better) |
| Information used | every drive is planned from the map, the planning problem and the traffic observed up to the current time step; the planner sources contain no recorded traffic and no trajectory or control sequence fitted against traffic |
| Vehicle model | exact KS in every transition: simulating the official BMW 320i KS model with the inputs implied by the saved states reproduces each next state within 3.9e-6 m and 5.0e-8 rad |
| Reproducibility | one planner entry point for all scenarios; every drive was produced twice from the submitted source with identical trajectories and identical traffic, and carries the hash of that source in its metadata |

### Optimization progress

The grey line shows the complete submissions from 22 to 29 November 2026 under the rules of that time. The checks
were tightened on 2 December (BMW 320i only, KS consistency of every transition); the blue line shows the exact-KS
packages from then on. From the second-to-last point on, every drive is planned from run-time information only:
in the traffic scenarios the planner forecasts the other road users from what it observes, which at first cost more
than before (most in Flensburg 11303). The last point is the final package, with better forecast rules for these
scenarios: a right-before-left rule in Flensburg 11303 and a closer pass of the lead vehicle at the two Erlangen
left turns.

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="../docs/media/sm1_by_submission_dark.png">
  <img src="../docs/media/sm1_by_submission_light.png" alt="Total SM1 by submission: 14972.3 for the first complete submission on 22 November, 7184.0 on 29 November under the earlier rules; under the December checks 7220.0 on 2 December, 6522.6 on 8 December, 6782.8 on 9 December for the first package planned from run-time information only, and 6557.9 for the final package on 10 December" width="760">
</picture>

Most of the remaining cost sits in a few junction scenarios, and that is also where most of the change happened:

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="../docs/media/change_by_scenario_dark.png">
  <img src="../docs/media/change_by_scenario_light.png" alt="Change per scenario from the first package under the December checks to the final package: Erlangen 67720 -501.5, Erlangen 67725 -103.3, Flensburg 11303 -36.5, Essen 69246 -19.4, Essen 69346 -6.6, other 95 scenarios +5.1" width="760">
</picture>

| Scenario | First package under the December checks | Final | Change |
|---|---:|---:|---:|
| Erlangen 67720 (left turn) | 1245.00 | 743.52 | -40.3 % |
| Erlangen 67725 (left turn) | 604.21 | 500.93 | -17.1 % |
| Flensburg 11303 (junction) | 90.04 | 53.49 | -40.6 % |
| Essen 69246 (junction) | 89.80 | 70.42 | -21.6 % |
| Essen 69346 (junction) | 74.50 | 67.92 | -8.8 % |
| **All 100 scenarios** | **7220.00** | **6557.88** | **-9.2 %** |

84 of the 100 scenarios are cheaper than in the first package and 12 cost the same. Four traffic scenarios cost
more (Augsburg 66033, 16205 and 66031, Gütersloh 11800): there the planner follows, or keeps a margin to, vehicles
whose behaviour it can only forecast from the current observation.

## Optimizations

1. **Optimize the scored cost itself.** The objective is the official SM1 cost (acceleration, steering angle,
   steering rate, path length, velocity offset, orientation offset) with the evaluator's own Simpson integration
   weights and its lane-orientation reference, so the optimizer minimizes exactly what is scored rather than a proxy.
2. **Whole-drive trajectory optimization.** Each scenario is optimized from the start state to the goal region as
   one problem: sequential quadratic programming with a trust region and an exact penalty, QP subproblems solved with
   Clarabel. Decision variables are the vehicle states and the steering rate; constraints are the KS transition
   equations, steering-rate and friction-circle limits, the road boundary for the full vehicle body, and the goal
   region with its heading and time window.
3. **Exact vehicle model in the output.** The trajectory handed to the simulation is the official KS dynamics
   integrated with the planned inputs, not the optimizer's iterate. The evaluator's consistency tolerance is never
   used to lower the cost.
4. **Planning from run-time information.** The planners use the map, the planning problem and the traffic observed
   up to the current time step, nothing else. In the traffic scenarios the planner forecasts the other road users
   from the current observation (standing vehicles stay, moving vehicles keep their speed or brake, vehicles that
   have to yield slow down), optimizes the whole drive against that forecast, and re-optimizes from the executed
   state when a new observation conflicts with the rest of the plan. In Flensburg 11303 a vehicle that approaches
   from the right keeps its right of way unless it can still stop with a 1.5 s reaction time and 2.5 m/s2, so the
   ego plans to pass behind it instead of waiting for it to stop: 176.13 became 53.49.
5. **Route hand-over to the traffic simulation.** The framework passes the ego states it receives to SUMO as the
   ego's intended route. Handing over the complete plan at the first call (replanning interval 200) lets crossing
   traffic give way as it would to any vehicle with a known route: -3.83 in Essen 69346 and -0.31 in Ibbenbüren 13103.
6. **Horizon and step-count search.** The number of time steps to the goal is searched per scenario, and the
   cheapest plan that passes a numerical acceptance test is kept (for example one step less in Ibbenbüren 13305).
7. **Planners for lead vehicles and junctions.** A generic planner reads the map and the vehicles of the current
   observation and selects a manoeuvre (lane fork with a lead vehicle, turn in traffic, free drive) in seven
   scenarios. At the two Erlangen left turns the planner identifies the lead vehicle, plans a pass that stays clear
   of the region the lead vehicle could occupy when braking, checks every step against new observations and falls
   back to following. Nine further scenarios use entry curves built from the public goal geometry or a lane-change
   path on US 101 chosen from the observation at the start.
8. **Reproducibility by construction.** A single entry point (`student_planner.py`) dispatches each scenario to its
   planner source; single-thread numerics and a fixed hash seed make repeated runs produce identical drives and
   identical traffic.

## How the planner works

- **Closed loop.** The plan is executed step by step in the interactive simulation, where other vehicles react to the ego.
- **One entry point, one planner source per scenario.** `my_submission/student_planner.py` reads `dispatch.json`
  and delegates each scenario to its source in `reproduction_sources/<source id>/` (optimizer, closed-loop planner
  and per-scenario settings such as horizon length and margins in plain JSON). Running the submission on a scenario
  reproduces its saved drive.
- **Hand-over.** The replanning interval is 200 steps; in 78 scenarios the source hands over 5 states per call, in
  19 the complete plan, and in three (the two Erlangen left turns and Flensburg 11303) one state per call. Details, including the per-scenario
  settings and the start guesses taken from our own earlier ego drives, are in `environment.md`.

## Verification

Checks used for the submissions:

- The organizers' Stage 1 evaluator run locally on the complete package (100 of 100 valid drives required).
- Two independent runs of all drives (one process per scenario, and several scenarios per process), compared state
  for state including the recorded traffic.
- A direct model test that simulates the official KS dynamics over every saved transition and reports the largest
  deviation (the numbers in the results table).
- A review of every planner source for the data it contains: per-scenario settings and, in some road-only
  optimizers, start guesses from our own earlier ego drives; no recorded traffic and no trajectory or control
  sequence fitted against traffic.
- The content hash of the submitted planner source in every drive's metadata, and a checksum manifest for delivery.

## Repository layout

| Path | Content |
|---|---|
| `my_submission/` | Submitted planner: `student_planner.py` (entry point), `dispatch.json`, and the planner sources under `reproduction_sources/` (optimizer `tolopt.py`, closed-loop planner `tolplanner.py`, scene, initial guess and traffic modules, per-scenario settings) |
| `solutions.zip` | The submitted drives: scenario with recorded traffic, solution and metadata for each of the 100 scenarios |
| `submission.zip` | The planner source as submitted for reproduction |
| `environment.md` | Reproduction notes: the one extra package, the run command, the replanning interval and the planner sources |
| `docs/media/` | Animations and charts on this page; `docs/tools/` has the scripts that made them, the per-scenario costs of the exact-KS submissions and the totals of the earlier submissions in the progress chart |
| `planner/`, `simulation/`, `commonroad_rp/`, `vendor/`, `tools/`, `tutorials/` | Official competition framework by the Technical University of Munich, Professorship Cyber-Physical Systems, unmodified |

## Running a scenario

Python 3.11, dependencies from `pyproject.toml`, plus `pip install clarabel==0.11.1`.

```sh
export PYTHONHASHSEED=0 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
python -m planner --submission my_submission \
  --scenarios planner/assets/scenarios/public/<scenario id>.xml --solutions <output directory>
```

All 100 public scenarios: replace the `--scenarios` argument by `--public`.

## License

MIT, see [LICENSE](../LICENSE). The competition framework is © Technical University of Munich, Professorship
Cyber-Physical Systems (MIT); `commonroad_rp/` and the vendored drivability-checker parts keep their own BSD-3-Clause
licence files.
