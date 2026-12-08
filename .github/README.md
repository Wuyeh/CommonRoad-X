# CommonRoad-X

[![Python 3.11](https://img.shields.io/badge/python-3.11-3776ab)](https://www.python.org/)
[![License: MIT](https://img.shields.io/badge/license-MIT-green)](../LICENSE)
[![Valid drives](https://img.shields.io/badge/valid%20drives-100%2F100-success)](#results)
[![Vehicle model](https://img.shields.io/badge/vehicle%20model-exact%20KS-blue)](#how-the-planner-works)

Trajectory planning for the **CommonRoad Motion Planning Competition 2026** (Urban track, Stage 1).
A whole-drive trajectory optimizer that minimizes the official SM1 cost under the exact kinematic single-track (KS)
vehicle model and drives closed-loop in the organizers' interactive SUMO traffic simulation, together with the tooling
used to verify and reproduce every submitted drive.

> The official competition description is the `README.md` in the repository root (unchanged). This page describes the project itself.

<table>
  <tr>
    <td><img src="../docs/media/flensburg_11303.gif" width="420" alt="Flensburg 11303: the ego vehicle crosses a busy junction between moving vehicles"></td>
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
| Total SM1 cost | **6522.59** over the 100 drives (lower is better) |
| Vehicle model | exact KS in every transition: simulating the official BMW 320i KS model with the inputs implied by the saved states reproduces each next state within 3.9e-6 m and 5.0e-8 rad |
| Reproducibility | one planner entry point for all scenarios; every drive was produced twice from the submitted source with identical trajectories and identical traffic, and carries the hash of that source in its metadata |

### Optimization progress

The checks were tightened on 2 December 2026 (BMW 320i only, KS consistency of every transition). The chart shows
every submission made under these checks; all of them use exact KS drives.

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="../docs/media/sm1_by_submission_dark.png">
  <img src="../docs/media/sm1_by_submission_light.png" alt="Total SM1 by submission: 7220.0 on 2 December, 6615.2 the same evening, 6527.0 on 3 December, 6522.6 on 8 December" width="760">
</picture>

Most of the remaining cost sits in a few junction scenarios, and that is also where the optimization paid off:

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="../docs/media/reduction_by_scenario_dark.png">
  <img src="../docs/media/reduction_by_scenario_light.png" alt="Reduction per scenario: Erlangen 67720 508.6, Erlangen 67725 108.6, Flensburg 11303 46.2, Essen 69246 19.4, Essen 69346 6.6, other 95 scenarios 8.1" width="760">
</picture>

| Scenario | First package under the December checks | Current | Change |
|---|---:|---:|---:|
| Erlangen 67720 (left turn) | 1245.00 | 736.41 | -40.9 % |
| Erlangen 67725 (left turn) | 604.21 | 495.63 | -18.0 % |
| Flensburg 11303 (junction) | 90.04 | 43.82 | -51.3 % |
| Essen 69246 (junction) | 89.80 | 70.42 | -21.6 % |
| Essen 69346 (junction) | 74.50 | 67.92 | -8.8 % |
| **All 100 scenarios** | **7220.00** | **6522.59** | **-9.7 %** |

The other 95 scenarios were already close to their optimum in the first package (96 of 100 scenarios are cheaper
now, none is more expensive). For reference, the first complete submission on 22 November 2026, under the rules in
force then, scored 14972.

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
4. **Interaction with traffic.** In closed loop, each chunk of the plan is checked against the prediction from the
   currently observed traffic, and the planner re-optimizes from the executed state when a conflict is predicted. The
   junction scenarios above account for almost all of the 697 cost units gained under the December checks.
5. **Route hand-over to the traffic simulation.** The framework passes the ego states it receives to SUMO as the
   ego's intended route. Handing over the complete plan at the first call (replanning interval 200) lets crossing
   traffic give way as it would to any vehicle with a known route: -3.83 in Essen 69346 and -0.31 in Ibbenbüren 13103.
6. **Horizon and step-count search.** The number of time steps to the goal is searched per scenario, and the
   cheapest plan that passes a numerical acceptance test is kept (for example one step less in Ibbenbüren 13305).
7. **Scenario-specific planner sources.** In 11 scenarios a dedicated source plans the whole drive from what is
   observable at the start: the lead vehicle at a lane fork (Augsburg 16603, 16604), a lane-change path or passing
   clearance on US 101 (30502, 30882, 30940), and entry curves built from the public goal geometry (six scenarios).
8. **Reproducibility by construction.** A single entry point (`student_planner.py`) dispatches each scenario to its
   planner source; single-thread numerics and a fixed hash seed make repeated runs produce identical drives and
   identical traffic.

## How the planner works

- **Closed loop.** The plan is executed step by step in the interactive simulation, where other vehicles react to the ego.
- **One entry point, one planner source per scenario.** `my_submission/student_planner.py` reads `dispatch.json`
  and delegates each scenario to its source in `reproduction_sources/<source id>/` (optimizer, closed-loop planner
  and per-scenario settings such as horizon length and margins in plain JSON). Running the submission on a scenario
  reproduces its saved drive.
- **Hand-over.** The replanning interval is 200 steps; most sources hand over 5 states per call, the sources named
  above hand over the complete plan. Details are in `environment.md`.

## Verification

Checks used for the submissions:

- The organizers' Stage 1 evaluator run locally on the complete package (100 of 100 valid drives required).
- Two independent runs of all drives (one process per scenario, and several scenarios per process), compared state
  for state including the recorded traffic.
- A direct model test that simulates the official KS dynamics over every saved transition and reports the largest
  deviation (the numbers in the results table).
- The content hash of the submitted planner source in every drive's metadata, and a checksum manifest for delivery.

## Repository layout

| Path | Content |
|---|---|
| `my_submission/` | Submitted planner: `student_planner.py` (entry point), `dispatch.json`, and the planner sources under `reproduction_sources/` (optimizer `tolopt.py`, closed-loop planner `tolplanner.py`, scene, initial guess and traffic modules, per-scenario settings) |
| `solutions.zip` | The submitted drives: scenario with recorded traffic, solution and metadata for each of the 100 scenarios |
| `submission.zip` | The planner source as submitted for reproduction |
| `environment.md` | Reproduction notes: the one extra package, the run command, the replanning interval and the planner sources |
| `docs/media/` | Animations and charts on this page; `docs/tools/` has the scripts that made them and the per-scenario costs of every submission in the progress chart |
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
