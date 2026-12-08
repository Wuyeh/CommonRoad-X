# CommonRoad-X

Trajectory planning for the **CommonRoad Motion Planning Competition 2026** (Urban track, Stage 1): an exact-model whole-drive trajectory optimizer that runs closed-loop in the official interactive simulation framework, together with the tooling used to verify, reproduce and deliver every submitted drive.

> The official competition description is the `README.md` in the repository root (unchanged). This page describes the project itself.

## The task

- 100 public urban scenarios with interactive traffic (SUMO): other vehicles react to the ego vehicle, so every result has to be driven online, step by step, inside the organizers' framework.
- The ego vehicle is a BMW 320i with the kinematic single-track (KS) model. A drive is valid only if the organizers' evaluator accepts it: collision-free, inside the road, goal reached in time, and consistent with the vehicle model.
- Each drive is scored with the SM1 cost (acceleration, steering angle, steering rate, path length, velocity offset, orientation offset). Lower is better.
- After the stage closes, the organizers rerun the submitted planner and compare the reproduced drives and traffic with the submitted files, so every result has to be reproducible from the submitted source.

## Results

| | |
|---|---|
| Valid drives | 100 of 100 scenarios, accepted by the organizers' Stage 1 evaluator |
| Total SM1 cost over 100 scenarios | **6522.86** |
| Vehicle model | exact KS in every transition: simulating the official model with the inputs implied by the saved states reproduces each next state within 3.9e-6 m and 5.0e-8 rad |
| Reproducibility | all 100 drives produced twice from the submitted entry point, with identical trajectories and identical traffic |

How the total came down:

| Stage of the work | Total SM1 |
|---|---|
| First complete submission: closed-loop planner with per-scenario settings (22 November 2026) | 14972 |
| First package under the December evaluator (BMW 320i only, KS consistency check) | 7220 |
| Exact-KS whole-drive optimizer for all scenarios | 6527.00 |
| Route hand-over to the traffic simulation in two junction scenarios | 6522.861 |
| Current package: final per-scenario pass, one scenario driven with one time step less | **6522.858** |

That is 56 % below the first submission, under rules that became stricter on the way. About 80 of the 100 drives are within 0.2 cost units of the optimum the same optimizer finds on an empty road, so the remaining differences come from traffic and from two junction scenarios.

A final pass re-optimized the 98 scenarios outside the two junctions from several independent start guesses and neighbouring step counts. It led to one change: in one scenario a plan with one time step less had been rejected by a numerical acceptance test and is now driven (0.003 lower). In 12 scenarios cheaper plans exist on an empty road but collide with traffic in closed loop. Three differences below 0.012 were not adopted, because they would depend on settings selected by trial against the traffic or on a stored start trajectory. In the remaining scenarios no cheaper plan was found.

## Planning strategy

**Whole-drive optimization of the scored cost.** For each scenario the planner optimizes the complete trajectory from the start state to the goal region at the first call.

- Sequential quadratic programming with a trust region and an exact penalty for constraint violation; the QP subproblems are solved with Clarabel.
- The objective is the official SM1 cost itself, including the evaluator's Simpson integration weights and its lane-orientation reference, so the optimizer minimizes exactly what is scored.
- Decision variables are the vehicle states and the steering rate; the constraints are the KS transition equations, steering-rate and friction-circle limits, the road boundary for the vehicle body, and the goal region with its heading and time window.

**Exact vehicle model in the output.** The trajectory that is handed to the simulation is not the optimizer's iterate but the official vehicle dynamics integrated with the planned inputs. Every saved transition therefore follows the KS model up to numerical error, and no evaluator tolerance is used to lower the cost.

**Closed loop.** The plan is executed in the interactive simulation. At each planner call the next steps are checked against the prediction made from the currently observed traffic; planners for interaction scenarios re-optimize from the executed state when a conflict is predicted.

**One entry point, one planner source per scenario.** `my_submission/student_planner.py` reads `dispatch.json` and delegates each scenario to its planner source in `reproduction_sources/<source id>/` (optimizer, closed-loop planner and per-scenario settings such as horizon length and margins in plain JSON). Running the submission on a scenario reproduces its saved drive.

**Route hand-over to the traffic simulation.** The framework passes the ego states it has received from the planner to SUMO as the ego's intended route. A planner that hands over only the next few states leaves SUMO unaware of where the ego is going; in two junction scenarios a vehicle then pulls out in front of it. Handing over the complete plan at the first call lets the traffic give way as it would for any vehicle with a known route. This lowered the cost of these two scenarios by 3.83 and 0.31; a screening of all 100 scenarios showed no further scenario where it helps.

## Verification before every submission

- The organizers' Stage 1 evaluator (not part of this repository) runs locally on the complete package; a package is delivered only at 100 of 100 valid drives.
- Every drive carries the content hash of the submitted planner source in its metadata, and re-running that source reproduces the exported trajectory.
- All drives are produced twice, once with one process per scenario and once with several scenarios per process, and compared state for state, including the recorded traffic.
- A direct model test simulates the official KS dynamics over every saved transition and reports the largest deviation.
- Delivery through a self-checking script: checksum manifest, comparison of the working tree with the manifest before the commit, size limit of the submission repository.

## Repository layout

| Path | Content |
|---|---|
| `my_submission/` | Submitted planner: `student_planner.py` (entry point), `dispatch.json`, and the planner sources under `reproduction_sources/`: `tolopt.py` (optimizer), `tolplanner.py` (closed-loop planner), `scene.py`, `guess.py`, `traffic.py`, `tol_configs.json` |
| `solutions.zip` | The submitted drives (scenario with recorded traffic, solution and metadata for each of the 100 scenarios) |
| `submission.zip` | The planner source as submitted for reproduction |
| `environment.md` | Reproduction notes: the one extra package, the run command, the replanning interval and what the planner sources contain |
| `planner/`, `simulation/`, `commonroad_rp/`, `vendor/`, `tools/`, `tutorials/` | Official competition framework (MIT licence, Technical University of Munich, Professorship Cyber-Physical Systems), unmodified |

## Running a scenario

Python 3.11, dependencies from `pyproject.toml`, plus `pip install clarabel==0.11.1`.

```sh
export PYTHONHASHSEED=0 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
python -m planner --submission my_submission \
  --scenarios planner/assets/scenarios/public/<scenario id>.xml --solutions <output directory>
```
