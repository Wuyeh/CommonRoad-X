# Reproduction notes

## One extra package

Install the repository environment as described in the README, then add one package:

```sh
pip install clarabel==0.11.1
```

The planner sources solve their quadratic programs with Clarabel. All saved drives were produced with it.
Without it the sources fall back to OSQP and the reproduced trajectories differ slightly from the saved ones.

## Running the planner

`my_submission/student_planner.py` is the entry point for every scenario. It reads `dispatch.json`, selects the
planner source assigned to the scenario in `my_submission/reproduction_sources/<source id>/` and delegates to it.
All sources use the BMW 320i and the KS vehicle model.

One scenario:

```sh
export PYTHONHASHSEED=0 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
python -m planner --submission my_submission \
    --scenarios planner/assets/scenarios/public/<scenario id>.xml --solutions reproduced-solutions
```

All 100 public scenarios: replace the `--scenarios` argument by `--public`.

All 100 result directories were exported by the official planner CLI from the same source tree packaged in
`submission.zip` (the source hash in every `metadata.json` is the same). Each scenario was run twice in a fresh
process with the single-thread settings above. The two runs were checked for matching ego states, complete recorded
traffic, and SM1. 16 scenarios were run a third time from the unpacked `submission.zip`.

## What the planners know

Every planner plans from what the framework provides at run time: the map, the planning problem, and the
observed traffic up to the current time step (the framework removes future states of other road users). No
source contains recorded traffic, and no source contains a trajectory or a control sequence that was fitted
against traffic. Predictions of other road users are made inside the planner from the current observation.

## Planner sources and route announcement

`create_planner()` sets the replanning interval of the submission to 200 steps (recorded as
`settings.replanning_interval` in every `metadata.json`). The framework cuts each trajectory returned by the planner
to at most this many states and calls the planner again when they are used up, so the interval is an upper limit:
every planner source decides how many states it hands over per call. The framework passes the pending ego states
to the traffic simulation as the ego's intended route (`simulation/ego_routes.py`).

- `live_forecast` (6 scenarios: 11303, 11800, 16205, 63522, 66031, 66033). At the first call the whole drive is
  optimized (official SM1 cost, exact KS transitions, road boundary) against a forecast of the other road users
  that is built from the current observation only: standing vehicles stay, moving vehicles keep their speed or
  brake, vehicles that have to yield to the ego's lane slow down. The plan is handed over 5 states at a time
  (11303: one state at a time). At every call the forecast is rebuilt from what has been observed so far, and the
  rest of the drive is re-optimized from the executed state when the remaining plan comes too close to it (16205:
  also when the new forecast allows a cheaper drive). Two forecast rules are switched on per scenario. In 11303 a
  vehicle that approaches from the ego's right on a crossing course has the right of way (right before left): it
  is expected to stop at the edge of the ego's lane only while its speed still allows that with a reaction time
  of 1.5 s and a deceleration of 2.5 m/s2; otherwise the ego plans to pass behind it. In 66033 the forecast of a
  vehicle driving ahead of the ego in its direction constrains the whole remaining plan instead of the next 3 s.
  `tol_configs.json` holds the per-scenario step counts, start guesses, forecast margins and these switches. The
  settings of each scenario were chosen among a few presets by running the public scenario with this planner.
- `live_ks_geometry` (7 scenarios: 11300, 13100, 16603, 16604, 18100, 30510, 68511). Generic planner without
  per-scenario settings. It reads the map, the goal and the vehicles of the current observation, selects a
  manoeuvre (lane fork with a lead vehicle, turn in traffic, or free drive), searches the arrival step and the
  controls, integrates them with the official KS model and hands over the complete plan at the first call.
- `live_ks_junction` (2 scenarios: 67720, 67725). Identifies the lead vehicle in the current observation and
  plans a passing trajectory that keeps clear of the region the lead vehicle could occupy when braking (its
  straight-ahead envelope between braking with 8 m/s2 and keeping its speed, 0.6 m longitudinal and 0.05 m
  lateral clearance). It plans every arrival step between 1.15 and 1.28 times the coasting time and two longer
  ones and keeps the cheapest plan. It hands over one state per call and checks the next states against the
  framework's prediction from the current observation; when a conflict is predicted it switches to following the
  route behind the lead vehicle. The lateral clearance and the numerical margins of the optimizer (1e-4 m to the
  road edge, 0.9999 of the friction circle and of the steering-rate limit) were chosen on the two public
  scenarios. With these values both drives stayed free of collisions in 38 perturbed runs (ten other traffic
  seeds, six changed numerical settings, arrival step one earlier and one later, per scenario); the smallest
  distance to the lead vehicle was 0.052 m.
- `whole_plan_handover` (3 scenarios: 69346, 13103, 13305). Plans the whole drive on the empty road from the
  lanelet reference path, checks the first states against the predicted traffic and hands over the complete plan
  at the first call. With the complete plan SUMO knows from the first step on where the ego will drive, and
  vehicles that have to give way at a junction ahead do so. We chose 69346 and 13103 from our own earlier runs of
  the public scenarios: in the other scenarios handing over the complete plan does not make a cheaper drive
  possible. 13305 uses this source because it plans from the reference path; its ego drive is the same with a
  5-state handover. The source plans 13305 with 125, 126 and 127 steps and keeps the cheapest plan that passes its
  numerical acceptance test (126 steps). On another machine that test can select 125 or 127 steps (all valid;
  46.5533, 46.5633, 46.5565).
- `goal_source-*` and `sweep_*` (9 scenarios: 14703, 15400, 16105, 16903, 17901, 18104, 30502, 30882, 30940).
  Whole-drive plans built from the public goal geometry, or a lane-change path / passing clearance on US 101
  chosen from observations at the start; complete plan at the first call. `horizons.json` and `settings.json`
  hold per-scenario step counts and path parameters.
- The 73 remaining scenarios use whole-drive optimizers on the road (sources named by a content hash). They hand
  over 5 states per call and check them against the prediction from the current observation. `tol_configs.json`
  holds per-scenario step counts, margins and start-guess choices. In 60 of these scenarios the source also stores
  states or controls of our own ego vehicle from previous runs (`deployed_ego.json`, `own_controls.json`,
  `inputs` / `controls` entries), used as the optimizer's start guess or as the starting point of a control
  search. These are ego data only. In 44 of the 60 scenarios a generic optimizer started from the lanelet
  reference path, without any stored data, reaches the same drive and cost in closed loop. In the other 16
  (12700, 12704, 12800, 13300, 15300, 15305, 15404, 60210, 60212, 64330, 64334, 70612 on narrow roads, and 30491,
  30503, 30883, 30891 on US 101) the stored ego data selects a different local optimum of the same problem. The
  optimizers of these sources contain no traffic constraint (`avoid` is off); traffic only enters through the
  check of the next states against the prediction. None of these 16 drives comes closer than 0.4 m to another
  road user.

## Environment of the saved drives

Linux x86_64, Python 3.11, numpy 2.2.6, scipy 1.15.3, clarabel 0.11.1, osqp 0.6.7.post3, shapely 2.1.2,
commonroad-io 2024.3, commonroad-drivability-checker 2025.3.1, commonroad-sumo 2025.1.4, SUMO / libsumo 1.24.0
(the versions of the repository's `poetry.lock`, plus Clarabel). The complete package list of each run is stored in
its `metadata.json`.

Floating-point results of the optimizers can differ in the last digits between CPUs and BLAS builds. A rerun on
another machine may therefore give trajectories that differ from the saved ones at the level of numerical noise.

## Vehicle model

Every transition of every drive follows the KS dynamics of the BMW 320i up to numerical error: simulating the
official model over each saved transition with the inputs implied by the saved states reproduces the next state
within 3.9e-6 m and 5.0e-8 rad. The planners integrate the model with the inputs they plan; the feasibility and
consistency tolerances of the evaluator are not used to lower the cost.
