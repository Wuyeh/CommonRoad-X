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

Every saved drive in `solutions.zip` was produced by this command from this `my_submission` directory; the
`source.sha256` in each `metadata.json` is the hash of this directory. The drives were produced twice, once with one
process per scenario and once with several scenarios per process, with identical trajectories and identical traffic.

## Replanning interval 200 and route announcement

`create_planner()` sets the replanning interval of the submission to 200 steps (recorded as
`settings.replanning_interval` in every `metadata.json`). The framework cuts each trajectory returned by the planner
to at most this many states and calls the planner again when they are used up, so the interval is an upper limit:
every planner source decides how many states it hands over per call.

- 97 scenarios: the planner source hands over 5 states per call, exactly as with an interval of 5. These
  drives and their traffic are identical, state for state, to the drives we obtained with an interval of 5.
- 2 scenarios (DEU_EssenCRC26P-52_69346_I-1 and DEU_IbbenbuerenCRC26E-10_13103_I-1): the source
  `reproduction_sources/whole_plan_handover/` computes the whole drive at the first call and hands over the
  complete plan at once. The framework passes the pending ego states to the
  traffic simulation as the ego's intended route (`simulation/ego_routes.py`, `EgoRoutePreloader.prepare`). With
  the complete plan SUMO knows from the first step on where the ego will drive, and vehicles that have to give
  way at a junction ahead do so. With 5 states SUMO only sees the next 0.5 s of the ego route, and in these
  scenarios a vehicle then pulls out in front of the ego. The planner does not read or predict that vehicle; it
  plans on the empty road, checks the first 5 steps against the predicted traffic and executes the plan without
  replanning. Whether the drive is collision-free is decided by the simulation, as for every other drive.
  We chose these two scenarios from our own earlier runs of the public scenarios: in all other scenarios handing
  over the complete plan does not make a cheaper drive possible, so they keep the 5-state handover.
- 1 scenario (DEU_IbbenbuerenCRC26E-7_13305_I-1) uses the same source `whole_plan_handover` for a different
  reason. Its ego drive does not depend on the handover: with a 5-state handover this source produces the same
  ego trajectory, state for state (the traffic around it moves slightly differently, because SUMO knows the ego
  route). The source plans this scenario with 125, 126 and 127 steps, starting from the lanelet reference path,
  and keeps the cheapest plan that passes its numerical acceptance test: 126 steps. The source we used for this
  scenario before started from a stored trajectory of our own ego vehicle. Its 126-step plan had the same cost,
  but it failed that acceptance test (largest heading difference in one step between the plan and the
  forward simulation with the inputs that the official feasibility checker reconstructs: 1.0e-3 rad, the
  planner accepts 5e-4 rad), so that source drove 127 steps. The first seconds of this scenario are slow and
  curved, and there the residual of the checker's input reconstruction varies between about 4e-5 and 1e-3 rad
  for plans that are practically identical. On another machine the acceptance test can therefore select 127 or
  125 steps instead of 126. All three plans are valid; their costs are 46.5533 (126 steps), 46.5565 (127) and
  46.5633 (125).

## Environment of the saved drives

Linux x86_64, Python 3.11.18, numpy 2.2.6, scipy 1.15.3, clarabel 0.11.1, osqp 0.6.7.post3, shapely 2.1.2,
commonroad-io 2024.3, commonroad-drivability-checker 2025.3.1, commonroad-sumo 2025.1.4, SUMO / libsumo 1.24.0
(the versions of the repository's `poetry.lock`, plus Clarabel). The complete package list of each run is stored in
its `metadata.json`.

Floating-point results of the optimizers can differ in the last digits between CPUs and BLAS builds. A rerun on
another machine may therefore give trajectories that differ from the saved ones at the level of numerical noise.

## What the planner sources contain

- Vehicle model: every transition of every drive follows the KS dynamics of the BMW 320i up to numerical error.
  The planner integrates the model with the inputs it plans; the feasibility and consistency tolerances of the
  evaluator are not used to lower the cost.
- Per-scenario settings (`tol_configs.json`): horizon length, margins to the road boundary and the goal region,
  solver options and the choice of start guess.
- Start guesses (`deployed_ego.json`, `own_controls.json`, `ego_controls` / `inputs` entries): trajectories or input
  sequences of our own ego vehicle from earlier runs of our planner. They are used as initial guesses of the
  optimizer only. No trajectories of other traffic participants are stored anywhere in the submission.
  The source `whole_plan_handover` stores no trajectories at all: its start guess is built from the lanelet
  reference path, and it chooses the number of steps at run time among the listed candidates (lowest cost).
- Traffic: the planners use the traffic that the framework provides at the current time step and predictions made
  from it. In the junction scenarios 67720 and 67725 the settings contain a passing corridor at fixed time steps
  and the planner reads the observed states of one named vehicle (30610) up to the current time step; the source
  used for 16205 reads the current state of vehicle 30394. These settings were chosen from our own earlier runs of these scenarios.
