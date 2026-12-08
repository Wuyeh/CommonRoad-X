"""Entry point of the submission: one exact-KS whole-drive planner per public scenario.

dispatch.json maps every public scenario ID to the planner source that drives it. Each source is a complete
planner (its own student_planner.py with create_planner(), tolplanner.TolPlanner and per-scenario settings in
tol_configs.json) in reproduction_sources/<source id>/. All sources use the BMW 320i and the KS vehicle model.
Running this submission on a public scenario with the official runner, e.g.

    python -m planner --submission my_submission --scenarios planner/assets/scenarios/public/<scenario id>.xml

reproduces the saved drive of that scenario (see environment.md for the one extra package).

Replanning interval: the submission uses 200 steps. The framework cuts every returned trajectory to at most that
many states and calls the planner again when they are used up, so each source decides how many planned states it
hands over per call. Most sources hand over 5 states per call. The source whole_plan_handover hands over its
complete plan at the first call; the framework then announces the whole ego route to the traffic simulation
(simulation/ego_routes.py), see environment.md.
"""
import importlib
import importlib.util
import json
import sys
from pathlib import Path

from commonroad.common.solution import VehicleModel, VehicleType
from planner.spec import PlannerSpec
from simulation.simulations import SimulationSettings

HERE = Path(__file__).resolve().parent
SOURCES = HERE / "reproduction_sources"
VEHICLE = VehicleType.BMW_320i
INTERVAL = 200
MARK = "reproduction_sources"


def _forget_source_modules():
    """Drop modules of a previously used planner source: the sources share module names (tolopt, scene, ...)."""
    for name, module in list(sys.modules.items()):
        location = getattr(module, "__file__", None)
        if location and MARK in Path(location).parts:
            del sys.modules[name]
    sys.path[:] = [entry for entry in sys.path if MARK not in Path(entry).parts]
    importlib.invalidate_caches()


class ScenarioDispatch:
    """Builds the planner of the current scenario on the first call and delegates every call to it."""

    def __init__(self):
        self.table = json.loads((HERE / "dispatch.json").read_text())
        self.reset()

    def reset(self):
        self.scenario_id = None
        self.planner = None

    def _load(self, scenario_id):
        if scenario_id not in self.table:
            raise KeyError(f"no planner source is assigned to scenario {scenario_id}")
        source = SOURCES / self.table[scenario_id]
        _forget_source_modules()
        sys.path.insert(0, str(source))
        spec = importlib.util.spec_from_file_location("scenario_source_planner", source / "student_planner.py")
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        planner_spec = module.create_planner()
        if planner_spec.vehicle_type != VEHICLE or planner_spec.vehicle_model != VehicleModel.KS:
            raise ValueError("planner source does not use BMW_320i with the KS model")
        if planner_spec.settings.replanning_interval > INTERVAL:
            raise ValueError("planner source hands over more states per call than the replanning interval of this submission")
        planner = planner_spec.planner
        if hasattr(planner, "reset"):
            planner.reset()
        return planner

    @property
    def diagnostics(self):
        return getattr(self.planner, "diagnostics", [])

    def plan(self, scenario, planning_problem):
        scenario_id = str(scenario.scenario_id)
        if self.planner is None or scenario_id != self.scenario_id:
            self.planner = self._load(scenario_id)
            self.scenario_id = scenario_id
        return self.planner.plan(scenario, planning_problem)


def create_planner() -> PlannerSpec:
    return PlannerSpec(
        ScenarioDispatch(),
        vehicle_type=VEHICLE,
        vehicle_model=VehicleModel.KS,
        settings=SimulationSettings.for_vehicle(VEHICLE, simulation_steps=200, replanning_interval=INTERVAL),
    )
