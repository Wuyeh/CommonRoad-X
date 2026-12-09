"""Online exact-KS planner (tolplanner.TolPlanner): whole-drive optimization against live traffic forecasts with
replanning; per-scenario settings in tol_configs.json."""
from commonroad.common.solution import VehicleType
from planner.spec import PlannerSpec
from simulation.simulations import SimulationSettings

from tolplanner import TolPlanner


def create_planner() -> PlannerSpec:
    vehicle_type = VehicleType.BMW_320i
    planner = TolPlanner(vehicle_type, 5)
    return PlannerSpec(
        planner,
        vehicle_type=vehicle_type,
        settings=SimulationSettings.for_vehicle(vehicle_type, simulation_steps=200, replanning_interval=5),
    )
