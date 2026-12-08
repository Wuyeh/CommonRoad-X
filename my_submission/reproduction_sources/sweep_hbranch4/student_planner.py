"""Exact-KS whole-drive trajectory optimizer (tolplanner.TolPlanner) with per-scenario settings in tol_configs.json.

settings.json holds "handover": the number of planned states handed to the framework per planner call. The planner
computes the whole drive at the first call. With handover 200 it returns the complete plan at once, so the framework
(simulation.ego_routes.EgoRoutePreloader) announces the ego's whole route to the traffic simulation from the first
step on; with the default 5 the framework only knows the next 5 states."""
import json
import os

from commonroad.common.solution import VehicleType
from planner.spec import PlannerSpec
from simulation.simulations import SimulationSettings

from tolplanner import TolPlanner

HERE = os.path.dirname(os.path.abspath(__file__))


def create_planner() -> PlannerSpec:
    vehicle_type = VehicleType.BMW_320i
    handover = 5
    path = os.path.join(HERE, 'settings.json')
    if os.path.exists(path):
        with open(path) as f:
            handover = int(json.load(f).get('handover', 5))
    planner = TolPlanner(vehicle_type, 5, handover)
    return PlannerSpec(
        planner,
        vehicle_type=vehicle_type,
        settings=SimulationSettings.for_vehicle(vehicle_type, simulation_steps=200, replanning_interval=handover),
    )
