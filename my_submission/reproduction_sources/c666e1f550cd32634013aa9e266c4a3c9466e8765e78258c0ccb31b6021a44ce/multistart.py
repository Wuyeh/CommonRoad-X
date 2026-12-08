"""Sample physical controls inside the A+L+SA+SR budget of the online incumbent."""
import json
import numpy as np
from commonroad.scenario.trajectory import Trajectory
from planner.common.vendor.route_matcher import LaneletRouteMatcher


def basin_seeds(planner, pb, start, sc, scorer, baseline, a_free, ws, wu, rollout, residual, target):
    n, dt = pb.N, pb.dt
    centered = residual(baseline)
    budget = float(centered @ centered)
    integrate = dt * np.tril(np.ones((n,n)))
    steering_metric = 50 * (np.diag(wu) + integrate.T @ (ws[1:,None] * integrate))
    angular = np.linalg.cholesky(steering_metric).T
    accel = np.sqrt(50*wu)
    zero = np.zeros(n)
    directions = []
    # Directions favor large changes of down-road displacement, heading, or
    # lateral displacement at several points along a locally straight trajectory.
    for fraction in (0.25,0.5,0.75,1.0):
        lag = np.maximum(0, fraction*n - np.arange(n)-0.5)
        for power in (1,2):
            lateral = np.linalg.solve(angular.T,lag**power)
            for longitudinal in (0,0.5,-0.5):
                lateral /= np.linalg.norm(lateral)
                along = lag/accel
                along /= np.linalg.norm(along)
                directions.append(np.r_[longitudinal*along,lateral])
        directions.append(np.r_[lag/accel,zero])
    rng = np.random.default_rng(1529)
    for row in rng.normal(size=(20,2*n)):
        directions.append(row)
    trace = LaneletRouteMatcher(sc,planner.vt)
    pools = {}
    tried = 0
    feasible = 0
    route_counts = {}
    offsets = []
    straight = np.array([s.position for s in baseline])
    left = np.array([-np.sin(start.orientation),np.cos(start.orientation)])
    for sign in (-1,1):
        for index,direction in enumerate(directions):
            normalized = direction / np.linalg.norm(direction)
            energy = 0.98 if index < 28 else (0.98 if index%2 else 0.45)
            y = sign*energy*np.sqrt(budget)*normalized
            a = a_free + y[:n]/accel
            w = np.linalg.solve(angular,y[n:])
            if "basin-%d-%d" % (index, sign) == target:
                yield target, a, w
                return
