import numpy as np
from commonroad.scenario.state import KSState
from commonroad.scenario.trajectory import Trajectory
from commonroad.common.solution import VehicleType
from planner.common.vendor.route_matcher import LaneletRouteMatcher

class LaneRef:
    """theta_ref(center) from the official route matcher (same code path as the SM1 evaluator)."""

    def __init__(self, scenario, vehicle_type=VehicleType.BMW_320i, t0=0):
        self.scenario = scenario
        self.vt = vehicle_type
        self.t0 = t0
        self.last = None

    def __call__(self, C, th):
        states = [KSState(position=np.array(c), orientation=float(o), velocity=1.0, steering_angle=0.0,
                          time_step=self.t0 + i) for i, (c, o) in enumerate(zip(C, th))]
        matcher = LaneletRouteMatcher(self.scenario, self.vt)
        try:
            tr, _, _ = matcher.compute_curvilinear_coordinates(Trajectory(self.t0, states), required_properties=[])
        except Exception:
            # outside the matcher's projection domain: report a large heading error so the SQP step is rejected
            return np.asarray(th, float) - 1.0, np.zeros((len(C), 2))
        delta = np.array([s.delta_orientation for s in tr.state_list], float)
        ref = th - delta
        # gradient of ref w.r.t. the center: curvature times the tangent direction (finite differences along path)
        n = len(C)
        g = np.zeros((n, 2))
        if n >= 3:
            ds = np.linalg.norm(np.diff(C, axis=0), axis=1)
            dref = np.diff(np.unwrap(ref))
            kap = np.zeros(n)
            seg = np.where(ds > 1e-6, dref / np.maximum(ds, 1e-6), 0.0)
            kap[1:-1] = 0.5 * (seg[:-1] + seg[1:])
            kap[0] = seg[0]
            kap[-1] = seg[-1]
            kap = np.clip(kap, -0.5, 0.5)
            t = np.stack((np.cos(ref), np.sin(ref)), axis=-1)
            g = kap[:, None] * t
        self.last = (ref, g)
        return ref, g


