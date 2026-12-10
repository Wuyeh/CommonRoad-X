"""Online exact-KS planner with live traffic forecasts and replanning.

First call: the whole drive to the goal is optimized (tolopt: official SM1 cost, exact KS transitions, road
boundary) against the forecast built from the current observation (forecast.py). The plan is executed in
chunks of the replanning interval. At every later call the forecast is rebuilt from what has been observed in
this run; if the remaining plan comes too close to it, the rest of the drive is re-optimized from the executed
state. All output states are the official vehicle dynamics integrated with the planned inputs.
Per-scenario settings (step counts, start guesses) come from tol_configs.json; no trajectories are stored."""
import json
import math
import os
import time
import numpy as np
import shapely
from commonroad.common.solution import VehicleType, VehicleModel, CostFunction
from commonroad.geometry.shape import Rectangle
from commonroad.prediction.prediction import TrajectoryPrediction
from commonroad.scenario.state import KSState
from commonroad.scenario.trajectory import Trajectory
from commonroad_dc.collision.collision_detection.pycrcc_collision_dispatch import create_collision_object
from commonroad_dc.feasibility.feasibility_checker import state_transition_feasibility
from commonroad_dc.feasibility.solution_checker import _construct_boundary_checker
from commonroad_dc.feasibility.vehicle_dynamics import VehicleDynamics, VehicleParameterMapping
from planner.common.scoring import CostFunctionEvaluator

import tolopt
import scene
import guess
import forecast

HERE = os.path.dirname(os.path.abspath(__file__))
DEFAULT = dict(N=None, guess=['path'], road_margin=1e-5, goal_margin=2e-8, lat_decay=25.0, extra=0.05, iters=60,
               fric=0.99999, wfrac=0.99999, road_vertices=True, replan_steps=[0, 1, -1, 2, -2], replan_iters=45,
               improve=0.0, replan=True)


def load_config(scenario_id):
    with open(os.path.join(HERE, 'tol_configs.json')) as f:
        table = json.load(f)
    cfg = dict(DEFAULT)
    cfg.update(table.get('default', {}))
    cfg.update(table.get('scenarios', {}).get(str(scenario_id), {}))
    return cfg


class TolPlanner:
    def __init__(self, vehicle_type=VehicleType.BMW_320i, interval=5):
        self.vt = vehicle_type
        self.interval = interval
        self.dyn = VehicleDynamics.from_model(VehicleModel.KS, vehicle_type)
        self.par = VehicleParameterMapping.from_vehicle_type(vehicle_type)
        self.car = tolopt.Car(self.par)
        self.shape = Rectangle(self.par.l, self.par.w)
        self.scorer = CostFunctionEvaluator(CostFunction.SM1, vehicle_type)
        self.reset()

    def reset(self):
        self.states = None
        self.tracks = {}
        self.boundary = None
        self.lanes = None
        self.inner = None
        self.pull = None
        self.diagnostics = []

    # ---------------------------------------------------------------- helpers
    def _errors(self, states, dt):
        """Residual of the official checker's input reconstruction on the exact rollout (numerical only)."""
        out = []
        for a, b in zip(states[:-1], states[1:]):
            ok, u = state_transition_feasibility(a, b, self.dyn, dt)
            x0, _ = self.dyn.state_to_array(a)
            x1, _ = self.dyn.state_to_array(b)
            xs = self.dyn.forward_simulation(x0, np.array([u.steering_angle_speed, u.acceleration]), dt, throw=False)
            if xs is None:
                out.append((False, 1.0, 1.0))
                continue
            dth = abs(math.atan2(math.sin(x1[4] - xs[4]), math.cos(x1[4] - xs[4])))
            out.append((bool(ok), max(abs(x1[0] - xs[0]), abs(x1[1] - xs[1])), dth))
        return out

    def _rollout(self, pb, z, start_state, t0):
        """Exact KS states: the planned inputs integrated with the official vehicle dynamics from the start state."""
        X, Y, th, v, d, w = tolopt.unpack(z, pb.N)
        acc = np.diff(v) / pb.dt
        x, _ = self.dyn.state_to_array(start_state)
        b = self.car.b
        out = [start_state]
        for k in range(pb.N):
            x = self.dyn.forward_simulation(np.array(x, float), np.array([w[k], acc[k]]), pb.dt, throw=False)
            if x is None:
                return None
            thk = float(x[4])
            out.append(KSState(position=np.array([x[0] + b * math.cos(thk), x[1] + b * math.sin(thk)]),
                               orientation=float(math.atan2(math.sin(thk), math.cos(thk))), velocity=float(x[3]),
                               steering_angle=float(x[2]), time_step=t0 + k + 1))
        return out

    def _goal_candidates(self, pb, z, start_state, t0):
        """The rollout of the optimizer's inputs and up to two corrections of the inputs that move the integrated
        final state onto the active goal edges."""
        states = self._rollout(pb, z, start_state, t0)
        if states is None:
            return
        yield 'sqp', states
        if not pb.goal_halfplanes:
            return
        normals = np.array([normal for normal, offset in pb.goal_halfplanes[0]])
        offsets = np.array([offset for normal, offset in pb.goal_halfplanes[0]])
        center = np.asarray(states[-1].position)
        gaps = offsets - normals @ center
        if np.min(gaps) < -0.002 or np.min(gaps) > 0.0005:
            return
        active = gaps < 0.0005
        normals, offsets = normals[active], offsets[active]
        u = (np.arange(pb.N) + 0.5) / pb.N
        acceleration_shape = 1.0 - u
        steering_rate_shape = 1.0 - 2.0 * u
        _, _, _, v, d, w = tolopt.unpack(z, pb.N)
        acc = np.diff(v) / pb.dt
        probes = np.tile(pb.x0, (3, 1))
        acceleration_probe, steering_probe = 1e-4, 1e-5
        for k in range(pb.N):
            probe_acc = acc[k] + np.array([0.0, acceleration_probe * acceleration_shape[k], 0.0])
            probe_w = w[k] + np.array([0.0, 0.0, steering_probe * steering_rate_shape[k]])
            probes = tolopt.ks_step(probes, probe_w, probe_acc, pb.dt, pb.car.lwb, sub=2)
        centers = probes[:, :2] + pb.car.b * np.stack((np.cos(probes[:, 4]), np.sin(probes[:, 4])), axis=1)
        derivative = (centers[1:] - centers[0]).T / np.array([acceleration_probe, steering_probe])
        limits = np.array([0.002, 0.0002])
        action = normals @ (derivative * limits)
        correction = np.zeros(2)
        for iteration in range(2):
            gaps = offsets - normals @ center
            if np.max(np.abs(gaps)) < 5e-8:
                break
            step = np.linalg.lstsq(action, gaps, rcond=1e-7)[0]
            correction = np.clip(correction + step, -1.0, 1.0)
            da, dw = correction * limits
            updated = z.copy()
            _, _, _, trial_velocity, _, trial_rate = tolopt.unpack(updated, pb.N)
            trial_velocity[1:] += np.cumsum(da * acceleration_shape) * pb.dt
            trial_rate[:] += dw * steering_rate_shape
            candidate = self._rollout(pb, updated, start_state, t0)
            if candidate is None:
                break
            center = np.asarray(candidate[-1].position)
            yield 'terminal-controls-' + str(iteration + 1), candidate

    def _on_road(self, states):
        rel = [KSState(position=s.position, orientation=s.orientation, velocity=s.velocity,
                       steering_angle=s.steering_angle, time_step=j) for j, s in enumerate(states)][1:]
        if not rel:
            return True
        return not self.boundary.collide(create_collision_object(TrajectoryPrediction(Trajectory(1, rel), self.shape)))

    @staticmethod
    def _z_from_states(states, car, dt):
        N = len(states) - 1
        z = np.zeros(5 * (N + 1) + N)
        for k, s in enumerate(states):
            th = float(s.orientation)
            r = np.asarray(s.position, float) - car.b * np.array([math.cos(th), math.sin(th)])
            z[5 * k:5 * k + 5] = [r[0], r[1], th, float(s.velocity), float(s.steering_angle)]
        z[2:5 * (N + 1):5] = np.unwrap(z[2:5 * (N + 1):5])
        z[5 * (N + 1):] = np.diff(z[4:5 * (N + 1):5]) / dt
        return z

    def _plan_guess(self, remaining, N, dt):
        """The remaining plan resampled in time to N steps."""
        z0 = self._z_from_states(remaining, self.car, dt)
        M = len(remaining) - 1
        if M == N:
            return z0
        Z = z0[:5 * (M + 1)].reshape(M + 1, 5)
        src = np.linspace(0, M, N + 1)
        Zn = np.stack([np.interp(src, np.arange(M + 1), Z[:, j]) for j in range(5)], axis=1)
        Zn[:, 3] *= M / N
        Zn[0] = Z[0]
        return np.r_[Zn.ravel(), np.diff(Zn[:, 4]) / dt]

    # ---------------------------------------------------------------- optimization
    def _optimize(self, sc, problem, cfg, start, t0, boxes, Ns, remaining=None, prefix=None):
        """Best accepted (cost, states, record) over the step counts Ns and start guesses, or None."""
        dt, car = float(sc.dt), self.car
        x0, _ = self.dyn.state_to_array(start)
        hp = scene.goal_halfplanes(problem.goal, margin=cfg['goal_margin'])
        goal_polygon = guess.goal_polygon(problem.goal)
        tlo, thi = scene.goal_time(problem.goal)
        road = scene.Road(sc.lanelet_network, margin=cfg['road_margin'])
        if cfg['road_vertices']:
            road.use_vertices()
        lref = scene.LaneRef(sc, self.vt, t0=t0)
        path = guess.reference_path(sc, problem) if remaining is None else None
        ratio = forecast.SETTINGS['check_ratio'] if 'forecast' not in cfg else cfg['forecast'].get('check_ratio', forecast.SETTINGS['check_ratio'])
        best = None
        for N in [n for n in Ns if tlo <= t0 + n <= thi and n >= 2]:
            begin = time.time()
            pb = tolopt.Problem(car, dt, x0, N, lref, goal_halfplanes=hp, goal_heading=scene.goal_heading(problem.goal),
                                road=road, E=0.0, H=0.0)
            pb.consistent = False
            pb.exact = True
            pb.fric = float(cfg['fric'])
            pb.wmax = car.wmax * float(cfg['wfrac'])
            pb.wmode = None
            pb.local_low = np.full(6 * N + 5, -np.inf)
            pb.local_high = np.full(6 * N + 5, np.inf)
            pb.predicted_boxes = boxes
            names = ['plan'] if remaining is not None else list(cfg['guess'])
            for name in names:
                try:
                    if name == 'plan':
                        z0 = self._plan_guess(remaining, N, dt)
                    elif name == 'curve':
                        z0, _ = guess.curve_guess(sc, problem, car, N, dt, path)
                    elif name == 'line':
                        z0, _ = guess.line_guess(sc, problem, car, N, dt)
                    else:
                        decay = float(name.split('@')[1]) if '@' in name else cfg['lat_decay']
                        z0, _ = guess.path_guess(sc, problem, car, N, dt, lat_decay=decay, extra=cfg['extra'], P=path)
                    z, info = tolopt.solve(pb, z0, iters=int(cfg['iters'] if remaining is None else cfg['replan_iters']), tol=2e-7)
                    for method, st in self._goal_candidates(pb, z, start, t0):
                        interior = bool(shapely.contains_xy(goal_polygon, *st[-1].position))
                        first = next((k for k, s in enumerate(st[1:], 1) if problem.goal.is_reached(s)), None)
                        if not interior or first != N:
                            print('TolPlanner candidate misses the goal', json.dumps(dict(N=N, guess=name, first=first, interior=interior, viol=info['viol'])), flush=True)
                            continue
                        err = self._errors(st, dt)
                        feas = all(x[0] for x in err)
                        emax = max(x[1] for x in err)
                        thmax = max(x[2] for x in err)
                        road_ok = self._on_road(st)
                        gap = forecast.worst_gap(st, boxes, car.l, car.w, ratio)
                        full = (prefix or []) + st
                        cost = float(self.scorer.evaluate_pp_solution(sc, problem, Trajectory(full[0].time_step, full)).total_costs)
                        rec = dict(t0=t0, N=N, guess=name, refinement=method, cost=cost, feas=feas, emax=emax, thmax=thmax,
                                   road=road_ok, gap=None if gap is None else [round(gap[0], 4), *gap[1:]],
                                   viol=info['viol'], secs=round(time.time() - begin, 1))
                        print('TolPlanner candidate', json.dumps(rec), flush=True)
                        self.diagnostics.append(rec)
                        ok = feas and emax <= 1e-4 and thmax <= 5e-4 and road_ok and (gap is None or gap[0] >= 0.0)
                        if ok and (best is None or cost < best[0]):
                            best = (cost, st, rec)
                except Exception as ex:  # keep trying the other step counts and guesses
                    print('TolPlanner candidate failed', N, name, repr(ex), flush=True)
        return best

    # ---------------------------------------------------------------- planner interface
    def plan(self, sc, problem):
        t = int(problem.initial_state.time_step)
        cfg = load_config(sc.scenario_id)
        if self.boundary is None:
            self.boundary = _construct_boundary_checker(sc)
            for static in sc.static_obstacles:
                self.boundary.add_collision_object(create_collision_object(static))
            route = guess.RoutePlanner(sc.lanelet_network, problem).plan_routes()
            depth = cfg.get('forecast', {}).get('yield_depth', forecast.SETTINGS['yield_depth'])
            self.lanes = forecast.route_lanes(sc.lanelet_network, route[0].lanelet_ids) if route else None
            self.inner = forecast.route_lanes(sc.lanelet_network, route[0].lanelet_ids, depth) if route else None
            depth = cfg.get('forecast', {}).get('wait_depth', forecast.SETTINGS['wait_depth'])
            self.pull = forecast.route_lanes(sc.lanelet_network, route[0].lanelet_ids, depth) if route else None
        forecast.record(sc, t, self.tracks)
        ratio = cfg.get('forecast', {}).get('check_ratio', forecast.SETTINGS['check_ratio'])
        if self.states is None:
            start = KSState(position=np.asarray(problem.initial_state.position, float),
                            orientation=float(problem.initial_state.orientation),
                            velocity=float(problem.initial_state.velocity), steering_angle=0.0, time_step=t)
            Ns = cfg['N'] if isinstance(cfg['N'], list) else [cfg['N']]
            boxes = forecast.predict(sc, t, max(Ns), self.tracks, cfg, self.lanes, inner=self.inner, pull=self.pull,
                                     pose=(start.position, start.orientation))
            best = self._optimize(sc, problem, cfg, start, t, boxes, [n - t for n in Ns])
            if best is None:
                raise RuntimeError('TolPlanner: no valid plan')
            self.states = {s.time_step: s for s in best[1]}
            print('TolPlanner selected', json.dumps(best[2]), flush=True)
        cur = self.states.get(t)
        if cur is None or np.linalg.norm(np.asarray(problem.initial_state.position) - cur.position) > 1e-6:
            raise RuntimeError('TolPlanner: executed state left the plan')
        remaining = [self.states[k] for k in sorted(self.states) if k >= t]
        boxes = forecast.predict(sc, t, len(remaining) + 3, self.tracks, cfg, self.lanes, remaining, self.car, self.inner, self.pull,
                                 pose=(cur.position, cur.orientation))
        gap = forecast.worst_gap(remaining, boxes, self.car.l, self.car.w, ratio)
        print('TolPlanner observed', json.dumps(dict(t=t, gap=None if gap is None else [round(gap[0], 4), *gap[1:]],
              near={b['id']: [b['kind'], round(b['v'], 2), None if b['a'] is None else round(b['a'], 2), round(float(np.linalg.norm(b['P'][-1] - b['P'][0])), 2)] for b in boxes if np.linalg.norm(b['P'][0] - cur.position) < 25})), flush=True)
        conflict = gap is not None and gap[0] < 0.0
        step = int(cfg.get('interval', self.interval))  # states handed over per call (scenario setting)
        if cfg['replan'] and (conflict or cfg['improve'] > 0) and len(remaining) > 3 and t > 0:
            prefix = [self.states[k] for k in sorted(self.states) if k < t]
            M = len(remaining) - 1
            best = self._optimize(sc, problem, cfg, cur, t, boxes, [M + e for e in cfg['replan_steps']],
                                  remaining=remaining, prefix=prefix)
            old = float(self.scorer.evaluate_pp_solution(sc, problem, Trajectory(0, prefix + remaining)).total_costs)
            if best is not None and (conflict or best[0] < old - cfg['improve']):
                self.states = {k: s for k, s in self.states.items() if k < t}
                self.states.update({s.time_step: s for s in best[1]})
                print('TolPlanner replanned', json.dumps(dict(best[2], old=old, conflict=conflict)), flush=True)
            elif conflict:
                near = forecast.worst_gap(remaining[:step + 1], boxes, self.car.l, self.car.w, 0.0)
                print('TolPlanner kept plan under forecast conflict', json.dumps(dict(t=t, near=near)), flush=True)
                if near is not None and near[0] < 0.0:
                    raise RuntimeError('TolPlanner: no clear plan for the next interval')
        return Trajectory(t + 1, [self.states[k] for k in range(t + 1, t + 1 + step) if k in self.states])
