"""Closed-loop planner: at the first call it optimizes the whole drive to the goal from the current
state (tolopt, official SM1 cost, exact KS transitions: the output states are the official vehicle dynamics
integrated with the planned inputs), then executes it in chunks of the
replanning interval. At every call the remaining plan is checked against the current observation's
prediction (planner.common.prediction); on a predicted conflict the plan is re-optimized from the
executed state. Per-scenario settings come from tol_configs.json."""
import json
import math
import os
import time
import numpy as np
from commonroad.common.solution import VehicleType, VehicleModel, CostFunction
from commonroad.geometry.shape import Rectangle
from commonroad.prediction.prediction import TrajectoryPrediction
from commonroad.scenario.state import KSState
from commonroad.scenario.trajectory import Trajectory
from commonroad_dc.collision.collision_detection.pycrcc_collision_dispatch import create_collision_checker, \
    create_collision_object
from commonroad_dc.feasibility.feasibility_checker import state_transition_feasibility
import commonroad_dc.pycrcc as pycrcc
from commonroad_dc.feasibility.solution_checker import _construct_boundary_checker
from commonroad_dc.feasibility.vehicle_dynamics import VehicleDynamics, VehicleParameterMapping
from planner.common.prediction import predict_observations
from planner.common.scoring import CostFunctionEvaluator

import tolopt
import scene
import guess
import traffic

HERE = os.path.dirname(os.path.abspath(__file__))
DEFAULT = dict(N=None, guess='path', road_margin=0.05, goal_margin=0.01, lat_decay=25.0, extra=0.05, avoid=False,
               obst_margin=0.3, obst_act=3.0, replan=False, iters=80, fric=0.97, wfrac=0.999)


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
        self.reset()

    def reset(self):
        self.states = None
        self.fixed_boundary = None
        self.observed_through = -1
        self.diagnostics = []

    # ---------------------------------------------------------------- helpers

    def _static_boundary(self, sc):
        if self.fixed_boundary is None:
            self.fixed_boundary = _construct_boundary_checker(sc)
        return self.fixed_boundary

    def _errors(self, states, dt):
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
        """Exact KS states: integrate the planned inputs (steering rate, acceleration) with the official vehicle
        dynamics from the start state. Returns None if an input leaves the official bounds or friction circle."""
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

    def _clear(self, states, traffic_cc, boundary, hyp_cc=None):
        rel = [KSState(position=s.position, orientation=s.orientation, velocity=s.velocity,
                       steering_angle=s.steering_angle, time_step=j) for j, s in enumerate(states)][1:]
        if not rel:
            return True
        obj = create_collision_object(TrajectoryPrediction(Trajectory(1, rel), self.shape))
        if hyp_cc is not None and hyp_cc.collide(obj):
            return False
        return not traffic_cc.collide(obj) and not boundary.collide(obj)

    @staticmethod
    def _z_from_states(states, car, dt):
        N = len(states) - 1
        z = np.zeros(5 * (N + 1) + N)
        for k, s in enumerate(states):
            th = float(s.orientation)
            r = np.asarray(s.position, float) - car.b * np.array([math.cos(th), math.sin(th)])
            z[5 * k:5 * k + 5] = [r[0], r[1], th, float(s.velocity), float(s.steering_angle)]
        th = np.unwrap(z[2:5 * (N + 1):5])
        z[2:5 * (N + 1):5] = th
        d = z[4:5 * (N + 1):5]
        z[5 * (N + 1):] = np.diff(d) / dt
        return z

    def _plan_guess(self, remaining, N, dt):
        """Remaining plan stretched or extended to N steps (time-resampled by index)."""
        z0 = self._z_from_states(remaining, self.car, dt)
        M = len(remaining) - 1
        if M == N:
            return z0
        Z = z0[:5 * (M + 1)].reshape(M + 1, 5)
        src = np.linspace(0, M, N + 1)
        Zn = np.stack([np.interp(src, np.arange(M + 1), Z[:, j]) for j in range(5)], axis=1)
        Zn[:, 3] *= M / N
        Zn[0] = Z[0]  # fix every component of the observed starting state
        z = np.zeros(5 * (N + 1) + N)
        z[:5 * (N + 1)] = Zn.ravel()
        z[5 * (N + 1):] = np.diff(Zn[:, 4]) / dt
        return z

    # ---------------------------------------------------------------- optimization
    def _optimize(self, sc, problem, cfg, start_state, t0, Ns=None, plan_guess=None, prefix=None):
        dt = float(sc.dt)
        car = self.car
        c = np.asarray(start_state.position, float)
        th0 = float(start_state.orientation)
        rear = c - car.b * np.array([math.cos(th0), math.sin(th0)])
        d0 = float(getattr(start_state, 'steering_angle', 0.0) or 0.0)
        x0 = np.array([rear[0], rear[1], d0, float(start_state.velocity), th0])
        hp = scene.goal_halfplanes(problem.goal, margin=cfg['goal_margin'])
        gh = scene.goal_heading(problem.goal)
        tlo, thi = scene.goal_time(problem.goal)
        road = scene.Road(sc.lanelet_network, margin=cfg['road_margin'])
        if cfg.get('road_vertices'):
            road.use_vertices()
        lref = scene.LaneRef(sc, self.vt, t0=t0)
        P = guess.reference_path(sc, problem)
        if Ns is None:
            Ns = cfg['N'] if isinstance(cfg['N'], list) else [cfg['N']]
            Ns = [n - t0 for n in Ns]
        Ns = [n for n in Ns if tlo <= t0 + n <= thi and n >= 2]
        best = None
        if not Ns:
            return None
        scorer = CostFunctionEvaluator(CostFunction.SM1, self.vt)
        pred = predict_observations(sc, t0, max(Ns) + 2)
        traffic_cc = create_collision_checker(pred)
        boundary = self._static_boundary(sc)
        hyps = traffic.hypotheses(sc, t0, max(Ns) + 2, cfg) if cfg.get('avoid') else []
        hyp_cc = traffic.checker(hyps)[0] if hyps else None
        for N in Ns:
            t_start = time.time()
            pb = tolopt.Problem(car, dt, x0, N, lref, goal_halfplanes=hp, goal_heading=gh, road=road, E=0.0, H=0.0)
            pb.consistent = False
            pb.exact = True
            pb.fric = float(cfg['fric'])
            pb.wmax = car.wmax * float(cfg['wfrac'])
            pb.wmode = None
            pb.side_pts = int(cfg.get('side_pts', 0) or 0)
            if cfg.get('center_hp'):  # [[k_from, k_to, nx, ny, off]] absolute steps: n . center_k <= off
                pb.center_hp = [[a - t0, b - t0, nx, ny, off] for a, b, nx, ny, off in cfg['center_hp']]
            if cfg.get('body_hp'):  # [[k_from, k_to, nx, ny, off]] absolute steps: n . corner <= off for all corners
                pb.body_hp = [[a - t0, b - t0, nx, ny, off] for a, b, nx, ny, off in cfg['body_hp']]
            if hyps:
                pb.obst = traffic.obstacle_circles(hyps, N)
                pb.obst_margin = float(cfg['obst_margin'])
                pb.obst_act = float(cfg['obst_act'])
            if isinstance(cfg['guess'], list):  # e.g. ['line', 'path', 'path@10', 'path@60']  (path@lat_decay)
                gnames = list(cfg['guess'])
            else:
                gnames = ['line', 'path'] if cfg['guess'] == 'both' else [cfg['guess']]
            if plan_guess is not None:
                gnames = ['plan']
            for gname in gnames:
              try:
                  if gname == 'plan':
                      z0 = self._plan_guess(plan_guess, N, dt)
                  elif gname == 'own':
                      from copy import copy
                      with open(os.path.join(HERE,'own_controls.json')) as handle:
                          controls=np.asarray(json.load(handle)[str(sc.scenario_id)])
                      seed_pb=copy(pb); seed_pb.N=len(controls)
                      seed_z=np.zeros(5*(seed_pb.N+1)+seed_pb.N)
                      _,_,_,seed_v,_,seed_w=tolopt.unpack(seed_z,seed_pb.N)
                      seed_v[0]=start_state.velocity
                      seed_v[1:]=seed_v[0]+np.cumsum(controls[:,1])*dt
                      seed_w[:]=controls[:,0]
                      seed=self._rollout(seed_pb,seed_z,start_state,t0)
                      if seed is None: raise ValueError('Previous self-control guess exceeds physical limits')
                      z0=self._plan_guess(seed,N,dt)
                  elif gname == 'line':
                      z0, _ = guess.line_guess(sc, problem, car, N, dt)
                  else:
                      ld = float(gname.split('@')[1]) if '@' in gname else cfg['lat_decay']
                      z0, _ = guess.path_guess(sc, problem, car, N, dt, lat_decay=ld, extra=cfg['extra'], P=P)
                  z, info = tolopt.solve(pb, z0, iters=int(cfg['iters']))
                  st = self._rollout(pb, z, start_state, t0)
                  if st is None:
                      print('TolPlanner candidate rollout left the input bounds', N, gname, flush=True)
                      continue
                  err = self._errors(st, dt)
                  feas = all(x[0] for x in err)
                  emax = max(x[1] for x in err)
                  thmax = max(x[2] for x in err)
                  first = next((k for k, s in enumerate(st) if k > 0 and problem.goal.is_reached(s)), None)
                  if first is not None and first < N:
                      st=st[:first+1]
                  ch = cfg.get('clear_h')
                  if ch is None:
                      clear = self._clear(st, traffic_cc, boundary, hyp_cc)
                  else:  # traffic only over the first ch steps (replanning later sees newer observations); road always
                      clear = self._clear(st[:int(ch) + 1], traffic_cc, boundary, hyp_cc) and \
                          self._clear(st, pycrcc.CollisionChecker(), boundary)
                  full = (prefix or []) + st
                  cost = float(scorer.evaluate_pp_solution(sc, problem, Trajectory(full[0].time_step, full)).total_costs)
                  rec = dict(t0=t0, N=N, guess=gname, cost=cost, feas=feas, emax=emax, thmax=thmax, first=first,
                             clear=clear, viol=info['viol'], obst=tolopt.obstacle_violation(pb, z),
                             secs=round(time.time() - t_start, 1))
                  print('TolPlanner candidate', json.dumps(rec), flush=True)
                  self.diagnostics.append(rec)
                  # emax / thmax: residual of the official checker's own input reconstruction on the exact rollout (numerical only)
                  ok = feas and first is not None and emax <= float(cfg.get('emax_accept', 1e-4)) and \
                      thmax <= float(cfg.get('thmax_accept', 5e-4)) and clear
                  if ok and (best is None or cost < best[0]):
                      best = (cost, st, rec)
              except Exception as ex:  # keep trying the other step counts
                  print('TolPlanner candidate failed', N, gname, repr(ex), flush=True)
        return best

    # ---------------------------------------------------------------- planner interface
    def plan(self, sc, problem):
        t = int(problem.initial_state.time_step)
        cfg = load_config(sc.scenario_id)
        if str(sc.scenario_id).split('_')[-2] in ('67720','67725') and self.states is not None:
            from shapely import Polygon
            def rectangle(center,heading,length,width):
                u=np.array([math.cos(heading),math.sin(heading)])
                v=np.array([-u[1],u[0]])
                return Polygon([center+a*length*u/2+b*width*v/2 for a,b in ((1,1),(1,-1),(-1,-1),(-1,1))])
            target=sc.obstacle_by_id(30610)
            if target is not None:
                for k in range(max(0,self.observed_through+1),t+1):
                    actor=target.state_at_time(k); ego=self.states.get(k)
                    if actor is None or ego is None: continue
                    a=rectangle(np.asarray(actor.position),actor.orientation,target.obstacle_shape.length,target.obstacle_shape.width)
                    e=rectangle(np.asarray(ego.position),ego.orientation,self.car.l,self.car.w)
                    print('R4_OBS',json.dumps([k,float(actor.velocity),float(ego.velocity),
                        float(a.distance(e)),float(a.intersection(e).area),*np.asarray(actor.position).tolist(),*np.asarray(ego.position).tolist()]),flush=True)
            self.observed_through=t

        if self.states is None:
            start = KSState(position=np.asarray(problem.initial_state.position, float),
                            orientation=float(problem.initial_state.orientation),
                            velocity=float(problem.initial_state.velocity), steering_angle=0.0, time_step=t)
            best = self._optimize(sc, problem, cfg, start, t)
            if best is None:
                raise RuntimeError('TolPlanner: no valid plan')
            self.states = {s.time_step: s for s in best[1]}
            print('TolPlanner selected', json.dumps(best[2]), flush=True)
        cur = self.states.get(t)
        if cur is None or np.linalg.norm(np.asarray(problem.initial_state.position) - cur.position) > 1e-6:
            raise RuntimeError('TolPlanner: executed state left the plan')
        remaining = [self.states[k] for k in sorted(self.states) if k >= t]
        pred = predict_observations(sc, t, len(remaining) + 1)
        hyps = traffic.hypotheses(sc, t, len(remaining) + 1, cfg) if cfg.get('avoid') else []
        hyp_cc = traffic.checker(hyps)[0] if hyps else None
        if not self._clear(remaining[:self.interval+1], create_collision_checker(pred), self._static_boundary(sc), hyp_cc):
            print('TolPlanner warning: predicted conflict at', t, flush=True)
            if len(remaining) > 2:
                M = len(remaining) - 1
                prefix = [self.states[k] for k in sorted(self.states) if k < t]
                best = self._optimize(sc, problem, cfg, cur, t, Ns=[M + j for j in cfg.get('replan_extra', [0, 1, 2])],
                                      plan_guess=remaining, prefix=prefix)
                if best is not None:
                    for k in [k for k in self.states if k > t]:
                        del self.states[k]
                    for s in best[1][1:]:
                        self.states[s.time_step] = s
                    print('TolPlanner replanned', json.dumps(best[2]), flush=True)
                else:
                    raise RuntimeError(f'No safe next five steps at {t}')
            else:
                raise RuntimeError(f'No safe terminal segment at {t}')
        out = [self.states[k] for k in range(t + 1, t + 1 + self.interval) if k in self.states]
        return Trajectory(t + 1, out)
