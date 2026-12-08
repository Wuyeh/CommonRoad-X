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
import shapely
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
        self.diagnostics = []

    # ---------------------------------------------------------------- helpers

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

    def _goal_candidates(self, pb, z, start_state, t0):
        """Refine the controls against the center of the actual integrated final state."""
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

        # Two smooth changes in physical inputs. The steering-rate change sums to zero.
        u = (np.arange(pb.N) + 0.5) / pb.N
        acceleration_shape = 1.0 - u
        steering_rate_shape = 1.0 - 2.0 * u
        _, _, _, v, d, w = tolopt.unpack(z, pb.N)
        acc = np.diff(v) / pb.dt
        # The SQP dynamics provide the terminal control derivative only. All candidate
        # trajectories are integrated independently by VehicleDynamics.forward_simulation.
        probes = np.tile(pb.x0, (3, 1))
        acceleration_probe, steering_probe = 1e-4, 1e-5
        for k in range(pb.N):
            probe_acc = acc[k] + np.array([0.0, acceleration_probe * acceleration_shape[k], 0.0])
            probe_w = w[k] + np.array([0.0, 0.0, steering_probe * steering_rate_shape[k]])
            probes = tolopt.ks_step(probes, probe_w, probe_acc, pb.dt, pb.car.lwb, sub=2)
        centers = probes[:, :2] + pb.car.b * np.stack((np.cos(probes[:, 4]), np.sin(probes[:, 4])), axis=1)
        derivative = (centers[1:] - centers[0]).T / np.array([acceleration_probe, steering_probe])
        # Solve in scaled input units to avoid large longitudinal or lateral changes.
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
        goal_polygon = guess.goal_polygon(problem.goal)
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
        boundary = _construct_boundary_checker(sc)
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
                  elif gname == 'curve':
                      z0, _ = guess.curve_guess(sc, problem, car, N, dt, P)
                  elif gname == 'line':
                      z0, _ = guess.line_guess(sc, problem, car, N, dt)
                  else:
                      ld = float(gname.split('@')[1]) if '@' in gname else cfg['lat_decay']
                      z0, _ = guess.path_guess(sc, problem, car, N, dt, lat_decay=ld, extra=cfg['extra'], P=P)
                  timing_gate=None
                  if cfg.get('timing'):
                      import live_traffic
                      own=np.array(cfg['ego_controls'],float);v=np.r_[start_state.velocity,start_state.velocity+dt*np.cumsum(own[:,1])];d=np.r_[0.,dt*np.cumsum(own[:,0])];zseed=np.zeros(6*len(own)+5);zseed[3:5*(len(own)+1):5]=v;zseed[4:5*(len(own)+1):5]=d;zseed[5*(len(own)+1):]=own[:,0]
                      if len(own)!=N:continue
                      ego=self._rollout(pb,zseed,start_state,t0)
                      if ego is None:continue
                      candidates=[];observe=live_traffic.live_forecast(sc,t0,N,{})
                      for act in observe:
                          for kk in range(max(4,int(.20*N)),N-1):
                              h=act['T'][kk];ec=ego[kk];u1=np.array([math.cos(ec.orientation),math.sin(ec.orientation)]);u2=np.array([math.cos(h),math.sin(h)]);axes=np.stack((u1,[-u1[1],u1[0]],u2,[-u2[1],u2[0]]));dif=ec.position-act['P'][kk];sep=abs(axes@dif)-.5*(self.car.l*abs(axes@u1)+self.car.w*abs(axes@axes[1])+act['l']*abs(axes@u2)+act['w']*abs(axes@axes[3]));candidates.append((float(max(sep)),kk,int(act['id'])))
                      closest=min(candidates) if candidates else None
                      if closest and closest[0]<8:kk,actor=closest[1:]
                      else:kk=int(.63*N);actor=None
                      ds=cfg['timing']*.1*ego[kk].velocity;direction=np.sign(ds)*np.array([np.cos(ego[kk].orientation),np.sin(ego[kk].orientation)]);off=float(ego[kk].position@direction+abs(ds));pb.center_hp=[[kk,kk,-direction[0],-direction[1],-off]];timing_gate=(kk,direction,off)
                      print('A_PHASE_GATE '+json.dumps(dict(k=kk,actor_in_initial_prediction=actor,amount_m=ds,k_steps=cfg['timing'],original=ego[kk].position.tolist())),flush=True)
                  sign=cfg.get('entry_side',0)
                  if sign:
                      from shapely import get_coordinates
                      pts=get_coordinates(goal_polygon)
                      center=np.asarray(goal_polygon.centroid.coords[0]); direction=center-c
                      direction=direction/max(np.linalg.norm(direction),1.e-9)
                      normal=sign*np.array([-direction[1],direction[0]])
                      projections=pts@normal;cut=float((projections.min()+projections.max())*.5+.13*np.ptp(projections))
                      pb.center_hp=[[N,N,-float(normal[0]),-float(normal[1]),-cut]]
                      z0[0:5*(N+1):5]+=normal[0]*.7*np.sin(np.linspace(0,np.pi/2,N+1))**2
                      z0[1:5*(N+1):5]+=normal[1]*.7*np.sin(np.linspace(0,np.pi/2,N+1))**2
                  print('A_GLOBAL '+json.dumps(dict(N=N,seed=gname,side=sign,gate=pb.center_hp)),flush=True)
                  z, info = tolopt.solve(pb, z0, iters=int(cfg['iters']))
                  for method, st in self._goal_candidates(pb, z, start_state, t0):
                      if timing_gate is not None:
                          kk,direction,off=timing_gate
                          achieved=float(st[kk].position@direction-off)
                          if achieved<-.015:continue
                          print('A_PHASE_ACTUAL '+json.dumps(dict(k=kk,required_gate_slack_m=achieved)),flush=True)
                      interior = bool(shapely.contains_xy(goal_polygon, *st[-1].position))
                      first = next((k for k,s in enumerate(st[1:],1) if problem.goal.is_reached(s)),None)
                      if not interior or first!=N:
                          print('R4HorizonReject',json.dumps(dict(N=N,first=first,method=method)),flush=True)
                          continue
                      err = self._errors(st, dt)
                      feas = all(x[0] for x in err)
                      emax = max(x[1] for x in err)
                      thmax = max(x[2] for x in err)
                      first = next((k for k, s in enumerate(st) if k > 0 and problem.goal.is_reached(s)), None)
                      ch = cfg.get('clear_h')
                      if ch is None:
                          clear = self._clear(st, traffic_cc, boundary, hyp_cc)
                      else:  # traffic only over the first ch steps (replanning later sees newer observations); road always
                          clear = self._clear(st[:int(ch) + 1], traffic_cc, boundary, hyp_cc) and \
                              self._clear(st, pycrcc.CollisionChecker(), boundary)
                      full = (prefix or []) + st
                      cost = float(scorer.evaluate_pp_solution(sc, problem, Trajectory(full[0].time_step, full)).total_costs)
                      rec = dict(t0=t0, N=N, guess=gname, refinement=method, cost=cost, feas=feas, emax=emax, thmax=thmax, first=first,
                                 clear=clear, viol=info['viol'], obst=tolopt.obstacle_violation(pb, z),
                                 secs=round(time.time() - t_start, 1))
                      print('TolPlanner candidate', json.dumps(rec), flush=True)
                      self.diagnostics.append(rec)
                      # emax / thmax: residual of the official checker's own input reconstruction on the exact rollout (numerical only)
                      ok = interior and feas and first == N and emax <= float(cfg.get('emax_accept', 1e-4)) and \
                          thmax <= float(cfg.get('thmax_accept', 5e-4)) and clear
                      if ok and (best is None or cost < best[0]):
                          best = (cost, st, rec)
              except Exception as ex:  # keep trying the other step counts
                  print('TolPlanner candidate failed', N, gname, repr(ex), flush=True)
        return best

    # ---------------------------------------------------------------- planner interface
    def plan(self,sc,problem):
        from observations import sample_observations
        from planner.common.vendor.route_matcher import LaneletRouteMatcher
        t=int(problem.initial_state.time_step);now=problem.initial_state
        old=list(self.states.values()) if self.states is not None else None
        sample_observations(sc,t,old,now,self.par,getattr(self,'observed_through',-1));self.observed_through=t
        cfg=load_config(sc.scenario_id)
        if self.states is None:
            start=KSState(position=np.asarray(now.position,float),orientation=now.orientation,velocity=now.velocity,steering_angle=0.,time_step=t)
            result=self._optimize(sc,problem,cfg,start,t)
            if result is None:raise RuntimeError('No fresh public-map/goal solution')
            _,states,r=result;self.states={s.time_step:s for s in states}
            _,match,_=LaneletRouteMatcher(sc,self.vt).compute_curvilinear_coordinates(Trajectory(0,states),required_properties=[]);r['route']=list(map(int,match));print('TolPlanner selected '+json.dumps(r),flush=True)
        if np.linalg.norm(np.asarray(now.position)-self.states[t].position)>1e-5:raise RuntimeError('Observed state departed from physical controls')
        segment=[s for k,s in sorted(self.states.items()) if t<=k<=t+self.interval]
        import live_traffic
        if not hasattr(self,'actor_history'):self.actor_history={}
        live=live_traffic.live_forecast(sc,t,self.interval,self.actor_history);live_traffic.follow_ego(live,sc,now,t,self.par);cc=live_traffic.checker(live)[0]
        if not self._clear(segment,cc,_construct_boundary_checker(sc)):
            gap=live_traffic.forecast_gap(segment,live,self.par);print('A_TRIGGER '+json.dumps([t,gap]),flush=True)
            raise RuntimeError('Measured-motion occupied next-five interval for fresh map path')
        return Trajectory(t+1,segment[1:])
