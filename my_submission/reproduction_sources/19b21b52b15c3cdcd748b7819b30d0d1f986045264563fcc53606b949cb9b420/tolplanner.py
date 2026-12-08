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
        self.observations = {}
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

    def _seed(self, pb, start, t0, sid):
        """Generate the initial geometry from an observer-side state and own input guess."""
        if not hasattr(self, 'profiles'):
            with open(os.path.join(HERE, 'own_controls.json')) as handle:
                self.profiles = json.load(handle)
        inputs = np.asarray(self.profiles[sid], float)
        if inputs.shape != (pb.N, 2):
            raise ValueError('Control profile length differs from the planning horizon')
        for factor in (1.0, 0.999, 0.995):
            z = np.zeros(5 * (pb.N + 1) + pb.N)
            _, _, _, v, _, w = tolopt.unpack(z, pb.N)
            v[0] = start.velocity
            v[1:] = v[0] + np.cumsum(inputs[:, 1] * factor * pb.dt)
            w[:] = inputs[:, 0] * factor
            states = self._rollout(pb, z, start, t0)
            if states is not None:
                return states
        raise RuntimeError('No feasible control initialization from the observed state')

    def _optimize(self, sc, problem, cfg, start, t0, forecast, traffic_cc, boundary, remaining=None, prefix=None, extra=0):
        dt, car = float(sc.dt), self.car
        if abs(dt - 0.1) > 1e-12:
            raise ValueError('The warm-control profile uses 0.1 s intervals')
        N = int(cfg['N']) if remaining is None else len(remaining)-1+extra
        if N<2:return None
        if not (scene.goal_time(problem.goal)[0] <= t0+N <= scene.goal_time(problem.goal)[1]):
            return None
        H = min(N, self.interval)
        beginning = time.monotonic()
        x0, _ = self.dyn.state_to_array(start)
        goal = guess.goal_polygon(problem.goal)
        road = scene.Road(sc.lanelet_network, margin=cfg['road_margin'])
        pb = tolopt.Problem(car, dt, x0, N, scene.LaneRef(sc, self.vt, t0=t0),
                            goal_halfplanes=scene.goal_halfplanes(problem.goal, margin=cfg['goal_margin']),
                            goal_heading=scene.goal_heading(problem.goal), road=road, E=0.0, H=0.0)
        pb.consistent = False
        pb.exact = True
        pb.fric = cfg['fric']
        pb.wmax = car.wmax*cfg['wfrac']
        sid = str(sc.scenario_id)
        if remaining is None:
            from copy import copy
            shape=copy(pb)
            shape.N=int(cfg['seed_N'])
            seed=self._seed(shape,start,t0,sid)
        else:
            seed=remaining
        z0=self._z_from_states(seed,car,dt)
        if len(seed)-1 != N:
            count = len(seed)-1
            q = np.linspace(0.0,count,N+1)
            old = z0[:5*(count+1)].reshape(-1,5)
            sample = np.stack([np.interp(q,np.arange(count+1),col) for col in old.T],axis=1)
            sample[:,3] *= count/N
            sample[0] = old[0]
            z0 = np.r_[sample.ravel(),np.diff(sample[:,4])/dt]
        c0 = tolopt.centers(pb,z0)
        tube = cfg['tube'] if remaining is None else 0.60
        if remaining is None:
            widths=np.r_[np.tile([tube,tube,0.28,3.8,0.23],N+1),np.full(N,0.65)]
        else:
            widths = np.r_[np.tile([tube,tube,0.32,3.8,0.25],N+1),np.full(N,0.75)]
        pb.local_low, pb.local_high = z0-widths, z0+widths
        action=cfg['action'] if remaining is None else 'free'
        gate=None
        if action!='free' and forecast:
            headings=z0[2:5*(N+1):5]
            chosen=None
            for actor in forecast:
                last=min(N-2,len(actor['P'])-1)
                if last<2: continue
                ds=np.linalg.norm(c0[2:last+1]-actor['P'][2:last+1],axis=1)
                idx=int(np.argmin(ds))+2
                rec=(float(ds[idx-2]),int(actor['id']),idx)
                if chosen is None or rec<chosen[0]: chosen=rec,actor
            if chosen is not None:
                (center_distance,ident,k),actor=chosen
                direction=np.array([math.cos(headings[k]),math.sin(headings[k])])
                if action in ('left','right'): direction=np.array([-direction[1],direction[0]])
                if action in ('yield','right'): direction=-direction
                target=float(direction@c0[k])+0.16
                if center_distance<0.6*(car.l+actor['l'])+0.6:
                    ego_long=np.array([math.cos(headings[k]),math.sin(headings[k])])
                    actor_long=np.array([math.cos(actor['T'][k]),math.sin(actor['T'][k])])
                    def width(v,length,width):
                        return 0.5*(length*abs(direction@v)+width*abs(direction@np.array([-v[1],v[0]])))
                    target=max(target,float(direction@actor['P'][k])+width(ego_long,car.l,car.w)
                               +width(actor_long,actor['l'],actor['w'])+cfg['clearance'])
                gate=(k,direction,target)
                pb.center_hp=[[k,k,-direction[0],-direction[1],-target]]
                print('R4_DECISION',action,'actor',ident,'step',k,'required_shift',target-float(direction@c0[k]),flush=True)

        empty = pycrcc.CollisionChecker()
        if remaining is not None or not self._clear(seed[:H+1],traffic_cc,boundary):
            pb.predicted_boxes = [dict(h,P=h['P'][:H+1],T=h['T'][:H+1]) for h in forecast]
        iters = cfg['iters'] if remaining is None else 45
        zopt, info = tolopt.solve(pb,z0,iters=iters,tol=2e-7)
        _, _, _, v0, _, w0 = tolopt.unpack(z0, N)
        _, _, _, vopt, _, wopt = tolopt.unpack(zopt, N)
        control_change = max(float(np.max(np.abs(wopt-w0))),
                             float(np.max(np.abs(np.diff(vopt-v0)/dt))))
        if not np.isfinite(control_change):
            return None
        scorer = CostFunctionEvaluator(CostFunction.SM1, self.vt)
        best = None
        for scale in (1.0, 0.65, 0.35, 0.12, 0.03, 0.008, 0.0):
            # Line search in physical inputs, always integrated from the observed state.
            trial = z0 + scale*(zopt-z0)
            for refinement, st in self._goal_candidates(pb, trial, start, t0):
                if gate is not None and float(gate[1]@st[gate[0]].position)<gate[2]-0.002:
                    continue
                if not shapely.contains_xy(goal, *st[-1].position):
                    continue
                if not problem.goal.is_reached(st[-1]) or any(problem.goal.is_reached(s) for s in st[1:-1]):
                    continue
                if np.max(np.linalg.norm(np.asarray([s.position for s in st])-c0, axis=1)) > tube:
                    continue
                if not self._clear(st, empty, boundary) or not self._clear(st[:H+1], traffic_cc, empty):
                    continue
                full = (prefix or []) + st
                cost = float(scorer.evaluate_pp_solution(sc, problem, Trajectory(full[0].time_step, full)).total_costs)
                if best is not None and cost >= best[0]:
                    continue
                errors = self._errors(st, dt)
                emax = max(e[1] for e in errors)
                thmax = max(e[2] for e in errors)
                if not all(e[0] for e in errors) or emax>1e-4 or thmax>5e-4:
                    continue
                rec = dict(t0=t0, N=N, guess='warm-controls', scale=scale, refinement=refinement, cost=cost,
                           feas=True, first=N, clear=True, emax=emax, thmax=thmax, viol=info['viol'],
                           tube=tube, secs=round(time.monotonic()-beginning, 2))
                best = (cost,st,rec)
        return best

    def plan(self, sc, problem):
        t = int(problem.initial_state.time_step)
        cfg = load_config(sc.scenario_id)
        forecast = traffic.live_forecast(sc,t,30 if self.states is None else 2*self.interval,self.observations)
        traffic.follow_ego(forecast,sc,problem.initial_state,t,self.car)
        traffic_cc = traffic.checker(forecast)[0]
        boundary = _construct_boundary_checker(sc)
        for static in sc.static_obstacles:
            boundary.add_collision_object(create_collision_object(static))
        if self.states is None:
            start = KSState(position=np.asarray(problem.initial_state.position, float),
                            orientation=float(problem.initial_state.orientation), velocity=float(problem.initial_state.velocity),
                            steering_angle=0.0, time_step=t)
            best = self._optimize(sc,problem,cfg,start,t,forecast,traffic_cc,boundary)
            if best is None:
                raise RuntimeError('No accepted locally optimized plan')
            self.states = {s.time_step:s for s in best[1]}
            print('TolPlanner selected', json.dumps(best[2]), flush=True)
        cur = self.states[t]
        if np.linalg.norm(np.asarray(problem.initial_state.position)-cur.position)>1e-6:
            raise RuntimeError('Executed state left the plan')
        remaining = [self.states[k] for k in sorted(self.states) if k>=t]
        if str(sc.scenario_id).split('_')[-2]=='16205':
            from shapely.geometry import Polygon
            def box(xy,yaw,le,wi):
                u=np.array([math.cos(yaw),math.sin(yaw)]); v=np.array([-u[1],u[0]])
                return Polygon([xy+sx*le*u/2+sy*wi*v/2 for sx,sy in ((1,1),(1,-1),(-1,-1),(-1,1))])
            own=remaining[0]
            current=box(own.position,own.orientation,self.car.l,self.car.w)
            actor=sc.obstacle_by_id(30394)
            if actor is not None and (seen:=actor.state_at_time(t)) is not None:
                shape=actor.obstacle_shape
                other=box(seen.position,seen.orientation,shape.length,shape.width)
                for k in range(max(0,t-self.interval+1),t+1):
                    ego=self.states.get(k)
                    if ego is None:continue
                    me=box(ego.position,ego.orientation,self.car.l,self.car.w)
                    distances=[]
                    for agent in sc.dynamic_obstacles:
                        pose=agent.state_at_time(k)
                        if pose is None:continue
                        geom=agent.obstacle_shape
                        if not hasattr(geom,'length'):continue
                        other_box=box(pose.position,pose.orientation,geom.length,geom.width)
                        distances.append((float(me.distance(other_box)),int(agent.obstacle_id),
                                          float(me.intersection(other_box).area),float(pose.velocity)))
                    if distances:print('R5_B_STEP',json.dumps([k,*min(distances)]),flush=True)
                print('R5_B_OBSERVATION',json.dumps(dict(step=t,actor=30394,ego_speed=float(own.velocity),
                    speed=float(seen.velocity),gap_m=float(current.distance(other)),
                    next_five_predicted_gap=traffic.forecast_gap(remaining[:self.interval+1],forecast,self.car))),flush=True)
        H = min(len(remaining)-1, self.interval)
        # Anticipate one additional observation interval; only the next interval is committed.
        if not self._clear(remaining[:H+1], traffic_cc, boundary):
            print('Observed forecast conflict',t,traffic.forecast_gap(remaining[:H+1],forecast,self.car),flush=True)
            current_safe = self._clear(remaining[:H+1], traffic_cc, boundary)
            best = None
            if len(remaining)>2:
                prefix = [self.states[k] for k in sorted(self.states) if k<t]
                for extra in (0,2,4,-2,-5):
                    candidate = self._optimize(sc,problem,cfg,cur,t,forecast,traffic_cc,boundary,
                                               remaining=remaining,prefix=prefix,extra=extra)
                    if candidate is not None and (best is None or candidate[0]<best[0]):
                        best = candidate
            if best is not None:
                self.states={k:s for k,s in self.states.items() if k<t}
                self.states.update({s.time_step:s for s in best[1]})
                print('TolPlanner replanned', json.dumps(best[2]), flush=True)
            elif not current_safe:
                raise RuntimeError(f'No clear execution segment at step {t}')
        H = min(max(self.states)-t,self.interval)
        return Trajectory(t+1, [self.states[k] for k in range(t+1,t+H+1)])
