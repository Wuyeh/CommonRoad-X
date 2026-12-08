"""Full physical-control shooting on short free-terminal-speed KS drives."""
from copy import copy
import json
import numpy as np
from commonroad.scenario.trajectory import Trajectory
from planner.common.vendor.route_matcher import LaneletRouteMatcher
import tolopt


def candidates(planner, pb, z, start, t0, sc, scorer, prefix):
    n, h = pb.N, pb.dt
    baseline = planner._rollout(pb, z, start, t0)
    if baseline is None:
        return
    yield "sqp", baseline
    if prefix or t0:
        return
    # In a_j=(v_{j+1}-v_j)/h the official A+L is a positive diagonal quadratic.
    ws = tolopt.simpson_weights(n + 1, h)
    wu = tolopt.simpson_weights(n, h)
    a_free = -h * np.cumsum(ws[:0:-1])[::-1] / (100 * wu)
    sw, iw = np.sqrt(50 * ws), np.sqrt(50 * wu)
    matcher = LaneletRouteMatcher(sc, planner.vt)

    def rollout(a, w):
        prep = z.copy()
        _, _, _, v, _, rates = tolopt.unpack(prep,n)
        v[0] = start.velocity
        v[1:] = v[0] + h*np.cumsum(a)
        rates[:] = w
        return planner._rollout(pb,prep,start,t0)

    def match(states, shift=None):
        if shift is not None:
            states = [copy(s) for s in states]
            for s in states:
                s.position = np.asarray(s.position) + shift
        tr, _, _ = matcher.compute_curvilinear_coordinates(
            Trajectory(t0,states),required_properties=scorer.required_properties)
        return np.array([s.delta_orientation for s in tr.state_list])

    def residual(states):
        v = np.array([s.velocity for s in states])
        d = np.array([s.steering_angle for s in states])
        return np.r_[iw*(np.diff(v)/h-a_free), iw*np.diff(d)/h, sw*d, sw*match(states)]

    def full_jacobian(states, a, w, scale):
        # Difference the complete official rollout and route match with respect
        # to one real input at a time. This also captures any nonlocal effects
        # of route selection on the residual vector.
        columns = []
        initial = residual(states)
        for column in range(2*n):
            step = scale if column < n else scale/10
            values = []
            for sign in (-1, 1):
                aa, ww = a.copy(), w.copy()
                if column < n:
                    aa[column] += sign*step
                else:
                    ww[column-n] += sign*step
                trial = rollout(aa,ww)
                values.append(residual(trial) if trial is not None else None)
            lo,hi = values
            if lo is not None and hi is not None:
                derivative = (hi-lo)/(2*step)
            elif lo is not None:
                derivative = (initial-lo)/step
            elif hi is not None:
                derivative = (hi-initial)/step
            else:
                derivative = np.zeros_like(initial)
            columns.append(derivative)
        return np.column_stack(columns)

    _, _, _, vs, _, w_sqp = tolopt.unpack(z,n)
    for name,a,w in (("sqp",np.diff(vs)/h,w_sqp.copy()),):
        for iteration,space_step in enumerate((0.0008,0.00025,0.00008)):
            states = rollout(a,w)
            if states is None:
                break
            r = residual(states)
            J = full_jacobian(states,a,w,space_step)
            delta = np.linalg.lstsq(J,-r,rcond=None)[0]
            predicted = float(np.linalg.norm(J@delta)**2)
            print("DirectShooting",json.dumps(dict(seed=name,iteration=iteration,
                  residual=float(r@r),linear_reduction=predicted)),flush=True)
            best = None
            for scale in (1.0,0.5):
                new_a, new_w = a + scale*delta[:n], w + scale*delta[n:]
                trial = rollout(new_a,new_w)
                if trial is None:
                    continue
                yield "full-%s-%d-%g" % (name,iteration,scale), trial
                q = residual(trial)
                value = q@q
                if best is None or value < best[0]:
                    best = (value,new_a,new_w)
            if best is None or best[0] >= r@r or predicted < 1e-21:
                break
            _,a,w = best
