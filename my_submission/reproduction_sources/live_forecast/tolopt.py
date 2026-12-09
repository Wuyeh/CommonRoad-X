"""Trajectory optimization for the KS model inside the official feasibility tolerance.

Decision variables per time step k (rear-axle reference, as in the official KS checker):
X_k, Y_k (rear axle), th_k (heading), v_k (speed), d_k (reported steering angle), and per transition
w_k (steering rate held during the step). The official checker integrates the KS model from the
reported state k with a constant input (steering rate, acceleration) and accepts state k+1 when the
rear-axle position differs by < 2 cm per axis and the heading by < 0.03 rad. The plan therefore treats
these differences as bounded slacks (E per axis, H for the heading); the acceleration of step k is
(v_{k+1} - v_k) / dt so the velocity is matched exactly.

The cost is the official SM1 cost (discrete Simpson weights of scipy) with the lane orientation of the
official route matcher. The problem is solved by sequential quadratic programming (OSQP) with a trust
region and elastic (penalized) constraints.
"""
import math
import numpy as np
import scipy.sparse as sp
from scipy.integrate import simpson
import osqp
try:
    import clarabel
except ImportError:  # pragma: no cover
    clarabel = None

_WCACHE = {}


def simpson_weights(n, dt):
    key = (n, dt)
    if key not in _WCACHE:
        eye = np.eye(n)
        _WCACHE[key] = np.array([simpson(eye[i], dx=dt) for i in range(n)])
    return _WCACHE[key]


class Car:
    def __init__(self, p):
        self.a = p.a
        self.b = p.b
        self.lwb = p.a + p.b
        self.l = p.l
        self.w = p.w
        self.dmax = p.steering.max
        self.wmax = p.steering.v_max
        self.amax = p.longitudinal.a_max
        self.vsw = p.longitudinal.v_switch


def ks_step(x, w, a, dt, lwb, sub=8):
    """Vectorized RK4 integration of KS: x = (..., 5) [X, Y, delta, v, theta]; w, a = (...)."""
    h = dt / sub
    x = np.array(x, dtype=float)

    def f(s):
        return np.stack((s[..., 3] * np.cos(s[..., 4]), s[..., 3] * np.sin(s[..., 4]), np.broadcast_to(w, s[..., 0].shape),
                         np.broadcast_to(a, s[..., 0].shape), s[..., 3] / lwb * np.tan(s[..., 2])), axis=-1)
    for _ in range(sub):
        k1 = f(x)
        k2 = f(x + 0.5 * h * k1)
        k3 = f(x + 0.5 * h * k2)
        k4 = f(x + h * k3)
        x = x + h / 6.0 * (k1 + 2 * k2 + 2 * k3 + k4)
    return x


class Problem:
    """Everything the optimizer needs about one planning task."""

    def __init__(self, car, dt, x0, N, lane_ref, goal_halfplanes=None, goal_heading=None, road=None,
                 E=0.0193, H=0.029, wmax_frac=1.0, extra_lin=None):
        self.car = car
        self.dt = dt
        self.x0 = np.asarray(x0, float)  # rear X, Y, delta, v, theta
        self.N = N
        self.lane_ref = lane_ref  # callable(centers (n,2), thetas (n,)) -> (theta_ref (n,), dtheta_ref/dcenter (n,2))
        self.goal_halfplanes = goal_halfplanes  # list of (normal(2), offset): normal . center <= offset
        self.goal_heading = goal_heading  # (lo, hi) or None
        self.road = road  # object with .sd(points) -> (dist, grad) signed distance inside > 0
        self.E = E
        self.H = H
        self.wmax = car.wmax * wmax_frac
        self.wbound = car.wmax
        self.wmode = None
        self.u0safe = None
        self.u0mask = None
        self.obst = None
        self.predicted_boxes = []
        self.center_hp = None
        self.obst_margin = 0.3
        self.obst_act = 3.0
        self.extra_lin = extra_lin  # optional callable(z) -> list of (row dict, lo, hi)
        self.exact = True  # exact KS: zero transition residual, steering angle integrates the steering rate
        self.fric = 0.97  # usable fraction of the friction circle (a_max)


# variable layout: for k in 0..N: X, Y, th, v, d  (5 per step), then w_0..w_{N-1}
def idx(N):
    nx = 5 * (N + 1)
    return dict(X=lambda k: 5 * k, Y=lambda k: 5 * k + 1, th=lambda k: 5 * k + 2, v=lambda k: 5 * k + 3,
                d=lambda k: 5 * k + 4, w=lambda k: nx + k, n=nx + N)


def unpack(z, N):
    S = z[:5 * (N + 1)].reshape(N + 1, 5)
    return S[:, 0], S[:, 1], S[:, 2], S[:, 3], S[:, 4], z[5 * (N + 1):5 * (N + 1) + N]


def transition_residual(pb, z):
    """Residual R_k = state_{k+1}(reported) - KS(state_k, w_k, a_k) for (X, Y, th); shape (N, 3)."""
    N = pb.N
    X, Y, th, v, d, w = unpack(z, N)
    a = (v[1:] - getattr(pb, 'ev', 0.0) - v[:-1]) / pb.dt
    xs = np.stack((X[:-1], Y[:-1], d[:-1], v[:-1], th[:-1]), axis=-1)
    nxt = ks_step(xs, w, a, pb.dt, pb.car.lwb)
    return np.stack((X[1:] - nxt[:, 0], Y[1:] - nxt[:, 1], th[1:] - nxt[:, 4]), axis=-1), nxt


def transition_jacobian(pb, z, eps=1e-6):
    """d(next X, Y, th)/d(X_k, Y_k, d_k, v_k, th_k, w_k, v_{k+1}) by central differences, shape (N, 3, 7)."""
    N = pb.N
    X, Y, th, v, d, w = unpack(z, N)
    base = np.stack((X[:-1], Y[:-1], d[:-1], v[:-1], th[:-1]), axis=-1)
    J = np.zeros((N, 3, 7))
    # columns: 0 X_k, 1 Y_k, 2 d_k, 3 v_k, 4 th_k, 5 w_k, 6 v_{k+1}
    J[:, 0, 0] = 1.0
    J[:, 1, 1] = 1.0
    vn = v[1:] - getattr(pb, 'ev', 0.0)
    for col in (2, 3, 4, 5, 6):
        outs = []
        for sgn in (1, -1):
            xs = base.copy()
            ww = w.copy()
            vv = vn.copy()
            if col in (2, 3, 4):
                xs[:, col] += sgn * eps
            elif col == 5:
                ww = ww + sgn * eps
            else:
                vv = vv + sgn * eps
            a = (vv - xs[:, 3]) / pb.dt
            outs.append(ks_step(xs, ww, a, pb.dt, pb.car.lwb)[:, [0, 1, 4]])
        J[:, :, col] = (outs[0] - outs[1]) / (2 * eps)
    return J


def u0_residual(pb, z):
    """Residual if the checker's minimizer stops at its starting point u = (0, 0); shape (N, 3)."""
    N = pb.N
    X, Y, th, v, d, w = unpack(z, N)
    xs = np.stack((X[:-1], Y[:-1], d[:-1], v[:-1], th[:-1]), axis=-1)
    nxt = ks_step(xs, 0.0, 0.0, pb.dt, pb.car.lwb)
    return np.stack((X[1:] - nxt[:, 0], Y[1:] - nxt[:, 1], th[1:] - nxt[:, 4]), axis=-1)


def u0_jacobian(pb, z, eps=1e-6):
    """d(next X, Y, th at u=0)/d(X_k, Y_k, d_k, v_k, th_k), shape (N, 3, 5)."""
    N = pb.N
    X, Y, th, v, d, w = unpack(z, N)
    base = np.stack((X[:-1], Y[:-1], d[:-1], v[:-1], th[:-1]), axis=-1)
    J = np.zeros((N, 3, 5))
    J[:, 0, 0] = 1.0
    J[:, 1, 1] = 1.0
    for col in (2, 3, 4):
        outs = []
        for sgn in (1, -1):
            xs = base.copy()
            xs[:, col] += sgn * eps
            outs.append(ks_step(xs, 0.0, 0.0, pb.dt, pb.car.lwb)[:, [0, 1, 4]])
        J[:, :, col] = (outs[0] - outs[1]) / (2 * eps)
    return J


def goal_heading_shifted(pb, thN):
    """Goal heading interval shifted by a multiple of 2 pi to the branch nearest to thN."""
    lo, hi = pb.goal_heading
    mid = 0.5 * (lo + hi)
    m = round((thN - mid) / (2 * math.pi))
    return lo + 2 * math.pi * m, hi + 2 * math.pi * m


def ego_circles(pb):
    l, w = pb.car.l, pb.car.w
    return np.array([-l / 3.0, 0.0, l / 3.0]), math.hypot(l / 6.0, w / 2.0)


def obstacle_violation(pb, z):
    if getattr(pb, 'obst', None) is None:
        return 0.0
    Cs, Rs = pb.obst
    C = centers(pb, z)
    th = z[2:5 * (pb.N + 1):5]
    off, re = ego_circles(pb)
    v = 0.0
    for k in range(1, pb.N + 1):
        if len(Rs[k]) == 0:
            continue
        u = np.array([math.cos(th[k]), math.sin(th[k])])
        for o in off:
            p = C[k] + o * u
            dist = np.linalg.norm(Cs[k] - p, axis=1)
            v += float(np.sum(np.maximum(0.0, re + Rs[k] + pb.obst_margin - dist)))
    return v


def centers(pb, z):
    X, Y, th, v, d, w = unpack(z, pb.N)
    return np.stack((X + pb.car.b * np.cos(th), Y + pb.car.b * np.sin(th)), axis=-1)


def cost_terms(pb, z, theta_ref):
    N, dt = pb.N, pb.dt
    X, Y, th, v, d, w = unpack(z, N)
    wL = simpson_weights(N + 1, dt)
    wA = simpson_weights(N, dt)
    a = np.diff(v) / dt
    sr = np.diff(d) / dt
    dth = np.arctan2(np.sin(th - theta_ref), np.cos(th - theta_ref))
    return dict(A=50 * wA @ a ** 2, L=wL @ v, SA=50 * wL @ d ** 2, SR=50 * wA @ sr ** 2, O=50 * wL @ dth ** 2)



def update_ev(pb, z):
    """Velocity residual the checker's minimizer settles on: ev = -R . dKS/dv_next (acceleration consistency)."""
    if not getattr(pb, 'consistent', True):
        pb.ev = np.zeros(pb.N)
        return
    for _ in range(3):
        R, _ = transition_residual(pb, z)
        J = transition_jacobian(pb, z)
        pb.ev = -np.sum(R * J[:, :, 6], axis=1)


def consistency(pb, z):
    R, _ = transition_residual(pb, z)
    J = transition_jacobian(pb, z)
    g = J[:, :, 5] / np.maximum(np.linalg.norm(J[:, :, 5], axis=1, keepdims=True), 1e-12)
    return np.sum(R * g, axis=1)


def body_fracs(pb):
    """longitudinal positions (fractions of the vehicle length) of the body points kept inside the road:
    the corners plus pb.side_pts points along each long side (a reflex road corner can otherwise enter the
    vehicle's side between its corners)."""
    n = int(getattr(pb, 'side_pts', 0) or 0)
    return tuple(np.linspace(-0.5, 0.5, n + 2))


def body_corners(pb, c, th):
    """the four vehicle corners for centre c and heading th, each with its derivative w.r.t. the heading
    (the optimization variables are the rear-axle position and the heading)"""
    car = pb.car
    u = np.array([math.cos(th), math.sin(th)]); nn = np.array([-u[1], u[0]])
    out = []
    for sl in (-0.5, 0.5):
        for sw in (-0.5, 0.5):
            out.append((c + sl * car.l * u + sw * car.w * nn, (car.b + sl * car.l) * nn - sw * car.w * u))
    return out


def road_vertex_terms(pb, C, th):
    """Road-boundary vertices near the vehicle must stay outside the vehicle rectangle (plus the road margin):
    covers boundary corners that enter the vehicle's side between its own corner points.
    Returns a list of (k, g, dX, dY, dth) with g >= margin required; g = signed distance of the vertex to the
    nearest face of the rectangle of step k (positive outside), derivatives w.r.t. the rear axle and heading."""
    V = getattr(pb.road, 'vertices', None)
    if V is None or len(V) == 0:
        return []
    car = pb.car
    out = []
    reach = 0.5 * math.hypot(car.l, car.w) + 1.0
    for k in range(1, pb.N + 1):
        d = V - C[k]
        near = np.nonzero(np.abs(d[:, 0]) + np.abs(d[:, 1]) < 1.5 * reach)[0]
        if len(near) == 0:
            continue
        u = np.array([math.cos(th[k]), math.sin(th[k])]); nn = np.array([-u[1], u[0]])
        for j in near:
            xp = float(u @ d[j]); yp = float(nn @ d[j])
            gx = abs(xp) - 0.5 * car.l; gy = abs(yp) - 0.5 * car.w
            if gx > 0.6 or gy > 0.6:
                continue
            if gy >= gx:  # side face
                s = 1.0 if yp >= 0 else -1.0
                out.append((k, gy, -s * nn[0], -s * nn[1], s * (-xp - car.b)))
            else:  # front / rear face
                s = 1.0 if xp >= 0 else -1.0
                out.append((k, gx, -s * u[0], -s * u[1], s * yp))
    return out


def friction_values(pb, z):
    """Friction-circle use at the start state of every step: a_k^2 + (v_k^2 tan(d_k) / lwb)^2, shape (N,)."""
    X, Y, th, v, d, w = unpack(z, pb.N)
    a = np.diff(v) / pb.dt
    return a ** 2 + (v[:-1] ** 2 * np.tan(d[:-1]) / pb.car.lwb) ** 2


def steer_residual(pb, z):
    X, Y, th, v, d, w = unpack(z, pb.N)
    return d[1:] - d[:-1] - pb.dt * w


def exact_violation(pb, z):
    R, _ = transition_residual(pb, z)
    v = np.sum(np.maximum(0, np.abs(R[:, :2]) - np.reshape(pb.E, (-1, 1)) if np.ndim(pb.E) else np.abs(R[:, :2]) - pb.E)) \
        + np.sum(np.maximum(0, np.abs(R[:, 2]) - pb.H))
    if getattr(pb, 'consistent', True):
        c = consistency(pb, z)
        md = np.asarray(pb.wmode) if getattr(pb, 'wmode', None) is not None else np.zeros(pb.N)
        v += float(np.sum(np.where(md == 0, np.abs(c), np.where(md > 0, np.maximum(0, -c), np.maximum(0, c)))))
    if getattr(pb, 'u0safe', None) is not None:
        E0, H0 = pb.u0safe
        R0 = u0_residual(pb, z)
        if getattr(pb, 'u0mask', None) is not None:
            R0 = R0[np.asarray(pb.u0mask, bool)]
        v += float(np.sum(np.maximum(0, np.abs(R0[:, :2]) - E0)) + np.sum(np.maximum(0, np.abs(R0[:, 2]) - H0)))
    if getattr(pb, 'exact', False):
        v += float(np.sum(np.abs(steer_residual(pb, z))))
        lim = (pb.fric * pb.car.amax) ** 2
        v += float(np.sum(np.maximum(0.0, friction_values(pb, z) - lim)) / (2 * pb.fric * pb.car.amax))
    v += obstacle_violation(pb, z)
    if pb.predicted_boxes:
        from forecast import linear_separations
        v += sum(max(0.0,-gap) for gap,_ in linear_separations(pb,z))
    C = centers(pb, z)
    th = z[2:5 * (pb.N + 1):5]
    for k0, k1, nx, ny, off in (getattr(pb, 'center_hp', None) or []):
        for k in range(max(1, int(k0)), min(pb.N, int(k1)) + 1):
            v += max(0.0, nx * C[k][0] + ny * C[k][1] - off)
    for k0, k1, nx, ny, off in (getattr(pb, 'body_hp', None) or []):  # all four vehicle corners: n . p <= off
        for k in range(max(1, int(k0)), min(pb.N, int(k1)) + 1):
            for p, _ in body_corners(pb, C[k], th[k]):
                v += max(0.0, nx * p[0] + ny * p[1] - off)
    if pb.goal_halfplanes:
        for nrm, off in pb.goal_halfplanes[0]:
            v += max(0.0, nrm @ C[-1] - off)
    if pb.goal_heading is not None:
        glo, ghi = goal_heading_shifted(pb, th[-1])
        v += max(0.0, glo - th[-1]) + max(0.0, th[-1] - ghi)
    if pb.road is not None:
        car = pb.car
        pts = []
        for k in range(1, pb.N + 1):
            u = np.array([math.cos(th[k]), math.sin(th[k])]); nn = np.array([-u[1], u[0]])
            for sl in body_fracs(pb):
                for sw in (-0.5, 0.5):
                    pts.append(C[k] + sl * car.l * u + sw * car.w * nn)
        d, _ = pb.road.sd(np.array(pts))
        v += float(np.sum(np.maximum(0.0, pb.road.margin - d)))
        for k, g, dX, dY, dth in road_vertex_terms(pb, C, th):
            v += max(0.0, pb.road.margin - g)
    return float(v)


def exact_cost(pb, z):
    C = centers(pb, z)
    _, _, th, v, d, _ = unpack(z, pb.N)
    ref, _ = pb.lane_ref(C, th, v, d)
    ct = cost_terms(pb, z, ref)
    return sum(ct.values()), ct


def build_qp(pb, z, trust, rho):
    N, dt, car = pb.N, pb.dt, pb.car
    I = idx(N)
    n = I['n']
    wL = simpson_weights(N + 1, dt)
    wA = simpson_weights(N, dt)
    R, nxt = transition_residual(pb, z)
    J = transition_jacobian(pb, z)
    C = centers(pb, z)
    X, Y, th, v, d, w = unpack(z, N)
    theta_ref, gref = pb.lane_ref(C, th, v, d, gradient=True)
    Pi, Pj, Pv = [], [], []
    q = np.zeros(n)

    def padd(i, j, val):
        Pi.append(i); Pj.append(j); Pv.append(val)
    for k in range(N + 1):
        q[I['v'](k)] += wL[k]
        padd(I['d'](k), I['d'](k), 2 * 50 * wL[k])
    for k in range(N):
        c = 50 * wA[k] / dt ** 2
        for key in ('v', 'd'):
            i0, i1 = I[key](k), I[key](k + 1)
            padd(i0, i0, 2 * c); padd(i1, i1, 2 * c); padd(i0, i1, -2 * c); padd(i1, i0, -2 * c)
    for k in range(N + 1):
        g = gref[k]
        dcdth = np.array([-car.b * math.sin(th[k]), car.b * math.cos(th[k])])
        grad = {I['X'](k): -g[0], I['Y'](k): -g[1], I['th'](k): 1.0 - g @ dcdth}
        r0 = math.atan2(math.sin(th[k] - theta_ref[k]), math.cos(th[k] - theta_ref[k]))
        c = 50 * wL[k]
        off = r0 - sum(gv * z[i] for i, gv in grad.items())
        for i, gi in grad.items():
            q[i] += 2 * c * off * gi
            for j, gj in grad.items():
                padd(i, j, 2 * c * gi * gj)
    rows, lo, hi = [], [], []

    def add(row, l, h):
        rows.append(row); lo.append(l); hi.append(h)
    for k in range(N):
        cols = [I['X'](k), I['Y'](k), I['d'](k), I['v'](k), I['th'](k), I['w'](k), I['v'](k + 1)]
        nxt_cols = [I['X'](k + 1), I['Y'](k + 1), I['th'](k + 1)]
        Ek = pb.E[k] if np.ndim(pb.E) else pb.E
        Hk = pb.H[k] if np.ndim(pb.H) else pb.H
        bnd = [Ek, Ek, Hk]
        lin = []
        for r in range(3):
            row = {nxt_cols[r]: 1.0}
            for cc, jv in zip(cols, J[k, r]):
                if jv != 0.0:
                    row[cc] = row.get(cc, 0.0) - jv
            base = R[k, r] - sum(val * z[i] for i, val in row.items())
            add(row, -bnd[r] - base, bnd[r] - base)
            lin.append((row, base))
        if getattr(pb, 'consistent', True):
            # the checker's minimizer must not move the steering rate: R . dKS/dw = 0
            g = J[k, :, 5]
            g = g / max(np.linalg.norm(g), 1e-12)
            row = {}
            base = 0.0
            for r in range(3):
                for i, val in lin[r][0].items():
                    row[i] = row.get(i, 0.0) + g[r] * val
                base += g[r] * lin[r][1]
            mode = int(pb.wmode[k]) if getattr(pb, 'wmode', None) is not None else 0
            if mode == 0:
                add(row, -base, -base)
            elif mode > 0:
                add(row, -base, np.inf)
            else:
                add(row, -np.inf, -base)
    if getattr(pb, 'exact', False):
        lim = (pb.fric * car.amax) ** 2
        fv = friction_values(pb, z)
        for k in range(N):
            add({I['d'](k + 1): 1.0, I['d'](k): -1.0, I['w'](k): -dt}, 0.0, 0.0)
            if fv[k] > 0.3 * lim:
                ak = (v[k + 1] - v[k]) / dt
                lat = v[k] ** 2 * math.tan(d[k]) / car.lwb
                dlat_dv = 2 * v[k] * math.tan(d[k]) / car.lwb
                dlat_dd = v[k] ** 2 / (car.lwb * math.cos(d[k]) ** 2)
                row = {I['v'](k + 1): 2 * ak / dt, I['v'](k): -2 * ak / dt + 2 * lat * dlat_dv, I['d'](k): 2 * lat * dlat_dd}
                base = fv[k] - sum(rv * z[i] for i, rv in row.items())
                sc = 1.0 / (2 * pb.fric * car.amax)
                add({i: rv * sc for i, rv in row.items()}, -np.inf, (lim - base) * sc)
    if getattr(pb, 'u0safe', None) is not None:
        E0, H0 = pb.u0safe
        R0 = u0_residual(pb, z)
        J0 = u0_jacobian(pb, z)
        mask = getattr(pb, 'u0mask', None)
        for k in range(N):
            if mask is not None and not mask[k]:
                continue
            cols = [I['X'](k), I['Y'](k), I['d'](k), I['v'](k), I['th'](k)]
            nxt_cols = [I['X'](k + 1), I['Y'](k + 1), I['th'](k + 1)]
            bnd = [E0, E0, H0]
            for r in range(3):
                row = {nxt_cols[r]: 1.0}
                for cc, jv in zip(cols, J0[k, r]):
                    if jv != 0.0:
                        row[cc] = row.get(cc, 0.0) - jv
                base = R0[k, r] - sum(val * z[i] for i, val in row.items())
                add(row, -bnd[r] - base, bnd[r] - base)
    if pb.goal_halfplanes:
        k = N
        dcdth = np.array([-car.b * math.sin(th[k]), car.b * math.cos(th[k])])
        for nrm, off in pb.goal_halfplanes[0]:
            row = {I['X'](k): nrm[0], I['Y'](k): nrm[1], I['th'](k): nrm @ dcdth}
            base = nrm @ C[k] - sum(rv * z[i] for i, rv in row.items())
            add(row, -np.inf, off - base)
    if pb.goal_heading is not None:
        add({I['th'](N): 1.0}, *goal_heading_shifted(pb, th[N]))
    if pb.road is not None:
        pts, meta = [], []
        for k in range(1, N + 1):
            u = np.array([math.cos(th[k]), math.sin(th[k])]); nn = np.array([-u[1], u[0]])
            for sl in body_fracs(pb):
                for sw in (-0.5, 0.5):
                    pts.append(C[k] + sl * car.l * u + sw * car.w * nn)
                    meta.append((k, (car.b + sl * car.l) * nn - sw * car.w * u))
        dd, gg = pb.road.sd(np.array(pts))
        for (k, dpdth), dist, grad in zip(meta, dd, gg):
            if dist > 1.0:
                continue
            row = {I['X'](k): grad[0], I['Y'](k): grad[1], I['th'](k): grad @ dpdth}
            base = dist - sum(rv * z[i] for i, rv in row.items())
            add(row, pb.road.margin - base, np.inf)
        for k, g, dX, dY, dth in road_vertex_terms(pb, C, th):
            row = {I['X'](k): dX, I['Y'](k): dY, I['th'](k): dth}
            base = g - sum(rv * z[i] for i, rv in row.items())
            add(row, pb.road.margin - base, np.inf)
    for k0, k1, nx, ny, off in (getattr(pb, 'center_hp', None) or []):
        for k in range(max(1, int(k0)), min(N, int(k1)) + 1):
            dcdth = np.array([-car.b * math.sin(th[k]), car.b * math.cos(th[k])])
            row = {I['X'](k): nx, I['Y'](k): ny, I['th'](k): float(np.array([nx, ny]) @ dcdth)}
            base = nx * C[k][0] + ny * C[k][1] - sum(rv * z[i] for i, rv in row.items())
            add(row, -np.inf, off - base)
    for k0, k1, nx, ny, off in (getattr(pb, 'body_hp', None) or []):
        for k in range(max(1, int(k0)), min(N, int(k1)) + 1):
            for p, dpdth in body_corners(pb, C[k], th[k]):
                row = {I['X'](k): nx, I['Y'](k): ny, I['th'](k): float(nx * dpdth[0] + ny * dpdth[1])}
                base = nx * p[0] + ny * p[1] - sum(rv * z[i] for i, rv in row.items())
                add(row, -np.inf, off - base)
    if getattr(pb, 'obst', None) is not None:
        Cs, Rs = pb.obst
        off, re = ego_circles(pb)
        for k in range(1, N + 1):
            if len(Rs[k]) == 0:
                continue
            u = np.array([math.cos(th[k]), math.sin(th[k])]); nn = np.array([-u[1], u[0]])
            for o in off:
                p = C[k] + o * u
                dpdth = (car.b + o) * nn
                diff = p - Cs[k]
                dist = np.linalg.norm(diff, axis=1)
                need = re + Rs[k] + pb.obst_margin
                for j in np.where(dist < need + pb.obst_act)[0]:
                    nv = diff[j] / max(dist[j], 1e-9)
                    row = {I['X'](k): nv[0], I['Y'](k): nv[1], I['th'](k): float(nv @ dpdth)}
                    base = dist[j] - sum(rv * z[i] for i, rv in row.items())
                    add(row, need[j] - base, np.inf)
    if pb.predicted_boxes:
        from forecast import linear_separations
        for gap,row in linear_separations(pb,z):
            add(row, sum(coeff*z[i] for i,coeff in row.items())-gap, np.inf)
    if pb.extra_lin is not None:
        for row, l, h in pb.extra_lin(pb, z):
            add(row, l, h)
    m = len(rows)
    nt = n + 2 * m
    Ai, Aj, Av = [], [], []
    for r, row in enumerate(rows):
        for j, val in row.items():
            Ai.append(r); Aj.append(j); Av.append(val)
        Ai.append(r); Aj.append(n + r); Av.append(1.0)
        Ai.append(r); Aj.append(n + m + r); Av.append(-1.0)
    zlo = np.full(nt, -np.inf)
    zhi = np.full(nt, np.inf)
    for k in range(N + 1):
        for key, tk in (('X', 'XY'), ('Y', 'XY'), ('th', 'th'), ('v', 'v'), ('d', 'd')):
            i = I[key](k)
            zlo[i] = z[i] - trust[tk]
            zhi[i] = z[i] + trust[tk]
        i = I['d'](k)
        zlo[i] = max(zlo[i], -car.dmax * 0.9999)
        zhi[i] = min(zhi[i], car.dmax * 0.9999)
        i = I['v'](k)
        zlo[i] = max(zlo[i], 0.0)
    for k in range(N):
        i = I['w'](k)
        wc = pb.wmax[k] if np.ndim(pb.wmax) else pb.wmax
        mode = int(pb.wmode[k]) if getattr(pb, 'wmode', None) is not None else 0
        if mode != 0:
            zlo[i] = zhi[i] = mode * pb.wbound
        else:
            zlo[i] = min(max(z[i] - trust['w'], -wc), wc)
            zhi[i] = max(min(z[i] + trust['w'], wc), -wc)
    # Keep every QP solve in a fixed neighbourhood of the online integrated seed.
    zlo[:n] = np.maximum(zlo[:n], pb.local_low)
    zhi[:n] = np.minimum(zhi[:n], pb.local_high)
    for j in range(5):
        zlo[j] = zhi[j] = z[j]
    zlo[n:] = 0.0
    for i in range(nt):
        Ai.append(m + i); Aj.append(i); Av.append(1.0)
    A = sp.csc_matrix((Av, (Ai, Aj)), shape=(m + nt, nt))
    P = sp.csc_matrix((Pv, (Pi, Pj)), shape=(nt, nt)) + 1e-8 * sp.eye(nt)
    qf = np.r_[q, np.full(2 * m, rho)]
    L_ = np.r_[np.array(lo, float), zlo]
    U_ = np.r_[np.array(hi, float), zhi]
    L_ = np.where(np.isfinite(L_), L_, -1e20)
    U_ = np.where(np.isfinite(U_), U_, 1e20)
    return P, qf, A, L_, U_, n


def qp_solve(P, q, A, L_, U_):
    """min 0.5 x'Px + q'x s.t. L <= Ax <= U (Clarabel interior point; OSQP if Clarabel is missing)."""
    if clarabel is not None:
        A = A.tocsr()
        eq = np.abs(U_ - L_) < 1e-14
        r_eq = np.where(eq)[0]
        r_up = np.where(~eq & (U_ < 1e19))[0]
        r_lo = np.where(~eq & (L_ > -1e19))[0]
        Ab = sp.vstack([A[r_eq], A[r_up], -A[r_lo]]).tocsc()
        b = np.r_[U_[r_eq], U_[r_up], -L_[r_lo]]
        cones = [clarabel.ZeroConeT(len(r_eq)), clarabel.NonnegativeConeT(len(r_up) + len(r_lo))]
        st = clarabel.DefaultSettings()
        st.verbose = False
        st.tol_gap_abs = 1e-10
        st.tol_gap_rel = 1e-10
        st.tol_feas = 1e-10
        st.max_iter = 300
        sol = clarabel.DefaultSolver(sp.triu(P).tocsc(), q, Ab, b, cones, st).solve()
        status = str(sol.status)
        ok = status in ('Solved', 'AlmostSolved')
        return (np.array(sol.x) if ok else None), ok, status
    solver = osqp.OSQP()
    solver.setup(sp.triu(P).tocsc(), q, A, L_, U_, verbose=False, eps_abs=1e-10, eps_rel=1e-10,
                 max_iter=400000, polish=True)
    res = solver.solve()
    ok = res.x is not None and res.info.status_val in (1, 2)
    return res.x, ok, res.info.status


def solve(pb, z_init, iters=60, rho=1e3, verbose=False, tol=1e-6):
    """Trust-region SQP on merit = SM1 + rho * violation. z_init row k=0 is overwritten by pb.x0."""
    N = pb.N
    z = np.array(z_init, float).copy()
    z[0:5] = [pb.x0[0], pb.x0[1], pb.x0[4], pb.x0[3], pb.x0[2]]
    if getattr(pb, 'wmode', None) is not None:
        md = np.asarray(pb.wmode)
        w0 = z[5 * (N + 1):5 * (N + 1) + N]
        z[5 * (N + 1):5 * (N + 1) + N] = np.where(md != 0, md * pb.wbound, np.clip(w0, -1e9, 1e9))
    pb.ev = np.zeros(N)
    update_ev(pb, z)
    base_tr = dict(XY=0.8, th=0.08, v=0.8, d=0.08, w=0.2)
    scale = 1.0
    cost, _ = exact_cost(pb, z)
    merit = cost + rho * exact_violation(pb, z)
    hist = []
    for it in range(iters):
        trust = {k: v * scale for k, v in base_tr.items()}
        P, q, A, L_, U_, n = build_qp(pb, z, trust, rho)
        x, ok, status = qp_solve(P, q, A, L_, U_)
        if ok:
            zt = x[:n]
            ct, terms = exact_cost(pb, zt)
            vt = exact_violation(pb, zt)
            mt = ct + rho * vt
            step = float(np.max(np.abs(zt - z)))
        if ok and mt < merit - 1e-12:
            z = zt
            update_ev(pb, z)
            ct, terms = exact_cost(pb, z)
            merit = ct + rho * exact_violation(pb, z)
            hist.append((it, scale, step, ct, vt))
            if verbose:
                print(f'it {it:2d} scale {scale:.3g} step {step:.2e} cost {ct:.6f} viol {vt:.2e}',
                      {k: round(v, 4) for k, v in terms.items()}, flush=True)
            if step < tol:
                break
            if step > 0.8 * scale * base_tr['th'] / base_tr['th'] * 0 + 0.0:
                scale = min(scale * 1.5, 4.0)
        else:
            scale *= 0.35
            if verbose:
                print(f'it {it:2d} reject scale -> {scale:.3g}', status, flush=True)
            if scale < 1e-4:
                break
    cost, terms = exact_cost(pb, z)
    return z, dict(cost=cost, terms=terms, viol=exact_violation(pb, z), hist=hist)
