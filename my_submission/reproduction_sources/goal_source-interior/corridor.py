"""Refine controls against observed road geometry and predicted OBBs."""
import math
import numpy as np
import roadcontacts
import tolopt
import traffic


def toward_separation(ego, car, other, index):
    center = ego.position
    op = other['P'][index]
    relative = center - op
    if np.linalg.norm(relative) > 10:
        return None
    directions = []
    for yaw in (ego.orientation, other['T'][index]):
        tang = np.array([math.cos(yaw), math.sin(yaw)])
        directions.extend((tang, np.array([-tang[1],tang[0]])))
    ego_axis = directions[:2]
    other_axis = directions[2:]
    estimates = []
    for n in directions:
        toward = n if relative @ n >= 0 else -n
        re = (car.l * abs(ego_axis[0] @ n) + car.w * abs(ego_axis[1] @ n))/2
        ro = (other['l'] * abs(other_axis[0] @ n) + other['w'] * abs(other_axis[1] @ n))/2
        estimates.append((float(relative @ toward - re - ro),toward,ro))
    gap, normal, radius = max(estimates,key=lambda r:r[0])
    return gap, normal, float(normal @ op + radius)


def traffic_planes(states, car, hypotheses, steps, margin):
    rows = []
    tight = []
    for k in range(1,min(steps+1,len(states))):
        for other in hypotheses:
            sep = toward_separation(states[k],car,other,k)
            if sep is None or sep[0] > margin + .07:
                continue
            gap,n,cut = sep
            rows.append([k,k,float(-n[0]),float(-n[1]),-cut-margin])
            tight.append((int(other['id']),k,round(gap,4)))
    return rows, tight


def repair(planner,pb,z,start,t0,boundary,sc,cfg):
    import scene
    original = pb.goal_halfplanes
    pb.active_edges, pb.active_vertices = set(),set()
    pb.geometry_center_bias = np.zeros((pb.N+1,2))
    pb.geometry_yaw_bias = np.zeros(pb.N+1)
    zbest = z
    for attempt in range(5):
        st = planner._rollout(pb,z,start,t0)
        if st is None:
            break
        hits = roadcontacts.contacts(st,pb.car,boundary)
        geom = np.array([s.position for s in st]) - tolopt.centers(pb,z)
        pb.geometry_center_bias = geom
        angles = tolopt.unpack(z,pb.N)[2]
        diff = np.array([s.orientation for s in st])-angles
        pb.geometry_yaw_bias = np.arctan2(np.sin(diff),np.cos(diff))
        if not hits:
            zbest = z
            break
        roadcontacts.add_contacts(pb,hits)
        pb.goal_halfplanes = [[(n,offset-n@geom[-1]) for n,offset in group] for group in original]
        print('road contact re-solve',attempt,[h['k'] for h in hits],flush=True)
        znew,_ = tolopt.solve(pb,z,iters=24,tol=2e-7)
        zbest,z = znew,znew
    return zbest
