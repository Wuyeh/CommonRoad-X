"""Reroll the online incumbent solver branch with a physical terminal input change."""
import importlib
import tolopt


def candidates(planner,pb,z,start,t0,sc,scorer,prefix,branch):
    family, target, sign = branch
    solver = importlib.import_module("branch_"+family)
    args = (planner,pb,z,start,t0,sc,scorer,prefix)
    proposals = solver.candidates(*args,target) if family=="basins" else solver.candidates(*args)
    for name, states in proposals:
        if name != target:
            continue
        physical = planner._z_from_states(states, planner.car, pb.dt)
        _, _, _, speed, _, rates = tolopt.unpack(physical,pb.N)
        rates[-1] += sign*1.7e-9
        speed[-1] -= sign*pb.dt*1.1e-9
        perturbed = planner._rollout(pb,physical,start,t0)
        if perturbed is not None:
            yield name+"-terminal-control", perturbed
        return
