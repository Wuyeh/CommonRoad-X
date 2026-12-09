"""Convert applied control inputs directly to BMW KS states with the official integrator."""
import json
import math
import numpy as np
from commonroad.scenario.state import KSState


def rollout(dyn, initial, inputs, dt):
    start = KSState(time_step=int(initial.time_step),position=np.array(initial.position),
                    orientation=float(initial.orientation),velocity=float(initial.velocity),
                    steering_angle=float(getattr(initial, 'steering_angle', 0.) or 0.))
    states = [start]
    x, _ = dyn.state_to_array(start)
    for i, control in enumerate(inputs, 1):
        x = dyn.forward_simulation(x,control,dt,throw=False)
        if x is None:
            return []
        st = dyn.array_to_state(x,start.time_step+i)
        st.orientation = math.atan2(math.sin(st.orientation),math.cos(st.orientation))
        states.append(st)
    return states


def record_inputs(inputs):
    print('APPLIED_KS_INPUTS '+json.dumps(np.asarray(inputs).tolist(),separators=(',',':')),flush=True)
