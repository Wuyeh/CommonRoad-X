"""Build local separating rows for a public lead-vehicle forecast."""
import numpy as np


def leader_rows(scenario, initial, times, centers, origin, geometry, options):
    heading = float(initial.orientation)
    tangent = np.array([np.cos(heading), np.sin(heading)])
    left = tangent[::-1] * np.array([-1., 1.])
    start = np.asarray(initial.position) - origin
    progress = (centers - start) @ tangent
    lateral = (centers - start) @ left
    side = np.sign(lateral[-1])
    if np.abs(lateral[-1]) < 1.5:
        return []
    rows = []
    for ob in scenario.dynamic_obstacles:
        st = ob.state_at_time(initial.time_step)
        if st is None or np.cos(st.orientation - heading) < .94:
            continue
        delta = np.asarray(st.position) - np.asarray(initial.position)
        lead = delta @ tangent
        lat = delta @ left
        if lead <= 0. or abs(lat) > 2.3:
            continue
        direction = np.array([np.cos(st.orientation), np.sin(st.orientation)])
        course = times * st.velocity + .5 * options['forecast_a'] * times**2
        along = lead + course * (direction @ tangent)
        across = lat + course * (direction @ left)
        length = (geometry.l + float(getattr(ob.obstacle_shape, 'length', 4.6))) / 2.
        width = (geometry.w + float(getattr(ob.obstacle_shape, 'width', 1.85))) / 2.
        radius = length + options['fore_margin']
        # Smoothly engage the separating plane as the predicted front/rear extents approach.
        weight = np.clip((radius + 1.5 - abs(progress - along)) / 1.5, 0., 1.)
        support = (width + options['side_margin']) * weight
        for k in range(1, len(times)-1):
            if support[k] < .05 or side * (lateral[k]-across[k]) > support[k]+.6:
                continue
            normal = -side * left
            bound = float(normal @ start - side * across[k] - support[k]); rows.append((k,normal,bound))
    return rows
