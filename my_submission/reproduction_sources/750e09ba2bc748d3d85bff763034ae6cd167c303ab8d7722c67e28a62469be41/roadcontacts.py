"""Diagnose actual official boundary triangles on an unmodified exact KS rollout."""
import numpy as np
from commonroad_dc import pycrcc


def contacts(states, car, boundary):
    group, = boundary.obstacles()
    hits = []
    for k, s in enumerate(states):
        rect = pycrcc.RectOBB(car.l / 2, car.w / 2, float(s.orientation), *map(float, s.position))
        if not boundary.collide(rect):
            continue
        patches = []
        u = np.array([np.cos(s.orientation), np.sin(s.orientation)])
        left = np.array([-u[1], u[0]])
        for poly in group.window_query(rect.getAABB()).unpack():
            if not poly.collide(rect):
                continue
            vs = np.unique(np.array(poly.vertices(), dtype=float),axis=0)
            if len(vs)!=3:
                raise ValueError(f"official thin boundary element has {len(vs)} distinct vertices")
            local = vs - s.position
            inside = np.maximum(abs(local@u) - car.l/2, abs(local@left) - car.w/2)
            patches.append({"triangle": vs.tolist(), "inside_vertex": np.flatnonzero(inside <= 0).tolist(),
                            "vertex_max_depth_m": max(0.0, -float(min(inside)))})
        if not patches:
            raise RuntimeError("official boundary hit without a local intersecting triangle")
        hits.append({"k": k, "triangles": patches})
    return hits


def add_contacts(pb, hits):
    """Only add a constraint at a time with an actual boundary overlap."""
    for hit in hits:
        k = hit["k"]
        if k == 0:
            raise ValueError("fixed physical initial pose overlaps road boundary")
        for patch in hit["triangles"]:
            triangle = tuple(tuple(pt) for pt in patch["triangle"])
            if patch["inside_vertex"]:
                for j in patch["inside_vertex"]:
                    pb.active_vertices.add((k,triangle[j]))
            else:
                # A corner can protrude through a triangle edge without containing a
                # triangle vertex. Such crossings need an exact separating-axis row.
                pb.active_edges.add((k,triangle))


def active_terms(pb, centers, headings):
    car = pb.car
    # Compare exact integrated physical poses with the internal SQP prediction.
    # This local linearization corrects the optimization constraint only.
    centers = centers + pb.geometry_center_bias
    headings = headings + pb.geometry_yaw_bias
    rows = []
    for k, pt in sorted(pb.active_vertices):
        u = np.array([np.cos(headings[k]), np.sin(headings[k])])
        left = np.array([-u[1],u[0]])
        vec = np.asarray(pt) - centers[k]
        local_x, local_y = vec@u, vec@left
        g_long, g_lat = abs(local_x)-car.l/2, abs(local_y)-car.w/2
        if g_lat >= g_long:
            sign = 1 if local_y >= 0 else -1
            rows.append((k,g_lat,-sign*left[0],-sign*left[1],sign*(-local_x-car.b)))
        else:
            sign = 1 if local_x >= 0 else -1
            rows.append((k,g_long,-sign*u[0],-sign*u[1],sign*local_y))
    for k, pts in sorted(pb.active_edges):
        triangle = np.asarray(pts)
        u = np.array([np.cos(headings[k]), np.sin(headings[k])])
        left = np.array([-u[1],u[0]])
        d = triangle - centers[k]
        candidates = []
        # Rectangle normals rotate with the heading. The active support point is
        # the closest triangle vertex in that direction.
        for n, half in ((u, car.l/2),(-u,car.l/2),(left,car.w/2),(-left,car.w/2)):
            i = np.argmin(d@n)
            candidates.append((float(d[i]@n-half),-n[0],-n[1],
                float(d[i]@[-n[1],n[0]]-car.b*left@n)))
        # Triangle normals are fixed world axes. The closest vehicle corner
        # provides the position and heading derivative of the directed gap.
        for a,b in zip(triangle, np.roll(triangle,-1,axis=0)):
            edge = b-a
            normal = np.array([-edge[1],edge[0]])/np.linalg.norm(edge)
            for n in (normal,-normal):
                su,sl = np.sign(u@n),np.sign(left@n)
                rear_offset = (car.b-car.l/2*su)*left + car.w/2*sl*u
                g = float(centers[k]@n-max(triangle@n) - car.l/2*abs(u@n) - car.w/2*abs(left@n))
                candidates.append((g,n[0],n[1],float(rear_offset@n)))
        rows.append((k,*max(candidates,key=lambda row:row[0])))
    return rows

def nearby_gap(states,car,boundary,radius):
    """Minimum exact physical rectangle-to-official-triangle gap in the specified window."""
    from shapely.geometry import Polygon
    group, = boundary.obstacles()
    closest = radius
    step = None
    for k,s in enumerate(states):
        c = np.asarray(s.position,dtype=float)
        u = np.array([np.cos(s.orientation),np.sin(s.orientation)])
        left = np.array([-u[1],u[0]])
        points = np.array([c+a*car.l/2*u+b*car.w/2*left for a,b in ((1,1),(1,-1),(-1,-1),(-1,1))])
        half = np.max(np.abs(points-c),axis=0)+radius
        candidates = group.window_query(pycrcc.RectAABB(*map(float,half),*map(float,c))).unpack()
        if not candidates: continue
        rect = Polygon(points)
        for tri in candidates:
            dist = float(rect.distance(Polygon(tri.vertices())))
            if dist < closest:
                closest,step = dist,k
    return dict(radius_m=radius,minimum_gap_m=(closest if step is not None else None),step=step)
