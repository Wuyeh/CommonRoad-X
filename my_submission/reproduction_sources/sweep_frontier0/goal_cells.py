"""Convex subsets of the exact terminal position polygon observed in the scenario.

Start from covered Delaunay triangles, enlarge each by the neighboring
triangles whose convex hull still lies inside the goal. Keep maximal cells.
Only the final goal predicate determines whether a candidate is accepted.
"""
import numpy as np
import shapely
from shapely.ops import triangulate

def halfspaces(poly):
    p=np.asarray(poly.exterior.coords)
    if not poly.exterior.is_ccw:p=p[::-1]
    n=np.diff(p,axis=0)[:,[1,0]]*[1,-1]
    sizes=np.linalg.norm(n,axis=1)
    pick=sizes>1.e-12
    normal=n[pick]/sizes[pick,None]
    return np.column_stack((normal,np.sum(normal*p[:-1][pick],axis=1)))

def polygons(poly,origin):
    pieces=[]
    for region in shapely.get_parts(poly):
        hull=region.convex_hull
        if hull.difference(region).area<1.e-10:
            pieces.append(hull)
            continue
        tris=[t for t in triangulate(region) if t.difference(region).area<1.e-10]
        for start in tris:
            current=start
            for t in sorted(tris,key=lambda t:t.distance(start)):
                new=current.union(t).convex_hull
                if new.difference(region).area<1.e-10:current=new
            if not any(current.difference(p).area<1.e-10 for p in pieces):
                pieces=[p for p in pieces if p.difference(current).area>=1.e-10]+[current]
    point=shapely.Point(origin)
    pieces.sort(key=lambda p:(round(point.distance(p),9),-p.area))
    return pieces

def cells(poly,origin):
    return [halfspaces(p) for p in polygons(poly,origin)]
