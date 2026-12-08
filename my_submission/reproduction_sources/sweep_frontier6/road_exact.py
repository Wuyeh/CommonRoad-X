"""Drivable component from official boundary triangles, retaining the initial road."""
import numpy as np
import shapely

def drivable(network, start):
    from commonroad_dc.boundary import construction
    parts=construction.construct(network,['section_triangles','triangulation'])['triangulation'].unpack()
    block=shapely.union_all(shapely.polygons(np.array([t.vertices() for t in parts])))
    region=shapely.difference(shapely.envelope(block),block)
    return connected(region,start)

def connected(region,start):
    return next(p for p in shapely.get_parts(region) if p.covers(shapely.Point(start)))

def use(region,data):
    data['road']=region.wkb_hex
    data['vertices']=shapely.get_coordinates(region).tolist()
