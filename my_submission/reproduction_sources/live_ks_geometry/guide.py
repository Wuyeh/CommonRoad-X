"""Linearized center-in-lane constraints for the selected route's true lanelet polygons."""
import numpy as np
import scipy.sparse as sparse
import shapely
from shapely.affinity import translate
from commonroad_route_planner.route_planner import RoutePlanner
from commonroad_route_planner.reference_path_planner import ReferencePathPlanner
from support import rot, unit


class LanePolygon:
    def __init__(self, boundary, scenario, problem, car):
        network=scenario.lanelet_network
        routes=RoutePlanner(network,problem).plan_routes()
        selected=ReferencePathPlanner(network,problem,routes).plan_shortest_reference_path()
        lanelets=[network.find_lanelet_by_id(i).polygon.shapely_object for i in selected.lanelet_ids]
        x,y=problem.initial_state.position
        self.region=translate(shapely.union_all(lanelets),xoff=-x,yoff=-y)
        self.edges=self.region.boundary
        self.car=car
        self.road=boundary

    def rows(self,z,margin,**options):
        rows,bounds=self.road.rows(z,margin,**options)
        centers=z[:,:2]+self.car.b*unit(z[:,2]); points=shapely.points(centers)
        lines=shapely.shortest_line(points,self.edges)
        closest=shapely.get_coordinates(shapely.get_point(lines,-1))
        offsets=centers-closest
        distances=np.linalg.norm(offsets,axis=1)
        sign=np.where(shapely.covers(self.region,points),1.,-1.)
        normal=offsets*sign[:,None]/np.maximum(distances[:,None],1.e-10)
        signed=sign*distances
        # Place the center at least a quarter of the vehicle width inside its selected lanes.
        clearance=.25*self.car.w
        sel=np.flatnonzero((signed<clearance+1.5)&(np.arange(len(z))>0))
        if len(sel):
            heading_term=self.car.b*np.sum(normal*rot(unit(z[:,2])),axis=1)
            data=-np.column_stack((normal[sel],heading_term[sel])); cols=5*sel[:,None]+np.arange(3)
            rows.append(sparse.csr_matrix((data.ravel(),cols.ravel(),3*np.arange(len(sel)+1)),shape=(len(sel),z.size)))
            bounds.append(signed[sel]-clearance)
        return rows,bounds
