"""Plan from the current public observation, then integrate the chosen physical inputs."""
import json, math
from pathlib import Path
from types import SimpleNamespace
import numpy as np
import shapely
from commonroad.common.solution import VehicleModel,VehicleType,CostFunction
from commonroad.scenario.state import KSState
from commonroad.scenario.trajectory import Trajectory
from commonroad_dc.feasibility.vehicle_dynamics import VehicleDynamics,VehicleParameterMapping
from planner.spec import PlannerSpec
from planner.common.scoring import CostFunctionEvaluator
from simulation.simulations import SimulationSettings
import guess
import road_exact
from goal_cells import cells
from support import Boundary,unit
from lane import LaneRef
from shooting import Shooting

ROOT=Path(__file__).parent
VT=VehicleType.BMW_320i


def rollout(dyn,initial,dt,z,b):
    controls=np.diff(z[:,[4,3]],axis=0)/dt
    start=KSState(position=np.asarray(initial.position),orientation=float(initial.orientation),steering_angle=float(getattr(initial,'steering_angle',0.) or 0.),velocity=float(initial.velocity),time_step=int(initial.time_step))
    x,_=dyn.state_to_array(start);states=[start]
    for k,u in enumerate(controls,1):
        x=dyn.forward_simulation(x,u,dt,throw=False)
        if x is None:return [],controls
        t=x[4];states.append(KSState(position=x[:2]+b*unit(t),orientation=float(math.atan2(math.sin(t),math.cos(t))),velocity=float(x[3]),steering_angle=float(x[2]),time_step=start.time_step+k))
    return states,controls


class StrictPlanner:
    def solve(self,sc,pp,settings=None):
        horizons=json.loads((ROOT/'horizons.json').read_text());sid=str(sc.scenario_id);n=horizons[sid];opts=dict(initial='line',margin=5.e-6,iterations=25,reference='finite',cell=0)
        if (ROOT/'settings.json').exists():
            config=json.loads((ROOT/'settings.json').read_text());opts.update(config.get('default',{}));opts.update(config.get('scenarios',{}).get(sid,{}))
        if settings:opts.update(settings)
        n=opts.get('N',n);dt=float(sc.dt);par=VehicleParameterMapping.from_vehicle_type(VT);dyn=VehicleDynamics.from_model(VehicleModel.KS,VT)
        car=SimpleNamespace(b=par.b,lwb=par.a+par.b,l=par.l,w=par.w,amax=par.longitudinal.a_max,vsw=par.longitudinal.v_switch,dmax=par.steering.max,wmax=par.steering.v_max)
        initial=pp.initial_state; h=getattr(pp.goal.state_list[0],'orientation',None);heading=None if h is None else (h.start,h.end)
        if opts['initial']=='line':flat,_=guess.line_guess(sc,pp,car,n,dt)
        else:flat,_=guess.path_guess(sc,pp,car,n,dt,lat_decay=opts.get('decay',25.))
        z=flat[:5*(n+1)].reshape(-1,5);z[0]=[*np.asarray(initial.position)-car.b*unit(initial.orientation),initial.orientation,initial.velocity,float(getattr(initial,'steering_angle',0.) or 0.)]
        if opts.get('origin',True):
            offset=np.array(initial.position);z[:,:2]-=offset
        else:offset=np.zeros(2)
        from shapely.affinity import translate
        region=translate(road_exact.drivable(sc,initial.position),xoff=-offset[0],yoff=-offset[1]);boundary=Boundary(region,car)
        gg=translate(guess.goal_polygon(pp.goal),xoff=-offset[0],yoff=-offset[1]);goal=cells(gg,z[-1,:2]+car.b*unit(z[-1,2]))[opts['cell']]
        ref=LaneRef(sc);model=Shooting(n,dt,car,boundary,goal,heading,lambda c,t:ref(c+offset,t),opts['reference']);best=None;scorer=CostFunctionEvaluator(CostFunction.SM1,VT)
        # First solve the free public route, then define two event states at a
        # projected lane change or at the first public cross-traffic conflict.
        free=None
        for candidate in model.solve(z,opts['margin'],opts['iterations']):free=candidate
        z=free;c=z[:,:2]+car.b*unit(z[:,2]);yaw=z[:,2];fwd=unit(initial.orientation);left=np.array([-fwd[1],fwd[0]]);c0=c[0];lat=(c-c0)@left;events=[];now=int(initial.time_step);ts=np.arange(n+1)*dt
        close=[]
        for ob in sc.dynamic_obstacles:
            st=ob.state_at_time(now)
            if st is None:continue
            v=float(st.velocity);dir=unit(st.orientation);pos=np.asarray(st.position)-offset;rel=pos-c0;actor=pos+ts[:,None]*v*dir;dist=np.linalg.norm(c-actor,axis=1);k=int(np.argmin(dist[2:-2]))+2;close.append((dist[k],k,dir))
        if abs(lat[-1])>1.5 and abs(float(np.arctan2(np.sin(yaw[-1]-yaw[0]),np.cos(yaw[-1]-yaw[0]))))<.5:
            k=int(np.argmin(abs(lat-opts['portion']*lat[-1])));normal=np.sign(lat[-1])*left
        elif close:
            _,k,udir=min(close,key=lambda x:x[0]);normal=left
        else:k=n//2;normal=left
        model.gates=[]
        for j in range(max(1,k-opts['dwell']),min(n-1,k+opts['dwell'])+1):
            for axis,shift in ((normal,opts['lat']),(fwd,opts['lon'])):
                if abs(shift)<1e-8:continue
                norm=-np.sign(shift)*axis;model.gates.append((j,norm,float(norm@c[j]-abs(shift))))
        print('EXACT_PASSING_GATE',k,opts['lat'],opts['lon'],len(close),flush=True)
        for outer in range(3):
            previous=None
            for solution in model.solve(z,opts['margin'],opts['iterations'] if outer==0 else 8):
                st,u=rollout(dyn,initial,dt,solution,car.b)
                if not st:
                    print('STRICT_REJECT','actuator',flush=True);continue
                previous=(st,solution)
                hit=next((k for k,s in enumerate(st[1:],1) if pp.goal.is_reached(s)),None)
                c=np.array([s.position for s in st])-offset;t=np.unwrap([s.orientation for s in st]);bad,_=boundary.audit(c,t)
                if hit!=n or bad.any():
                    import shapely
                    print('STRICT_REJECT',outer,'hit',hit,'goal_outside',gg.distance(shapely.Point(c[-1])),'road',np.flatnonzero(bad).tolist(),'rollout_error',np.max(np.abs(c-solution[:,:2]-car.b*unit(solution[:,2]))),flush=True);continue
                tra=Trajectory(int(initial.time_step),st);cost=float(scorer.evaluate_pp_solution(sc,pp,tra).total_costs)
                if best is None or cost<best[0]:best=(cost,st,u)
            if previous is None:break
            st,sol=previous;c=np.array([s.position for s in st])-offset;t=np.unwrap([s.orientation for s in st]);z=np.column_stack([c-car.b*unit(t),t,[s.velocity for s in st],[s.steering_angle for s in st]])
            _,rhs=model.dynamics(z);model.bias-=rhs.reshape(-1,3)
            if best is not None and outer>=1:break
        if best is None:raise RuntimeError('No goal and swept-road feasible forward integration')
        print('STRICT_CONTROLS',json.dumps({'scenario':sid,'N':n,'method':opts,'cost':best[0],'dt':dt,'controls':best[2].tolist()},separators=(',',':')),flush=True)
        return best
    def plan(self,sc,pp):
        _,states,_=self.solve(sc,pp)
        return Trajectory(states[1].time_step,states[1:])


def create_planner():
    return PlannerSpec(StrictPlanner(),vehicle_type=VT,vehicle_model=VehicleModel.KS,settings=SimulationSettings.for_vehicle(VT,simulation_steps=200,replanning_interval=200))
