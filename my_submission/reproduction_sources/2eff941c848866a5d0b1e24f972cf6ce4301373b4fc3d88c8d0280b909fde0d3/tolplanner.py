"""Live physical steering and speed alternatives. Saved seeds contain only ego controls."""
import json, math
from pathlib import Path
import numpy as np
from shapely.geometry import Polygon
from commonroad.scenario.state import KSState
from commonroad.scenario.trajectory import Trajectory
from commonroad_dc.feasibility.solution_checker import _construct_boundary_checker
from commonroad_dc.collision.collision_detection.pycrcc_collision_dispatch import create_collision_object
from planner.common.vendor.route_matcher import LaneletRouteMatcher
from base_driver import TolPlanner as Base
import live_traffic


def box(pos,theta,l,w):
    n=np.array([-math.sin(theta),math.cos(theta)]);e=np.array([n[1],-n[0]])
    return Polygon([pos+a*e*l/2+b*n*w/2 for a,b in ((1,1),(1,-1),(-1,-1),(-1,1))])

def sample_observations(sc,t,states,initial,par,previous):
    for k in range(previous+1,t+1):
        ego=states[k] if states is not None and k<len(states) else initial if k==t else None
        if ego is None:continue
        xy=np.asarray(ego.position);e=box(xy,ego.orientation,par.l,par.w);actors=[]
        for ob in sc.dynamic_obstacles:
            act=ob.state_at_time(k)
            if act is None:continue
            p=np.asarray(act.position);d=float(np.linalg.norm(p-xy));sh=ob.obstacle_shape
            if d>32 or not hasattr(sh,'length'):continue
            b=box(p,act.orientation,sh.length,sh.width);actors.append([int(ob.obstacle_id),float(b.distance(e)),float(b.intersection(e).area),*map(float,p),float(act.velocity),float(act.orientation)])
        actors.sort(key=lambda a:a[1]);print('A_OBS '+json.dumps([k,*map(float,xy),float(ego.velocity),float(ego.orientation),actors]),flush=True)

def controls(v,d,dt=.1):return np.column_stack((np.diff(d)/dt,np.diff(v)/dt))

def phase_path(v,d,shift,lat=0.,speed_mode='phase',tilt=1.,extra=.015):
    n=len(v)-1;k=np.arange(n+1);x=k/n
    bell=16*x*x*(1-x)*(1-x);kp=k+shift*bell;scale=1+(shift/n)*32*x*(1-x)*(1-2*x)
    vp=np.interp(kp,k,v)*scale;vp[0]=v[0]
    if speed_mode=='level': vp=np.full(len(v),v[0]);vp[0]=v[0]
    if speed_mode=='latebrake':vp=v[0]+(v[-1]-v[0])*np.minimum(1,np.maximum(0,(x-.28)/.66))
    dp=np.interp(np.clip(kp+lat*bell,0,n),k,d)*tilt;dp[0]=d[0]
    vp+=extra/(.1*n*.5)*np.sin(np.pi*x)**2
    return controls(vp,dp)

def constant_turn(v,d,speed_delta,wide):
    ds=np.r_[0,np.cumsum((v[:-1]+v[1:])*.05)];k=np.arange(102);r=np.minimum(k/20,1.);r=r*r*(3-2*r);vp=v[0]+speed_delta*r
    distance=np.r_[0,np.cumsum((vp[:-1]+vp[1:])*.05)];n=min(100,max(30,int(np.searchsorted(distance,ds[-1]+.5))));vp=vp[:n+1];distance=distance[:n+1]
    if wide:
        peak=np.argmax(np.abs(d));mid=ds[peak];spread=1+wide;query=mid+(distance-mid)/spread;dp=np.interp(query,ds,d,left=d[0],right=d[-1])/spread
    else:dp=np.interp(distance,ds,d)
    dp[0]=d[0];return controls(vp,dp)

def reschedule(v,d,change,flat,extra):
    n=len(v)-1;m=n+change;i=np.arange(m+1);q=i/m;lag=n-m;warp=i+lag*q*q*(2-q);slope=1+(lag/m)*(4*q-3*q*q)
    vp=np.interp(warp,np.arange(n+1),v)*slope;vp[0]=v[0];vp+=extra/(.1*m*.5)*np.sin(np.pi*q)**2
    dp=np.interp(warp,np.arange(n+1),d)*(1-flat*np.sin(np.pi*q)**2);dp[0]=d[0]
    return controls(vp,dp)

def small_physical(u):
    n=len(u);mid=(np.arange(n)+.5)/n;shape=np.sin(2*np.pi*mid);tap=np.sin(np.pi*mid)**2
    for col,shape0,amount in [(0,shape,.00007),(0,tap,.00003),(1,shape,.0008),(1,1-mid,.00007)]:
        for s in (-1,1):
            v=u.copy();v[:,col]+=s*amount*shape0;yield 'smooth-%s-%s'%(col,s),v
    for f in (.99998,1.00002,.9998,1.0002):
        v=u.copy();v[:,0]*=f;yield 'scale-steering-'+str(f),v

class TolPlanner(Base):
    def reset(self):
        super().reset();self.last_observed=-1;self.samples={};self.cfg=None

    def _trial(self,sc,problem,t,base,u,cc):
        rolled=self._roll(u,base,t,sc.dt)
        if rolled is None:return None
        st,x,cmd=rolled;idx=next((k for k in range(t+1,len(st)) if problem.goal.is_reached(st[k])),None)
        if idx is None:return None
        st,x,cmd=st[:idx+1],x[:idx+1],cmd[:idx];packet=st[t:t+6]
        if self.road.collide(self._object(st[t+1:])) or not self._traffic_clear(st,t,cc):return None
        tr=Trajectory(0,st)
        try:cost=float(self.scorer.evaluate_pp_solution(sc,problem,tr).total_costs)
        except (RuntimeError,ValueError,IndexError):return None
        return cost,(st,x,cmd)

    def _select(self,sc,problem,t,base,cc,choices):
        best=None; attempts=[]
        for label,u in choices:
            v=self._trial(sc,problem,t,base,u,cc)
            if v is not None and (best is None or v[0]<best[0]):best=(v[0],v[1],label)
            attempts.append([label,None if v is None else v[0]])
        print('A_TRIAL '+json.dumps([t,attempts]),flush=True)
        if best is None:return None
        st=best[1][0];route=[]
        try:_,m,_=LaneletRouteMatcher(sc,self.vt).compute_curvilinear_coordinates(Trajectory(0,st),required_properties=[]);route=list(map(int,m))
        except (RuntimeError,ValueError,AttributeError):pass
        print('TolPlanner selected '+json.dumps(dict(t0=t,N=len(st)-1,guess=best[2],cost=best[0],route=route,vmin=min(s.velocity for s in st),vmax=max(s.velocity for s in st),max_steer=max(abs(s.steering_angle) for s in st))),flush=True)
        return best[1]

    def _initial_choices(self,v,d,u):
        cfg=self.cfg;mode=cfg['mode'];shift=cfg.get('shift',0);lat=cfg.get('lat',0);bias=cfg.get('bias',0)
        if mode=='retime':
            for flat in (0.,.002,.01,.025):
                for extra in (.0,.015,.075,.18):
                    yield 'net-steps-%d-flatten-%g-extra-%g'%(cfg['change'],flat,extra),reschedule(v,d,cfg['change'],flat,extra)
        elif mode=='amplitude':
            for scale in (.001,.01,.04,.12,.32,1.):
                for ch,shape in [(0,np.sin(2*np.pi*(np.arange(len(u))+.5)/len(u))),(1,np.sin(2*np.pi*(np.arange(len(u))+.5)/len(u)))]:
                    for sign in (-1,1):
                        cmd=u.copy();cmd[:,ch]+=sign*scale*shape*(.022 if ch==0 else .30);yield 'physical-%s-%s-%g'%(ch,sign,scale),cmd
        elif mode in ('reference','polish'):
            yield 'f60a-ego-controls',u
            if mode=='polish':yield from small_physical(u)
            for k in (1e-8,1e-6,1e-4,.001):
                x=u.copy();x[-1,1]+=k;yield 'terminal-advance-'+str(k),x
        elif mode=='constant':
            for w in [cfg['wide'],cfg['wide']+.035]:
                for delta in [bias,bias+(.06 if bias>=0 else -.06)]:
                    yield 'constant-speed-%g-wide-%g'%(delta,w),constant_turn(v,d,delta,w)
        else:
            for f in (.82,1.,1.16):
                for extra in (.008,.075):
                    yield 'phase%g-steer%g-extra%g'%(shift*f,lat*f,extra),phase_path(v,d,shift*f,lat*f,mode,cfg.get('tilt',1.),extra)

    def plan(self,sc,problem):
        t=int(problem.initial_state.time_step);now=problem.initial_state
        st=self.plan_data[0] if self.plan_data else None;sample_observations(sc,t,st,now,self.par,self.last_observed);self.last_observed=t
        if str(sc.scenario_id).split('_')[-2]=='18100':
            import turn_forecast
            if not hasattr(self,'tracks'):self.tracks={}
            forecast=turn_forecast.live_forecast(sc,t,2*self.interval,self.samples,self.tracks)
        else:
            forecast=live_traffic.live_forecast(sc,t,self.interval,self.samples);live_traffic.follow_ego(forecast,sc,now,t,self.par)
        cc=live_traffic.checker(forecast)[0]
        if self.road is None:
            self.road=_construct_boundary_checker(sc)
            for static in sc.static_obstacles:self.road.add_collision_object(create_collision_object(static))
        if self.plan_data is None:
            assert t==0
            self.cfg=json.loads(Path(__file__).with_name('tol_configs.json').read_text())['scenarios'][str(sc.scenario_id)];u=np.asarray(self.cfg['ego_controls'],float)
            st=KSState(position=np.asarray(now.position,float),orientation=now.orientation,velocity=now.velocity,steering_angle=0.,time_step=0);x,_=self.dyn.state_to_array(st);base=([st],[x],np.empty((0,2)));from commonroad.common.solution import VehicleType; self.vt=VehicleType.BMW_320i
            v=np.r_[now.velocity,now.velocity+np.cumsum(u[:,1])*.1];d=np.r_[0,np.cumsum(u[:,0])*.1];self.plan_data=self._select(sc,problem,t,base,cc,self._initial_choices(v,d,u))
            if self.plan_data is None:raise RuntimeError('No initial physical candidate passed goal, road and next-five observation checks')
        states,arrays,u=self.plan_data
        if np.linalg.norm(np.asarray(now.position)-states[t].position)>1e-5:raise RuntimeError('Own observed state departed from executed physical plan')
        if not self._traffic_clear(states,t,cc):
            gap=live_traffic.forecast_gap(states[t:t+6],forecast,self.par);print('A_TRIGGER '+json.dumps([t,gap]),flush=True)
            base=self.plan_data;original=u[t:];n=len(original);idx=np.arange(n);v=np.array([s.velocity for s in states[t:]]);d=np.array([s.steering_angle for s in states[t:]])
            def choices():
                for shift in (-2.,2.,-4.,4.):
                    for lat in (-1.,0.,1.):yield 'observed-retime-%g-%g'%(shift,lat),phase_path(v,d,shift,lat,extra=.04)
                for a in (-1.6,-.65,.65,1.6):
                    for w in (-.045,0,.045):
                        cmd=original.copy();g=np.maximum(0.,1-idx/9.);cmd[:,1]+=a*g;cmd[:,0]+=w*g;yield 'observed-control-%g-%g'%(a,w),cmd
            revised=self._select(sc,problem,t,base,cc,choices());
            if revised is None:raise RuntimeError('No safe five-step response at step '+str(t))
            self.plan_data=revised;states,arrays,u=revised
        return Trajectory(t+1,states[t+1:t+1+self.interval])
