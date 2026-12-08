"""Causal lane-relative passing, waiting, and lane-change gates for the whole-body SQP."""
import numpy as np
import guess
import tolopt


def basis(angle):
    a=np.array([np.cos(angle),np.sin(angle)]);return a,np.array([-a[1],a[0]])


def gate(sc,pp,path,z,pb,cfg):
    start=pp.initial_state;orig=np.array(start.position);fwd,left=basis(start.orientation);n=pb.N;center=tolopt.centers(pb,z);progress=(center-orig)@fwd;lat=(center-orig)@left
    s,_=guess.project(path,guess.arclength(path),orig);ss=np.arange(s,guess.arclength(path)[-1],.2);route=guess.interp(path,guess.arclength(path),ss);dirs=np.unwrap(np.arctan2(np.gradient(route[:,1]),np.gradient(route[:,0])));turn=np.flatnonzero(abs(dirs-dirs[0])>np.deg2rad(9));mode=cfg['strategy']
    actors=[]
    for ob in sc.dynamic_obstacles:
        state=ob.state_at_time(start.time_step)
        if state is not None:
            xy=np.asarray(state.position);delta=xy-orig;actors.append((float(delta@fwd),float(delta@left),float(state.orientation),float(state.velocity),xy))
    lead=sorted((r for r in actors if r[0]>0 and abs(r[1])<2.8 and np.cos(r[2]-start.orientation)>.8),key=lambda a:a[0]);rows=[];body=[]
    def band(lo,hi):return np.flatnonzero((progress>=lo)&(progress<=hi)&(np.arange(n+1)>0))
    def record(idx,axis,value,whole=False):
        if len(idx): (body if whole else rows).append([int(idx[0]),int(idx[-1]),float(axis[0]),float(axis[1]),float(value)])
    if mode=='fork' and lead:
        network=sc.lanelet_network;ids=network.find_lanelet_by_position([orig])[0];eligible=[]
        for lid in ids:
            lane=network.find_lanelet_by_id(lid);C=np.asarray(lane.center_vertices);heading=(C[-1]-C[0])/max(.001,np.linalg.norm(C[-1]-C[0]));gain=float(heading@fwd)
            if gain>.75:eligible.append((gain,lane))
        if eligible:
            lane=max(eligible,key=lambda a:a[0])[1];visited=set()
            for k in range(5):
                if len(lane.successor)!=1 or lane.lanelet_id in visited:break
                visited.add(lane.lanelet_id);lane=network.find_lanelet_by_id(lane.successor[0])
            fork=(np.asarray(lane.center_vertices[-1])-orig)@fwd;stop=lead[0][0]+lead[0][3]**2/(2*8.5);span=min(fork,stop+6.);start_x=span-cfg['ahead'];end_x=fork+cfg['exit'];sg=cfg['side'];axis=-sg*left;lev=cfg['clearance'];local=axis@lead[0][4];
            # Public lead braking envelope across the fork. The rectangular contact zone
            # is surrounded by two smooth entry/exit ramps to avoid steering discontinuities.
            tm=np.minimum(np.arange(n+1)*pb.dt,lead[0][3]/cfg['brake']);stop=lead[0][0]+lead[0][3]*tm-.5*cfg['brake']*tm*tm;dx=abs(progress-stop);ramp=np.clip((cfg['hold']+3.0-dx)/3.0,0,1.);levels=(3-2*ramp)*ramp*ramp*lev
            for k in np.flatnonzero((levels>.04)&(np.arange(n+1)>0)):
                record(np.array([k]),axis,local-levels[k])
            print('BRAKE_POCKET',float(stop[-1]),cfg['hold'],lev,flush=True)
    elif mode=='turn' and len(turn) and lead:
        k=turn[0];sign=np.sign(dirs[k]-dirs[0])*cfg.get('side',1);anchor=float((route[k]-orig)@fwd);entry=anchor-cfg['ahead'];last=anchor+cfg['exit'];axis=-sign*left;level=cfg['clearance'];hit=band(entry,last);startpoint=lead[0][4]
        if len(hit):
            record(hit,axis,axis@startpoint-level,True)
            # Progressively release the side constraint in the outgoing tangent frame.
            if cfg.get('out_weight',0):
                k2=min(len(route)-2,k+int(cfg.get('out_distance',6.)/.2));t2,n2=basis(dirs[k2]);axis2=-sign*n2;pt=route[k2];distance=np.linalg.norm(center-pt,axis=1);mid=int(np.argmin(distance));record(np.arange(max(1,mid-2),min(n-1,mid+2)),axis2,axis2@pt-cfg['out_weight'])
    elif mode=='change' and lead:
        end=lat[-1];sign=np.sign(end) if abs(end)>.3 else cfg.get('side',1);axis=-sign*left;transition=max(3.,lead[0][0]+cfg['shift']);width=cfg.get('width',7.);height=cfg['clearance'];record(band(transition-width,transition),axis,axis@orig-height*.35);record(band(transition,transition+width),axis,axis@orig-height);record(band(transition+width,transition+2*width),axis,axis@orig-height*1.1)
    elif mode=='gap' and actors:
        cross=[]
        for ahead,lateral,angle,v,xy in actors:
            dr,_=basis(angle);det=fwd[0]*dr[1]-fwd[1]*dr[0]
            if abs(det)<.5 or v<.4:continue
            station,tau=np.linalg.solve(np.column_stack([fwd,-dr]),xy-orig);
            if station>1 and tau>-5:cross.append((station,tau/v,xy))
        if cross:
            station,tt,_=min(cross,key=lambda a:abs(a[1]-a[0]/max(start.velocity,.1)));idx=round((tt+cfg['time_pad'])/sc.dt);sg=cfg.get('precedence',1);i=np.array([int(np.clip(idx,1,n-1))]);record(i,-sg*fwd,-sg*(fwd@orig+station+sg*cfg['clearance']))
    print('CAUSAL_GATES',mode,'observed',len(actors),'lead',[(round(a[0],2),round(a[1],2),round(a[3],2)) for a in lead], 'turn',None if not len(turn) else round(float((route[turn[0]]-orig)@fwd),2),'constraints',rows,body,flush=True)
    return rows,body
