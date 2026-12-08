"""Sparse multiple shooting with physical steering-rate and acceleration inputs."""
import numpy as np
import clarabel
import scipy.sparse as sp
from scipy.integrate import simpson
from dynamics import gauss_ks
from support import rot,unit


def rowwise(mat,cols,size):
    n,k=mat.shape
    return sp.csr_matrix((mat.ravel(),cols.ravel(),np.arange(0,n*k+1,k)),shape=(n,size))


class Shooting:
    def __init__(self,n,dt,car,boundary,cell,goal_heading,orientation,ref_mode):
        self.n,self.h,self.car=n,dt,car
        self.boundary,self.cell,self.heading=boundary,cell,goal_heading
        self.orientation,self.ref_mode=orientation,ref_mode
        self.bias=np.zeros((n,3))
        self.wl=simpson(np.eye(n+1),dx=dt,axis=1);self.wa=simpson(np.eye(n),dx=dt,axis=1)
        self.eye=sp.eye(5*(n+1),format='csr');self.ids=np.arange(n+1)[:,None]*5+np.arange(5)
        self.V,self.D=self.eye[3::5],self.eye[4::5]
        self.acc=(self.V[1:]-self.V[:-1])/dt;self.rate=(self.D[1:]-self.D[:-1])/dt
        self.Q=100*(self.acc.T@self.acc.multiply(self.wa[:,None])+self.rate.T@self.rate.multiply(self.wa[:,None])+self.D.T@self.D.multiply(self.wl[:,None]))
        self.settings=clarabel.DefaultSettings();self.settings.verbose=False;self.settings.direct_solve_method='qdldl';self.settings.max_threads=1;self.settings.tol_gap_abs=1e-10;self.settings.tol_feas=1e-10;self.settings.tol_gap_rel=1e-10

    def objective(self,z,detailed=False):
        car=self.car;t=z[:,2];c=z[:,:2]+car.b*unit(t);ref,grad=self.orientation(c,t)
        err=np.arctan2(np.sin(t-ref),np.cos(t-ref));wl=self.wl;vec=z.ravel();cost=wl@z[:,3]+.5*vec@(self.Q@vec)+50*wl@(err**2)
        if not detailed:return cost
        if self.ref_mode=='finite':
            cols=[]
            for move in 1e-4*np.eye(2):
                f,_=self.orientation(c+move,t);cols.append(np.clip(np.arctan2(np.sin(f-ref),np.cos(f-ref))/1e-4,-.7,.7))
            grad=np.column_stack(cols)
        j=rowwise(np.column_stack([-grad,1-car.b*np.sum(grad*rot(unit(t)),axis=1)]),self.ids[:,:3],z.size)
        return cost,self.Q+100*j.T@j.multiply(wl[:,None]),self.Q@vec+self.V.T@wl+j.T@(100*wl*err)

    def dynamics(self,z):
        a,b=z[:-1],z[1:];h=self.h;n=self.n;w=(b[:,4]-a[:,4])/h
        args=(a[:,3],b[:,3],a[:,4],w,a[:,2],h,self.car.lwb)
        f=np.column_stack(gauss_ks(*args));f[:,:2]+=a[:,:2];err=b[:,:3]-f-self.bias
        G=gauss_ks(*args,derivatives=True);J=np.zeros((n,3,10));J[:,:,:5]=-G[:,:,[0,1,4,3,2]];J[:,:,4]+=G[:,:,5]/h;J[:,:,5:8]=np.eye(3);J[:,:,8:]=-G[:,:,[6,5]];J[:,:,9]/=h
        cols=np.broadcast_to(5*np.arange(n)[:,None,None]+np.arange(10),J.shape)
        return rowwise(J.reshape(3*n,10),cols.reshape(3*n,10),z.size),-err.ravel()

    def constraints(self,z,margin,radius):
        n=self.n;car=self.car;t=z[:,2];v=z[:,3];d=z[:,4];vec=z.ravel();eye=self.eye
        c=z[-1,:2]+car.b*unit(t[-1]);N=self.cell[:,:2];g=rowwise(np.column_stack([N,car.b*N@rot(unit(t[-1]))]),np.broadcast_to(self.ids[-1,:3],(len(N),3)),z.size)
        A=[g,self.rate,-self.rate,-self.V,self.D,-self.D];b=[self.cell[:,2]-N@c-margin,np.full(n,car.wmax*(1-2e-6))-self.rate@vec,np.full(n,car.wmax*(1-2e-6))+self.rate@vec,v,car.dmax-d,car.dmax+d]
        for k,axis,offset in getattr(self,'gates',[]):
            c=z[k,:2]+car.b*unit(t[k]);norm=np.asarray(axis);jac=rowwise(np.array([[norm[0],norm[1],car.b*norm@rot(unit(t[k]))]]),self.ids[[k],:3],z.size)
            A.append(jac);b.append([offset-norm@c])
        if self.heading:
            lo,hi=self.heading;shift=round((t[-1]-.5*(lo+hi))/(2*np.pi))*2*np.pi;A.extend([eye[-3],-eye[-3]]);b.extend([[hi+shift-t[-1]-1e-8],[t[-1]-lo-shift-1e-8]])
        if self.boundary:
            rr,bb=self.boundary.rows(z,margin+.000001,band=.10,tol=.000015);A+=rr;b+=bb
        a=self.acc@vec;v0=v[:-1];d0=d[:-1];lateral=v0*v0*np.tan(d0)/car.lwb
        lat=self.V[:-1].multiply((2*v0*np.tan(d0)/car.lwb)[:,None])+self.D[:-1].multiply((v0*v0*(1+np.tan(d0)**2)/car.lwb)[:,None])
        A.extend([self.acc.multiply((2*a)[:,None])+lat.multiply((2*lateral)[:,None]),self.acc,-self.acc]);b.extend([(car.amax*.99998)**2-a*a-lateral*lateral,car.amax*np.minimum(1.,car.vsw/np.maximum(v0,1.))*.99998-a,car.amax*.99998+a])
        A.extend([eye,-eye]);b.extend(2*[np.tile(np.array([2.,2.,.27,1.6,.18])*radius,n+1)])
        return sp.vstack(A,format='csc')[:,5:],np.concatenate(b)

    def step(self,z,margin,radius,penalty,reg):
        _,H,q=self.objective(z,True);eq,b=self.dynamics(z);eq=eq[:,5:];A,d=self.constraints(z,margin,radius);m=len(b);l=len(d);n=z.size-5
        # Elastic dynamics and road inequalities keep an off-road initial guess usable.
        I=sp.eye(m);K=sp.eye(l);Z=sp.csc_matrix((m,l));P=sp.block_diag((H[5:,5:]+reg*sp.eye(n),sp.csc_matrix((2*m+l,2*m+l))),format='csc');C=sp.bmat([[eq,I,-I,Z],[A,None,None,-K],[None,-I,None,None],[None,None,-I,None],[None,None,None,-K]],format='csc');rhs=np.r_[b,d,np.zeros(2*m+l)]
        sol=clarabel.DefaultSolver(sp.triu(P,format='csc'),np.r_[q[5:],np.full(2*m+l,penalty)],C,rhs,[clarabel.ZeroConeT(m),clarabel.NonnegativeConeT(l+2*m+l)],self.settings).solve()
        if str(sol.status) not in ('Solved','AlmostSolved','InsufficientProgress') or not sol.x:return None
        delta=np.zeros_like(z);delta[1:]=np.asarray(sol.x[:n]).reshape(-1,5);return delta

    def solve(self,z,margin,iters):
        radius=1.;best=None;prior=None
        for k in range(iters):
            delta=self.step(z,margin,radius,3e4,0.001 if k<5 else 1e-7)
            if delta is None:break
            fresh=z+delta;step=float(np.max(np.abs(delta)));eq,b=self.dynamics(fresh);A,d=self.constraints(fresh,margin,10.);err=np.abs(b).sum()+np.maximum(-d,0).sum();cost=self.objective(fresh);merit=cost+3e4*err
            if prior is not None and merit>prior+1e-9:
                radius*=.4
                if radius<1e-5:break
                continue
            z=fresh;prior=merit;radius=min(1.0,1.5*radius)
            if np.max(np.abs(b))<1e-5 and (best is None or cost<best[0]):best=(cost,z.copy())
            if step<8e-8:break
        if best is not None:yield best[1]
        yield z
