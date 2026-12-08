"""Rectangle and finite road edge separation along a complete interpolated step.

The motion tested here uses linear center interpolation and linear unwrapped
yaw. For each subinterval select a single separating axis + sign from the
segment normal and the two rotating rectangle axes. An endpoint bound on
each projected separation, reduced by the second derivative bound times
interval width squared / 8, holds throughout the interval. A positive
bound certifies separation in this interpolation model. Axis switches and
large curvature are resolved by subdivision. Both end states are variables
in the linearized constraints. No dynamic-obstacle data enter this module.
"""
import numpy as np
import scipy.sparse as sp
import shapely


def rot(v):return np.stack((-v[...,1],v[...,0]),axis=-1)
def unit(theta):return np.stack((np.cos(theta),np.sin(theta)),axis=-1)
def dot(x,y):return x[...,0]*y[...,0]+x[...,1]*y[...,1]


class Boundary:
    def __init__(self,region,car):
        self.region=region
        self.l=car.l/2
        self.w=car.w/2
        self.b=car.b
        self.r=np.hypot(self.l,self.w)
        self.offset=np.array([[self.l,self.w],[-self.l,self.w],[-self.l,-self.w],[self.l,-self.w]])
        lines=[]
        for ring in shapely.get_parts(region.boundary):
            q=np.asarray(ring.coords)
            lines.append(np.stack([q[:-1],q[1:]],axis=-2))
        seg=np.concatenate(lines)
        dv=seg[:,1]-seg[:,0]
        lengths=np.linalg.norm(dv,axis=1)
        keep=lengths>0.
        self.seg=seg[keep]
        self.n=rot(dv[keep]/lengths[keep,None])
        self.tree=shapely.STRtree(shapely.linestrings(self.seg))

    def pair(self,c,theta,pad):
        lo=np.minimum(c[:-1],c[1:])-self.r-pad
        hi=np.maximum(c[:-1],c[1:])+self.r+pad
        idx,j=self.tree.query(shapely.box(lo[:,0],lo[:,1],hi[:,0],hi[:,1]))
        return Sweep(self,c,theta,idx,j)

    def audit(self,c,theta,tolerance=1e-10,depth=22):
        block=self.pair(c,theta,max(1e-8,tolerance+1e-8))
        issue=np.zeros(len(c)-1,int)
        leaves=np.zeros_like(issue)
        r=unit(theta[0])
        corners=c[0]+self.offset[:,0,None]*r+self.offset[:,1,None]*rot(r)
        if not shapely.covers(self.region,shapely.Polygon(corners)):issue[0]=2
        for k,miss,bad in block.audit(tolerance,depth):
            row=block.i[k]
            np.add.at(leaves,row,1)
            issue[row[miss]]=np.maximum(issue[row[miss]],1)
            issue[row[bad]]=2
        return issue,leaves

    def rows(self,z,margin,band=.04,tol=1e-5):
        theta=z[:,2]
        cen=z[:,:2]+self.b*unit(theta)
        block=self.pair(cen,theta,band)
        bits=[]
        for k,lo,hi,ax,buff in block.cover(band,margin,tol):
            for a in (lo,hi):
                bits.append(block.rows(k,a,ax,margin+buff))
        if not bits:return [],[]
        rows=np.concatenate([p[0] for p in bits])
        data=np.concatenate([p[1] for p in bits])
        bnd=np.concatenate([p[2] for p in bits])
        # Duplicate endpoint rows can occur at both ends of a subdivision.
        # Keep the strongest right hand side for identical first derivatives.
        pos=np.argsort(bnd,kind='stable')
        search=np.column_stack((rows[pos],np.round(data[pos],7)))
        _,ind=np.unique(search,return_index=True,axis=0)
        take=pos[ind]
        jj=5*rows[take,None]+np.array([0,1,2,5,6,7])
        m=data[take].ravel()
        B=sp.csr_matrix((m,jj.ravel(),np.arange(0,m.size+1,6)),shape=(len(take),z.size))
        return [B],[bnd[take]]


class Sweep:
    def __init__(self,model,c,theta,i,j):
        self.model=model
        self.i=i
        self.c0=c[i]
        self.t0=theta[i]
        self.theta=theta
        self.d=c[i+1]-self.c0
        self.w=theta[i+1]-self.t0
        self.seg=model.seg[j]
        self.n=model.n[j]
        r=self.seg-self.c0[:,None,:]
        distance=np.sqrt(np.maximum(dot(r,r),dot(r-self.d[:,None,:],r-self.d[:,None,:])).max(axis=1))
        slope=np.linalg.norm(self.d,axis=1)
        body=(self.w**2*distance+2*np.abs(self.w)*slope)/8
        road=self.w**2*model.r/8
        self.curvature=np.column_stack((body,body,body,body,road,road))

    def gap(self,k,a):
        c=self.c0[k]+a[:,None]*self.d[k]
        q=self.seg[k]-c[:,None,:]
        u=unit(self.t0[k]+a*self.w[k])
        v=rot(u)
        x=dot(q,u[:,None,:]);y=dot(q,v[:,None,:])
        l,w=self.model.l,self.model.w
        z=dot(q[:,0,:],self.n[k])
        s=np.abs(dot(self.n[k],u))*l+np.abs(dot(self.n[k],v))*w
        return np.column_stack((x.min(1)-l,-x.max(1)-l,y.min(1)-w,-y.max(1)-w,z-s,-z-s))

    def root(self):
        k=np.arange(len(self.i))
        a,b=np.zeros(len(k)),np.ones(len(k))
        return k,a,b,self.gap(k,a),self.gap(k,b)

    def split(self,k,a,b,v,w,divide):
        k,a,b,v,w=[x[divide] for x in (k,a,b,v,w)]
        mid=(a+b)/2
        vm=self.gap(k,mid)
        return [np.concatenate(p,axis=0) for p in ((k,k),(a,mid),(mid,b),(v,vm),(vm,w))]

    def audit(self,tol,depth):
        k,a,b,v,w=self.root()
        for n in range(depth+1):
            if not len(k):break
            lower=np.minimum(v,w)-self.curvature[k]*(b-a)[:,None]**2
            ambiguous=lower.max(axis=1)<=tol
            upper=np.minimum(v.max(axis=1),w.max(axis=1))
            bad=upper<=0
            # A near-touch smaller than the numerical tolerance stays
            # unresolved instead of causing exponential subdivision.
            miss=(~bad)&ambiguous&((upper<=tol)|(n==depth))
            divide=ambiguous&(~bad)&(~miss)
            yield k[~divide],miss[~divide],bad[~divide]
            k,a,b,v,w=self.split(k,a,b,v,w,divide)

    def cover(self,band,margin,tol):
        k,a,b,v,w=self.root()
        for n in range(14):
            if not len(k):break
            buf=self.curvature[k]*(b-a)[:,None]**2
            lower=np.minimum(v,w)-buf
            ax=np.argmax(np.round(lower,10),axis=1)
            keep=lower.max(axis=1)<band
            allowance=buf[np.arange(len(k)),ax]
            # Refine near a constraint that could be active. Prefer few
            # conservative rows where the available clearance is substantial.
            val=lower[np.arange(len(k)),ax]
            top=np.minimum(v.max(axis=1),w.max(axis=1))
            error=top-val
            go=keep & (n<13) & (error>np.maximum(tol,(val-margin)*.35))
            done=(~go)&keep
            if np.any(done):yield k[done],a[done],b[done],ax[done],allowance[done]
            k,a,b,v,w=self.split(k,a,b,v,w,go)

    def rows(self,k,a,axis,margin):
        cen=self.c0[k]+a[:,None]*self.d[k]
        u=unit(self.t0[k]+a*self.w[k])
        v=rot(u)
        n=self.n[k]
        vector=np.stack((u,-u,v,-v,n,-n),axis=1)[np.arange(len(k)),axis]
        idx=self.i[k]
        # For body axes, each of the segment endpoints must satisfy the
        # separation inequality. For the segment normal, test all corners.
        locs=[];mats=[];bounds=[]
        for tag in (True,False):
            use=axis<4 if tag else axis>=4
            vec=vector[use]
            first=idx[use]
            f=a[use]
            q=self.seg[k[use]]-cen[use,None,:]
            body=self.model
            if tag:
                z=dot(vec[:,None,:],q)-np.where(axis[use,None]<2,body.l,body.w)
                dyaw=-dot(rot(vec)[:,None,:],q)
            else:
                corners=body.offset[None,:,0:1]*u[use,None,:]+body.offset[None,:,1:2]*v[use,None,:]
                z=dot(vec[:,None,:],q[:,:1]-corners)
                dyaw=dot(vec[:,None,:],rot(corners))
            row,pos=np.where(z<.15)
            d=dyaw[row,pos]
            factor=vec[row]
            it=first[row];frac=f[row]
            data=[]
            for step,weight in ((it,1-frac),(it+1,frac)):
                dr=d+body.b*dot(factor,rot(unit(self.theta[step])))
                data.append(np.column_stack((factor,dr))*weight[:,None])
            locs.append(it)
            mats.append(np.column_stack(data))
            bounds.append(z[row,pos]-margin[use][row])
        return np.concatenate(locs),np.concatenate(mats),np.concatenate(bounds)
