"""Combine continuous video rotations with angular constraints from historical observations."""
import numpy as np
from scipy.sparse import lil_matrix
from scipy.optimize import least_squares
from scipy.spatial.transform import Rotation

def fit_rotations(prior,st,sr,sn,loops):
    N=len(prior);t=np.arange(N)/5
    ticks=np.rint(st*5).astype(int)
    valid=(abs(st*5-ticks)<1e-5)&(sn>=35)
    ids=ticks[valid];by=np.full(N,-1,int);by[ids]=np.flatnonzero(valid)
    # Integrate only locally consistent SfM rotations. A free component can be rotated
    # arbitrarily across a dropout, even when its individual frames each have many points.
    W=[np.eye(3)];agree=np.zeros(N,dtype=bool)
    for i in range(N-1):
        A=prior[i+1]@prior[i].T
        a,b=by[i:i+2]
        if min(a,b)>=0:
            target=sr[b]@sr[a].T
            e=Rotation.from_matrix(target@A.T).as_rotvec()
            if np.linalg.norm(e)<np.deg2rad(9):
                A=Rotation.from_rotvec(.93*e).as_matrix()@A;agree[i+1]=True
        W.append(W[-1]@A.T)
    W=np.asarray(W);knots=np.unique(np.r_[np.arange(0,N,15),N-1])
    left=np.minimum(np.searchsorted(knots,np.arange(N),side="right")-1,len(knots)-2)
    w=(np.arange(N)-knots[left])/(knots[left+1]-knots[left])
    edges=[]
    for a,b,num in loops:
        if num<8:continue
        js=[]
        for s in (a,b):
            good=ids[(t[ids]>=s)&(t[ids]<s+5)]
            if len(good)<5:break
            js.append(good[len(good)//2])
        if len(js)==2:
            i,j=js;edges.append((i,j,sr[by[j]]@sr[by[i]].T,num,a,b))
    train=[k for k,e in enumerate(edges) if (e[4]//5*7+e[5]//5*3)%5!=0]
    hold=[k for k in range(len(edges)) if k not in train]
    def predicted(x):
        q=x.reshape(-1,3);g=q[left]*(1-w[:,None])+q[left+1]*w[:,None]
        return Rotation.from_rotvec(g).as_matrix()@W
    def errors(Z,idx):
        if not idx:return np.empty((0,3))
        a,b=zip(*[(edges[k][0],edges[k][1]) for k in idx]);obs=np.stack([edges[k][2] for k in idx])
        return Rotation.from_matrix(obs.transpose(0,2,1)@Z[list(b)].transpose(0,2,1)@Z[list(a)]).as_rotvec()
    def residual(x):
        Z=predicted(x);v=x.reshape(-1,3)
        return np.concatenate([v[0]/.0001,(np.diff(v,axis=0)/.045).ravel(),(errors(Z,train)/.04).ravel()])
    nk=len(knots);sp=lil_matrix((3*(nk+len(train)),nk*3),dtype=int)
    def mark(row,cols):
        for k in set(cols):sp[3*row:3*row+3,3*k:3*k+3]=1
    mark(0,[0])
    for k in range(1,nk):mark(k,[k-1,k])
    for row,eid in enumerate(train):
        a,b=edges[eid][:2];mark(nk+row,[left[a],left[a]+1,left[b],left[b]+1])
    x=least_squares(residual,np.zeros(nk*3),jac_sparsity=sp.tocsr(),loss="soft_l1",max_nfev=100,
                    tr_options={"maxiter":350},ftol=1e-5).x
    new=predicted(x)
    def median_err(z,ids):
        return float(np.rad2deg(np.median(np.linalg.norm(errors(z,ids),axis=1)))) if ids else None
    return new,agree,dict(used=len(train),withheld=len(hold),before_deg=median_err(W,hold),after_deg=median_err(new,hold))
