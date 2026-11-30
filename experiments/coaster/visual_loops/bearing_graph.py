"""Solve relative, gravity-leveled camera azimuth with short tracks and historical views."""
import numpy as np
from scipy.sparse import coo_matrix
from scipy.sparse.linalg import lsqr
from scipy.spatial.transform import Rotation

def norm(x):return x/np.maximum(1.e-9,np.linalg.norm(x,axis=-1,keepdims=True))
def wrap(x):return (x+np.pi)%(2*np.pi)-np.pi
def level(g):
    u=norm(g);axis=np.array([0.,0.,1.]);z=norm(axis-u[:,2,None]*u)
    return np.stack([norm(np.cross(z,u)),-u,z],axis=2)

def refine(W,vfile,bearings,st,sr,sn,loops):
    N=len(W);t=np.arange(N)/5;v=np.loadtxt(vfile,skiprows=1,delimiter=",")
    ix=(v[:,0]*5).round().astype(int)
    gu=np.einsum("nij,nj->ni",W[ix],v[:,1:4])
    world=norm(np.column_stack([np.interp(t,t[ix],gu[:,k]) for k in range(3)]))
    g=np.einsum("nji,nj->ni",W,world);L=level(g);L0=L[0]
    F=L0.T@W@L
    base=np.unwrap(np.arctan2(F[:,0,2]-F[:,2,0],F[:,0,0]+F[:,2,2]))
    pairs=[];dy=[];sigma=[];labels=[]
    def add(a,b,y,s,label):
        pairs.append((a,b));dy.append(y);sigma.append(np.deg2rad(s));labels.append(label)
    for a in range(N-1):add(a,a+1,base[a+1]-base[a],2.0,"local")
    data=np.loadtxt(bearings,delimiter=",",skiprows=1,ndmin=2)
    for a,di,y,inf,n,nfar,err,ni in data:
        a=int(a);b=a+int(di)
        # Reserve every fifth longer connection; its rotation is predicted from other matches.
        lab="hold" if di==4 and a%10==2 else "feature"
        sd=.24+np.rad2deg(err)*.8+4/max(8,np.sqrt(ni))
        add(a,b,y,sd,lab)
    ticks=np.rint(st*5).astype(int)
    reg=(abs(st*5-ticks)<1e-6)&(sn>=35)
    for a,b,n in loops:
        if n<8:continue
        box=[]
        for time in (a,b):
            rr=np.flatnonzero(reg&(st>=time)&(st<time+5))
            if len(rr)<5:break
            box.append(rr[len(rr)//2])
        if len(box)!=2:continue
        k,j=box;i1,i2=ticks[[k,j]]
        A=L[i1].T@sr[k]@sr[j].T@L[i2]
        obs=np.arctan2(A[0,2]-A[2,0],A[0,0]+A[2,2])
        add(i1,i2,obs,max(.8,5/np.sqrt(n)),"revisit")
    p=np.array(pairs);dy=np.array(dy);sigma=np.array(sigma);labels=np.array(labels)
    a,b=p.T;use=labels!="hold";ang=base.copy()
    for _ in range(8):
        e=wrap(dy-(ang[b]-ang[a]))
        weights=(1+np.square(e/(2*sigma)))**(-.25)/sigma
        aa=a[use];bb=b[use];ww=weights[use];K=len(ww);ids=np.arange(K)
        J=coo_matrix((np.r_[-ww,ww,1e5],(np.r_[ids,ids,K],np.r_[aa,bb,0])),shape=(K+1,N)).tocsr()
        dx=lsqr(J,np.r_[e[use]*ww,-ang[0]*1e5],atol=1e-9,btol=1e-9,iter_lim=5000)[0]
        ang+=dx
        if np.max(abs(dx))<2.e-4:break
    A=Rotation.from_rotvec(np.column_stack([np.zeros(N),ang,np.zeros(N)])).as_matrix()
    final=L0@A@L.transpose(0,2,1)
    def metric(x):
        err=wrap(dy-(x[b]-x[a]))
        return {label:float(np.rad2deg(np.median(abs(err[labels==label])))) for label in set(labels)}
    return final,{"withheld_count":int(sum(~use)),"before_deg":metric(base),"after_deg":metric(ang)}
