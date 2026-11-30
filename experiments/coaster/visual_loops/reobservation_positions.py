"""Smooth camera centers against the station views reobserved in the same video."""
import numpy as np
from scipy.sparse import coo_matrix
from scipy.sparse.linalg import spsolve

def smooth(path,st,sc,sn,loops,speed,orientation,rail,depth):
    N=len(path);t=np.arange(N)/5
    # Estimate the unit ratio over wide baselines in the well-observed departure submap.
    ratios=[]
    candidates=np.flatnonzero((st<10)&(sn>=75))
    for i in candidates:
        j=int(np.argmin(abs(st-(st[i]+1.2))))
        if st[j]>12 or sn[j]<65 or abs(st[j]-st[i]-1.2)>.21:continue
        delta=np.linalg.norm(sc[j]-sc[i])
        if delta<1e-6:continue
        a,b=np.rint(st[[i,j]]*5).astype(int)
        s=np.linalg.norm(path[b]-path[a])
        if s>0:ratios.append(s/delta)
    if len(ratios)<5:raise ValueError("Too few departure observations")
    gain=float(np.median(ratios))
    bins={}
    for a,b,n in loops:
        # Only a common 3D component actually seen in the first seconds is an absolute position fix.
        if a<15 and b-a>=20:bins[b]=bins.get(b,0)+n
    fixed=[]
    for b,n in sorted(bins.items()):
        if n<8:continue
        ids=np.flatnonzero((st>=b)&(st<b+5)&(sn>=50))
        if len(ids)<3:continue
        j=ids[len(ids)//2];i=int(round(st[j]*5))
        fixed.append((i,sc[j]*gain,max(.15,2/np.sqrt(n))))
    if not fixed:return path,{"fixes":0}
    if (len(st)>1 and abs(st[-1]-t[-1])<.201 and sn[-1]>=50 and
            max(bins,default=0)>=t[-1]-10):
        fixed.append((N-1,sc[-1]*gain,.16))
    # Accumulated translation uncertainty grows with travel and missing multiview/scale observations.
    # The sum of these increments is the marginal variance used between two position observations.
    steps=np.linalg.norm(np.diff(path,axis=0),axis=1)
    relative=np.clip(steps,.01,5*np.median(steps[steps>0]))
    weakness=1+2.5*(~orientation[1:])+1.5*(~rail[1:])+.5*(~depth[1:])
    variance=(.015+.17*relative)**2*weakness
    rhs=[*np.diff(path,axis=0),np.zeros(3)]
    rows=[*range(N-1),*range(N-1),N-1];cols=[*range(N-1),*range(1,N),0]
    values=[*[-1.]*(N-1),*[1.]*(N-1),1.]
    weight=[*list(1/np.sqrt(variance)),1.e5]
    for i,target,sigma in fixed:
        rows.append(len(rhs));cols.append(i);values.append(1.);rhs.append(target);weight.append(1/sigma)
    M=coo_matrix((values,(rows,cols)),shape=(len(rhs),N)).tocsr()
    J=M.multiply(np.array(weight)[:,None]).tocsr()
    result=spsolve((J.T@J).tocsc(),J.T@(np.array(rhs)*np.array(weight)[:,None]))
    result-=result[0].copy()
    def residuals(points):return [float(np.linalg.norm(points[i]-q)) for i,q,_ in fixed]
    return result,dict(fixes=len(fixed),fix_times_s=[i/5 for i,_,_ in fixed],scale=gain,
                       prior_median_residual=float(np.median(residuals(path))),
                       final_median_residual=float(np.median(residuals(result))),
                       end_residual=float(residuals(result)[-1]))
