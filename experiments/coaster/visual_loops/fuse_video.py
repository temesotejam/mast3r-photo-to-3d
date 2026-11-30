"""Recover relative travel from image flow and globally matched camera orientations."""
import argparse
import csv
import json
import sys
from pathlib import Path
sys.path.insert(0,str(Path("work/loop-libs").resolve()))
import numpy as np
from scipy.ndimage import median_filter
from scipy.optimize import least_squares
from scipy.spatial.transform import Rotation
from visual_orientation import fit_rotations
ROOT=Path("work/visual-loops")

def norm(x):
    return x/np.maximum(np.linalg.norm(x,axis=-1,keepdims=True),1e-12)

def camera_data(folder):
    with (folder/"model-0-poses.csv").open() as stream:rows=list(csv.DictReader(stream))
    t=np.array([float(r["t"]) for r in rows])
    C=np.array([[float(r["c"+k]) for k in "xyz"] for r in rows])
    R=np.array([[float(r[f"r{i}{j}"]) for i in range(3) for j in range(3)] for r in rows]).reshape(-1,3,3)
    n=np.array([int(r["points"]) for r in rows])
    return t,(C-C[0])@R[0].T,R@R[0].T,n

def main():
    parser=argparse.ArgumentParser();parser.add_argument("sfm",type=Path)
    parser.add_argument("--work",type=Path,default=ROOT)
    parser.add_argument("--depth",type=Path)
    parser.add_argument("--vertical",type=Path)
    parser.add_argument("--clearance",type=Path)
    parser.add_argument("--bearings",type=Path)
    parser.add_argument("--output",default="fused");args=parser.parse_args()
    if args.bearings and not (args.vertical and args.clearance and args.depth):
        parser.error("--bearings requires --vertical, --clearance and --depth")
    with np.load(args.work/"vo-fresh.npz") as vo:
        base,prior=vo["C"],vo["Rcw"]
    N=len(base);t=np.arange(N)/5
    st,sc,sr,sn=camera_data(args.sfm)
    raw=np.load(args.work/"rail-flows.npy")
    # The travel direction stays close to the optical axis in this front-facing recording.
    # A second view, positive depth and forward motion screen stationary or background features.
    use=(raw[:,4]>.62)&(raw[:,8]>=40)&(raw[:,9]>=6)&(raw[:,11]>0)
    u=raw[use];logs=np.full(N,np.nan);directions=np.full((N,3),np.nan)
    for i in range(N):
        g=u[u[:,0]==i]
        if len(g):
            logs[i]=np.median(np.log(np.clip(g[:,11]*6/g[:,1],.0003,20.)))
            directions[i]=norm(np.median(g[:,2:5],axis=0))
    idx=np.flatnonzero(np.isfinite(logs))
    if len(idx)<2:raise RuntimeError("Insufficient visible painted-track motion for scale recovery.")
    speed=np.exp(median_filter(np.interp(t,t[idx],logs[idx]),size=11,mode="nearest"))
    for k in range(3):
        directions[:,k]=median_filter(np.interp(t,t[idx],directions[idx,k]),size=7,mode="nearest")
    directions=norm(directions)
    odostep=np.r_[np.linalg.norm(np.diff(base,axis=0),axis=1),0.]
    # In long intervals without track evidence use relative local odometry, normalized at the two ends.
    for a,b in zip(idx,idx[1:]):
        if b-a<=15:continue
        baseline=median_filter(odostep,size=9,mode="nearest")
        gain=np.interp([a,b],[a,b],speed[[a,b]]/np.maximum(.001,baseline[[a,b]]))
        speed[a+1:b]=baseline[a+1:b]*np.linspace(gain[0],gain[1],b-a+1)[1:-1]
    with (args.sfm/"model-0-reobservations.csv").open() as stream:
        loops=[tuple(map(int,r.values())) for r in csv.DictReader(stream)]
    W,attitude,rotation_validation=fit_rotations(prior,st,sr,sn,loops,args.vertical)
    if args.bearings:
        from bearing_graph import refine
        W,rotation_validation["azimuth"]=refine(W,args.vertical,args.bearings,st,sr,sn,loops)
    frame=np.flatnonzero(attitude)
    depth_used=np.zeros(N,bool)
    if args.depth:
        depth=np.loadtxt(args.depth,delimiter=",",skiprows=1,ndmin=2)
        ds=np.linalg.norm(depth[:,2:5],axis=1)
        usable=(ds>1e-5)&(depth[:,4]>.60*ds)&(depth[:,8]>=20)&(depth[:,11]>=.55)
        depth=depth[usable];vs=np.full(N,np.nan)
        for i in range(0,N,2):
            g=depth[abs(depth[:,0]-t[i])<.01]
            if not len(g):continue
            # Prefer the longest supported baseline for signal-to-noise, but cross-check offsets.
            size=np.linalg.norm(g[:,2:5],axis=1)*6/g[:,1]
            if len(g)>1 and np.max(size)/max(np.min(size),1.e-5)>3:
                continue
            vs[i]=np.median(size);depth_used[i]=True
            directions[i]=norm(np.median(norm(g[:,2:5]),axis=0)+directions[i])
        ix=np.flatnonzero(depth_used)
        if len(ix)<50:raise ValueError("Insufficient validated depth estimates")
        gain=vs[ix]/speed[ix]
        gain=median_filter(np.log(np.maximum(gain,1e-8)),size=5,mode="nearest")
        speed*=np.exp(np.interp(t,t[ix],gain))
    if args.clearance:
        measurements=np.loadtxt(args.clearance,delimiter=",",skiprows=1,ndmin=2)
        ix=np.rint(measurements[:,0]*5).astype(int)
        val=np.maximum(measurements[:,-1]/5,1e-6)
        # Align two independent scale cues on the station approach, where the visible
        # track and background overlap, then blend according to multiview support.
        shared=((t[ix]<16)|(t[ix]>195))&(measurements[:,1]>=10)
        factor=np.exp(np.median(np.log(speed[ix[shared]]/val[shared])))
        gain=median_filter(np.log(factor*val/speed[ix]),size=7,mode="nearest")
        speed*=np.exp(.55*np.interp(t,t[ix],gain))
    # SfM camera displacement supplies an extra local direction only where it is forward and well observed.
    dense=norm(np.diff(sc,axis=0))
    mid=st[:-1]
    dc=np.einsum("nij,nj->ni",sr[:-1],dense)
    ok=(sn[:-1]>=50)&(sn[1:]>=50)&(np.diff(st)<.25)&(dc[:,2]>.65)
    for i in range(N):
        q=(np.abs(mid-t[i])<.36)&ok
        if q.sum()>=2:
            directions[i]=norm(directions[i]+norm(np.median(dc[q],axis=0)))
    dynamics={}
    if args.vertical and args.clearance and args.depth:
        world_direction=np.einsum("nij,nj->ni",W,directions)
        down=-np.asarray(rotation_validation["up"])
        grade=median_filter(world_direction@down,size=7,mode="nearest")
        # Powered ascent and free coasting are distinguishable directly in the movie.
        # Fit velocities in one-second knots with a robust gravity/drag residual.
        # Coasting is used only between the lift and the deceleration before the station.
        sample=np.arange(0,N,5);zt=t[sample];obs=speed[sample]*5.
        lift=(zt>=22)&(zt<=85);coast=(zt>=93)&(zt<=185)
        start=np.flatnonzero(coast)[0];end=np.flatnonzero(coast)[-1]
        g=np.array([grade[j:j+5].mean() for j in sample])
        lift_speed=float(np.exp(np.median(np.log(np.maximum(obs[lift],.05)))))
        u0=np.maximum(obs[start:end+1],.3)
        def dynamic(x):
            v=np.exp(x);mid_v=(v[1:]+v[:-1])/2.
            accel=np.diff(v)-9.80665*g[start:end]+.00050*mid_v**2+.10
            return np.r_[accel/.95,np.log(v/np.maximum(obs[start:end+1],.2))/1.05,
                         np.log(v[0]/lift_speed)/.35,np.diff(v,n=2)/3.5]
        v=np.exp(least_squares(dynamic,np.log(u0),loss="soft_l1",max_nfev=150).x)
        slow=np.interp(t,zt[lift],np.full(lift.sum(),lift_speed))
        lw=np.clip((t-17)/6,0,1)*np.clip((93-t)/5,0,1)
        speed=(1-lw)*speed+lw*slow/5
        blend=np.clip((t-92)/3,0,1)*np.clip((191-t)/6,0,1)
        speed=(1-blend)*speed+blend*np.interp(t,zt[start:end+1],v)/5
        dynamics=dict(lift_speed_prior=lift_speed,coasting_peak=float(max(v)),coasting_window_s=[93,185])
    vec=np.einsum("nij,nj->ni",W,directions)*speed[:,None]
    # The relative end pose is measured from common station structure, in initial-camera coordinates.
    fit=(st[:-1]<8)&(np.diff(st)<.25)&(sn[:-1]>65)&(np.linalg.norm(np.diff(sc,axis=0),axis=1)>1e-7)
    ref_speed=np.linalg.norm(np.diff(sc,axis=0),axis=1)[fit]/np.diff(st)[fit]
    scale=np.median(np.interp(mid[fit],t,speed)*5/ref_speed)
    target=(sc[-1]-sc[0])*scale
    # Many scene tracks measure a relative camera displacement across time bins. Convert their
    # arbitrary SfM units using nearby measured visible motion in the earlier bin.
    pairs=[];targets=[];sigma=[]
    with (args.sfm/"model-0-reobservations.csv").open() as stream:
        for row in csv.DictReader(stream):
            a,b,num=map(int,row.values())
            if num<15:continue
            ia=np.where((st>=a)&(st<a+5)&(sn>=50))[0];ib=np.where((st>=b)&(st<b+5)&(sn>=50))[0]
            if len(ia)<5 or len(ib)<5:continue
            k=ia[len(ia)//2];j=ib[len(ib)//2]
            sample=(mid>=a-1)&(mid<a+6)&ok
            if sample.sum()<6:continue
            sfmspeed=np.linalg.norm(np.diff(sc,axis=0),axis=1)[sample]/np.diff(st)[sample]
            gain=np.median(np.interp(mid[sample],t,speed)*5/np.maximum(sfmspeed,1e-8))
            delta=W[round(st[k]*5)]@sr[k]@(sc[j]-sc[k])*gain
            if not np.isfinite(delta).all():continue
            pairs.append((round(st[k]*5),round(st[j]*5)));targets.append(delta)
            sigma.append(max(.25,.15*np.linalg.norm(delta),4*np.median(speed[(t>=a)&(t<a+5)])))
    pairs.append((0,N-1));targets.append(target);sigma.append(max(.09,np.median(speed[:40])*2))
    pairs=np.asarray(pairs);targets=np.array(targets);sigma=np.array(sigma)
    knots=np.unique(np.r_[np.arange(0,N,30),N-1])
    F=np.arange(N)
    calibrated=bool(args.bearings)
    def predict(x):
        coef=x[:len(knots)*3].reshape(-1,3)
        shifts=np.column_stack([np.interp(F,knots,y) for y in coef.T])
        # Smooth yaw and pitch drift and positive local scale, constrained by historical views.
        angles=np.column_stack([shifts[:,1],shifts[:,0],np.zeros(N)])
        ls=shifts[:,2].copy()
        if calibrated:
            angles=-np.asarray(rotation_validation["up"])[None,:]*shifts[:,0,None]
            ls=(1-lw)*ls+lw*x[-1]
        v=Rotation.from_rotvec(angles).apply(vec)*np.exp(ls[:,None])
        return np.vstack([np.zeros(3),np.cumsum(v[:-1],axis=0)]),angles,ls
    def resid(x):
        coef=x[:len(knots)*3].reshape(-1,3);p,ang,ls=predict(x)
        tar=targets
        if calibrated:
            tar=Rotation.from_rotvec(ang[pairs[:,0]]).apply(targets)*np.exp(ls[pairs[:,0],None])
        err=(p[pairs[:,1]]-p[pairs[:,0]]-tar)/sigma[:,None]
        if calibrated:
            return np.r_[err.ravel(),(coef/[.10,.02,.22]).ravel(),(np.diff(coef,axis=0)/[.04,.01,.10]).ravel(),coef[0]/.002,x[-1]/.65]
        return np.r_[err.ravel(),(coef/[.3,.16,.4]).ravel(),(np.diff(coef,axis=0)/[.12,.08,.18]).ravel(),coef[0]/.002]
    bounds=(-np.inf,np.inf)
    if calibrated:
        # Monocular similarity constraints also admit a collapsed stationary solution.
        # Retain the separately measured nonzero lift and constrain corrections to the
        # visual azimuth and velocity, even when an inconsistent closure remains.
        lim=np.tile([np.deg2rad(14),.03,np.log(1.65)],len(knots))
        bounds=(np.r_[-lim,np.log(.75)],np.r_[lim,np.log(1.65)])
    fit=least_squares(resid,np.zeros(3*len(knots)+int(calibrated)),bounds=bounds,loss="soft_l1",max_nfev=120,ftol=1e-5)
    path,angles,_=predict(fit.x)
    if calibrated:
        W=Rotation.from_rotvec(angles).as_matrix()@W
        dynamics["lift_speed_fitted"]=float(lift_speed*np.exp(fit.x[-1]))
    # Fitted angular adjustments modify the path tangent; camera orientation stays image-derived.
    path=path@W[0];R=W.transpose(0,2,1)@W[0]
    observed=np.zeros(N,bool);observed[idx]=True
    attitude=np.zeros(N,bool);attitude[frame]=True
    smoother={}
    if calibrated:
        from reobservation_positions import smooth
        path,smoother=smooth(path,st,sc,sn,loops,speed,attitude,observed,depth_used)
    np.savez_compressed(args.work/(args.output+".npz"),t=t,C=path,Rcw=R,rail=observed,orientation=attitude,depth=depth_used)
    report=dict(rail_speed_frames=len(idx),depth_speed_frames=int(depth_used.sum()),poses_with_strong_rotation=len(frame),total=len(t),orientation_holdout=rotation_validation,dynamics=dynamics,station_smoothing=smoother,reobservation_constraints=len(pairs)-1,
                longest_rail_gap_s=float(max(np.diff(idx))/5),closure_raw=float(np.linalg.norm(vec[:-1].sum(0)-target)),
                closure_fit=float(np.linalg.norm(path[-1]-target@W[0])),interval_speed=[round(float(np.median(speed[(t>=a)&(t<a+10)])),4) for a in range(0,300,10)])
    print(report,flush=True);(args.work/(args.output+".json")).write_text(json.dumps(report,indent=2))

if __name__=="__main__":main()
