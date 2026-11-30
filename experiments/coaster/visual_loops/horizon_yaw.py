"""Estimate yaw changes from static bearings with video-estimated gravity and forward translation."""
import argparse
import csv
from pathlib import Path
import cv2
import numpy as np
from rail_motion import mask_image

def normalize(x):return x/np.maximum(1e-9,np.linalg.norm(x,axis=-1,keepdims=True))
def level(g):
    up=normalize(g);z=normalize(np.array([0.,0.,1.])-up[2]*up)
    return np.column_stack([normalize(np.cross(z,up)),-up,z])

def tracks(frames,gravity,tangent,i,dt):
    src=frames[0]
    mask,_=mask_image(cv2.cvtColor(src,cv2.COLOR_GRAY2BGR))
    pars=dict(winSize=(19,19),maxLevel=3,criteria=(cv2.TERM_CRITERIA_COUNT|cv2.TERM_CRITERIA_EPS,23,.016))
    p=cv2.goodFeaturesToTrack(src,850,.007,6,mask=mask)
    if p is None:return None
    xy=p.copy();good=np.ones(len(p),bool)
    for a,b in zip(frames,frames[1:]):
        q,ok,_=cv2.calcOpticalFlowPyrLK(a,b,xy,None,**pars)
        rv,rev,_=cv2.calcOpticalFlowPyrLK(b,a,q,None,**pars)
        good&=(ok[:,0]!=0)&(rev[:,0]!=0)&(np.linalg.norm(rv-xy,axis=2)[:,0]<.6)
        xy=q
    p=p[good,0];q=xy[good,0]
    if len(p)<22:return None
    K=np.array([[385.74,0,319.5],[0,385.74,179.5],[0,0,1.]])
    dist=np.array([-.1345,0.,0.,0.])
    def to_level(uv,g):
        b=cv2.undistortPoints(uv[:,None,:],K,dist)[:,0,:]
        return normalize(np.column_stack([b,np.ones(len(b))]))@level(g)
    a=to_level(p,gravity[i]);b=to_level(q,gravity[i+dt]);d=normalize(tangent[i]@level(gravity[i]))
    # Each bearing pair constrains yaw and translation through the epipolar plane.
    # Favor distant features near the visually measured horizon as an independent rotation cue.
    bphi=np.arctan2(b[:,0],b[:,2]);aphi=np.arctan2(a[:,0],a[:,2])
    da=(aphi-bphi+np.pi)%(2*np.pi)-np.pi
    far=(np.abs(a[:,1])<.10)&(np.abs(b[:,1])<.11)
    pure=np.median(da[far]) if far.sum()>=8 else np.median(da)
    grid=pure+np.deg2rad(np.arange(-8.,8.01,.25))
    cs=np.cos(grid)[:,None];ss=np.sin(grid)[:,None]
    bx=cs*b[:,0]+ss*b[:,2];bz=-ss*b[:,0]+cs*b[:,2];by=b[:,1]
    # Evaluate signed distances to the epipolar plane with a fixed forward-direction seed.
    n=np.cross(a,d);den=np.maximum(.09,np.linalg.norm(n,axis=1))
    err=np.abs(bx*n[:,0]+by*n[:,1]+bz*n[:,2])/den
    # Sky and horizon features with negligible parallax constrain the rotation directly.
    loss=np.median(np.minimum(err,.04),axis=1)
    if far.sum()>=12:
        loss+=.20*np.median(np.minimum(np.abs(grid[:,None]-da[far]),.045),axis=1)
    k=int(np.argmin(loss));e=err[k]
    if k in (0,len(grid)-1) or np.median(e)>.016:return None
    return [i,dt,grid[k],pure,len(a),int(far.sum()),float(np.median(e)),int((e<.008).sum())]

def main():
    cmd=argparse.ArgumentParser();cmd.add_argument("video");cmd.add_argument("poses",type=Path);cmd.add_argument("vertical",type=Path);cmd.add_argument("flows",type=Path);cmd.add_argument("out",type=Path);args=cmd.parse_args()
    cv2.setNumThreads(2);cv2.setRNGSeed(973)
    v=np.loadtxt(args.vertical,skiprows=1,delimiter=",");vo=np.load(args.poses);W=vo["Rcw"].transpose(0,2,1);nt=len(W);idx=np.rint(v[:,0]*5).astype(int)
    # Retain sub-second roll and pitch measured by multiview rotations, correcting them with the image verticals.
    ups=np.einsum("nij,nj->ni",W[idx],v[:,1:4])
    up=normalize(np.column_stack([np.interp(np.arange(nt),idx,ups[:,k]) for k in range(3)]))
    gravity=np.einsum("nji,nj->ni",W,up)
    flow=np.load(args.flows);ok=(flow[:,4]>.63)&(flow[:,8]>40)
    tangent=np.tile([0.,0.,1.],(nt,1))
    for i in range(nt):
        sample=flow[ok&(abs(flow[:,0]-i)<3),2:5]
        if len(sample)>1:tangent[i]=normalize(np.median(sample,axis=0))
    cap=cv2.VideoCapture(args.video);buf=[];result=[]
    for fr in range(int(cap.get(cv2.CAP_PROP_FRAME_COUNT))):
        if not cap.grab():break
        if fr%2:continue
        ok,img=cap.retrieve()
        if not ok:break
        buf.append(cv2.cvtColor(img,cv2.COLOR_BGR2GRAY));buf=buf[-13:]
        if fr%6:continue
        j=fr//6
        for dt in (1,4):
            if j<dt or (dt==4 and j%2):continue
            ims=buf[-(3*dt+1):]
            # Extra intermediate frames avoid jumps on the faster sections.
            if dt==4:ims=ims[::2]
            a=tracks(ims,gravity,tangent,j-dt,dt)
            if a is not None:result.append(a)
        if j%300==0:print(j,len(result),flush=True)
    np.savetxt(args.out,result,delimiter=",",header="frame,offset,yaw_rad,horizon_rad,n,n_horizon,median_sine_error,inlier_count",comments="")
if __name__=="__main__":main()
