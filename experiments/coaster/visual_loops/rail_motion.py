"""Estimate relative forward travel from short-baseline flow on painted track structure."""
import cv2
import numpy as np
from pathlib import Path
import argparse

K=np.array([[385.,0,319.5],[0,385.,179.5],[0,0,1.]])

def mask_image(im):
    hsv=cv2.cvtColor(im,cv2.COLOR_BGR2HSV);h,s,v=cv2.split(hsv)
    red=((h<13)|(h>168))&(s>80)&(v>55)
    mask=np.full(im.shape[:2],255,np.uint8)
    cv2.fillPoly(mask,[np.int32([[7,360],[94,276],[195,224],[285,196],[374,207],[520,268],[638,350],[640,360]])],0)
    return mask,red&(mask!=0)

def track_pair(a,b):
    mask,red=mask_image(a);_,red2=mask_image(b)
    x=cv2.cvtColor(a,cv2.COLOR_BGR2GRAY);y=cv2.cvtColor(b,cv2.COLOR_BGR2GRAY)
    allpts=cv2.goodFeaturesToTrack(x,800,.009,6,mask=mask)
    rail=cv2.goodFeaturesToTrack(x,250,.006,4,mask=(cv2.dilate(red.astype(np.uint8),np.ones((5,5),np.uint8))*mask))
    if allpts is None or len(allpts)<30:return None
    pts=np.concatenate([allpts,rail]) if rail is not None else allpts
    def flow(a,b,p,ref=None):
        return cv2.calcOpticalFlowPyrLK(a,b,p,ref,winSize=(19,19),maxLevel=3,
                   criteria=(cv2.TERM_CRITERIA_EPS|cv2.TERM_CRITERIA_COUNT,25,.015))
    dest,ok,_=flow(x,y,pts);rev,ok2,_=flow(y,x,dest)
    valid=(ok[:,0]>0)&(ok2[:,0]>0)&(np.linalg.norm(rev-pts,axis=2)[:,0]<.7)
    p=pts[valid,0];q=dest[valid,0]
    if len(p)<45:return None
    try:E,inside=cv2.findEssentialMat(p,q,K,cv2.RANSAC,.999,.65,maxIters=700)
    except cv2.error:return None
    if E is None:return None
    n,A,t,m=cv2.recoverPose(E[:3],p,q,K,mask=inside.copy(),distanceThresh=1000)[:4]
    if n<28:return None
    direction=-A.T@t[:,0]
    src=np.round(p).astype(int).clip([0,0],[639,359]);dst=np.round(q).astype(int).clip([0,0],[639,359])
    dilate=lambda a: cv2.dilate(a.astype(np.uint8),np.ones((7,7),np.uint8))
    onrail=(dilate(red)[src[:,1],src[:,0]]!=0)&(dilate(red2)[dst[:,1],dst[:,0]]!=0)
    use=(m[:,0]>0)&onrail
    # Upper structures are often distant rails on other sections of the ride.
    use&=(p[:,1]>115)&(abs(p[:,0]-320)<220)
    if use.sum()<5:return None
    h=cv2.triangulatePoints(K@np.eye(3,4),K@np.column_stack([A,t]),p[use].T.astype(float),q[use].T.astype(float))
    g=np.abs(h[3])>1.e-8;xyz=(h[:3,g]/h[3:,g]).T
    clearance=np.linalg.norm(np.cross(xyz,direction),axis=1)
    values=clearance[(xyz[:,2]>0)&(clearance>1.e-3)]
    if len(values)<5:return None
    return [*direction,*cv2.Rodrigues(A)[0][:,0],n,len(values),*np.percentile(1/values,[25,50,75])]

def main():
    parser=argparse.ArgumentParser()
    parser.add_argument("video",nargs="?",default="source/ride.mp4")
    parser.add_argument("output",type=Path,nargs="?",default=Path("work/visual-loops/rail-flows.npy"))
    args=parser.parse_args()
    cv2.setNumThreads(2);cv2.setRNGSeed(517)
    cap=cv2.VideoCapture(args.video);rows=[]
    if not cap.isOpened():raise ValueError(args.video)
    for i in range(int(cap.get(cv2.CAP_PROP_FRAME_COUNT))//6):
        imgs=[]
        for k in range(6):
            ok,im=cap.read()
            if not ok:break
            imgs.append(im)
        if len(imgs)<6:break
        # Longer baselines preserve parallax during slow ascent; short ones retain fast motion.
        for k in (2,5):
            out=track_pair(imgs[0],imgs[k])
            if out is not None:rows.append([i,k,*out])
        if i%200==0:print(i,len(rows),flush=True)
    np.save(args.output,np.asarray(rows));cap.release()

if __name__=="__main__":main()
