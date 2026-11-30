"""Generate local odometry directly from the movie for intervals without global camera poses."""
import argparse
from pathlib import Path
import cv2
import numpy as np
from rail_motion import mask_image,K

def pair(a,b):
    x=cv2.cvtColor(a,cv2.COLOR_BGR2GRAY);y=cv2.cvtColor(b,cv2.COLOR_BGR2GRAY)
    mask,_=mask_image(a)
    p=cv2.goodFeaturesToTrack(x,550,.008,7,mask=mask)
    if p is None or len(p)<22:return None
    def track(a,b,p):
        return cv2.calcOpticalFlowPyrLK(a,b,p,None,winSize=(21,21),maxLevel=3,
                    criteria=(cv2.TERM_CRITERIA_EPS|cv2.TERM_CRITERIA_COUNT,25,.018))
    q,ok,_=track(x,y,p);rev,ok2,_=track(y,x,q)
    good=(ok[:,0]!=0)&(ok2[:,0]!=0)&(np.linalg.norm(rev-p,axis=2)[:,0]<.75)
    p=p[good,0];q=q[good,0]
    if len(p)<22:return None
    try:
        E,mask=cv2.findEssentialMat(p,q,K,cv2.RANSAC,.999,.8,maxIters=800)
        if E is not None:
            n,A,t,m=cv2.recoverPose(E[:3],p,q,K,mask=mask,distanceThresh=700)[:4]
            d=-A.T@t[:,0]
            if n>=max(18,.28*len(p)) and d[2]>.38 and np.linalg.norm(cv2.Rodrigues(A)[0])<.85:
                good=m[:,0]!=0
                v=(np.column_stack([p[good],np.ones(n)])@np.linalg.inv(K).T)@A.T
                pixels=(v[:,:2]/np.maximum(v[:,2:],1e-9))*K[0,0]+K[:2,2]
                size=np.median(np.linalg.norm(pixels-q[good],axis=1))/K[0,0]
                return A,d,max(.0001,size),True
        H,m=cv2.findHomography(p,q,cv2.RANSAC,2.)
        if H is None or m.sum()<22:return None
        h=np.linalg.inv(K)@H@K
        u,_,v=np.linalg.svd(h if np.linalg.det(h)>0 else -h)
        A=u@np.diag([1,1,np.linalg.det(u@v)])@v
        if np.linalg.norm(cv2.Rodrigues(A)[0])>.85:return None
        return A,np.array([0.,0.,1.]),max(.0001,np.median(np.linalg.norm(p-q,axis=1))/K[0,0]),False
    except cv2.error:return None

def main():
    p=argparse.ArgumentParser();p.add_argument("video");p.add_argument("output",type=Path);args=p.parse_args()
    cv2.setNumThreads(2);cv2.setRNGSeed(911)
    cap=cv2.VideoCapture(args.video);valid,src=cap.read()
    if not valid:raise ValueError(args.video)
    C=[np.zeros(3)];R=[np.eye(3)];quality=[True]
    while True:
        batch=[src]
        for _ in range(6):
            ok,im=cap.read()
            if not ok:break
            batch.append(im)
        if len(batch)<7:break
        src=batch[-1];result=pair(batch[0],batch[-1])
        if result is None or not result[3]:
            a=pair(batch[0],batch[3]);b=pair(batch[3],batch[6])
            if a is not None and b is not None:
                step=a[1]*a[2]+a[0].T@b[1]*b[2]
                size=max(1e-7,np.linalg.norm(step))
                result=b[0]@a[0],step/size,size,a[3] and b[3]
        if result is None:result=np.eye(3),np.array([0.,0.,1.]),.001,False
        A,d,s,good=result;C.append(C[-1]+R[-1].T@d*s);R.append(A@R[-1]);quality.append(good)
        if len(R)%300==0:print("local poses",len(R),flush=True)
    np.savez_compressed(args.output,t=np.arange(len(C))/5,C=C,Rcw=R,translation_observed=quality)
    print("finished",len(C),sum(quality))

if __name__=="__main__":main()
