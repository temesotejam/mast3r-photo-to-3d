"""Use monocular outdoor depth and held-out image correspondences to measure local travel."""
import argparse
import csv
import json
from pathlib import Path
import cv2
import numpy as np
import torch
from PIL import Image
from transformers import AutoImageProcessor,AutoModelForDepthEstimation
from huggingface_hub import model_info

MODEL="depth-anything/Depth-Anything-V2-Metric-Outdoor-Small-hf"
K=np.array([[380.,0,319.5],[0,380.,179.5],[0,0,1.]])
DIST=np.array([-.145,0.,0.,0.])

def correspond(src,dst):
    mask=np.full(src.shape,255,np.uint8)
    cv2.fillPoly(mask,[np.int32([[0,360],[92,273],[196,219],[287,189],[376,201],[531,269],[640,338],[640,360]])],0)
    p=cv2.goodFeaturesToTrack(src,1200,.005,5,mask=mask)
    if p is None or len(p)<24:return None
    def lk(a,b,p):
        return cv2.calcOpticalFlowPyrLK(a,b,p,None,winSize=(23,23),maxLevel=3)
    q,ok,_=lk(src,dst,p);back,ok2,_=lk(dst,src,q)
    valid=(ok[:,0]!=0)&(ok2[:,0]!=0)&(np.linalg.norm(p-back,axis=2)[:,0]<.65)
    p,q=p[valid,0],q[valid,0]
    within=(q[:,0]>=1)&(q[:,0]<639)&(q[:,1]>=1)&(q[:,1]<359)
    return p[within],q[within]

def estimate(src,dst,depth):
    matches=correspond(src,dst)
    if matches is None:return None
    p,q=matches
    xy=np.rint(p).astype(int)
    dep=depth[xy[:,1],xy[:,0]]
    good=(dep>.6)&(dep<70)
    p,q,dep,xy=p[good],q[good],dep[good],xy[good]
    if len(p)<28:return None
    rays=cv2.undistortPoints(p[:,None,:],K,DIST)[:,0]
    X=np.column_stack([rays,np.ones(len(p))])*dep[:,None]
    hold=((xy[:,0]//7+3*(xy[:,1]//7))%4)==0
    if hold.sum()<6 or (~hold).sum()<18:return None
    ok,rv,t,inl=cv2.solvePnPRansac(X[~hold],q[~hold],K,DIST,iterationsCount=450,reprojectionError=2.5,confidence=.999,flags=cv2.SOLVEPNP_EPNP)
    if not ok or inl is None or len(inl)<15:return None
    fit=np.flatnonzero(~hold)[inl[:,0]]
    rv,t=cv2.solvePnPRefineLM(X[fit],q[fit],K,DIST,rv,t)
    A=cv2.Rodrigues(rv)[0];delta=-A.T@t[:,0]
    pred=cv2.projectPoints(X[hold],rv,t,K,DIST)[0][:,0]
    err=np.linalg.norm(pred-q[hold],axis=1)
    # Demand repeatable motion across the image and held-out features.
    if np.median(err)>3.5 or (err<3).sum()<6 or cv2.contourArea(cv2.convexHull(p[fit]))/(640*360)<.055:return None
    return [*delta,*rv[:,0],len(fit),int(hold.sum()),np.median(err),float(np.mean(err<3))]

def main():
    parser=argparse.ArgumentParser();parser.add_argument("video");parser.add_argument("out",type=Path);args=parser.parse_args()
    args.out.mkdir(exist_ok=True,parents=True);torch.set_num_threads(4);cv2.setNumThreads(2);cv2.setRNGSeed(173)
    revision=model_info(MODEL).sha
    processor=AutoImageProcessor.from_pretrained(MODEL,revision=revision)
    model=AutoModelForDepthEstimation.from_pretrained(MODEL,revision=revision).eval()
    cap=cv2.VideoCapture(args.video);count=int(cap.get(cv2.CAP_PROP_FRAME_COUNT));rows=[]
    for frame in range(0,count,12):
        images=[]
        for k in range(min(12,count-frame)):
            ok,im=cap.read()
            if not ok:break
            if k in (0,1,3,6):images.append(im)
        if len(images)<4:break
        source=images[0];pil=Image.fromarray(cv2.cvtColor(source,cv2.COLOR_BGR2RGB))
        X=processor(images=pil,size={"height":322,"width":574},keep_aspect_ratio=False,return_tensors="pt")
        with torch.inference_mode():
            output=model(**X).predicted_depth[:,None]
            depth=torch.nn.functional.interpolate(output,size=(360,640),mode="bilinear",align_corners=False)[0,0].numpy()
        gray=cv2.cvtColor(source,cv2.COLOR_BGR2GRAY)
        for offset,image in zip((1,3,6),images[1:]):
            measurement=estimate(gray,cv2.cvtColor(image,cv2.COLOR_BGR2GRAY),depth)
            if measurement is not None:rows.append([frame/30,offset,*measurement])
        if frame%600==0:print(frame,count,len(rows),flush=True)
    cap.release()
    with (args.out/"depth-travel.csv").open("w",newline="") as f:
        w=csv.writer(f);w.writerow(["time_s","offset_frames","dx","dy","dz","rx","ry","rz","train_inliers","hold_n","hold_median_px","hold_fraction_within3"]);w.writerows(rows)
    (args.out/"depth-model.json").write_text(json.dumps(dict(model=MODEL,revision=revision,measurements=len(rows)),indent=2))
    if not rows:raise RuntimeError("No validated depth-motion estimates")
if __name__=="__main__":main()
