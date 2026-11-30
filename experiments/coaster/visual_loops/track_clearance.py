"""Measure scale using near painted track landmarks reconstructed across multiple video frames."""
import argparse
import csv
import json
from pathlib import Path
import cv2
import numpy as np
from rail_motion import mask_image

def main():
    p=argparse.ArgumentParser();p.add_argument("video");p.add_argument("scene",type=Path);p.add_argument("out",type=Path);args=p.parse_args()
    rows=list(csv.DictReader((args.scene/"model-0-poses.csv").open()))
    ts=np.array([float(r["t"]) for r in rows]);C=np.array([[float(r["c"+s]) for s in "xyz"] for r in rows])
    R=np.array([[float(r[f"r{i}{j}"]) for i in range(3) for j in range(3)] for r in rows]).reshape(-1,3,3)
    pts=np.load(args.scene/"model-0-points.npz")["points"]
    f,cx,cy,k=json.loads((args.scene/"summary.json").read_text())["models"][0]["calibration"][0]
    cap=cv2.VideoCapture(args.video);data=[]
    for frame in range(int(cap.get(cv2.CAP_PROP_FRAME_COUNT))):
        if not cap.grab():break
        if frame%6:continue
        t=frame/30;ix=np.argmin(abs(ts-t))
        if abs(ts[ix]-t)>.001:continue
        lo=np.argmin(abs(ts-(t-.4)));hi=np.argmin(abs(ts-(t+.4)))
        if max(abs(ts[lo]-t),abs(ts[hi]-t))>.61 or ts[hi]-ts[lo]<.2:continue
        v=R[ix]@(C[hi]-C[lo])/(ts[hi]-ts[lo]);s=np.linalg.norm(v)
        if s<1e-9 or v[2]<.58*s:continue
        ok,img=cap.retrieve()
        if not ok:continue
        mask,red=mask_image(img);colors=cv2.dilate(red.astype(np.uint8),np.ones((5,5),np.uint8))
        sel=(pts[:,5]<=t+.1)&(pts[:,6]>=t-.1)
        cloud=(pts[sel,:3]-C[ix])@R[ix].T;cloud=cloud[cloud[:,2]>1e-6]
        uv=cloud[:,:2]/cloud[:,2,None];r2=(uv**2).sum(1)
        uv=uv*(1+k*r2[:,None])*f+[cx,cy]
        keep=(r2<2)&(uv[:,0]>80)&(uv[:,0]<560)&(uv[:,1]>120)&(uv[:,1]<355)
        pix=uv[keep].round().astype(int);X=cloud[keep]
        if len(X)<8:continue
        used=colors[pix[:,1],pix[:,0]].astype(bool)&(mask[pix[:,1],pix[:,0]]>0)
        if used.sum()<7:continue
        dist=np.linalg.norm(np.cross(X[used],v/s),axis=1)
        # Quantiles resist adjacent track and background red signage.
        q=np.percentile(dist,[20,35,55])
        if q[0]<1e-8 or q[2]/q[0]>9:continue
        data.append([t,len(dist),s,*q,s/q[1]])
    np.savetxt(args.out,np.array(data),delimiter=",",header="t,n,sfm_speed,clearance20,clearance35,clearance55,speed_over_clearance",comments="")
    print("Recovered clearance in",len(data),"views")
if __name__=="__main__":main()
