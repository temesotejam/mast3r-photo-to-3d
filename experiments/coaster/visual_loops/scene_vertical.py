"""Estimate a camera-frame vertical direction from scene content, without IMU or maps."""
import argparse
import csv
from pathlib import Path
import cv2
import numpy as np
import torch
from geocalib import GeoCalib

def main():
    parser=argparse.ArgumentParser();parser.add_argument("video");parser.add_argument("out",type=Path);args=parser.parse_args()
    args.out.mkdir(parents=True,exist_ok=True);torch.set_num_threads(4);cv2.setNumThreads(1)
    model=GeoCalib().eval();cap=cv2.VideoCapture(args.video);rows=[]
    for i in range(int(cap.get(cv2.CAP_PROP_FRAME_COUNT))):
        if not cap.grab():break
        if i%30:continue
        ok,im=cap.retrieve()
        if not ok:continue
        tensor=torch.from_numpy(cv2.cvtColor(im,cv2.COLOR_BGR2RGB)).permute(2,0,1).float()/255.
        result=model.calibrate(tensor,priors={"focal":torch.tensor(385.)})
        g=result["gravity"].vec3d.detach().numpy().reshape(-1,3)[0]
        sigma=result.get("gravity_uncertainty",torch.tensor(.08)).detach().numpy().reshape(-1)
        if np.isfinite(g).all():rows.append([i/30,*g,float(np.max(sigma))])
        if i%900==0:print("Vertical",i//30,flush=True)
    with (args.out/"scene-vertical.csv").open("w",newline="") as f:
        w=csv.writer(f);w.writerow(["time_s","up_x","up_y","up_z","sigma_rad"]);w.writerows(rows)
    if len(rows)<10:raise RuntimeError("Insufficient visual verticals")
if __name__=="__main__":main()
