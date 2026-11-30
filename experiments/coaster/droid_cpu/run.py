"""Run the pinned monocular DROID-SLAM inference pipeline with CPU operators."""
import argparse
import csv
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import time
from types import SimpleNamespace

import cv2
import numpy as np
import torch

import cpu_ba
import cpu_geometry as ops

REVISION = "2dfd39f0dcad44012ca7bbb8aa70b55edbfa9c99"
WIDTH, HEIGHT = 256, 144
SUPPORT = {}


def measure_filler(graph, target_offset, times):
    """Record image agreement after the standard six motion-only updates."""
    coords, valid = graph.video.reproject(graph.ii, graph.jj)
    residual = (graph.target-coords).norm(dim=-1)[0]
    weight = graph.weight[0].amin(dim=-1)
    h, w = residual.shape[-2:]
    x,y = coords[0].unbind(-1)
    # Exclude the train nose in the source keyframe when judging support.
    top = max(1,int(.72*h))
    visible = (valid[0,...,0] > 0) & (x >= 0) & (x < w-1) & (y >= 0) & (y < h-1)
    good = visible & (weight > .05) & (residual < 1.0)
    for k,t in enumerate(times):
        edges = graph.jj == target_offset+k
        if not edges.any():
            SUPPORT[float(t)] = 0.0
            continue
        fraction = good[edges,:top,:].float().mean(dim=(1,2)).max()
        SUPPORT[float(t)] = float(fraction)


def prepare(source, temp):
    head = subprocess.check_output(["git","-C",str(source),"rev-parse","HEAD"],text=True).strip()
    if head != REVISION:
        raise ValueError(f"Expected upstream revision {REVISION}")
    root = Path(temp)/"core"
    shutil.copytree(source/"droid_slam",root)
    # Device substitutions apply only to our separate, pinned inference checkout.
    for name in ("droid.py","depth_video.py","droid_frontend.py","factor_graph.py",
                 "motion_filter.py","trajectory_filler.py","geom/projective_ops.py"):
        path = root/name
        code = path.read_text().replace('"cuda:0"','"cpu"').replace('"cuda"','"cpu"').replace(".cuda()",".cpu()")
        code = code.replace("torch.half","torch.float32").replace(".share_memory_()","")
        code = code.replace("@autocast(enabled=True)", "@autocast(enabled=False)").replace("with autocast(enabled=True)", "with autocast(enabled=False)")
        if name == "droid.py":
            code = code.replace("torch.load(weights)",'torch.load(weights,map_location="cpu",weights_only=True)')
        if name == "trajectory_filler.py":
            mark = "        Gs = SE3(self.video.poses[N:N+M].clone())"
            if code.count(mark) != 1:
                raise ValueError("Unexpected upstream trajectory filler")
            code = code.replace(mark,"        from ride_droid_metrics import measure_filler\n        measure_filler(graph, N, tstamps)\n"+mark)
        path.write_text(code)
    sys.path.insert(0,str(root))
    sys.modules["lietorch"] = ops
    sys.modules["torch_scatter"] = ops
    sys.modules["droid_backends"] = SimpleNamespace(corr_index_forward=ops.corr_index_forward,
        altcorr_forward=ops.altcorr_forward,frame_distance=cpu_ba.frame_distance,ba=cpu_ba.ba)
    sys.modules["ride_droid_metrics"] = sys.modules[__name__]


def stream(path, start, end):
    cap = cv2.VideoCapture(str(path))
    fps = cap.get(cv2.CAP_PROP_FPS)
    if abs(fps-30.0) > .001 or cap.get(cv2.CAP_PROP_FRAME_WIDTH)!=640 or cap.get(cv2.CAP_PROP_FRAME_HEIGHT)!=360:
        raise ValueError("Unexpected ride timing or dimensions")
    first = round(start * fps)
    cap.set(cv2.CAP_PROP_POS_FRAMES,first)
    sx, sy = WIDTH/640, HEIGHT/360
    # Pinhole fit against early submaps. The eight benchmark landmarks are held out.
    intrinsics = torch.tensor([385*sx,385*sy,319.5*sx,179.5*sy])
    try:
        for i in range(first,round(end*fps)+1):
            ok = cap.grab()
            if not ok:
                break
            if (i-first)%6:
                continue
            ok, image = cap.retrieve()
            timestamp = cap.get(cv2.CAP_PROP_POS_MSEC)/1000
            if not ok or abs(timestamp-i/fps) > .0167:
                raise ValueError(f"Unexpected presentation time at frame {i}")
            image = cv2.resize(image,(WIDTH,HEIGHT),interpolation=cv2.INTER_AREA)
            yield round(timestamp,6), torch.from_numpy(image).permute(2,0,1)[None],intrinsics
    finally:
        cap.release()


def run(args):
    from droid import Droid
    SUPPORT.clear()
    settings = SimpleNamespace(weights=str(args.weights),image_size=[HEIGHT,WIDTH],
        buffer=int((args.end-args.start)*5)+34,stereo=False,disable_vis=True,
        filter_thresh=2.4,warmup=8,beta=.3,frontend_nms=1,keyframe_thresh=4.,
        frontend_window=25,frontend_thresh=16.,frontend_radius=2,
        backend_nms=3,backend_radius=2,backend_thresh=22.,upsample=False)
    droid=Droid(settings)
    dst=args.output
    dst.mkdir(parents=True,exist_ok=True)
    begin=time.monotonic()
    stamps=[]
    for t,image,K in stream(args.video,args.start,args.end):
        stamps.append(t)
        droid.track(t,image,intrinsics=K)
        if len(stamps)%50==0:
            print(f"Input {t:.1f} s, {len(stamps)} samples, {droid.video.counter.value} retained keyframes",flush=True)
    stats=dict(method="DROID-SLAM CPU adaptation",upstream=REVISION,rate_hz=5,
               size=[WIDTH,HEIGHT],focal_at_640px=385.,undistortion=False,
               input_samples=len(stamps),keyframes=droid.video.counter.value,
               first_s=stamps[0] if stamps else None,last_s=stamps[-1] if stamps else None)
    poses=[]
    if droid.frontend.is_initialized:
        print("Running both upstream global BA passes and the per-frame trajectory filler",flush=True)
        trajectory=droid.terminate(stream(args.video,args.start,args.end))
        if trajectory.shape!=(len(stamps),7) or not np.isfinite(trajectory).all():
            raise ValueError("Incomplete or non-finite camera poses")
        G=ops.SE3(torch.tensor(trajectory))
        centers=(G[0].inv()*G).data[:,:3].numpy()
        poses=list(zip(stamps,centers))
        stats["status"]="completed"
    else:
        stats["status"]="insufficient_motion_for_initialization"
    with (dst/"poses.csv").open("w",newline="") as output,(dst/"evidence.csv").open("w",newline="") as evidence:
        out=csv.writer(output); out.writerow(["timestamp_s","tx","ty","tz"])
        ev=csv.writer(evidence); ev.writerow(["start_s","end_s","status","detail"])
        for idx,(t,p) in enumerate(poses):
            out.writerow([t,*p])
            if idx:
                before=poses[idx-1][0]
                confidence=min(SUPPORT.get(before,0),SUPPORT.get(t,0))
                status="observed" if confidence>=.2 else "weak" if confidence>=.05 else "unknown"
                ev.writerow([before,t,status,"filler_reprojection_and_weight"])
    stats.update(output_samples=len(poses),elapsed_s=time.monotonic()-begin)
    (dst/"summary.json").write_text(json.dumps(stats,indent=2))
    with (dst/"frame-support.csv").open("w",newline="") as file:
        w=csv.writer(file); w.writerow(["timestamp_s","best_supported_pixel_fraction"])
        w.writerows(sorted(SUPPORT.items()))
    print(json.dumps(stats),flush=True)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--repo",type=Path,required=True)
    p.add_argument("--video",type=Path,required=True)
    p.add_argument("--weights",type=Path,required=True)
    p.add_argument("--start",type=float,default=0)
    p.add_argument("--end",type=float,default=302.8)
    p.add_argument("--output",type=Path,required=True)
    p.add_argument("--width",type=int,choices=(256,512),default=256)
    args=p.parse_args()
    WIDTH,HEIGHT=args.width,args.width*9//16
    with tempfile.TemporaryDirectory() as temp:
        prepare(args.repo,temp)
        run(args)
