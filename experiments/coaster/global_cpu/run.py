"""MASt3R-SLAM single-threaded CPU inference with ASMK retrieval and Sim(3) optimization."""
import argparse
import csv
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"frontend_cpu"))
import track
import cpu_ops
import ray_graph


def check_ray_derivative():
    rng=np.random.default_rng(2)
    xi=rng.normal(size=(12,3))
    xj=rng.normal(size=(12,3))
    ti=ray_graph.exp_sim(rng.normal(size=7)*.1)
    tj=ray_graph.exp_sim(rng.normal(size=7)*.1)
    e,J=ray_graph.residual_jacobian(ti,tj,xi,xj)
    for k in range(7):
        step=np.eye(7)[k]*1.e-6
        inc=ray_graph.exp_sim(step)
        e1,_=ray_graph.residual_jacobian(ti,inc@tj,xi,xj)
        e2,_=ray_graph.residual_jacobian(inc@ti,tj,xi,xj)
        np.testing.assert_allclose((e1-e)/1.e-6,J[:,:,k],atol=4.e-5)
        np.testing.assert_allclose((e2-e)/1.e-6,-J[:,:,k],atol=4.e-5)


def append_keyframe(graph, retrieval, frame, cfg):
    frames=graph.frames
    current=len(frames)
    frames.append(frame)
    candidates=retrieval.update(frame,True,**cfg["retrieval"])
    prior=sorted(set(candidates+([current-1] if current else []))-{current})
    if prior:
        graph.add_factors(prior,[current]*len(prior),cfg["local_opt"]["min_match_frac"])
        ray_graph.solve(graph)


def recover(graph,retrieval,frame,cfg):
    frames=graph.frames
    candidates=retrieval.update(frame,False,**cfg["retrieval"])
    if not candidates:
        return False
    index=len(frames)
    frames.append(frame)
    ok=graph.add_factors([index]*len(candidates),candidates,cfg["reloc"]["min_match_frac"],is_reloc=cfg["reloc"]["strict"])
    if not ok:
        frames.pop()
        return False
    retrieval.update(frame,True,**cfg["retrieval"])
    frame.T_WC=cpu_ops.Sim3(frames[candidates[0]].T_WC.matrix.clone())
    ray_graph.solve(graph)
    return True


def save(dst,frames,records,elapsed):
    rows=[]
    nrecovered=0
    nmiss=0
    for t,k,relative,event in records:
        if k is None:
            nmiss+=1
            continue
        pose=frames[k].T_WC.matrix @ relative
        if not torch.isfinite(pose).all():
            raise ValueError("Invalid optimized pose")
        rows.append((t,*pose[:3,3].tolist()))
        nrecovered+=int(event=="relocalized")
    with (dst/"poses.csv").open("w",newline="") as f:
        w=csv.writer(f); w.writerow(["timestamp_s","tx","ty","tz"]); w.writerows(rows)
    with (dst/"events.csv").open("w",newline="") as f:
        w=csv.writer(f); w.writerow(["timestamp_s","event"])
        w.writerows((t,event) for t,_,_,event in records)
    with (dst/"evidence.csv").open("w",newline="") as f:
        w=csv.writer(f);w.writerow(["start_s","end_s","status","detail"])
        for before,after in zip(records,records[1:]):
            ok=before[1] is not None and after[1] is not None
            w.writerow([before[0],after[0],"observed" if ok else "unknown","accepted_graph_poses" if ok else "lost"])
    stats=dict(method="MASt3R-SLAM CPU graph adaptation",inputs=len(records),poses=len(rows),
               keyframes=len(frames),missing=nmiss,relocalizations=nrecovered,
               edges=None,first_s=records[0][0],last_input_s=records[-1][0],last_pose_s=rows[-1][0],
               first_lost=next((r[0] for r in records if r[1] is None),None),elapsed_s=elapsed)
    return stats


@torch.inference_mode()
def run(a):
    check_ray_derivative()
    cfg=track.load_frontend(a.slam_dir)
    cfg["dataset"]["img_downsample"]=2
    from mast3r.model import AsymmetricMASt3R
    from mast3r_slam.mast3r_utils import mast3r_inference_mono,load_retriever
    from mast3r_slam.frame import create_frame
    from mast3r_slam.tracker import FrameTracker
    from mast3r_slam.global_opt import FactorGraph
    model=AsymmetricMASt3R.from_pretrained(track.MODEL,revision=track.MODEL_REVISION).to("cpu").eval()
    retrieval=load_retriever(model,str(a.retrieval),"cpu")
    frames=track.Keyframes()
    graph=FactorGraph(model,frames,device="cpu")
    tracker=FrameTracker(model,frames,"cpu")
    records=[]
    last=cpu_ops.Sim3.Identity(1)
    lost=False
    begin=time.monotonic()
    a.out.mkdir(exist_ok=True,parents=True)
    for t,rgb in track.video_frames(a.video,5):
        if t<a.start-1.e-6:
            continue
        if t>a.end+1.e-6:
            break
        f=create_frame(len(records),rgb.astype(np.float32)/255,last,device="cpu")
        event="tracked"
        if not frames:
            f.update_pointmap(*mast3r_inference_mono(model,f))
            append_keyframe(graph,retrieval,f,cfg)
            event="initialized"
        elif lost:
            f.update_pointmap(*mast3r_inference_mono(model,f))
            lost=not recover(graph,retrieval,f,cfg)
            event="lost" if lost else "relocalized"
            if not lost:
                tracker.reset_idx_f2k()
        else:
            new,_,lost=tracker.track(f)
            if lost:
                event="lost"
            elif new:
                append_keyframe(graph,retrieval,f,cfg)
                event="keyframe"
        if lost:
            records.append((t,None,None,event))
        else:
            last=f.T_WC
            k=len(frames)-1
            relative=(frames[k].T_WC.inv()*last).matrix.clone()
            records.append((t,k,relative,event))
        # A 0.6-second gap exceeds the benchmark's permitted interpolation bracket.
        # A strict-continuity trial ends once two retrieval attempts after loss fail.
        if a.continuity_trial and len(records)>=3 and all(r[1] is None for r in records[-3:]):
            print(f"Continuity trial ended after failed reacquisition at {t:.2f}",flush=True)
            break
        if len(records)%25==0:
            print(f"{t:.2f}: {len(frames)} keyframes, {event}",flush=True)
            save(a.out,frames,records,time.monotonic()-begin)
    stats=save(a.out,frames,records,time.monotonic()-begin)
    stats["edges"]=len(graph.ii)
    stats["continuity_trial"]=a.continuity_trial
    (a.out/"summary.json").write_text(json.dumps(stats,indent=2))
    print(json.dumps(stats))


if __name__=="__main__":
    p=argparse.ArgumentParser()
    for key in ("slam-dir","retrieval","video","out"):
        p.add_argument("--"+key,type=Path,required=True)
    p.add_argument("--start",type=float,required=True)
    p.add_argument("--end",type=float,required=True)
    p.add_argument("--continuity-trial",action="store_true")
    run(p.parse_args())
