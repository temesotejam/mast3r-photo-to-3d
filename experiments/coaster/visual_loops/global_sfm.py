"""Recover cameras and static landmarks only from frames of one video."""
import argparse
import csv
import json
from pathlib import Path
import sqlite3
import cv2
import numpy as np
import pycolmap as pcm

def frames(video,folder,dense=False,rate=5.):
    folder.mkdir(parents=True,exist_ok=True)
    cap=cv2.VideoCapture(str(video))
    fps=cap.get(cv2.CAP_PROP_FPS)
    width=int(cap.get(cv2.CAP_PROP_FRAME_WIDTH));height=int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    if not cap.isOpened() or fps<=0 or not np.isfinite(fps):raise ValueError("Unreadable video or frame rate")
    if dense and (abs(fps-30)>.001 or (width,height)!=(640,360)):raise ValueError("The Steel Dragon preset expects the original 640x360, 30 fps video")
    if rate<=0:raise ValueError("Keyframe rate must be positive")
    names=[]
    for idx in range(int(cap.get(cv2.CAP_PROP_FRAME_COUNT))):
        if not cap.grab():break
        if dense:
            if idx%(2 if 90*30<=idx<=196*30 else 6):continue
        elif idx and int(idx*min(rate,fps)/fps)==int((idx-1)*min(rate,fps)/fps):continue
        ok,im=cap.retrieve()
        if not ok:raise ValueError(idx)
        name=f"{idx:08d}.png"
        if not cv2.imwrite(str(folder/name),im,[cv2.IMWRITE_PNG_COMPRESSION,1]):raise IOError(name)
        names.append(name)
    cap.release()
    if len(names)<5:raise ValueError("At least five keyframes are needed")
    return names,fps,width,height

def pair_list(db,names,dst,fps):
    con=sqlite3.connect(db)
    blocks=[]
    for name in names:
        rows,cols,blob=con.execute("select d.rows,d.cols,d.data from images i join descriptors d using(image_id) where i.name=?",(name,)).fetchone()
        blocks.append(np.frombuffer(blob or b"",np.uint8).reshape(rows,cols))
    con.close()
    # An image-specific vocabulary built solely from this ride.
    sampled=[d[::20] for d in blocks[::3] if len(d)]
    if not sampled:raise ValueError("No usable visual features")
    pool=np.concatenate(sampled)
    rng=np.random.default_rng(712)
    def root(d):
        x=d.astype(np.float32)
        return np.sqrt(x/np.maximum(x.sum(1,keepdims=True),1))
    ticks=np.array([int(Path(n).stem) for n in names])
    ids=np.unique(np.minimum(len(ticks)-1,np.searchsorted(ticks,np.arange(0,ticks[-1]+.01,.4*fps))))
    score=np.zeros((len(ids),len(ids)),np.float32)
    for h in range(2):
        words=root(pool[rng.choice(len(pool),min(4096,len(pool)),replace=False)])
        index=cv2.flann_Index(words,dict(algorithm=1,trees=4))
        hist=np.zeros((len(ids),len(words)),np.float32)
        for k,i in enumerate(ids):
            if not len(blocks[i]):continue
            ix,_=index.knnSearch(root(blocks[i]),1,params=dict(checks=18))
            hist[k]=np.bincount(ix[:,0],minlength=len(words))
        hist=np.sqrt(hist)*np.log(1+(len(ids)+1)/(np.count_nonzero(hist,axis=0)+1))
        hist/=np.maximum(np.linalg.norm(hist,axis=1,keepdims=True),1.e-9)
        score+=hist@hist.T
    proposals=set()
    for n,i in enumerate(ids):
        sim=score[n].copy()
        sim[np.abs(ticks[ids]-ticks[i])<8*fps]=-np.inf
        for _ in range(10):
            j=np.argmax(sim)
            if not np.isfinite(sim[j]):break
            proposals.add(tuple(sorted((int(i),int(ids[j])))))
            sim[np.abs(ticks[ids]-ticks[ids[j]])<2*fps]=-np.inf
    local={(i,i+j) for i in range(len(names)) for j in (1,2,3,5,8,13) if i+j<len(names)}
    pairs=sorted(proposals|local)
    dst.write_text("".join(f"{names[i]} {names[j]}\n" for i,j in pairs))
    return len(local),len(proposals)

def export(models,out,fps):
    report=[]
    for mid,scene in models.items():
        camrows=[]
        for image in sorted(scene.images.values(),key=lambda x:x.name):
            pose=image.cam_from_world()
            if pose is None:continue
            time_s=int(Path(image.name).stem)/fps
            camrows.append((time_s,*image.projection_center(),*pose.rotation.matrix().ravel(),image.num_points3D))
        with (out/f"model-{mid}-poses.csv").open("w",newline="") as stream:
            w=csv.writer(stream);w.writerow(["t","cx","cy","cz",*[f"r{i}{j}" for i in range(3) for j in range(3)],"points"]);w.writerows(camrows)
        pts=[];loops={}
        for pt in scene.points3D.values():
            times=sorted(int(Path(scene.images[x.image_id].name).stem) for x in pt.track.elements)
            if len(times)<4 or pt.error>2:continue
            pts.append([*pt.xyz,float(pt.error),len(times),times[0]/fps,times[-1]/fps])
            # Count tracks spanning discontinuous visits, rather than continuous visibility.
            for u,v in zip(times,times[1:]):
                if v-u>=8*fps:
                    cell=int(u/(5*fps)),int(v/(5*fps));loops[cell]=loops.get(cell,0)+1
        arr=np.array(pts,dtype=np.float32).reshape(-1,7)
        np.savez_compressed(out/f"model-{mid}-points.npz",points=arr)
        with (out/f"model-{mid}-reobservations.csv").open("w",newline="") as stream:
            w=csv.writer(stream);w.writerow(["earlier_bin_start_s","later_bin_start_s","shared_tracks"])
            w.writerows((5*i,5*j,n) for (i,j),n in sorted(loops.items()))
        report.append(dict(model=mid,registered=len(camrows),landmarks=len(arr),calibration=[cam.params.tolist() for cam in scene.cameras.values()]))
    return report

def main():
    parser=argparse.ArgumentParser();parser.add_argument("video",type=Path);parser.add_argument("workspace",type=Path);parser.add_argument("output",type=Path)
    parser.add_argument("--dense",action="store_true")
    parser.add_argument("--rate",type=float,default=5.)
    parser.add_argument("--focal",type=float,help="Initial focal length in video pixels")
    a=parser.parse_args()
    a.workspace.mkdir(exist_ok=True,parents=True);a.output.mkdir(exist_ok=True,parents=True)
    image_dir=a.workspace/"images";db=a.workspace/"features.db";pairs=a.workspace/"pairs.txt"
    if db.exists() or image_dir.exists():raise ValueError("Use a fresh workspace for each source video")
    cv2.setNumThreads(2);cv2.setRNGSeed(712)
    names,fps,width,height=frames(a.video,image_dir,a.dense,a.rate)
    reader=pcm.ImageReaderOptions()
    f=a.focal if a.focal else (385 if a.dense else .80*max(width,height))
    reader.camera_model="SIMPLE_RADIAL";reader.camera_params=f"{f},{(width-1)/2},{(height-1)/2},0"
    if a.dense:
        mask=np.ones((height,width),np.uint8)*255
        cv2.fillPoly(mask,[np.int32([[19,360],[96,288],[205,234],[294,205],[384,227],[506,274],[634,360]])],0)
        mask_path=a.workspace/"mask.png";cv2.imwrite(str(mask_path),mask)
        reader.camera_mask_path=str(mask_path)
    opt=pcm.FeatureExtractionOptions()
    opt.num_threads=4;opt.sift.max_num_features=2000;opt.sift.first_octave=0
    pcm.extract_features(db,image_dir,image_names=names,camera_mode=pcm.CameraMode.SINGLE,reader_options=reader,extraction_options=opt,device=pcm.Device.cpu)
    nseq,nloop=pair_list(db,names,pairs,fps)
    print("Matching",nseq,"local and",nloop,"visually retrieved pairs",flush=True)
    pairing=pcm.ImportedPairingOptions();pairing.match_list_path=str(pairs)
    matching=pcm.FeatureMatchingOptions();matching.num_threads=4
    verify=pcm.TwoViewGeometryOptions();verify.min_num_inliers=18
    pcm.match_image_pairs(db,matching_options=matching,pairing_options=pairing,verification_options=verify,device=pcm.Device.cpu)
    destination=a.workspace/"model";destination.mkdir(exist_ok=True)
    cfg=pcm.GlobalPipelineOptions()
    if hasattr(cfg,"num_threads"): cfg.num_threads=4
    models=pcm.global_mapping(db,image_dir,destination,options=cfg)
    report=export(models,a.output,fps)
    (a.output/"summary.json").write_text(json.dumps(dict(keyframes=len(names),source_fps=fps,sequential=nseq,retrieval=nloop,models=report),indent=2))
    print(report,flush=True)
    if not report:raise RuntimeError("No global model registered")

if __name__=="__main__":
    main()
