"""Build landmark tracks and cameras from a video in a fresh directory."""
import argparse
from pathlib import Path
import subprocess
import sys

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("video",type=Path)
    p.add_argument("output",type=Path)
    p.add_argument("--steel-dragon",action="store_true",help="Apply the train mask, observed ride phases, and bearing refinement for the 303-second POV.")
    p.add_argument("--rate",type=float,default=5.,help="Keyframes per second for general videos.")
    args=p.parse_args()
    root=args.output.resolve();video=args.video.resolve()
    if not video.is_file():p.error("Video file is missing")
    if root.exists() and any(root.iterdir()):p.error("Choose an empty output directory")
    root.mkdir(parents=True,exist_ok=True)
    script_dir=Path(__file__).resolve().parent
    scene=root/"geometry";motion=root/"motion"
    def run(name,*argv):
        subprocess.run([sys.executable,str(script_dir/name),*map(str,argv)],check=True)
    extra=["--dense"] if args.steel_dragon else ["--rate",args.rate]
    run("global_sfm.py",video,root/"scratch",scene,*extra)
    if not args.steel_dragon:return
    motion.mkdir()
    run("rail_motion.py",video,motion/"rail-flows.npy")
    run("video_odometry.py",video,motion/"vo-fresh.npz")
    run("depth_travel.py",video,motion)
    run("scene_vertical.py",video,motion)
    run("track_clearance.py",video,scene,motion/"track-clearance.csv")
    common=[scene,"--work",motion,"--depth",motion/"depth-travel.csv","--vertical",motion/"scene-vertical.csv","--clearance",motion/"track-clearance.csv"]
    run("fuse_video.py",*common,"--output","initial")
    run("horizon_yaw.py",video,motion/"initial.npz",motion/"scene-vertical.csv",motion/"rail-flows.npy",motion/"yaw-links.csv")
    run("fuse_video.py",*common,"--bearings",motion/"yaw-links.csv")
if __name__=="__main__":main()
