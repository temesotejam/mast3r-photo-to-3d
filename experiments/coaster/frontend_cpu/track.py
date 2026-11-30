"""Run the MASt3R-SLAM sequential frontend on CPU with public stills or a local video."""

import argparse
import csv
import importlib.util
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch
from PIL import Image
import cpu_ops

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT))
from reconstruct import MODEL, MODEL_REVISION


def load_frontend(slam_dir):
    sys.path.insert(0, str(ROOT / "vendor" / "mast3r"))
    sys.path.insert(0, str(slam_dir))
    # The frontend needs only these three operations from the native extensions.
    sys.modules["mast3r_slam_backends"] = cpu_ops
    sys.modules["lietorch"] = cpu_ops
    from mast3r_slam.config import config, load_config
    load_config(str(slam_dir / "config/base.yaml"))
    # Retrieval is exclusively a backend dependency. Defer its optional ASMK import.
    # Only the import statement is moved; the tracking and point-map code is upstream.
    name = "mast3r_slam.mast3r_utils"
    spec = importlib.util.find_spec(name)
    code = Path(spec.origin).read_text()
    dependency = "from mast3r_slam.retrieval_database import RetrievalDatabase"
    anchor = "    retriever = RetrievalDatabase("
    if code.count(dependency) != 1 or code.count(anchor) != 1:
        raise ValueError("Unexpected upstream retrieval API")
    code = code.replace(dependency, "").replace(anchor, "    " + dependency + "\n" + anchor)
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    exec(compile(code, spec.origin, "exec"), module.__dict__)
    return config


def video_frames(path, rate):
    import cv2
    cap = cv2.VideoCapture(str(path))
    if not cap.isOpened():
        raise ValueError(f"Cannot open {path}")
    next_time = 0.0
    previous = -1.0
    try:
        while True:
            ok, image = cap.read()
            if not ok:
                break
            timestamp = cap.get(cv2.CAP_PROP_POS_MSEC) / 1000
            if not np.isfinite(timestamp) or timestamp <= previous:
                raise ValueError("Decoder did not supply increasing presentation times")
            previous = timestamp
            if timestamp + 1e-8 >= next_time:
                yield timestamp, cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
                next_time = (int((timestamp + 1e-8) * rate) + 1) / rate
    finally:
        cap.release()


def photo_frames(folder):
    paths = sorted(p for p in folder.iterdir() if p.suffix.lower() in {".jpg", ".jpeg", ".png"})
    for i, path in enumerate(paths):
        with Image.open(path) as image:
            yield i, np.asarray(image.convert("RGB"))


class Keyframes(list):
    def last_keyframe(self):
        return self[-1]


def run(args):
    config = load_frontend(args.slam_dir)
    config["dataset"]["img_downsample"] = args.downsample
    from mast3r.model import AsymmetricMASt3R
    from mast3r_slam.frame import create_frame
    from mast3r_slam.mast3r_utils import mast3r_inference_mono
    from mast3r_slam.tracker import FrameTracker

    model = AsymmetricMASt3R.from_pretrained(MODEL, revision=MODEL_REVISION).to("cpu").eval()
    frames = video_frames(args.video, args.fps) if args.video else photo_frames(args.photos)
    if args.video:
        frames = ((t, rgb) for t, rgb in frames if t >= args.start - 1e-6 and (args.end is None or t <= args.end + 1e-6))
    keyframes = Keyframes()
    tracker = FrameTracker(model, keyframes, "cpu")
    pose = cpu_ops.Sim3.Identity(1)
    time_field = "timestamp_s" if args.video else "image_index"
    args.output.mkdir(parents=True, exist_ok=True)
    count = 0
    lost = None
    begin = time.monotonic()
    previous_time = None
    with (args.output / "poses.csv").open("w", newline="") as output, (args.output / "evidence.csv").open("w", newline="") as evidence:
        writer = csv.writer(output)
        writer.writerow([time_field, "tx", "ty", "tz"])
        intervals = csv.writer(evidence)
        intervals.writerow(["start_s", "end_s", "status", "detail"])
        with torch.inference_mode():
            for i, (timestamp, rgb) in enumerate(frames):
                frame = create_frame(i, rgb.astype(np.float32) / 255.0, pose, device="cpu")
                if i == 0:
                    frame.update_pointmap(*mast3r_inference_mono(model, frame))
                    keyframes.append(frame)
                else:
                    new_keyframe, _, lost_tracking = tracker.track(frame)
                    if lost_tracking or not torch.isfinite(frame.T_WC.matrix).all():
                        lost = timestamp
                        break
                    if new_keyframe:
                        keyframes.append(frame)
                    if args.video:
                        intervals.writerow([previous_time, timestamp, "observed", "frontend_tracked_both_endpoints"])
                pose = frame.T_WC
                writer.writerow([timestamp, *pose.matrix[:3, 3].tolist()])
                previous_time = timestamp
                count += 1
                if count % 50 == 0:
                    print(f"Tracked {count} poses through {timestamp:.2f}", flush=True)
                    output.flush()
                    evidence.flush()
                if args.limit is not None and count >= args.limit:
                    break
    stats = dict(method="MASt3R-SLAM CPU frontend", axis=time_field, poses=count,
                 keyframes=len(keyframes), first_lost=lost, elapsed_s=time.monotonic()-begin,
                 downsample=args.downsample, global_optimization=False, relocalization=False)
    (args.output / "summary.json").write_text(json.dumps(stats, indent=2))
    print(json.dumps(stats), flush=True)
    if count == 0 or (not args.video and count < 2):
        raise ValueError("Insufficient input poses")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--photos", type=Path)
    source.add_argument("--video", type=Path)
    parser.add_argument("--start", type=float, default=0.0)
    parser.add_argument("--end", type=float)
    parser.add_argument("--fps", type=float, default=5)
    parser.add_argument("--limit", type=int)
    parser.add_argument("--downsample", type=int, default=2)
    parser.add_argument("--slam-dir", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if not np.isfinite(args.fps) or args.fps <= 0 or args.downsample < 1 or (args.limit is not None and args.limit < 1):
        parser.error("fps, downsample and frame limit must be positive")
    run(args)
