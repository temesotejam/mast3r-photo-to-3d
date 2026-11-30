"""Compare monocular trajectories against the fixed Steel Dragon 2000 references.

Poses must be camera centers in one initial-camera coordinate frame (right, down,
forward). Timestamps are seconds from the beginning of the same source video.
This file requires only the Python standard library.
"""

import argparse
from bisect import bisect_left
import cmath
import csv
import json
import math
from pathlib import Path
import statistics


ROOT = Path(__file__).resolve().parent
FAST_START = 92.0
FAST_END = 189.25
STATUSES = ("observed", "weak", "inferred", "unknown")
MAX_INTERPOLATION_S = 0.4
EPS = 1e-7


def read_rows(path, fields):
    with Path(path).open(encoding="utf-8-sig", newline="") as stream:
        reader = csv.DictReader(stream)
        missing = set(fields) - set(reader.fieldnames or ())
        if missing:
            raise ValueError(f"{path}: missing columns {sorted(missing)}")
        return list(reader)


def write_rows(path, rows):
    with path.open("w", encoding="utf-8-sig", newline="") as stream:
        if rows:
            writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)


def finite(row, key):
    value = float(row[key])
    if not math.isfinite(value):
        raise ValueError(f"invalid {key}={row[key]}")
    return value


def sample(t, xz, timestamp):
    """Interpolate only inside a continuous, short bracket. Never extrapolate."""
    at = bisect_left(t, timestamp)
    if at < len(t) and abs(t[at] - timestamp) <= EPS:
        return xz[at]
    if at and abs(t[at-1] - timestamp) <= EPS:
        return xz[at-1]
    if at == 0 or at == len(t) or t[at] - t[at-1] > MAX_INTERPOLATION_S + EPS:
        return None
    w = (timestamp - t[at-1]) / (t[at] - t[at-1])
    return xz[at-1] * (1-w) + xz[at] * w


def read_poses(path):
    rows = read_rows(path, ("timestamp_s", "tx", "ty", "tz"))
    t = [finite(row, "timestamp_s") for row in rows]
    xz = [complex(finite(row, "tx"), finite(row, "tz")) for row in rows]
    for row in rows:
        finite(row, "ty")
    if any(b <= a for a, b in zip(t, t[1:])):
        raise ValueError(f"{path}: timestamps must strictly increase")
    return t, xz


def read_intervals(path):
    if str(path) == "-":
        return []
    rows = read_rows(path, ("start_s", "end_s", "status"))
    intervals = []
    for row in rows:
        start, end = finite(row, "start_s"), finite(row, "end_s")
        status = row["status"].strip().lower()
        if status not in STATUSES or end <= start:
            raise ValueError(f"{path}: invalid evidence interval {start}..{end} {status}")
        intervals.append((start, end, status, row.get("detail", status)))
    intervals.sort()
    if any(e0 > s1 + EPS for (_, e0, _, _), (s1, _, _, _) in zip(intervals, intervals[1:])):
        raise ValueError(f"{path}: overlapping evidence intervals")
    return intervals


def coverage(intervals, t):
    duration = FAST_END - FAST_START
    sums = {key: 0.0 for key in STATUSES}
    detail = {}
    for start, end, status, why in intervals:
        if status != "unknown" and (not t or start < t[0]-EPS or end > t[-1]+EPS):
            raise ValueError("non-unknown evidence lies outside the pose time range")
        overlap = min(end, FAST_END) - max(start, FAST_START)
        if overlap > 0:
            sums[status] += overlap
            detail[why] = detail.get(why, 0.0) + overlap
    missing = max(0.0, duration - sum(sums.values()))
    sums["unknown"] += missing
    if missing > EPS:
        detail["no_evidence_recorded"] = missing
    known = duration - sums["unknown"]
    return {
        "window_s": [FAST_START, FAST_END],
        "duration_s": duration,
        "seconds": {k: round(v, 6) for k, v in sums.items()},
        "observed_pct_of_window": round(100*sums["observed"]/duration, 4) if known > EPS else None,
        "observed_plus_weak_pct_of_window": round(100*(sums["observed"]+sums["weak"])/duration, 4) if known > EPS else None,
        "source_seconds": {k: round(v, 6) for k, v in detail.items()},
    }


def score_landmarks(name, t, xz, anchors):
    times = [finite(a, "time_s") for a in anchors]
    ref = [complex(finite(a, "map_east_m"), finite(a, "map_north_m")) for a in anchors]
    samples = [sample(t, xz, ts) for ts in times]
    fit = [i for i, a in enumerate(anchors) if a["split"] == "calibration"]
    if [times[i] for i in fit] != [0.0, 18.5, 92.0] or len(anchors)-len(fit) != 8:
        raise ValueError("expected three fixed calibration and eight held-out landmarks")
    origin = fit[0]
    reason = "calibration_pose_unavailable"
    coeff = None
    if all(samples[i] is not None for i in fit):
        local = [samples[i] - samples[origin] for i in fit]
        dest = [ref[i] - ref[origin] for i in fit]
        denom = sum(abs(p)**2 for p in local)
        if denom > 1e-14:
            candidate = sum(p.conjugate()*q for p, q in zip(local, dest)) / denom
            if abs(candidate) > 1e-14:
                coeff = candidate
                reason = "ok"
        if coeff is None:
            reason = "degenerate_horizontal_calibration"
    result = []
    errors = []
    calibration_errors = []
    for a, ts, prediction, truth in zip(anchors, times, samples, ref):
        mapped = None
        if coeff is not None and prediction is not None:
            mapped = coeff * (prediction - samples[origin]) + ref[origin]
        error = None if mapped is None else abs(mapped-truth)
        state = reason if coeff is None else ("pose_unavailable" if mapped is None else "ok")
        result.append(dict(method=name, time_s=ts, scene=a["scene"], split=a["split"],
                           map_east_m=truth.real, map_north_m=truth.imag,
                           estimated_east_m=mapped.real if mapped is not None else None,
                           estimated_north_m=mapped.imag if mapped is not None else None,
                           horizontal_error_m=error, status=state))
        if error is not None:
            (calibration_errors if a["split"]=="calibration" else errors).append(error)
    metrics = dict(
        calibration=reason, fitted_scale_m=abs(coeff) if coeff is not None else None,
        yaw_deg=math.degrees(cmath.phase(coeff)) if coeff is not None else None,
        calibration_rmse_m=math.sqrt(statistics.mean(e*e for e in calibration_errors)) if calibration_errors else None,
        held_out_available=len(errors), held_out_total=8,
        # With missing controls the remaining points are not a comparable sample.
        held_out_median_m=statistics.median(errors) if len(errors)==8 else None,
        held_out_rmse_m=math.sqrt(statistics.mean(e*e for e in errors)) if len(errors)==8 else None,
        held_out_max_m=max(errors) if len(errors)==8 else None,
    )
    return metrics, result


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--method", nargs=3, metavar=("LABEL","POSES","EVIDENCE"), action="append", default=[])
    p.add_argument("--unavailable", metavar="LABEL", action="append", default=[])
    p.add_argument("--anchors", type=Path, default=ROOT/"score-anchors.csv")
    p.add_argument("--out", type=Path, default=ROOT/"results")
    args = p.parse_args()
    names = [m[0] for m in args.method] + args.unavailable
    if not names or len(set(names)) != len(names):
        p.error("supply unique names with --method or --unavailable")
    anchors = read_rows(args.anchors, ("time_s", "scene", "split", "map_east_m", "map_north_m"))
    report = {}
    landmarks = []
    for name, poses, evidence in args.method:
        t, xz = read_poses(poses)
        scored, details = score_landmarks(name, t, xz, anchors)
        report[name] = dict(status="output" if t else "empty_output", pose_samples=len(t),
                            first_s=t[0] if t else None, last_s=t[-1] if t else None,
                            high_speed=coverage(read_intervals(evidence), t), map=scored)
        landmarks.extend(details)
    for name in args.unavailable:
        report[name] = {"status":"not_run", "pose_samples":None, "high_speed":None, "map":None}
        _, details = score_landmarks(name, [], [], anchors)
        for row in details:
            row["status"] = "not_run"
        landmarks.extend(details)
    args.out.mkdir(parents=True, exist_ok=True)
    (args.out/"summary.json").write_text(json.dumps(report, ensure_ascii=False, indent=2, allow_nan=False), encoding="utf-8")
    write_rows(args.out/"landmarks.csv", landmarks)
    print("Wrote", args.out/"summary.json", "and", args.out/"landmarks.csv")


if __name__ == "__main__":
    main()
