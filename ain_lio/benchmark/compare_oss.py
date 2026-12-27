"""Compare Newer College pose streams on the same LiDAR timestamps."""

import argparse
from decimal import Decimal
import json
from pathlib import Path
import re

from geometry_msgs.msg import PoseStamped
from nav_msgs.msg import Odometry
import numpy as np
from rclpy.serialization import deserialize_message
from scipy.spatial.transform import Rotation, Slerp

from compare_replays import (
    inputs, poses_in_lidar_frame, read_bag, rotation, stamp, trajectory_metrics, truth_at, xyz,
)


# Newer College uses a 10 Hz LiDAR. Allow jitter, but exclude missing scan intervals.
MAX_INTERVAL_NS = 150_000_000
INITIALIZATION_NS = 4_000_000_000


def seconds_to_ns(value):
    return int(Decimal(value) * 10**9)


def associations(kind, text):
    if kind == "fast":
        # FAST-LIO reports the pose at scan end, with the input stamp logged in seconds.
        return [(int(end), seconds_to_ns(start), int(end)) for start, end in
                re.findall(r"fastlio_scan ([\d.]+) (\d+)", text)]
    if kind == "dlio":
        # The recorder uses the input stamp, but the pose refers to the median point time.
        return [(int(start), int(start), seconds_to_ns(median)) for start, median in
                re.findall(r"dlio_scan (\d+) median_stamp=([\d.]+)", text)]
    return [(int(t), int(t), int(t)) for t in re.findall(r"\bscan_published (\d+) ", text)]


def read_run(kind, directory, headers, extrinsic):
    run = json.loads((directory / "run.json").read_text())
    if (not run["lio_alive_after_drain"] or run.get("player_timed_out") or
            any(run.get(k) != 0 for k in ("player", "lio", "recorder"))):
        raise ValueError(f"{directory}: replay failed")
    origin = "lidar" if kind == "dlio" else "base"
    if run.get("pose_origin") != origin:
        raise ValueError(f"{directory}: expected {origin} pose origin for {kind}")
    pairs = associations(kind, (directory / "lio.log").read_text())
    if len(pairs) < 2:
        raise ValueError(f"{directory}: missing scan timing log")
    recorded, raw, ts = np.asarray(pairs, dtype=np.int64).T
    right = np.searchsorted(headers, raw).clip(1, len(headers) - 1)
    ids = np.where(abs(headers[right] - raw) < abs(headers[right - 1] - raw), right, right - 1)
    if np.any(abs(headers[ids] - raw) > (1000 if kind == "fast" else 0)):
        raise ValueError(f"{directory}: source stamp not found")
    if np.any((ts < headers[ids]) | (ts - headers[ids] > MAX_INTERVAL_NS)):
        raise ValueError(f"{directory}: estimate outside the scan")
    if not (np.all(np.diff(ts) > 0) and np.all(np.diff(ids) > 0)):
        raise ValueError(f"{directory}: nonmonotonic scan times")
    topic, msg = ("/Odometry", Odometry) if kind == "fast" else ("/pose_stamped", PoseStamped)
    poses, stamps = [], []
    for _, data, _ in read_bag(directory / "outputs", [topic]):
        stamps.append(stamp(data))
        pose = deserialize_message(data, msg).pose
        if kind == "fast":
            pose = pose.pose
        poses.append([*xyz(pose.position), *rotation(pose.orientation).as_quat()])
    if not np.array_equal(stamps, recorded):
        raise ValueError(f"{directory}: recorded pose sequence differs from log")
    p = np.asarray(poses)
    if origin == "base":
        p = poses_in_lidar_frame(p, extrinsic)
    missing = np.setdiff1d(headers[ids[0]:], headers[ids])
    return ts, p, dict(outputs=len(ts), first=int(ids[0]), missing_ns=missing.tolist(),
                       late_start=bool(headers[ids[0]] > headers[0] + INITIALIZATION_NS))


def interpolate(ts, poses, t):
    right = np.searchsorted(ts, t).clip(1, len(ts) - 1)
    # A 10 Hz scan must not be interpolated across a missing input.
    valid = (t >= ts[0]) & (t <= ts[-1]) & (
        (ts[right] == t) | (ts[right - 1] == t) | (ts[right] - ts[right - 1] <= MAX_INTERVAL_NS))
    x = (ts - ts[0]) * 1e-9
    y = (t.clip(ts[0], ts[-1]) - ts[0]) * 1e-9
    return valid, np.column_stack([
        *(np.interp(y, x, c) for c in poses[:, :3].T),
        Slerp(x, Rotation.from_quat(poses[:, 3:]))(y).as_quat(),
    ])


def compare(headers, extrinsic, truth, runs):
    if len(headers) < 2 or not np.all(np.diff(headers) > 0) or not truth or extrinsic is None:
        raise ValueError("Expected Newer College scans with calibration and ground truth")
    expected = headers[headers >= headers[0] + INITIALIZATION_NS]
    t = np.intersect1d(expected, list(truth))
    missing_gt = np.setdiff1d(expected, t)
    common = np.ones(len(t), dtype=bool)
    stats, poses = {}, {}
    for kind, directory in runs.items():
        ts, p, stats[kind] = read_run(kind, directory, headers, extrinsic)
        ok, poses[kind] = interpolate(ts, p, t)
        common &= ok
    if common.sum() < 3:
        raise ValueError("No common trajectory")
    gt = np.asarray([truth[ns] for ns in t[common]])
    for kind, p in poses.items():
        stats[kind]["metrics"] = trajectory_metrics(t[common], p[common], gt)
    incomplete = any(v["missing_ns"] or v["late_start"] for v in stats.values())
    return dict(provisional=incomplete or int(common.sum()) != len(expected),
                expected_samples=len(expected), missing_gt_ns=missing_gt.tolist(),
                common_samples=int(common.sum()), runs=stats)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("dataset", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    for kind in ("ain", "fast", "dlio"):
        parser.add_argument("--" + kind, type=Path, required=True)
    args = parser.parse_args()
    headers, extrinsic, transform = inputs(args.dataset)
    truth = truth_at(args.dataset, zip(headers, headers), transform)
    report = compare(np.asarray(headers), extrinsic, truth,
                     dict(ain=args.ain, fast=args.fast, dlio=args.dlio))
    args.output.write_text(json.dumps(report, indent=2) + "\n")


if __name__ == "__main__":
    main()
