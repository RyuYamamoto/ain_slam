import argparse
import json
from pathlib import Path

import numpy as np
from scipy.spatial.transform import Rotation

from compare_replays import (
    SEQUENCES, collect, corridor_errors, imu_stamps, inputs, poses_in_lidar_frame,
    recovery_intervals, trajectory_metrics, truth_at,
)


def transfer_heading(local, reference):
    if local.keys() != reference.keys() or len(local) < 2:
        raise ValueError("heading transfer requires identical timestamps and at least two poses")
    stamps = np.array(sorted(local), dtype=np.int64)
    poses = np.array([local[t] for t in stamps])
    attitude = Rotation.from_quat(poses[:, 3:])
    other = Rotation.from_quat([reference[t][3:] for t in stamps])
    # Project relative rotations onto world yaw without using the sensor's forward axis.
    z, w = (other * attitude.inv()).as_quat()[:, 2:].T
    if np.any(np.hypot(z, w) < 1e-12):
        raise ValueError("heading is undefined for opposite gravity directions")
    correction = Rotation.from_euler("z", 2 * np.arctan2(z, w))
    # A body displacement from i to i+1 is expressed in the starting pose.
    steps = correction[:-1].apply(np.diff(poses[:, :3], axis=0))
    position = np.vstack([poses[0, :3], poses[0, :3] + np.cumsum(steps, axis=0)])
    return stamps, np.c_[position, (correction * attitude).as_quat()]


def motion_diagnostics(headers, stamps, local, reference):
    def body_steps(poses):
        return Rotation.from_quat(poses[:-1, 3:]).inv().apply(np.diff(poses[:, :3], axis=0))

    valid = [t for t in headers if t >= stamps[0]]
    observed = set(stamps.tolist())
    consecutive = np.diff(np.searchsorted(headers, stamps)) == 1
    delta = (body_steps(local) - body_steps(reference))[consecutive]
    return {
        "missing_after_first_pose": len(valid) - len(observed),
        "gaps": recovery_intervals(valid, observed),
        "max_pose_interval_ns": int(np.diff(stamps).max()),
        "consecutive_pairs": len(delta),
        "body_step_difference_rmse_m": (
            float(np.sqrt(np.mean(np.sum(delta**2, axis=1)))) if len(delta) else None),
    }


def read_run(path, sequence, headers, imu):
    run, poses, _, _ = collect(path, headers, None, imu)
    if (run["package"] != "ain_lio" or run["sequence"] != sequence or
            run.get("pose_origin", "base") != "base" or run["duration"] is not None or
            not run["complete_replay"] or not run["imu_stamps_match"] or
            run["duplicate_recorded_stamps"] or run["output_not_input"]):
        raise ValueError(f"expected a complete, timestamp-verified ain_lio replay: {path}")
    return poses


def main():
    parser = argparse.ArgumentParser(
        description="Offline heading transfer between two gravity-aligned LIO replays")
    parser.add_argument("sequence", choices=["01", "06", "subt"])
    parser.add_argument("local", type=Path)
    parser.add_argument("reference", type=Path)
    parser.add_argument("--bags", type=Path, required=True)
    parser.add_argument("--corridor-truth", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if (args.sequence == "subt") != bool(args.corridor_truth):
        parser.error("provide --corridor-truth for subt only")
    dataset = args.bags / SEQUENCES[args.sequence][0]
    headers, extrinsic, transform = inputs(dataset)
    imu = imu_stamps(dataset, args.sequence)
    local = read_run(args.local, args.sequence, headers, imu)
    reference = read_run(args.reference, args.sequence, headers, imu)
    stamps, transferred = transfer_heading(local, reference)
    trajectories = {
        "local": np.array([local[t] for t in stamps]),
        "reference": np.array([reference[t] for t in stamps]),
        "offline_heading_transfer": transferred,
    }
    report = {"sequence": args.sequence, "local_run": str(args.local),
              "reference_run": str(args.reference), "poses": len(stamps)}
    report["motion"] = motion_diagnostics(
        headers, stamps, trajectories["local"], trajectories["reference"])
    selected = stamps[stamps >= headers[0] + 4 * 10**9]
    if args.corridor_truth:
        for key, poses in trajectories.items():
            report[key], _, _ = corridor_errors(
                selected, dict(zip(stamps, poses)), args.corridor_truth)
    else:
        truth = truth_at(dataset, ((t, t) for t in selected), transform)
        if len(truth) < 3:
            raise ValueError("insufficient overlap with ground truth")
        times = np.array(sorted(truth), dtype=np.int64)
        indices = np.searchsorted(stamps, times)
        gt = np.array([truth[t] for t in times])
        for key, poses in trajectories.items():
            report[key] = trajectory_metrics(times, poses_in_lidar_frame(poses[indices], extrinsic), gt)
    args.output.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    main()
