import argparse
import json
from pathlib import Path
import re

import numpy as np
from scipy.spatial.transform import Rotation

from compare_replays import SEQUENCES, collect, imu_stamps, inputs, truth_at


def errors(poses, truth, ns, initial):
    estimates = np.array([poses[t] for t in ns])
    rotations = Rotation.from_quat(estimates[:, 3:])
    reference = Rotation.from_quat(truth[:, 3:])
    alignment = (reference[initial] * rotations[initial].inv()).mean()
    displacement = truth[:, :3] - alignment.apply(estimates[:, :3])
    translation = np.linalg.norm(displacement - displacement[initial].mean(axis=0), axis=1)
    rotation = np.rad2deg((reference.inv() * alignment * rotations).magnitude())
    return np.stack((translation, rotation))


def first_separation(a, b, ns, eligible):
    gap = np.median(a, axis=0) - np.median(b, axis=0)
    width = np.maximum(np.ptp(a, axis=0), np.ptp(b, axis=0))
    disjoint = (a.min(axis=0) > b.max(axis=0)) | (b.min(axis=0) > a.max(axis=0))
    separate = disjoint & (np.abs(gap) > width) & eligible
    indexes = np.flatnonzero(separate)
    if not len(indexes):
        return None
    i = indexes[0]
    result = {"previous_ns": int(ns[i - 1]), "first_ns": int(ns[i]),
              "larger_error": "baseline" if gap[i] > 0 else "input_driven",
              "baseline": a[:, i].tolist(), "input_driven": b[:, i].tolist(),
              "repeat_range": float(width[i])}
    worse = np.flatnonzero(separate & (gap > 0))
    if len(worse):
        result["first_baseline_worse_ns"] = int(ns[worse[0]])
    return result


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--bags", type=Path, required=True)
    parser.add_argument("--baseline", type=Path, nargs="+", required=True)
    parser.add_argument("--input-driven", type=Path, nargs="+", required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if min(len(args.baseline), len(args.input_driven)) < 3:
        parser.error("each version requires at least three runs")
    dataset = args.bags / SEQUENCES["06"][0]
    headers, extrinsic, transform = inputs(dataset)
    imu = imu_stamps(dataset, "06")
    groups = []
    missing = {}
    for directories in (args.baseline, args.input_driven):
        group = []
        for directory in directories:
            run, poses, _, _ = collect(directory, headers, extrinsic, imu)
            if not run["complete_replay"] or run["duration"] is not None:
                raise ValueError(f"incomplete replay: {directory}")
            log = (directory / "lio.log").read_text()
            received = [int(sec) * 10**9 + int(ns)
                        for sec, ns in re.findall(r": accepted (\d+) (\d+)", log)]
            if received != headers or not run["imu_stamps_match"]:
                raise ValueError(f"sensor stamps differ from the bag: {directory}")
            group.append(poses)
            missing[str(directory)] = sorted(set(headers) - poses.keys())
        groups.append(group)
    common = set(headers).intersection(*(p.keys() for group in groups for p in group))
    gt = truth_at(dataset, ((t, t) for t in sorted(common)), transform)
    ns = np.array(sorted(gt), dtype=np.int64)
    truth = np.array([gt[t] for t in ns])
    if not len(ns):
        raise ValueError("no common poses with ground truth")
    initial = ns < ns[0] + 10**9
    if sum(initial) < 3 or all(initial):
        raise ValueError("insufficient ground truth for initial alignment")
    values = [np.array([errors(p, truth, ns, initial) for p in group]) for group in groups]
    first_pose = ns == ns[0]
    from_first = [np.array([errors(p, truth, ns, first_pose) for p in group]) for group in groups]
    report = {"alignment_ns": [int(ns[0]), int(ns[initial][-1])], "input_scans": len(headers),
              "input_imu": len(imu), "common_gt": len(ns), "missing_ns": missing,
              "first_pose_alignment": {}}
    import matplotlib.pyplot as plt
    figure, axes = plt.subplots(2, 2, figsize=(10, 5), constrained_layout=True)
    for k, metric in enumerate(("translation_m", "rotation_deg")):
        a, b = (v[:, k, :] for v in values)
        onset = first_separation(a, b, ns, ~initial)
        report[metric] = onset
        report["first_pose_alignment"][metric] = first_separation(
            from_first[0][:, k], from_first[1][:, k], ns, ~first_pose)
        seconds = (ns - ns[0]) * 1e-9
        center = (onset["first_ns"] - ns[0]) * 1e-9 if onset else seconds[0]
        for ax, selected in zip(axes[k], (np.ones(len(ns), dtype=bool), abs(seconds - center) <= .5)):
            for label, group in (("main", a), ("input-driven", b)):
                y = group[:, selected]
                ax.plot(seconds[selected], np.median(y, axis=0), label=label)
                ax.fill_between(seconds[selected], y.min(axis=0), y.max(axis=0), alpha=0.18)
            if onset:
                ax.axvline(center, color="black", linestyle=":")
        axes[k, 0].set_ylabel(metric)
    axes[0, 0].legend()
    axes[0, 0].set_title("Full sequence")
    axes[0, 1].set_title("First separation")
    figure.supxlabel("Time since first common pose [s]")
    figure.savefig(args.output.with_suffix(".png"), dpi=150)
    args.output.write_text(json.dumps(report, indent=2) + "\n")


if __name__ == "__main__":
    main()
