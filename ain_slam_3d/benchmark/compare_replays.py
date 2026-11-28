import argparse
import hashlib
import json
from pathlib import Path
import re
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from scipy.spatial import cKDTree
from scipy.spatial.transform import Rotation, Slerp
from sensor_msgs_py.point_cloud2 import read_points_numpy
import yaml

from ain_lio.msg import LioScan
from geometry_msgs.msg import PoseStamped
from nav_msgs.msg import Path as RosPath
from rclpy.serialization import deserialize_message
from sensor_msgs.msg import PointCloud2
from tf2_msgs.msg import TFMessage

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "ain_lio" / "benchmark"))
from compare_replays import (align, inputs, percentiles, poses_in_lidar_frame, read_bag,
                             rotation, stamp, trajectory_metrics, truth_at, xyz)


def time_ns(header):
    return header.stamp.sec * 10**9 + header.stamp.nanosec


def value(pose):
    return np.r_[xyz(pose.position), rotation(pose.orientation).as_quat()]


def cloud(message):
    return read_points_numpy(message, field_names=("x", "y", "z"), skip_nans=True).reshape(-1, 3)


def read_run(directory):
    run = json.loads((directory / "run.json").read_text())
    lio_log, slam_log = [
        (directory / name).read_text() if (directory / name).exists() else ""
        for name in ("lio.log", "slam.log")
    ]
    if (directory / "launch.log").exists():
        lio_log = slam_log = (directory / "launch.log").read_text()
    poses, transforms = {}, {}
    path, map_stamps = {}, []
    publication_times = {"/global_path": [], "/global_map": []}
    trajectory_stamp = None
    map_data = None
    scan_hash = hashlib.sha256()
    scan_stamps = []
    for topic, data, received in read_bag(directory / "outputs", [
        "/pose_stamped", "/tf", "/global_path", "/global_map", "/lio_scan",
    ]):
        if topic == "/pose_stamped":
            message = deserialize_message(data, PoseStamped)
            poses[time_ns(message.header)] = (received, value(message.pose))
        elif topic == "/tf":
            for message in deserialize_message(data, TFMessage).transforms:
                transform = message.transform
                transforms.setdefault((message.header.frame_id, message.child_frame_id), {})[
                    time_ns(message.header)] = (
                    received, np.r_[xyz(transform.translation), rotation(transform.rotation).as_quat()])
        elif topic == "/global_path":
            publication_times[topic].append(received)
            message = deserialize_message(data, RosPath)
            trajectory_stamp = time_ns(message.header)
            path = {time_ns(item.header): value(item.pose) for item in message.poses}
        elif topic == "/global_map":
            publication_times[topic].append(received)
            map_stamps.append(stamp(data))
            map_data = data
        else:
            scan_stamps.append(stamp(data))
            scan_hash.update(data)
    if (directory / "global-map" / "metadata.yaml").exists():
        for _, data, received in read_bag(directory / "global-map", ["/global_map"]):
            publication_times["/global_map"].append(received)
            map_stamps.append(stamp(data))
            map_data = data
    map_points = None if map_data is None else cloud(deserialize_message(map_data, PointCloud2))
    published = dict((int(key), int(t)) for key, t in re.findall(
        r"scan_published (\d+)[^\n]* steady_ns=(\d+)", lio_log))
    received = dict((int(key), int(t)) for key, t in re.findall(
        r"scan_received (\d+)[^\n]* received_ns=(\d+)", lio_log))
    processed = [int(key) for key in re.findall(r"slam_scan_processed (\d+)", slam_log)]
    edges = [
        {"target": int(a), "source": int(b), "target_ns": int(t), "source_ns": int(s), "result": result}
        for a, b, t, s, result in re.findall(
            r"loop_edge (\d+) (\d+) target_ns=(\d+) source_ns=(\d+) result=(.*?) optimize_ms=", slam_log)
    ]
    summary = {
        "mode": run["mode"], "bag": run["bag"], "rate": run["rate"], "completed": run["completed"],
        "pose_count": len(poses), "pose_span_ns": [min(poses), max(poses)] if poses else [],
        "pose_period_ms": percentiles(np.diff(sorted(poses)) * 1e-6),
        "tf": {f"{parent}->{child}": len(samples)
               for (parent, child), samples in transforms.items()},
        "map_to_odom_nonidentity_stamps_ns": [
            key for key, (_, transform) in sorted(transforms.get(("map", "odom"), {}).items())
            if np.linalg.norm(transform[:3]) > 1e-6 or
            Rotation.from_quat(transform[3:]).magnitude() > 1e-6],
        "received_to_published_ms": percentiles(
            (published[key] - received[key]) * 1e-6 for key in published.keys() & received.keys()),
        "timing_ms": {name: percentiles(float(v) for v in re.findall(rf"{name}=([\d.]+)", slam_log))
                      for name in ("alignment_ms", "loop_detection_ms", "optimize_ms", "build_ms")},
        "keyframes": len(path), "odometry_edges": max(0, len(path) - 1), "loop_edges": edges,
        "map_messages": len(re.findall(r"global_map stamp_ns=", slam_log)),
        "map_messages_recorded": len(map_stamps),
        "map_points": 0 if map_points is None else len(map_points),
        "map_and_path_same_version": bool(map_stamps and map_stamps[-1] == trajectory_stamp),
        "lio_scans_recorded": len(scan_stamps), "lio_scans_processed": len(processed),
        "lio_scan_drop_stamps_ns": [
            int(ns) for ns in re.findall(r"lio_scan_dropped (\d+)", lio_log)],
        "slam_scan_drop_stamps_ns": [
            int(ns) for ns in re.findall(r"slam_scan_dropped (\d+)", slam_log)],
        "peak_rss_kib": {
            name: max((sample.get(name, {}).get("VmHWM", 0) for sample in run["samples"]), default=0)
            for name in ("lio", "slam")},
    }
    return dict(directory=directory, run=run, summary=summary, poses=poses, transforms=transforms,
                path=path, map_points=map_points, scan_stamps=scan_stamps,
                processed=processed, digest=scan_hash.hexdigest(), publication_times=publication_times,
                received=received, published=published)


def compare_live(baseline, variant):
    local, other = baseline["poses"], variant["poses"]
    if not local or not other:
        return {}
    begin, end = max(min(local), min(other)), min(max(local), max(other))
    common = sorted(local.keys() & other.keys())
    differences = [np.linalg.norm(local[key][1][:3] - other[key][1][:3]) for key in common]
    steps = []
    for poses in (local, other):
        data = np.asarray([poses[key][1] for key in common]).reshape(-1, 7)
        steps.append(np.linalg.norm(np.diff(data[:, :3], axis=0), axis=1))
    matched_tf = sorted(other.keys() & variant["transforms"].get(
        ("odom", variant["run"]["base_frame"]), {}).keys())
    map_tf = variant["transforms"].get(("map", "odom"), {})
    odom_tf = variant["transforms"].get(("odom", variant["run"]["base_frame"]), {})
    transform_motion = [
        np.linalg.norm(sample[1][:3]) + Rotation.from_quat(sample[1][3:]).magnitude()
        for sample in map_tf.values()]
    missing = sorted(key for key in local.keys() - other.keys() if begin <= key <= end)
    correction_events = {
        edge["source_ns"] for edge in variant["summary"]["loop_edges"] if edge["result"] == "accepted"}
    stamps = np.array(sorted(other), dtype=np.int64)
    poses = np.array([other[key][1] for key in stamps])
    motion_at_loop = []
    for event in sorted(correction_events):
        selected = np.flatnonzero(np.abs(stamps[1:] - event) <= 1_000_000_000)
        steps_at_event = np.linalg.norm(poses[selected + 1, :3] - poses[selected, :3], axis=1)
        nearby_stamps = stamps[selected + 1]
        motion_at_loop.append({
            "source_ns": event, "local_steps_m": percentiles(steps_at_event),
            "pose_period_ms": percentiles((stamps[selected + 1] - stamps[selected]) * 1e-6),
            "missing_vs_standalone": sum(abs(key - event) <= 1_000_000_000 for key in missing),
            "poses": int(nearby_stamps.size),
        })
    return {
        "missing_vs_standalone_ns": missing,
        "missing_pose_origin": {
            "not_received": sum(key not in variant["received"] for key in missing),
            "received_not_published": sum(
                key in variant["received"] and key not in variant["published"] for key in missing),
            "published_not_recorded": sum(key in variant["published"] for key in missing),
        },
        "extra_vs_standalone_ns": sorted(key for key in other.keys() - local.keys() if begin <= key <= end),
        "common_position_difference_m": percentiles(differences),
        "common_step_difference_m": percentiles(np.abs(steps[1] - steps[0])),
        "odom_tf_missing_pose_stamps_ns": sorted(other.keys() - odom_tf.keys()),
        "odom_tf_pose_difference_m": percentiles(
            np.linalg.norm(other[key][1][:3] - odom_tf[key][1][:3]) for key in matched_tf),
        "odom_tf_pose_difference_rad": percentiles(
            (Rotation.from_quat(other[key][1][3:]).inv() *
             Rotation.from_quat(odom_tf[key][1][3:])).magnitude() for key in matched_tf),
        "non_identity_map_tf_samples": sum(bool(motion > 1e-6) for motion in transform_motion),
        "local_motion_around_loops": motion_at_loop,
    }


def fault_metrics(result):
    fault = result["run"]["fault_record_ns"]
    if fault is None:
        return {}
    base = result["run"]["base_frame"]
    last_tf = result["transforms"].get(("map", "odom"), {})
    local_tf = result["transforms"].get(("odom", base), {})
    stamps = sorted(key for key, (received, _) in result["poses"].items()
                    if abs(received - fault) < 2 * 10**9)
    return {
        "processes_alive_after_fault": result["run"]["alive_after_drain"],
        "lio_pids_before": sorted({sample["lio"]["pid"] for sample in result["run"]["samples"]
                                   if "lio" in sample and sample["record_ns"] < fault}),
        "lio_pids_after": sorted({sample["lio"]["pid"] for sample in result["run"]["samples"]
                                  if "lio" in sample and sample["record_ns"] >= fault}),
        "local_poses_before": sum(received < fault for received, _ in result["poses"].values()),
        "local_poses_after": sum(received > fault for received, _ in result["poses"].values()),
        "local_tf_before": sum(received < fault for received, _ in local_tf.values()),
        "local_tf_after": sum(received > fault for received, _ in local_tf.values()),
        "global_tf_after": sum(received > fault for received, _ in last_tf.values()),
        "global_outputs_after": {
            topic: sum(received > fault for received in times)
            for topic, times in result["publication_times"].items()},
        "pose_period_ms_around_fault": percentiles(np.diff(stamps) * 1e-6),
    }


def corrected_trajectory(local, path):
    keys = np.array(sorted(path), dtype=np.int64)
    stamps = np.array(sorted(local), dtype=np.int64)
    odom = np.array([local[key][1] for key in keys])
    corrected = np.array([path[key] for key in keys])
    rotations = Rotation.from_quat(corrected[:, 3:]) * Rotation.from_quat(odom[:, 3:]).inv()
    translation = corrected[:, :3] - rotations.apply(odom[:, :3])
    axis = (keys - keys[0]) * 1e-9
    query = np.clip((stamps - keys[0]) * 1e-9, axis[0], axis[-1])
    rot = Slerp(axis, rotations)(query) if len(keys) > 1 else rotations
    offsets = np.column_stack([np.interp(query, axis, column) for column in translation.T])
    dense = np.array([local[key][1] for key in stamps])
    return stamps, np.c_[rot.apply(dense[:, :3]) + offsets,
                         (rot * Rotation.from_quat(dense[:, 3:])).as_quat()]


def map_alignment(odom_rotation, odom_translation, odom_pose, map_pose):
    odom_from_map = Rotation.from_quat(odom_pose[3:]) * Rotation.from_quat(map_pose[3:]).inv()
    offset = odom_pose[:3] - odom_from_map.apply(map_pose[:3])
    return odom_rotation * odom_from_map, odom_rotation.apply(offset) + odom_translation


def revisit_maps(recording, path, windows, voxel_size):
    groups = [[], []]
    for _, data, _ in read_bag(recording, ["/lio_scan"]):
        key = stamp(data)
        if key not in path:
            continue
        group = next((i for i, (start, end) in enumerate(windows) if start <= key <= end), None)
        if group is None:
            continue
        pose = path[key]
        message = deserialize_message(data, LioScan)
        groups[group].append(Rotation.from_quat(pose[3:]).apply(cloud(message.deskew_scan)) + pose[:3])
    maps = []
    for group in groups:
        if group:
            points = np.concatenate(group)
            _, keep = np.unique(np.floor(points / voxel_size).astype(np.int64), axis=0, return_index=True)
            maps.append(points[keep])
        else:
            maps.append(np.empty((0, 3)))
    return maps


def quality(args, left, right):
    if args.sensor_bag is None or args.regions is None:
        raise ValueError("--sensor-bag and --regions are required for the quality comparison")
    keys = sorted(left["path"])
    if not keys or keys != sorted(right["path"]):
        raise ValueError("the final keyframe stamp sets differ or are empty")
    for run in (left, right):
        if not run["summary"]["map_and_path_same_version"]:
            raise ValueError("a SLAM run did not finish publishing its map")
    if sorted(left["poses"]) != sorted(right["poses"]) or any(
            not np.array_equal(left["poses"][key][1], right["poses"][key][1])
            for key in left["poses"]):
        raise ValueError("the recorded SLAM inputs differ")
    source = Path(left["run"]["bag"])
    if source != Path(right["run"]["bag"]):
        raise ValueError("SLAM runs must use the same capture")
    capture_scans, capture_digest = [], hashlib.sha256()
    for _, data, _ in read_bag(source, ["/lio_scan"]):
        capture_scans.append(stamp(data))
        capture_digest.update(data)
    for run in (left, right):
        if capture_scans != run["processed"] or (run["scan_stamps"] and
                (run["scan_stamps"] != capture_scans or run["digest"] != capture_digest.hexdigest())):
            raise ValueError("quality replay dropped scans from the capture")
    headers, extrinsic, gt_extrinsic = inputs(args.sensor_bag)
    if extrinsic is None:
        raise ValueError("Newer College sensor extrinsics were not found")
    regions = yaml.safe_load(args.regions.read_text())
    origin = headers[0]
    window = lambda pair: tuple(origin + round(float(t) * 1e9) for t in pair)
    stamps, _ = corrected_trajectory(left["poses"], left["path"])
    truth = truth_at(args.sensor_bag, [(int(key), int(key)) for key in stamps], gt_extrinsic)
    common = [i for i, key in enumerate(stamps) if key in truth]
    times = stamps[common]
    target = np.array([truth[key] for key in times])
    initial = int(np.searchsorted(times, times[0] + 100_000_000_000, side="right")) if len(times) else 0
    if initial < 3:
        raise ValueError("not enough common ground truth samples")
    initial_lio = poses_in_lidar_frame(
        np.array([left["poses"][key][1] for key in times[:initial]]), extrinsic)
    r, t = align(initial_lio[:, :3], target[:initial, :3])
    figure, axis = plt.subplots()
    axis.plot(target[:, 0], target[:, 1], label="GT", color="black")
    output = {"common_input_scans": len(capture_scans), "same_keyframes": len(keys),
              "scan_capture_sha256": capture_digest.hexdigest(), "initial_alignment_samples": initial}
    trajectories = {"stamps_ns": times, "ground_truth": target}
    for run in (left, right):
        mode, path = run["run"]["mode"], run["path"]
        _, corrected = corrected_trajectory(run["poses"], path)
        estimate = poses_in_lidar_frame(corrected[common], extrinsic)
        metrics = trajectory_metrics(times, estimate, target)
        map_r, map_t = map_alignment(r, t, run["poses"][keys[0]][1], path[keys[0]])
        plotted = map_r.apply(estimate[:, :3]) + map_t
        trajectories[mode] = np.c_[plotted, (map_r * Rotation.from_quat(estimate[:, 3:])).as_quat()]
        metrics["endpoint_error_m"] = np.linalg.norm(plotted[-1] - target[-1, :3])
        metrics["start_to_end_displacement_error_m"] = np.linalg.norm(
            (plotted[-1] - plotted[0]) - (target[-1, :3] - target[0, :3]))
        metrics["regions"] = {}
        for name, sections in regions["sections"].items():
            ranges = [window(pair) for pair in sections]
            def inside(values):
                return np.logical_or.reduce([(values >= a) & (values <= b) for a, b in ranges])
            selection = inside(times)
            count = int(inside(np.asarray(headers)).sum())
            error = plotted[selection] - target[selection, :3]
            mse_xyz = np.mean(error ** 2, axis=0) if len(error) else None
            metrics["regions"][name] = {
                "input_scans": count,
                "local_pose_coverage": float(inside(stamps).sum() / count) if count else None,
                "common_gt_samples": int(selection.sum()),
                "fixed_alignment_rmse_m": float(np.sqrt(mse_xyz.sum())) if len(error) else None,
                "horizontal_rmse_m": float(np.sqrt(mse_xyz[:2].sum())) if len(error) else None,
                "height_rmse_m": float(np.sqrt(mse_xyz[2])) if len(error) else None,
            }
        axis.plot(plotted[:, 0], plotted[:, 1], label=mode)
        np.savez_compressed(args.output / f"{mode}-global-map.npz", points=run["map_points"])
        map_plot, map_axis = plt.subplots()
        map_points = r.apply(run["map_points"]) + t
        map_axis.scatter(map_points[:, 0], map_points[:, 1], s=0.1)
        map_axis.plot(plotted[:, 0], plotted[:, 1], color="tab:orange", linewidth=0.7)
        map_axis.set_aspect("equal")
        map_plot.savefig(args.output / f"{mode}-global-map.png", dpi=180)
        plt.close(map_plot)
        metrics["revisits"] = {}
        for i, (name, pair) in enumerate(regions.get("revisits", {}).items()):
            maps = revisit_maps(source, path, [window(item) for item in pair], args.voxel)
            if not all(len(points) for points in maps):
                metrics["revisits"][name] = {"points": list(map(len, maps))}
                continue
            distances = [cKDTree(maps[1 - j]).query(maps[j])[0] for j in range(2)]
            metrics["revisits"][name] = {
                "points": list(map(len, maps)), "distance_m": [percentiles(d) for d in distances],
                "overlap": [float(np.mean(d <= args.match_distance)) for d in distances],
            }
            plot, panel = plt.subplots()
            for points in maps:
                panel.scatter(points[:, 0], points[:, 1], s=0.2)
            panel.set_aspect("equal")
            plot.savefig(args.output / f"{mode}-revisit-{i}.svg")
            plt.close(plot)
        output[mode] = metrics
    np.savez_compressed(args.output / "trajectories.npz", **trajectories)
    axis.set_aspect("equal")
    axis.legend()
    figure.savefig(args.output / "trajectories.svg")
    plt.close(figure)
    return output


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("runs", type=Path, nargs="+")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--sensor-bag", type=Path)
    parser.add_argument("--regions", type=Path)
    parser.add_argument("--voxel", type=float, default=0.4)
    parser.add_argument("--match-distance", type=float, default=0.30)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    runs = [read_run(path) for path in args.runs]
    report = {str(run["directory"]): run["summary"] for run in runs}
    baseline = next((run for run in runs if run["run"]["mode"] == "lio"), None)
    fig, axis = plt.subplots()
    for run in runs:
        summary = run["summary"]
        if run["run"]["fault_record_ns"] is not None:
            summary["fault"] = fault_metrics(run)
        elif baseline is not None and run["run"]["mode"] in ("disabled", "enabled"):
            summary["vs_standalone"] = compare_live(baseline, run)
        if run["poses"]:
            points = np.array([value[1] for _, value in sorted(run["poses"].items())])
            axis.plot(points[:, 0], points[:, 1], label=run["directory"].name)
    if axis.lines:
        axis.set_aspect("equal")
        axis.legend()
        fig.savefig(args.output / "local-trajectories.svg")
    plt.close(fig)
    variants = {run["run"]["mode"]: run for run in runs}
    if "replay-disabled" in variants and "replay-enabled" in variants:
        report["quality"] = quality(args, variants["replay-disabled"], variants["replay-enabled"])
    (args.output / "report.json").write_text(json.dumps(report, indent=2) + "\n")


if __name__ == "__main__":
    main()
