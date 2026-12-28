import argparse
from bisect import bisect_left
from collections import Counter
from decimal import Decimal
import json
from pathlib import Path
import re
import struct

import numpy as np
from geometry_msgs.msg import PoseStamped, PoseWithCovarianceStamped
from rclpy.serialization import deserialize_message
from rosbag2_py import ConverterOptions, SequentialReader, StorageFilter, StorageOptions
from scipy.spatial.transform import Rotation, Slerp
from sensor_msgs.msg import Imu
from tf2_msgs.msg import TFMessage

from replay import SEQUENCES, imu_topic


def read_bag(directory, topics):
    reader = SequentialReader()
    reader.open(StorageOptions(uri=str(directory), storage_id="mcap"), ConverterOptions())
    reader.set_filter(StorageFilter(topics=topics))
    while reader.has_next():
        yield reader.read_next()


def stamp(cdr):
    seconds, nanoseconds = struct.unpack_from("<iI", cdr, 4)
    return seconds * 10**9 + nanoseconds


def imu_stamps(dataset, sequence):
    return [stamp(data) for _, data, _ in read_bag(dataset, [imu_topic(sequence)])]


def xyz(message):
    return np.array([message.x, message.y, message.z])


def rotation(message):
    return Rotation.from_quat([message.x, message.y, message.z, message.w])


def percentiles(values):
    values = list(values)
    if not values:
        return {}
    return dict(zip(("p50", "p95", "p99", "max"), map(float, np.percentile(values, [50, 95, 99, 100]))))


def inputs(dataset):
    headers, transforms = [], {}
    for topic, data, _ in read_bag(dataset, [
        "/os1_cloud_node/points", "/robot/lidar", "/velodyne_points", "/tf_static",
    ]):
        if topic == "/tf_static":
            for item in deserialize_message(data, TFMessage).transforms:
                transform = item.transform
                transforms[item.child_frame_id] = (rotation(transform.rotation), xyz(transform.translation))
        else:
            headers.append(stamp(data))
    if "os1_imu" not in transforms:
        return sorted(headers), None, None
    imu, imu_offset = transforms["os1_imu"]
    lidar, lidar_offset = transforms["os1_lidar"]
    camera_to_sensor = Rotation.from_euler("z", -45, degrees=True)
    camera_to_sensor_offset = np.array([-0.08425, -0.025, 0.077258 - 0.06325])
    return sorted(headers), (imu.inv() * lidar, imu.inv().apply(lidar_offset - imu_offset)), (
        camera_to_sensor * lidar, camera_to_sensor.apply(lidar_offset) + camera_to_sensor_offset)


def poses_in_lidar_frame(poses, transform):
    extrinsic, offset = transform
    attitude = Rotation.from_quat(poses[:, 3:])
    return np.c_[poses[:, :3] + attitude.apply(offset), (attitude * extrinsic).as_quat()]


def truth_at(dataset, requested, transform):
    values = np.loadtxt(dataset.parent / "ground_truth/registered_poses.csv", delimiter=",")
    ns = values[:, 0].astype(np.int64) * 10**9 + values[:, 1].astype(np.int64)
    ns, indices = np.unique(ns, return_index=True)
    values = values[indices, 2:]
    origin = ns[0]
    rotation_at = Slerp((ns - origin) * 1e-9, Rotation.from_quat(values[:, 3:]))
    result = {}
    for key, t in requested:
        j = np.searchsorted(ns, t)
        if j < len(ns) and ns[j] == t:
            result[key] = values[j]
        elif 0 < j < len(ns) and max(ns[j] - t, t - ns[j - 1]) <= 100_000_000:
            u = (t - ns[j - 1]) / (ns[j] - ns[j - 1])
            p = (1 - u) * values[j - 1, :3] + u * values[j, :3]
            result[key] = np.r_[p, rotation_at((t - origin) * 1e-9).as_quat()]
    if not result:
        return {}
    return dict(zip(result, poses_in_lidar_frame(np.asarray(list(result.values())), transform)))


def align(estimate, truth):
    a, b = estimate.mean(0), truth.mean(0)
    u, _, vt = np.linalg.svd((estimate - a).T @ (truth - b))
    handedness = np.diag([1, 1, np.linalg.det(vt.T @ u.T)])
    r = Rotation.from_matrix(vt.T @ handedness @ u.T)
    return r, b - r.apply(a)


def trajectory_metrics(stamps, estimate, truth):
    r, t = align(estimate[:, :3], truth[:, :3])
    residual = np.linalg.norm(r.apply(estimate[:, :3]) + t - truth[:, :3], axis=1)
    result = {"ate_rmse_m": float(np.sqrt(np.mean(residual**2))),
              "ate_p95_m": float(np.percentile(residual, 95)), "samples": len(stamps)}
    distance = np.r_[0., np.cumsum(np.linalg.norm(np.diff(truth[:, :3], axis=0), axis=1))]
    est_rot = Rotation.from_quat(estimate[:, 3:])
    gt_rot = Rotation.from_quat(truth[:, 3:])
    for name, axis, step, tolerance in [
        ("1s", stamps, 10**9, 60_000_000), ("10m", distance, 10., 0.25),
    ]:
        targets = axis + step
        upper = np.searchsorted(axis, targets).clip(1, len(axis) - 1)
        nearest = np.where(targets - axis[upper - 1] <= axis[upper] - targets, upper - 1, upper)
        i = np.flatnonzero(np.abs(axis[nearest] - targets) <= tolerance)
        j = nearest[i]
        if not len(i):
            continue
        dp = est_rot[i].inv().apply(estimate[j, :3] - estimate[i, :3])
        dt = gt_rot[i].inv().apply(truth[j, :3] - truth[i, :3])
        dr = (gt_rot[j].inv() * gt_rot[i] * est_rot[i].inv() * est_rot[j]).magnitude()
        result[f"rpe_{name}"] = {
            "pairs": len(i), "translation_rmse_m": float(np.sqrt(np.mean(np.sum((dp - dt)**2, 1)))),
            "rotation_rmse_deg": float(np.rad2deg(np.sqrt(np.mean(dr**2)))),
        }
    return result


def collect(directory, headers, extrinsic, imu=None):
    log = (directory / "lio.log").read_text()
    run = json.loads((directory / "run.json").read_text())
    accepted, published, timing = {}, {}, {}
    pending = set()
    backlog = []
    for time, event, sec, ns in re.findall(
        r"\[(\d+\.\d+)\][^\n]*?: (accepted|published) (\d+) (\d+)", log,
    ):
        key = int(sec) * 10**9 + int(ns)
        sec_part, ns_part = time.split(".")
        t = int(sec_part) * 10**9 + int(ns_part[:9].ljust(9, "0"))
        if event == "accepted":
            accepted[key] = t
        else:
            published[key] = t
    first = min(published, default=None)
    for event, sec, ns in re.findall(r": (accepted|published) (\d+) (\d+)", log):
        key = int(sec) * 10**9 + int(ns)
        if first is not None and key >= first:
            if event == "accepted":
                pending.add(key)
            else:
                pending.discard(key)
            backlog.append((key, len(pending)))
    for component, _, fields in re.findall(
        r"^(scan_timing|estimator_timing|map_built|map_adopted|map_index|map_request) (\d+) (.+)$",
        log, re.M,
    ):
        for key, value in re.findall(r"(\w+)=([0-9.]+)", fields):
            timing.setdefault(f"{component}.{key}", []).append(float(value))
    publish_ms = {int(key): float(value) for key, value in re.findall(
        r": scan_published (\d+) publish_ms=([\d.]+)", log)}
    conversion_ms = {int(key): float(value) for key, value in re.findall(
        r": scan_received (\d+) conversion_ms=([\d.]+)", log)}
    timing["io.conversion_ms"] = list(conversion_ms.values())
    timing["io.publish_ms"] = list(publish_ms.values())
    timing["io.total_ms"] = [conversion_ms[key] + publish_ms[key]
                             for key in conversion_ms.keys() & publish_ms.keys()]
    totals = []
    for ns, fields in re.findall(r"^scan_timing (\d+) (.+)$", log, re.M):
        if int(ns) in publish_ms:
            totals.append(publish_ms[int(ns)] + sum(float(value) for value in re.findall(
                r"\w+_ms=([\d.]+)", fields)))
    starts = {int(ns): int(t) for ns, t in re.findall(
        r"^scan_processing (\d+) steady_ns=(\d+)", log, re.M)}
    queue_at_start = [(int(ns), int(depth)) for ns, depth in re.findall(
        r"^scan_processing (\d+)[^\n]* queued=(\d+)", log, re.M)]
    ends = {int(ns): int(t) for ns, t in re.findall(
        r": scan_published (\d+)[^\n]* steady_ns=(\d+)", log)}
    receives = {int(ns): int(t) for ns, t in re.findall(
        r": scan_received (\d+)[^\n]* received_ns=(\d+)", log)}
    enqueued = {int(ns): int(t) for ns, t in re.findall(
        r": scan_received (\d+)[^\n]* steady_ns=(\d+)", log)}
    dropped = {}
    for reason, ns in re.findall(
        r"^(LiDAR buffer full, dropping|LiDAR has no usable IMU history for|IMU gap inside LiDAR scan) (\d+)",
        log, re.M,
    ):
        dropped.setdefault(reason, []).append(int(ns))
    for ns, median, elapsed in re.findall(
        r": dlio_scan (\d+) median_stamp=([\d.]+) elapsed_ms=([\d.]+)", log,
    ):
        timing.setdefault("dlio.scan_ms", []).append(float(elapsed))
        timing.setdefault("dlio.header_to_median_ms", []).append((float(median) - int(ns) * 1e-9) * 1e3)
    latency = {key: (end - accepted[key]) * 1e-6 for key, end in published.items() if key in accepted}
    receipt_latency = {}
    if ends:
        latency = {key: (end - enqueued[key]) * 1e-6 for key, end in ends.items() if key in enqueued}
        receipt_latency = {key: (end - receives[key]) * 1e-6
                           for key, end in ends.items() if key in receives}
        totals = [(end - starts[key]) * 1e-6 for key, end in ends.items() if key in starts]
    points = [dict(stamp_ns=int(ns), map_stamp_ns=int(map_ns), correspondences=int(count),
                   rank=int(rank), accepted=bool(int(ok)), imu_gap=bool(int(gap)),
                   eigenvalues=[float(v) for v in spectrum.split(",")])
              for ns, map_ns, count, rank, ok, gap, spectrum in re.findall(
                  r"^point_to_plane (\d+) map=(\d+) correspondences=(\d+) rank=(\d+) "
                  r"accepted=(\d+) imu_gap=(\d+) (?:initial_)?eigenvalues=(\S+)(?: [^\n]*)?$",
                  log, re.M)]
    poses, covariance = {}, {}
    seen = Counter()
    glim = bool(run.get("glim_executable"))
    pose_topic = "/glim_ros/lidar_pose" if glim else "/pose_stamped"
    cov_topic = "/pose_with_covariance_stamped"
    adjusted = []
    for topic, data, _ in read_bag(directory / "outputs", [pose_topic, cov_topic]):
        ns = stamp(data)
        if glim and topic == pose_topic:
            i = bisect_left(headers, ns)
            candidate = min(headers[max(0, i - 1):i + 1], key=lambda key: abs(key - ns))
            if abs(candidate - ns) <= 1_000:
                adjusted.append(candidate - ns)
                ns = candidate
        seen[topic, ns] += 1
        if topic == pose_topic:
            pose = deserialize_message(data, PoseStamped).pose
            poses[ns] = np.r_[xyz(pose.position), rotation(pose.orientation).as_quat()]
        else:
            cov = deserialize_message(data, PoseWithCovarianceStamped).pose.covariance
            covariance[ns] = np.asarray(cov).reshape(6, 6)
    pose_origin = run.get("pose_origin", "lidar" if glim or run.get("dlio_executable") else "base")
    if extrinsic and poses and pose_origin == "base":
        poses = dict(zip(poses, poses_in_lidar_frame(np.asarray(list(poses.values())), extrinsic)))
    expected = set(headers)
    midpoint = (headers[0] + headers[-1]) // 2
    samples = run.pop("samples")
    withheld = set()
    if queue_at_start:
        backlog = [(ns, depth) for ns, depth in queue_at_start if first is not None and ns >= first]
        withheld = {int(ns) for ns in re.findall(
            r"^(?:IMU gap: relocalization failed|IMU-only fixed lag update failed|"
            r"IMU-only publish interval exceeded) at (\d+)[;:]", log, re.M)}
        pending.update(starts)
        pending.difference_update(published)
        pending.difference_update(withheld)
    for stamps in dropped.values():
        pending.difference_update(stamps)
    missing_inputs = sorted(expected - accepted.keys())
    is_lio = run.get("package") == "ain_lio"
    full_lio_run = is_lio and run["duration"] is None
    imu_received = [int(t) for t in re.findall(r"(?:^|: )imu_header (\d+)$", log, re.M)]
    imu_match = None
    if full_lio_run or (imu is not None and imu_received and run["duration"] is None):
        imu_match = bool(imu_received) and imu_received == imu
    recording_gaps = sorted(published.keys() - poses.keys())
    unexpected_poses = sorted((poses.keys() - published.keys()) | (withheld & poses.keys())) if is_lio else []
    output_not_input = sorted((published.keys() | poses.keys() | covariance.keys()) - expected)
    duplicates = sum(count - 1 for count in seen.values())
    complete = (run["player"] == run["lio"] == run["recorder"] == 0 and
                run["lio_alive_after_drain"] and bool(poses) and not pending and
                not recording_gaps and not unexpected_poses and
                "LiDAR buffer full, dropping" not in dropped and
                not duplicates and not (is_lio and output_not_input) and
                not (full_lio_run and missing_inputs) and imu_match is not False)
    run.update({
        "complete_replay": complete,
        "input": len(headers), "accepted": len(accepted), "published": len(published),
        "recorded_poses": len(poses), "first": first, "last": max(published, default=None),
        "input_not_accepted": missing_inputs,
        "imu_received": len(imu_received) if imu_match is not None or imu_received else None,
        "imu_stamps_match": imu_match,
        "dropped_inputs": dropped,
        "unpublished_after_initialization": sorted(
            key for key in accepted.keys() - published.keys() if first is not None and key >= first),
        "recording_gaps": recording_gaps, "unexpected_poses": unexpected_poses,
        "output_not_input": output_not_input,
        "duplicate_recorded_stamps": duplicates,
        "association_adjustments_ns": percentiles(abs(delta) for delta in adjusted),
        "max_pose_interval_s": max(np.diff(sorted(poses)), default=0) * 1e-9,
        "receive_to_publish_ms": percentiles(latency.values()),
        "callback_entry_to_publish_ms": percentiles(receipt_latency.values()),
        "processing_to_publish_ms": percentiles(totals),
        "queue_first_half": percentiles(count for ns, count in backlog if ns < midpoint),
        "queue_second_half": percentiles(count for ns, count in backlog if ns >= midpoint),
        "queue_after_drain": len(pending),
        "queue_source": "input buffer" if queue_at_start else "unpublished accepted scans",
        "cpu_s": max((row.get("cpu_s", 0) for row in samples), default=0),
        "rss_peak_kib": max((row.get("VmHWM", 0) for row in samples), default=0),
        "timing": {name: percentiles(values) for name, values in timing.items()},
        "lidar_ranks": dict(Counter(row["rank"] for row in points)),
        "lidar_rejected": sum(not row["accepted"] for row in points),
        "map_builds": len(timing.get("map_built.points", [])),
    })
    if covariance:
        matrices = np.asarray(list(covariance.values()))
        finite = np.isfinite(matrices).all(axis=(1, 2))
        run["covariance"] = {
            "nonfinite": int(np.count_nonzero(~finite)),
            "asymmetry": float(np.abs(matrices[finite] - matrices[finite].transpose(0, 2, 1)).max())
            if finite.any() else None,
            "min_eigenvalue": float(np.linalg.eigvalsh(matrices[finite]).min()) if finite.any() else None,
        }
    return run, poses, points, latency


def aggressive_stamps(dataset, headers):
    imu_time, speeds = [], []
    for _, data, _ in read_bag(dataset, ["/robot/imu"]):
        imu = deserialize_message(data, Imu)
        imu_time.append(stamp(data))
        speeds.append(np.linalg.norm(xyz(imu.angular_velocity)))
    cutoff = float(np.quantile(speeds, 0.9))
    high = np.asarray(imu_time)[np.asarray(speeds) >= cutoff]
    intervals = np.searchsorted(high, headers)
    turning = {ns for ns, index, next_ns in zip(headers, intervals, headers[1:])
               if index < len(high) and high[index] < next_ns}
    return cutoff, turning


def coverage(valid, poses):
    missing = streak = 0
    for ns in valid:
        streak = 0 if ns in poses else streak + 1
        missing = max(streak, missing)
    return {"fraction": sum(ns in poses for ns in valid) / len(valid) if valid else None,
            "max_consecutive_missing": missing, "eligible": len(valid)}


def recovery_intervals(headers, poses):
    first = min(poses, default=None)
    start = None
    gaps = []
    for ns in headers:
        if first is None or ns < first:
            continue
        if ns not in poses and start is None:
            start = ns
        elif ns in poses and start is not None:
            gaps.append({"first_missing_ns": start, "recovered_ns": ns, "duration_ns": ns - start})
            start = None
    if start is not None:
        gaps.append({"first_missing_ns": start, "recovered_ns": None, "duration_ns": None})
    return gaps


def corridor_errors(stamps, estimates, reference_path):
    rows = np.loadtxt(reference_path, dtype=str, ndmin=2)
    times = np.array([int(Decimal(t) * 10**9) for t in rows[:, 0]], dtype=np.int64)
    if len(times) < 2 or np.any(np.diff(times) <= 0):
        raise ValueError("the reference trajectory needs increasing timestamps")
    stamps = np.array([t for t in stamps if times[0] <= t <= times[-1]], dtype=np.int64)
    if len(stamps) < 3:
        raise ValueError("insufficient overlap with the corridor reference")
    xy = rows[:, 1:3].astype(float)
    truth = np.column_stack([np.interp(stamps - times[0], times - times[0], axis) for axis in xy.T])
    estimate = np.array([estimates[t][:2] for t in stamps])
    initial = stamps < stamps[0] + 20 * 10**9
    a, b = estimate[initial].mean(axis=0), truth[initial].mean(axis=0)
    cross = (estimate[initial] - a).T @ (truth[initial] - b)
    # These are the cosine and sine coefficients of the planar alignment objective.
    strength = np.hypot(np.trace(cross), cross[0, 1] - cross[1, 0])
    if strength <= np.finfo(float).eps * np.linalg.norm(cross):
        raise ValueError("initial corridor motion cannot determine heading")
    u, _, vt = np.linalg.svd(cross)
    rotation = u @ np.diag([1, np.linalg.det(u @ vt)]) @ vt
    aligned = (estimate - a) @ rotation + b
    error = aligned - truth
    _, _, axes = np.linalg.svd(truth - truth.mean(axis=0), full_matrices=False)
    metrics = {name: percentiles(np.abs(error @ axis)) for name, axis in zip(
        ("along_m", "lateral_m"), axes)}
    metrics["initial_alignment"] = {
        "samples": int(initial.sum()),
        "estimate_rms_radius_m": float(np.sqrt(np.mean(np.sum((estimate[initial] - a)**2, axis=1)))),
        "truth_rms_radius_m": float(np.sqrt(np.mean(np.sum((truth[initial] - b)**2, axis=1)))),
        "heading_strength_m2": float(strength / initial.sum()),
    }
    return metrics, aligned, truth


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("sequence", choices=SEQUENCES)
    parser.add_argument("runs", type=Path, nargs="+")
    parser.add_argument("--bags", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--plot", type=Path)
    parser.add_argument("--initialization-seconds", type=float, default=4.0)
    parser.add_argument("--time-sensitivity", action="store_true")
    parser.add_argument("--corridor-truth", type=Path)
    args = parser.parse_args()
    if args.corridor_truth and args.sequence != "subt":
        parser.error("--corridor-truth requires the subt sequence")
    dataset = args.bags / SEQUENCES[args.sequence][0]
    headers, extrinsic, ground_transform = inputs(dataset)
    imu = imu_stamps(dataset, args.sequence)
    runs = [collect(path, headers, extrinsic, imu) for path in args.runs]
    start = headers[0] + int(args.initialization_seconds * 1e9)
    comparable = [set(poses) for summary, poses, _, _ in runs if summary["complete_replay"]]
    common = sorted(set.intersection(*comparable)) if comparable else []
    common = [ns for ns in common if ns >= start]
    report = {"runs": {}, "common_stamps": len(common)}
    turning = set()
    if args.sequence == "aggressive":
        threshold, turning = aggressive_stamps(dataset, headers)
        report.update({"angular_speed_p90_rad_s": threshold, "aggressive_stamps_ns": sorted(turning)})
    truth = truth_at(dataset, ((ns, ns) for ns in common), ground_transform) if ground_transform else {}
    plot = args.plot and (len(truth) >= 3 or (args.corridor_truth and len(common) >= 3))
    if plot:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        fig, ax = plt.subplots()
    for directory, (summary, poses, points, latency) in zip(args.runs, runs):
        if args.corridor_truth and summary["complete_replay"]:
            summary["corridor"], aligned, g = corridor_errors(common, poses, args.corridor_truth)
            if plot:
                ax.plot(aligned[:, 0], aligned[:, 1], label=directory.parent.name, linewidth=0.8)
        if summary["complete_replay"] and len(truth) >= 3:
            t = np.asarray(sorted(truth), dtype=np.int64)
            p = np.asarray([poses[ns] for ns in t])
            g = np.asarray([truth[ns] for ns in t])
            summary["accuracy"] = trajectory_metrics(t, p, g)
            if plot:
                r, shift = align(p[:, :3], g[:, :3])
                aligned = r.apply(p[:, :3]) + shift
                ax.plot(aligned[:, 0], aligned[:, 1], label=directory.parent.name, linewidth=0.8)
            if args.time_sensitivity:
                sensitivity = {ms: truth_at(dataset, ((ns, ns + ms * 10**6) for ns in common),
                                            ground_transform) for ms in range(-100, 101, 5)}
                stamps = sorted(set.intersection(*(set(values) for values in sensitivity.values())))
                if len(stamps) >= 3:
                    p = np.asarray([poses[ns] for ns in stamps])
                    summary["time_sensitivity"] = {
                        ms: trajectory_metrics(np.asarray(stamps), p, np.asarray([values[ns] for ns in stamps]))
                        for ms, values in sensitivity.items()
                    }
        valid = [ns for ns in headers if ns >= start and
                 (summary["duration"] is None or ns < headers[0] + summary["duration"] * 1e9)]
        summary["coverage"] = coverage(valid, poses)
        gaps = recovery_intervals(valid, poses)
        if summary["complete_replay"] and ground_transform and gaps and len(truth) >= 3:
            recovered = [gap["recovered_ns"] for gap in gaps if gap["recovered_ns"] is not None]
            references = truth_at(dataset, ((ns, ns) for ns in recovered), ground_transform)
            rotation, shift = align(np.array([poses[t][:3] for t in truth]),
                                    np.array([p[:3] for p in truth.values()]))
            for gap in gaps:
                t = gap["recovered_ns"]
                if t in references:
                    gap["position_error_m"] = float(np.linalg.norm(
                        rotation.apply(poses[t][:3]) + shift - references[t][:3]))
        summary["recovery_intervals"] = gaps
        if turning:
            aggressive = [ns for ns in valid if ns in turning]
            summary["aggressive_coverage"] = coverage(aggressive, poses)
            summary["aggressive_receive_to_publish_ms"] = percentiles(
                latency[ns] for ns in aggressive if ns in latency)
        report["runs"][str(directory)] = summary
        if points:
            (directory / "point_to_plane.json").write_text(json.dumps(points) + "\n")
    if plot:
        ax.plot(g[:, 0], g[:, 1], color="black", linewidth=0.8, label="Ground truth")
        ax.set(xlabel="x [m]", ylabel="y [m]", aspect="equal")
        ax.legend()
        fig.savefig(args.plot, dpi=140, bbox_inches="tight")
    args.output.write_text(json.dumps(report, indent=2) + "\n")


if __name__ == "__main__":
    main()
