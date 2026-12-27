import argparse
import json
import os
from pathlib import Path
import signal
import subprocess
import time
import yaml


SEQUENCES = {
    "01": ("newer_college/01_short_experiment/ros2_lio", "/os1_cloud_node", "os1_imu"),
    "06": ("newer_college/06_dynamic_spinning/ros2_lio", "/os1_cloud_node", "os1_imu"),
    "aggressive": ("dlio_test_data/aggressive_ros2", "/robot", None),
    "trees-dome": ("dlio_test_data/trees_dome_ros2", "/robot", None),
    "subt": ("subt-full-replay", "", "epson"),
}


def launch(command, log):
    with log.open("w") as stream:
        return subprocess.Popen(
            [str(arg) for arg in command], stdout=stream, stderr=subprocess.STDOUT,
            stdin=subprocess.DEVNULL, start_new_session=True,
        )


def shutdown(process):
    if process.poll() is None:
        process.send_signal(signal.SIGINT)
    try:
        return process.wait(timeout=20)
    except subprocess.TimeoutExpired:
        process.kill()
        return process.wait()


def resources(pid):
    try:
        stat = Path(f"/proc/{pid}/stat").read_text().rsplit(")", 1)[1].split()
        status = Path(f"/proc/{pid}/status").read_text().splitlines()
    except FileNotFoundError:
        return None
    return {
        "cpu_s": (int(stat[11]) + int(stat[12])) / os.sysconf("SC_CLK_TCK"),
        **{line.split(":")[0]: int(line.split()[1]) for line in status
           if line.startswith(("VmRSS:", "VmHWM:"))},
    }


def configure_scan_qos(profiles, points_topic):
    profile = profiles.setdefault(points_topic, {})
    if profile.setdefault("history", "keep_last") == "keep_last":
        profile.setdefault("depth", 10)
    reliability = profile.setdefault("reliability", "reliable")
    return f"qos_overrides.{points_topic}.subscription.reliability", reliability


def configure_imu_qos(profiles, imu_topic):
    profile = profiles.setdefault(imu_topic, {})
    prefix = f"qos_overrides.{imu_topic}.subscription"
    return {
        f"{prefix}.reliability": profile.setdefault("reliability", "reliable"),
        f"{prefix}.history": profile.setdefault("history", "keep_all"),
    }


def imu_topic(sequence):
    return "/imu/data" if sequence == "subt" else SEQUENCES[sequence][1] + "/imu"


def replay(args, sequence, attempt, prefix):
    relative, topic_prefix, frame = SEQUENCES[sequence]
    points = topic_prefix + ("/points" if frame else "/lidar")
    imu = imu_topic(sequence)
    if sequence == "subt":
        points = "/velodyne_points"
    frame = frame or args.dlio_base
    mode = args.mode
    external = args.dlio_executable or args.glim_executable
    if not external and not frame:
        raise ValueError("DLIO replay requires --dlio-base and a static transform command")
    if not external and sequence in ("aggressive", "trees-dome", "subt") and not args.static_tf:
        raise ValueError(f"{sequence} replay requires --static-tf")
    dataset = args.bags / relative
    metadata = yaml.safe_load((dataset / "metadata.yaml").read_text())
    duration = metadata["rosbag2_bagfile_information"]["duration"]["nanoseconds"] * 1e-9
    timeout = (args.duration or duration) / args.rate + 120.0
    output = args.output / f"{sequence}-{attempt}"
    output.mkdir(parents=True, exist_ok=False)
    if args.static_tf and sequence in ("aggressive", "trees-dome", "subt"):
        transform = launch(args.static_tf, output / "tf.log")
    else:
        transform = None
    command = [
        Path(prefix) / "lib" / args.package / "lidar_inertial_odometry_node",
        "--ros-args", "--params-file", args.params, "-p", f"smoother_type:={mode}",
        "-p", f"base_frame_id:={frame}", "-p", "use_local_coordinates:=true",
        "-p", "use_sim_time:=false", "-r", f"points_raw:={points}", "-r", f"imu_raw:={imu}",
        "--log-level", "lidar_inertial_odometry:=debug",
        *([] if args.information_ratio is None else
          ["-p", f"point_to_plane_min_information_ratio:={args.information_ratio}"]),
    ]
    player_qos = args.qos
    if not external and args.package == "ain_lio":
        profiles = yaml.safe_load(args.qos.read_text()) or {}
        parameter, reliability = configure_scan_qos(profiles, points)
        command += ["-p", f"{parameter}:={reliability}"]
        for name, value in configure_imu_qos(profiles, imu).items():
            command += ["-p", f"{name}:={value}"]
        player_qos = output / "qos.yaml"
        player_qos.write_text(yaml.safe_dump(profiles))
    topics = ["/pose_stamped"]
    if not args.pose_only:
        topics.append("/pose_with_covariance_stamped")
    if args.record_clouds:
        topics += ["/deskew_scan", "/odometry_path"]
    if args.dlio_executable:
        topics = ["/pose_stamped"] + (["/deskew_scan"] if args.record_clouds else [])
        command = [
            args.dlio_executable, "--ros-args", "--params-file", args.params,
            "--params-file", args.dlio_config, "-p", "use_sim_time:=false",
            "-p", "map/waitUntilMove:=false", "-r", f"pointcloud:={points}",
            "-r", f"imu:={imu}", "-r", "scan_pose:=/pose_stamped", "-r", "deskewed:=/deskew_scan",
        ]
    if args.glim_executable:
        topics = ["/glim_ros/lidar_pose"]
        command = [args.glim_executable, "--ros-args", "-p", f"config_path:={args.glim_config}"]
    node = launch(command, output / "lio.log")
    recorder = launch([
        "ros2", "bag", "record", "-s", "mcap", "-o", output / "outputs",
        "--topics", *topics, "--disable-keyboard-controls",
    ], output / "recorder.log")
    player = None
    started = time.monotonic()
    samples = []
    player_status = None
    player_timed_out = False
    node_running = False
    try:
        time.sleep(2)
        player = launch([
            "ros2", "bag", "play", dataset, "--wait-for-all-acked", "5000",
            "--rate", args.rate, "--delay", "4",
            "--qos-profile-overrides-path", player_qos, "--disable-keyboard-controls",
            *([] if args.duration is None else ["--playback-duration", args.duration]),
        ], output / "player.log")
        while player.poll() is None:
            if time.monotonic() - started > timeout:
                player_timed_out = True
                break
            samples.append({"elapsed_s": time.monotonic() - started, **(resources(node.pid) or {})})
            time.sleep(1)
        player_status = player.returncode
        for _ in range(5):
            size = (output / "lio.log").stat().st_size
            time.sleep(2)
            if size == (output / "lio.log").stat().st_size:
                break
        samples.append({"elapsed_s": time.monotonic() - started, **(resources(node.pid) or {})})
        node_running = node.poll() is None
    finally:
        if player is not None:
            shutdown(player)
        node_status = shutdown(node)
        recorder_status = shutdown(recorder)
        if transform:
            shutdown(transform)
        result = {
            "build": args.build, "affinity": sorted(os.sched_getaffinity(0)), "prefix": prefix,
            "package": None if external else args.package,
            "sequence": sequence, "mode": mode, "rate": args.rate, "duration": args.duration,
            "information_ratio": args.information_ratio,
            "params": str(args.params), "qos": str(player_qos),
            "points_topic": points, "imu_topic": imu, "topics": topics,
            "static_tf": args.static_tf if transform else None, "player": player_status,
            "dlio_executable": args.dlio_executable, "dlio_config": args.dlio_config,
            "pose_origin": args.dlio_pose_origin if args.dlio_executable else
                           "lidar" if args.glim_executable else "base",
            "glim_executable": args.glim_executable, "glim_config": args.glim_config,
            "lio": node_status, "lio_alive_after_drain": node_running,
            "recorder": recorder_status, "samples": samples, "player_timed_out": player_timed_out,
        }
        (output / "run.json").write_text(json.dumps(result, indent=2) + "\n")
        print(f"finished {output} player={player_status} lio={node_status} "
              f"recorder={recorder_status} alive_after_drain={node_running}", flush=True)
    return player_status == node_status == recorder_status == 0 and node_running


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("sequence", choices=SEQUENCES, nargs="+")
    parser.add_argument("--bags", type=Path, required=True)
    parser.add_argument("--params", type=Path, required=True)
    parser.add_argument("--qos", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--build", required=True)
    parser.add_argument("--package", default="ain_lio",
                        help="ROS package containing the odometry node (default: %(default)s)")
    parser.add_argument("--mode", default="Factor Graph")
    parser.add_argument("--rate", type=float, default=1.0)
    parser.add_argument("--repeats", type=int, default=1)
    parser.add_argument("--duration", type=float)
    parser.add_argument("--information-ratio", type=float)
    parser.add_argument("--dlio-base")
    external = parser.add_mutually_exclusive_group()
    external.add_argument("--dlio-executable")
    external.add_argument("--glim-executable")
    parser.add_argument("--dlio-config")
    parser.add_argument("--dlio-pose-origin", choices=("lidar", "base"), default="lidar",
                        help="Origin of the instrumented DLIO scan pose")
    parser.add_argument("--glim-config")
    outputs = parser.add_mutually_exclusive_group()
    outputs.add_argument("--record-clouds", action="store_true")
    outputs.add_argument("--pose-only", action="store_true")
    parser.add_argument("--static-tf", nargs=argparse.REMAINDER)
    args = parser.parse_args()
    if args.rate <= 0 or args.repeats <= 0 or (args.duration is not None and args.duration <= 0):
        parser.error("rate, repeats, and playback duration must be positive")
    if args.dlio_executable and not args.dlio_config:
        parser.error("--dlio-executable requires --dlio-config")
    if args.glim_executable and not args.glim_config:
        parser.error("--glim-executable requires --glim-config")
    prefix = "" if args.dlio_executable or args.glim_executable else subprocess.check_output(
        ["ros2", "pkg", "prefix", args.package], text=True).strip()
    results = [replay(args, sequence, attempt, prefix) for sequence in args.sequence
               for attempt in range(1, args.repeats + 1)]
    return 0 if all(results) else 1


if __name__ == "__main__":
    raise SystemExit(main())
