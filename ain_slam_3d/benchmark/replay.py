import argparse
from collections import deque
import json
import os
from pathlib import Path
import re
import signal
import struct
import subprocess
import sys
import time

import yaml

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "ain_lio" / "benchmark"))
from replay import configure_scan_qos, launch, resources, shutdown


def prefix(package):
    return Path(subprocess.check_output(["ros2", "pkg", "prefix", package], text=True).strip())


def play_paced(bag, slam_log, imu_topic="", wheel_topic=""):
    import rclpy
    from rosbag2_py import ConverterOptions, SequentialReader, StorageFilter, StorageOptions
    from ain_lio.msg import LioScan
    from geometry_msgs.msg import PoseStamped
    from nav_msgs.msg import Odometry
    from rclpy.duration import Duration
    from rclpy.qos import DurabilityPolicy, HistoryPolicy, QoSProfile
    from sensor_msgs.msg import Imu
    from tf2_msgs.msg import TFMessage

    rclpy.init()
    node = rclpy.create_node("slam_benchmark_player")
    try:
        scan = node.create_publisher(LioScan, "/lio_scan", 16)
        pose = node.create_publisher(PoseStamped, "/pose_stamped",
                                     QoSProfile(history=HistoryPolicy.KEEP_ALL))
        deadline = time.monotonic() + 10.0
        while scan.get_subscription_count() == 0 or pose.get_subscription_count() < 2:
            if time.monotonic() >= deadline:
                raise TimeoutError("SLAM or the local pose recorder did not subscribe")
            rclpy.spin_once(node, timeout_sec=0.05)
        reader = SequentialReader()
        reader.open(StorageOptions(uri=str(bag), storage_id="mcap"), ConverterOptions())
        available = {topic.name for topic in reader.get_all_topics_and_types()}
        observations = {}
        for topic, kind in ((imu_topic, Imu), (wheel_topic, Odometry), ("/tf_static", TFMessage)):
            if topic in available:
                qos = QoSProfile(depth=10, durability=DurabilityPolicy.TRANSIENT_LOCAL
                                 if topic == "/tf_static" else DurabilityPolicy.VOLATILE)
                observations[topic] = node.create_publisher(kind, topic, qos)
        data_observations = {topic for topic in observations if topic != "/tf_static"}
        deadline = time.monotonic() + 10.0
        while any(observations[topic].get_subscription_count() == 0
                  for topic in data_observations):
            if time.monotonic() >= deadline:
                raise TimeoutError("SLAM did not subscribe to the recorded observations")
            rclpy.spin_once(node, timeout_sec=0.05)
        reader.set_filter(StorageFilter(topics=["/lio_scan", "/pose_stamped", *observations]))
        pending = deque()
        with slam_log.open() as log:
            def consume():
                deadline = time.monotonic() + 15.0
                line = ""
                while time.monotonic() < deadline:
                    line += log.readline()
                    if not line.endswith("\n"):
                        time.sleep(0.002)
                        continue
                    match = re.search(r"slam_scan_processed (\d+)", line)
                    line = ""
                    if match is not None:
                        expected = pending.popleft()
                        if int(match[1]) != expected:
                            raise ValueError(f"expected scan {expected}, observed {match[1]}")
                        return
                raise TimeoutError(f"SLAM did not process scan {pending[0]}")

            last_observation = None
            while reader.has_next():
                topic, data, recorded_ns = reader.read_next()
                if topic == "/pose_stamped":
                    pose.publish(data)
                elif topic in observations:
                    observations[topic].publish(data)
                    if topic in data_observations:
                        last_observation = (recorded_ns, time.monotonic_ns())
                else:
                    if last_observation is not None:
                        sensor_ns, wall_ns = last_observation
                        delay = wall_ns + max(0, recorded_ns - sensor_ns) - time.monotonic_ns()
                        if delay > 0:
                            time.sleep(delay * 1e-9)
                        last_observation = None
                    sec, nanosec = struct.unpack_from("<iI", data, 4)
                    pending.append(sec * 10**9 + nanosec)
                    scan.publish(data)
                    if len(pending) == (1 if data_observations else 4):
                        consume()
            while pending:
                consume()
            if not pose.wait_for_all_acked(Duration(seconds=15)):
                raise TimeoutError("Subscribers did not acknowledge all recorded local poses")
    finally:
        node.destroy_node()
        rclpy.shutdown()
    return 0


def record_final_map(bag, expected_stamp):
    import rclpy
    from rclpy.qos import DurabilityPolicy, QoSProfile
    from rosbag2_py import ConverterOptions, SequentialWriter, StorageOptions, TopicMetadata
    from sensor_msgs.msg import PointCloud2

    rclpy.init()
    node = rclpy.create_node("slam_benchmark_map_recorder")
    received = []

    def receive(data):
        sec, nano = struct.unpack_from("<iI", data, 4)
        if sec * 10**9 + nano == expected_stamp:
            received.append(data)

    try:
        node.create_subscription(PointCloud2, "/global_map", receive,
                                 QoSProfile(depth=1, durability=DurabilityPolicy.TRANSIENT_LOCAL), raw=True)
        deadline = time.monotonic() + 45.
        while not received and time.monotonic() < deadline:
            rclpy.spin_once(node, timeout_sec=.2)
        if not received:
            return 1
        writer = SequentialWriter()
        writer.open(StorageOptions(uri=str(bag), storage_id="mcap", storage_preset_profile="zstd_fast"),
                    ConverterOptions())
        writer.create_topic(TopicMetadata(id=0, name="/global_map", type="sensor_msgs/msg/PointCloud2",
                                          serialization_format="cdr"))
        writer.write("/global_map", received[-1], time.time_ns())
        del writer
        return 0
    finally:
        node.destroy_node()
        rclpy.shutdown()


def recorded_local_poses(bag):
    from rosbag2_py import ConverterOptions, SequentialReader, StorageFilter, StorageOptions

    reader = SequentialReader()
    reader.open(StorageOptions(uri=str(bag), storage_id="mcap"), ConverterOptions())
    reader.set_filter(StorageFilter(topics=["/pose_stamped"]))
    poses = []
    while reader.has_next():
        _, data, _ = reader.read_next()
        poses.append(data)
    return poses


def slam_drained(log, loop_enabled, last_scan=None):
    if last_scan is not None:
        processed = re.findall(r"slam_scan_processed (\d+)", log)
        if not processed or processed[-1] != last_scan:
            return False
    keys = re.findall(r"\bkeyframe (\d+) stamp_ns=(\d+)", log)
    maps = re.findall(r"global_map stamp_ns=(\d+) keys=\d+ [^\n]*loop_revision=(\d+)", log)
    if not keys or not maps:
        return False
    key, stamp = keys[-1]
    if loop_enabled:
        done = re.findall(r"loop_keyframe_done (\d+) backlog=(\d+)", log)
        if not done or done[-1] != (key, "0"):
            return False
        if re.search(r"keyframe [^\n]+ wheel=1", log):
            wheel_done = re.findall(r"wheel_keyframe_done (\d+) backlog=(\d+)", log)
            if not wheel_done or wheel_done[-1] != (key, "0"):
                return False
    requested = re.findall(r"global_refinement_requested candidates=(\d+)", log)
    refined = re.findall(r"global_refinement keys=\d+ candidates=(\d+) inliers=(\d+)", log)
    if requested and (not refined or requested[-1] != refined[-1][0]):
        return False
    pending_map = re.findall(r"global_map_requested stamp_ns=(\d+) loop_revision=(\d+)", log)
    if not pending_map:
        revision = len(re.findall(r"loop_edge [^\n]* result=accepted |global_refinement_applied ", log))
        return maps[-1] == (stamp, str(revision))
    if refined and refined[-1][1] != "0":
        applied = re.findall(r"global_refinement_applied inliers=\d+ candidates=(\d+)", log)
        if not applied or applied[-1] != refined[-1][0]:
            return False
    return maps[-1] == pending_map[-1] and maps[-1][0] == stamp


def run(args):
    from rclpy.expand_topic_name import expand_topic_name

    metadata = yaml.safe_load((args.bag / "metadata.yaml").read_text())["rosbag2_bagfile_information"]
    duration = metadata["duration"]["nanoseconds"] * 1e-9
    args.output.mkdir(parents=True, exist_ok=False)
    quality = args.mode.startswith("replay-")
    enabled = args.mode in ("enabled", "replay-enabled")
    slam = args.mode != "lio"
    with_launch = args.kill_slam_after is not None
    topics = ["/pose_stamped", "/tf"]
    if slam:
        topics += ["/global_path"]
    if with_launch:
        topics += ["/global_map"]
    if args.record_lio_scan:
        topics += ["/lio_scan"]

    lio_prefix = prefix("ain_lio")
    slam_prefix = prefix("ain_slam_3d")
    lio_config = args.lio_config or (
        lio_prefix / "share/ain_lio/config/lidar_inertial_odometry.params.yaml")
    slam_config = args.slam_config or slam_prefix / "share/ain_slam_3d/config/ain_slam_3d.params.yaml"
    imu_orientation = imu_observation = wheel_observation = ""
    if enabled:
        slam_params = yaml.safe_load(slam_config.read_text()).get("/**", {}).get("ros__parameters", {})
        imu_orientation = slam_params.get("imu_orientation_topic", "")
        imu_observation = imu_orientation or args.imu_topic
        wheel_observation = slam_params.get("wheel_odom_topic", "")
    observation_topics = [topic for topic in (imu_observation, wheel_observation) if topic]
    if observation_topics:
        observation_topics.append("/tf_static")
    if args.record_lio_scan:
        topics.extend(dict.fromkeys([args.imu_topic, "/tf_static", *observation_topics]))
    config = args.output / "qos.yaml"
    qos = {
        "/tf_static": {
            "durability": "transient_local", "reliability": "reliable",
            "history": "keep_last", "depth": 10,
        },
        "/lio_scan": {
            "reliability": "reliable", "history": "keep_last", "depth": 32,
        },
        "/pose_stamped": {
            "reliability": "reliable", "history": "keep_all",
        },
    }
    effective_lio_config = lio_config
    if not quality:
        points_topic = expand_topic_name(args.points_topic, "lidar_inertial_odometry", "/")
        parameter, reliability = configure_scan_qos(qos, points_topic)
        params = yaml.safe_load(lio_config.read_text())
        lio_params = params.setdefault("/lidar_inertial_odometry", {}).setdefault("ros__parameters", {})
        lio_params[parameter] = reliability
        effective_lio_config = args.output / "lio.params.yaml"
        effective_lio_config.write_text(yaml.safe_dump(params, sort_keys=False))
    config.write_text(yaml.safe_dump(qos))
    enabled_value = str(enabled).lower()
    lio_log = args.output / ("launch.log" if with_launch else "lio.log")
    processes = {}
    pids = {}
    statuses = {}
    samples = []
    killed = None
    paused = False
    completed = False
    alive_after_drain = {}
    fault_record_ns = None
    try:
        if args.static_tf:
            processes["static_tf"] = launch(
                [prefix("tf2_ros") / "lib/tf2_ros/static_transform_publisher", *args.static_tf],
                args.output / "static_tf.log")
        if with_launch:
            processes["launch"] = launch([
                "ros2", "launch", "ain_slam_3d", "ain_slam_3d.launch.xml",
                f"lio_config_path:={effective_lio_config}", f"slam_config_path:={slam_config}",
                f"base_frame_id:={args.base_frame}", f"points_topic:={args.points_topic}",
                f"imu_topic:={args.imu_topic}", f"loop_closure_enabled:={enabled_value}",
                *([f"imu_orientation_topic:={imu_orientation}"] if imu_orientation else []),
            ], lio_log)
        elif not quality:
            processes["lio"] = launch([
                lio_prefix / "lib/ain_lio/lidar_inertial_odometry_node", "--ros-args",
                "--params-file", effective_lio_config, "-p", "smoother_type:=Fixed Lag",
                "-p", "use_local_coordinates:=true", "-p", f"base_frame_id:={args.base_frame}",
                "-r", f"points_raw:={args.points_topic}", "-r", f"imu_raw:={args.imu_topic}",
                *(["-p", "map_frame_id:=odom", "-p", "publish_tf:=true",
                   "-p", "publish_lio_scan:=true"] if slam else []),
                "--log-level", "lidar_inertial_odometry:=debug",
            ], lio_log)
        if slam and not with_launch:
            processes["slam"] = launch([
                slam_prefix / "lib/ain_slam_3d/ain_slam_3d", "--ros-args",
                "--params-file", slam_config, "-p", f"base_frame_id:={args.base_frame}",
                "-r", f"imu_raw:={args.imu_topic}",
                "-p", f"loop_closure_enabled:={enabled_value}", "--log-level", "ain_slam_3d:=debug",
            ], args.output / "slam.log")
        processes["recorder"] = launch([
            "ros2", "bag", "record", "-s", "mcap", "--storage-preset-profile", "zstd_fast",
            "-o", args.output / "outputs", "--topics", *topics, "--disable-keyboard-controls",
            "--qos-profile-overrides-path", config,
        ], args.output / "recorder.log")
        time.sleep(2)
        player = [
            "ros2", "bag", "play", args.bag, "--rate", args.rate, "--delay", "4",
            "--qos-profile-overrides-path", config, "--disable-keyboard-controls",
            "--wait-for-all-acked", "2000",
            *(["--playback-duration", args.duration] if args.duration is not None else []),
            *(["--topics", "/lio_scan", "/pose_stamped", *observation_topics] if quality else []),
        ]
        if args.pace_scans:
            player = [sys.executable, Path(__file__).resolve(), "pace-recording",
                      args.bag, args.output / "slam.log", imu_observation, wheel_observation]
        processes["player"] = launch(player, args.output / "player.log")
        start = time.monotonic()
        timeout = min(args.duration or duration, duration) / args.rate + 120
        while processes["player"].poll() is None:
            elapsed = time.monotonic() - start
            if elapsed > timeout:
                raise TimeoutError("bag playback did not complete")
            if with_launch:
                for name, pid in re.findall(
                        r"\[(lidar_inertial_odometry_node|ain_slam_3d)-\d+\].*?started with pid \[(\d+)\]",
                        lio_log.read_text()):
                    pids["lio" if name.startswith("lidar_") else "slam"] = int(pid)
                if "slam" in pids and killed is None:
                    if args.pause_slam_after is not None and elapsed >= args.pause_slam_after + 4:
                        if not paused:
                            os.kill(pids["slam"], signal.SIGSTOP)
                            paused = True
                    if elapsed >= args.kill_slam_after + 4:
                        os.kill(pids["slam"], signal.SIGKILL)
                        fault_record_ns = time.time_ns()
                        killed = pids["slam"]
            else:
                pids = {name: processes[name].pid for name in ("lio", "slam") if name in processes}
            samples.append({
                "elapsed_s": elapsed, "record_ns": time.time_ns(),
                **{name: {"pid": pid, **sample} for name, pid in pids.items()
                   if (sample := resources(pid)) is not None},
            })
            time.sleep(1)
        completed = processes["player"].returncode == 0
        time.sleep(min(args.drain, 2.) if quality and not with_launch else args.drain)
        if completed and slam and not with_launch:
            slam_log = args.output / "slam.log"
            deadline = time.monotonic() + args.drain
            finished_updates = 0
            while True:
                log = slam_log.read_text()
                published = [] if quality else re.findall(r"lio_scan_published (\d+)", lio_log.read_text())
                if (quality or published) and slam_drained(
                        log, enabled, published[-1] if published else None):
                    break
                if args.pace_scans:
                    updates = sum(log.count(event) for event in (
                        "loop_keyframe_done ", "wheel_keyframe_done ", "global_refinement keys=",
                        "global_refinement_applied ", "global_map stamp_ns="))
                    if updates > finished_updates:
                        finished_updates = updates
                        deadline = time.monotonic() + args.drain
                if processes["slam"].poll() is not None or time.monotonic() >= deadline:
                    completed = False
                    print("SLAM did not finish its final loop checks and map publication", flush=True)
                    break
                time.sleep(0.1)
        if slam and not with_launch:
            log = (args.output / "slam.log").read_text()
            stamps = re.findall(r"global_map stamp_ns=(\d+)", log)
            statuses["map_recorder"] = (record_final_map(args.output / "global-map", int(stamps[-1]))
                                        if stamps else 1)
            completed &= statuses["map_recorder"] == 0
        alive_after_drain = {name: resources(pid) is not None for name, pid in pids.items()}
        if with_launch:
            alive_after_drain["launch"] = processes["launch"].poll() is None
    finally:
        if paused and killed is None:
            os.kill(pids["slam"], signal.SIGCONT)
        for name in ("player", "map_recorder", "launch", "lio", "slam", "recorder", "static_tf"):
            if name in processes:
                statuses[name] = shutdown(processes[name])
        if completed and args.pace_scans:
            expected = recorded_local_poses(args.bag)
            delivered = recorded_local_poses(args.output / "outputs")
            completed = bool(expected) and delivered == expected
            if not completed:
                print(f"Recorded local poses differ from the input ({len(delivered)}/{len(expected)})",
                      flush=True)
        result = {
            "mode": args.mode, "bag": str(args.bag.resolve()), "bag_duration_s": duration,
            "rate": None if args.pace_scans else args.rate, "pace_scans": args.pace_scans,
            "playback_duration_s": args.duration, "completed": completed,
            "base_frame": args.base_frame, "lio_config": str(lio_config), "slam_config": str(slam_config),
            "static_tf": args.static_tf, "cpu_affinity": sorted(os.sched_getaffinity(0)),
            "pids": pids, "fault_record_ns": fault_record_ns, "killed_pid": killed,
            "statuses": statuses, "alive_after_drain": alive_after_drain, "samples": samples,
        }
        (args.output / "run.json").write_text(json.dumps(result, indent=2) + "\n")
    passed = completed and all(value == 0 for value in statuses.values())
    if with_launch:
        passed &= (killed is not None and alive_after_drain ==
                   {"lio": True, "slam": False, "launch": True})
    else:
        passed &= bool(alive_after_drain) and all(alive_after_drain.values())
    print(f"finished {args.output} result={'pass' if passed else 'fail'}", flush=True)
    return 0 if passed else 1


def main():
    signal.signal(signal.SIGINT, signal.default_int_handler)
    if len(sys.argv) in (4, 6) and sys.argv[1] == "pace-recording":
        return play_paced(Path(sys.argv[2]), Path(sys.argv[3]), *(sys.argv[4:] or ("/imu", "/odom")))
    parser = argparse.ArgumentParser()
    parser.add_argument("mode", choices=("lio", "disabled", "enabled", "replay-disabled", "replay-enabled"))
    parser.add_argument("--bag", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--lio-config", type=Path)
    parser.add_argument("--slam-config", type=Path)
    parser.add_argument("--base-frame", default="os1_imu")
    parser.add_argument("--points-topic", default="/os1_cloud_node/points")
    parser.add_argument("--imu-topic", default="/os1_cloud_node/imu")
    parser.add_argument("--rate", type=float, default=1.0)
    parser.add_argument("--duration", type=float)
    parser.add_argument("--drain", type=float, default=10.0,
                        help="再生終了後の待機秒数。--pace-scans では処理の進捗が途切れた時間を測ります。")
    parser.add_argument("--record-lio-scan", action="store_true")
    parser.add_argument("--pace-scans", action="store_true")
    parser.add_argument("--kill-slam-after", type=float)
    parser.add_argument("--pause-slam-after", type=float)
    parser.add_argument("--static-tf", nargs=argparse.REMAINDER)
    args = parser.parse_args()
    if args.rate <= 0 or args.drain <= 0 or (args.duration is not None and args.duration <= 0):
        parser.error("rate, drain and duration must be positive")
    if args.record_lio_scan and args.mode == "lio":
        parser.error("recording lio_scan requires a SLAM mode")
    if args.pace_scans and (not args.mode.startswith("replay-") or args.duration is not None or
            args.rate != 1.0):
        parser.error("scan pacing replays the entire captured LIO output without a fixed rate")
    if args.kill_slam_after is not None and (
            args.mode not in ("disabled", "enabled") or args.kill_slam_after <= 0):
        parser.error("fault injection requires live SLAM and a positive delay")
    if args.pause_slam_after is not None and (
            args.kill_slam_after is None or not 0 < args.pause_slam_after < args.kill_slam_after):
        parser.error("pause must precede fault injection")
    return run(args)


if __name__ == "__main__":
    raise SystemExit(main())
