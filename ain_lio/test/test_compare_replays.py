import json

from geometry_msgs.msg import PoseStamped
import pytest
from rclpy.serialization import serialize_message
from sensor_msgs.msg import Imu

import compare_replays


@pytest.mark.parametrize("sequence, topic", [
    ("01", "/os1_cloud_node/imu"), ("subt", "/imu/data"), ("aggressive", "/robot/imu"),
])
def test_imu_reference_uses_sensor_header_instead_of_bag_time(monkeypatch, tmp_path, sequence, topic):
    sample = Imu()
    sample.header.stamp.sec = 1594369409
    sample.header.stamp.nanosec = 623263745
    calls = []

    def read_bag(path, topics):
        calls.append((path, topics))
        return [(topic, serialize_message(sample), 100)]

    monkeypatch.setattr(compare_replays, "read_bag", read_bag)
    assert compare_replays.imu_stamps(tmp_path, sequence) == [1594369409623263745]
    assert calls == [(tmp_path, [topic])]


@pytest.fixture
def replay(tmp_path, monkeypatch):
    pose = PoseStamped()
    pose.header.stamp.sec = 1
    pose.pose.orientation.w = 1.0
    records = [("/pose_stamped", serialize_message(pose), 0)]

    def collect(tail, duration=None, headers=(10**9, 2 * 10**9), imu=None, copies=1, extra_stamp=None):
        outputs = records * copies
        if extra_stamp is not None:
            pose.header.stamp.sec = extra_stamp
            outputs.append(("/pose_stamped", serialize_message(pose), 0))
        monkeypatch.setattr(compare_replays, "read_bag", lambda directory, topics: outputs)
        (tmp_path / "run.json").write_text(json.dumps({
            "player": 0, "lio": 0, "recorder": 0, "lio_alive_after_drain": True,
            "duration": duration, "samples": [], "package": "ain_lio",
        }))
        (tmp_path / "lio.log").write_text(
            ("imu_header 123\n" if imu is None else "") +
            "[1.0] [lio]: accepted 1 0\n"
            "scan_processing 1000000000 steady_ns=1 imu_samples=21 queued=0\n"
            "[1.1] [lio]: published 1 0\n"
            "[2.0] [lio]: accepted 2 0\n" + tail)
        return compare_replays.collect(tmp_path, headers, None, [123] if imu is None else imu)[0]

    return collect


def test_unprocessed_tail_excludes_run_from_common_timestamps(replay):
    run = replay("")
    assert run["queue_after_drain"] == 1
    assert not run["complete_replay"]


def test_processing_start_is_not_proof_of_completion(replay):
    run = replay("scan_processing 2000000000 steady_ns=2 imu_samples=21 queued=0\n")
    assert run["queue_after_drain"] == 1
    assert not run["complete_replay"]


@pytest.mark.parametrize("reason", [
    "IMU gap: relocalization failed at 2000000000; withholding odometry",
    "IMU-only fixed lag update failed at 2000000000: invalid posterior",
    "IMU-only publish interval exceeded at 2000000000; withholding odometry",
])
def test_withheld_pose_is_a_completed_scan_with_a_gap(replay, reason):
    run = replay(f"scan_processing 2000000000 steady_ns=2 imu_samples=21 queued=0\n{reason}\n")
    assert run["queue_after_drain"] == 0
    assert run["unpublished_after_initialization"] == [2 * 10**9]
    assert run["complete_replay"]


def test_imu_gap_remains_visible_in_completed_replay(replay):
    run = replay("IMU gap inside LiDAR scan 2000000000\n")
    assert run["unpublished_after_initialization"] == [2 * 10**9]
    assert run["queue_after_drain"] == 0
    assert run["complete_replay"]


def test_lidar_overflow_is_not_an_intentional_imu_gap(replay):
    run = replay("LiDAR buffer full, dropping 2000000000\n")
    assert run["queue_after_drain"] == 0
    assert not run["complete_replay"]


@pytest.mark.parametrize("duration, complete", [(None, False), (1.5, True)])
def test_only_a_full_replay_requires_all_bag_inputs(replay, duration, complete):
    run = replay("IMU gap inside LiDAR scan 2000000000\n", duration, [10**9, 2 * 10**9, 3 * 10**9])
    assert run["input_not_accepted"] == [3 * 10**9]
    assert run["complete_replay"] is complete


def test_unpublished_pose_does_not_fill_a_withheld_interval(replay):
    run = replay("scan_processing 2000000000 steady_ns=2 imu_samples=21 queued=0\n"
                 "IMU gap: relocalization failed at 2000000000; withholding odometry\n",
                 extra_stamp=2)
    assert run["unexpected_poses"] == [2 * 10**9]
    assert not run["complete_replay"]


def test_duplicate_pose_records_exclude_the_replay(replay):
    run = replay("IMU gap inside LiDAR scan 2000000000\n", copies=2)
    assert run["duplicate_recorded_stamps"] == 1
    assert not run["complete_replay"]


def test_pose_outside_input_timestamps_excludes_the_replay(replay):
    run = replay("IMU gap inside LiDAR scan 2000000000\n", headers=[2 * 10**9])
    assert run["output_not_input"] == [10**9]
    assert not run["complete_replay"]


def test_missing_pose_recording_excludes_run_even_when_queue_is_empty(replay):
    run = replay("scan_processing 2000000000 steady_ns=2 imu_samples=21 queued=0\n"
                 "[2.1] [lio]: published 2 0\n")
    assert run["recording_gaps"] == [2 * 10**9]
    assert run["queue_after_drain"] == 0
    assert not run["complete_replay"]


@pytest.mark.parametrize("offsets, match", [([0, 1], True), ([], False), ([0], False), ([1, 0], False)])
def test_full_replay_checks_imu_order_at_nanosecond_resolution(replay, offsets, match):
    start = 1594369409623263744
    log = "IMU gap inside LiDAR scan 2000000000\n"
    log += "".join(f"[1.0] [lio]: imu_header {start + delta}\n" for delta in offsets)
    run = replay(log, imu=[start, start + 1])
    assert run["imu_stamps_match"] is match
    assert run["complete_replay"] is match


def test_legacy_imu_headers_are_compared_only_for_full_replay(replay):
    log = "imu_header 100\nIMU gap inside LiDAR scan 2000000000\n"
    assert replay(log, imu=[100])["imu_stamps_match"] is True
    assert replay(log, duration=1.5, imu=[100, 101])["imu_stamps_match"] is None
