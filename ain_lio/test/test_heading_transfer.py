import numpy as np
import pytest
from scipy.spatial.transform import Rotation

import heading_transfer


def test_heading_rotates_body_steps_at_their_start_without_copying_reference_positions():
    stamps = [1583836592282686208 + i for i in range(3)]
    tilt = Rotation.from_euler("xy", [17, -30], degrees=True)
    yaw = Rotation.from_euler("z", [0, 90, 180], degrees=True)
    local = {t: np.r_[2 + i, 3, 4, tilt.as_quat()] for i, t in enumerate(stamps)}
    reference = {t: np.r_[99, 99, 99, (yaw[i] * tilt).as_quat()]
                 for i, t in reversed(list(enumerate(stamps)))}
    times, result = heading_transfer.transfer_heading(local, reference)
    np.testing.assert_array_equal(times, stamps)
    np.testing.assert_allclose(result[:, :3], [[2, 3, 4], [3, 3, 4], [3, 4, 4]])
    error = (yaw * tilt).inv() * Rotation.from_quat(result[:, 3:])
    np.testing.assert_allclose(error.magnitude(), 0., atol=1e-14)


def test_a_change_in_reference_tilt_does_not_change_local_motion():
    local = {i: np.r_[i, 0, 0, 0, 0, 0, 1] for i in range(2)}
    reference = {i: np.r_[0, 0, 0, Rotation.from_euler("x", i).as_quat()] for i in local}
    _, result = heading_transfer.transfer_heading(local, reference)
    np.testing.assert_allclose(result, list(local.values()))


def test_one_nanosecond_mismatch_is_not_interpolated():
    t = 1583836592282686208
    with pytest.raises(ValueError, match="identical timestamps"):
        heading_transfer.transfer_heading({t: None, t + 2: None}, {t: None, t + 3: None})


def test_opposite_gravity_directions_are_rejected():
    local = {i: [0, 0, 0, 0, 0, 0, 1] for i in range(2)}
    reference = {i: [0, 0, 0, 1, 0, 0, 0] for i in local}
    with pytest.raises(ValueError, match="undefined"):
        heading_transfer.transfer_heading(local, reference)


def test_shared_gaps_are_reported_and_excluded_from_body_step_differences():
    stamps = np.array([1, 2, 4])
    local = np.array([[t, 0, 0, 0, 0, 0, 1] for t in stamps])
    reference = local.copy()
    reference[2, 0] = 100
    result = heading_transfer.motion_diagnostics([0, 1, 2, 3, 4], stamps, local, reference)
    assert result["missing_after_first_pose"] == 1
    assert result["gaps"] == [{"first_missing_ns": 3, "recovered_ns": 4, "duration_ns": 1}]
    assert result["max_pose_interval_ns"] == 2
    assert result["consecutive_pairs"] == 1
    assert result["body_step_difference_rmse_m"] == 0


def test_stationary_initial_motion_cannot_establish_corridor_heading(tmp_path):
    path = tmp_path / "truth.txt"
    path.write_text("0 0 0\n1 1 0\n2 2 0\n")
    poses = {t * 10**9: [0., 0.] for t in range(3)}
    with pytest.raises(ValueError, match="cannot determine heading"):
        heading_transfer.corridor_errors(list(poses), poses, path)


def test_corridor_alignment_reports_the_spread_of_a_straight_trajectory(tmp_path):
    path = tmp_path / "truth.txt"
    path.write_text("0 0 0\n1 1 0\n2 2 0\n")
    poses = {t * 10**9: [0., t] for t in range(3)}
    metrics, _, _ = heading_transfer.corridor_errors(list(poses), poses, path)
    assert metrics["initial_alignment"]["heading_strength_m2"] == pytest.approx(2 / 3)
    assert metrics["lateral_m"]["p95"] == pytest.approx(0.)


@pytest.mark.parametrize("change", [
    {"complete_replay": False}, {"imu_stamps_match": None}, {"imu_stamps_match": False},
    {"duplicate_recorded_stamps": 1}, {"output_not_input": [2]}, {"pose_origin": "lidar"},
    {"duration": 2}, {"sequence": "06"},
])
def test_unverified_or_incompatible_replays_are_rejected(monkeypatch, change):
    run = dict(package="ain_lio", sequence="01", complete_replay=True, imu_stamps_match=True,
               duplicate_recorded_stamps=0, output_not_input=[], duration=None)
    monkeypatch.setattr(heading_transfer, "collect", lambda *args: (run | change, {}, [], {}))
    with pytest.raises(ValueError, match="timestamp-verified"):
        heading_transfer.read_run("run", "01", [], [])
