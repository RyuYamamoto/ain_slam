import os
from pathlib import Path
import subprocess
import time

import numpy as np
import rclpy
from ain_lio.msg import LioScan
from nav_msgs.msg import Path as RosPath
from rclpy.qos import DurabilityPolicy, QoSProfile
from scipy.spatial.transform import Rotation
from sensor_msgs.msg import Imu, PointField
from sensor_msgs_py.point_cloud2 import create_cloud


def scans_on_slope():
    world = []
    for i in range(31):
        for j in range(23):
            x, y = 0.18 * i - 2, 0.18 * j - 2
            world.extend(((x, y, -1), (-2, x, y + 1), (x, 3, y + 0.5)))
            if i < 12 and j < 18:
                world.append((0.45, y, x + 2.8))
    scene = np.array(world)
    fields = [PointField(name=name, offset=4 * i, datatype=PointField.FLOAT32, count=1)
              for i, name in enumerate(('x', 'y', 'z', 'intensity'))]
    slope = Rotation.from_euler('y', -8, degrees=True)
    revisit_tilt = Rotation.from_euler('y', -5, degrees=True)
    odometry = [(0, 0, 0), (10, 0, 0), (14, 10, 1), (0, 12, 2),
                (0.45, 0.12, 0.09), (1.55, 0.52, 0.17)]
    viewpoints = odometry[:4] + [(0.15, 0, 0.05), (1.25, 0.4, 0.13)]
    for i, ((x, y, yaw), (sx, sy, syaw)) in enumerate(zip(odometry, viewpoints)):
        scan = LioScan()
        scan.header.frame_id = 'odom'
        scan.header.stamp.sec = 100 + i * 11
        pos, quat = scan.pose.position, scan.pose.orientation
        pos.x, pos.y, pos.z = slope.apply([x, y, 0])
        quat.x, quat.y, quat.z, quat.w = (slope * Rotation.from_euler('z', yaw)).as_quat()
        points = Rotation.from_euler('z', syaw).inv().apply(scene - [sx, sy, 0])
        if i >= 4:
            points = revisit_tilt.apply(points)
        header = scan.deskew_scan.header
        header.stamp = scan.header.stamp
        header.frame_id = 'base_link'
        cloud = np.c_[points, np.zeros(len(points))].astype('f4')
        scan.deskew_scan = create_cloud(header, fields, cloud)
        yield scan


def up_in_base(pose):
    q = pose.orientation
    return Rotation.from_quat([q.x, q.y, q.z, q.w]).inv().apply([0, 0, 1])


def test_lio_gravity_limits_loop_tilt_on_a_slope():
    scans = list(scans_on_slope())
    config = Path(__file__).resolve().parents[1] / 'config/ain_slam_3d.params.yaml'
    rclpy.init()
    node = rclpy.create_node('test_lio_gravity')
    pub = node.create_publisher(LioScan, 'lio_scan', 10)
    paths = []
    node.create_subscription(RosPath, 'global_path', paths.append,
                             QoSProfile(depth=1, durability=DurabilityPolicy.TRANSIENT_LOCAL))
    proc = subprocess.Popen([os.environ['SLAM_EXECUTABLE'], '--ros-args', '--params-file', str(config),
                             '-p', 'map_publish_period_s:=0.05'])
    try:
        deadline = time.monotonic() + 15
        while not pub.get_subscription_count():
            assert proc.poll() is None and time.monotonic() < deadline
            rclpy.spin_once(node, timeout_sec=0.05)
        for scan in scans:
            pub.publish(scan)
        while not (paths and len(paths[-1].poses) == len(scans) and
                   paths[-1].poses[-1].pose.position.x < scans[-1].pose.position.x - 0.15):
            assert proc.poll() is None and time.monotonic() < deadline, 'expected a closed loop'
            rclpy.spin_once(node, timeout_sec=0.05)
        for local, corrected in zip(scans[1:4], paths[-1].poses[1:4]):
            dot = np.dot(up_in_base(local.pose), up_in_base(corrected.pose))
            assert np.rad2deg(np.arccos(np.clip(dot, -1, 1))) < 0.3
            assert abs(corrected.pose.position.z - local.pose.position.z) < 0.06
    finally:
        proc.terminate()
        proc.wait(timeout=10)
        node.destroy_node()
        rclpy.shutdown()


def test_raw_imu_identity_does_not_supply_absolute_attitude():
    config = Path(__file__).resolve().parents[1] / "config/ain_slam_3d.params.yaml"
    rclpy.init()
    node = rclpy.create_node("test_raw_imu")
    pub = node.create_publisher(Imu, "imu_raw", 32)
    scans = node.create_publisher(LioScan, "lio_scan", 10)
    proc = subprocess.Popen([os.environ["SLAM_EXECUTABLE"], "--ros-args", "--params-file", str(config)],
                            stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
    try:
        deadline = time.monotonic() + 10
        while not (pub.get_subscription_count() and scans.get_subscription_count()):
            assert proc.poll() is None and time.monotonic() < deadline
            rclpy.spin_once(node, timeout_sec=.02)
        imu = Imu()
        imu.header.frame_id = "base_link"
        imu.orientation.w = 1.
        imu.linear_acceleration.z = 9.80665
        scan = next(scans_on_slope())
        for i in range(52):
            imu.header.stamp.sec, imu.header.stamp.nanosec = divmod(100_000_000_000 + i * 100_000_000, 10**9)
            scan.header.stamp = scan.deskew_scan.header.stamp = imu.header.stamp
            scan.pose.position.x += 1.1
            scans.publish(scan)
            time.sleep(.005)
            pub.publish(imu)
            time.sleep(.005)
        time.sleep(.3)
    finally:
        proc.terminate()
        log, _ = proc.communicate(timeout=10)
        node.destroy_node()
        rclpy.shutdown()
    assert "attitude=0 wheel=0 gravity=1" in log
    assert "attitude=1" not in log
