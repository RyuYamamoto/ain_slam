# ain_slam

LiDAR–inertial odometry and 3D SLAM for ROS 2 Jazzy.

[![Camera footage and a height-colored LiDAR map of the same archway at Newer College](docs/demos/newer-college-camera.gif)](docs/demos/newer-college-camera.mp4)

[Newer College 01 (60 s)](docs/demos/newer-college-camera.mp4) pairs camera footage (left) with a dense LiDAR map colored by height (right). The map was rendered offline from matching viewpoints along the `ain_lio` trajectory. The camera is for comparison only. [Data and license](docs/demos/NOTICE)

## Build

Put [fast_gicp for ROS 2](https://github.com/RyuYamamoto/fast_gicp/tree/ros2-humble) in the same workspace or source an underlay that provides it. Run the following from the workspace root.

```bash
source /opt/ros/jazzy/setup.bash
rosdep install --from-paths src --ignore-src -y
colcon build --packages-up-to ain_slam_3d --parallel-workers 2 --cmake-args -DCMAKE_BUILD_TYPE=Release
source install/setup.bash
```

Use `--packages-up-to ain_lio` to build odometry without SLAM.

## ain_lio

[`ain_lio`](ain_lio) estimates local motion by jointly optimizing point-to-plane LiDAR residuals and preintegrated IMU measurements in a fixed-lag window.

```bash
ros2 launch ain_lio lidar_inertial_odometry.launch.xml
```

Set the [sensor topic remaps](ain_lio/launch/lidar_inertial_odometry.launch.xml) and publish the static transforms from `base_frame_id` to the sensor frames. See the [LIO configuration](ain_lio/config/lidar_inertial_odometry.params.yaml).

[Use LIO in a standalone C++ application](ain_lio/examples/standalone/README.md)

### Odometry demos

Each one-minute video pairs six camera clips (left) with a height-colored LiDAR map rendered from the same viewpoints (right). The final six seconds show the full estimated trajectory in green. Only LiDAR and IMU data were used for odometry. [Data and licenses](docs/demos/NOTICE)

#### Newer College 01

[![Camera and LiDAR views of Newer College, followed by the estimated route](docs/demos/newer-college.gif)](docs/demos/newer-college.mp4)

In an earlier replay at 2× input speed, LIO published no pose for 50 scans after initialization.

#### SubT-MRS Long Corridor

[![Camera and LiDAR views of the corridor, followed by the estimated route](docs/demos/long-corridor.gif)](docs/demos/long-corridor.mp4)

LiDAR constraints are weak along the corridor axis. Fixed Lag uses parallel walls
to constrain heading by default when both sides are consistently observed and
agree with the IMU. Set `use_parallel_wall_heading: false` to disable it.
The earlier ROS 2 replay retained up to 512 keyframes for revisits, which increased memory use.

<details>
<summary>ROS 2 settings for the earlier corridor replay</summary>

```yaml
use_parallel_wall_heading: true
max_keyframe_history: 512
point_to_plane_min_information_ratio: 0.03
use_incremental_voxel_map: true
```

</details>

## ain_slam_3d

[`ain_slam_3d`](ain_slam_3d) matches point clouds to close loops in the global pose graph. It publishes `global_map`, `global_path`, and `map → odom`. `ain_lio` publishes `odom → base_link`.

```bash
ros2 launch ain_slam_3d ain_slam_3d.launch.xml
```

Set `points_topic` and `imu_topic` for your sensors. Disable loop closure with `loop_closure_enabled:=false`. Map resolution defaults to 20 cm in the [SLAM configuration](ain_slam_3d/config/ain_slam_3d.params.yaml).

### Tsukuba Challenge 2018 replay

```bash
ros2 launch ain_slam_3d ain_slam_3d.launch.xml \
  points_topic:=/scan3d imu_topic:=/imu imu_orientation_topic:=/imu \
  wheel_odom_topic:=/odom wheel_speed_stddev:=0.02 base_frame_id:=base_link use_sim_time:=true
```

Run `ros2 bag play "$BAG" --clock` in a second terminal. Restart both nodes before rewinding the bag.

### SLAM demo — Newer College 01

[![Top-down RViz view of the corrected map, trajectory, and loop constraints](docs/demos/slam-newer-college.jpg)](docs/demos/slam-newer-college.mp4)

Green lines mark accepted loop closures.

```bash
ros2 launch ain_slam_3d newer_college.launch.py bag:=/path/to/ros2_bag
```

Use the original `/os1_cloud_node` topics and `/tf_static`. Pass `rviz:=false` for headless replay.

## Benchmark

To compare loop closure on and off, use the full Newer College 01 MCAP bag. Place `ground_truth/registered_poses.csv` beside the bag directory.

```bash
bash ain_slam_3d/benchmark/newer_college.sh "$BAG" "$OUT"
```

Results are in `$OUT/comparison`. The benchmark requires NumPy, SciPy, Matplotlib, PyYAML, and the ROS 2 Python modules.

[`ain_core`](ain_core) provides the shared point-to-plane factors and fixed-lag solver.
