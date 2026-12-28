# Run LIO from C++

[The example](main.cpp) feeds stationary IMU samples and three scans of perpendicular planes to the estimator. It prints the timestamp and transform of the first estimate. Expect `100200000000 ns` and an identity transform up to floating-point error.

## Build the example

[Build and install ain_lio](../../../README.md#build) with colcon first. Set `WS` to the absolute path of your workspace, then run the following from the repository root.

```bash
source "$WS/install/setup.bash"
cmake -S ain_lio/examples/standalone -B build/standalone \
  -DCMAKE_PREFIX_PATH="$WS/install/ain_lio" -DCMAKE_BUILD_TYPE=Release
cmake --build build/standalone
./build/standalone/standalone_lio
```

With `--merge-install`, use `$WS/install` as the prefix. Building the package requires ament and ROS development tools. The application runs without a ROS node or executor. The dynamic loader must be able to find ain_core, fast_gicp, GTSAM and their dependencies.

## Link an application

```cmake
find_package(ain_lio_core REQUIRED CONFIG)
target_link_libraries(my_app PRIVATE ain_lio::core)
```

The target provides the [public header](../../include/lidar_inertial_odometry/lidar_inertial_odometry.hpp), C++20, Eigen and PCL requirements. Use this target in ROS applications that call the estimator directly. On Jazzy, `ament_target_dependencies(my_app ain_lio)` alone selects the message targets and omits the estimator headers.

## Input and output

- Value-initialize `AinLio::LioConfig config{}` and set the fields for your estimator. The example uses `FixedLag`. The C++ API takes angles in radians. The ROS node converts fields expressed in degrees in the [sample configuration](../../config/lidar_inertial_odometry.params.yaml). Set the scan voxel size and vehicle crop bounds before the first scan.
- Transform LiDAR and IMU measurements into the same body frame. Use meters, acceleration including gravity in m/s², and angular velocity in rad/s. Set `is_dense = false` if coordinates can contain NaNs or infinities so PCL can exclude invalid points during voxelization.
- Pass `true` as the second constructor argument to initialize orientation from a stationary IMU. Otherwise, provide an initial pose with `insert_initial_pose`.
- Use one clock. Pass integer nanoseconds for the scan reference time and seconds for IMU timestamps. Insert IMU samples in timestamp order and cover both ends of each scan.
- Supply one offset in seconds per point, relative to the scan reference time, in point order. An empty offset vector disables per-point deskew. `insert_points` takes ownership of the cloud. It throws `std::invalid_argument` for a missing or empty cloud, mismatched offset count or non-finite offsets.
- Call `process` from one thread. It can return no estimate during initialization or while waiting for IMU samples or an asynchronous map update. Use `process(&consumed)` to see whether it consumed a scan. The example waits on a semaphore with a deadline. Notifications can arrive concurrently from the input and map threads. Keep the callback target alive until the estimator is destroyed, synchronize access and prevent exceptions from escaping.
- `Result::pose` transforms the body frame into the map frame. `deskew_scan` is in the body frame at the scan reference time. Covariance is optional. `imu_only` indicates propagation without a successful map match.
