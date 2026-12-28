// Copyright 2026 Ryu Yamamoto
// SPDX-License-Identifier: Apache-2.0

#ifndef LIDAR_INERTIAL_ODOMETRY__LIDAR_INERTIAL_ODOMETRY_HPP_
#define LIDAR_INERTIAL_ODOMETRY__LIDAR_INERTIAL_ODOMETRY_HPP_

#include "lidar_inertial_odometry/sensor_type.hpp"

#include <cstdint>
#include <functional>
#include <memory>
#include <numbers>
#include <optional>

class AinLio
{
public:
  enum class SmootherType {FactorGraph, GtsamFixedLag, FixedLag};

  struct LioConfig
  {
    double max_correspondence_distance;
    double transformation_epsilon;
    int correspondence_randomness;
    double resolution;
    int max_iteration;
    int omp_num_thread;

    double translation_threshold;
    double rotation_threshold;
    double voxel_map_resolution;
    int max_submap_size;
    int max_keyframe_history{0};
    bool use_incremental_voxel_map{false};

    double gravity;
    double imu_calibration_time;
    double imu_calibration_max_angular_velocity{0.12};
    double imu_calibration_max_acceleration_deviation{0.75};
    double imu_calibration_max_acceleration_stddev{0.4};
    double max_imu_gap{0.03};
    double max_pose_correction_translation{0.5};
    double max_pose_correction_rotation{std::numbers::pi / 12.0};
    SmootherType smoother_type{SmootherType::FactorGraph};
    double point_to_plane_min_information{1.0};
    double point_to_plane_min_information_ratio{0.03};
    bool point_to_plane_balance_support{false};
    bool use_parallel_wall_heading{true};
    int voxel_history_capacity{0};
    bool compensate_imu_rotation{false};
  };

  struct Result
  {
    std::int64_t stamp_ns;
    std::int64_t map_stamp_ns;
    Eigen::Matrix4d pose;
    std::optional<Eigen::Matrix<double, 6, 6>> covariance;
    PointCloudConstPtr deskew_scan;
    bool imu_only{};
  };

  AinLio(
    const LioConfig & config, bool use_local_coordinates, bool log_timing = false,
    std::function<void()> before_map_build = {}, std::function<void()> notify_work = {});
  ~AinLio();

  void set_scan_voxel_size(double voxel_size);
  void set_crop_area(const Eigen::Vector4f & min, const Eigen::Vector4f & max);
  void insert_points(sensor_type::Lidar points);
  void insert_imu(const sensor_type::Imu & imu);
  void insert_wheel_velocity(const sensor_type::WheelVelocity & velocity);
  void insert_initial_pose(const sensor_type::Pose & pose);
  std::optional<Result> process(bool * consumed = nullptr);

private:
  class Impl;
  std::unique_ptr<Impl> impl_;
};

#endif
