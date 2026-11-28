// Copyright 2026 Ryu Yamamoto
// SPDX-License-Identifier: Apache-2.0

#ifndef LIDAR_INERTIAL_ODOMETRY__SENSOR_TYPE_HPP_
#define LIDAR_INERTIAL_ODOMETRY__SENSOR_TYPE_HPP_

#include <Eigen/Core>

#include <pcl/point_cloud.h>
#include <pcl/point_types.h>

#include <cstdint>
#include <memory>
#include <vector>

using PointType = pcl::PointXYZI;
using PointCloud = pcl::PointCloud<PointType>;
using PointCloudPtr = PointCloud::Ptr;
using PointCloudConstPtr = PointCloud::ConstPtr;

namespace sensor_type
{

struct Imu
{
  double stamp{};
  Eigen::Vector3d linear_acceleration{Eigen::Vector3d::Zero()};
  Eigen::Vector3d angular_velocity{Eigen::Vector3d::Zero()};
};

struct WheelVelocity
{
  double stamp;
  Eigen::Vector2d body;
  Eigen::Vector2d sigma;
};

struct Lidar
{
  std::int64_t stamp_ns{};
  std::vector<double> time_offsets;
  std::unique_ptr<PointCloud> raw_points;
};

struct Pose
{
  double stamp{};
  Eigen::Matrix4d pose{Eigen::Matrix4d::Identity()};
};

}  // namespace sensor_type

#endif
