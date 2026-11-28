// Copyright 2026 Ryu Yamamoto
// SPDX-License-Identifier: Apache-2.0

#ifndef AIN_SLAM_3D__GRAVITY_OBSERVATION_HPP_
#define AIN_SLAM_3D__GRAVITY_OBSERVATION_HPP_

#include <gtsam/geometry/Pose3.h>
#include <pcl/point_cloud.h>
#include <pcl/point_types.h>

#include <cstdint>
#include <deque>
#include <optional>
#include <span>
#include <utility>

namespace slam
{

using AccelerationSample = std::pair<std::int64_t, gtsam::Vector3>;

struct GravityObservation
{
  gtsam::Vector3 specific_force;
  gtsam::Matrix33 bias_rotation;
};

struct WallDirection
{
  gtsam::Vector3 up_in_base;
  double sigma_rad;
};

std::optional<WallDirection> up_from_walls(
  const pcl::PointCloud<pcl::PointXYZI> & cloud, const gtsam::Rot3 & odom_from_base);

class GravityWindow
{
public:
  void add(
    std::int64_t stamp_ns, const gtsam::Pose3 & pose, const gtsam::Vector3 & imu_in_base,
    std::span<const AccelerationSample> acceleration);
  std::optional<GravityObservation> take();

private:
  struct Frame
  {
    std::int64_t stamp_ns;
    gtsam::Pose3 pose;
    gtsam::Vector3 imu_position;
    gtsam::Vector3 force;
    gtsam::Matrix33 rotation;
  };
  std::deque<Frame> frames_;
};

}  // namespace slam

#endif
