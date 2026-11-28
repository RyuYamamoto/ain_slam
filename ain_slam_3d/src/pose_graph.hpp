// Copyright 2026 Ryu Yamamoto
// SPDX-License-Identifier: Apache-2.0

#ifndef AIN_SLAM_3D__POSE_GRAPH_HPP_
#define AIN_SLAM_3D__POSE_GRAPH_HPP_

#include "gravity_observation.hpp"

#include <gtsam/geometry/Pose3.h>
#include <gtsam/nonlinear/ISAM2.h>
#include <pcl/point_cloud.h>
#include <pcl/point_types.h>

#include <cstdint>
#include <optional>
#include <span>
#include <string>
#include <vector>

namespace slam
{

using Point = pcl::PointXYZI;
using Cloud = pcl::PointCloud<Point>;

struct Keyframe
{
  std::int64_t stamp_ns;
  gtsam::Pose3 odom_pose;
  Cloud::ConstPtr cloud;
  double distance;
  std::optional<gtsam::Vector3> up_in_base{};
  std::optional<gtsam::Pose3> wheel_pose{};
  std::optional<GravityObservation> gravity{};
  std::optional<WallDirection> wall{};
};

struct LoopConstraint
{
  std::size_t target;
  std::size_t source;
  gtsam::Pose3 relative_pose;
  gtsam::Matrix66 information;
  bool provisional{};
};

class PoseGraph
{
public:
  struct Refinement
  {
    std::vector<gtsam::Pose3> poses;
    std::size_t inliers{};
    std::size_t candidates{};
  };

  bool needs_keyframe(
    const gtsam::Pose3 & pose, double translation_threshold, double rotation_threshold) const;
  void add_keyframe(
    std::int64_t stamp_ns, const gtsam::Pose3 & pose, Cloud::ConstPtr cloud,
    std::optional<gtsam::Vector3> up_in_base = std::nullopt,
    std::optional<gtsam::Pose3> wheel_pose = std::nullopt,
    std::optional<GravityObservation> gravity = std::nullopt,
    std::optional<WallDirection> wall = std::nullopt);
  std::string add_loop(const LoopConstraint & loop);
  static std::optional<Refinement> refine(
    std::span<const Keyframe> keys, std::span<const LoopConstraint> loops,
    std::span<const gtsam::Pose3> confirmed_poses = {},
    const gtsam::NonlinearFactorGraph & local_scans = {});

  const auto & keyframes() const {return keyframes_;}
  const auto & poses() const {return poses_;}
  const auto & map_poses() const {return provisional_ ? provisional_poses_ : poses_;}
  const auto & odometry_edges() const {return odometry_edges_;}
  gtsam::Pose3 correction() const;

private:
  bool loop_consistent_with_odometry(const LoopConstraint & loop) const;
  gtsam::Pose3 correction_for(const std::vector<gtsam::Pose3> & poses) const;
  std::vector<gtsam::Pose3> optimize_loop(
    gtsam::ISAM2 & solver, const gtsam::NonlinearFactorGraph & update,
    const LoopConstraint & loop, const std::vector<gtsam::Pose3> & before) const;

  gtsam::ISAM2 isam_;
  gtsam::NonlinearFactorGraph factors_;
  std::vector<Keyframe> keyframes_;
  std::vector<gtsam::Pose3> poses_;
  std::vector<gtsam::Pose3> odometry_edges_;
  bool has_attitude_observations_{};
  bool has_confirmed_loop_{};
  std::optional<gtsam::ISAM2> provisional_;
  std::vector<gtsam::Pose3> provisional_poses_;
};

}  // namespace slam

#endif
