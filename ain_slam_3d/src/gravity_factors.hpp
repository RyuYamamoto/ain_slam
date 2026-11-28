// Copyright 2026 Ryu Yamamoto
// SPDX-License-Identifier: Apache-2.0

#ifndef AIN_SLAM_3D__GRAVITY_FACTORS_HPP_
#define AIN_SLAM_3D__GRAVITY_FACTORS_HPP_

#include <gtsam/geometry/Pose3.h>
#include <gtsam/geometry/Unit3.h>
#include <gtsam/nonlinear/NonlinearFactorGraph.h>
#include <gtsam/nonlinear/Values.h>

#include <span>

namespace slam
{
struct Keyframe;

bool add_gravity_factors(
  std::span<const Keyframe> keys, std::span<const gtsam::Pose3> confirmed_poses,
  gtsam::NonlinearFactorGraph & graph, gtsam::Values & values);
gtsam::Rot3 gravity_alignment(const gtsam::Values & values);

}  // namespace slam

#endif
