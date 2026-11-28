// Copyright 2026 Ryu Yamamoto
// SPDX-License-Identifier: Apache-2.0

#ifndef AIN_SLAM_3D__GLOBAL_MAP_HPP_
#define AIN_SLAM_3D__GLOBAL_MAP_HPP_

#include "pose_graph.hpp"

namespace slam
{

class GlobalMap
{
public:
  static Cloud build(
    const std::vector<Keyframe> & keyframes, const std::vector<gtsam::Pose3> & poses,
    double voxel_size, std::size_t max_voxels);
};

}  // namespace slam

#endif
