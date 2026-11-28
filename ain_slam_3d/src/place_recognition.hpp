// SPDX-License-Identifier: Apache-2.0

#ifndef AIN_SLAM_3D__PLACE_RECOGNITION_HPP_
#define AIN_SLAM_3D__PLACE_RECOGNITION_HPP_

#include "pose_graph.hpp"

#include <opencv2/core.hpp>

namespace slam
{

class PlaceRecognition
{
public:
  struct Candidate
  {
    std::size_t target;
    gtsam::Pose3 initial;
    double correlation;
  };

  void add_keyframes(const std::vector<Keyframe> & keys);
  std::vector<Candidate> find(
    const std::vector<Keyframe> & keys, const std::vector<std::size_t> & eligible) const;
  Cloud::Ptr submap(const std::vector<Keyframe> & keys, std::size_t key) const;

private:
  struct Place
  {
    std::size_t begin;
    gtsam::Pose3 odom_pose;
    cv::Mat image;
    cv::Mat spectrum;
    Eigen::VectorXf descriptor;
  };

  std::vector<Place> places_;
};

}  // namespace slam

#endif
