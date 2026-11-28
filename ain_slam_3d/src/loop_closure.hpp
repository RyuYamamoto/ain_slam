// Copyright 2026 Ryu Yamamoto
// SPDX-License-Identifier: Apache-2.0

#ifndef AIN_SLAM_3D__LOOP_CLOSURE_HPP_
#define AIN_SLAM_3D__LOOP_CLOSURE_HPP_

#include "place_recognition.hpp"

#include <ain_core/point_to_plane.hpp>
#include <boost/container_hash/hash.hpp>

#include <array>
#include <chrono>
#include <optional>
#include <span>
#include <unordered_map>

namespace slam
{

class LocalScanMatching
{
public:
  gtsam::NonlinearFactorGraph factors(
    std::span<const Keyframe> keys, std::span<const gtsam::Pose3> confirmed);

private:
  struct Match
  {
    std::size_t target;
    std::size_t source;
    lio::PointToPlaneFactor planes;
  };

  std::size_t processed_{};
  std::vector<Match> matches_;
};

class LoopClosure
{
public:
  struct Config
  {
    double radius{8.0};
    double min_travel{25.0};
    std::chrono::nanoseconds min_age{std::chrono::seconds(20)};
  };

  struct Attempt
  {
    std::size_t target;
    std::string reason;
    double overlap{};
    double rmse{};
    double alignment_ms{};
    double place_correlation{};
  };

  struct Result
  {
    std::vector<Attempt> attempts;
    std::optional<LoopConstraint> constraint;
  };

  explicit LoopClosure(Config config);
  Result detect(const std::vector<Keyframe> & keys, const std::vector<gtsam::Pose3> & poses);
  Result detect_revisit(const std::vector<Keyframe> & keys, const std::vector<gtsam::Pose3> & poses);
  Result verify_revisit(
    std::span<const Keyframe> keys, std::size_t target, std::size_t source,
    const gtsam::Pose3 & initial) const;
  void accept(const LoopConstraint & loop);

private:
  using Voxel = std::array<int, 3>;
  std::optional<LoopConstraint> detect_shared_submap(
    const std::vector<Keyframe> & keys, const std::vector<gtsam::Pose3> & poses,
    std::vector<Attempt> & attempts, bool verify);

  Config config_;
  PlaceRecognition place_recognition_;
  std::optional<LoopConstraint> pending_;
  std::vector<LoopConstraint> accepted_;
  std::vector<LoopConstraint> accepted_provisional_;
  std::size_t submap_begin_{};
  std::unordered_map<Voxel, std::vector<std::size_t>, boost::hash<Voxel>> submap_index_;
  std::unordered_map<std::size_t, std::pair<std::size_t, std::size_t>> submap_ranges_;
};

}  // namespace slam

#endif
