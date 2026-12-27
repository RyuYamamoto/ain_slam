// Copyright 2026 Ryu Yamamoto
// SPDX-License-Identifier: Apache-2.0

#ifndef LIDAR_INERTIAL_ODOMETRY__MAP_MANAGER_HPP_
#define LIDAR_INERTIAL_ODOMETRY__MAP_MANAGER_HPP_

#include "ain_core/point_to_plane.hpp"
#include "lidar_inertial_odometry/sensor_type.hpp"

#include <fast_gicp/gicp/fast_vgicp.hpp>

#include <chrono>
#include <condition_variable>
#include <cstdint>
#include <deque>
#include <functional>
#include <memory>
#include <mutex>
#include <optional>
#include <thread>
#include <vector>

class MapManager
{
public:
  using Clock = std::chrono::steady_clock;
  using Registration = fast_gicp::FastVGICP<PointType, PointType>;

  struct CompletedMap
  {
    std::int64_t stamp_ns;
    PointCloudConstPtr points;
    Clock::time_point requested_at;
    std::size_t keyframe_count;
    std::unique_ptr<Registration> registration;
    std::unique_ptr<const lio::PointToPlaneIndex> index;
    bool uses_history{};
  };

  MapManager(
    double resolution, int max_submap_size, double translation_threshold,
    double rotation_threshold, bool log_timing = false,
    std::function<void()> before_build = {},
    std::function<std::unique_ptr<Registration>(const PointCloudConstPtr &)> prepare_target = {},
    std::function<void()> notify_completed = {}, bool build_index = false,
    int max_keyframe_history = 0, bool use_incremental_voxel_map = false,
    int voxel_history_capacity = 0);
  ~MapManager();

  void add_map_points(
    PointCloudConstPtr points, const Eigen::Matrix4d & pose, std::int64_t stamp_ns,
    bool initial = false, bool require_translation = false);
  std::optional<CompletedMap> take_local_map();
  bool update_pending();

private:
  class IncrementalVoxelMap;

  struct Observation
  {
    float x, y, z, intensity;
  };
  using Frame = std::shared_ptr<const std::vector<Observation>>;

  struct Keyframe
  {
    Eigen::Matrix4d pose;
    Frame points_in_map;
  };

  struct Request
  {
    PointCloudConstPtr points;
    Eigen::Matrix4d pose;
    std::int64_t stamp_ns;
    Clock::time_point requested_at;
    bool initial;
    bool require_translation;
  };

  void run(std::stop_token stop);
  void finish(std::optional<CompletedMap> map);
  enum class KeyframeReason {None, Initial, Translation, Rotation};
  CompletedMap incorporate(const Request & request, KeyframeReason reason);
  KeyframeReason keyframe_reason(const Request & request) const;
  std::vector<Frame> local_map_frames(
    const Frame & newest, const Eigen::Matrix4d & map_from_base) const;
  PointCloud::Ptr downsample(const PointCloudConstPtr & points) const;

  const float resolution_;
  const std::size_t capacity_;
  const std::size_t history_capacity_;
  const double translation_threshold_;
  const double rotation_threshold_;
  const bool log_timing_;
  const std::function<void()> before_build_;
  const std::function<std::unique_ptr<Registration>(const PointCloudConstPtr &)> prepare_target_;
  const std::function<void()> notify_completed_;
  const bool build_index_;
  std::unique_ptr<IncrementalVoxelMap> voxel_map_;
  bool uses_history_{};
  std::deque<Keyframe> keyframes_;
  std::mutex mutex_;
  std::condition_variable_any condition_;
  std::optional<Request> pending_;
  bool building_{false};
  std::optional<CompletedMap> completed_;
  std::size_t replaced_count_{0};
  std::jthread worker_;
};

#endif
