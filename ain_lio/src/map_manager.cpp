// Copyright 2026 Ryu Yamamoto
// SPDX-License-Identifier: Apache-2.0

#include "map_manager.hpp"

#include <pcl/common/transforms.h>
#include <pcl/common/point_tests.h>
#include <pcl/filters/voxel_grid.h>

#include <boost/container_hash/hash.hpp>

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdio>
#include <limits>
#include <stdexcept>
#include <unordered_map>
#include <utility>
#include <vector>

namespace
{

double elapsed_ms(MapManager::Clock::time_point time)
{
  return std::chrono::duration<double, std::milli>(MapManager::Clock::now() - time).count();
}

std::size_t keyframe_capacity(int count)
{
  if (count <= 0) {
    throw std::invalid_argument("max_submap_size must be positive");
  }
  return static_cast<std::size_t>(count);
}

std::size_t history_capacity(int active, int history)
{
  if (history != 0 && history < active) {
    throw std::invalid_argument("max_keyframe_history must be zero or at least max_submap_size");
  }
  return static_cast<std::size_t>(std::max(active, history));
}

}  // namespace

class MapManager::IncrementalVoxelMap
{
public:
  explicit IncrementalVoxelMap(float resolution)
  : inverse_resolution_(1.f / resolution)
  {
    if (!(inverse_resolution_ > 0.f) || !std::isfinite(inverse_resolution_)) {
      throw std::invalid_argument("voxel_map_resolution must be positive and finite");
    }
  }

  void clear()
  {
    ordered_.clear();
    voxels_.clear();
    frames_.clear();
  }

  PointCloudPtr update(std::vector<PointCloudConstPtr> frames)
  {
    for (const auto & frame : frames_) {
      if (std::ranges::find(frames, frame) != frames.end()) {
        continue;
      }
      for (const auto & point : *frame) {
        if (!pcl::isFinite(point)) {
          continue;
        }
        auto & voxel = voxels_.at(key(point));
        if (--voxel.count == 0) {
          voxel = Voxel{};
        } else {
          voxel.accumulate(point, -1);
        }
      }
    }
    const auto previous_size = ordered_.size();
    for (const auto & frame : frames) {
      if (std::ranges::find(frames_, frame) == frames_.end()) {
        for (const auto & point : *frame) {
          if (pcl::isFinite(point)) {
            const auto [entry, inserted] = voxels_.try_emplace(key(point));
            if (inserted) {
              ordered_.push_back(&*entry);
            }
            ++entry->second.count;
            entry->second.accumulate(point, 1);
          }
        }
      }
    }
    frames_ = std::move(frames);

    const auto middle = ordered_.begin() + previous_size;
    const auto by_key = [](auto left, auto right) {return left->first < right->first;};
    std::sort(middle, ordered_.end(), by_key);
    std::inplace_merge(ordered_.begin(), middle, ordered_.end(), by_key);
    std::erase_if(ordered_, [this](auto entry) {
      if (entry->second.count > 0) {
        return false;
      }
      voxels_.erase(voxels_.find(entry->first));
      return true;
    });

    auto cloud = std::make_shared<PointCloud>();
    cloud->reserve(ordered_.size());
    for (const auto * voxel : ordered_) {
      cloud->push_back(voxel->second.centroid());
    }
    return cloud;
  }

private:
  using VoxelKey = std::array<double, 3>;
  struct Voxel
  {
    Eigen::Vector4d sum{Eigen::Vector4d::Zero()};
    std::size_t count{};
    int nan_intensities{};
    int positive_infinite_intensities{};
    int negative_infinite_intensities{};

    void accumulate(const PointType & point, int sign)
    {
      sum.head<3>() += sign * point.getVector3fMap().cast<double>();
      if (std::isfinite(point.intensity)) {
        sum.w() += sign * static_cast<double>(point.intensity);
      } else if (std::isnan(point.intensity)) {
        nan_intensities += sign;
      } else if (point.intensity > 0) {
        positive_infinite_intensities += sign;
      } else {
        negative_infinite_intensities += sign;
      }
    }

    PointType centroid() const
    {
      const Eigen::Vector4f center = (sum / static_cast<double>(count)).cast<float>();
      float intensity = center.w();
      if (nan_intensities || (positive_infinite_intensities && negative_infinite_intensities)) {
        intensity = std::numeric_limits<float>::quiet_NaN();
      } else if (positive_infinite_intensities) {
        intensity = std::numeric_limits<float>::infinity();
      } else if (negative_infinite_intensities) {
        intensity = -std::numeric_limits<float>::infinity();
      }
      return PointType(center.x(), center.y(), center.z(), intensity);
    }
  };
  using Voxels = std::unordered_map<VoxelKey, Voxel, boost::hash<VoxelKey>>;

  VoxelKey key(const PointType & point) const
  {
    return {voxel_coordinate(point.z), voxel_coordinate(point.y), voxel_coordinate(point.x)};
  }

  double voxel_coordinate(float coordinate) const
  {
    const float scaled = coordinate * inverse_resolution_;
    return std::isfinite(scaled) ? std::floor(scaled) :
      std::floor(static_cast<double>(coordinate) * inverse_resolution_);
  }

  const float inverse_resolution_;
  std::vector<PointCloudConstPtr> frames_;
  Voxels voxels_;
  std::vector<const Voxels::value_type *> ordered_;
};

MapManager::MapManager(
  double resolution, int max_submap_size, double translation_threshold, double rotation_threshold,
  bool log_timing, std::function<void()> before_build,
  std::function<std::unique_ptr<Registration>(const PointCloudConstPtr &)> prepare_target,
  std::function<void()> notify_completed, bool build_index, int max_keyframe_history,
  bool use_incremental_voxel_map)
: resolution_(static_cast<float>(resolution)),
  capacity_(keyframe_capacity(max_submap_size)),
  history_capacity_(history_capacity(max_submap_size, max_keyframe_history)),
  translation_threshold_(translation_threshold),
  rotation_threshold_(rotation_threshold),
  log_timing_(log_timing),
  before_build_(std::move(before_build)),
  prepare_target_(std::move(prepare_target)),
  notify_completed_(std::move(notify_completed)),
  build_index_(build_index),
  voxel_map_(use_incremental_voxel_map ?
    std::make_unique<IncrementalVoxelMap>(resolution_) : nullptr),
  worker_([this](std::stop_token stop) {run(stop);})
{
}

MapManager::~MapManager()
{
  const auto started = Clock::now();
  worker_.request_stop();
  worker_.join();
  if (log_timing_) {
    std::fprintf(stderr, "map_shutdown wait_ms=%.6f\n", elapsed_ms(started));
  }
}

void MapManager::add_map_points(
  PointCloudConstPtr points, const Eigen::Matrix4d & pose, std::int64_t stamp_ns,
  bool initial, bool require_translation)
{
  std::optional<Request> discarded;
  {
    const std::lock_guard lock(mutex_);
    if (pending_ && (pending_->initial || (require_translation && !pending_->require_translation))) {
      return;
    }
    discarded.swap(pending_);
    pending_ = Request{std::move(points), pose, stamp_ns, Clock::now(), initial, require_translation};
    if (discarded) {
      ++replaced_count_;
    }
  }
  condition_.notify_one();
}

std::optional<MapManager::CompletedMap> MapManager::take_local_map()
{
  std::optional<CompletedMap> response;
  const std::lock_guard lock(mutex_);
  response.swap(completed_);
  return response;
}

bool MapManager::update_pending()
{
  const std::lock_guard lock(mutex_);
  return pending_ || building_;
}

void MapManager::finish(std::optional<CompletedMap> map)
{
  {
    const std::lock_guard lock(mutex_);
    building_ = false;
    if (map) {
      map.swap(completed_);
    }
  }
  if (notify_completed_) {
    notify_completed_();
  }
}

void MapManager::run(std::stop_token stop)
{
  while (!stop.stop_requested()) {
    std::optional<Request> request;
    std::size_t replaced;
    {
      std::unique_lock lock(mutex_);
      if (!condition_.wait(lock, stop, [this] {return pending_.has_value();}) ||
        stop.stop_requested())
      {
        break;
      }
      request.swap(pending_);
      building_ = true;
      replaced = replaced_count_;
    }

    const auto stamp = static_cast<long long>(request->stamp_ns);
    if (log_timing_) {
      std::fprintf(stderr, "map_request %lld replaced=%zu pending_ms=%.6f\n",
        stamp, replaced, elapsed_ms(request->requested_at));
    }
    if (!needs_keyframe(*request)) {
      finish(std::nullopt);
      continue;
    }

    const auto started = Clock::now();
    std::optional<CompletedMap> map;
    try {
      if (before_build_) {
        before_build_();
      }
      map = incorporate(*request);
    } catch (const std::exception & error) {
      if (voxel_map_) {
        voxel_map_->clear();
      }
      std::fprintf(stderr, "local map failed for %lld: %s\n", stamp, error.what());
    }

    if (map) {
      if (log_timing_) {
        std::fprintf(stderr, "map_built %lld keyframes=%zu points=%zu build_ms=%.6f\n",
          stamp, map->keyframe_count, map->points->size(), elapsed_ms(started));
      }
    } else if (request->initial) {
      map = CompletedMap{request->stamp_ns, {}, request->requested_at,
        std::min(capacity_, keyframes_.size()), {}, {}};
    }
    finish(std::move(map));
  }
}

PointCloud::Ptr MapManager::downsample(const PointCloudConstPtr & points) const
{
  pcl::VoxelGrid<PointType> filter;
  filter.setLeafSize(resolution_, resolution_, resolution_);
  filter.setInputCloud(points);
  auto output = std::make_shared<PointCloud>();
  filter.filter(*output);
  return output;
}

std::vector<PointCloudConstPtr> MapManager::local_map_frames(
  const PointCloudConstPtr & newest, const Eigen::Matrix4d & map_from_base) const
{
  const auto retained = std::min(capacity_ - 1, keyframes_.size());
  std::vector<PointCloudConstPtr> frames{newest};
  frames.reserve(retained + 1);
  if (history_capacity_ > capacity_ && retained != 0 && retained < keyframes_.size()) {
    const Eigen::Vector3d position = map_from_base.topRightCorner<3, 1>();
    std::vector<std::pair<double, std::size_t>> distances;
    distances.reserve(keyframes_.size());
    for (std::size_t i = 0; i < keyframes_.size(); ++i) {
      distances.emplace_back(
        (keyframes_[i].pose.topRightCorner<3, 1>() - position).squaredNorm(), i);
    }
    std::partial_sort(distances.begin(), distances.begin() + retained, distances.end());
    for (std::size_t i = 0; i < retained; ++i) {
      frames.push_back(keyframes_[distances[i].second].points_in_map);
    }
  } else {
    for (auto frame = keyframes_.crbegin(); frame != keyframes_.crbegin() + retained; ++frame) {
      frames.push_back(frame->points_in_map);
    }
  }
  return frames;
}

MapManager::CompletedMap MapManager::incorporate(const Request & request)
{
  const auto scan = downsample(request.points);
  const auto transformed = std::make_shared<PointCloud>();
  pcl::transformPointCloud(*scan, *transformed, request.pose);
  if (transformed->empty()) {
    throw std::runtime_error("filtered keyframe is empty");
  }

  auto frames = local_map_frames(transformed, request.pose);
  PointCloudPtr points;
  if (voxel_map_) {
    points = voxel_map_->update(std::move(frames));
  } else {
    auto window = std::make_shared<PointCloud>(*frames.front());
    for (std::size_t i = 1; i < frames.size(); ++i) {
      *window += *frames[i];
    }
    points = downsample(window);
  }
  if (points->empty()) {
    throw std::runtime_error("filtered local map is empty");
  }
  const auto index_start = Clock::now();
  auto registration = prepare_target_ ? prepare_target_(points) : nullptr;
  std::unique_ptr<pcl::KdTreeFLANN<PointType>> index;
  if (build_index_) {
    index = std::make_unique<pcl::KdTreeFLANN<PointType>>();
    index->setInputCloud(points);
  }
  if (log_timing_) {
    std::fprintf(stderr, "map_index %lld index_ms=%.6f\n",
      static_cast<long long>(request.stamp_ns), elapsed_ms(index_start));
  }

  keyframes_.push_back({request.pose, std::move(transformed)});
  if (keyframes_.size() > history_capacity_) {
    keyframes_.pop_front();
  }
  return {request.stamp_ns, std::move(points), request.requested_at,
    std::min(capacity_, keyframes_.size()),
    std::move(registration), std::move(index)};
}

bool MapManager::needs_keyframe(const Request & request) const
{
  const auto & pose = request.pose;
  const Eigen::Vector3d position = pose.topRightCorner<3, 1>();
  const Eigen::Vector3f query = position.cast<float>();
  const Keyframe * nearest = nullptr;
  auto squared_distance = std::numeric_limits<float>::infinity();
  const auto recent = std::min(history_capacity_ > capacity_ ? 1u : capacity_, keyframes_.size());
  for (auto frame = keyframes_.cend() - recent; frame != keyframes_.cend(); ++frame) {
    const auto candidate = (frame->pose.topRightCorner<3, 1>().cast<float>() - query).squaredNorm();
    if (nearest == nullptr || candidate < squared_distance) {
      nearest = &*frame;
      squared_distance = candidate;
    }
  }
  if (nearest == nullptr) {
    return true;
  }
  const auto displacement = position - nearest->pose.topRightCorner<3, 1>();
  if (request.require_translation) {
    // Matched-only keyframes must retain overlap while extending existing surfaces.
    return displacement.norm() > resolution_;
  }
  const Eigen::AngleAxisd rotation(
    nearest->pose.topLeftCorner<3, 3>().transpose() * pose.topLeftCorner<3, 3>());
  return displacement.norm() > translation_threshold_ || rotation.angle() > rotation_threshold_;
}
