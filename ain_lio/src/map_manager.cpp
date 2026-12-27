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
#include <cstdint>
#include <cstdio>
#include <limits>
#include <memory>
#include <span>
#include <stdexcept>
#include <type_traits>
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
  IncrementalVoxelMap(float resolution, int history_capacity)
  : inverse_resolution_(1.f / resolution), history_capacity_(history_capacity)
  {
    if (history_capacity < 0) {
      throw std::invalid_argument("voxel_history_capacity must be non-negative");
    }
    if (!(inverse_resolution_ > 0.f) || !std::isfinite(inverse_resolution_)) {
      throw std::invalid_argument("voxel_map_resolution must be positive and finite");
    }
  }

  void commit(const PointCloudConstPtr & points)
  {
    committed_ = points;
    undo_.clear();
  }

  void rollback()
  {
    centroids_.clear();
    samples_.clear();
    frames_.clear();
    if (!committed_) {
      history_.clear();
      return;
    }
    for (auto it = undo_.rbegin(); it != undo_.rend(); ++it) {
      auto & bucket = *it->bucket;
      if (it->overwritten) {
        bucket.next = it->index;
        bucket.storage[it->index] = *it->overwritten;
      } else {
        --bucket.count;
      }
    }
    undo_.clear();
  }

  bool history_enabled() const {return history_capacity_ != 0;}

  PointCloudPtr update(
    std::vector<Frame> frames, bool use_history, const std::deque<Keyframe> & retained)
  {
    if (use_history) {
      if (samples_.voxels.empty()) {
        centroids_.clear();
        frames_.clear();
        if (committed_) {
          // Active samples may already have been evicted from the bounded history.
          for (const auto & point : *committed_) {
            const Observation sample{point.x, point.y, point.z, point.intensity};
            const auto entry = samples_.voxels.emplace(key(sample), Sample{sample, 0}).first;
            samples_.ordered.push_back(&*entry);
          }
        }
      }
      return update(std::move(frames), samples_, retained);
    }
    return update(std::move(frames), centroids_, retained);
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

    void accumulate(const Observation & point, int sign)
    {
      sum.head<3>() += sign * Eigen::Vector3d(point.x, point.y, point.z);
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

  struct Sample
  {
    Observation point;
    std::size_t count{};
  };

  template<class Cell>
  struct Grid
  {
    using Voxels = std::unordered_map<VoxelKey, Cell, boost::hash<VoxelKey>>;
    Voxels voxels;
    std::vector<const typename Voxels::value_type *> ordered;

    void clear()
    {
      ordered.clear();
      voxels.clear();
    }
  };

  template<class Cell>
  PointCloudPtr update(
    std::vector<Frame> frames, Grid<Cell> & grid,
    const std::deque<Keyframe> & retained)
  {
    constexpr bool keep_first = std::is_same_v<Cell, Sample>;
    auto & [voxels, ordered] = grid;
    for (const auto & frame : frames_) {
      if (std::ranges::find(frames, frame) != frames.end()) {
        continue;
      }
      for (const auto & point : *frame) {
        if (!pcl::isFinite(point)) {
          continue;
        }
        auto & voxel = voxels.at(key(point));
        --voxel.count;
        if constexpr (!keep_first) {
          if (voxel.count == 0) {
            voxel = Voxel{};
          } else {
            voxel.accumulate(point, -1);
          }
        }
      }
    }
    const auto previous_size = ordered.size();
    const auto insert = [&](const Frame & frame) {
        for (const auto & point : *frame) {
          if (pcl::isFinite(point)) {
            const auto [entry, inserted] = voxels.try_emplace(key(point));
            if (inserted) {
              ordered.push_back(&*entry);
              if constexpr (keep_first) {
                entry->second.point = first_observation(entry->first, point);
              }
            }
            ++entry->second.count;
            if constexpr (!keep_first) {
              entry->second.accumulate(point, 1);
            }
          }
        }
      };
    if constexpr (keep_first) {
      if (!committed_) {
        // Seed in acquisition order, keeping only active voxels outside the bounded history.
        for (const auto & keyframe : retained) {
          const auto & frame = keyframe.points_in_map;
          if (std::ranges::find(frames, frame) != frames.end()) {
            insert(frame);
            frames_.push_back(frame);
          } else {
            for (const auto & point : *frame) {
              if (pcl::isFinite(point)) {
                first_observation(key(point), point);
              }
            }
          }
        }
      }
    }
    for (const auto & frame : frames) {
      if (std::ranges::find(frames_, frame) == frames_.end()) {
        insert(frame);
      }
    }
    frames_ = std::move(frames);

    const auto middle = ordered.begin() + previous_size;
    const auto by_key = [](auto left, auto right) {return left->first < right->first;};
    std::sort(middle, ordered.end(), by_key);
    std::inplace_merge(ordered.begin(), middle, ordered.end(), by_key);
    auto cloud = std::make_shared<PointCloud>();
    cloud->reserve(ordered.size());
    auto live = ordered.begin();
    for (const auto * voxel : ordered) {
      const auto & value = voxel->second;
      if (value.count == 0) {
        voxels.erase(voxel->first);
        continue;
      }
      *live++ = voxel;
      if constexpr (keep_first) {
        const auto & p = value.point;
        cloud->emplace_back(p.x, p.y, p.z, p.intensity);
      } else {
        cloud->push_back(value.centroid());
      }
    }
    ordered.erase(live, ordered.end());
    return cloud;
  }

  struct Bucket;
  struct Insertion
  {
    Bucket * bucket;
    std::uint8_t index;
    std::optional<Observation> overwritten;
  };

  struct Bucket
  {
    std::span<const Observation> points() const {return {storage.get(), count};}

    void insert(
      const Observation & sample, std::size_t capacity,
      std::vector<Insertion> * undo)
    {
      if (count == capacity) {
        if (undo) {
          undo->push_back({this, next, storage[next]});
        }
        storage[next] = sample;
        next = (next + 1) % capacity;
        return;
      }
      constexpr std::size_t allocation_step = 4;
      if (count % allocation_step == 0) {
        auto expanded = std::make_unique_for_overwrite<Observation[]>(
          std::min(capacity, count + allocation_step));
        std::ranges::copy(points(), expanded.get());
        storage = std::move(expanded);
      }
      if (undo) {
        undo->push_back({this, count, std::nullopt});
      }
      storage[count++] = sample;
    }

    std::unique_ptr<Observation[]> storage;
    std::uint8_t count{};
    std::uint8_t next{};
  };

  Observation first_observation(const VoxelKey & id, const Observation & point)
  {
    constexpr std::size_t bucket_size = 64;
    static_assert(bucket_size <= std::numeric_limits<std::uint8_t>::max());
    if (history_.empty()) {
      history_.resize((history_capacity_ + bucket_size - 1) / bucket_size);
    }
    const auto index = boost::hash<VoxelKey>{}(id) % history_.size();
    auto & bucket = history_[index];
    for (const auto & stored : bucket.points()) {
      if (voxel_coordinate(stored.z) == id[0] && voxel_coordinate(stored.y) == id[1] &&
        voxel_coordinate(stored.x) == id[2])
      {
        return stored;
      }
    }
    const auto capacity = std::min(bucket_size, history_capacity_ - index * bucket_size);
    bucket.insert(point, capacity, committed_ ? &undo_ : nullptr);
    return point;
  }

  VoxelKey key(const Observation & point) const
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
  const std::size_t history_capacity_;
  std::vector<Bucket> history_;
  PointCloudConstPtr committed_;
  std::vector<Insertion> undo_;
  std::vector<Frame> frames_;
  Grid<Voxel> centroids_;
  Grid<Sample> samples_;
};

MapManager::MapManager(
  double resolution, int max_submap_size, double translation_threshold, double rotation_threshold,
  bool log_timing, std::function<void()> before_build,
  std::function<std::unique_ptr<Registration>(const PointCloudConstPtr &)> prepare_target,
  std::function<void()> notify_completed, bool build_index, int max_keyframe_history,
  bool use_incremental_voxel_map, int voxel_history_capacity)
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
    std::make_unique<IncrementalVoxelMap>(resolution_, voxel_history_capacity) : nullptr),
  worker_([this](std::stop_token stop) {run(stop);})
{
  if (!use_incremental_voxel_map && voxel_history_capacity != 0) {
    throw std::invalid_argument("voxel_history_capacity requires use_incremental_voxel_map");
  }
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
    const auto reason = keyframe_reason(*request);
    if (reason == KeyframeReason::None) {
      finish(std::nullopt);
      continue;
    }

    const auto started = Clock::now();
    std::optional<CompletedMap> map;
    try {
      if (before_build_) {
        before_build_();
      }
      map = incorporate(*request, reason);
      if (map->uses_history) {
        voxel_map_->commit(map->points);
      }
    } catch (const std::exception & error) {
      if (voxel_map_) {
        voxel_map_->rollback();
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

std::vector<MapManager::Frame> MapManager::local_map_frames(
  const Frame & newest, const Eigen::Matrix4d & map_from_base) const
{
  const auto retained = std::min(capacity_ - 1, keyframes_.size());
  std::vector<Frame> frames{newest};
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

MapManager::CompletedMap MapManager::incorporate(const Request & request, KeyframeReason reason)
{
  const auto scan = downsample(request.points);
  if (scan->empty()) {
    throw std::runtime_error("filtered keyframe is empty");
  }

  pcl::transformPointCloud(*scan, *scan, request.pose);
  auto transformed = std::make_shared<std::vector<Observation>>();
  transformed->reserve(scan->size());
  for (const auto & point : *scan) {
    transformed->push_back({point.x, point.y, point.z, point.intensity});
  }
  auto frames = local_map_frames(transformed, request.pose);
  const bool use_history = voxel_map_ && voxel_map_->history_enabled() &&
    (uses_history_ || reason == KeyframeReason::Translation);
  PointCloudPtr points;
  if (voxel_map_) {
    points = voxel_map_->update(std::move(frames), use_history, keyframes_);
  } else {
    auto window = std::make_shared<PointCloud>();
    std::size_t count = 0;
    for (const auto & frame : frames) {
      count += frame->size();
    }
    window->reserve(count);
    for (const auto & frame : frames) {
      for (const auto & p : *frame) {
        window->emplace_back(p.x, p.y, p.z, p.intensity);
        window->is_dense = window->is_dense && pcl::isFinite(window->back());
      }
    }
    points = downsample(window);
  }
  if (points->empty()) {
    throw std::runtime_error("filtered local map is empty");
  }
  const auto index_start = Clock::now();
  auto registration = prepare_target_ ? prepare_target_(points) : nullptr;
  std::unique_ptr<lio::PointToPlaneIndex> index;
  if (build_index_) {
    index = std::make_unique<lio::PointToPlaneIndex>(points);
  }
  if (log_timing_) {
    std::fprintf(stderr, "map_index %lld index_ms=%.6f\n",
      static_cast<long long>(request.stamp_ns), elapsed_ms(index_start));
  }

  keyframes_.push_back({request.pose, std::move(transformed)});
  if (keyframes_.size() > history_capacity_) {
    keyframes_.pop_front();
  }
  uses_history_ = use_history;
  return {request.stamp_ns, std::move(points), request.requested_at,
    std::min(capacity_, keyframes_.size()),
    std::move(registration), std::move(index), uses_history_};
}

MapManager::KeyframeReason MapManager::keyframe_reason(const Request & request) const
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
    return KeyframeReason::Initial;
  }
  const double distance = (position - nearest->pose.topRightCorner<3, 1>()).norm();
  if (request.require_translation) {
    // Matched-only keyframes must retain overlap while extending existing surfaces.
    return distance > resolution_ ? KeyframeReason::Translation : KeyframeReason::None;
  }
  if (distance > translation_threshold_ && distance > 0.0) {
    return KeyframeReason::Translation;
  }
  const Eigen::AngleAxisd rotation(
    nearest->pose.topLeftCorner<3, 3>().transpose() * pose.topLeftCorner<3, 3>());
  if (distance > translation_threshold_ || rotation.angle() > rotation_threshold_) {
    return KeyframeReason::Rotation;
  }
  return KeyframeReason::None;
}
