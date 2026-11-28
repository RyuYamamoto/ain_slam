// Copyright 2026 Ryu Yamamoto
// SPDX-License-Identifier: Apache-2.0

#include "global_map.hpp"

#include <boost/container_hash/hash.hpp>

#include <algorithm>
#include <array>
#include <cmath>
#include <memory_resource>
#include <optional>
#include <unordered_map>

namespace slam
{
namespace
{
using Key = std::array<std::int64_t, 3>;
using Sum = Eigen::Matrix<double, 4, 1, Eigen::DontAlign>;

struct Voxel
{
  Sum sum = Sum::Zero();
  std::size_t views{};
  std::size_t returns{};
  std::size_t pending{};
};
using Grid = std::pmr::unordered_map<Key, Voxel, boost::hash<Key>>;

struct Sample
{
  Key key;
  Eigen::Matrix<float, 4, 1, Eigen::DontAlign> point;
  std::size_t views;
  std::size_t returns;
  std::size_t hash;
};

bool better(const Sample & a, const Sample & b)
{
  if (a.views != b.views) {
    return a.views > b.views;
  }
  if (a.returns != b.returns) {
    return a.returns > b.returns;
  }
  return a.hash == b.hash ? a.key < b.key : a.hash < b.hash;
}

void keep_best(std::vector<Sample> & samples, std::size_t limit)
{
  if (samples.size() > limit) {
    std::nth_element(samples.begin(), samples.begin() + limit, samples.end(), better);
    samples.resize(limit);
  }
}

class MapSamples
{
public:
  explicit MapSamples(std::size_t limit) : limit_(limit) {}

  void add(const Key & key, const Voxel & voxel)
  {
    const Sample sample{key, (voxel.sum / static_cast<double>(voxel.views)).cast<float>(),
      voxel.views, voxel.returns, boost::hash<Key>{}(key)};
    select(regions_, region(key), sample);
    while (regions_.size() > limit_) {
      if (shifted_) {
        origin_ -= width_;
      }
      shifted_ = !shifted_;
      width_ *= 2.;
      Regions parents;
      for (const auto & entry : regions_) {
        select(parents, region(entry.second.key), entry.second);
      }
      regions_.swap(parents);
    }
    samples_.push_back(sample);
    if (samples_.size() / 2 >= limit_) {
      keep_best(samples_, limit_);
    }
  }

  Cloud cloud()
  {
    std::erase_if(samples_, [&](const Sample & sample) {
      return regions_.at(region(sample.key)).key == sample.key;
    });
    keep_best(samples_, limit_ - regions_.size());
    for (const auto & entry : regions_) {
      samples_.push_back(entry.second);
    }
    std::sort(samples_.begin(), samples_.end(), [](const Sample & a, const Sample & b) {
      return a.key < b.key;
    });
    Cloud cloud;
    cloud.reserve(samples_.size());
    for (const auto & sample : samples_) {
      const auto & p = sample.point;
      cloud.push_back(Point{p.x(), p.y(), p.z(), p.w()});
    }
    return cloud;
  }

private:
  using Regions = std::unordered_map<Key, Sample, boost::hash<Key>>;

  Key region(const Key & key) const
  {
    Key result;
    for (std::size_t axis = 0; axis < result.size(); ++axis) {
      result[axis] = static_cast<std::int64_t>(std::floor((key[axis] - origin_) / width_));
    }
    return result;
  }

  static void select(Regions & regions, const Key & key, const Sample & sample)
  {
    const auto [it, inserted] = regions.try_emplace(key, sample);
    if (!inserted && better(sample, it->second)) {
      it->second = sample;
    }
  }

  std::size_t limit_;
  double width_{2.};
  double origin_{};
  bool shifted_{};
  Regions regions_;
  std::vector<Sample> samples_;
};

struct Partition
{
  std::optional<Key> begin;
  std::optional<Key> end;
};

struct ScanVoxel
{
  Voxel * voxel;
  Sum sum;
  std::size_t count;
};

std::optional<Key> accumulate(
  const std::vector<Keyframe> & keys, const std::vector<gtsam::Pose3> & poses,
  double size, const Partition & part, std::size_t max_voxels, Grid & grid)
{
  std::vector<ScanVoxel> scan;
  for (std::size_t i = 0; i < keys.size(); ++i) {
    scan.clear();
    for (const auto & point : *keys[i].cloud) {
      const auto p = poses[i].transformFrom(gtsam::Point3{point.x, point.y, point.z});
      const Key key{static_cast<std::int64_t>(std::floor(p.x() / size)),
        static_cast<std::int64_t>(std::floor(p.y() / size)),
        static_cast<std::int64_t>(std::floor(p.z() / size))};
      if ((part.begin && key < *part.begin) || (part.end && key >= *part.end)) {
        continue;
      }
      auto & voxel = grid[key];
      if (!voxel.pending) {
        scan.push_back({&voxel, Sum::Zero(), 0});
        voxel.pending = scan.size();
      }
      auto & observation = scan[voxel.pending - 1];
      observation.sum += Sum{p.x(), p.y(), p.z(), point.intensity};
      ++observation.count;
    }
    if (grid.size() / 2 > max_voxels) {
      std::vector<Key> split;
      split.reserve(grid.size());
      for (const auto & entry : grid) {
        split.push_back(entry.first);
      }
      const auto middle = split.begin() + split.size() / 2;
      std::nth_element(split.begin(), middle, split.end());
      return *middle;
    }
    for (const auto & observation : scan) {
      auto & voxel = *observation.voxel;
      voxel.sum += observation.sum / static_cast<double>(observation.count);
      ++voxel.views;
      voxel.returns += observation.count;
      voxel.pending = 0;
    }
  }
  return std::nullopt;
}
}  // namespace

Cloud GlobalMap::build(
  const std::vector<Keyframe> & keyframes, const std::vector<gtsam::Pose3> & poses,
  double voxel_size, std::size_t max_voxels)
{
  if (max_voxels == 0) {
    return {};
  }
  MapSamples samples(max_voxels);
  std::vector<Partition> partitions(1);
  while (!partitions.empty()) {
    const auto part = partitions.back();
    partitions.pop_back();
    std::pmr::monotonic_buffer_resource storage;
    Grid grid{&storage};
    if (const auto split = accumulate(keyframes, poses, voxel_size, part, max_voxels, grid)) {
      partitions.push_back({*split, part.end});
      partitions.push_back({part.begin, *split});
    } else {
      for (const auto & [key, voxel] : grid) {
        samples.add(key, voxel);
      }
    }
  }
  return samples.cloud();
}

}  // namespace slam
