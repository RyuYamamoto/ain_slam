// Copyright 2026 Ryu Yamamoto
// SPDX-License-Identifier: Apache-2.0

#include "ain_core/point_to_plane.hpp"

#include <flann/algorithms/dist.h>
#include <flann/algorithms/kdtree_single_index.h>
#include <pcl/common/point_tests.h>
#include <algorithm>
#include <cmath>
#include <limits>
#include <stdexcept>

namespace lio
{

struct PointToPlaneIndex::Tree
{
  explicit Tree(Cloud & cloud)
  : index(flann::Matrix<float>(cloud.front().data, cloud.size(), 3, sizeof(pcl::PointXYZI)),
      flann::KDTreeSingleIndexParams(15))
  {
    index.buildIndex();
  }

  flann::KDTreeSingleIndex<flann::L2_Simple<float>> index;
};

PointToPlaneIndex::PointToPlaneIndex(const Cloud::Ptr & cloud) : cloud_(cloud)
{
  if (!cloud || cloud->empty() || !std::all_of(cloud->begin(), cloud->end(),
    [](const auto & point) {return pcl::isFinite(point);}))
  {
    throw std::invalid_argument("Point-to-plane index requires a non-empty finite map");
  }
  tree_ = std::make_unique<Tree>(*cloud);
}

PointToPlaneIndex::~PointToPlaneIndex() = default;

struct PointToPlaneIndex::Search::Workspace
{
  flann::KNNSimpleResultSet<float> result{5};
  std::optional<flann::KNNSimpleResultSet<float>> expanded;
  flann::SearchParams params;
};

PointToPlaneIndex::Search::Search(const PointToPlaneIndex & target)
: target_(target), workspace_(std::make_unique<Workspace>())
{
}

PointToPlaneIndex::Search::~Search() = default;

std::size_t PointToPlaneIndex::Search::nearest_five(const pcl::PointXYZI & point)
{
  auto & result = workspace_->result;
  result.clear();
  target_.tree_->index.findNeighbors(result, point.data, workspace_->params);
  result.copy(indices.data(), distances.data(), indices.size());
  return result.size();
}

std::optional<float> PointToPlaneIndex::Search::nearest_five_with_bound(
  const pcl::PointXYZI & point)
{
  if (!workspace_->expanded) {
    workspace_->expanded.emplace(6);
  }
  auto & result = *workspace_->expanded;
  result.clear();
  target_.tree_->index.findNeighbors(result, point.data, workspace_->params);
  result.copy(indices.data(), distances.data(), indices.size());
  // FLANN uses float bounds to prune branches. Resolve marginal cases with the original k.
  const float margin = 1.f - std::sqrt(std::numeric_limits<float>::epsilon());
  if (result.size() != 6 || !(distances.back() < result.worstDist() * margin)) {
    if (nearest_five(point) != 5) {
      return std::nullopt;
    }
    return 0.f;
  }
  return std::sqrt(result.worstDist()) * margin;
}

}  // namespace lio
