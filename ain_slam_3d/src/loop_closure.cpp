// Copyright 2026 Ryu Yamamoto
// SPDX-License-Identifier: Apache-2.0

#include "loop_closure.hpp"

#include <fast_gicp/gicp/fast_gicp.hpp>
#include <pcl/common/transforms.h>
#include <pcl/filters/voxel_grid.h>

#include <Eigen/Eigenvalues>
#include <Eigen/SVD>

#include <algorithm>
#include <cmath>
#include <utility>
#include <unordered_set>

namespace slam
{
namespace
{

constexpr double candidate_separation = 8.0;
constexpr double registration_range = 30.0;
constexpr std::size_t min_points = 100;
constexpr double submap_travel = 12.0;
constexpr std::size_t submap_max_keys = 20;
constexpr float submap_range = 45.0f;
constexpr float footprint_voxel = 3.0f;
constexpr float registration_voxel = 0.35f;
constexpr std::size_t footprint_min_shared = 24;
constexpr std::size_t footprint_max_visits = 8;
constexpr std::size_t submap_candidate_limit = 2;
constexpr double revisit_half_length = 6.;
constexpr std::size_t revisit_half_keys = 6;
constexpr float revisit_cloud_range = 22.f;

class LocalScanFactor : public gtsam::NoiseModelFactor2<gtsam::Pose3, gtsam::Pose3>
{
public:
  LocalScanFactor(std::size_t target, std::size_t source,
    const gtsam::Pose3 & confirmed, gtsam::Matrix square_root_information)
  : NoiseModelFactorN(gtsam::noiseModel::Unit::Create(square_root_information.rows()), target, source),
    confirmed_(confirmed), square_root_information_(std::move(square_root_information)) {}

  gtsam::Vector evaluateError(const gtsam::Pose3 & target, const gtsam::Pose3 & source,
    boost::optional<gtsam::Matrix &> h_target, boost::optional<gtsam::Matrix &> h_source) const override
  {
    if (!h_target && !h_source) {
      return square_root_information_ * confirmed_.localCoordinates(target.between(source));
    }
    gtsam::Matrix66 first, second, chart;
    const auto relative = target.between(source, first, second);
    const auto error = confirmed_.localCoordinates(relative, boost::none, chart);
    const gtsam::Matrix derivative = square_root_information_ * chart;
    if (h_target) {
      *h_target = derivative * first;
    }
    if (h_source) {
      *h_source = derivative * second;
    }
    return square_root_information_ * error;
  }

  gtsam::NonlinearFactor::shared_ptr clone() const override
  {
    return boost::make_shared<LocalScanFactor>(*this);
  }

private:
  gtsam::Pose3 confirmed_;
  gtsam::Matrix square_root_information_;
};

std::optional<lio::PointToPlaneFactor> match_local_planes(
  const Cloud & cloud, const pcl::KdTreeFLANN<Point> & target, const gtsam::Pose3 & relative)
{
  constexpr std::size_t max_samples = 1024;
  constexpr double point_sigma = .05;
  Cloud samples;
  samples.reserve(std::min(cloud.size(), max_samples));
  const auto stride = std::max<std::size_t>(1, (cloud.size() + max_samples - 1) / max_samples);
  for (std::size_t i = 0; i < cloud.size(); i += stride) {
    if (cloud[i].getVector3fMap().squaredNorm() <= registration_range * registration_range) {
      samples.push_back(cloud[i]);
    }
  }
  auto match = lio::match_point_to_plane(samples, target, relative, 0.1, 0.005, 1, true);
  std::erase_if(match.residuals, [&](const auto & point) {
    return std::abs(point.normal.dot(relative.transformFrom(point.point) - point.center)) > point_sigma;
  });
  if (match.residuals.size() < min_points || match.residuals.size() < .35 * samples.size()) {
    return std::nullopt;
  }
  match.directions = gtsam::Matrix66::Identity();
  return lio::PointToPlaneFactor(0, match);
}

using Voxel = std::array<int, 3>;
using Footprint = std::unordered_set<Voxel, boost::hash<Voxel>>;

Voxel voxel_of(const Eigen::Vector3f & position)
{
  return {static_cast<int>(std::floor(position.x() / footprint_voxel)),
    static_cast<int>(std::floor(position.y() / footprint_voxel)),
    static_cast<int>(std::floor(position.z() / footprint_voxel))};
}

template<class AddPoint>
void visit_submap_points(
  const std::vector<Keyframe> & keys, std::size_t begin, std::size_t end, std::size_t stride,
  const gtsam::Pose3 & frame, AddPoint add_point)
{
  for (auto i = begin; i < end; i += stride) {
    const Eigen::Isometry3f pose(frame.between(keys[i].odom_pose).matrix().cast<float>());
    for (const auto & point : *keys[i].cloud) {
      if (point.getVector3fMap().squaredNorm() <= submap_range * submap_range) {
        add_point(pose * point.getVector3fMap());
      }
    }
  }
}

Cloud::ConstPtr shared_cloud(
  const std::vector<Keyframe> & keys, std::size_t begin, std::size_t end,
  std::size_t anchor, std::size_t parity, const Footprint & shared)
{
  auto cloud = pcl::make_shared<Cloud>();
  const Eigen::Isometry3f world(keys[anchor].odom_pose.matrix().cast<float>());
  visit_submap_points(keys, begin + parity, end, 2, keys[anchor].odom_pose,
    [&](const Eigen::Vector3f & point) {
      if (shared.contains(voxel_of(world * point))) {
        cloud->push_back({point.x(), point.y(), point.z()});
      }
    });
  pcl::VoxelGrid<Point> filter;
  filter.setInputCloud(cloud);
  filter.setLeafSize(registration_voxel, registration_voxel, registration_voxel);
  auto filtered = pcl::make_shared<Cloud>();
  filter.filter(*filtered);
  return filtered;
}

bool usable(const Point & point, const gtsam::Point3 & center)
{
  return (gtsam::Point3{point.x, point.y, point.z} - center).squaredNorm() <=
         registration_range * registration_range;
}

Cloud::ConstPtr revisit_cloud(std::span<const Keyframe> keys, std::size_t index)
{
  const auto & anchor = keys[index];
  const auto begin = index - std::min(index, revisit_half_keys);
  const auto end = std::min(keys.size(), index + revisit_half_keys + 1);
  auto cloud = pcl::make_shared<Cloud>();
  const Eigen::Vector3f up = anchor.odom_pose.rotation().matrix().row(2).transpose().cast<float>();
  for (auto i = begin; i < end; ++i) {
    if (std::abs(keys[i].distance - anchor.distance) > revisit_half_length) {
      continue;
    }
    const Eigen::Isometry3f relative(anchor.odom_pose.between(keys[i].odom_pose).matrix().cast<float>());
    for (auto point : *keys[i].cloud) {
      const Eigen::Vector3f p = relative * point.getVector3fMap();
      const float height = p.dot(up);
      if (p.squaredNorm() - height * height <= revisit_cloud_range * revisit_cloud_range) {
        point.getVector3fMap() = p;
        cloud->push_back(point);
      }
    }
  }
  auto filtered = pcl::make_shared<Cloud>();
  pcl::VoxelGrid<Point> voxel;
  voxel.setInputCloud(cloud);
  voxel.setLeafSize(.3f, .3f, .3f);
  voxel.filter(*filtered);
  return filtered;
}

struct Overlap
{
  double fraction{};
  double squared_error{};
  std::size_t matches{};
};

Overlap overlap(
  const Cloud & cloud, const pcl::KdTreeFLANN<Point> & tree, const gtsam::Point3 & center)
{
  Overlap result;
  std::size_t points = 0;
  pcl::Indices indices(1);
  std::vector<float> distance(1);
  for (const auto & point : cloud) {
    if (!usable(point, center)) {
      continue;
    }
    ++points;
    if (tree.nearestKSearch(point, 1, indices, distance) == 1 && distance.front() < 0.35 * 0.35) {
      ++result.matches;
      result.squared_error += distance.front();
    }
  }
  if (points >= min_points) {
    result.fraction = static_cast<double>(result.matches) / points;
  }
  return result;
}

std::optional<gtsam::Pose3> refine_initial(
  const Cloud & scan, const pcl::KdTreeFLANN<Point> & target, const gtsam::Pose3 & initial)
{
  const auto & reference = *target.getInputCloud();
  Eigen::Isometry3f pose(initial.matrix().cast<float>());
  pcl::Indices indices(1);
  std::vector<float> distances(1);
  const std::size_t stride = (scan.size() + 511) / 512;
  const std::size_t sample_size = (scan.size() + stride - 1) / stride;
  for (const float radius : {1.1f, 0.9f, 0.7f, 0.55f, 0.45f}) {
    Eigen::Matrix3f cross = Eigen::Matrix3f::Zero();
    Eigen::Vector3f src_sum = Eigen::Vector3f::Zero();
    Eigen::Vector3f dst_sum = Eigen::Vector3f::Zero();
    std::size_t matched = 0;
    for (std::size_t i = 0; i < scan.size(); i += stride) {
      const Eigen::Vector3f p = pose * scan[i].getVector3fMap();
      const Point query{p.x(), p.y(), p.z()};
      if (target.nearestKSearch(query, 1, indices, distances) != 1 ||
        distances.front() >= radius * radius)
      {
        continue;
      }
      const auto q = reference[indices.front()].getVector3fMap();
      cross.noalias() += p * q.transpose();
      src_sum += p;
      dst_sum += q;
      ++matched;
    }
    if (matched < 0.30 * sample_size) {
      return std::nullopt;
    }
    const float count = static_cast<float>(matched);
    cross.noalias() -= src_sum * dst_sum.transpose() / count;
    const Eigen::JacobiSVD<Eigen::Matrix3f> svd(cross, Eigen::ComputeFullU | Eigen::ComputeFullV);
    const auto u = svd.matrixU();
    const auto v = svd.matrixV();
    Eigen::Vector3f sign(1.0f, 1.0f, (v * u.transpose()).determinant() < 0.0f ? -1.0f : 1.0f);
    Eigen::Isometry3f delta = Eigen::Isometry3f::Identity();
    delta.linear().noalias() = v * sign.asDiagonal() * u.transpose();
    delta.translation() = (dst_sum - delta.linear() * src_sum) / count;
    pose = delta * pose;
  }
  return gtsam::Pose3(pose.matrix().cast<double>());
}

std::optional<gtsam::Matrix66> information(
  const Cloud & source, const pcl::KdTreeFLANN<Point> & target, const gtsam::Pose3 & pose)
{
  const auto observation = lio::match_point_to_plane(source, target, pose, 0.1, 0.005, 1);
  if (observation.rank() < 6 || observation.residuals.size() < min_points) {
    return std::nullopt;
  }
  gtsam::Matrix66 hessian = gtsam::Matrix66::Zero();
  gtsam::Matrix33 support = gtsam::Matrix33::Zero();
  gtsam::Point3 mean = gtsam::Point3::Zero();
  for (const auto & residual : observation.residuals) {
    const gtsam::Vector3 normal = pose.rotation().unrotate(residual.normal);
    gtsam::Vector6 jacobian;
    jacobian << residual.point.cross(normal), normal;
    hessian.noalias() += residual.weight * residual.weight * jacobian * jacobian.transpose();
    mean += residual.point;
    support.noalias() += residual.point * residual.point.transpose();
  }
  const double count = observation.residuals.size();
  mean /= count;
  Eigen::SelfAdjointEigenSolver<gtsam::Matrix33> spread(support / count - mean * mean.transpose());
  if (spread.info() != Eigen::Success || spread.eigenvalues().minCoeff() < 0.04) {
    return std::nullopt;
  }
  gtsam::Vector6 scales;
  scales << 0.05, 0.05, 0.05, 0.15, 0.15, 0.15;
  const auto normalized = scales.asDiagonal() * (hessian / count) * scales.asDiagonal();
  Eigen::SelfAdjointEigenSolver<gtsam::Matrix66> eigen(normalized);
  if (eigen.info() != Eigen::Success || eigen.eigenvalues().minCoeff() < 1e-4 ||
    eigen.eigenvalues().minCoeff() < 0.002 * eigen.eigenvalues().maxCoeff())
  {
    return std::nullopt;
  }
  const auto inverse_scales = scales.cwiseInverse().eval();
  const auto eigenvalues = (eigen.eigenvalues() * 1600.0).cwiseMin(30.0).eval();
  return inverse_scales.asDiagonal() * eigen.eigenvectors() * eigenvalues.asDiagonal() *
         eigen.eigenvectors().transpose() * inverse_scales.asDiagonal();
}

Cloud::ConstPtr local_reference(
  const std::vector<Keyframe> & keys, const std::vector<gtsam::Pose3> & poses,
  std::size_t target, const gtsam::Point3 & center)
{
  const auto source = keys.size() - 1;
  auto reference = pcl::make_shared<Cloud>();
  const auto end = std::min(target + 2, source);
  for (auto key = target > 0 ? target - 1 : 0; key < end; ++key) {
    if (keys[source].distance - keys[key].distance < 2.0) {
      continue;
    }
    Cloud transformed;
    pcl::transformPointCloud(
      *keys[key].cloud, transformed, poses[target].between(poses[key]).matrix().cast<float>());
    for (const auto & point : transformed) {
      if (usable(point, center)) {
        reference->push_back(point);
      }
    }
  }
  return reference;
}

std::optional<LoopConstraint> align(
  std::size_t source, const gtsam::Pose3 & initial, Cloud::ConstPtr reference,
  fast_gicp::FastGICP<Point, Point> & registration, LoopClosure::Attempt & attempt)
{
  const auto & scan = *registration.getInputSource();
  if (scan.size() < min_points || reference->size() < min_points) {
    attempt.reason = "insufficient_points";
    return std::nullopt;
  }
  pcl::KdTreeFLANN<Point> target_tree;
  auto seed = initial;
  if (attempt.place_correlation > 0.0) {
    target_tree.setInputCloud(reference);
    const auto refined = refine_initial(scan, target_tree, initial);
    if (!refined) {
      attempt.reason = "low_coarse_overlap";
      return std::nullopt;
    }
    seed = *refined;
  }
  registration.setInputTarget(reference);
  auto aligned = pcl::make_shared<Cloud>();
  const auto start = std::chrono::steady_clock::now();
  registration.align(*aligned, seed.matrix().cast<float>());
  attempt.alignment_ms = std::chrono::duration<double, std::milli>(
    std::chrono::steady_clock::now() - start).count();
  const Eigen::Matrix4d matrix = registration.getFinalTransformation().cast<double>();
  if (!matrix.allFinite() || aligned->empty()) {
    attempt.reason = "registration_failed";
    return std::nullopt;
  }
  const gtsam::Pose3 pose(matrix);
  const auto shift = initial.between(pose);
  if (shift.translation().norm() > 2.0 || gtsam::Rot3::Logmap(shift.rotation()).norm() > 0.35) {
    attempt.reason = "initial_pose_disagreement";
    return std::nullopt;
  }
  if (!target_tree.getInputCloud()) {
    target_tree.setInputCloud(reference);
  }
  pcl::KdTreeFLANN<Point> source_tree;
  source_tree.setInputCloud(aligned);
  const auto forward = overlap(*aligned, target_tree, pose.translation());
  const auto reverse = overlap(*reference, source_tree, pose.translation());
  attempt.overlap = std::min(forward.fraction, reverse.fraction);
  if (attempt.overlap < 0.35) {
    attempt.reason = "low_overlap";
    return std::nullopt;
  }
  attempt.rmse = std::sqrt(
    (forward.squared_error + reverse.squared_error) / (forward.matches + reverse.matches));
  if (!registration.hasConverged() || attempt.rmse > 0.25) {
    attempt.reason = "registration_failed";
    return std::nullopt;
  }
  const auto weight = information(scan, target_tree, pose);
  if (!weight) {
    attempt.reason = "weak_observation";
    return std::nullopt;
  }
  attempt.reason = "matched";
  return LoopConstraint{attempt.target, source, pose, *weight};
}

}  // namespace

gtsam::NonlinearFactorGraph LocalScanMatching::factors(
  std::span<const Keyframe> keys, std::span<const gtsam::Pose3> confirmed)
{
  gtsam::NonlinearFactorGraph factors;
  if (keys.size() != confirmed.size() || keys.size() < processed_) {
    return factors;
  }
  for (; processed_ < keys.size(); ++processed_) {
    const auto & target = keys[processed_];
    if (!processed_ || !target.cloud || target.cloud->size() < min_points) {
      continue;
    }
    pcl::KdTreeFLANN<Point> tree;
    tree.setInputCloud(target.cloud);
    for (const auto offset : {std::size_t{1}, revisit_half_keys}) {
      if (offset > processed_) {
        continue;
      }
      const auto index = processed_ - offset;
      const auto & source = keys[index];
      if (!source.cloud || target.distance - source.distance > submap_travel) {
        continue;
      }
      auto planes = match_local_planes(
        *source.cloud, tree, target.odom_pose.between(source.odom_pose));
      if (planes) {
        matches_.push_back({processed_, index, std::move(*planes)});
      }
    }
  }
  for (const auto & match : matches_) {
    const auto relative = confirmed[match.target].between(confirmed[match.source]);
    auto jacobian = match.planes.observed_jacobian(relative, 0.1, 0.005);
    if (jacobian.rows()) {
      factors.emplace_shared<LocalScanFactor>(match.target, match.source, relative, std::move(jacobian));
    }
  }
  return factors;
}

LoopClosure::LoopClosure(Config config) : config_(config) {}

LoopClosure::Result LoopClosure::verify_revisit(
  std::span<const Keyframe> keys, std::size_t target, std::size_t source,
  const gtsam::Pose3 & initial) const
{
  Result result{{Attempt{target, {}}}, std::nullopt};
  auto & attempt = result.attempts.front();
  if (target >= source || source >= keys.size() || !initial.matrix().allFinite() ||
    keys[source].distance - keys[target].distance < config_.min_travel ||
    std::chrono::nanoseconds(keys[source].stamp_ns - keys[target].stamp_ns) < config_.min_age)
  {
    attempt.reason = "invalid_revisit_proposal";
    return result;
  }
  fast_gicp::FastGICP<Point, Point> registration;
  registration.setNumThreads(2);
  registration.setMaxCorrespondenceDistance(1.5);
  registration.setMaximumIterations(40);
  registration.setInputSource(revisit_cloud(keys, source));
  result.constraint = align(source, initial, revisit_cloud(keys, target), registration, attempt);
  return result;
}

LoopClosure::Result LoopClosure::detect(
  const std::vector<Keyframe> & keys, const std::vector<gtsam::Pose3> & poses)
{
  auto result = detect_revisit(keys, poses);
  const auto shared = detect_shared_submap(keys, poses, result.attempts, !result.constraint);
  if (shared) {
    result.constraint = shared;
  }
  return result;
}

std::optional<LoopConstraint> LoopClosure::detect_shared_submap(
  const std::vector<Keyframe> & keys, const std::vector<gtsam::Pose3> & poses,
  std::vector<Attempt> & attempts, bool verify)
{
  const auto end = keys.size();
  const auto begin = std::max(submap_begin_, end - std::min(end, submap_max_keys));
  if (end - begin < 4 || (end - begin < submap_max_keys &&
    keys.back().distance - keys[begin].distance < submap_travel))
  {
    return std::nullopt;
  }
  submap_begin_ = end;
  const auto source = end - 1;
  Footprint footprint;
  visit_submap_points(keys, begin, end, 1, gtsam::Pose3(), [&](const auto & point) {
    footprint.insert(voxel_of(point));
  });
  std::unordered_map<std::size_t, std::size_t> votes;
  for (const auto & voxel : footprint) {
    auto & visits = submap_index_[voxel];
    if (verify) {
      for (const auto target : visits) {
        if (keys[begin].distance - keys[target].distance >= config_.min_travel &&
          std::chrono::nanoseconds(keys[begin].stamp_ns - keys[target].stamp_ns) >= config_.min_age &&
          (poses[target].translation() - poses[source].translation()).norm() > config_.radius)
        {
          ++votes[target];
        }
      }
    }
    if (visits.size() == footprint_max_visits) {
      visits.erase(visits.begin());
    }
    visits.push_back(source);
  }
  submap_ranges_.emplace(source, std::pair{begin, end});
  std::vector<std::pair<std::size_t, std::size_t>> candidates;
  for (const auto & [target, count] : votes) {
    if (count < footprint_min_shared) {
      continue;
    }
    const auto repeated = std::any_of(
      accepted_provisional_.begin(), accepted_provisional_.end(), [&](const auto & edge) {
        return std::abs(keys[target].distance - keys[edge.target].distance) < candidate_separation &&
               keys[source].distance - keys[edge.source].distance < candidate_separation;
      });
    if (repeated) {
      continue;
    }
    const auto [target_begin, target_end] = submap_ranges_.at(target);
    bool separate = true;
    for (auto i = begin; separate && i < end; ++i) {
      for (auto j = target_begin; separate && j < target_end; ++j) {
        separate = (poses[i].translation() - poses[j].translation()).squaredNorm() >
          config_.radius * config_.radius;
      }
    }
    if (separate) {
      candidates.emplace_back(count, target);
    }
  }
  std::sort(candidates.rbegin(), candidates.rend());
  if (candidates.size() > submap_candidate_limit) {
    candidates.resize(submap_candidate_limit);
  }
  std::optional<LoopConstraint> best;
  std::size_t best_attempt{};
  for (const auto & [count, target] : candidates) {
    const auto [target_begin, target_end] = submap_ranges_.at(target);
    Footprint shared;
    shared.reserve(count);
    visit_submap_points(keys, target_begin, target_end, 1, gtsam::Pose3(), [&](const auto & point) {
      const auto voxel = voxel_of(point);
      if (footprint.contains(voxel)) {
        shared.insert(voxel);
      }
    });
    const auto initial = poses[target].between(poses[source]);
    std::array<std::optional<LoopConstraint>, 2> constraints;
    fast_gicp::FastGICP<Point, Point> registration;
    registration.setNumThreads(2);
    registration.setMaxCorrespondenceDistance(1.5);
    registration.setMaximumIterations(30);
    for (std::size_t parity = 0; parity < constraints.size(); ++parity) {
      registration.setInputSource(shared_cloud(keys, begin, end, source, parity, shared));
      auto & attempt = attempts.emplace_back(Attempt{target, {}});
      constraints[parity] = align(source, initial,
          shared_cloud(keys, target_begin, target_end, target, parity, shared), registration, attempt);
      attempt.reason.insert(0, "shared_submap_");
      if (!constraints[parity]) {
        break;
      }
    }
    if (!constraints[0] || !constraints[1]) {
      continue;
    }
    const auto delta = constraints[0]->relative_pose.between(constraints[1]->relative_pose);
    if (delta.translation().norm() >= 0.35 || gtsam::Rot3::Logmap(delta.rotation()).norm() >= 0.10) {
      attempts.back().reason = "shared_submap_inconsistent_reobservation";
      continue;
    }
    if (best) {
      const auto predicted = poses[best->target].between(poses[target]) * constraints[0]->relative_pose;
      const auto disagreement = best->relative_pose.between(predicted);
      if (disagreement.translation().norm() >= 0.35 ||
        gtsam::Rot3::Logmap(disagreement.rotation()).norm() >= 0.10)
      {
        attempts[best_attempt].reason = attempts.back().reason = "shared_submap_ambiguous_candidate";
        return std::nullopt;
      }
      continue;
    }
    best = constraints[0];
    best_attempt = attempts.size() - 1;
  }
  if (best) {
    attempts[best_attempt].reason = "shared_submap_confirmed";
    best->provisional = true;
  }
  return best;
}

LoopClosure::Result LoopClosure::detect_revisit(
  const std::vector<Keyframe> & keys, const std::vector<gtsam::Pose3> & poses)
{
  Result result;
  place_recognition_.add_keyframes(keys);
  if (keys.size() < 2) {
    return result;
  }
  const auto source = keys.size() - 1;
  std::vector<std::pair<double, std::size_t>> candidates;
  std::vector<std::size_t> eligible;
  for (std::size_t i = 0; i < source; ++i) {
    if (keys[source].distance - keys[i].distance < config_.min_travel ||
      std::chrono::nanoseconds(keys[source].stamp_ns - keys[i].stamp_ns) < config_.min_age)
    {
      continue;
    }
    const auto repeated = std::any_of(accepted_.begin(), accepted_.end(), [&](const auto & edge) {
        return std::abs(keys[i].distance - keys[edge.target].distance) < candidate_separation &&
               keys[source].distance - keys[edge.source].distance < candidate_separation;
      });
    if (!repeated) {
      eligible.push_back(i);
      const auto distance = (poses[i].translation() - poses[source].translation()).norm();
      if (distance <= config_.radius) {
        candidates.emplace_back(distance, i);
      }
    }
  }
  std::sort(candidates.begin(), candidates.end());
  struct Match
  {
    double score;
    LoopConstraint loop;
    std::size_t attempt;
  };
  std::vector<Match> matches;
  for (const auto & [distance, target] : candidates) {
    if (result.attempts.size() == 3) {
      break;
    }
    const auto same_interval = std::any_of(
      result.attempts.begin(), result.attempts.end(), [&](const auto & other) {
        return std::abs(keys[target].distance - keys[other.target].distance) < candidate_separation;
      });
    if (same_interval) {
      continue;
    }
    result.attempts.emplace_back(Attempt{target, {}});
  }
  fast_gicp::FastGICP<Point, Point> registration;
  registration.setNumThreads(2);
  registration.setMaxCorrespondenceDistance(1.5);
  registration.setMaximumIterations(40);
  const auto verify = [&](const auto & initial, Cloud::ConstPtr reference, std::size_t index) {
      auto & attempt = result.attempts[index];
      if (const auto loop = align(source, initial, reference, registration, attempt)) {
        matches.push_back({attempt.overlap - attempt.rmse, *loop, index});
      }
    };
  if (!result.attempts.empty()) {
    auto scan = pcl::make_shared<Cloud>();
    for (const auto & point : *keys[source].cloud) {
      if (usable(point, gtsam::Point3::Zero())) {
        scan->push_back(point);
      }
    }
    registration.setInputSource(scan);
    for (std::size_t i = 0; i < result.attempts.size(); ++i) {
      const auto target = result.attempts[i].target;
      const auto initial = poses[target].between(poses[source]);
      verify(initial, local_reference(keys, poses, target, initial.translation()), i);
    }
  }
  if (matches.empty()) {
    const auto proposals = place_recognition_.find(keys, eligible);
    if (!proposals.empty()) {
      registration.setInputSource(place_recognition_.submap(keys, source));
    }
    const auto begin = result.attempts.size();
    for (const auto & candidate : proposals) {
      if (result.attempts.size() - begin == 4) {
        break;
      }
      result.attempts.push_back({candidate.target, {}, 0.0, 0.0, 0.0, candidate.correlation});
      verify(candidate.initial, place_recognition_.submap(keys, candidate.target),
        result.attempts.size() - 1);
    }
  }
  std::sort(matches.begin(), matches.end(), [](const auto & a, const auto & b) {
    return a.score > b.score;
  });
  const auto previous = std::exchange(pending_, std::nullopt);
  if (matches.empty()) {
    return result;
  }
  const auto & best = matches.front().loop;
  const auto same_match = [&](const LoopConstraint & other) {
      const auto mapped = keys[best.target].odom_pose.between(keys[other.target].odom_pose) *
        other.relative_pose;
      const auto delta = best.relative_pose.between(mapped);
      return std::abs(keys[best.target].distance - keys[other.target].distance) <
             candidate_separation && delta.translation().norm() < 0.5 &&
             gtsam::Rot3::Logmap(delta.rotation()).norm() < 0.10;
    };
  if (std::any_of(std::next(matches.begin()), matches.end(), [&](const auto & match) {
      return matches[0].score - match.score < 0.08 && !same_match(match.loop);
    }))
  {
    for (auto & attempt : result.attempts) {
      if (attempt.reason == "matched") {
        attempt.reason = "ambiguous_candidate";
      }
    }
    return result;
  }
  auto & selected = result.attempts[matches.front().attempt];
  if (previous && previous->source + 1 == best.source &&
    keys[best.source].distance - keys[previous->source].distance < 4.0 &&
    std::abs(keys[best.target].distance - keys[previous->target].distance) < candidate_separation)
  {
    const auto predicted = keys[best.target].odom_pose.between(keys[previous->target].odom_pose) *
      previous->relative_pose * keys[previous->source].odom_pose.between(keys[source].odom_pose);
    const auto residual = predicted.between(best.relative_pose);
    if (residual.translation().norm() < 0.35 &&
      gtsam::Rot3::Logmap(residual.rotation()).norm() < 0.10)
    {
      selected.reason = "confirmed";
      result.constraint = best;
      return result;
    }
    selected.reason = "inconsistent_reobservation";
  } else {
    selected.reason = "awaiting_reobservation";
  }
  pending_ = best;
  return result;
}

void LoopClosure::accept(const LoopConstraint & loop)
{
  if (loop.provisional) {
    accepted_provisional_.push_back(loop);
    return;
  }
  accepted_provisional_.clear();
  accepted_.push_back(loop);
}

}  // namespace slam
