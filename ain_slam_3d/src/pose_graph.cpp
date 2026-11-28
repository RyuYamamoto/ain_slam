// Copyright 2026 Ryu Yamamoto
// SPDX-License-Identifier: Apache-2.0

#include "pose_graph.hpp"
#include "gravity_factors.hpp"

#include <gtsam/navigation/AttitudeFactor.h>
#include <gtsam/nonlinear/GncOptimizer.h>
#include <gtsam/nonlinear/LevenbergMarquardtOptimizer.h>
#include <Eigen/Cholesky>
#include <gtsam/slam/BetweenFactor.h>
#include <gtsam/slam/PriorFactor.h>

#include <algorithm>
#include <cmath>
#include <numeric>
#include <stdexcept>
#include <utility>

namespace slam
{
namespace
{

gtsam::Vector6 odometry_sigmas(const gtsam::Pose3 & relative, double gap_s)
{
  const double scale = std::sqrt(std::max({1.0, gap_s, relative.translation().norm()}));
  gtsam::Vector6 sigmas;
  sigmas << 0.05, 0.05, 0.05, 0.15, 0.15, 0.15;
  return scale * sigmas;
}

constexpr double loop_innovation_chi_squared = 22.458;
constexpr double attitude_sigma_rad = 0.05;

bool valid_odometry_change(const gtsam::Pose3 & observed, const gtsam::Pose3 & estimated)
{
  const auto change = observed.between(estimated);
  return change.translation().norm() <= 0.5 && gtsam::Rot3::Logmap(change.rotation()).norm() <= 0.2;
}

auto attitude_factor(gtsam::Key key, const gtsam::Vector3 & up)
{
  return boost::make_shared<gtsam::Pose3AttitudeFactor>(
    key, gtsam::Unit3(0., 0., 1.), gtsam::noiseModel::Isotropic::Sigma(2, attitude_sigma_rad),
    gtsam::Unit3(up));
}

}  // namespace

bool PoseGraph::needs_keyframe(
  const gtsam::Pose3 & pose, double translation_threshold, double rotation_threshold) const
{
  if (keyframes_.empty()) {
    return true;
  }
  const auto delta = keyframes_.back().odom_pose.between(pose);
  return delta.translation().norm() >= translation_threshold ||
         gtsam::Rot3::Logmap(delta.rotation()).norm() >= rotation_threshold;
}

gtsam::Pose3 PoseGraph::correction() const
{
  return correction_for(map_poses());
}

gtsam::Pose3 PoseGraph::correction_for(const std::vector<gtsam::Pose3> & poses) const
{
  return keyframes_.empty() ? gtsam::Pose3{} : poses.back() * keyframes_.back().odom_pose.inverse();
}

void PoseGraph::add_keyframe(
  std::int64_t stamp_ns, const gtsam::Pose3 & pose, Cloud::ConstPtr cloud,
  std::optional<gtsam::Vector3> up_in_base, std::optional<gtsam::Pose3> wheel_pose,
  std::optional<GravityObservation> gravity, std::optional<WallDirection> wall)
{
  const auto key = keyframes_.size();
  gtsam::NonlinearFactorGraph update;
  auto distance = 0.0;
  if (key == 0) {
    update.emplace_shared<gtsam::PriorFactor<gtsam::Pose3>>(
      key, pose, gtsam::noiseModel::Isotropic::Sigma(6, 1e-4));
  } else {
    const auto & last = keyframes_.back();
    const auto relative = last.odom_pose.between(pose);
    distance = last.distance + relative.translation().norm();
    const double gap_s = static_cast<double>(stamp_ns - last.stamp_ns) * 1e-9;
    update.emplace_shared<gtsam::BetweenFactor<gtsam::Pose3>>(
      key - 1, key, relative, gtsam::noiseModel::Diagonal::Sigmas(odometry_sigmas(relative, gap_s)));
    odometry_edges_.push_back(relative);
  }
  if (up_in_base) {
    update.push_back(attitude_factor(key, *up_in_base));
    has_attitude_observations_ = true;
  }
  gtsam::Values initial;
  initial.insert(key, correction_for(poses_) * pose);
  isam_.update(update, initial);
  if (provisional_) {
    initial.update(key, correction_for(provisional_poses_) * pose);
    provisional_->update(update, initial);
    const auto estimate = provisional_->calculateEstimate();
    provisional_poses_.resize(key + 1);
    for (std::size_t i = 0; i < provisional_poses_.size(); ++i) {
      provisional_poses_[i] = estimate.at<gtsam::Pose3>(i);
    }
  }
  factors_.push_back(update);
  keyframes_.push_back({stamp_ns, pose, std::move(cloud), distance, up_in_base, wheel_pose,
    std::move(gravity), std::move(wall)});
  if (!has_confirmed_loop_ && !has_attitude_observations_) {
    poses_.push_back(pose);
  } else {
    const auto estimate = isam_.calculateEstimate();
    poses_.resize(keyframes_.size());
    for (std::size_t i = 0; i < poses_.size(); ++i) {
      poses_[i] = estimate.at<gtsam::Pose3>(i);
    }
  }
}

bool PoseGraph::loop_consistent_with_odometry(const LoopConstraint & loop) const
{
  const Eigen::LLT<gtsam::Matrix66> measurement(loop.information);
  if (measurement.info() != Eigen::Success) {
    return false;
  }
  gtsam::Pose3 predicted;
  gtsam::Matrix66 covariance = gtsam::Matrix66::Zero();
  for (auto i = loop.target; i < loop.source; ++i) {
    const auto & relative = odometry_edges_[i];
    const double gap_s = static_cast<double>(keyframes_[i + 1].stamp_ns -
      keyframes_[i].stamp_ns) * 1e-9;
    gtsam::Matrix66 previous_jacobian;
    predicted = predicted.compose(relative, previous_jacobian);
    covariance = (previous_jacobian * covariance * previous_jacobian.transpose()).eval();
    covariance.diagonal() += odometry_sigmas(relative, gap_s).array().square().matrix();
  }
  covariance += measurement.solve(gtsam::Matrix66::Identity());
  const Eigen::LLT<gtsam::Matrix66> innovation(covariance);
  if (innovation.info() != Eigen::Success) {
    return false;
  }
  const auto error = predicted.localCoordinates(loop.relative_pose);
  return error.dot(innovation.solve(error)) <= loop_innovation_chi_squared;
}

std::vector<gtsam::Pose3> PoseGraph::optimize_loop(
  gtsam::ISAM2 & solver, const gtsam::NonlinearFactorGraph & update,
  const LoopConstraint & loop, const std::vector<gtsam::Pose3> & before) const
{
  solver.update(update);
  for (int i = 0; i < 5; ++i) {
    solver.update();
  }
  const auto result = solver.calculateEstimate();
  std::vector<gtsam::Pose3> trial;
  trial.reserve(before.size());
  for (std::size_t i = 0; i < before.size(); ++i) {
    const auto estimate = result.at<gtsam::Pose3>(i);
    if (!estimate.matrix().allFinite()) {
      throw std::runtime_error("non_finite_solution");
    }
    if (i > 0) {
      if (!valid_odometry_change(odometry_edges_[i - 1], trial.back().between(estimate))) {
        throw std::runtime_error("odometry_edge_deformation");
      }
    }
    trial.push_back(estimate);
  }
  const auto residual = [&](const auto & estimates) {
      return gtsam::Pose3::Logmap(loop.relative_pose.between(
        estimates[loop.target].between(estimates[loop.source]))).squaredNorm();
    };
  const double previous = residual(before);
  if (previous > 1e-10 && !(residual(trial) < previous)) {
    throw std::runtime_error("loop_residual_not_reduced");
  }
  return trial;
}

std::string PoseGraph::add_loop(const LoopConstraint & loop)
{
  if (loop.target >= loop.source || loop.source >= poses_.size() ||
    !loop.information.allFinite() || !loop.relative_pose.matrix().allFinite())
  {
    return "invalid_loop_constraint";
  }
  if (!loop_consistent_with_odometry(loop)) {
    return "inconsistent_odometry";
  }
  gtsam::NonlinearFactorGraph update;
  std::string reason;
  try {
    const auto model = gtsam::noiseModel::Robust::Create(
      gtsam::noiseModel::mEstimator::Huber::Create(1.345),
      gtsam::noiseModel::Gaussian::Information(loop.information));
    update.emplace_shared<gtsam::BetweenFactor<gtsam::Pose3>>(
      loop.target, loop.source, loop.relative_pose, model);
    if (loop.provisional) {
      auto solver = provisional_ ? *provisional_ : isam_;
      auto poses = optimize_loop(solver, update, loop, map_poses());
      provisional_.emplace(std::move(solver));
      provisional_poses_ = std::move(poses);
      return {};
    }
    auto trial = optimize_loop(isam_, update, loop, poses_);
    factors_.push_back(update);
    has_confirmed_loop_ = true;
    poses_ = std::move(trial);
    provisional_.reset();
    provisional_poses_.clear();
    return {};
  } catch (const std::exception & error) {
    reason = error.what();
  }
  if (loop.provisional) {
    return reason;
  }
  gtsam::Values committed;
  for (std::size_t i = 0; i < poses_.size(); ++i) {
    committed.insert(i, poses_[i]);
  }
  gtsam::ISAM2 restored;
  restored.update(factors_, committed);
  isam_ = std::move(restored);
  return reason;
}

std::optional<PoseGraph::Refinement> PoseGraph::refine(
  std::span<const Keyframe> keys, std::span<const LoopConstraint> loops,
  std::span<const gtsam::Pose3> confirmed_poses, const gtsam::NonlinearFactorGraph & local_scans)
{
  using Factor = gtsam::BetweenFactor<gtsam::Pose3>;
  using Params = gtsam::GncParams<gtsam::LevenbergMarquardtParams>;
  const bool use_gravity = !confirmed_poses.empty();
  if (keys.empty() || loops.empty() || (use_gravity && confirmed_poses.size() != keys.size())) {
    return std::nullopt;
  }
  gtsam::Values values;
  gtsam::NonlinearFactorGraph graph;
  graph.emplace_shared<gtsam::PriorFactor<gtsam::Pose3>>(
    0, keys.front().odom_pose, gtsam::noiseModel::Isotropic::Sigma(6, 1e-4));
  Params::IndexVector known(keys.size());
  std::iota(known.begin(), known.end(), 0);
  for (std::size_t i = 0; i < keys.size(); ++i) {
    values.insert(i, use_gravity ? confirmed_poses[i] : keys[i].odom_pose);
    if (i != 0) {
      const auto relative = keys[i - 1].odom_pose.between(keys[i].odom_pose);
      const double gap_s = (keys[i].stamp_ns - keys[i - 1].stamp_ns) * 1e-9;
      graph.emplace_shared<Factor>(i - 1, i, relative,
        gtsam::noiseModel::Diagonal::Sigmas(odometry_sigmas(relative, gap_s)));
    }
  }
  for (const auto & edge : loops) {
    if (edge.target >= edge.source || edge.source >= keys.size() ||
      !edge.relative_pose.matrix().allFinite() || !edge.information.allFinite() ||
      Eigen::LLT<gtsam::Matrix66>(edge.information).info() != Eigen::Success)
    {
      return std::nullopt;
    }
    graph.emplace_shared<Factor>(edge.target, edge.source, edge.relative_pose,
      gtsam::noiseModel::Gaussian::Information(edge.information));
  }
  for (std::size_t i = 0; i < keys.size(); ++i) {
    if (keys[i].up_in_base) {
      known.push_back(graph.size());
      graph.push_back(attitude_factor(i, *keys[i].up_in_base));
    }
  }
  if (use_gravity) {
    const auto first = graph.size();
    if (!add_gravity_factors(keys, confirmed_poses, graph, values)) {
      return std::nullopt;
    }
    graph.push_back(local_scans);
    for (auto i = first; i < graph.size(); ++i) {
      known.push_back(i);
    }
  }
  Refinement result;
  result.candidates = loops.size();
  Params params;
  params.setKnownInliers(known);
  gtsam::GncOptimizer<Params> solver(graph, values, params);
  solver.setInlierCostThresholdsAtProbability(.999);
  values = solver.optimize();
  const auto weights = solver.getWeights();
  for (std::size_t i = 0; i < loops.size(); ++i) {
    if (weights[keys.size() + i] > .5) {
      ++result.inliers;
    } else {
      graph.remove(keys.size() + i);
    }
  }
  std::vector<bool> constrained(keys.size(), false);
  for (bool refit = true; refit;) {
    refit = false;
    for (std::size_t i = 1; i < keys.size(); ++i) {
      const auto & factor = static_cast<const Factor &>(*graph[i]);
      const auto estimated = values.at<gtsam::Pose3>(i - 1).between(values.at<gtsam::Pose3>(i));
      if (!valid_odometry_change(factor.measured(), estimated)) {
        if (constrained[i]) {
          return std::nullopt;
        }
        graph[i] = boost::make_shared<Factor>(
          i - 1, i, factor.measured(), gtsam::noiseModel::Constrained::All(6));
        constrained[i] = true;
        refit = true;
      }
    }
    if (refit) {
      gtsam::LevenbergMarquardtParams polish;
      polish.setLinearSolverType("MULTIFRONTAL_QR");
      values = gtsam::LevenbergMarquardtOptimizer(graph, values, polish).optimize();
    }
  }
  for (std::size_t i = keys.size(); i < keys.size() + loops.size(); ++i) {
    if (graph[i] && 2 * graph[i]->error(values) > loop_innovation_chi_squared) {
      return std::nullopt;
    }
  }
  const auto rotation = use_gravity ? gravity_alignment(values) : gtsam::Rot3{};
  const auto anchor = keys.front().odom_pose.translation();
  const gtsam::Pose3 alignment(rotation, anchor - rotation.rotate(anchor));
  for (std::size_t i = 0; i < keys.size(); ++i) {
    const auto & estimated = values.at<gtsam::Pose3>(i);
    result.poses.push_back(use_gravity ? alignment * estimated : estimated);
    if (!result.poses.back().matrix().allFinite()) {
      return std::nullopt;
    }
  }
  return result;
}

}  // namespace slam
