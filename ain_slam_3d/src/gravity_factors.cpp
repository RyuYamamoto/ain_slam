// Copyright 2026 Ryu Yamamoto
// SPDX-License-Identifier: Apache-2.0

#include "gravity_factors.hpp"
#include "pose_graph.hpp"

#include <gtsam/inference/Symbol.h>
#include <Eigen/Cholesky>
#include <Eigen/Eigenvalues>

#include <algorithm>
#include <cmath>

namespace slam
{
namespace
{
constexpr double gravity = 9.80665;
constexpr double acceleration_sigma = .105;
const gtsam::Key up_key = gtsam::Symbol('g', 0);
const gtsam::Key bias_key = gtsam::Symbol('b', 0);
using Jacobian = boost::optional<gtsam::Matrix &>;

class HorizontalPoseFactor : public gtsam::NoiseModelFactor1<gtsam::Pose3>
{
public:
  HorizontalPoseFactor(gtsam::Key key, const gtsam::Pose3 & confirmed)
  : NoiseModelFactorN(gtsam::noiseModel::Isotropic::Sigma(3, 1e-4), key),
    translation_(confirmed.translation())
  {
    gtsam::Vector3 forward = confirmed.rotation().rotate(axis_);
    if (forward.head<2>().squaredNorm() < 1e-8) {
      axis_ = gtsam::Vector3::UnitY();
      forward = confirmed.rotation().rotate(axis_);
    }
    lateral_ = gtsam::Vector3(-forward.y(), forward.x(), 0.) / forward.head<2>().squaredNorm();
  }

  gtsam::Vector evaluateError(const gtsam::Pose3 & pose, Jacobian h_pose) const override
  {
    gtsam::Matrix33 jacobian;
    const auto forward = pose.rotation().rotate(axis_, jacobian);
    if (h_pose) {
      *h_pose = gtsam::Matrix36::Zero();
      h_pose->topRightCorner<2, 3>() = pose.rotation().matrix().topRows<2>();
      h_pose->bottomLeftCorner<1, 3>() = lateral_.transpose() * jacobian;
    }
    const auto delta = pose.translation() - translation_;
    return gtsam::Vector3(delta.x(), delta.y(), lateral_.dot(forward));
  }

  gtsam::NonlinearFactor::shared_ptr clone() const override
  {
    return boost::make_shared<HorizontalPoseFactor>(*this);
  }

private:
  gtsam::Point3 translation_;
  gtsam::Vector3 axis_ = gtsam::Vector3::UnitX();
  gtsam::Vector3 lateral_;
};

class GravityFactor : public gtsam::NoiseModelFactor3<gtsam::Pose3, gtsam::Unit3, gtsam::Vector3>
{
public:
  GravityFactor(gtsam::Key pose, const GravityObservation & observation)
  : NoiseModelFactorN(gtsam::noiseModel::Isotropic::Sigma(3, acceleration_sigma), pose,
      up_key, bias_key), observation_(observation) {}

  gtsam::Vector evaluateError(const gtsam::Pose3 & pose, const gtsam::Unit3 & up,
    const gtsam::Vector3 & bias, Jacobian h_pose, Jacobian h_up, Jacobian h_bias) const override
  {
    const gtsam::Vector3 force = observation_.specific_force - observation_.bias_rotation * bias;
    if (h_pose) {
      *h_pose = gtsam::Matrix36::Zero();
      h_pose->leftCols<3>() = -pose.rotation().matrix() * gtsam::skewSymmetric(force);
    }
    if (h_up) {
      *h_up = -gravity * up.basis();
    }
    if (h_bias) {
      *h_bias = -pose.rotation().matrix() * observation_.bias_rotation;
    }
    return pose.rotation().rotate(force) - gravity * up.unitVector();
  }

  gtsam::NonlinearFactor::shared_ptr clone() const override
  {
    return boost::make_shared<GravityFactor>(*this);
  }

private:
  GravityObservation observation_;
};

class WallFactor : public gtsam::NoiseModelFactor2<gtsam::Pose3, gtsam::Unit3>
{
public:
  WallFactor(gtsam::Key pose, const WallDirection & wall)
  : NoiseModelFactorN(gtsam::noiseModel::Isotropic::Sigma(3, wall.sigma_rad), pose, up_key),
    up_in_base_(wall.up_in_base) {}

  gtsam::Vector evaluateError(const gtsam::Pose3 & pose, const gtsam::Unit3 & up,
    Jacobian h_pose, Jacobian h_up) const override
  {
    if (h_pose) {
      *h_pose = gtsam::Matrix36::Zero();
      h_pose->leftCols<3>() = -pose.rotation().matrix() * gtsam::skewSymmetric(up_in_base_);
    }
    if (h_up) {
      *h_up = -up.basis();
    }
    return pose.rotation().rotate(up_in_base_) - up.unitVector();
  }

  gtsam::NonlinearFactor::shared_ptr clone() const override
  {
    return boost::make_shared<WallFactor>(*this);
  }

private:
  gtsam::Vector3 up_in_base_;
};

std::optional<gtsam::Vector6> estimate_bias_and_gravity(std::span<const Keyframe> keys)
{
  gtsam::Vector6 state = gtsam::Vector6::Zero();
  state[5] = gravity;
  for (int iter = 0; iter < 12; ++iter) {
    gtsam::Matrix66 information = gtsam::Matrix66::Zero();
    gtsam::Vector6 rhs = gtsam::Vector6::Zero();
    double support = 0.;
    for (const auto & key : keys) {
      if (!key.gravity) {
        continue;
      }
      const auto & observation = *key.gravity;
      const auto rotation = key.odom_pose.rotation().matrix();
      gtsam::Matrix36 design;
      design << rotation * observation.bias_rotation, gtsam::Matrix33::Identity();
      const gtsam::Vector3 residual = rotation * observation.specific_force - design * state;
      const double weight = acceleration_sigma / std::max(acceleration_sigma, residual.norm());
      information.noalias() += weight * design.transpose() * design;
      rhs.noalias() += weight * design.transpose() * residual;
      support += weight;
    }
    if (support < 5. || state.tail<3>().norm() < 1.) {
      return std::nullopt;
    }
    const gtsam::Vector3 up = state.tail<3>().normalized();
    information.bottomRightCorner<3, 3>().noalias() += support * up * up.transpose();
    rhs.tail<3>() += support * up * (gravity - state.tail<3>().norm());
    const Eigen::LDLT<gtsam::Matrix66> solver(information);
    if (!solver.isPositive() || solver.vectorD().minCoeff() < 1e-6) {
      return std::nullopt;
    }
    const gtsam::Vector6 delta = solver.solve(rhs);
    state += delta;
    if (delta.norm() < 1e-6 || iter == 11) {
      const gtsam::Matrix66 covariance = solver.solve(gtsam::Matrix66::Identity());
      const double variance = covariance.bottomRightCorner<3, 3>().selfadjointView<Eigen::Lower>()
        .eigenvalues().maxCoeff();
      if (!state.allFinite() || !(variance * acceleration_sigma * acceleration_sigma < .08 * .08)) {
        return std::nullopt;
      }
      return state;
    }
  }
  return std::nullopt;
}

}  // namespace

bool add_gravity_factors(
  std::span<const Keyframe> keys, std::span<const gtsam::Pose3> confirmed_poses,
  gtsam::NonlinearFactorGraph & graph, gtsam::Values & values)
{
  const auto state = estimate_bias_and_gravity(keys);
  if (!state) {
    return false;
  }
  const gtsam::Vector3 bias = state->head<3>();
  const gtsam::Unit3 up(state->tail<3>());
  values.insert(up_key, up);
  values.insert(bias_key, bias);
  std::vector<std::pair<std::int64_t, gtsam::Vector3>> directions;
  for (std::size_t i = 0; i < keys.size(); ++i) {
    const auto & key = keys[i];
    if (!key.gravity) {
      continue;
    }
    const auto & observation = *key.gravity;
    const gtsam::Vector3 force = key.odom_pose.rotation().rotate(
      observation.specific_force - observation.bias_rotation * bias);
    if ((force - gravity * up.unitVector()).norm() > 4. * acceleration_sigma) {
      continue;
    }
    graph.emplace_shared<GravityFactor>(i, observation);
    directions.emplace_back(key.stamp_ns, force.normalized());
  }
  if (directions.size() < 5) {
    return false;
  }
  for (std::size_t i = 0; i < keys.size(); ++i) {
    const auto & key = keys[i];
    graph.emplace_shared<HorizontalPoseFactor>(i, confirmed_poses[i]);
    if (!key.wall) {
      continue;
    }
    auto next = std::lower_bound(directions.begin(), directions.end(), key.stamp_ns,
      [](const auto & sample, auto stamp) {return sample.first < stamp;});
    if (next != directions.begin() && (next == directions.end() ||
      key.stamp_ns - std::prev(next)->first < next->first - key.stamp_ns))
    {
      --next;
    }
    if (std::abs(next->first - key.stamp_ns) > 5'000'000'000LL) {
      continue;
    }
    const auto normal = key.odom_pose.rotation().rotate(key.wall->up_in_base);
    const auto tolerance = 3. * std::hypot(key.wall->sigma_rad, acceleration_sigma / gravity);
    if (normal.dot(next->second) >= std::cos(tolerance)) {
      graph.emplace_shared<WallFactor>(i, *key.wall);
    }
  }
  return true;
}

gtsam::Rot3 gravity_alignment(const gtsam::Values & values)
{
  const auto up = values.at<gtsam::Unit3>(up_key).unitVector();
  return gtsam::Rot3(Eigen::Quaterniond::FromTwoVectors(up, gtsam::Vector3::UnitZ()));
}

}  // namespace slam
