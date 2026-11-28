// Copyright 2026 Ryu Yamamoto
// SPDX-License-Identifier: Apache-2.0

#include "gravity_observation.hpp"

#include <boost/container_hash/hash.hpp>
#include <Eigen/Cholesky>
#include <Eigen/Eigenvalues>

#include <algorithm>
#include <array>
#include <cmath>
#include <unordered_map>
#include <vector>

namespace slam
{
namespace
{
constexpr std::int64_t window_ns = 4'000'000'000LL;
constexpr std::int64_t imu_gap_ns = 100'000'000LL;

struct PlaneSamples
{
  std::size_t count{};
  gtsam::Vector3 sum{gtsam::Vector3::Zero()};
  gtsam::Matrix33 square_sum{gtsam::Matrix33::Zero()};
};

}  // namespace

void GravityWindow::add(
  std::int64_t stamp_ns, const gtsam::Pose3 & pose, const gtsam::Vector3 & imu_in_base,
  std::span<const AccelerationSample> acceleration)
{
  Frame frame{stamp_ns, pose, pose.transformFrom(imu_in_base),
    gtsam::Vector3::Zero(), gtsam::Matrix33::Zero()};
  if (frames_.empty() || stamp_ns <= frames_.back().stamp_ns ||
      stamp_ns - frames_.back().stamp_ns > 500'000'000LL || acceleration.size() < 2 ||
      acceleration.front().first > frames_.back().stamp_ns || acceleration.back().first < stamp_ns)
  {
    frames_.clear();
    frames_.push_back(std::move(frame));
    return;
  }
  const auto & previous = frames_.back();
  const double duration = static_cast<double>(stamp_ns - previous.stamp_ns);
  const auto start = previous.pose.rotation().toQuaternion();
  const auto end = pose.rotation().toQuaternion();
  auto covered = previous.stamp_ns;
  for (std::size_t i = 1; i < acceleration.size(); ++i) {
    const auto & [a, va] = acceleration[i - 1];
    const auto & [b, vb] = acceleration[i];
    const auto lo = std::max(a, previous.stamp_ns);
    const auto hi = std::min(b, stamp_ns);
    if (hi <= lo) {
      continue;
    }
    if (lo != covered || b - a > imu_gap_ns || !va.allFinite() || !vb.allFinite()) {
      break;
    }
    const double midpoint = 0.5 * static_cast<double>(hi - lo);
    const double alpha = (static_cast<double>(lo - a) + midpoint) / static_cast<double>(b - a);
    const double time = (static_cast<double>(lo - previous.stamp_ns) + midpoint) / duration;
    const gtsam::Matrix33 rotation = start.slerp(time, end).toRotationMatrix();
    const double weight = static_cast<double>(hi - lo) / duration;
    frame.force += weight * (rotation * (va + alpha * (vb - va)));
    frame.rotation += weight * rotation;
    covered = hi;
  }
  if (covered != stamp_ns) {
    frames_.clear();
  }
  frames_.push_back(std::move(frame));
  while (frames_.size() > 2 && stamp_ns - frames_[1].stamp_ns >= window_ns) {
    frames_.pop_front();
  }
}

std::optional<GravityObservation> GravityWindow::take()
{
  if (frames_.size() < 3 || frames_.back().stamp_ns - frames_.front().stamp_ns < window_ns) {
    return std::nullopt;
  }
  const auto & first = frames_.front();
  const auto & last = frames_.back();
  const auto half_stamp = first.stamp_ns + (last.stamp_ns - first.stamp_ns) / 2;
  const auto half = std::lower_bound(frames_.begin() + 1, frames_.end() - 1, half_stamp,
    [](const Frame & frame, auto stamp) {return frame.stamp_ns < stamp;});
  const double left = static_cast<double>(half->stamp_ns - first.stamp_ns) * 1e-9;
  const double right = static_cast<double>(last.stamp_ns - half->stamp_ns) * 1e-9;
  const double area = 0.5 * (left + right);
  gtsam::Vector3 force = gtsam::Vector3::Zero();
  gtsam::Matrix33 rotation = gtsam::Matrix33::Zero();
  for (auto it = frames_.begin() + 1; it != frames_.end(); ++it) {
    const auto lo = std::prev(it)->stamp_ns;
    const double dt = static_cast<double>(it->stamp_ns - lo) * 1e-9;
    const double height = it <= half ?
      (static_cast<double>(lo - first.stamp_ns) * 1e-9 + 0.5 * dt) / left :
      (static_cast<double>(last.stamp_ns - it->stamp_ns) * 1e-9 + 0.5 * dt) / right;
    const double weight = height * dt / area;
    force += weight * it->force;
    rotation += weight * it->rotation;
  }
  force -= ((last.imu_position - half->imu_position) / right -
    (half->imu_position - first.imu_position) / left) / area;
  const auto inverse = last.pose.rotation().inverse().matrix();
  const GravityObservation observation{inverse * force, inverse * rotation};
  frames_.erase(frames_.begin(), frames_.end() - 1);
  return observation;
}

std::optional<WallDirection> up_from_walls(
  const pcl::PointCloud<pcl::PointXYZI> & cloud, const gtsam::Rot3 & odom_from_base)
{
  using Cell = std::array<int, 3>;
  std::unordered_map<Cell, PlaneSamples, boost::hash<Cell>> cells;
  for (const auto & point : cloud) {
    const gtsam::Vector3 p = point.getVector3fMap().cast<double>();
    if (!p.allFinite() || p.squaredNorm() > 120. * 120.) {
      continue;
    }
    const Eigen::Vector3i cell = (p / 1.4).array().floor().cast<int>();
    auto & samples = cells[{cell.x(), cell.y(), cell.z()}];
    const gtsam::Vector3 delta = p - 1.4 * cell.cast<double>();
    ++samples.count;
    samples.sum += delta;
    samples.square_sum.noalias() += delta * delta.transpose();
  }
  std::vector<gtsam::Vector3> normals;
  for (const auto & [cell, samples] : cells) {
    if (samples.count < 14) {
      continue;
    }
    const gtsam::Vector3 mean = samples.sum / samples.count;
    const Eigen::SelfAdjointEigenSolver<gtsam::Matrix33> eigen(
      samples.square_sum / samples.count - mean * mean.transpose());
    const auto & d = eigen.eigenvalues();
    if (eigen.info() != Eigen::Success || d[0] >= 0.004 || d[0] >= 0.065 * d[1] || d[1] <= 0.014) {
      continue;
    }
    const gtsam::Vector3 normal = odom_from_base.matrix() * gtsam::Vector3(eigen.eigenvectors().col(0));
    if (std::abs(normal.z()) < 0.14) {
      normals.push_back(normal);
    }
  }
  if (normals.size() < 12) {
    return std::nullopt;
  }
  Eigen::Vector2d tilt = Eigen::Vector2d::Zero();
  for (int iter = 0; iter < 8; ++iter) {
    Eigen::Matrix2d information = Eigen::Matrix2d::Zero();
    Eigen::Vector2d rhs = Eigen::Vector2d::Zero();
    for (const auto & n : normals) {
      const auto xy = n.head<2>();
      const double error = (xy.dot(tilt) + n.z()) / 0.0175;
      const double weight = 1. / (1. + error * error);
      information.noalias() += weight * xy * xy.transpose();
      rhs -= weight * xy * n.z();
    }
    const Eigen::LDLT<Eigen::Matrix2d> factor(information);
    if (!factor.isPositive() || factor.vectorD().minCoeff() < 1e-6) {
      return std::nullopt;
    }
    const Eigen::Vector2d next = factor.solve(rhs);
    const bool converged = (next - tilt).norm() < 1e-6;
    tilt = next;
    if (converged) {
      break;
    }
  }
  Eigen::Matrix2d support = Eigen::Matrix2d::Zero();
  std::vector<double> errors;
  for (const auto & n : normals) {
    const double error = std::abs(n.head<2>().dot(tilt) + n.z());
    errors.push_back(error);
    if (error < 0.035) {
      support.noalias() += n.head<2>() * n.head<2>().transpose();
    }
  }
  const double weakest = support.selfadjointView<Eigen::Lower>().eigenvalues().minCoeff();
  const auto middle = errors.begin() + errors.size() / 2;
  std::nth_element(errors.begin(), middle, errors.end());
  if (weakest < 1.0 || *middle > .06 || !tilt.allFinite()) {
    return std::nullopt;
  }
  const auto up = odom_from_base.unrotate(gtsam::Vector3(tilt.x(), tilt.y(), 1.).normalized());
  return WallDirection{up, std::max(0.012, std::max(0.0175, *middle) / std::sqrt(weakest))};
}

}  // namespace slam
