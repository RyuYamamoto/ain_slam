// Copyright 2026 Ryu Yamamoto
// SPDX-License-Identifier: Apache-2.0

#include "ain_core/point_to_plane.hpp"

#include <Eigen/Cholesky>
#include <Eigen/Eigenvalues>
#include <Eigen/QR>
#include <flann/algorithms/dist.h>
#include <algorithm>
#include <array>
#include <cmath>
#include <limits>

namespace lio
{
namespace
{

constexpr double tangent_scale = 0.1;
constexpr double point_sigma = 0.05;
constexpr double huber_distance = 0.10;
constexpr double wall_heading_sigma = 0.008726646259971648;

gtsam::Pose3 project_pose(
  const gtsam::Pose3 & reference, const gtsam::Matrix66 & projection, const gtsam::Pose3 & pose,
  gtsam::Matrix66 * derivative)
{
  gtsam::Matrix66 local, retract;
  const auto evaluated = reference.retract(
    projection * reference.localCoordinates(pose, boost::none, derivative ? &local : nullptr),
    boost::none, derivative ? &retract : nullptr);
  if (derivative) {
    *derivative = retract * projection * local;
  }
  return evaluated;
}

gtsam::Vector6 remove_yaw(gtsam::Matrix66 & projection, const gtsam::Rot3 & rotation)
{
  gtsam::Vector6 yaw = gtsam::Vector6::Zero();
  yaw.head<3>() = rotation.unrotate(gtsam::Vector3::UnitZ());
  const gtsam::Vector6 observed = (projection * yaw).normalized();
  projection.noalias() -= observed * observed.transpose();
  return observed;
}

gtsam::Matrix information_directions(
  const gtsam::Matrix66 & information, const gtsam::Matrix & basis, double absolute)
{
  const Eigen::SelfAdjointEigenSolver<gtsam::Matrix> eigen(
    basis.transpose() * information * basis);
  if (eigen.info() != Eigen::Success || !eigen.eigenvalues().allFinite()) {
    return gtsam::Matrix::Zero(6, 0);
  }
  const Eigen::Index observed = (eigen.eigenvalues().array() >= absolute).count();
  return basis * eigen.eigenvectors().rightCols(observed);
}

gtsam::Matrix translation_directions(
  const gtsam::Matrix66 & information, PointToPlaneObservation & observation,
  double relative)
{
  const Eigen::SelfAdjointEigenSolver<gtsam::Matrix33> rotation(information.topLeftCorner<3, 3>());
  if (rotation.info() != Eigen::Success) {
    return gtsam::Matrix::Zero(6, 0);
  }
  const double rank_tolerance = 3.0 * std::numeric_limits<double>::epsilon() *
    rotation.eigenvalues().maxCoeff();
  const gtsam::Vector3 inverse = rotation.eigenvalues().unaryExpr(
    [rank_tolerance](double value) {return value > rank_tolerance ? 1.0 / value : 0.0;});
  const gtsam::Matrix33 coupling =
    rotation.eigenvectors().transpose() * information.topRightCorner<3, 3>();
  // Assess translation after allowing attitude changes to explain the same residuals.
  const gtsam::Matrix33 schur = information.bottomRightCorner<3, 3>() -
    coupling.transpose() * inverse.asDiagonal() * coupling;
  const Eigen::SelfAdjointEigenSolver<gtsam::Matrix33> translation(schur);
  if (translation.info() != Eigen::Success || !translation.eigenvalues().allFinite()) {
    return gtsam::Matrix::Zero(6, 0);
  }
  const double largest = translation.eigenvalues().maxCoeff();
  if (largest > 0.0) {
    observation.translation_information_ratios = translation.eigenvalues().cwiseMax(0.0) / largest;
  }
  const double threshold = std::max(observation.min_information, relative * largest);
  const Eigen::Index observed = (translation.eigenvalues().array() >= threshold).count();
  gtsam::Matrix basis = gtsam::Matrix::Zero(6, 3 + observed);
  basis.topLeftCorner<3, 3>().setIdentity();
  basis.bottomRightCorner(3, observed) = translation.eigenvectors().rightCols(observed);
  return basis;
}

Eigen::Matrix<double, 1, 6> point_jacobian(
  const PointToPlaneResidual & residual, const gtsam::Matrix33 & rotation)
{
  const Eigen::RowVector3d normal = residual.weight * residual.normal.transpose() * rotation;
  Eigen::Matrix<double, 1, 6> jacobian;
  jacobian << residual.point.cross(normal.transpose()).transpose(), normal;
  return jacobian;
}

struct PclSearch
{
  const pcl::KdTreeFLANN<pcl::PointXYZI> & target;
  pcl::Indices indices = pcl::Indices(5);
  std::vector<float> distances = std::vector<float>(5);

  int nearest_five(const pcl::PointXYZI & point)
  {
    return target.nearestKSearch(point, 5, indices, distances);
  }
};

struct Plane
{
  gtsam::Point3 center;
  gtsam::Vector3 normal;
};

template<class Indices>
std::optional<Plane> fit_plane(const PointToPlaneIndex::Cloud & cloud, const Indices & indices)
{
  Eigen::Matrix<double, 3, 5> neighbors;
  for (int i = 0; i < 5; ++i) {
    const pcl::PointXYZI & neighbor = cloud[indices[i]];
    neighbors.col(i) = neighbor.getVector3fMap().cast<double>();
  }
  const gtsam::Point3 center = neighbors.rowwise().mean();
  neighbors.colwise() -= center;
  const Eigen::Matrix3d covariance = neighbors * neighbors.transpose() / 5.0;
  const Eigen::SelfAdjointEigenSolver<Eigen::Matrix3d> plane(covariance);
  const auto & values = plane.eigenvalues();
  if (plane.info() != Eigen::Success || values(1) <= 1e-4 || values(0) > 0.1 * values(1)) {
    return std::nullopt;
  }
  return Plane{center, plane.eigenvectors().col(0)};
}

const auto nearest_plane = [](
  std::size_t, auto & search, const auto & query, const auto & cloud) -> std::optional<Plane> {
    if (search.nearest_five(query) != 5 || search.distances.back() > 1.f) {
      return std::nullopt;
    }
    return fit_plane(cloud, search.indices);
  };

template<class Search, class Target, class FindPlane>
PointToPlaneObservation match_planes(
  const pcl::PointCloud<pcl::PointXYZI> & source, const Target & target,
  const gtsam::Pose3 & reference, double min_information, double min_information_ratio,
  int threads, bool balance_support, const FindPlane & find_plane)
{
  PointToPlaneObservation observation{
    reference, {}, gtsam::Matrix::Zero(6, 0), gtsam::Vector6::Zero(), min_information};
  const auto cloud = target.getInputCloud();
  if (cloud->size() < 5 || source.size() < 20) {
    return observation;
  }
  auto & candidates = observation.residuals;
  candidates.resize(source.size());
  std::vector<std::array<pcl::index_t, 5>> support(balance_support ? source.size() : 0);
  const Eigen::Matrix3d rotation = reference.rotation().matrix();
  const Eigen::Vector3d translation = reference.translation();
  #pragma omp parallel num_threads(threads)
  {
    Search search{target};
    #pragma omp for schedule(static)
    for (std::size_t index = 0; index < source.size(); ++index) {
      const Eigen::Vector3d point = source[index].getVector3fMap().cast<double>();
      const Eigen::Vector3d transformed = rotation * point + translation;
      if (!transformed.allFinite()) {
        continue;
      }
      pcl::PointXYZI query;
      query.getVector3fMap() = transformed.cast<float>();
      if (!query.getVector3fMap().allFinite()) {
        continue;
      }
      const auto plane = find_plane(index, search, query, *cloud);
      if (!plane) {
        continue;
      }

      const auto & [center, normal] = *plane;
      const double distance = std::abs(normal.dot(transformed - center));
      if (distance > 0.30) {
        continue;
      }
      const double weight = distance <= huber_distance ? 1.0 : std::sqrt(huber_distance / distance);
      candidates[index] = {point, center, normal, weight / point_sigma};
      if (balance_support) {
        std::copy_n(search.indices.begin(), 5, support[index].begin());
      }
    }
  }
  gtsam::Matrix66 information = gtsam::Matrix66::Zero();
  std::vector<int> support_counts(balance_support ? cloud->size() : 0);
  if (balance_support) {
    for (std::size_t i = 0; i < candidates.size(); ++i) {
      if (candidates[i].weight > 0.0) {
        for (const auto j : support[i]) {
          ++support_counts[j];
        }
      }
    }
  }
  std::size_t accepted = 0;
  for (std::size_t i = 0; i < candidates.size(); ++i) {
    auto & residual = candidates[i];
    if (residual.weight > 0.0) {
      if (balance_support) {
        double count = 0.0;
        for (const auto j : support[i]) {
          count += support_counts[j];
        }
        residual.weight /= std::sqrt(count / 5.0);
      }
      const auto jacobian = (tangent_scale * point_jacobian(residual, rotation)).eval();
      information.noalias() += jacobian.transpose() * jacobian;
      if (accepted != i) {
        candidates[accepted] = residual;
      }
      ++accepted;
    }
  }
  candidates.resize(accepted);
  if (observation.residuals.size() >= 20) {
    observation.translation_information = information.bottomRightCorner<3, 3>();
    const Eigen::SelfAdjointEigenSolver<gtsam::Matrix> eigen(information);
    if (eigen.info() == Eigen::Success) {
      observation.eigenvalues = eigen.eigenvalues();
      const auto basis = translation_directions(information, observation, min_information_ratio);
      if (basis.cols() != 0) {
        observation.directions = information_directions(information, basis, min_information);
      }
    }
  }
  return observation;
}

}  // namespace

struct PointToPlaneIndex::Scan::Neighborhood
{
  Eigen::Vector3f origin;
  float radius{};
  std::array<std::size_t, 5> indices;
  std::optional<Plane> plane;

  bool contains_five(Search & search, const pcl::PointXYZI & point, const Cloud & cloud) const
  {
    if (radius == 0.f) {
      return false;
    }
    // The sixth neighbor can approach by at most the displacement since the last tree query.
    const float limit = radius - (point.getVector3fMap() - origin).norm();
    if (!(limit > 0.f)) {
      return false;
    }
    flann::L2_Simple<float> distance;
    for (std::size_t i = 0; i < indices.size(); ++i) {
      const auto id = indices[i];
      const float d = distance(point.data, cloud[id].data, 3);
      auto j = i;
      while (j && search.distances[j - 1] > d) {
        search.distances[j] = search.distances[j - 1];
        search.indices[j] = search.indices[j - 1];
        --j;
      }
      search.distances[j] = d;
      search.indices[j] = id;
    }
    // Ties depend on tree traversal order, including ties among the first four.
    return search.distances.back() < limit * limit &&
           std::adjacent_find(search.distances.begin(), search.distances.end()) ==
           search.distances.end();
  }

  std::optional<Plane> find(Search & search, const pcl::PointXYZI & point, const Cloud & cloud)
  {
    const bool cached = radius > 0.f;
    if (!contains_five(search, point, cloud)) {
      const auto bound = search.nearest_five_with_bound(point);
      radius = bound.value_or(0.f);
      if (!bound) {
        return std::nullopt;
      }
      origin = point.getVector3fMap();
    }
    if (cached && indices == search.indices) {
      return search.distances.back() <= 1.f ? plane : std::nullopt;
    }
    if (search.distances.back() > 1.f) {
      radius = 0.f;
      return std::nullopt;
    }
    indices = search.indices;
    plane = fit_plane(cloud, indices);
    return plane;
  }
};

PointToPlaneIndex::Scan::Scan(const Cloud & source, const PointToPlaneIndex & target)
: source_(source), target_(target)
{
}

PointToPlaneIndex::Scan::~Scan() = default;

PointToPlaneObservation PointToPlaneIndex::Scan::match(
  const gtsam::Pose3 & reference, double min_information, double min_information_ratio,
  int threads, bool balance_support)
{
  neighborhoods_.resize(source_.size());
  const auto find = [this](std::size_t index, Search & search, const auto & query,
      const Cloud & cloud) {return neighborhoods_[index].find(search, query, cloud);};
  return match_planes<Search>(
    source_, target_, reference, min_information, min_information_ratio, threads,
    balance_support, find);
}

PointToPlaneObservation match_point_to_plane(
  const pcl::PointCloud<pcl::PointXYZI> & source, const PointToPlaneIndex & target,
  const gtsam::Pose3 & reference, double min_information, double min_information_ratio,
  int threads, bool balance_support)
{
  return match_planes<PointToPlaneIndex::Search>(
    source, target, reference, min_information, min_information_ratio, threads,
    balance_support, nearest_plane);
}

PointToPlaneObservation match_point_to_plane(
  const pcl::PointCloud<pcl::PointXYZI> & source,
  const pcl::KdTreeFLANN<pcl::PointXYZI> & target,
  const gtsam::Pose3 & reference, double min_information, double min_information_ratio,
  int threads, bool balance_support)
{
  return match_planes<PclSearch>(
    source, target, reference, min_information, min_information_ratio, threads,
    balance_support, nearest_plane);
}

std::optional<gtsam::Pose3> PointToPlaneObservation::reassociation_pose() const
{
  if (rank() != 6) {
    return std::nullopt;
  }
  gtsam::Matrix66 information = gtsam::Matrix66::Zero();
  gtsam::Vector6 gradient = gtsam::Vector6::Zero();
  const auto rotation = reference.rotation().matrix();
  const auto translation = reference.translation();
  double cost = 0.0;
  for (const auto & residual : residuals) {
    const auto normal = reference.rotation().unrotate(residual.normal);
    gtsam::Vector6 jacobian;
    jacobian << residual.point.cross(normal), normal;
    const double error = residual.normal.dot(
      rotation * residual.point + translation - residual.center);
    const double weight = residual.weight * residual.weight;
    information.noalias() += weight * jacobian * jacobian.transpose();
    gradient.noalias() += weight * error * jacobian;
    cost += weight * error * error;
  }
  const auto decomposition = information.ldlt();
  if (decomposition.info() != Eigen::Success || !decomposition.isPositive()) {
    return std::nullopt;
  }
  const gtsam::Vector6 step = decomposition.solve(-gradient);
  if (!step.allFinite()) {
    return std::nullopt;
  }
  const auto pose = reference.retract(step);
  const auto trial_rotation = pose.rotation().matrix();
  const auto trial_translation = pose.translation();
  double trial_cost = 0.0;
  for (const auto & residual : residuals) {
    const double error = residual.normal.dot(
      trial_rotation * residual.point + trial_translation - residual.center);
    trial_cost += residual.weight * residual.weight * error * error;
  }
  if (!(trial_cost < cost)) {
    return std::nullopt;
  }
  return pose;
}

void PointToPlaneObservation::restrict_directions(const gtsam::Pose3 & pose)
{
  gtsam::Matrix66 point_projection = directions * directions.transpose();
  if (wall_heading) {
    remove_yaw(point_projection, reference.rotation());
  }
  gtsam::Matrix66 chart;
  const auto evaluated = reference.retract(
    point_projection * reference.localCoordinates(pose), boost::none, chart);
  const auto rotation = evaluated.rotation().matrix();
  gtsam::Matrix66 information = gtsam::Matrix66::Zero();
  for (const auto & residual : residuals) {
    const auto jacobian = (tangent_scale * point_jacobian(residual, rotation) * chart).eval();
    information.noalias() += jacobian.transpose() * jacobian;
  }
  const auto restricted = information_directions(information, directions, min_information);
  if (restricted.cols() < rank()) {
    directions = restricted;
    if (wall_heading) {
      gtsam::Vector6 yaw = gtsam::Vector6::Zero();
      yaw.head<3>() = reference.rotation().unrotate(gtsam::Vector3::UnitZ());
      if ((directions.transpose() * yaw).squaredNorm() < 0.75) {
        wall_heading.reset();
      }
    }
  }
}

PointToPlaneFactor::PointToPlaneFactor(gtsam::Key key, const PointToPlaneObservation & observation)
: gtsam::NoiseModelFactor1<gtsam::Pose3>(
    gtsam::noiseModel::Unit::Create(std::min<std::size_t>(observation.residuals.size(), 13) +
    observation.wall_heading.has_value()), key),
  reference_(observation.reference),
  projected_(observation.rank() < 6 || observation.wall_heading.has_value()),
  projection_(observation.directions * observation.directions.transpose()),
  wall_heading_(observation.wall_heading)
{
  gtsam::Matrix coefficients(observation.residuals.size(), 13);
  for (Eigen::Index row = 0; row < coefficients.rows(); ++row) {
    const auto & residual = observation.residuals[row];
    for (int axis = 0; axis < 3; ++axis) {
      coefficients.block<1, 3>(row, 3 * axis) =
        residual.weight * residual.point(axis) * residual.normal.transpose();
    }
    coefficients.block<1, 3>(row, 9) = residual.weight * residual.normal.transpose();
    coefficients(row, 12) = -residual.weight * residual.normal.dot(residual.center);
  }
  const Eigen::HouseholderQR<Eigen::Ref<gtsam::Matrix>> qr(coefficients);
  coefficients_ = qr.matrixQR()
    .topRows(std::min<Eigen::Index>(coefficients.rows(), 13)).triangularView<Eigen::Upper>();
  if (wall_heading_) {
    if (observation.rank() < 6) {
      wall_projection_ = projection_;
    }
    const auto yaw = remove_yaw(projection_, reference_.rotation());
    const auto rotation = reference_.rotation().matrix();
    const gtsam::Matrix33 change = rotation * gtsam::skewSymmetric(yaw.head<3>());
    Eigen::Matrix<double, 13, 1> tangent;
    tangent << Eigen::Map<const Eigen::Matrix<double, 9, 1>>(change.data()),
      rotation * yaw.tail<3>(), 0.0;
    const gtsam::Vector heading = coefficients_ * tangent;
    const gtsam::Vector lateral = coefficients_.middleCols<3>(9) * wall_heading_->normal_in_map;
    if (heading.squaredNorm() > 0.0 && lateral.squaredNorm() > 0.0) {
      // A map yaw mismatch can mimic a lateral shift when returns lie mostly ahead of the sensor.
      const gtsam::Vector independent =
        lateral - heading.dot(lateral) * heading / heading.squaredNorm();
      const double scale = independent.squaredNorm() > 1e-12 * lateral.squaredNorm() ?
        std::sqrt(lateral.squaredNorm() / independent.squaredNorm()) : 0.0;
      const Eigen::RowVectorXd row =
        (lateral - scale * independent).transpose() * coefficients_ / lateral.squaredNorm();
      coefficients_.noalias() -= lateral * row;
    }
  }
}

gtsam::Matrix PointToPlaneFactor::observed_jacobian(
  const gtsam::Pose3 & pose, double min_information, double min_information_ratio) const
{
  gtsam::Matrix jacobian;
  evaluateError(pose, jacobian);
  const gtsam::Matrix scaled = tangent_scale * jacobian;
  const gtsam::Matrix66 information = scaled.transpose() * scaled;
  PointToPlaneObservation observation{pose, {}, {}, gtsam::Vector6::Zero(), min_information};
  const auto basis = translation_directions(information, observation, min_information_ratio);
  if (!basis.cols()) {
    return gtsam::Matrix(0, 6);
  }
  const auto directions = information_directions(information, basis, min_information);
  return directions.cols() ? gtsam::Matrix(jacobian * directions * directions.transpose()) :
    gtsam::Matrix(0, 6);
}

gtsam::Pose3 PointToPlaneFactor::projected_pose(
  const gtsam::Pose3 & pose, gtsam::Matrix66 * derivative) const
{
  if (!projected_) {
    if (derivative) {
      derivative->setIdentity();
    }
    return pose;
  }
  return project_pose(reference_, projection_, pose, derivative);
}

gtsam::Vector PointToPlaneFactor::evaluateError(
  const gtsam::Pose3 & pose, boost::optional<gtsam::Matrix &> jacobian) const
{
  gtsam::Matrix66 chain;
  const auto evaluated = projected_pose(pose, jacobian ? &chain : nullptr);
  const auto rotation = evaluated.rotation().matrix();
  Eigen::Matrix<double, 13, 1> coordinates;
  coordinates << Eigen::Map<const Eigen::Matrix<double, 9, 1>>(rotation.data()),
    evaluated.translation(), 1.0;
  if (jacobian) {
    Eigen::Matrix<double, 13, 6> derivative = Eigen::Matrix<double, 13, 6>::Zero();
    for (int axis = 0; axis < 3; ++axis) {
      derivative.block<3, 3>(3 * axis, 0) =
        -rotation * gtsam::skewSymmetric(gtsam::Vector3::Unit(axis));
    }
    derivative.block<3, 3>(9, 3) = rotation;
    *jacobian = coefficients_ * derivative * chain;
  }
  const gtsam::Vector point_error = coefficients_ * coordinates;
  if (!wall_heading_) {
    return point_error;
  }
  gtsam::Matrix66 wall_chain = gtsam::Matrix66::Identity();
  const auto wall_pose = wall_projection_ ?
    project_pose(reference_, *wall_projection_, pose, jacobian ? &wall_chain : nullptr) : pose;
  const gtsam::Vector3 normal = wall_pose.rotation().unrotate(wall_heading_->normal_in_map);
  const auto & tangent = wall_heading_->tangent_in_scan;
  gtsam::Vector error(point_error.size() + 1);
  error << point_error, normal.dot(tangent) / wall_heading_sigma;
  if (jacobian) {
    jacobian->conservativeResize(error.size(), Eigen::NoChange);
    Eigen::Matrix<double, 1, 6> derivative = Eigen::Matrix<double, 1, 6>::Zero();
    derivative.head<3>() = tangent.cross(normal).transpose() / wall_heading_sigma;
    jacobian->bottomRows<1>() = derivative * wall_chain;
  }
  return error;
}

}  // namespace lio
