// Copyright 2026 Ryu Yamamoto
// SPDX-License-Identifier: Apache-2.0

#include "odometry_internal.hpp"
#include "ain_core/fixed_lag_smoother.hpp"
#include "ain_core/point_to_plane.hpp"

#include <gtsam/inference/Symbol.h>
#include <gtsam/nonlinear/Marginals.h>
#include <gtsam/slam/BetweenFactor.h>
#include <gtsam/slam/PriorFactor.h>
#include <gtsam_unstable/nonlinear/BatchFixedLagSmoother.h>
#include <gtsam_unstable/nonlinear/IncrementalFixedLagSmoother.h>

#include <algorithm>
#include <array>
#include <cmath>
#include <stdexcept>
#include <variant>

namespace lio
{
namespace
{

struct StateKeys
{
  explicit StateKeys(std::size_t index)
  : pose(gtsam::Symbol('x', index)), velocity(gtsam::Symbol('v', index)),
    bias(gtsam::Symbol('b', index)) {}

  gtsam::Values values(
    const gtsam::Pose3 & transform, const gtsam::Vector3 & speed,
    const gtsam::imuBias::ConstantBias & imu_bias) const
  {
    gtsam::Values result;
    result.insert(pose, transform);
    result.insert(velocity, speed);
    result.insert(bias, imu_bias);
    return result;
  }

  auto at(double stamp) const -> gtsam::FixedLagSmoother::KeyTimestampMap
  {
    return {{pose, stamp}, {velocity, stamp}, {bias, stamp}};
  }

  StateKeyArray ordered() const {return {pose, velocity, bias};}

  gtsam::Key pose;
  gtsam::Key velocity;
  gtsam::Key bias;
};

constexpr std::array<double, 6> bias_diffusion{
  1.2123362494392119e-04, 1.2123362494392119e-04, 1.2123362494392119e-04,
  8.6572985145653080e-05, 8.6572985145653080e-05, 8.6572985145653080e-05};

class WheelTravelFactor : public gtsam::NoiseModelFactorN<gtsam::Pose3, gtsam::Pose3>
{
public:
  WheelTravelFactor(const StateKeys & previous, const StateKeys & current, const WheelTravel & travel)
  : NoiseModelFactorN(gtsam::noiseModel::Robust::Create(
      gtsam::noiseModel::mEstimator::Huber::Create(1.345),
      gtsam::noiseModel::Diagonal::Sigmas(travel.sigma)), previous.pose, current.pose),
    displacement_(travel.body) {}

  gtsam::Vector evaluateError(
    const gtsam::Pose3 & previous, const gtsam::Pose3 & current,
    boost::optional<gtsam::Matrix &> previous_jacobian,
    boost::optional<gtsam::Matrix &> current_jacobian) const override
  {
    gtsam::Matrix66 a, b, d;
    const auto relative = previous.between(current, a, b);
    const auto motion = gtsam::Pose3::Logmap(relative, d);
    if (previous_jacobian) {
      *previous_jacobian = d.middleRows<2>(3) * a;
    }
    if (current_jacobian) {
      *current_jacobian = d.middleRows<2>(3) * b;
    }
    return motion.segment<2>(3) - displacement_;
  }

private:
  gtsam::Vector2 displacement_;
};

gtsam::NonlinearFactorGraph imu_factors(
  const StateKeys & previous, const StateKeys & current,
  const gtsam::PreintegratedImuMeasurements & integration)
{
  const auto bias_noise = gtsam::noiseModel::Diagonal::Sigmas(
    std::sqrt(integration.deltaTij()) * Eigen::Map<const gtsam::Vector6>(bias_diffusion.data()));
  gtsam::NonlinearFactorGraph graph;
  graph.emplace_shared<gtsam::ImuFactor>(previous.pose, previous.velocity, current.pose,
    current.velocity, previous.bias, integration);
  graph.emplace_shared<gtsam::BetweenFactor<gtsam::imuBias::ConstantBias>>(
    previous.bias, current.bias, gtsam::imuBias::ConstantBias{}, bias_noise);
  return graph;
}

StateCovariance recovery_covariance(
  const StateCovariance & covariance, const gtsam::Pose3 & pose, double duration)
{
  const Eigen::Matrix3d rotation_inverse = pose.rotation().matrix().transpose();
  StateCovariance transition = StateCovariance::Identity();
  transition.block<3, 3>(3, 6) = duration * rotation_inverse;
  StateCovariance result = transition * covariance * transition.transpose();
  constexpr double acceleration_psd = 0.05 * 0.05;
  result.diagonal().head<3>().array() += 0.02 * 0.02 * duration;
  result.diagonal().segment<3>(3).array() +=
    acceleration_psd * duration * duration * duration / 3.0;
  result.diagonal().segment<3>(6).array() += acceleration_psd * duration;
  result.block<3, 3>(3, 6) += (0.5 * acceleration_psd * duration * duration) * rotation_inverse;
  result.block<3, 3>(6, 3) = result.block<3, 3>(3, 6).transpose().eval();
  result.diagonal().tail<6>().array() +=
    Eigen::Map<const gtsam::Vector6>(bias_diffusion.data()).array().square() * duration;
  return 0.5 * (result + result.transpose());
}

gtsam::ISAM2Params smoother_parameters()
{
  gtsam::ISAM2Params params;
  params.relinearizeThreshold = 0.01;
  params.relinearizeSkip = 1;
  params.factorization = gtsam::ISAM2Params::Factorization::QR;
  return params;
}

auto integration_parameters(const double gravity)
{
  auto params = gtsam::PreintegratedImuMeasurements::Params::MakeSharedD(-gravity);
  params->accelerometerCovariance = gtsam::Matrix33::Identity() * (0.05 * 0.05);
  params->gyroscopeCovariance = gtsam::Matrix33::Identity() * (0.02 * 0.02);
  params->integrationCovariance = gtsam::Matrix33::Identity() * (0.001 * 0.001);
  return params;
}

void integrate_interval(
  gtsam::PreintegratedImuMeasurements & integration,
  const sensor_type::Imu & previous, const sensor_type::Imu & next, bool compensate_imu_rotation)
{
  const auto dt = next.stamp - previous.stamp;
  const gtsam::Vector3 omega = 0.5 * (previous.angular_velocity + next.angular_velocity);
  gtsam::Vector3 acceleration = (previous.linear_acceleration + next.linear_acceleration) * 0.5;
  if (compensate_imu_rotation) {
    const auto & bias = integration.biasHat();
    const auto relative = gtsam::Rot3::Expmap(dt * bias.correctGyroscope(omega));
    const auto end = relative.rotate(bias.correctAccelerometer(next.linear_acceleration));
    acceleration = 0.5 * (previous.linear_acceleration + end + bias.accelerometer());
  }
  integration.integrateMeasurement(acceleration, omega, dt);
}

Sophus::SE3d pose_from_nav_state(const gtsam::NavState & state)
{
  return Sophus::SE3d(state.attitude().toQuaternion().normalized(), state.position());
}

void extend_trajectory(
  gtsam::PreintegratedImuMeasurements & integration, const gtsam::NavState & state,
  const gtsam::imuBias::ConstantBias & bias, std::span<const sensor_type::Imu> imu,
  std::vector<PoseAtTime> & trajectory, bool compensate_imu_rotation)
{
  if (imu.empty()) {
    return;
  }
  for (auto previous = imu.begin(), next = previous + 1; next != imu.end(); ++previous, ++next) {
    integrate_interval(integration, *previous, *next, compensate_imu_rotation);
    trajectory.push_back({next->stamp, pose_from_nav_state(integration.predict(state, bias))});
  }
}

}  // namespace

struct FixedLagEstimator::TightlyCoupled
{
  using Backend = std::variant<gtsam::BatchFixedLagSmoother, FixedLagSmoother>;

  TightlyCoupled(AinLio::SmootherType type, double lag)
  : custom(type == AinLio::SmootherType::FixedLag), lag(lag), backend(make_backend()) {}

  Backend make_backend() const
  {
    const auto params = fixed_lag_parameters();
    if (custom) {
      return Backend(std::in_place_type<FixedLagSmoother>, lag, params);
    }
    return Backend(std::in_place_type<gtsam::BatchFixedLagSmoother>, lag, params);
  }

  static std::optional<gtsam::Values> solve(
    Backend & backend, double stamp, const StateKeys & keys, const gtsam::Values & initial,
    const gtsam::NonlinearFactorGraph & unary, const gtsam::NonlinearFactorGraph & incoming)
  {
    if (auto * batch = std::get_if<gtsam::BatchFixedLagSmoother>(&backend)) {
      auto graph = incoming;
      graph.push_back(unary);
      const auto result = batch->update(graph, initial, keys.at(stamp));
      if (!std::isfinite(result.error) || result.iterations >= batch->params().maxIterations) {
        return std::nullopt;
      }
      return batch->calculateEstimate();
    }
    auto & smoother = std::get<FixedLagSmoother>(backend);
    if (!smoother.update(stamp, keys.ordered(), initial, unary, incoming)) {
      return std::nullopt;
    }
    return smoother.calculateEstimate();
  }

  static StateCovariance marginal(
    const Backend & backend, const gtsam::Values & posterior, const StateKeys & keys)
  {
    if (const auto * batch = std::get_if<gtsam::BatchFixedLagSmoother>(&backend)) {
      const gtsam::Marginals marginals(batch->getFactors(), posterior, gtsam::Marginals::QR);
      const auto ordered = keys.ordered();
      const auto joint = marginals.jointMarginalCovariance({keys.pose, keys.velocity, keys.bias});
      StateCovariance covariance;
      constexpr std::array<int, 4> offsets{0, 6, 9, 15};
      for (std::size_t i = 0; i < ordered.size(); ++i) {
        for (std::size_t j = 0; j < ordered.size(); ++j) {
          covariance.block(offsets[i], offsets[j], offsets[i + 1] - offsets[i],
            offsets[j + 1] - offsets[j]) = joint(ordered[i], ordered[j]);
        }
      }
      return 0.5 * (covariance + covariance.transpose());
    }
    return std::get<FixedLagSmoother>(backend).covariance();
  }

  bool custom;
  double lag;
  Backend backend;
  StateCovariance covariance{StateCovariance::Zero()};
};

void deskew_initial(
  sensor_type::Lidar & scan, const std::span<const sensor_type::Imu> imu, const double gravity,
  const Eigen::Matrix4d & pose, const gtsam::imuBias::ConstantBias & bias,
  const Eigen::Vector3d & velocity, bool compensate_imu_rotation)
{
  const auto stamp = seconds(scan.stamp_ns);
  const auto start = std::ranges::lower_bound(imu, stamp, {}, &sensor_type::Imu::stamp);
  const gtsam::Pose3 reference(pose);
  gtsam::NavState state(reference, velocity);
  const auto params = integration_parameters(gravity);
  gtsam::PreintegratedImuMeasurements integration(params, bias);
  if (start != imu.begin()) {
    for (auto sample = imu.begin(); sample != start; ++sample) {
      integrate_interval(integration, *sample, *std::next(sample), compensate_imu_rotation);
    }
    const double dt = integration.deltaTij();
    const auto rotation = reference.rotation() * integration.deltaRij().inverse();
    const gtsam::Vector3 initial_velocity =
      velocity - params->n_gravity * dt - rotation.rotate(integration.deltaVij());
    const gtsam::Point3 position = reference.translation() - initial_velocity * dt -
      0.5 * params->n_gravity * dt * dt - rotation.rotate(integration.deltaPij());
    state = gtsam::NavState(gtsam::Pose3(rotation, position), initial_velocity);
    integration.resetIntegration();
  }
  std::vector<PoseAtTime> trajectory{{imu.front().stamp, pose_from_nav_state(state)}};
  extend_trajectory(integration, state, bias, imu, trajectory, compensate_imu_rotation);
  deskew(scan, trajectory[start - imu.begin()].pose, trajectory);
}

FixedLagEstimator::FixedLagEstimator(
  const double gravity, const AinLio::SmootherType type, const double lag, bool compensate_imu_rotation)
: smoother_(std::make_unique<gtsam::IncrementalFixedLagSmoother>(lag, smoother_parameters())),
  integration_(integration_parameters(gravity)), compensate_imu_rotation_(compensate_imu_rotation)
{
  if (type != AinLio::SmootherType::FactorGraph) {
    tightly_coupled_ = std::make_unique<TightlyCoupled>(type, lag);
  }
}

FixedLagEstimator::~FixedLagEstimator() = default;

void FixedLagEstimator::initialize(
  const double stamp, const Eigen::Matrix4d & pose, const gtsam::imuBias::ConstantBias & bias,
  const double pose_sigma, const double velocity_sigma, const Eigen::Vector3d & velocity)
{
  const StateKeys initial(0);
  const gtsam::Pose3 transform(pose);
  gtsam::NonlinearFactorGraph priors;
  priors.addPrior(initial.pose, transform, gtsam::noiseModel::Isotropic::Sigma(6, pose_sigma));
  priors.addPrior(initial.velocity, velocity,
    gtsam::noiseModel::Isotropic::Sigma(3, velocity_sigma));
  priors.addPrior(initial.bias, bias, gtsam::noiseModel::Isotropic::Sigma(6, 1e-5));
  const auto values = initial.values(transform, velocity, bias);
  if (tightly_coupled_) {
    auto & backend = tightly_coupled_->backend;
    const auto posterior = TightlyCoupled::solve(backend, 0.0, initial, values, priors, {});
    if (!posterior) {
      throw std::runtime_error("fixed lag initialization failed");
    }
    tightly_coupled_->covariance = TightlyCoupled::marginal(backend, *posterior, initial);
  } else {
    smoother_->update(priors, values, initial.at(stamp));
  }
  estimate_ = gtsam::NavState(transform, velocity);
  bias_ = bias;
  initial_stamp_ = stamp_ = stamp;
}

Eigen::Matrix4d FixedLagEstimator::prepare_scan(
  sensor_type::Lidar & points, const std::span<const sensor_type::Imu> imu,
  const std::optional<WheelTravel> & travel)
{
  const auto stamp = seconds(points.stamp_ns);
  const auto offsets = std::span(points.time_offsets);
  const auto first_offset = offsets.empty() ? 0.0 : std::ranges::min(offsets);
  const auto boundary = std::ranges::upper_bound(imu, stamp, {}, &sensor_type::Imu::stamp);
  std::vector<PoseAtTime> trajectory;
  if (!offsets.empty()) {
    trajectory.reserve(imu.size());
  }
  integration_.resetIntegrationAndSetBias(bias_);
  const auto after_first = imu.empty() ? imu.end() : imu.begin() + 1;
  for (auto next = after_first; next < boundary; ++next) {
    const auto & previous = *(next - 1);
    if (first_offset < 0.0 && next->stamp > stamp + first_offset) {
      trajectory.push_back({
        previous.stamp, pose_from_nav_state(integration_.predict(estimate_, bias_))});
    }
    integrate_interval(integration_, previous, *next, compensate_imu_rotation_);
  }
  prediction_ = integration_.predict(estimate_, bias_);
  auto association_origin = estimate_;
  if (travel && integration_.deltaTij() > 0.) {
    auto motion = gtsam::Pose3::Logmap(estimate_.pose().between(prediction_.pose()));
    motion.segment<2>(3) = travel->body;
    const auto pose = estimate_.pose().compose(gtsam::Pose3::Expmap(motion));
    const gtsam::Vector3 shift = (pose.translation() - prediction_.position()) /
      integration_.deltaTij();
    association_origin = gtsam::NavState(estimate_.pose(), estimate_.velocity() + shift);
    prediction_ = gtsam::NavState(pose, prediction_.velocity() + shift);
    for (auto & knot : trajectory) {
      knot.pose.translation() += (knot.stamp - imu.front().stamp) * shift;
    }
  }
  if (!offsets.empty() && !imu.empty()) {
    const auto map_from_base = pose_from_nav_state(prediction_);
    trajectory.push_back({stamp, map_from_base});
    auto lookahead = integration_;
    const auto tail = std::max(after_first, boundary) - 1;
    extend_trajectory(lookahead, association_origin, bias_, imu.last(imu.end() - tail), trajectory,
      compensate_imu_rotation_);
    deskew(points, map_from_base, trajectory);
  }
  return prediction_.pose().matrix();
}

Eigen::Matrix4d FixedLagEstimator::update(
  const double stamp, const std::optional<Eigen::Matrix4d> & observation,
  const std::optional<WheelTravel> & travel)
{
  const StateKeys previous(key_);
  const StateKeys current(key_ + 1);
  const auto initial_pose = observation ? gtsam::Pose3(*observation) : prediction_.pose();
  auto graph = imu_factors(previous, current, integration_);
  if (travel) {
    graph.emplace_shared<WheelTravelFactor>(previous, current, *travel);
  }
  if (observation) {
    graph.addPrior(current.pose, initial_pose, gtsam::noiseModel::Isotropic::Precision(6, 1e6));
  }
  smoother_->update(graph, current.values(initial_pose, prediction_.velocity(), bias_),
    current.at(stamp));
  smoother_->update();

  const auto posterior = smoother_->calculateEstimate();
  estimate_ = gtsam::NavState(posterior.at<gtsam::Pose3>(current.pose),
    posterior.at<gtsam::Vector3>(current.velocity));
  bias_ = posterior.at<gtsam::imuBias::ConstantBias>(current.bias);
  ++key_;
  return estimate_.pose().matrix();
}

bool FixedLagEstimator::update_tightly_coupled(
  const double stamp, const gtsam::Pose3 & predicted, PointToPlaneObservation * observation,
  double max_translation, double max_rotation, const bool imu_gap, Eigen::Index minimum_rank,
  const std::optional<WheelTravel> & travel)
{
  const StateKeys current(key_ + 1);
  const Eigen::Vector3d velocity = imu_gap ? estimate_.velocity() : prediction_.velocity();
  const auto initial = current.values(predicted, velocity, bias_);
  gtsam::NonlinearFactorGraph incoming, priors;
  if (imu_gap) {
    priors.push_back(state_prior(current.ordered(), initial,
      recovery_covariance(tightly_coupled_->covariance, predicted, stamp - stamp_)));
  } else {
    const StateKeys previous(key_);
    incoming = imu_factors(previous, current, integration_);
    if (travel) {
      incoming.emplace_shared<WheelTravelFactor>(previous, current, *travel);
    }
  }
  const double relative_stamp = imu_gap ? 0.0 : stamp - initial_stamp_;
  constexpr int max_trials = 6;
  for (int trial = 0; trial < max_trials; ++trial) {
    auto trial_backend = imu_gap ? tightly_coupled_->make_backend() : tightly_coupled_->backend;
    auto unary = priors;
    if (observation) {
      unary.emplace_shared<PointToPlaneFactor>(current.pose, *observation);
    }
    const auto posterior = TightlyCoupled::solve(
      trial_backend, relative_stamp, current, initial, unary, incoming);
    if (!posterior) {
      return false;
    }
    const auto & pose = posterior->at<gtsam::Pose3>(current.pose);
    const auto & speed = posterior->at<gtsam::Vector3>(current.velocity);
    const auto & bias = posterior->at<gtsam::imuBias::ConstantBias>(current.bias);
    if (!pose.matrix().allFinite() || !speed.allFinite() || !bias.vector().allFinite()) {
      return false;
    }
    if (observation) {
      if (!pose_correction(predicted.matrix(), pose.matrix()).within(max_translation, max_rotation)) {
        return false;
      }
      const auto rank = observation->rank();
      observation->restrict_directions(pose);
      if (observation->rank() < minimum_rank) {
        return false;
      }
      if (observation->rank() != rank) {
        continue;
      }
    }
    const auto covariance = TightlyCoupled::marginal(trial_backend, *posterior, current);
    if (!covariance.allFinite()) {
      return false;
    }
    tightly_coupled_->backend = std::move(trial_backend);
    tightly_coupled_->covariance = covariance;
    estimate_ = gtsam::NavState(pose, speed);
    bias_ = bias;
    ++key_;
    stamp_ = stamp;
    if (imu_gap) {
      initial_stamp_ = stamp;
    }
    return true;
  }
  return false;
}

std::optional<Eigen::Matrix4d> FixedLagEstimator::update(
  double stamp, const Eigen::Matrix4d & predicted, PointToPlaneObservation & observation,
  double max_translation, double max_rotation, bool imu_gap, Eigen::Index minimum_rank,
  const std::optional<WheelTravel> & travel)
{
  if (observation.rank() < minimum_rank) {
    return std::nullopt;
  }
  try {
    if (update_tightly_coupled(
        stamp, gtsam::Pose3(predicted), &observation, max_translation, max_rotation, imu_gap,
        minimum_rank, travel))
    {
      return estimate_.pose().matrix();
    }
  } catch (const gtsam::IndeterminantLinearSystemException &) {
    return std::nullopt;
  } catch (const std::runtime_error &) {
    return std::nullopt;
  }
  return std::nullopt;
}

bool FixedLagEstimator::update_imu_only(
  double stamp, std::string * failure, const std::optional<WheelTravel> & travel)
{
  try {
    if (update_tightly_coupled(stamp, prediction_.pose(), nullptr, 0.0, 0.0, false, 1, travel)) {
      return true;
    }
    if (failure) {
      *failure = "solver returned no estimate";
    }
  } catch (const gtsam::IndeterminantLinearSystemException & error) {
    if (failure) {
      *failure = error.what();
    }
  } catch (const std::runtime_error & error) {
    if (failure) {
      *failure = error.what();
    }
  }
  return false;
}

PoseCovariance FixedLagEstimator::covariance() const
{
  if (tightly_coupled_) {
    return pose_covariance_in_map(
      tightly_coupled_->covariance.topLeftCorner<6, 6>(), estimate_.pose().rotation().matrix());
  }
  return pose_covariance_in_map(
    smoother_->marginalCovariance(StateKeys(key_).pose), estimate_.pose().rotation().matrix());
}

const StateCovariance & FixedLagEstimator::state_covariance() const
{
  return tightly_coupled_->covariance;
}

std::size_t FixedLagEstimator::window_size() const
{
  const auto & backend = tightly_coupled_->backend;
  if (const auto * batch = std::get_if<gtsam::BatchFixedLagSmoother>(&backend)) {
    return batch->timestamps().size() / 3;
  }
  return std::get<FixedLagSmoother>(backend).size();
}

PoseCovariance pose_covariance_in_map(
  const PoseCovariance & local, const Eigen::Matrix3d & rotation)
{
  auto jacobian = PoseCovariance::Zero().eval();
  jacobian.topRightCorner<3, 3>() = rotation;
  jacobian.bottomLeftCorner<3, 3>() = rotation;
  const PoseCovariance covariance = jacobian * local * jacobian.transpose();
  if (!covariance.allFinite()) {
    throw std::runtime_error("non-finite pose covariance");
  }
  return 0.5 * (covariance + covariance.transpose());
}

}  // namespace lio
