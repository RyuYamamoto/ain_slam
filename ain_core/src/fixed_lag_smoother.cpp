// Copyright 2026 Ryu Yamamoto
// SPDX-License-Identifier: Apache-2.0

#include "ain_core/fixed_lag_smoother.hpp"

#include <Eigen/Cholesky>
#include <Eigen/QR>
#include <gtsam/geometry/Pose3.h>
#include <gtsam/linear/JacobianFactor.h>
#include <gtsam/navigation/ImuBias.h>

#include <cmath>
#include <stdexcept>

namespace lio
{
namespace
{

constexpr int state_dimension = 15;
constexpr std::array<int, 3> offsets{0, 6, 9};

class MarginalPrior : public gtsam::NoiseModelFactor3<
    gtsam::Pose3, gtsam::Vector3, gtsam::imuBias::ConstantBias>
{
public:
  MarginalPrior(
    const StateKeyArray & keys, const gtsam::Values & anchor, const gtsam::Matrix & prior)
  : NoiseModelFactor3(gtsam::noiseModel::Unit::Create(prior.rows()), keys[0], keys[1], keys[2]),
    pose_(anchor.at<gtsam::Pose3>(keys[0])),
    velocity_(anchor.at<gtsam::Vector3>(keys[1])),
    bias_(anchor.at<gtsam::imuBias::ConstantBias>(keys[2])),
    square_root_(prior.leftCols(state_dimension)),
    rhs_(prior.col(state_dimension))
  {
  }

  gtsam::Vector evaluateError(
    const gtsam::Pose3 & pose, const gtsam::Vector3 & velocity,
    const gtsam::imuBias::ConstantBias & bias, boost::optional<gtsam::Matrix &> pose_jacobian,
    boost::optional<gtsam::Matrix &> velocity_jacobian,
    boost::optional<gtsam::Matrix &> bias_jacobian) const override
  {
    gtsam::Matrix66 derivative;
    StateVector delta;
    delta << pose_.localCoordinates(pose, boost::none, pose_jacobian ? &derivative : nullptr),
      velocity - velocity_, bias.vector() - bias_.vector();
    if (pose_jacobian) {
      *pose_jacobian = square_root_.leftCols<6>() * derivative;
    }
    if (velocity_jacobian) {
      *velocity_jacobian = square_root_.middleCols<3>(6);
    }
    if (bias_jacobian) {
      *bias_jacobian = square_root_.middleCols<6>(9);
    }
    return square_root_ * delta - rhs_;
  }

private:
  gtsam::Pose3 pose_;
  gtsam::Vector3 velocity_;
  gtsam::imuBias::ConstantBias bias_;
  gtsam::Matrix square_root_;
  gtsam::Vector rhs_;
};

gtsam::Matrix linearize_pair(
  const gtsam::Values & values, const StateKeyArray & current, const StateKeyArray * next,
  const gtsam::NonlinearFactorGraph & unary, const gtsam::NonlinearFactorGraph * incoming)
{
  std::vector<gtsam::JacobianFactor> factors;
  Eigen::Index rows = 0;
  const auto append = [&](const gtsam::NonlinearFactorGraph & graph) {
      for (const auto & nonlinear : graph) {
        if (const auto factor = nonlinear->linearize(values)) {
          factors.emplace_back(gtsam::JacobianFactor(*factor).whiten());
          rows += factors.back().rows();
        }
      }
    };
  append(unary);
  if (incoming) {
    append(*incoming);
  }
  const int columns = next ? 2 * state_dimension + 1 : state_dimension + 1;
  gtsam::Matrix system = gtsam::Matrix::Zero(rows, columns);
  Eigen::Index row = 0;
  for (const auto & factor : factors) {
    const auto place = [&](const StateKeyArray & keys, int start) {
        for (std::size_t k = 0; k < keys.size(); ++k) {
          const auto pos = std::find(factor.begin(), factor.end(), keys[k]);
          if (pos != factor.end()) {
            const auto block = factor.getA(pos);
            system.block(row, start + offsets[k], block.rows(), block.cols()) = block;
          }
        }
      };
    place(current, 0);
    if (next) {
      place(*next, state_dimension);
    }
    system.block(row, columns - 1, factor.rows(), 1) = factor.getb();
    row += factor.rows();
  }
  return system;
}

gtsam::Matrix triangularize(const gtsam::Matrix & system)
{
  const Eigen::HouseholderQR<gtsam::Matrix> qr(system);
  return qr.matrixQR().topRows(std::min(system.rows(), system.cols()))
    .triangularView<Eigen::Upper>();
}

void check_diagonal(const gtsam::Matrix & upper)
{
  if (upper.rows() < state_dimension || !upper.allFinite() ||
    (upper.diagonal().head(state_dimension).array().abs() <= 1e-12).any())
  {
    throw std::runtime_error("singular or non-finite fixed lag system");
  }
}

std::vector<gtsam::Matrix> eliminate_chain(
  const std::vector<gtsam::Matrix> & chain, const double lambda)
{
  std::vector<gtsam::Matrix> conditional;
  conditional.reserve(chain.size());
  gtsam::Matrix boundary(0, state_dimension + 1);
  for (const auto & local : chain) {
    const int damping_rows = lambda > 0.0 ? state_dimension : 0;
    gtsam::Matrix system = gtsam::Matrix::Zero(
      boundary.rows() + local.rows() + damping_rows, local.cols());
    system.topLeftCorner(boundary.rows(), state_dimension) = boundary.leftCols(state_dimension);
    system.col(system.cols() - 1).head(boundary.rows()) = boundary.col(state_dimension);
    system.middleRows(boundary.rows(), local.rows()) = local;
    if (damping_rows) {
      system.bottomLeftCorner(state_dimension, state_dimension).diagonal().setConstant(
        std::sqrt(lambda));
    }
    const auto upper = triangularize(system);
    check_diagonal(upper);
    conditional.push_back(upper.topRows(state_dimension));
    if (local.cols() > state_dimension + 1) {
      const auto retained = std::min<Eigen::Index>(state_dimension, upper.rows() - state_dimension);
      boundary = upper.block(state_dimension, state_dimension, retained, state_dimension + 1);
    }
  }
  return conditional;
}

}  // namespace

gtsam::LevenbergMarquardtParams fixed_lag_parameters()
{
  gtsam::LevenbergMarquardtParams parameters;
  parameters.setLinearSolverType("MULTIFRONTAL_QR");
  parameters.maxIterations = 12;
  parameters.absoluteErrorTol = 1e-7;
  parameters.relativeErrorTol = 1e-7;
  return parameters;
}

gtsam::NonlinearFactor::shared_ptr state_prior(
  const StateKeyArray & keys, const gtsam::Values & anchor, const StateCovariance & covariance)
{
  const Eigen::LLT<StateCovariance> cholesky(covariance);
  if (cholesky.info() != Eigen::Success) {
    throw std::runtime_error("invalid recovery covariance");
  }
  gtsam::Matrix prior = gtsam::Matrix::Zero(state_dimension, state_dimension + 1);
  prior.leftCols<state_dimension>() = cholesky.matrixL().solve(StateCovariance::Identity());
  return boost::make_shared<MarginalPrior>(keys, anchor, prior);
}

FixedLagSmoother::FixedLagSmoother(
  double lag, const gtsam::LevenbergMarquardtParams & parameters)
: lag_(lag), parameters_(parameters)
{
}

double FixedLagSmoother::error(const gtsam::Values & values) const
{
  double result = 0.0;
  for (const auto & state : states_) {
    result += state.unary.error(values) + state.incoming.error(values);
  }
  return result;
}

std::vector<gtsam::Matrix> FixedLagSmoother::linearize(const gtsam::Values & values) const
{
  std::vector<gtsam::Matrix> chain;
  chain.reserve(states_.size());
  for (auto current = states_.begin(); current != states_.end(); ++current) {
    const auto next = std::next(current);
    const bool has_next = next != states_.end();
    chain.push_back(linearize_pair(values, current->keys, has_next ? &next->keys : nullptr,
      current->unary, has_next ? &next->incoming : nullptr));
  }
  return chain;
}

gtsam::VectorValues FixedLagSmoother::back_substitute(
  const std::vector<gtsam::Matrix> & conditional) const
{
  gtsam::VectorValues increments;
  StateVector next_delta = StateVector::Zero();
  for (std::size_t k = conditional.size(); k-- > 0;) {
    const auto & upper = conditional[k];
    StateVector rhs = upper.col(upper.cols() - 1);
    if (k + 1 < conditional.size()) {
      rhs.noalias() -= upper.middleCols<state_dimension>(state_dimension) * next_delta;
    }
    next_delta = upper.leftCols<state_dimension>().triangularView<Eigen::Upper>().solve(rhs);
    const auto & state_keys = states_[k].keys;
    increments.insert(state_keys[0], next_delta.head<6>());
    increments.insert(state_keys[1], next_delta.segment<3>(6));
    increments.insert(state_keys[2], next_delta.tail<6>());
  }
  return increments;
}

bool FixedLagSmoother::update(
  double stamp, const StateKeyArray & keys, const gtsam::Values & initial,
  const gtsam::NonlinearFactorGraph & unary, const gtsam::NonlinearFactorGraph & incoming)
{
  states_.push_back({stamp, keys, unary, incoming});
  values_.insert(initial);
  double current_error = error(values_);
  double lambda = parameters_.lambdaInitial;
  if (!std::isfinite(current_error)) {
    return false;
  }
  bool converged = current_error <= parameters_.errorTol;
  for (std::size_t i = 0; !converged && i < parameters_.maxIterations; ++i) {
    const auto chain = linearize(values_);
    bool accepted = false;
    while (lambda <= parameters_.lambdaUpperBound && !accepted) {
      const auto conditional = eliminate_chain(chain, lambda);
      auto trial = values_.retract(back_substitute(conditional));
      const double trial_error = error(trial);
      const double reduction = current_error - trial_error;
      const double rounding_slack = 1e-13 * std::max(1.0, current_error);
      if (std::isfinite(trial_error) && reduction >= -rounding_slack) {
        converged = reduction <= parameters_.absoluteErrorTol ||
          reduction <= parameters_.relativeErrorTol * current_error;
        values_ = std::move(trial);
        current_error = trial_error;
        lambda /= parameters_.lambdaFactor;
        accepted = true;
      } else {
        lambda *= parameters_.lambdaFactor;
      }
    }
    if (!accepted) {
      return false;
    }
  }
  if (!converged) {
    return false;
  }
  marginalize();
  const auto conditional = eliminate_chain(linearize(values_), 0.0);
  const StateCovariance inverse = conditional.back().leftCols<state_dimension>()
    .triangularView<Eigen::Upper>().solve(StateCovariance::Identity());
  covariance_.noalias() = inverse * inverse.transpose();
  return covariance_.allFinite();
}

void FixedLagSmoother::marginalize()
{
  while (states_.front().stamp < states_.back().stamp - lag_) {
    const auto & expired = states_.front();
    auto & boundary = states_[1];
    const auto upper = triangularize(linearize_pair(
      values_, expired.keys, &boundary.keys, expired.unary, &boundary.incoming));
    check_diagonal(upper);
    const auto retained = std::min<Eigen::Index>(state_dimension, upper.rows() - state_dimension);
    boundary.unary.emplace_shared<MarginalPrior>(boundary.keys, values_,
      upper.block(state_dimension, state_dimension, retained, state_dimension + 1));
    boundary.incoming.resize(0);
    for (const auto key : expired.keys) {
      values_.erase(key);
    }
    states_.pop_front();
  }
}

}  // namespace lio
