// Copyright 2026 Ryu Yamamoto
// SPDX-License-Identifier: Apache-2.0

#ifndef AIN_CORE__FIXED_LAG_SMOOTHER_HPP_
#define AIN_CORE__FIXED_LAG_SMOOTHER_HPP_

#include <gtsam/linear/VectorValues.h>
#include <gtsam/nonlinear/LevenbergMarquardtParams.h>
#include <gtsam/nonlinear/NonlinearFactorGraph.h>
#include <gtsam/nonlinear/Values.h>

#include <array>
#include <deque>
#include <vector>

namespace lio
{

using StateCovariance = Eigen::Matrix<double, 15, 15>;
using StateVector = Eigen::Matrix<double, 15, 1>;
using StateKeyArray = std::array<gtsam::Key, 3>;

gtsam::LevenbergMarquardtParams fixed_lag_parameters();
gtsam::NonlinearFactor::shared_ptr state_prior(
  const StateKeyArray & keys, const gtsam::Values & anchor, const StateCovariance & covariance);

class FixedLagSmoother
{
public:
  FixedLagSmoother(double lag, const gtsam::LevenbergMarquardtParams & parameters);
  // The estimator discards the trial smoother on failure.
  bool update(
    double stamp, const StateKeyArray & keys, const gtsam::Values & initial,
    const gtsam::NonlinearFactorGraph & unary, const gtsam::NonlinearFactorGraph & incoming);
  const gtsam::Values & calculateEstimate() const {return values_;}
  const StateCovariance & covariance() const {return covariance_;}
  std::size_t size() const {return states_.size();}

private:
  struct State
  {
    double stamp;
    StateKeyArray keys;
    gtsam::NonlinearFactorGraph unary;
    gtsam::NonlinearFactorGraph incoming;
  };

  double error(const gtsam::Values & values) const;
  std::vector<gtsam::Matrix> linearize(const gtsam::Values & values) const;
  gtsam::VectorValues back_substitute(const std::vector<gtsam::Matrix> & conditional) const;
  void marginalize();

  double lag_;
  gtsam::LevenbergMarquardtParams parameters_;
  std::deque<State> states_;
  gtsam::Values values_;
  StateCovariance covariance_{StateCovariance::Zero()};
};

}  // namespace lio

#endif
