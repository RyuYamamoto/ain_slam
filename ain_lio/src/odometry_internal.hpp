// Copyright 2026 Ryu Yamamoto
// SPDX-License-Identifier: Apache-2.0

#ifndef LIDAR_INERTIAL_ODOMETRY__ODOMETRY_INTERNAL_HPP_
#define LIDAR_INERTIAL_ODOMETRY__ODOMETRY_INTERNAL_HPP_

#include "lidar_inertial_odometry/lidar_inertial_odometry.hpp"
#include "map_manager.hpp"

#include <gtsam/navigation/ImuFactor.h>
#include <sophus/se3.hpp>

#include <cstddef>
#include <cstdint>
#include <deque>
#include <memory>
#include <mutex>
#include <optional>
#include <span>
#include <string>
#include <vector>

namespace gtsam
{
class IncrementalFixedLagSmoother;
}

namespace lio
{

struct PointToPlaneObservation;

class ParallelWallHeading
{
public:
  void update(double stamp, const gtsam::Rot3 & imu_delta, PointToPlaneObservation & observation);

private:
  std::optional<gtsam::Vector2> normal_;
  std::optional<gtsam::Rot3> imu_attitude_;
  gtsam::Vector2 imu_normal_{gtsam::Vector2::Zero()};
  double last_stamp_{};
  int observations_{};
  int inconsistent_{};
};

struct WheelTravel
{
  Eigen::Vector2d body{Eigen::Vector2d::Zero()};
  Eigen::Vector2d sigma{Eigen::Vector2d::Zero()};
};

struct Scan
{
  sensor_type::Lidar points;
  std::vector<sensor_type::Imu> imu;
  bool imu_gap{};
  std::size_t queued_scans{};
  std::optional<WheelTravel> wheel_travel;
};

struct PoseAtTime
{
  double stamp;
  Sophus::SE3d pose;
};

class InputBuffer
{
public:
  explicit InputBuffer(double max_imu_gap = 0.03);
  void push(sensor_type::Lidar scan);
  bool push(const sensor_type::Imu & imu);
  void push(const sensor_type::WheelVelocity & velocity);
  void push(const sensor_type::Pose & pose);

  std::optional<Scan> next_scan(std::optional<double> previous_stamp = std::nullopt);
  std::vector<sensor_type::Imu> calibration_imu(
    std::optional<double> last_stamp, double scan_stamp);
  std::optional<sensor_type::Pose> initial_pose();

private:
  const double max_imu_gap_;
  std::mutex mutex_;
  struct PendingScan
  {
    sensor_type::Lidar points;
    double begin;
    double end;
  };
  std::deque<PendingScan> scans_;
  std::deque<sensor_type::Imu> imu_;
  std::deque<sensor_type::WheelVelocity> wheel_velocities_;
  std::deque<sensor_type::Pose> poses_;
};

using PoseCovariance = Eigen::Matrix<double, 6, 6>;

double seconds(std::int64_t stamp_ns);
void deskew(
  sensor_type::Lidar & scan, const Sophus::SE3d & reference, std::span<const PoseAtTime> trajectory);
void deskew_initial(
  sensor_type::Lidar & scan, std::span<const sensor_type::Imu> imu, double gravity,
  const Eigen::Matrix4d & pose, const gtsam::imuBias::ConstantBias & bias,
  const Eigen::Vector3d & velocity = Eigen::Vector3d::Zero(), bool compensate_imu_rotation = false);
PoseCovariance pose_covariance_in_map(
  const PoseCovariance & local, const Eigen::Matrix3d & rotation);

bool registration_observable(const PoseCovariance & hessian, const Eigen::Vector3d & position);

struct PoseCorrection
{
  double translation;
  double rotation;

  bool within(double max_translation, double max_rotation) const
  {
    return translation <= max_translation && rotation <= max_rotation;
  }
};

PoseCorrection pose_correction(
  const Eigen::Matrix4d & predicted, const Eigen::Matrix4d & observation);

std::unique_ptr<MapManager::Registration> prepare_registration(
  const AinLio::LioConfig & config, const PointCloudConstPtr & target);

class FixedLagEstimator
{
public:
  static constexpr double default_lag = 5.0;
  explicit FixedLagEstimator(
    double gravity,
    AinLio::SmootherType type = AinLio::SmootherType::FactorGraph,
    double lag = default_lag, bool compensate_imu_rotation = false);
  ~FixedLagEstimator();

  void initialize(
    double stamp, const Eigen::Matrix4d & pose, const gtsam::imuBias::ConstantBias & bias, double pose_sigma = 1e-6,
    double velocity_sigma = 1e-6, const Eigen::Vector3d & velocity = Eigen::Vector3d::Zero());
  Eigen::Matrix4d prepare_scan(
    sensor_type::Lidar & points, std::span<const sensor_type::Imu> imu,
    const std::optional<WheelTravel> & travel = std::nullopt);
  Eigen::Matrix4d update(
    double stamp, const std::optional<Eigen::Matrix4d> & observation,
    const std::optional<WheelTravel> & travel = std::nullopt);
  std::optional<Eigen::Matrix4d> update(
    double stamp, const Eigen::Matrix4d & predicted, PointToPlaneObservation & observation,
    double max_translation, double max_rotation, bool imu_gap, Eigen::Index minimum_rank = 1,
    const std::optional<WheelTravel> & travel = std::nullopt);
  bool update_imu_only(
    double stamp, std::string * failure = nullptr,
    const std::optional<WheelTravel> & travel = std::nullopt);
  PoseCovariance covariance() const;
  const Eigen::Matrix<double, 15, 15> & state_covariance() const;
  const auto & preintegration() const {return integration_;}
  const auto & state() const {return estimate_;}
  std::size_t window_size() const;
  const auto & bias() const {return bias_;}
  const Eigen::Vector3d & velocity() const {return estimate_.velocity();}

private:
  struct TightlyCoupled;
  bool update_tightly_coupled(
    double stamp, const gtsam::Pose3 & predicted, PointToPlaneObservation * observation,
    double max_translation, double max_rotation, bool imu_gap, Eigen::Index minimum_rank,
    const std::optional<WheelTravel> & travel);

  std::unique_ptr<gtsam::IncrementalFixedLagSmoother> smoother_;
  std::unique_ptr<TightlyCoupled> tightly_coupled_;
  gtsam::PreintegratedImuMeasurements integration_;
  bool compensate_imu_rotation_;
  gtsam::NavState estimate_;
  gtsam::imuBias::ConstantBias bias_;
  gtsam::NavState prediction_;
  std::size_t key_{};
  double initial_stamp_{};
  double stamp_{};
};

}  // namespace lio

#endif
