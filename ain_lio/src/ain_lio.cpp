// Copyright 2026 Ryu Yamamoto
// SPDX-License-Identifier: Apache-2.0

#include "odometry_internal.hpp"
#include "ain_core/point_to_plane.hpp"

#include <fast_gicp/gicp/impl/fast_gicp_impl.hpp>
#include <pcl/filters/crop_box.h>
#include <pcl/filters/voxel_grid.h>
#include <tbb/blocked_range.h>
#include <tbb/parallel_for.h>

#include <Eigen/Eigenvalues>

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdio>
#include <functional>
#include <numbers>
#include <stdexcept>
#include <utility>
#include <vector>

namespace lio
{
namespace
{

class FastVGICP : public MapManager::Registration
{
public:
  void prepare_target(const PointCloudConstPtr & cloud)
  {
    setInputTarget(cloud);
    setSearchMethodTarget(target_kdtree_, true);
    calculate_covariances<PointType>(target_, *target_kdtree_, target_covs_);
    voxelmap_ = std::make_unique<fast_gicp::GaussianVoxelMap<PointType>>(
      voxel_resolution_, voxel_mode_);
    voxelmap_->create_voxelmap(*target_, target_covs_);
  }

private:
  void computeTransformation(PointCloudSource & output, const Matrix4 & guess) override
  {
    // The immutable target has already been voxelized on the map worker.
    final_hessian_.setZero();
    fast_gicp::FastGICP<PointType, PointType>::computeTransformation(output, guess);
  }

  double linearize(
    const Eigen::Isometry3d & pose, PoseCovariance * hessian, Eigen::Matrix<double, 6, 1> * rhs) override
  {
    const double cost = MapManager::Registration::linearize(pose, hessian, rhs);
    // An LM step can converge without updating the stored Hessian.
    if (hessian) {
      final_hessian_ = *hessian;
    }
    return cost;
  }
};

std::optional<double> fit_wall_slope(const std::vector<gtsam::Vector2> & points)
{
  constexpr double bin_width = 0.15;
  std::array<int, 40> histogram{};
  for (const auto & point : points) {
    ++histogram[static_cast<std::size_t>(std::abs(point.y()) / bin_width)];
  }
  const auto peak = std::ranges::max_element(histogram);
  const double center = (std::distance(histogram.begin(), peak) + 0.5) * bin_width;
  gtsam::Vector2 mean = gtsam::Vector2::Zero();
  gtsam::Matrix2 sum = gtsam::Matrix2::Zero();
  int count = 0;
  for (const auto & point : points) {
    if (std::abs(std::abs(point.y()) - center) <= 0.20) {
      mean += point;
      sum.noalias() += point * point.transpose();
      ++count;
    }
  }
  if (count < 30) {
    return std::nullopt;
  }
  const gtsam::Matrix2 covariance = sum / count - (mean / count) * (mean / count).transpose();
  if (covariance(0, 0) < 3.0) {
    return std::nullopt;
  }
  const double slope = covariance(0, 1) / covariance(0, 0);
  if (covariance(1, 1) - slope * covariance(0, 1) > 0.0064) {
    return std::nullopt;
  }
  return slope;
}

std::optional<gtsam::Vector2> parallel_wall_normal(const PointToPlaneObservation & observation)
{
  gtsam::Matrix2 normals = gtsam::Matrix2::Zero();
  for (const auto & residual : observation.residuals) {
    if (std::abs(residual.normal.z()) < 0.20) {
      const gtsam::Vector2 normal = residual.normal.head<2>();
      normals.noalias() += normal * normal.transpose();
    }
  }
  const Eigen::SelfAdjointEigenSolver<gtsam::Matrix2> eigen(normals);
  if (eigen.info() != Eigen::Success || eigen.eigenvalues()(1) < 60.0 ||
    eigen.eigenvalues()(1) < 4.0 * eigen.eigenvalues()(0))
  {
    return std::nullopt;
  }
  const gtsam::Vector2 normal = eigen.eigenvectors().col(1);
  const gtsam::Vector2 tangent(-normal.y(), normal.x());
  const Eigen::Matrix3d rotation = observation.reference.rotation().matrix();
  std::array<std::vector<gtsam::Vector2>, 2> sides;
  for (const auto & residual : observation.residuals) {
    if (std::abs(residual.normal.z()) >= 0.20 ||
      std::abs(residual.normal.head<2>().dot(normal)) < 0.96)
    {
      continue;
    }
    const gtsam::Vector2 point = (rotation * residual.point).head<2>();
    const double x = point.dot(tangent);
    const double y = point.dot(normal);
    if (std::abs(x) < 10.0 && std::abs(y) > 0.45 && std::abs(y) < 5.9) {
      sides[y > 0.0].emplace_back(x, y);
    }
  }
  const auto first = fit_wall_slope(sides[0]);
  const auto second = fit_wall_slope(sides[1]);
  if (!first || !second || std::abs(*first - *second) > 0.0175) {
    return std::nullopt;
  }
  return (normal - 0.5 * (*first + *second) * tangent).normalized();
}

class ImuCalibration
{
public:
  explicit ImuCalibration(const AinLio::LioConfig & config)
  : duration_(config.imu_calibration_time),
    gravity_(config.gravity),
    max_imu_gap_(config.max_imu_gap),
    max_angular_velocity_(config.imu_calibration_max_angular_velocity),
    max_acceleration_deviation_(config.imu_calibration_max_acceleration_deviation),
    max_acceleration_stddev_(config.imu_calibration_max_acceleration_stddev)
  {
    const auto positive = [](double value) {return std::isfinite(value) && value > 0.0;};
    if (!std::isfinite(duration_) || duration_ < 0.0 || !positive(gravity_) ||
      !positive(max_angular_velocity_) || !positive(max_acceleration_deviation_) ||
      !positive(max_acceleration_stddev_) || max_acceleration_deviation_ >= gravity_)
    {
      throw std::invalid_argument("invalid stationary IMU calibration parameters");
    }
  }

  bool ready() const {return bias_.has_value();}
  std::optional<double> last_stamp() const {return last_stamp_;}

  void add(const std::span<const sensor_type::Imu> imu)
  {
    for (const auto & sample : imu) {
      if (last_stamp_ && sample.stamp - *last_stamp_ > max_imu_gap_) {
        reset();
      }
      last_stamp_ = sample.stamp;
      if (sample.angular_velocity.norm() > max_angular_velocity_ ||
        std::abs(sample.linear_acceleration.norm() - gravity_) > max_acceleration_deviation_)
      {
        reset();
        continue;
      }
      if (samples_ == 0) {
        start_stamp_ = sample.stamp;
      }
      ++samples_;
      const auto delta = (sample.linear_acceleration - acceleration_mean_).eval();
      acceleration_mean_ += delta / static_cast<double>(samples_);
      acceleration_squared_error_ += delta.dot(sample.linear_acceleration - acceleration_mean_);
      angular_velocity_sum_ += sample.angular_velocity;
      if (samples_ > 1 && sample.stamp - start_stamp_ >= duration_) {
        const auto variance = acceleration_squared_error_ / static_cast<double>(samples_ - 1);
        if (variance <= max_acceleration_stddev_ * max_acceleration_stddev_ &&
          std::abs(acceleration_mean_.norm() - gravity_) <= max_acceleration_deviation_)
        {
          estimate_bias();
        } else {
          reset();
        }
      }
    }
  }

  const auto & bias() const {return bias_.value();}
  const auto & orientation() const {return orientation_;}

private:
  void reset()
  {
    samples_ = 0;
    acceleration_mean_.setZero();
    acceleration_squared_error_ = 0.0;
    angular_velocity_sum_.setZero();
    bias_.reset();
  }

  void estimate_bias()
  {
    const auto count = static_cast<double>(samples_);
    const Eigen::Vector3d up = acceleration_mean_.normalized();
    const Eigen::Vector3d forward_axis =
      std::abs(up.x()) < 0.99 ? Eigen::Vector3d::UnitX() : Eigen::Vector3d::UnitY();
    const Eigen::Vector3d lateral = up.cross(forward_axis).normalized();
    const Eigen::Vector3d forward = lateral.cross(up).normalized();
    Eigen::Matrix3d base_to_level;
    base_to_level.row(0) = forward.transpose();
    base_to_level.row(1) = lateral.transpose();
    base_to_level.row(2) = up.transpose();
    orientation_ = Eigen::Quaterniond(base_to_level).normalized().toRotationMatrix();
    bias_.emplace(acceleration_mean_ - gravity_ * up, angular_velocity_sum_ / count);
  }

  double duration_;
  double gravity_;
  double max_imu_gap_;
  double max_angular_velocity_;
  double max_acceleration_deviation_;
  double max_acceleration_stddev_;
  double start_stamp_{};
  std::optional<double> last_stamp_;
  std::size_t samples_{};
  Eigen::Vector3d acceleration_mean_{Eigen::Vector3d::Zero()};
  double acceleration_squared_error_{};
  Eigen::Vector3d angular_velocity_sum_{Eigen::Vector3d::Zero()};
  std::optional<gtsam::imuBias::ConstantBias> bias_;
  Eigen::Matrix3d orientation_;
};

bool registration_usable(MapManager::Registration & registration)
{
  const auto pose = registration.getFinalTransformation();
  return registration.hasConverged() && pose.allFinite() &&
         registration_observable(
    registration.getFinalHessian(), pose.topRightCorner<3, 1>().cast<double>());
}

double milliseconds(MapManager::Clock::duration duration)
{
  return std::chrono::duration<double, std::milli>(duration).count();
}

}  // namespace

void ParallelWallHeading::update(
  double stamp, const gtsam::Rot3 & imu_delta, PointToPlaneObservation & observation)
{
  if (stamp <= last_stamp_ || stamp - last_stamp_ > 0.6) {
    *this = {};
  } else if (imu_attitude_) {
    *imu_attitude_ = imu_attitude_->compose(imu_delta);
  }
  const auto normal = parallel_wall_normal(observation);
  if (!normal) {
    return;
  }
  last_stamp_ = stamp;
  const auto & rotation = observation.reference.rotation();
  if (!normal_ || std::abs(normal_->dot(*normal)) < 0.995) {
    normal_ = normal;
    imu_attitude_ = rotation;
    imu_normal_ = *normal;
    observations_ = 1;
    inconsistent_ = 0;
    return;
  }
  const gtsam::Vector2 aligned = *normal * (normal_->dot(*normal) < 0.0 ? -1.0 : 1.0);
  const gtsam::Vector3 normal_in_scan = rotation.unrotate(
    gtsam::Vector3(aligned.x(), aligned.y(), 0.0));
  const gtsam::Vector2 imu_normal = imu_attitude_->rotate(normal_in_scan).head<2>().normalized();
  if (inconsistent_ == 5) {
    return;
  }
  if (std::abs(imu_normal.dot(imu_normal_)) < 0.99939) {
    ++inconsistent_;
    return;
  }
  inconsistent_ = 0;
  if (observations_ < 6) {
    if (normal_->dot(aligned) < 0.9998) {
      normal_ = aligned;
      imu_normal_ = imu_normal;
      observations_ = 1;
    } else {
      *normal_ = (observations_ * *normal_ + aligned).normalized();
      ++observations_;
    }
    return;
  }
  if (normal_->dot(aligned) < 0.9998) {
    return;
  }
  gtsam::Vector6 yaw = gtsam::Vector6::Zero();
  yaw.head<3>() = rotation.unrotate(gtsam::Vector3::UnitZ());
  if ((observation.directions.transpose() * yaw).squaredNorm() < 0.75) {
    return;
  }
  const gtsam::Vector3 tangent(-aligned.y(), aligned.x(), 0.0);
  observation.wall_heading = WallHeadingObservation{
    rotation.unrotate(tangent), gtsam::Vector3(normal_->x(), normal_->y(), 0.0)};
}

double seconds(const std::int64_t stamp_ns)
{
  return static_cast<double>(stamp_ns) / 1e9;
}

PoseCorrection pose_correction(
  const Eigen::Matrix4d & predicted, const Eigen::Matrix4d & observation)
{
  const double translation =
    (observation.topRightCorner<3, 1>() - predicted.topRightCorner<3, 1>()).norm();
  const double rotation = Eigen::AngleAxisd(
    predicted.topLeftCorner<3, 3>().transpose() * observation.topLeftCorner<3, 3>()).angle();
  return {translation, rotation};
}

bool registration_observable(const PoseCovariance & hessian, const Eigen::Vector3d & position)
{
  if (!hessian.allFinite()) {
    return false;
  }
  // FastVGICP applies left perturbations about the map origin.
  auto shift = PoseCovariance::Identity().eval();
  shift.bottomLeftCorner<3, 3>() = Sophus::SO3d::hat(position);
  const PoseCovariance centered = shift.transpose() * hessian * shift;
  if (!centered.allFinite()) {
    return false;
  }
  const double rotation_scale = centered.topLeftCorner<3, 3>().trace() / 3.0;
  const double translation_scale = centered.bottomRightCorner<3, 3>().trace() / 3.0;
  if (rotation_scale <= 0.0 || translation_scale <= 0.0) {
    return false;
  }
  const Eigen::Matrix<double, 6, 1> scaling = (Eigen::Matrix<double, 6, 1>() <<
    Eigen::Vector3d::Constant(1.0 / std::sqrt(rotation_scale)),
    Eigen::Vector3d::Constant(1.0 / std::sqrt(translation_scale))).finished();
  const PoseCovariance normalized = scaling.asDiagonal() * centered * scaling.asDiagonal();
  const Eigen::LDLT<PoseCovariance> decomposition(normalized);
  return decomposition.info() == Eigen::Success && decomposition.vectorD().minCoeff() > 1e-6;
}

InputBuffer::InputBuffer(const double max_imu_gap) : max_imu_gap_(max_imu_gap)
{
  if (!std::isfinite(max_imu_gap_) || max_imu_gap_ <= 0.0) {
    throw std::invalid_argument("max_imu_gap must be finite and positive");
  }
}

void InputBuffer::push(sensor_type::Lidar scan)
{
  if (!scan.raw_points || scan.raw_points->empty()) {
    throw std::invalid_argument("empty LiDAR scan");
  }
  if (!scan.time_offsets.empty() && scan.time_offsets.size() != scan.raw_points->size()) {
    throw std::invalid_argument("LiDAR point and time offset counts differ");
  }
  const auto stamp = seconds(scan.stamp_ns);
  double begin = stamp;
  double end = stamp;
  for (const double offset : scan.time_offsets) {
    if (!std::isfinite(offset)) {
      throw std::invalid_argument("non-finite LiDAR point time offset");
    }
    const double time = stamp + offset;
    begin = std::min(begin, time);
    end = std::max(end, time);
  }
  std::scoped_lock lock(mutex_);
  if (scans_.size() == 20) {
    std::fprintf(stderr, "LiDAR buffer full, dropping %lld\n",
      static_cast<long long>(scans_.front().points.stamp_ns));
    scans_.pop_front();
  }
  scans_.push_back({std::move(scan), begin, end});
}

bool InputBuffer::push(const sensor_type::Imu & imu)
{
  std::scoped_lock lock(mutex_);
  if (!std::isfinite(imu.stamp) || !imu.linear_acceleration.allFinite() ||
    !imu.angular_velocity.allFinite() || (!imu_.empty() && imu.stamp <= imu_.back().stamp))
  {
    return false;
  }
  const bool ready = !scans_.empty() && imu.stamp >= scans_.front().end &&
    (imu_.empty() || imu_.back().stamp < scans_.front().end);
  imu_.push_back(imu);
  while (imu_.front().stamp < imu.stamp - 5.0) {
    imu_.pop_front();
  }
  return ready;
}

void InputBuffer::push(const sensor_type::Pose & pose)
{
  std::scoped_lock lock(mutex_);
  poses_.push_back(pose);
}

void InputBuffer::push(const sensor_type::WheelVelocity & velocity)
{
  std::scoped_lock lock(mutex_);
  if (!std::isfinite(velocity.stamp) || !velocity.body.allFinite() ||
    !velocity.sigma.allFinite() || (velocity.sigma.array() <= 0.).any() ||
    (!wheel_velocities_.empty() && velocity.stamp <= wheel_velocities_.back().stamp))
  {
    return;
  }
  wheel_velocities_.push_back(velocity);
  while (wheel_velocities_.front().stamp < velocity.stamp - 5.0) {
    wheel_velocities_.pop_front();
  }
}

std::optional<sensor_type::Pose> InputBuffer::initial_pose()
{
  std::scoped_lock lock(mutex_);
  if (poses_.empty()) {
    return std::nullopt;
  }
  auto pose = std::move(poses_.front());
  poses_.pop_front();
  return pose;
}

std::vector<sensor_type::Imu> InputBuffer::calibration_imu(
  const std::optional<double> last_stamp, const double scan_stamp)
{
  std::scoped_lock lock(mutex_);
  const auto end = std::ranges::upper_bound(imu_, scan_stamp, {}, &sensor_type::Imu::stamp);
  const auto begin = last_stamp ?
    std::ranges::upper_bound(imu_.begin(), end, *last_stamp, {}, &sensor_type::Imu::stamp) :
    imu_.begin();
  return {begin, end};
}

std::optional<Scan> InputBuffer::next_scan(const std::optional<double> previous_stamp)
{
  std::scoped_lock lock(mutex_);
  while (!scans_.empty() && !imu_.empty()) {
    const auto & front = scans_.front();
    const double stamp = seconds(front.points.stamp_ns);
    const double begin = front.begin;
    const double end = front.end;
    if (imu_.back().stamp < end) {
      return std::nullopt;
    }
    Scan scan{std::move(scans_.front().points), {}, false, 0, std::nullopt};
    scans_.pop_front();
    scan.queued_scans = scans_.size();
    if (begin < imu_.front().stamp ||
      (previous_stamp && (stamp <= *previous_stamp || begin < *previous_stamp)))
    {
      std::fprintf(stderr, "LiDAR has no usable IMU history for %lld\n",
        static_cast<long long>(scan.points.stamp_ns));
      continue;
    }

    const auto sample_before = [this](double time) {
      return std::prev(std::ranges::upper_bound(imu_, time, {}, &sensor_type::Imu::stamp));
    };
    const auto scan_begin = sample_before(begin);
    const auto scan_end = std::ranges::lower_bound(imu_, end, {}, &sensor_type::Imu::stamp);
    auto first = scan_begin;
    if (previous_stamp && *previous_stamp >= imu_.front().stamp) {
      first = sample_before(*previous_stamp);
    } else if (previous_stamp) {
      scan.imu_gap = true;
    }
    auto interval = first;
    for (; interval != scan_end; ++interval) {
      if (std::next(interval)->stamp - interval->stamp > max_imu_gap_) {
        if (interval >= scan_begin) {
          break;
        }
        scan.imu_gap = true;
      }
    }
    if (interval != scan_end) {
      std::fprintf(stderr, "IMU gap inside LiDAR scan %lld\n",
        static_cast<long long>(scan.points.stamp_ns));
      continue;
    }
    const double integration_start = previous_stamp && !scan.imu_gap ? *previous_stamp : begin;
    first = sample_before(integration_start);
    const auto sample_at = [&sample_before](double time) -> sensor_type::Imu {
      const auto before = sample_before(time);
      if (before->stamp == time) {
        return *before;
      }
      const auto after = std::next(before);
      const double fraction = (time - before->stamp) / (after->stamp - before->stamp);
      return {time, before->linear_acceleration + fraction *
        (after->linear_acceleration - before->linear_acceleration),
        before->angular_velocity + fraction * (after->angular_velocity - before->angular_velocity)};
    };
    scan.imu.push_back(sample_at(integration_start));
    for (auto sample = std::next(first); sample != std::next(scan_end) && sample->stamp < end;
      ++sample)
    {
      if (scan.imu.back().stamp < stamp && stamp < sample->stamp) {
        scan.imu.push_back(sample_at(stamp));
      }
      scan.imu.push_back(*sample);
    }
    if (scan.imu.back().stamp < stamp && stamp < end) {
      scan.imu.push_back(sample_at(stamp));
    }
    if (scan.imu.back().stamp < end) {
      scan.imu.push_back(sample_at(end));
    }
    if (previous_stamp && !wheel_velocities_.empty()) {
      const auto start = std::ranges::upper_bound(
        wheel_velocities_, *previous_stamp, {}, &sensor_type::WheelVelocity::stamp);
      if (start != wheel_velocities_.begin()) {
        constexpr double max_wheel_gap = 0.1;
        auto sample = std::prev(start);
        auto cursor = *previous_stamp;
        WheelTravel travel{};
        while (cursor < stamp) {
          const auto next = std::next(sample);
          const auto bound = next != wheel_velocities_.end() ? std::min(stamp, next->stamp) : stamp;
          if (bound - sample->stamp > max_wheel_gap) {
            break;
          }
          travel.body += sample->body * (bound - cursor);
          travel.sigma += sample->sigma * (bound - cursor);
          cursor = bound;
          sample = next;
        }
        if (cursor == stamp) {
          scan.wheel_travel = travel;
        }
      }
    }
    return scan;
  }
  return std::nullopt;
}

void deskew(
  sensor_type::Lidar & scan, const Sophus::SE3d & reference,
  const std::span<const PoseAtTime> trajectory)
{
  if (scan.time_offsets.empty() || trajectory.size() < 2) {
    return;
  }
  std::vector<PoseAtTime> relative;
  relative.reserve(trajectory.size());
  const auto inverse = reference.inverse();
  for (const auto & knot : trajectory) {
    relative.push_back({knot.stamp, inverse * knot.pose});
  }
  const auto start = seconds(scan.stamp_ns);
  tbb::parallel_for(
    tbb::blocked_range<std::size_t>(0, scan.time_offsets.size(), 512),
    [&](const tbb::blocked_range<std::size_t> & range) {
      auto index = range.begin();
      while (index < range.end()) {
        const auto offset = scan.time_offsets[index];
        const double time = start + offset;
        if (time == start) {
          ++index;
          continue;
        }
        const auto upper = std::ranges::lower_bound(relative, time, {}, &PoseAtTime::stamp);
        const auto next = std::clamp(upper, std::next(relative.begin()), std::prev(relative.end()));
        const auto previous = std::prev(next);
        const double fraction = std::clamp(
          (time - previous->stamp) / (next->stamp - previous->stamp), 0.0, 1.0);
        const auto rotation = previous->pose.unit_quaternion().slerp(
          fraction, next->pose.unit_quaternion());
        const Eigen::Vector3d translation =
          previous->pose.translation() +
          fraction * (next->pose.translation() - previous->pose.translation());
        do {
          auto position = (*scan.raw_points)[index++].getVector3fMap();
          position = (rotation * position.cast<double>() + translation).cast<float>();
        } while (index < range.end() && scan.time_offsets[index] == offset);
      }
    });
}

std::unique_ptr<MapManager::Registration> prepare_registration(
  const AinLio::LioConfig & config, const PointCloudConstPtr & target)
{
  auto registration = std::make_unique<FastVGICP>();
  registration->setResolution(config.resolution);
  registration->setMaxCorrespondenceDistance(config.max_correspondence_distance);
  registration->setCorrespondenceRandomness(config.correspondence_randomness);
  registration->setTransformationEpsilon(config.transformation_epsilon);
  registration->setMaximumIterations(config.max_iteration);
  registration->setNumThreads(config.omp_num_thread);
  registration->prepare_target(target);
  return registration;
}

}  // namespace lio

class AinLio::Impl
{
public:
  Impl(const LioConfig & config, bool local, bool timing, std::function<void()> before_build,
    std::function<void()> notify_work)
  : inputs(config.max_imu_gap),
    gravity_(config.gravity),
    compensate_imu_rotation_(config.compensate_imu_rotation),
    max_pose_correction_translation_(config.max_pose_correction_translation),
    max_pose_correction_rotation_(config.max_pose_correction_rotation),
    smoother_type_(config.smoother_type),
    point_to_plane_min_information_(config.point_to_plane_min_information),
    point_to_plane_min_information_ratio_(config.point_to_plane_min_information_ratio),
    point_to_plane_balance_support_(config.point_to_plane_balance_support),
    use_parallel_wall_heading_(config.use_parallel_wall_heading),
    correspondence_threads_(std::max(1, config.omp_num_thread)),
    calibration_(config),
    maps_(config.voxel_map_resolution, config.max_submap_size, config.translation_threshold,
      config.rotation_threshold, timing, std::move(before_build),
      smoother_type_ == SmootherType::FactorGraph ?
        std::function<std::unique_ptr<MapManager::Registration>(const PointCloudConstPtr &)>(
          [config](const auto & target) {return lio::prepare_registration(config, target);}) :
        nullptr,
      notify_work, smoother_type_ != SmootherType::FactorGraph, config.max_keyframe_history,
      config.use_incremental_voxel_map, config.voxel_history_capacity),
    notify_work_(std::move(notify_work)),
    local_(local),
    timing_(timing),
    keep_previous_target_(config.max_keyframe_history > config.max_submap_size)
  {
    if (!std::isfinite(max_pose_correction_translation_) || max_pose_correction_translation_ <= 0.0)
    {
      throw std::invalid_argument("max_pose_correction_translation must be positive and finite");
    }
    if (!std::isfinite(max_pose_correction_rotation_) || max_pose_correction_rotation_ <= 0.0 ||
      max_pose_correction_rotation_ > std::numbers::pi)
    {
      throw std::invalid_argument(
        "max_pose_correction_rotation must be in (0, 180] degrees ((0, pi] radians)");
    }
    if (!std::isfinite(point_to_plane_min_information_) || point_to_plane_min_information_ <= 0.0 ||
      !std::isfinite(point_to_plane_min_information_ratio_) ||
      point_to_plane_min_information_ratio_ <= 0.0 || point_to_plane_min_information_ratio_ > 1.0)
    {
      throw std::invalid_argument("invalid point-to-plane information thresholds");
    }
  }

  std::optional<Result> next(bool & consumed)
  {
    consumed = false;
    if (smoother_type_ != SmootherType::FactorGraph && maps_.update_pending()) {
      return std::nullopt;
    }
    if (initial_scan_) {
      adopt(maps_.take_local_map());
      if (initial_scan_) {
        return std::nullopt;
      }
    }

    auto scan = inputs.next_scan(state_stamp_);
    if (!scan) {
      return std::nullopt;
    }
    consumed = true;
    if (!target_.registration && !target_.index) {
      initialize(*scan);
      return std::nullopt;
    }

    const auto take_start = MapManager::Clock::now();
    auto completed = maps_.take_local_map();
    const auto take_time = MapManager::Clock::now() - take_start;
    adopt(std::move(completed));

    const auto stamp_ns = scan->points.stamp_ns;
    const auto stamp = lio::seconds(stamp_ns);
    const auto deskew_start = MapManager::Clock::now();
    if (timing_ && scan->wheel_travel) {
      std::fprintf(stderr, "wheel_travel %lld %.6f %.6f\n",
        static_cast<long long>(stamp_ns), scan->wheel_travel->body.x(), scan->wheel_travel->body.y());
    }
    if (timing_) {
      std::fprintf(stderr, "scan_processing %lld steady_ns=%lld imu_samples=%zu queued=%zu\n",
        static_cast<long long>(stamp_ns), static_cast<long long>(
          std::chrono::duration_cast<std::chrono::nanoseconds>(deskew_start.time_since_epoch()).count()),
        scan->imu.size(), scan->queued_scans);
    }
    Eigen::Matrix4d predicted_map_from_base;
    if (scan->imu_gap) {
      predicted_map_from_base = last_map_from_base_;
      auto velocity = estimator_->velocity();
      const double dt = stamp - *state_stamp_;
      Eigen::Vector3d displacement = std::min(0.5, dt) * velocity;
      if (scan->wheel_travel) {
        const Eigen::Matrix<double, 3, 2> driving_plane = last_map_from_base_.topLeftCorner<3, 2>();
        displacement += driving_plane *
          (scan->wheel_travel->body - driving_plane.transpose() * displacement).eval();
        velocity += driving_plane *
          (scan->wheel_travel->body / dt - driving_plane.transpose() * velocity).eval();
      }
      predicted_map_from_base.topRightCorner<3, 1>() += displacement;
      lio::deskew_initial(
        scan->points, scan->imu, gravity_, predicted_map_from_base, estimator_->bias(), velocity,
        compensate_imu_rotation_);
    } else {
      predicted_map_from_base = estimator_->prepare_scan(scan->points, scan->imu, scan->wheel_travel);
    }
    PointCloudConstPtr dense(std::move(scan->points.raw_points));
    const auto preprocess_start = MapManager::Clock::now();
    const auto source = preprocess(dense);
    const auto align_start = MapManager::Clock::now();
    constexpr double max_map_loss_duration = 1.0;
    const bool within_map_loss_limit = stamp - last_lidar_stamp_ <= max_map_loss_duration;
    const auto match = match_scan(
      *scan, stamp, source, predicted_map_from_base, scan->imu_gap && !within_map_loss_limit);
    const auto & matched_map_from_base = match.map_from_base;
    const auto & point_to_plane = match.point_to_plane;
    Eigen::Matrix4d map_from_base;
    std::optional<gtsam::Vector6> null_direction;
    if (point_to_plane) {
      if (point_to_plane->rank() == 5) {
        const gtsam::Matrix66 nullspace = gtsam::Matrix66::Identity() -
          point_to_plane->directions * point_to_plane->directions.transpose();
        Eigen::Index axis;
        const double diagonal = nullspace.diagonal().maxCoeff(&axis);
        null_direction = nullspace.col(axis) / std::sqrt(diagonal);
      }
      if (timing_) {
        const auto & eigenvalues = point_to_plane->eigenvalues;
        std::fprintf(stderr,
          "point_to_plane %lld map=%lld correspondences=%zu rank=%ld accepted=%d imu_gap=%d "
          "initial_eigenvalues=%.6g,%.6g,%.6g,%.6g,%.6g,%.6g "
          "translation_information_ratios=%.6g,%.6g,%.6g\n",
          static_cast<long long>(stamp_ns), static_cast<long long>(target_.stamp_ns),
          point_to_plane->residuals.size(), static_cast<long>(point_to_plane->rank()),
          static_cast<int>(matched_map_from_base.has_value()), static_cast<int>(scan->imu_gap),
          eigenvalues(0), eigenvalues(1), eigenvalues(2), eigenvalues(3), eigenvalues(4),
          eigenvalues(5), point_to_plane->translation_information_ratios(0),
          point_to_plane->translation_information_ratios(1),
          point_to_plane->translation_information_ratios(2));
        if (null_direction) {
          const auto & direction = *null_direction;
          std::fprintf(stderr, "point_to_plane_null_direction %lld %.6g %.6g %.6g %.6g %.6g %.6g\n",
            static_cast<long long>(stamp_ns), direction(0), direction(1), direction(2),
            direction(3), direction(4), direction(5));
        }
      }
    }
    const auto update_start = MapManager::Clock::now();
    const bool map_matched = matched_map_from_base.has_value();
    if (!map_matched) {
      wall_heading_ = {};
    }
    if (scan->imu_gap) {
      if (!map_matched) {
        if (!withholding_ || timing_) {
          std::fprintf(stderr, "IMU gap: relocalization failed at %lld; withholding odometry\n",
            static_cast<long long>(stamp_ns));
        }
        withholding_ = true;
        return std::nullopt;
      }
      std::fprintf(stderr, "relocalized after IMU gap at %lld\n", static_cast<long long>(stamp_ns));
      if (!point_to_plane) {
        const auto bias = estimator_->bias();
        const Eigen::Vector3d velocity = estimator_->velocity();
        estimator_.emplace(gravity_, smoother_type_, lio::FixedLagEstimator::default_lag,
          compensate_imu_rotation_);
        estimator_->initialize(stamp, *matched_map_from_base, bias, 0.1, 1.0, velocity);
      }
      map_from_base = *matched_map_from_base;
    } else if (point_to_plane) {
      std::string failure;
      if (!map_matched && !estimator_->update_imu_only(stamp, &failure, scan->wheel_travel)) {
        if (!withholding_ || timing_) {
          std::fprintf(stderr, "IMU-only fixed lag update failed at %lld: %s\n",
            static_cast<long long>(stamp_ns), failure.c_str());
        }
        withholding_ = true;
        return std::nullopt;
      }
      map_from_base = estimator_->state().pose().matrix();
    } else {
      map_from_base = estimator_->update(stamp, matched_map_from_base, scan->wheel_travel);
    }
    state_stamp_ = stamp;
    last_map_from_base_ = map_from_base;
    const auto request_start = MapManager::Clock::now();
    if (timing_) {
      std::fprintf(stderr, "estimator_timing %lld update_ms=%.6f\n",
        static_cast<long long>(stamp_ns),
        lio::milliseconds(match.update_duration + (request_start - update_start)));
    }
    if (map_matched) {
      target_matched_ = true;
      last_lidar_stamp_ = stamp;
      request_map_update(dense, map_from_base, stamp_ns, point_to_plane, null_direction);
    }
    const auto covariance_start = MapManager::Clock::now();
    std::optional<lio::PoseCovariance> covariance;
    try {
      covariance = estimator_->covariance();
    } catch (const std::exception & error) {
      std::fprintf(stderr, "pose covariance unavailable for %lld: %s\n",
        static_cast<long long>(stamp_ns), error.what());
    }
    if (timing_) {
      std::fprintf(stderr,
        "scan_timing %lld handoff_ms=%.6f align_ms=%.6f deskew_ms=%.6f preprocess_ms=%.6f "
        "optimize_ms=%.6f covariance_ms=%.6f source_points=%zu window=%zu\n",
        static_cast<long long>(stamp_ns),
        lio::milliseconds(take_time + (covariance_start - request_start)),
        lio::milliseconds(match.align_duration),
        lio::milliseconds(preprocess_start - deskew_start),
        lio::milliseconds(align_start - preprocess_start),
        lio::milliseconds(request_start - align_start - match.align_duration),
        lio::milliseconds(MapManager::Clock::now() - covariance_start), source->size(),
        point_to_plane ? estimator_->window_size() : 0);
    }
    if (!map_matched && !within_map_loss_limit) {
      if (!withholding_ || timing_) {
        std::fprintf(stderr, "IMU-only publish interval exceeded at %lld; withholding odometry\n",
          static_cast<long long>(stamp_ns));
      }
      withholding_ = true;
      return std::nullopt;
    }
    withholding_ = false;
    const auto result_map_stamp_ns =
      previous_target_ ? previous_target_->stamp_ns : target_.stamp_ns;
    return Result{
      stamp_ns, result_map_stamp_ns, map_from_base, covariance, std::move(dense), !map_matched};
  }

  lio::InputBuffer inputs;
  void notify_work() const {if (notify_work_) {notify_work_();}}

  pcl::VoxelGrid<PointType> voxel_filter;
  pcl::CropBox<PointType> crop;

private:
  struct InitialScan
  {
    std::int64_t stamp_ns;
    Eigen::Matrix4d map_from_base;
  };

  struct MatchingTarget
  {
    std::int64_t stamp_ns{};
    std::unique_ptr<MapManager::Registration> registration;
    std::unique_ptr<const lio::PointToPlaneIndex> index;
    bool uses_history{};
  };

  struct ScanMatch
  {
    std::optional<Eigen::Matrix4d> map_from_base;
    std::optional<lio::PointToPlaneObservation> point_to_plane;
    MapManager::Clock::duration align_duration{};
    MapManager::Clock::duration update_duration{};
  };

  ScanMatch match_scan(
    const lio::Scan & scan, double stamp, const PointCloudPtr & source,
    const Eigen::Matrix4d & predicted_map_from_base, bool require_full_rank)
  {
    auto match = match_local_map(
      target_, scan, stamp, source, predicted_map_from_base, require_full_rank);
    if (!match.map_from_base && previous_target_) {
      auto fallback =
        match_local_map(*previous_target_, scan, stamp, source, predicted_map_from_base, true);
      fallback.align_duration += match.align_duration;
      fallback.update_duration += match.update_duration;
      if (fallback.map_from_base) {
        if (timing_) {
          std::fprintf(stderr, "map_fallback %lld map=%lld rejected_map=%lld\n",
            static_cast<long long>(scan.points.stamp_ns),
            static_cast<long long>(previous_target_->stamp_ns),
            static_cast<long long>(target_.stamp_ns));
        }
        target_ = std::move(*previous_target_);
        match = std::move(fallback);
      } else {
        match.align_duration = fallback.align_duration;
        match.update_duration = fallback.update_duration;
      }
    }
    if (match.map_from_base) {
      previous_target_.reset();
    }
    return match;
  }

  ScanMatch match_local_map(
    MatchingTarget & target, const lio::Scan & scan, double stamp, const PointCloudPtr & source,
    const Eigen::Matrix4d & predicted_map_from_base, bool require_full_rank)
  {
    ScanMatch match;
    const auto stamp_ns = scan.points.stamp_ns;
    const double max_translation = scan.imu_gap ? 2.0 : max_pose_correction_translation_;
    const double max_rotation =
      scan.imu_gap ? std::numbers::pi / 4.0 : max_pose_correction_rotation_;
    const auto start = MapManager::Clock::now();
    std::optional<lio::PointToPlaneObservation> initial;
    if (target.index) {
      std::optional<lio::PointToPlaneIndex::Scan> repeated;
      if (target.uses_history && !scan.imu_gap && !require_full_rank) {
        repeated.emplace(*source, *target.index);
      }
      const auto associate = [&](const gtsam::Pose3 & pose) {
          if (repeated) {
            return repeated->match(
              pose, point_to_plane_min_information_, point_to_plane_min_information_ratio_,
              correspondence_threads_, point_to_plane_balance_support_);
          }
          return lio::match_point_to_plane(
            *source, *target.index, pose, point_to_plane_min_information_,
            point_to_plane_min_information_ratio_, correspondence_threads_,
            point_to_plane_balance_support_);
        };
      match.point_to_plane = associate(gtsam::Pose3(predicted_map_from_base));
      if (repeated) {
        constexpr int max_reassociations = 2;
        for (int pass = 0; pass < max_reassociations; ++pass) {
          const auto pose = match.point_to_plane->reassociation_pose();
          if (!pose || !lio::pose_correction(predicted_map_from_base, pose->matrix()).within(
              max_translation, max_rotation))
          {
            break;
          }
          auto refined = associate(*pose);
          if (refined.rank() != 6) {
            break;
          }
          if (!initial) {
            initial = std::move(match.point_to_plane);
          }
          match.point_to_plane = std::move(refined);
        }
      }
    } else if (source->size() >= 3) {
      target.registration->setInputSource(source);
      PointCloud aligned;
      target.registration->align(aligned, predicted_map_from_base.cast<float>());
      if (lio::registration_usable(*target.registration)) {
        const Eigen::Matrix4d candidate_map_from_base =
          target.registration->getFinalTransformation().cast<double>();
        const auto correction =
          lio::pose_correction(predicted_map_from_base, candidate_map_from_base);
        if (correction.within(max_translation, max_rotation)) {
          match.map_from_base = candidate_map_from_base;
        } else if (timing_) {
          std::fprintf(stderr,
            "pose_correction_rejected %lld translation=%.6f m (limit %.6f) "
            "rotation=%.6f deg (limit %.6f)\n",
            static_cast<long long>(stamp_ns), correction.translation, max_translation,
            correction.rotation * 180.0 / std::numbers::pi,
            max_rotation * 180.0 / std::numbers::pi);
        }
      }
    }
    match.align_duration = MapManager::Clock::now() - start;
    while (match.point_to_plane) {
      const Eigen::Index minimum_rank = require_full_rank || initial ? 6 : 1;
      auto wall_trial = wall_heading_;
      if (use_parallel_wall_heading_ && !scan.imu_gap && !require_full_rank) {
        gtsam::Rot3 imu_delta;
        const auto & bias = calibration_.bias().gyroscope();
        for (std::size_t i = 1; i < scan.imu.size() && scan.imu[i].stamp <= stamp; ++i) {
          const auto & before = scan.imu[i - 1];
          const auto & after = scan.imu[i];
          const gtsam::Vector3 angular_velocity =
            0.5 * (before.angular_velocity + after.angular_velocity) - bias;
          imu_delta = imu_delta.compose(
            gtsam::Rot3::Expmap((after.stamp - before.stamp) * angular_velocity));
        }
        wall_trial.update(stamp, imu_delta, *match.point_to_plane);
      }
      gtsam::Matrix saved_directions;
      if (match.point_to_plane->wall_heading) {
        saved_directions = match.point_to_plane->directions;
      }
      const auto update_start = MapManager::Clock::now();
      match.map_from_base = estimator_->update(
        stamp, predicted_map_from_base, *match.point_to_plane, max_translation, max_rotation,
        scan.imu_gap, minimum_rank, scan.wheel_travel);
      if (!match.map_from_base && saved_directions.size() != 0) {
        match.point_to_plane->wall_heading.reset();
        match.point_to_plane->directions = std::move(saved_directions);
        match.map_from_base = estimator_->update(
          stamp, predicted_map_from_base, *match.point_to_plane, max_translation, max_rotation,
          scan.imu_gap, minimum_rank, scan.wheel_travel);
        wall_trial = {};
      }
      match.update_duration += MapManager::Clock::now() - update_start;
      if (match.map_from_base) {
        wall_heading_ = scan.imu_gap || require_full_rank ? lio::ParallelWallHeading{} : wall_trial;
        if (timing_ && match.point_to_plane->wall_heading) {
          std::fprintf(stderr, "wall_heading %lld\n", static_cast<long long>(stamp_ns));
        }
        break;
      }
      if (!initial) {
        break;
      }
      match.point_to_plane = std::exchange(initial, std::nullopt);
    }
    return match;
  }

  void request_map_update(
    const PointCloudConstPtr & dense, const Eigen::Matrix4d & map_from_base, std::int64_t stamp_ns,
    const std::optional<lio::PointToPlaneObservation> & point_to_plane,
    const std::optional<gtsam::Vector6> & null_direction)
  {
    if (!point_to_plane || point_to_plane->rank() == 6) {
      maps_.add_map_points(dense, map_from_base, stamp_ns);
    } else if (null_direction && null_direction->head<3>().squaredNorm() < 1e-6 &&
      null_direction->tail<3>().dot(
        point_to_plane->translation_information * null_direction->tail<3>()) <=
      1e-8 * point_to_plane->translation_information.trace())
    {
      // Along a translational null direction, only extend geometry already matched to the map.
      auto matched = std::make_shared<PointCloud>();
      matched->reserve(point_to_plane->residuals.size());
      for (const auto & residual : point_to_plane->residuals) {
        const auto point = residual.point.cast<float>();
        matched->emplace_back(point.x(), point.y(), point.z(), 0.0f);
      }
      maps_.add_map_points(std::move(matched), map_from_base, stamp_ns, false, true);
    }
  }

  void initialize(lio::Scan & scan)
  {
    const auto stamp = lio::seconds(scan.points.stamp_ns);
    const auto last_stamp = calibration_.last_stamp();
    if (last_stamp && stamp < *last_stamp) {
      return;
    }
    calibration_.add(inputs.calibration_imu(last_stamp, stamp));
    if (!calibration_.ready()) {
      if (!last_calibration_warning_ || stamp - *last_calibration_warning_ >= 5.0) {
        std::fprintf(stderr, "Waiting for stationary IMU data to initialize odometry\n");
        last_calibration_warning_ = stamp;
      }
      return;
    }

    Eigen::Matrix4d map_from_base = Eigen::Matrix4d::Identity();
    if (local_) {
      map_from_base.topLeftCorner<3, 3>() = calibration_.orientation();
    } else {
      if (!initial_pose_) {
        initial_pose_ = inputs.initial_pose();
      }
      if (!initial_pose_) {
        return;
      }
      map_from_base = initial_pose_->pose;
    }

    lio::deskew_initial(scan.points, scan.imu, gravity_, map_from_base, calibration_.bias(),
      Eigen::Vector3d::Zero(), compensate_imu_rotation_);
    maps_.add_map_points(
      std::move(scan.points.raw_points), map_from_base, scan.points.stamp_ns, true);
    initial_scan_ = InitialScan{scan.points.stamp_ns, map_from_base};
  }

  void adopt(std::optional<MapManager::CompletedMap> map)
  {
    if (!map) {
      return;
    }
    if (!map->registration && !map->index) {
      initial_scan_.reset();
      return;
    }

    const auto start = MapManager::Clock::now();
    if (keep_previous_target_ && target_matched_) {
      previous_target_.emplace(std::move(target_));
    }
    target_matched_ = false;
    target_ = MatchingTarget{
      map->stamp_ns, std::move(map->registration), std::move(map->index), map->uses_history};
    const auto end = MapManager::Clock::now();
    if (initial_scan_) {
      state_stamp_ = lio::seconds(initial_scan_->stamp_ns);
      last_lidar_stamp_ = *state_stamp_;
      last_map_from_base_ = initial_scan_->map_from_base;
      estimator_.emplace(gravity_, smoother_type_, lio::FixedLagEstimator::default_lag,
        compensate_imu_rotation_);
      estimator_->initialize(*state_stamp_, last_map_from_base_, calibration_.bias());
      initial_scan_.reset();
      initial_pose_.reset();
    }
    if (timing_) {
      std::fprintf(stderr, "map_adopted %lld age_ms=%.6f target_ms=%.6f\n",
        static_cast<long long>(target_.stamp_ns), lio::milliseconds(end - map->requested_at),
        lio::milliseconds(end - start));
    }
  }

  PointCloudPtr preprocess(const PointCloudConstPtr & points)
  {
    auto downsampled = std::make_shared<PointCloud>();
    voxel_filter.setInputCloud(points);
    voxel_filter.filter(*downsampled);
    voxel_filter.setInputCloud(nullptr);

    auto filtered = std::make_shared<PointCloud>();
    crop.setInputCloud(downsampled);
    crop.filter(*filtered);
    crop.setInputCloud(nullptr);

    std::erase_if(filtered->points, [](const PointType & point) {
      return !std::isfinite(point.x) || !std::isfinite(point.y) || !std::isfinite(point.z);
    });
    filtered->width = filtered->size();
    filtered->height = 1;
    filtered->is_dense = true;
    return filtered;
  }

  double gravity_;
  bool compensate_imu_rotation_;
  double max_pose_correction_translation_;
  double max_pose_correction_rotation_;
  SmootherType smoother_type_;
  double point_to_plane_min_information_;
  double point_to_plane_min_information_ratio_;
  bool point_to_plane_balance_support_;
  bool use_parallel_wall_heading_;
  lio::ParallelWallHeading wall_heading_;
  int correspondence_threads_;
  lio::ImuCalibration calibration_;
  std::optional<double> last_calibration_warning_;
  std::optional<lio::FixedLagEstimator> estimator_;
  MapManager maps_;
  MatchingTarget target_;
  std::optional<MatchingTarget> previous_target_;
  std::optional<InitialScan> initial_scan_;
  std::optional<sensor_type::Pose> initial_pose_;
  std::optional<double> state_stamp_;
  double last_lidar_stamp_{};
  bool withholding_{};
  Eigen::Matrix4d last_map_from_base_;
  std::function<void()> notify_work_;
  bool local_;
  bool timing_;
  bool keep_previous_target_;
  bool target_matched_{false};
};

AinLio::AinLio(
  const LioConfig & config, const bool use_local_coordinates, const bool log_timing,
  std::function<void()> before_map_build, std::function<void()> notify_work)
: impl_(std::make_unique<Impl>(
    config, use_local_coordinates, log_timing, std::move(before_map_build), std::move(notify_work)))
{
}

AinLio::~AinLio() = default;

void AinLio::set_scan_voxel_size(double voxel_size)
{
  impl_->voxel_filter.setLeafSize(voxel_size, voxel_size, voxel_size);
}

void AinLio::set_crop_area(const Eigen::Vector4f & min, const Eigen::Vector4f & max)
{
  impl_->crop.setNegative(true);
  impl_->crop.setMin(min);
  impl_->crop.setMax(max);
}

void AinLio::insert_points(sensor_type::Lidar points)
{
  impl_->inputs.push(std::move(points));
  impl_->notify_work();
}

void AinLio::insert_imu(const sensor_type::Imu & imu)
{
  if (impl_->inputs.push(imu)) {
    impl_->notify_work();
  }
}

void AinLio::insert_wheel_velocity(const sensor_type::WheelVelocity & velocity)
{
  impl_->inputs.push(velocity);
}

void AinLio::insert_initial_pose(const sensor_type::Pose & pose)
{
  impl_->inputs.push(pose);
  impl_->notify_work();
}

std::optional<AinLio::Result> AinLio::process(bool * consumed)
{
  bool unused;
  return impl_->next(consumed ? *consumed : unused);
}
