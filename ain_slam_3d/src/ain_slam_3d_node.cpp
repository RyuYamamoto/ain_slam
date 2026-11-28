// Copyright 2026 Ryu Yamamoto
// SPDX-License-Identifier: Apache-2.0

#include "global_map.hpp"
#include "loop_closure.hpp"

#include <ain_lio/msg/lio_scan.hpp>
#include <geometry_msgs/msg/pose_stamped.hpp>
#include <nav_msgs/msg/odometry.hpp>
#include <nav_msgs/msg/path.hpp>
#include <pcl/common/point_tests.h>
#include <pcl_conversions/pcl_conversions.h>
#include <rclcpp/rclcpp.hpp>
#include <sensor_msgs/msg/imu.hpp>
#include <tf2_eigen/tf2_eigen.hpp>
#include <tf2_ros/buffer.hpp>
#include <tf2_ros/transform_broadcaster.hpp>
#include <tf2_ros/transform_listener.hpp>

#include <algorithm>
#include <cmath>
#include <condition_variable>
#include <deque>
#include <mutex>
#include <numbers>
#include <string_view>
#include <thread>
#include <utility>

namespace
{

using geometry_msgs::msg::PoseStamped;
using ain_lio::msg::LioScan;
using sensor_msgs::msg::PointCloud2;
using Clock = std::chrono::steady_clock;

std::optional<gtsam::Pose3> read_pose(const geometry_msgs::msg::Pose & pose)
{
  const Eigen::Quaterniond rotation(
    pose.orientation.w, pose.orientation.x, pose.orientation.y, pose.orientation.z);
  const gtsam::Point3 translation(pose.position.x, pose.position.y, pose.position.z);
  if (!translation.allFinite() || !rotation.coeffs().allFinite() ||
    std::abs(rotation.squaredNorm() - 1.0) > 1e-3)
  {
    return std::nullopt;
  }
  return gtsam::Pose3(gtsam::Rot3(rotation.normalized()), translation);
}

bool valid_stamp(const builtin_interfaces::msg::Time & stamp)
{
  return stamp.sec >= 0 && stamp.nanosec < 1'000'000'000;
}

slam::Cloud::ConstPtr read_cloud(const PointCloud2 & message)
{
  constexpr std::size_t max_points = 12000;
  const auto points = static_cast<std::uint64_t>(message.width) * message.height;
  if (points == 0 || points > max_points ||
    message.row_step < static_cast<std::uint64_t>(message.point_step) * message.width ||
    message.data.size() != static_cast<std::uint64_t>(message.row_step) * message.height ||
    message.is_bigendian)
  {
    return {};
  }
  for (const std::string_view name : {"x", "y", "z", "intensity"}) {
    const auto field = std::find_if(message.fields.begin(), message.fields.end(),
      [&](const auto & value) {return value.name == name;});
    if (field == message.fields.end() || field->datatype != sensor_msgs::msg::PointField::FLOAT32 ||
      field->count != 1 || static_cast<std::uint64_t>(field->offset) + 4 > message.point_step)
    {
      return {};
    }
  }
  auto cloud = pcl::make_shared<slam::Cloud>();
  pcl::fromROSMsg(message, *cloud);
  std::erase_if(cloud->points, [](const auto & point) {
    return !pcl::isFinite(point) || !std::isfinite(point.intensity) ||
           point.getVector3fMap().squaredNorm() > 120.0f * 120.0f;
  });
  cloud->width = cloud->size();
  cloud->height = 1;
  return cloud;
}

class AinSlam3dNode : public rclcpp::Node
{
public:
  AinSlam3dNode()
  : Node("ain_slam_3d")
  {
    map_frame_ = declare_parameter("map_frame_id", std::string("map"));
    odom_frame_ = declare_parameter("odom_frame_id", std::string("odom"));
    base_frame_ = declare_parameter("base_frame_id", std::string("base_link"));
    if (map_frame_.empty() || odom_frame_.empty() || base_frame_.empty() ||
      map_frame_ == odom_frame_ || map_frame_ == base_frame_ || odom_frame_ == base_frame_)
    {
      throw std::invalid_argument("map, odom and base frames must be distinct and nonempty");
    }
    translation_threshold_ = positive_parameter("translation_threshold");
    rotation_threshold_ = positive_parameter("rotation_threshold") * std::numbers::pi / 180.0;
    map_voxel_size_ = positive_parameter("map_voxel_size");
    map_period_ = duration_parameter("map_publish_period_s", 3600.0);
    const auto max_voxels = declare_parameter<std::int64_t>("map_max_voxels");
    if (max_voxels <= 0) {
      throw std::invalid_argument("map_max_voxels must be positive");
    }
    map_max_voxels_ = static_cast<std::size_t>(max_voxels);
    const slam::LoopClosure::Config loop_config{
      .radius = positive_parameter("loop_search_radius"),
      .min_travel = positive_parameter("loop_min_travel"),
      .min_age = duration_parameter("loop_min_age_s", 86400.0)};
    if (declare_parameter("loop_closure_enabled", true)) {
      loop_.emplace(loop_config);
    }
    const auto orientation_topic = declare_parameter("imu_orientation_topic", std::string{});
    if (loop_) {
      tf_buffer_.emplace(get_clock());
      tf_listener_.emplace(*tf_buffer_);
      const bool use_orientation = !orientation_topic.empty();
      imu_subscription_ = create_subscription<sensor_msgs::msg::Imu>(
        use_orientation ? orientation_topic : "imu_raw", rclcpp::SensorDataQoS().keep_last(64),
        [this, use_orientation](const sensor_msgs::msg::Imu & imu) {receive_imu(imu, use_orientation);});
    }
    const auto wheel_topic = declare_parameter("wheel_odom_topic", std::string{});
    if (loop_ && !wheel_topic.empty()) {
      wheel_loop_.emplace(loop_config);
      wheel_subscription_ = create_subscription<nav_msgs::msg::Odometry>(
        wheel_topic, rclcpp::SensorDataQoS(),
        [this](const nav_msgs::msg::Odometry & wheel) {
          if (!valid_stamp(wheel.header.stamp) || wheel.header.frame_id.empty() ||
            wheel.child_frame_id != base_frame_)
          {
            return;
          }
          if (const auto pose = read_pose(wheel.pose.pose)) {
            std::lock_guard lock(attitude_mutex_);
            if (wheel_frame_.empty()) {
              wheel_frame_ = wheel.header.frame_id;
            } else if (wheel_frame_ != wheel.header.frame_id) {
              return;
            }
            add_observation(wheel_poses_, rclcpp::Time(wheel.header.stamp).nanoseconds(), *pose);
          }
        });
    }

    broadcaster_ = std::make_unique<tf2_ros::TransformBroadcaster>(this);
    const auto qos = rclcpp::QoS(1).transient_local();
    path_publisher_ = create_publisher<nav_msgs::msg::Path>("global_path", qos);
    map_publisher_ = create_publisher<PointCloud2>("global_map", qos);
    pose_subscription_ = create_subscription<PoseStamped>(
      "pose_stamped", 10, [this](const PoseStamped & pose) {publish_tf(pose);});
    scan_subscription_ = create_subscription<LioScan>(
      "lio_scan", scan_queue_depth_, [this](LioScan::ConstSharedPtr scan) {
        Scan observation{scan, {}, {}};
        if (valid_stamp(scan->header.stamp)) {
          const auto stamp = rclcpp::Time(scan->header.stamp).nanoseconds();
          std::lock_guard lock(attitude_mutex_);
          observation.attitude = observation_at(attitudes_, stamp);
          observation.wheel = observation_at(wheel_poses_, stamp);
        }
        std::unique_lock lock(scan_mutex_);
        if (scans_.size() == scan_queue_depth_) {
          lock.unlock();
          RCLCPP_WARN(get_logger(), "slam_scan_dropped %lld total=%zu",
            static_cast<long long>(scan->header.stamp.sec * 1'000'000'000LL +
              scan->header.stamp.nanosec), ++dropped_scans_);
          return;
        }
        scans_.push_back(std::move(observation));
        lock.unlock();
        scan_ready_.notify_one();
      });
    map_worker_ = std::jthread([this](std::stop_token stop) {
      run_worker("global map", [&] {process_map(stop);});
    });
    if (loop_) {
      loop_worker_ = std::jthread([this](std::stop_token stop) {
        run_worker("loop closure", [&] {process_loops(stop);});
      });
    }
    if (wheel_loop_) {
      wheel_loop_worker_ = std::jthread([this](std::stop_token stop) {
        run_worker("wheel loop closure", [&] {process_wheel_loops(stop);});
      });
    }
    if (loop_) {
      refinement_worker_ = std::jthread([this](std::stop_token stop) {
        run_worker("global refinement", [&] {process_refinements(stop);});
      });
    }
    graph_worker_ = std::jthread([this](std::stop_token stop) {
      run_worker("pose graph", [&] {process_scans(stop);});
    });
  }

private:
  struct Scan
  {
    LioScan::ConstSharedPtr message;
    std::optional<gtsam::Vector3> attitude;
    std::optional<gtsam::Pose3> wheel;
  };

  struct Snapshot
  {
    std::vector<slam::Keyframe> keys;
    std::vector<gtsam::Pose3> poses;
    std::size_t loop_revision;
    bool loop_accepted;
  };

  struct LoopJob
  {
    slam::Keyframe key;
    std::vector<gtsam::Pose3> poses;
    std::optional<slam::LoopConstraint> accepted;
  };

  struct LoopResult
  {
    std::size_t source;
    std::optional<slam::LoopConstraint> constraint;
  };

  struct LoopChannel
  {
    std::condition_variable_any ready;
    std::optional<LoopJob> job;
    std::optional<LoopResult> result;
    std::size_t next_key{};
    bool in_flight{};
  };

  struct RefinementJob
  {
    std::vector<slam::Keyframe> keys;
    std::vector<slam::LoopConstraint> loops;
    std::vector<gtsam::Pose3> confirmed_poses;
  };

  double positive_parameter(const std::string & name)
  {
    rcl_interfaces::msg::ParameterDescriptor descriptor;
    descriptor.read_only = true;
    const auto value = declare_parameter<double>(name, descriptor);
    if (!std::isfinite(value) || value <= 0.0) {
      throw std::invalid_argument(name + " must be finite and positive");
    }
    return value;
  }

  std::chrono::nanoseconds duration_parameter(const std::string & name, double max_seconds)
  {
    const auto value = positive_parameter(name);
    if (value < 0.001 || value > max_seconds) {
      throw std::invalid_argument(name + " is outside the supported time range");
    }
    return std::chrono::duration_cast<std::chrono::nanoseconds>(std::chrono::duration<double>(value));
  }

  template<class Function>
  void run_worker(const char * name, Function run)
  {
    try {
      run();
    } catch (const std::exception & error) {
      const auto context = get_node_base_interface()->get_context();
      if (rclcpp::ok(context)) {
        RCLCPP_FATAL(get_logger(), "%s worker stopped: %s", name, error.what());
        rclcpp::shutdown(context, "SLAM worker failed");
      }
    }
  }

  void publish_tf(const PoseStamped & pose)
  {
    if (pose.header.frame_id != odom_frame_ || !valid_stamp(pose.header.stamp)) {
      return;
    }
    const auto stamp = rclcpp::Time(pose.header.stamp).nanoseconds();
    if (stamp <= last_tf_stamp_) {
      return;
    }
    last_tf_stamp_ = stamp;
    gtsam::Pose3 correction;
    {
      std::lock_guard lock(correction_mutex_);
      correction = correction_;
    }
    auto transform = tf2::eigenToTransform(Eigen::Isometry3d(correction.matrix()));
    transform.header = pose.header;
    transform.header.frame_id = map_frame_;
    transform.child_frame_id = odom_frame_;
    broadcaster_->sendTransform(transform);
  }

  void receive_imu(const sensor_msgs::msg::Imu & imu, bool use_orientation)
  {
    const Eigen::Quaterniond orientation(
      imu.orientation.w, imu.orientation.x, imu.orientation.y, imu.orientation.z);
    if (!valid_stamp(imu.header.stamp) || imu.header.frame_id.empty()) {
      return;
    }
    const rclcpp::Time stamp(imu.header.stamp);
    Eigen::Isometry3d base_from_imu = Eigen::Isometry3d::Identity();
    if (imu.header.frame_id != base_frame_) {
      try {
        base_from_imu = tf2::transformToEigen(
          tf_buffer_->lookupTransform(base_frame_, imu.header.frame_id, stamp));
      } catch (const tf2::TransformException & error) {
        RCLCPP_WARN_THROTTLE(get_logger(), attitude_clock_, 5000, "%s", error.what());
        return;
      }
    }
    std::lock_guard lock(attitude_mutex_);
    if (imu_frame_.empty()) {
      imu_frame_ = imu.header.frame_id;
    } else if (imu_frame_ != imu.header.frame_id) {
      return;
    }
    if (use_orientation) {
      if (imu.orientation_covariance[0] >= 0. && orientation.coeffs().allFinite() &&
        std::abs(orientation.squaredNorm() - 1.) <= 1e-3)
      {
        const gtsam::Vector3 up = base_from_imu.linear() *
          (orientation.normalized().conjugate() * Eigen::Vector3d::UnitZ());
        add_observation(attitudes_, stamp.nanoseconds(), up);
      }
      return;
    }
    const auto & a = imu.linear_acceleration;
    const gtsam::Vector3 force = base_from_imu.linear() * gtsam::Vector3(a.x, a.y, a.z);
    if (imu.linear_acceleration_covariance[0] >= 0. && force.allFinite()) {
      imu_position_ = base_from_imu.translation();
      add_observation(accelerations_, stamp.nanoseconds(), force);
      imu_ready_.notify_one();
    }
  }

  template<class T>
  static void add_observation(
    std::deque<std::pair<std::int64_t, T>> & samples, std::int64_t stamp, const T & value)
  {
    if (!samples.empty() && stamp <= samples.back().first) {
      return;
    }
    samples.emplace_back(stamp, value);
    while (stamp - samples.front().first > 2'000'000'000LL) {
      samples.pop_front();
    }
  }

  template<class T>
  static std::optional<T> observation_at(
    const std::deque<std::pair<std::int64_t, T>> & samples, std::int64_t stamp)
  {
    const auto next = std::upper_bound(samples.begin(), samples.end(), stamp,
      [](std::int64_t time_ns, const auto & observation) {return time_ns < observation.first;});
    if (next == samples.begin() || stamp - std::prev(next)->first >= 100'000'000LL) {
      return std::nullopt;
    }
    return std::prev(next)->second;
  }

  void process_scans(std::stop_token stop)
  {
    std::int64_t last_stamp = -1;
    std::optional<slam::LoopConstraint> accepted;
    while (!stop.stop_requested()) {
      std::optional<Scan> scan;
      std::optional<LoopResult> result;
      bool wheel_result = false;
      std::optional<slam::PoseGraph::Refinement> refinement;
      {
        std::unique_lock lock(scan_mutex_);
        if (!scan_ready_.wait(lock, stop, [this] {
          return local_loops_.result || wheel_loops_.result || refinement_result_ || !scans_.empty();
        })) {
          return;
        }
        if (refinement_result_) {
          refinement = std::exchange(refinement_result_, std::nullopt);
        } else if (local_loops_.result || wheel_loops_.result) {
          wheel_result = !local_loops_.result;
          auto & channel = wheel_result ? wheel_loops_ : local_loops_;
          result = std::exchange(channel.result, std::nullopt);
        } else {
          scan = std::move(scans_.front());
          scans_.pop_front();
        }
      }
      if (refinement) {
        refined_poses_ = std::move(refinement->poses);
        extend_refinement();
        update_snapshot(true);
        RCLCPP_INFO(get_logger(), "global_refinement_applied inliers=%zu candidates=%zu",
          refinement->inliers, refinement->candidates);
      } else if (result) {
        auto & channel = wheel_result ? wheel_loops_ : local_loops_;
        channel.in_flight = false;
        bool new_constraint = false;
        if (result->constraint) {
          if (wheel_result) {
            has_verified_wheel_loop_ = true;
            new_constraint = remember_loop(*result->constraint);
          } else if (apply_loop(*result->constraint)) {
            accepted = std::move(result->constraint);
            if ((wheel_loop_ || has_gravity_) && !accepted->provisional) {
              new_constraint = remember_loop(*accepted);
            }
            if (refined_poses_.empty()) {
              update_snapshot(true);
            }
          }
        }
        const bool use_gravity = has_gravity_;
        if (new_constraint && (has_verified_wheel_loop_ || use_gravity)) {
          RefinementJob job{graph_.keyframes(), refinement_loops_, {}};
          if (use_gravity) {
            job.confirmed_poses = graph_.poses();
          }
          {
            std::lock_guard lock(refinement_mutex_);
            refinement_job_.emplace(std::move(job));
          }
          RCLCPP_DEBUG(get_logger(), "global_refinement_requested candidates=%zu",
            refinement_loops_.size());
          refinement_ready_.notify_one();
        }
        RCLCPP_DEBUG(get_logger(), "%s_keyframe_done %zu backlog=%zu",
          wheel_result ? "wheel" : "loop", result->source,
          graph_.keyframes().size() - channel.next_key);
      } else {
        const auto previous_stamp = last_stamp;
        if (add_keyframe(*scan, last_stamp, stop)) {
          update_snapshot(false);
        }
        if (last_stamp != previous_stamp) {
          RCLCPP_DEBUG(get_logger(), "slam_scan_processed %lld", static_cast<long long>(last_stamp));
        }
      }
      if (loop_) {
        submit_loop(local_loops_, accepted, graph_.poses());
      }
      if (wheel_loop_) {
        std::optional<slam::LoopConstraint> unused;
        submit_loop(wheel_loops_, unused, {});
      }
    }
  }

  void submit_loop(
    LoopChannel & channel, std::optional<slam::LoopConstraint> & accepted,
    std::span<const gtsam::Pose3> poses)
  {
    const auto & keys = graph_.keyframes();
    if (channel.in_flight || channel.next_key >= keys.size()) {
      return;
    }
    const auto end = ++channel.next_key;
    LoopJob job{keys[end - 1], {}, std::exchange(accepted, std::nullopt)};
    if (!poses.empty()) {
      job.poses.assign(poses.begin(), poses.begin() + end);
    }
    {
      std::lock_guard lock(scan_mutex_);
      channel.job.emplace(std::move(job));
    }
    channel.in_flight = true;
    channel.ready.notify_one();
  }

  std::optional<LoopJob> take_loop(LoopChannel & channel, std::stop_token stop)
  {
    std::unique_lock lock(scan_mutex_);
    if (!channel.ready.wait(lock, stop, [&] {return channel.job.has_value();})) {
      return std::nullopt;
    }
    return std::exchange(channel.job, std::nullopt);
  }

  void send_loop(LoopChannel & channel, LoopResult result)
  {
    {
      std::lock_guard lock(scan_mutex_);
      channel.result.emplace(std::move(result));
    }
    scan_ready_.notify_one();
  }

  bool integrate_acceleration(
    std::int64_t previous, std::int64_t stamp, const gtsam::Pose3 & pose, std::stop_token stop)
  {
    std::unique_lock lock(attitude_mutex_);
    if (!imu_position_ || accelerations_.empty()) {
      return false;
    }
    if (accelerations_.back().first < stamp && previous - accelerations_.back().first <= 100'000'000 &&
      stamp - previous <= 500'000'000)
    {
      imu_ready_.wait_for(lock, stop, std::chrono::milliseconds(100),
        [&] {return accelerations_.back().first >= stamp;});
    }
    auto start = std::upper_bound(accelerations_.begin(), accelerations_.end(), previous,
      [](auto time, const auto & sample) {return time < sample.first;});
    if (start != accelerations_.begin()) {
      --start;
    }
    const auto end = std::lower_bound(start, accelerations_.end(), stamp,
      [](const auto & sample, auto time) {return sample.first < time;});
    const bool covered = start != accelerations_.end() && start->first <= previous &&
      end != accelerations_.end();
    const auto lever = *imu_position_;
    const std::vector<slam::AccelerationSample> samples(start,
      end == accelerations_.end() ? end : std::next(end));
    lock.unlock();
    gravity_window_.add(stamp, pose, lever, samples);
    return covered;
  }

  bool add_keyframe(const Scan & observation, std::int64_t & last_stamp, std::stop_token stop)
  {
    const auto & scan = *observation.message;
    if (!valid_stamp(scan.header.stamp) || scan.header.frame_id != odom_frame_ ||
      scan.deskew_scan.header.frame_id != base_frame_ ||
      scan.deskew_scan.header.stamp != scan.header.stamp)
    {
      RCLCPP_WARN(get_logger(), "invalid lio_scan header");
      return false;
    }
    const auto stamp = rclcpp::Time(scan.header.stamp).nanoseconds();
    if (stamp < last_stamp) {
      throw std::runtime_error("lio_scan time moved backwards; restart LIO and SLAM");
    }
    if (stamp == last_stamp) {
      return false;
    }
    const auto previous = std::exchange(last_stamp, stamp);
    const auto pose = read_pose(scan.pose);
    if (!pose) {
      return false;
    }
    const bool has_acceleration = loop_ && integrate_acceleration(previous, stamp, *pose, stop);
    if (scan.imu_only || !graph_.needs_keyframe(*pose, translation_threshold_, rotation_threshold_))
    {
      return false;
    }
    const auto cloud = read_cloud(scan.deskew_scan);
    if (!cloud || cloud->empty()) {
      RCLCPP_WARN(get_logger(), "invalid or empty lio_scan cloud %lld",
        static_cast<long long>(stamp));
      return false;
    }
    auto up_in_base = observation.attitude;
    if (loop_ && !up_in_base) {
      up_in_base = pose->rotation().unrotate(gtsam::Vector3::UnitZ());
    }
    auto gravity = gravity_window_.take();
    has_gravity_ |= gravity.has_value();
    const auto wall = has_acceleration ? slam::up_from_walls(*cloud, pose->rotation()) : std::nullopt;
    graph_.add_keyframe(stamp, *pose, cloud, up_in_base, observation.wheel, gravity, wall);
    extend_refinement();
    const auto key = graph_.keyframes().size() - 1;
    RCLCPP_INFO(get_logger(), "keyframe %zu stamp_ns=%lld points=%zu attitude=%d wheel=%d gravity=%d wall=%d",
      key, static_cast<long long>(stamp), cloud->size(), observation.attitude.has_value(),
      observation.wheel.has_value(), gravity.has_value(), wall.has_value());
    return true;
  }

  void process_loops(std::stop_token stop)
  {
    std::vector<slam::Keyframe> keys;
    while (!stop.stop_requested()) {
      auto job = take_loop(local_loops_, stop);
      if (!job) {
        return;
      }
      if (job->accepted) {
        loop_->accept(*job->accepted);
      }
      const auto start = Clock::now();
      keys.push_back(std::move(job->key));
      auto result = loop_->detect(keys, job->poses);
      for (const auto & attempt : result.attempts) {
        RCLCPP_INFO(get_logger(),
          "loop_attempt source_ns=%lld target_ns=%lld reason=%s overlap=%.5f rmse=%.5f alignment_ms=%.3f place_correlation=%.5f",
          static_cast<long long>(keys.back().stamp_ns),
          static_cast<long long>(keys[attempt.target].stamp_ns),
          attempt.reason.c_str(), attempt.overlap, attempt.rmse, attempt.alignment_ms,
          attempt.place_correlation);
      }
      RCLCPP_DEBUG(get_logger(), "loop_detection_ms=%.3f",
        std::chrono::duration<double, std::milli>(Clock::now() - start).count());
      send_loop(local_loops_, {keys.size() - 1, std::move(result.constraint)});
    }
  }

  void process_wheel_loops(std::stop_token stop)
  {
    slam::PoseGraph wheel_graph;
    std::vector<slam::Keyframe> keys;
    std::vector<std::size_t> wheel_keys;
    std::optional<slam::LoopConstraint> previous;
    while (!stop.stop_requested()) {
      auto job = take_loop(wheel_loops_, stop);
      if (!job) {
        return;
      }
      const auto start = Clock::now();
      keys.push_back(std::move(job->key));
      std::optional<slam::LoopConstraint> result;
      if (previous) {
        auto measured = wheel_loop_->verify_revisit(
          keys, previous->target, previous->source, previous->relative_pose);
        result = std::move(measured.constraint);
        RCLCPP_INFO(get_logger(), "wheel_loop %zu %zu result=%s overlap=%.5f",
          previous->target, previous->source, measured.attempts.front().reason.c_str(),
          measured.attempts.front().overlap);
        previous.reset();
      }
      const auto & key = keys.back();
      if (key.wheel_pose) {
        wheel_graph.add_keyframe(key.stamp_ns, *key.wheel_pose, key.cloud);
        wheel_keys.push_back(keys.size() - 1);
        auto proposal = wheel_loop_->detect_revisit(wheel_graph.keyframes(), wheel_graph.poses());
        if (proposal.constraint && wheel_graph.add_loop(*proposal.constraint).empty()) {
          wheel_loop_->accept(*proposal.constraint);
          previous = *proposal.constraint;
          previous->target = wheel_keys[previous->target];
          previous->source = wheel_keys[previous->source];
        }
      }
      RCLCPP_DEBUG(get_logger(), "wheel_detection_ms=%.3f",
        std::chrono::duration<double, std::milli>(Clock::now() - start).count());
      send_loop(wheel_loops_, {keys.size() - 1, std::move(result)});
    }
  }

  bool remember_loop(const slam::LoopConstraint & edge)
  {
    const auto same_endpoints = [&](const auto & previous) {
      return previous.target == edge.target && previous.source == edge.source;
    };
    if (std::any_of(refinement_loops_.begin(), refinement_loops_.end(), same_endpoints)) {
      return false;
    }
    refinement_loops_.push_back(edge);
    return true;
  }

  void extend_refinement()
  {
    if (!refined_poses_.empty()) {
      while (refined_poses_.size() < graph_.keyframes().size()) {
        const auto & relative = graph_.odometry_edges()[refined_poses_.size() - 1];
        refined_poses_.push_back(refined_poses_.back() * relative);
      }
    }
  }

  void process_refinements(std::stop_token stop)
  {
    slam::LocalScanMatching local_scans;
    while (!stop.stop_requested()) {
      std::optional<RefinementJob> job;
      {
        std::unique_lock lock(refinement_mutex_);
        if (!refinement_ready_.wait(lock, stop, [this] {return refinement_job_.has_value();})) {
          return;
        }
        job = std::exchange(refinement_job_, std::nullopt);
      }
      const auto start = Clock::now();
      std::optional<slam::PoseGraph::Refinement> refined;
      try {
        const auto factors = local_scans.factors(job->keys, job->confirmed_poses);
        refined = slam::PoseGraph::refine(job->keys, job->loops, job->confirmed_poses, factors);
      } catch (const std::exception & error) {
        RCLCPP_WARN(get_logger(), "global refinement rejected: %s", error.what());
      }
      RCLCPP_INFO(get_logger(), "global_refinement keys=%zu candidates=%zu inliers=%zu ms=%.3f",
        job->keys.size(), job->loops.size(), refined ? refined->inliers : 0,
        std::chrono::duration<double, std::milli>(Clock::now() - start).count());
      if (!refined || refined->inliers == 0) {
        continue;
      }
      {
        std::lock_guard lock(scan_mutex_);
        refinement_result_ = std::move(refined);
      }
      scan_ready_.notify_one();
    }
  }

  bool apply_loop(const slam::LoopConstraint & edge)
  {
    const auto optimize = Clock::now();
    const auto reason = graph_.add_loop(edge);
    RCLCPP_INFO(get_logger(),
      "loop_edge %zu %zu target_ns=%lld source_ns=%lld result=%s optimize_ms=%.3f kind=%s",
      edge.target, edge.source, static_cast<long long>(graph_.keyframes()[edge.target].stamp_ns),
      static_cast<long long>(graph_.keyframes()[edge.source].stamp_ns),
      reason.empty() ? "accepted" : reason.c_str(),
      std::chrono::duration<double, std::milli>(Clock::now() - optimize).count(),
      edge.provisional ? "provisional" : "confirmed");
    return reason.empty();
  }

  void update_snapshot(bool loop_accepted)
  {
    const auto & poses = refined_poses_.empty() ? graph_.map_poses() : refined_poses_;
    {
      const auto correction = poses.back() * graph_.keyframes().back().odom_pose.inverse();
      std::lock_guard lock(correction_mutex_);
      correction_ = correction;
    }
    loop_revision_ += loop_accepted;
    RCLCPP_DEBUG(get_logger(), "global_map_requested stamp_ns=%lld loop_revision=%zu",
      static_cast<long long>(graph_.keyframes().back().stamp_ns), loop_revision_);
    std::optional<Snapshot> snapshot{
      Snapshot{graph_.keyframes(), poses, loop_revision_, loop_accepted}};
    {
      std::lock_guard lock(map_mutex_);
      if (snapshot_) {
        snapshot->loop_accepted |= snapshot_->loop_accepted;
      }
      snapshot_.swap(snapshot);
    }
    map_ready_.notify_one();
  }

  void process_map(std::stop_token stop)
  {
    auto next = Clock::now();
    while (!stop.stop_requested()) {
      std::optional<Snapshot> snapshot;
      {
        std::unique_lock lock(map_mutex_);
        if (!map_ready_.wait(lock, stop, [this] {return snapshot_.has_value();})) {
          return;
        }
        map_ready_.wait_until(lock, stop, next, [this] {return snapshot_->loop_accepted;});
        if (stop.stop_requested()) {
          return;
        }
        snapshot = std::exchange(snapshot_, std::nullopt);
      }
      const auto start = Clock::now();
      nav_msgs::msg::Path path;
      path.header.frame_id = map_frame_;
      path.header.stamp = rclcpp::Time(snapshot->keys.back().stamp_ns);
      for (std::size_t i = 0; i < snapshot->keys.size(); ++i) {
        auto & pose = path.poses.emplace_back();
        pose.header.frame_id = map_frame_;
        pose.header.stamp = rclcpp::Time(snapshot->keys[i].stamp_ns);
        pose.pose = tf2::toMsg(Eigen::Isometry3d(snapshot->poses[i].matrix()));
      }
      auto cloud = slam::GlobalMap::build(
        snapshot->keys, snapshot->poses, map_voxel_size_, map_max_voxels_);
      PointCloud2 message;
      pcl::toROSMsg(cloud, message);
      message.header = path.header;
      if (!stop.stop_requested()) {
        path_publisher_->publish(path);
        map_publisher_->publish(message);
        RCLCPP_INFO(get_logger(),
          "global_map stamp_ns=%lld keys=%zu points=%zu build_ms=%.3f loop_revision=%zu",
          static_cast<long long>(snapshot->keys.back().stamp_ns), snapshot->keys.size(), cloud.size(),
          std::chrono::duration<double, std::milli>(Clock::now() - start).count(),
          snapshot->loop_revision);
      }
      next = Clock::now() + map_period_;
    }
  }

  std::string map_frame_;
  std::string odom_frame_;
  std::string base_frame_;
  double translation_threshold_{};
  double rotation_threshold_{};
  double map_voxel_size_{};
  std::size_t map_max_voxels_{};
  std::chrono::nanoseconds map_period_{};
  slam::PoseGraph graph_;
  std::size_t loop_revision_{};
  std::optional<slam::LoopClosure> loop_;
  std::optional<slam::LoopClosure> wheel_loop_;
  std::optional<tf2_ros::Buffer> tf_buffer_;
  std::optional<tf2_ros::TransformListener> tf_listener_;
  std::unique_ptr<tf2_ros::TransformBroadcaster> broadcaster_;
  rclcpp::Subscription<sensor_msgs::msg::Imu>::SharedPtr imu_subscription_;
  rclcpp::Subscription<nav_msgs::msg::Odometry>::SharedPtr wheel_subscription_;
  rclcpp::Subscription<LioScan>::SharedPtr scan_subscription_;
  rclcpp::Subscription<PoseStamped>::SharedPtr pose_subscription_;
  rclcpp::Publisher<nav_msgs::msg::Path>::SharedPtr path_publisher_;
  rclcpp::Publisher<PointCloud2>::SharedPtr map_publisher_;

  rclcpp::Clock attitude_clock_{RCL_STEADY_TIME};
  std::mutex attitude_mutex_;
  std::string wheel_frame_;
  std::string imu_frame_;
  std::deque<slam::AccelerationSample> accelerations_;
  std::optional<gtsam::Vector3> imu_position_;
  std::condition_variable_any imu_ready_;
  slam::GravityWindow gravity_window_;
  bool has_gravity_{};
  std::deque<std::pair<std::int64_t, gtsam::Vector3>> attitudes_;
  std::deque<std::pair<std::int64_t, gtsam::Pose3>> wheel_poses_;
  std::vector<slam::LoopConstraint> refinement_loops_;
  std::vector<gtsam::Pose3> refined_poses_;
  bool has_verified_wheel_loop_{};
  std::mutex refinement_mutex_;
  std::condition_variable_any refinement_ready_;
  std::optional<RefinementJob> refinement_job_;
  std::mutex correction_mutex_;
  gtsam::Pose3 correction_;
  std::int64_t last_tf_stamp_{-1};
  static constexpr std::size_t scan_queue_depth_ = 16;
  std::size_t dropped_scans_{};
  std::mutex scan_mutex_;
  std::condition_variable_any scan_ready_;
  std::deque<Scan> scans_;
  LoopChannel local_loops_;
  LoopChannel wheel_loops_;
  std::optional<slam::PoseGraph::Refinement> refinement_result_;
  std::mutex map_mutex_;
  std::condition_variable_any map_ready_;
  std::optional<Snapshot> snapshot_;
  std::jthread map_worker_;
  std::jthread loop_worker_;
  std::jthread wheel_loop_worker_;
  std::jthread refinement_worker_;
  std::jthread graph_worker_;
};

}  // namespace

int main(int argc, char ** argv)
{
  rclcpp::init(argc, argv);
  try {
    rclcpp::spin(std::make_shared<AinSlam3dNode>());
  } catch (const std::exception & error) {
    RCLCPP_FATAL(rclcpp::get_logger("ain_slam_3d"), "%s", error.what());
    rclcpp::shutdown();
    return 1;
  }
  rclcpp::shutdown();
  return 0;
}
