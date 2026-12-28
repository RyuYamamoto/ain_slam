// Copyright 2026 Ryu Yamamoto
// SPDX-License-Identifier: Apache-2.0

#include "lidar_inertial_odometry/lidar_inertial_odometry_node.hpp"
#include <pcl/common/transforms.h>
#include <pcl/filters/voxel_grid.h>
#include <pcl_conversions/pcl_conversions.h>
#include <rclcpp_components/register_node_macro.hpp>
#include <tf2_eigen/tf2_eigen.hpp>

#include <algorithm>
#include <array>
#include <bit>
#include <cmath>
#include <numbers>
#include <span>
#include <cstring>
#include <stdexcept>
#include <string_view>
#include <utility>

namespace
{

constexpr double radians_per_degree = std::numbers::pi / 180.0;

AinLio::LioConfig odometry_config(
  rclcpp::Node & node, AinLio::SmootherType smoother_type)
{
  const AinLio::LioConfig defaults{};
  const auto history_capacity = node.declare_parameter<std::int64_t>(
    "voxel_history_capacity", defaults.voxel_history_capacity);
  if (!std::in_range<int>(history_capacity)) {
    throw std::invalid_argument("voxel_history_capacity is out of range");
  }
  return {
    .max_correspondence_distance = node.declare_parameter<double>("max_correspondence_distance"),
    .transformation_epsilon = node.declare_parameter<double>("transformation_epsilon"),
    .correspondence_randomness = static_cast<int>(
      node.declare_parameter<int>("correspondence_randomness")),
    .resolution = node.declare_parameter<double>("resolution"),
    .max_iteration = static_cast<int>(node.declare_parameter<int>("max_iteration")),
    .omp_num_thread = static_cast<int>(node.declare_parameter<int>("omp_num_thread")),
    .translation_threshold = node.declare_parameter<double>("translation_threshold"),
    .rotation_threshold = node.declare_parameter<double>("rotation_threshold") * radians_per_degree,
    .voxel_map_resolution = node.declare_parameter<double>("voxel_map_resolution"),
    .max_submap_size = static_cast<int>(node.declare_parameter<int>("max_submap_size")),
    .max_keyframe_history = static_cast<int>(
      node.declare_parameter<int>("max_keyframe_history", defaults.max_keyframe_history)),
    .use_incremental_voxel_map = node.declare_parameter<bool>(
      "use_incremental_voxel_map", defaults.use_incremental_voxel_map),
    .gravity = node.declare_parameter<double>("gravity"),
    .imu_calibration_time = node.declare_parameter<double>("imu_calibration_time"),
    .imu_calibration_max_angular_velocity = node.declare_parameter<double>(
      "imu_calibration_max_angular_velocity", defaults.imu_calibration_max_angular_velocity),
    .imu_calibration_max_acceleration_deviation = node.declare_parameter<double>(
      "imu_calibration_max_acceleration_deviation",
      defaults.imu_calibration_max_acceleration_deviation),
    .imu_calibration_max_acceleration_stddev = node.declare_parameter<double>(
      "imu_calibration_max_acceleration_stddev", defaults.imu_calibration_max_acceleration_stddev),
    .max_imu_gap = node.declare_parameter<double>("max_imu_gap", defaults.max_imu_gap),
    .max_pose_correction_translation = node.declare_parameter<double>(
      "max_pose_correction_translation", defaults.max_pose_correction_translation),
    .max_pose_correction_rotation = node.declare_parameter<double>("max_pose_correction_rotation",
      defaults.max_pose_correction_rotation / radians_per_degree) * radians_per_degree,
    .smoother_type = smoother_type,
    .point_to_plane_min_information = node.declare_parameter<double>(
      "point_to_plane_min_information", defaults.point_to_plane_min_information),
    .point_to_plane_min_information_ratio = node.declare_parameter<double>(
      "point_to_plane_min_information_ratio", defaults.point_to_plane_min_information_ratio),
    .point_to_plane_balance_support = node.declare_parameter<bool>(
      "point_to_plane_balance_support", defaults.point_to_plane_balance_support),
    .use_parallel_wall_heading = node.declare_parameter<bool>(
      "use_parallel_wall_heading", defaults.use_parallel_wall_heading),
    .voxel_history_capacity = static_cast<int>(history_capacity),
    .compensate_imu_rotation = node.declare_parameter<bool>(
      "compensate_imu_rotation", defaults.compensate_imu_rotation)};
}

Eigen::Vector4f crop_bound(rclcpp::Node & node, const std::string & prefix)
{
  return {static_cast<float>(node.declare_parameter<double>(prefix + "_x")),
    static_cast<float>(node.declare_parameter<double>(prefix + "_y")),
    static_cast<float>(node.declare_parameter<double>(prefix + "_z")), 1.f};
}

bool fits_point(
  const sensor_msgs::msg::PointCloud2 & cloud, const sensor_msgs::msg::PointField & field,
  std::size_t size)
{
  return field.offset <= cloud.point_step && size <= cloud.point_step - field.offset;
}

void validate_point_layout(const sensor_msgs::msg::PointCloud2 & cloud)
{
  using sensor_msgs::msg::PointField;
  constexpr bool native_big_endian = std::endian::native == std::endian::big;
  if (cloud.width == 0 || cloud.height == 0) {
    throw std::invalid_argument("empty point cloud");
  }
  if (cloud.point_step == 0 || cloud.is_bigendian != native_big_endian ||
    cloud.row_step < std::uint64_t{cloud.width} * cloud.point_step ||
    cloud.data.size() != std::uint64_t{cloud.height} * cloud.row_step)
  {
    throw std::invalid_argument("invalid point cloud layout or byte order");
  }

  const auto pcl_float_field = [](const auto & field) {
    return field.datatype == PointField::FLOAT32 && field.count <= 1;
  };
  for (const auto * axis : {"x", "y", "z"}) {
    const auto field = std::find_if(cloud.fields.begin(), cloud.fields.end(), [axis](const auto & f) {
      return f.name == axis;
    });
    if (field == cloud.fields.end() || !pcl_float_field(*field) ||
      !fits_point(cloud, *field, sizeof(float)))
    {
      throw std::invalid_argument(std::string("invalid point field ") + axis);
    }
  }

  for (const auto & field : cloud.fields) {
    if (field.name == "intensity" && pcl_float_field(field) &&
      !fits_point(cloud, field, sizeof(float)))
    {
      throw std::invalid_argument("invalid point field intensity");
    }
  }
}

template<typename T>
std::vector<double> read_point_time_offsets(
  const sensor_msgs::msg::PointCloud2 & cloud, const sensor_msgs::msg::PointField & field,
  std::uint8_t type, double scale)
{
  using sensor_msgs::msg::PointField;
  T value{};
  if (field.datatype != type || field.count != 1 || !fits_point(cloud, field, sizeof(T))) {
    throw std::invalid_argument("invalid point time field " + field.name);
  }
  std::vector<double> offsets;
  offsets.reserve(std::size_t{cloud.width} * cloud.height);
  double first = 0.0;
  for (std::size_t row = 0; row < cloud.height; ++row) {
    const auto bytes = std::span(cloud.data).subspan(row * cloud.row_step, cloud.row_step);
    const auto * point_time = bytes.data() + field.offset;
    for (std::size_t col = 0; col < cloud.width; ++col) {
      std::memcpy(&value, point_time + col * cloud.point_step, sizeof(value));
      if (offsets.empty()) {
        if (type == PointField::FLOAT64 && value > 1e14) {
          scale = 1e-9f;
        }
        first = static_cast<double>(value) * scale;
      }
      const auto offset = static_cast<double>(value) * scale - first;
      if (!std::isfinite(offset)) {
        throw std::invalid_argument("non-finite point time in " + field.name);
      }
      offsets.push_back(offset);
    }
  }
  return offsets;
}

}  // namespace

AinLioNode::AinLioNode(const rclcpp::NodeOptions & options)
: Node("lidar_inertial_odometry", options)
{
  base_frame_id_ = this->declare_parameter<std::string>("base_frame_id");
  map_frame_id_ = this->declare_parameter<std::string>("map_frame_id");

  rcl_interfaces::msg::ParameterDescriptor path_parameter;
  path_parameter.read_only = true;
  path_parameter.description = "Maximum number of poses in odometry_path (0 keeps all poses).";
  const auto max_poses = declare_parameter<std::int64_t>("path_max_poses", 1200, path_parameter);
  path_parameter.description =
    "Minimum sensor time between odometry_path messages in milliseconds (0 publishes every scan).";
  const auto period_ms = declare_parameter<std::int64_t>(
    "path_publish_period_ms", 500, path_parameter);
  if (max_poses < 0 || period_ms < 0) {
    throw std::invalid_argument("path_max_poses and path_publish_period_ms must be nonnegative");
  }
  path_max_poses_ = static_cast<std::size_t>(max_poses);
  path_publish_period_ = std::chrono::milliseconds{period_ms};

  const auto smoother_type = this->declare_parameter<std::string>("smoother_type", "Fixed Lag");
  using SmootherType = AinLio::SmootherType;
  const auto type = smoother_type == "Factor Graph" ? std::optional{SmootherType::FactorGraph} :
    smoother_type == "GTSAM Fixed Lag" ? std::optional{SmootherType::GtsamFixedLag} :
    smoother_type == "Fixed Lag" ? std::optional{SmootherType::FixedLag} : std::nullopt;
  if (!type) {
    const auto error = "Unsupported smoother_type '" + smoother_type +
      "'. Use 'Factor Graph', 'GTSAM Fixed Lag', or 'Fixed Lag'.";
    RCLCPP_FATAL(get_logger(), "%s", error.c_str());
    throw std::invalid_argument(error);
  }

  declare_parameter<double>("map_removal_distance");
  const auto config = odometry_config(*this, *type);
  const bool use_local_coordinates = declare_parameter<bool>("use_local_coordinates");
  rcl_interfaces::msg::ParameterDescriptor slam_parameter;
  slam_parameter.read_only = true;
  const bool publish_scan = declare_parameter<bool>("publish_lio_scan", false, slam_parameter);
  const bool publish_tf = declare_parameter<bool>("publish_tf", false, slam_parameter);
  const auto wheel_odom_topic =
    declare_parameter<std::string>("wheel_odom_topic", "", slam_parameter);
  const double wheel_speed_stddev =
    declare_parameter<double>("wheel_speed_stddev", 0.15, slam_parameter);
  if (!std::isfinite(wheel_speed_stddev) || wheel_speed_stddev <= 0.0) {
    throw std::invalid_argument("wheel_speed_stddev must be finite and positive");
  }
  if ((publish_tf || publish_scan) &&
    (base_frame_id_.empty() || map_frame_id_.empty() || base_frame_id_ == map_frame_id_ ||
    !use_local_coordinates))
  {
    throw std::invalid_argument("SLAM outputs require distinct frames and local coordinates");
  }
  lio_ = std::make_unique<AinLio>(
    config, use_local_coordinates, get_logger().get_effective_level() <= rclcpp::Logger::Level::Debug,
    std::function<void()>{}, [this] {notify_work();});
  lio_->set_scan_voxel_size(declare_parameter<double>("scan_voxel_size"));
  const auto minimum = crop_bound(*this, "crop_min");
  const auto maximum = crop_bound(*this, "crop_max");
  lio_->set_crop_area(minimum, maximum);

  using geometry_msgs::msg::PoseStamped;
  using geometry_msgs::msg::PoseWithCovarianceStamped;
  using nav_msgs::msg::Odometry;
  using sensor_msgs::msg::Imu;
  using sensor_msgs::msg::PointCloud2;
  const rclcpp::SensorDataQoS sensor_qos;
  const rclcpp::QoS pose_qos(10);
  auto local_map_qos = rclcpp::QoS(1).transient_local();
  publishers_ = {
    .deskew_scan = create_publisher<PointCloud2>("deskew_scan", sensor_qos),
    .pose = create_publisher<PoseStamped>("pose_stamped", pose_qos),
    .covariance = create_publisher<PoseWithCovarianceStamped>("pose_with_covariance_stamped", pose_qos),
    .path = create_publisher<nav_msgs::msg::Path>("odometry_path", pose_qos),
    .local_map = create_publisher<PointCloud2>("local_map", local_map_qos)};
  if (publish_tf) {
    broadcaster_ = std::make_unique<tf2_ros::TransformBroadcaster>(this);
  }
  if (publish_scan) {
    lio_scan_publisher_ = create_publisher<ain_lio::msg::LioScan>("lio_scan", scan_queue_depth_);
  }

  const auto exclusive = rclcpp::CallbackGroupType::MutuallyExclusive;
  rclcpp::SubscriptionOptions scans;
  rclcpp::SubscriptionOptions imu;
  scans.qos_overriding_options = {rclcpp::QosPolicyKind::Reliability};
  imu.qos_overriding_options = {rclcpp::QosPolicyKind::Reliability, rclcpp::QosPolicyKind::History};
  scans.callback_group = create_callback_group(exclusive);
  imu.callback_group = create_callback_group(exclusive);
  subscriptions_ = {
    .scan_group = scans.callback_group,
    .imu_group = imu.callback_group,
    .scan = create_subscription<PointCloud2>("points_raw", sensor_qos,
      [this](const PointCloud2 & scan) {callback_points(scan);}, scans),
    .imu = create_subscription<Imu>("imu_raw", sensor_qos,
      [this](const Imu & sample) {callback_imu(sample);}, imu),
    .initial_pose = create_subscription<PoseWithCovarianceStamped>("initialpose_3d", pose_qos,
      [this](const PoseWithCovarianceStamped & pose) {callback_initial_pose(pose);}),
    .matching_pose = create_subscription<PoseStamped>("matching_pose", 5, [](const PoseStamped &) {}),
    .wheel_odom = {}};
  if (!wheel_odom_topic.empty()) {
    subscriptions_.wheel_odom = create_subscription<Odometry>(wheel_odom_topic, sensor_qos,
      [this, wheel_speed_stddev](const Odometry & msg) {
        if (msg.child_frame_id != base_frame_id_) {
          RCLCPP_WARN_THROTTLE(get_logger(), steady_clock_, 5000,
            "Wheel odometry child frame '%s' does not match '%s'",
            msg.child_frame_id.c_str(), base_frame_id_.c_str());
          return;
        }
        const Eigen::Vector2d variance{msg.twist.covariance[0], msg.twist.covariance[7]};
        if (!variance.allFinite() || (variance.array() < 0.).any()) {
          return;
        }
        lio_->insert_wheel_velocity({rclcpp::Time(msg.header.stamp).seconds(),
          {msg.twist.twist.linear.x, msg.twist.twist.linear.y},
          variance.array().sqrt().max(wheel_speed_stddev).matrix()});
      });
  }

  declare_parameter<double>("publish_frequency", 10.0);
  if (get_node_parameters_interface()->get_parameter_overrides().contains("publish_frequency")) {
    RCLCPP_WARN(get_logger(), "publish_frequency is deprecated; odometry runs on sensor input");
  }
  worker_ = std::jthread([this](std::stop_token stop) {
    try {
      process(stop);
    } catch (const std::exception & error) {
      const auto context = get_node_base_interface()->get_context();
      if (rclcpp::ok(context)) {
        RCLCPP_FATAL(get_logger(), "Odometry worker stopped: %s", error.what());
        rclcpp::shutdown(context, "odometry worker failed");
      }
    }
  });
  if (lio_scan_publisher_) {
    scan_worker_ = std::jthread([this, minimum, maximum](std::stop_token stop) {
      publish_lio_scans(stop, minimum, maximum);
    });
  }
}

AinLioNode::~AinLioNode()
{
  worker_.request_stop();
  worker_.join();
  if (scan_worker_.joinable()) {
    scan_worker_.request_stop();
    scan_ready_.release();
    scan_worker_.join();
  }
}

void AinLioNode::publish_lio_scans(
  std::stop_token stop, const Eigen::Vector4f & crop_min, const Eigen::Vector4f & crop_max)
{
  while (!stop.stop_requested()) {
    scan_ready_.acquire();
    LioScan scan;
    if (stop.stop_requested() || !scan_queue_.pop(scan)) {
      return;
    }
    try {
      auto points = pcl::make_shared<PointCloud>();
      for (const auto & point : *scan.cloud) {
        const auto xyz = point.getVector3fMap().array();
        if (pcl::isFinite(point) && std::isfinite(point.intensity) &&
          !((xyz >= crop_min.head<3>().array()) && (xyz <= crop_max.head<3>().array())).all())
        {
          points->push_back(point);
        }
      }
      pcl::VoxelGrid<PointType> filter;
      filter.setLeafSize(0.25f, 0.25f, 0.25f);
      filter.setInputCloud(points);
      PointCloud filtered;
      filter.filter(filtered);
      constexpr std::size_t max_points = 12000;
      if (filtered.size() > max_points) {
        PointCloud sampled;
        sampled.reserve(max_points);
        for (std::size_t i = 0; i < max_points; ++i) {
          sampled.push_back(filtered[i * filtered.size() / max_points]);
        }
        filtered = std::move(sampled);
      }
      ain_lio::msg::LioScan message;
      message.header = scan.estimate.header;
      message.pose = scan.estimate.pose;
      message.imu_only = scan.imu_only;
      pcl::toROSMsg(filtered, message.deskew_scan);
      message.deskew_scan.header = message.header;
      message.deskew_scan.header.frame_id = base_frame_id_;
      lio_scan_publisher_->publish(message);
      RCLCPP_DEBUG(get_logger(), "lio_scan_published %lld depth=%zu",
        static_cast<long long>(rclcpp::Time(message.header.stamp).nanoseconds()),
        scan_queue_.read_available());
    } catch (const std::exception & error) {
      if (!rclcpp::ok(get_node_base_interface()->get_context())) {
        return;
      }
      RCLCPP_WARN(get_logger(), "lio_scan_failed %lld: %s",
        static_cast<long long>(rclcpp::Time(scan.estimate.header.stamp).nanoseconds()), error.what());
    }
  }
}

void AinLioNode::notify_work()
{
  {
    std::scoped_lock lock(work_mutex_);
    work_pending_ = true;
  }
  work_ready_.notify_one();
}

void AinLioNode::process(std::stop_token stop)
{
  const auto context = get_node_base_interface()->get_context();
  while (!stop.stop_requested() && rclcpp::ok(context)) {
    {
      std::unique_lock lock(work_mutex_);
      if (!work_ready_.wait(lock, stop, [this] {return work_pending_;}) || stop.stop_requested()) {
        return;
      }
      work_pending_ = false;
    }
    bool consumed;
    do {
      auto result = lio_->process(&consumed);
      if (!result) {
        continue;
      }
      if (!rclcpp::ok(context)) {
        return;
      }
      if (result->imu_only) {
        RCLCPP_WARN_THROTTLE(
          get_logger(), steady_clock_, 2000, "LiDAR registration rejected, using IMU");
      }
      const auto start = std::chrono::steady_clock::now();
      publish_message(*result);
      const auto elapsed = std::chrono::duration<double, std::milli>(
        std::chrono::steady_clock::now() - start).count();
      RCLCPP_DEBUG(get_logger(),
        "scan_published %lld publish_ms=%.6f map_stamp_ns=%lld steady_ns=%lld",
        static_cast<long long>(result->stamp_ns), elapsed,
        static_cast<long long>(result->map_stamp_ns), static_cast<long long>(
          std::chrono::duration_cast<std::chrono::nanoseconds>(
            std::chrono::steady_clock::now().time_since_epoch()).count()));
      const auto stamp = static_cast<builtin_interfaces::msg::Time>(rclcpp::Time(result->stamp_ns));
      RCLCPP_DEBUG(get_logger(), "published %d %u", stamp.sec, stamp.nanosec);
    } while (consumed && !stop.stop_requested() && rclcpp::ok(context));
  }
}

void AinLioNode::publish_message(const AinLio::Result & result)
{
  geometry_msgs::msg::PoseStamped estimate;
  auto & header = estimate.header;
  header.stamp = rclcpp::Time(result.stamp_ns);
  header.frame_id = map_frame_id_;

  PointCloud cloud;
  pcl::transformPointCloud(*result.deskew_scan, cloud, result.pose);
  sensor_msgs::msg::PointCloud2 deskew_scan;
  pcl::toROSMsg(cloud, deskew_scan);
  deskew_scan.header = header;
  publishers_.deskew_scan->publish(deskew_scan);

  estimate.pose = tf2::toMsg(Eigen::Isometry3d(result.pose.cast<float>().cast<double>()));
  publishers_.pose->publish(estimate);
  if (broadcaster_) {
    geometry_msgs::msg::TransformStamped transform;
    transform.header = header;
    transform.child_frame_id = base_frame_id_;
    transform.transform.translation.x = estimate.pose.position.x;
    transform.transform.translation.y = estimate.pose.position.y;
    transform.transform.translation.z = estimate.pose.position.z;
    transform.transform.rotation = estimate.pose.orientation;
    broadcaster_->sendTransform(transform);
  }

  if (result.covariance) {
    geometry_msgs::msg::PoseWithCovarianceStamped estimate_with_covariance;
    estimate_with_covariance.header = header;
    estimate_with_covariance.pose.pose = estimate.pose;
    using RowMajorCovariance = Eigen::Matrix<double, 6, 6, Eigen::RowMajor>;
    Eigen::Map<RowMajorCovariance> output(estimate_with_covariance.pose.covariance.data());
    output = *result.covariance;
    publishers_.covariance->publish(estimate_with_covariance);
  }

  path_poses_.push_back(std::move(estimate));
  if (path_max_poses_ != 0 && path_poses_.size() > path_max_poses_) {
    path_poses_.pop_front();
  }
  if (!last_path_stamp_ns_ || result.stamp_ns < *last_path_stamp_ns_ ||
    std::chrono::duration_cast<std::chrono::milliseconds>(
      std::chrono::nanoseconds{result.stamp_ns - *last_path_stamp_ns_}) >= path_publish_period_)
  {
    nav_msgs::msg::Path path;
    path.header = path_poses_.back().header;
    path.poses.assign(path_poses_.begin(), path_poses_.end());
    publishers_.path->publish(path);
    last_path_stamp_ns_ = result.stamp_ns;
  }
  if (lio_scan_publisher_) {
    if (scan_queue_.push({path_poses_.back(), result.deskew_scan, result.imu_only})) {
      scan_ready_.release();
    } else {
      RCLCPP_DEBUG(get_logger(), "lio_scan_dropped %lld total=%zu",
        static_cast<long long>(result.stamp_ns), ++dropped_scans_);
    }
  }
}

std::vector<double> AinLioNode::read_time_offsets(
  const sensor_msgs::msg::PointCloud2 & cloud)
{
  using sensor_msgs::msg::PointField;
  validate_point_layout(cloud);

  constexpr std::array<std::string_view, 4> time_fields{"t", "time", "timestamp", "time_stamp"};
  const auto field = std::find_if(cloud.fields.begin(), cloud.fields.end(), [&](const auto & f) {
    return std::find(time_fields.begin(), time_fields.end(), f.name) != time_fields.end();
  });
  if (field == cloud.fields.end()) {
    return {};
  }

  if (field->name == "t" || field->name == "time_stamp") {
    return read_point_time_offsets<std::uint32_t>(cloud, *field, PointField::UINT32, 1e-9f);
  }
  if (field->name == "time") {
    return read_point_time_offsets<float>(cloud, *field, PointField::FLOAT32, 1.0);
  }
  return read_point_time_offsets<double>(cloud, *field, PointField::FLOAT64, 1.0);
}

void AinLioNode::callback_points(const sensor_msgs::msg::PointCloud2 & msg)
{
  const auto received = std::chrono::steady_clock::now();
  sensor_type::Lidar scan;
  try {
    scan.time_offsets = read_time_offsets(msg);
    scan.stamp_ns = rclcpp::Time(msg.header.stamp).nanoseconds();
  } catch (const std::exception & error) {
    RCLCPP_WARN_THROTTLE(get_logger(), steady_clock_, 1000, "Discarding scan: %s", error.what());
    return;
  }

  const auto transform = sensor_to_base(msg.header.frame_id);
  if (!transform) {
    return;
  }

  scan.raw_points = std::make_unique<PointCloud>();
  auto & cloud = *scan.raw_points;
  pcl::fromROSMsg(msg, cloud);
  if (cloud.empty() || (!scan.time_offsets.empty() && cloud.size() != scan.time_offsets.size())) {
    RCLCPP_WARN_THROTTLE(
      get_logger(), steady_clock_, 1000, "Discarding scan: point count does not match input layout");
    return;
  }

  pcl::transformPointCloud(cloud, cloud, transform->matrix().cast<float>().eval());
  const auto accepted = std::chrono::steady_clock::now();
  RCLCPP_DEBUG(
    get_logger(), "scan_received %lld conversion_ms=%.6f received_ns=%lld steady_ns=%lld",
    static_cast<long long>(scan.stamp_ns),
    std::chrono::duration<double, std::milli>(accepted - received).count(),
    static_cast<long long>(std::chrono::duration_cast<std::chrono::nanoseconds>(
      received.time_since_epoch()).count()),
    static_cast<long long>(std::chrono::duration_cast<std::chrono::nanoseconds>(
      accepted.time_since_epoch()).count()));
  lio_->insert_points(std::move(scan));
  RCLCPP_DEBUG(get_logger(), "accepted %d %u", msg.header.stamp.sec, msg.header.stamp.nanosec);
}

void AinLioNode::callback_imu(const sensor_msgs::msg::Imu & msg)
{
  const auto transform = sensor_to_base(msg.header.frame_id);
  if (!transform) {
    return;
  }

  const auto & a = msg.linear_acceleration;
  const auto & w = msg.angular_velocity;
  const rclcpp::Time stamp(msg.header.stamp);
  RCLCPP_DEBUG(get_logger(), "imu_header %lld", static_cast<long long>(stamp.nanoseconds()));
  lio_->insert_imu({stamp.seconds(),
    transform->linear() * Eigen::Vector3d(a.x, a.y, a.z),
    transform->linear() * Eigen::Vector3d(w.x, w.y, w.z)});
}

void AinLioNode::callback_initial_pose(
  const geometry_msgs::msg::PoseWithCovarianceStamped & msg)
{
  Eigen::Affine3d pose;
  tf2::fromMsg(msg.pose.pose, pose);
  lio_->insert_initial_pose({rclcpp::Time(msg.header.stamp).seconds(),
    pose.matrix().cast<float>().cast<double>()});
}

std::optional<Eigen::Isometry3d> AinLioNode::sensor_to_base(
  const std::string & frame)
{
  try {
    return tf2::transformToEigen(tf_buffer_.lookupTransform(base_frame_id_, frame, tf2::TimePointZero));
  } catch (const tf2::TransformException & error) {
    RCLCPP_ERROR(get_logger(), "%s", error.what());
    return std::nullopt;
  }
}

RCLCPP_COMPONENTS_REGISTER_NODE(AinLioNode)
