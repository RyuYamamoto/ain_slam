// Copyright 2026 Ryu Yamamoto
// SPDX-License-Identifier: Apache-2.0

#ifndef LIDAR_INERTIAL_ODOMETRY__LIDAR_INERTIAL_ODOMETRY_NODE_HPP_
#define LIDAR_INERTIAL_ODOMETRY__LIDAR_INERTIAL_ODOMETRY_NODE_HPP_

#include "lidar_inertial_odometry/lidar_inertial_odometry.hpp"
#include "ain_lio/msg/lio_scan.hpp"

#include <Eigen/Geometry>
#include <boost/lockfree/spsc_queue.hpp>
#include <rclcpp/rclcpp.hpp>

#include <geometry_msgs/msg/pose_with_covariance_stamped.hpp>
#include <nav_msgs/msg/odometry.hpp>
#include <nav_msgs/msg/path.hpp>
#include <sensor_msgs/msg/imu.hpp>
#include <sensor_msgs/msg/point_cloud2.hpp>

#include <tf2_ros/buffer.h>
#include <tf2_ros/transform_broadcaster.h>
#include <tf2_ros/transform_listener.h>

#include <chrono>
#include <condition_variable>
#include <cstddef>
#include <cstdint>
#include <deque>
#include <mutex>
#include <optional>
#include <semaphore>
#include <thread>

class AinLioNode : public rclcpp::Node
{
public:
  explicit AinLioNode(const rclcpp::NodeOptions & options);
  ~AinLioNode() override;
  static std::vector<double> read_time_offsets(const sensor_msgs::msg::PointCloud2 & cloud);

private:
  void callback_points(const sensor_msgs::msg::PointCloud2 & msg);
  void callback_imu(const sensor_msgs::msg::Imu & msg);
  void callback_initial_pose(const geometry_msgs::msg::PoseWithCovarianceStamped & msg);

  void publish_message(const AinLio::Result & result);
  void publish_lio_scans(
    std::stop_token stop, const Eigen::Vector4f & crop_min, const Eigen::Vector4f & crop_max);

  std::optional<Eigen::Isometry3d> sensor_to_base(const std::string & frame);
  void notify_work();
  void process(std::stop_token stop);

  struct Subscriptions
  {
    rclcpp::CallbackGroup::SharedPtr scan_group;
    rclcpp::CallbackGroup::SharedPtr imu_group;
    rclcpp::Subscription<sensor_msgs::msg::PointCloud2>::SharedPtr scan;
    rclcpp::Subscription<sensor_msgs::msg::Imu>::SharedPtr imu;
    rclcpp::Subscription<geometry_msgs::msg::PoseWithCovarianceStamped>::SharedPtr initial_pose;
    rclcpp::Subscription<geometry_msgs::msg::PoseStamped>::SharedPtr matching_pose;
    rclcpp::Subscription<nav_msgs::msg::Odometry>::SharedPtr wheel_odom;
  } subscriptions_;

  struct Publishers
  {
    rclcpp::Publisher<sensor_msgs::msg::PointCloud2>::SharedPtr deskew_scan;
    rclcpp::Publisher<geometry_msgs::msg::PoseStamped>::SharedPtr pose;
    rclcpp::Publisher<geometry_msgs::msg::PoseWithCovarianceStamped>::SharedPtr covariance;
    rclcpp::Publisher<nav_msgs::msg::Path>::SharedPtr path;
    rclcpp::Publisher<sensor_msgs::msg::PointCloud2>::SharedPtr local_map;
  } publishers_;
  rclcpp::Clock steady_clock_{RCL_STEADY_TIME};

  tf2_ros::Buffer tf_buffer_{get_clock()};
  tf2_ros::TransformListener tf_listener_{tf_buffer_};
  std::unique_ptr<tf2_ros::TransformBroadcaster> broadcaster_;

  std::deque<geometry_msgs::msg::PoseStamped> path_poses_;
  std::size_t path_max_poses_{};
  std::chrono::milliseconds path_publish_period_{};
  std::optional<std::int64_t> last_path_stamp_ns_;

  std::string base_frame_id_;
  std::string map_frame_id_;

  std::mutex work_mutex_;
  std::condition_variable_any work_ready_;
  bool work_pending_{};
  std::unique_ptr<AinLio> lio_;
  struct LioScan
  {
    geometry_msgs::msg::PoseStamped estimate;
    PointCloudConstPtr cloud;
    bool imu_only{};
  };
  static constexpr std::size_t scan_queue_depth_ = 4;
  boost::lockfree::spsc_queue<LioScan, boost::lockfree::capacity<scan_queue_depth_>> scan_queue_;
  std::counting_semaphore<scan_queue_depth_ + 1> scan_ready_{0};
  rclcpp::Publisher<ain_lio::msg::LioScan>::SharedPtr lio_scan_publisher_;
  std::size_t dropped_scans_{};
  std::jthread scan_worker_;
  std::jthread worker_;
};

#endif
