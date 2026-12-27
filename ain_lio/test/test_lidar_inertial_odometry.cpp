// Copyright 2026 Ryu Yamamoto
//
// Licensed under the Apache License, Version 2.0 (the "License");
// you may not use this file except in compliance with the License.
// You may obtain a copy of the License at
//
//     http://www.apache.org/licenses/LICENSE-2.0
//
// Unless required by applicable law or agreed to in writing, software
// distributed under the License is distributed on an "AS IS" BASIS,
// WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
// See the License for the specific language governing permissions and
// limitations under the License.

#include "lidar_inertial_odometry/lidar_inertial_odometry_node.hpp"
#include "odometry_internal.hpp"
#include "ain_core/fixed_lag_smoother.hpp"
#include "ain_core/point_to_plane.hpp"

#include <gtsam/inference/Symbol.h>
#include <gtsam/linear/JacobianFactor.h>
#include <gtsam/nonlinear/LinearContainerFactor.h>
#include <gtsam/slam/PriorFactor.h>
#include <gtsam_unstable/nonlinear/IncrementalFixedLagSmoother.h>

#include <gtest/gtest.h>
#include <pcl/common/transforms.h>

#include <Eigen/Eigenvalues>

#include <semaphore>

#include <algorithm>
#include <array>
#include <atomic>
#include <chrono>
#include <condition_variable>
#include <cstring>
#include <limits>
#include <memory>
#include <mutex>
#include <numbers>
#include <optional>
#include <stdexcept>
#include <string>
#include <thread>
#include <vector>

class LioNode : public testing::Test
{
protected:
  static bool wait_for_graph(rclcpp::Node & node, const auto & ready)
  {
    const auto event = node.get_graph_event();
    const auto deadline = std::chrono::steady_clock::now() + std::chrono::seconds(2);
    while (!ready()) {
      const auto now = std::chrono::steady_clock::now();
      if (now >= deadline) {
        return ready();
      }
      node.wait_for_graph_change(event, deadline - now);
      event->check_and_clear();
    }
    return true;
  }

private:
  void SetUp() override
  {
    const char * args[]{"test_lio_node", "--ros-args", "--disable-external-lib-logs"};
    rclcpp::init(3, args);
  }

  void TearDown() override
  {
    rclcpp::shutdown();
  }
};

TEST_F(LioNode, UsesTheEstimatorInformationRatioUnlessOverridden)
{
  rclcpp::NodeOptions options;
  options.arguments({"--ros-args", "--params-file", LIO_CONFIG_PATH});
  options.append_parameter_override("use_local_coordinates", true);
  const auto ratio = [&] {
      const auto node = std::make_shared<AinLioNode>(options);
      return node->get_parameter("point_to_plane_min_information_ratio").as_double();
    };
  EXPECT_DOUBLE_EQ(ratio(), AinLio::LioConfig{}.point_to_plane_min_information_ratio);
  options.append_parameter_override("point_to_plane_min_information_ratio", 0.1);
  EXPECT_DOUBLE_EQ(ratio(), 0.1);
}

TEST_F(LioNode, EnablesParallelWallHeadingUnlessExplicitlyDisabled)
{
  rclcpp::NodeOptions options;
  options.arguments({"--ros-args", "--params-file", LIO_CONFIG_PATH});
  options.append_parameter_override("use_local_coordinates", true);
  const auto enabled = [&options] {
      const auto node = std::make_shared<AinLioNode>(options);
      return node->get_parameter("use_parallel_wall_heading").as_bool();
    };
  EXPECT_TRUE(enabled());
  options.append_parameter_override("use_parallel_wall_heading", false);
  EXPECT_FALSE(enabled());
}

TEST_F(LioNode, ReplayCanRequestReliableScansAndAllImuSamplesOnRemappedTopics)
{
  rclcpp::NodeOptions options;
  options.arguments(
    {"--ros-args", "--params-file", LIO_CONFIG_PATH, "-r", "points_raw:=/lidar/points",
      "-r", "imu_raw:=/sensor/imu"});
  options.append_parameter_override("use_local_coordinates", true);
  const auto check = [&options](rclcpp::ReliabilityPolicy expected, const std::string & history) {
      const auto node = std::make_shared<AinLioNode>(options);
      const auto matches = [&](const char * topic) {
          const auto endpoints = node->get_subscriptions_info_by_topic(topic);
          return endpoints.size() == 1 && endpoints.front().qos_profile().reliability() == expected;
        };
      ASSERT_TRUE(wait_for_graph(*node, [&] {
        return matches("/lidar/points") && matches("/sensor/imu");
      }));
      EXPECT_EQ(node->get_parameter("qos_overrides./sensor/imu.subscription.history").as_string(),
        history);
    };
  check(rclcpp::ReliabilityPolicy::BestEffort, "keep_last");
  options.append_parameter_override(
    "qos_overrides./lidar/points.subscription.reliability", std::string{"reliable"});
  options.append_parameter_override(
    "qos_overrides./sensor/imu.subscription.reliability", std::string{"reliable"});
  options.append_parameter_override(
    "qos_overrides./sensor/imu.subscription.history", std::string{"keep_all"});
  check(rclcpp::ReliabilityPolicy::Reliable, "keep_all");
}

TEST_F(LioNode, SlamOutputsAreOptInWithoutReplacingExistingPublishers)
{
  rclcpp::NodeOptions options;
  options.arguments({"--ros-args", "--params-file", LIO_CONFIG_PATH});
  options.append_parameter_override("use_local_coordinates", true);
  const auto default_node = std::make_shared<AinLioNode>(options);
  EXPECT_FALSE(default_node->get_parameter("publish_lio_scan").as_bool());
  EXPECT_FALSE(default_node->get_parameter("publish_tf").as_bool());
  const auto own_topics = [](const auto & node) {
      return node->get_node_graph_interface()->get_publisher_names_and_types_by_node(
        node->get_name(), node->get_namespace());
    };
  ASSERT_TRUE(wait_for_graph(*default_node, [&] {
    const auto topics = own_topics(default_node);
    return topics.contains("/pose_stamped") && topics.contains("/deskew_scan");
  }));
  options.arguments({"--ros-args", "--params-file", LIO_CONFIG_PATH, "-r", "__node:=lio_with_slam"});
  options.append_parameter_override("publish_lio_scan", true);
  options.append_parameter_override("publish_tf", true);
  const auto slam_node = std::make_shared<AinLioNode>(options);
  ASSERT_TRUE(wait_for_graph(*slam_node, [&] {
    const auto topics = own_topics(slam_node);
    return topics.contains("/pose_stamped") && topics.contains("/deskew_scan") &&
           topics.contains("/tf") && topics.contains("/lio_scan");
  }));
  EXPECT_FALSE(wait_for_graph(*default_node, [&] {
    const auto topics = own_topics(default_node);
    return topics.contains("/lio_scan") || topics.contains("/tf");
  }));
  const auto topics = own_topics(slam_node);
  ASSERT_TRUE(topics.contains("/lio_scan"));
  EXPECT_EQ(topics.at("/lio_scan"), std::vector<std::string>{"ain_lio/msg/LioScan"});
}

using namespace std::chrono_literals;

namespace
{

using sensor_msgs::msg::PointCloud2;
using sensor_msgs::msg::PointField;
using gtsam::symbol_shorthand::X;
using Matrix6d = Eigen::Matrix<double, 6, 6>;

PointField field(const std::string & name, std::uint32_t offset, std::uint8_t datatype)
{
  PointField result;
  result.name = name;
  result.offset = offset;
  result.datatype = datatype;
  result.count = 1;
  return result;
}

template<class T>
PointCloud2 timed_cloud(const char * name, std::uint8_t type, T first, T second)
{
  PointCloud2 cloud;
  cloud.width = 1;
  cloud.height = 2;
  cloud.point_step = 20;
  cloud.row_step = 24;
  cloud.fields = {
    field("x", 0, PointField::FLOAT32), field("y", 4, PointField::FLOAT32),
    field("z", 8, PointField::FLOAT32), field(name, 12, type)};
  cloud.data.resize(cloud.height * cloud.row_step);
  std::memcpy(cloud.data.data() + 12, &first, sizeof(T));
  std::memcpy(cloud.data.data() + cloud.row_step + 12, &second, sizeof(T));
  return cloud;
}

std::unique_ptr<PointCloud> points()
{
  auto cloud = std::make_unique<PointCloud>();
  cloud->push_back(PointType(2.f, 0.f, 0.f, 1.f));
  cloud->push_back(PointType(3.f, 0.f, 0.f, 1.f));
  return cloud;
}

class BuildGate
{
public:
  void block()
  {
    std::unique_lock<std::mutex> lock(mutex_);
    const auto request = ++entered_;
    condition_.notify_all();
    condition_.wait(lock, [this, request] {return released_ >= request;});
  }

  bool wait_until_entered(std::size_t request, std::chrono::milliseconds timeout = 2s)
  {
    std::unique_lock<std::mutex> lock(mutex_);
    return condition_.wait_for(lock, timeout, [this, request] {return entered_ >= request;});
  }

  void release_through(std::size_t request)
  {
    std::lock_guard<std::mutex> lock(mutex_);
    released_ = std::max(released_, request);
    condition_.notify_all();
  }

private:
  std::mutex mutex_;
  std::condition_variable condition_;
  std::size_t entered_{0};
  std::size_t released_{0};
};

struct ReleaseGate
{
  BuildGate & gate;
  ~ReleaseGate() {gate.release_through(std::numeric_limits<std::size_t>::max());}
};

std::optional<AinLio::Result> process_queued_scan(AinLio & lio)
{
  const auto deadline = MapManager::Clock::now() + 2s;
  while (MapManager::Clock::now() < deadline) {
    bool consumed = false;
    auto result = lio.process(&consumed);
    if (consumed) {
      return result;
    }
    std::this_thread::yield();
  }
  bool consumed = false;
  auto result = lio.process(&consumed);
  EXPECT_TRUE(consumed);
  return result;
}

std::optional<MapManager::CompletedMap> wait_for_map(MapManager & map)
{
  const auto deadline = MapManager::Clock::now() + 2s;
  while (MapManager::Clock::now() < deadline) {
    if (auto result = map.take_local_map()) {
      return result;
    }
    std::this_thread::sleep_for(1ms);
  }
  return std::nullopt;
}

}  // namespace

class AinLioTest : public testing::Test
{
protected:
  static AinLio::LioConfig config()
  {
    AinLio::LioConfig cfg{};
    cfg.resolution = 0.25;
    cfg.max_correspondence_distance = 2.0;
    cfg.correspondence_randomness = 4;
    cfg.transformation_epsilon = 0.01;
    cfg.max_iteration = 64;
    cfg.omp_num_thread = 1;
    cfg.voxel_map_resolution = 0.25;
    cfg.max_submap_size = 2;
    cfg.translation_threshold = -1.0;
    cfg.gravity = 9.80665;
    cfg.imu_calibration_time = 0.04;
    return cfg;
  }

  static void expect_matches_reference(MapManager::Registration & prepared)
  {
    const auto target = prepared.getInputTarget();
    const auto cfg = config();
    MapManager::Registration reference;
    reference.setResolution(cfg.resolution);
    reference.setMaxCorrespondenceDistance(cfg.max_correspondence_distance);
    reference.setCorrespondenceRandomness(cfg.correspondence_randomness);
    reference.setTransformationEpsilon(cfg.transformation_epsilon);
    reference.setMaximumIterations(cfg.max_iteration);
    reference.setNumThreads(cfg.omp_num_thread);
    reference.setInputTarget(target);

    const auto & source = target;
    float initial_translation = 0.0f;
    for (float offset : {0.0f, -0.02f}) {
      auto points = std::make_shared<PointCloud>(*source);
      for (auto & point : *points) {
        point.x += offset;
      }
      PointCloud aligned;
      reference.setInputSource(points);
      reference.align(aligned);
      prepared.setInputSource(points);
      prepared.align(aligned);
      ASSERT_TRUE(reference.hasConverged());
      EXPECT_TRUE(prepared.hasConverged());
      EXPECT_TRUE(prepared.getFinalTransformation().isApprox(
        reference.getFinalTransformation(), 1e-5f));
      const float translation = prepared.getFinalTransformation()(0, 3);
      if (offset == 0.0f) {
        initial_translation = translation;
      } else {
        EXPECT_NEAR(translation - initial_translation, -offset, 0.01f);
      }
    }
  }

  static std::unique_ptr<PointCloud> registration_points(float x_offset = 0.0f)
  {
    auto cloud = std::make_unique<PointCloud>();
    for (int x = 0; x < 5; ++x) {
      for (int y = 0; y < 5; ++y) {
        for (int z = 0; z <= x % 3; ++z) {
          cloud->push_back(PointType(
            2.f + 0.34f * x + x_offset, 0.33f * y + 0.04f * x, 0.43f * z + 0.03f * y, 1.f));
        }
      }
    }
    return cloud;
  }

  static void feed_scan(
    AinLio & lio, std::int64_t stamp, double imu_time, float x_offset = 0.0f)
  {
    auto cloud = registration_points(x_offset);
    std::vector<double> offsets(cloud->size(), 0.0);
    offsets.back() = 0.05;
    lio.insert_points({stamp, std::move(offsets), std::move(cloud)});
    for (int i = 9; i >= 0; --i) {
      lio.insert_imu({imu_time - i * 0.01, Eigen::Vector3d(0.0, 0.0, 9.80665),
        Eigen::Vector3d::Zero()});
    }
  }
};

TEST(PointTime, SupportedFieldsPreserveRowOrderAndScale)
{
  for (const auto * name : {"t", "time_stamp"}) {
    const auto cloud = timed_cloud(name, PointField::UINT32, 5u, 100005u);
    const auto offsets = AinLioNode::read_time_offsets(cloud);
    ASSERT_EQ(offsets.size(), 2u);
    EXPECT_DOUBLE_EQ(offsets.front(), 0.0);
    EXPECT_DOUBLE_EQ(offsets.back(), 100000.0 * 1e-9f);
  }
  const auto float_cloud = timed_cloud("time", PointField::FLOAT32, 1.0f, 1.125f);
  EXPECT_EQ(AinLioNode::read_time_offsets(float_cloud),
    (std::vector<double>{0.0, 0.125}));
  const auto double_cloud = timed_cloud("timestamp", PointField::FLOAT64, 1e9, 1e9 + 0.125);
  EXPECT_EQ(AinLioNode::read_time_offsets(double_cloud),
    (std::vector<double>{0.0, 0.125}));
  auto absolute_ns = timed_cloud("timestamp", PointField::FLOAT64, 1.5e18, 1.5e18 + 5e7);
  const auto expected = (1.5e18 + 5e7) * 1e-9f - 1.5e18 * 1e-9f;
  EXPECT_EQ(AinLioNode::read_time_offsets(absolute_ns),
    (std::vector<double>{0.0, expected}));
  absolute_ns.fields.push_back(field("time", 12, PointField::FLOAT32));
  EXPECT_DOUBLE_EQ(AinLioNode::read_time_offsets(absolute_ns).back(), expected);
  absolute_ns.fields.resize(3);
  EXPECT_TRUE(AinLioNode::read_time_offsets(absolute_ns).empty());
}

TEST(PointTime, RejectsEmptyWrongTypeTruncatedAndNonFiniteData)
{
  auto cloud = timed_cloud("time", PointField::UINT32, 0u, 1u);
  EXPECT_THROW(AinLioNode::read_time_offsets(cloud), std::invalid_argument);
  cloud = timed_cloud("time", PointField::FLOAT32, 0.0f, std::numeric_limits<float>::infinity());
  EXPECT_THROW(AinLioNode::read_time_offsets(cloud), std::invalid_argument);
  cloud = timed_cloud("time", PointField::FLOAT32, 0.0f, 1.0f);
  cloud.fields.back().offset = 18;
  EXPECT_THROW(AinLioNode::read_time_offsets(cloud), std::invalid_argument);
  cloud.fields.back().offset = 12;
  cloud.data.pop_back();
  EXPECT_THROW(AinLioNode::read_time_offsets(cloud), std::invalid_argument);
  cloud.width = 0;
  EXPECT_THROW(AinLioNode::read_time_offsets(cloud), std::invalid_argument);
}

TEST(PointTime, RejectsMalformedPointLayoutBeforePclConversion)
{
  const auto valid = timed_cloud("t", PointField::UINT32, 0u, 1u);
  auto cloud = valid;
  cloud.fields[0].datatype = PointField::UINT32;
  EXPECT_THROW(AinLioNode::read_time_offsets(cloud), std::invalid_argument);
  cloud = valid;
  cloud.fields[0].count = 2;
  EXPECT_THROW(AinLioNode::read_time_offsets(cloud), std::invalid_argument);
  cloud = valid;
  cloud.fields[0].offset = 18;
  EXPECT_THROW(AinLioNode::read_time_offsets(cloud), std::invalid_argument);
  cloud = valid;
  cloud.fields.erase(cloud.fields.begin());
  EXPECT_THROW(AinLioNode::read_time_offsets(cloud), std::invalid_argument);
  cloud = valid;
  cloud.fields.push_back(field("intensity", 18, PointField::FLOAT32));
  EXPECT_THROW(AinLioNode::read_time_offsets(cloud), std::invalid_argument);
  cloud.fields.back().datatype = PointField::UINT16;
  EXPECT_EQ(AinLioNode::read_time_offsets(cloud).size(), 2u);
  cloud = valid;
  cloud.is_bigendian = !cloud.is_bigendian;
  EXPECT_THROW(AinLioNode::read_time_offsets(cloud), std::invalid_argument);
  cloud = valid;
  cloud.row_step = 19;
  cloud.data.resize(cloud.height * cloud.row_step);
  EXPECT_THROW(AinLioNode::read_time_offsets(cloud), std::invalid_argument);
}

TEST_F(AinLioTest, RejectsMalformedScansBeforeNotifyingTheConsumer)
{
  int notifications = 0;
  AinLio lio(config(), true, false, {}, [&notifications] {++notifications;});
  EXPECT_THROW(lio.insert_points({0, {}, nullptr}), std::invalid_argument);
  EXPECT_THROW(lio.insert_points({0, {}, std::make_unique<PointCloud>()}), std::invalid_argument);
  EXPECT_THROW(lio.insert_points({0, {0.0}, points()}), std::invalid_argument);
  EXPECT_THROW(lio.insert_points({0, {0.0, 0.01, 0.02}, points()}), std::invalid_argument);
  EXPECT_THROW(lio.insert_points({0, {0.0, std::numeric_limits<double>::quiet_NaN()}, points()}),
    std::invalid_argument);
  EXPECT_EQ(notifications, 0);
  lio.insert_points({0, {}, points()});
  EXPECT_EQ(notifications, 1);
}

TEST(InputBuffer, WaitsForTailAndKeepsOverlappingHistory)
{
  lio::InputBuffer inputs;
  constexpr std::int64_t stamp_ns = 1583836591182590977;
  const double start = lio::seconds(stamp_ns);
  inputs.push(sensor_type::Lidar{stamp_ns, {0.04, 0.0}, points()});
  inputs.push(sensor_type::Lidar{stamp_ns + 30000000, {0.0, 0.02}, points()});
  const auto push_imu = [&](double offset) {
    inputs.push(sensor_type::Imu{start + offset, Eigen::Vector3d::Constant(offset),
      Eigen::Vector3d::Zero()});
  };
  for (double offset : {-0.005, 0.005, 0.015, 0.025, 0.035}) {
    push_imu(offset);
  }
  EXPECT_FALSE(inputs.next_scan());
  push_imu(0.045);
  const auto first = inputs.next_scan();
  ASSERT_TRUE(first);
  EXPECT_EQ(first->points.stamp_ns, stamp_ns);
  EXPECT_DOUBLE_EQ(first->imu.back().stamp, start + 0.04);
  EXPECT_NEAR(first->imu.back().linear_acceleration.x(), 0.04, 1e-6);

  EXPECT_FALSE(inputs.next_scan(start));
  push_imu(0.055);
  const auto second = inputs.next_scan(start);
  ASSERT_TRUE(second);
  EXPECT_DOUBLE_EQ(second->imu.front().stamp, start);
  EXPECT_DOUBLE_EQ(second->imu.back().stamp, lio::seconds(stamp_ns + 30000000) + 0.02);
  EXPECT_FALSE(second->imu_gap);
}

TEST(InputBuffer, DropsScanSpanningGapAndMarksNextCompleteScanForRecovery)
{
  lio::InputBuffer inputs;
  inputs.push(sensor_type::Lidar{10000000, {0.0, 0.09}, points()});
  inputs.push(sensor_type::Lidar{100000000, {0.0, 0.02}, points()});
  for (const double stamp : {0.0, 0.01, 0.095, 0.105, 0.115, 0.125}) {
    inputs.push(sensor_type::Imu{stamp, Eigen::Vector3d::Zero(), Eigen::Vector3d::Zero()});
  }
  const auto scan = inputs.next_scan(0.0);
  ASSERT_TRUE(scan);
  EXPECT_EQ(scan->points.stamp_ns, 100000000);
  EXPECT_TRUE(scan->imu_gap);
  EXPECT_DOUBLE_EQ(scan->imu.front().stamp, 0.1);
}

TEST(InputBuffer, IntegratesOnlyWheelSamplesCoveringTheScanInterval)
{
  lio::InputBuffer inputs;
  for (int i = 0; i <= 31; ++i) {
    inputs.push(sensor_type::Imu{i * 0.01, Eigen::Vector3d::Zero(), Eigen::Vector3d::Zero()});
  }
  inputs.push(sensor_type::WheelVelocity{0.0, {1.0, -0.2}, {0.2, 0.3}});
  inputs.push(sensor_type::WheelVelocity{0.02, {2.0, 0.3}, {0.1, 0.3}});
  inputs.push(sensor_type::WheelVelocity{0.06, {3.0, 0.0}, {0.1, 0.3}});
  inputs.push(sensor_type::WheelVelocity{0.03, {9.0, 0.0}, {0.1, 0.3}});
  inputs.push(sensor_type::WheelVelocity{0.065, {9.0, 0.0}, {0.1, 0.0}});
  for (const auto t : {50000000, 60000000, 80000000, 300000000}) {
    inputs.push(sensor_type::Lidar{t, {}, points()});
  }
  auto scan = inputs.next_scan(0.0);
  ASSERT_TRUE(scan && scan->wheel_travel);
  EXPECT_TRUE(scan->wheel_travel->body.isApprox(Eigen::Vector2d(0.08, 0.005), 1e-12));
  EXPECT_TRUE(scan->wheel_travel->sigma.isApprox(Eigen::Vector2d(0.007, 0.015), 1e-12));
  scan = inputs.next_scan(0.05);
  ASSERT_TRUE(scan && scan->wheel_travel);
  EXPECT_NEAR(scan->wheel_travel->body.x(), 0.02, 1e-12);
  scan = inputs.next_scan(0.06);
  ASSERT_TRUE(scan && scan->wheel_travel);
  EXPECT_NEAR(scan->wheel_travel->body.x(), 0.06, 1e-12);
  inputs.push(sensor_type::WheelVelocity{0.11, {3.0, 0.0}, {0.1, 0.3}});
  scan = inputs.next_scan(0.08);
  ASSERT_TRUE(scan);
  EXPECT_FALSE(scan->wheel_travel);
}

TEST(Deskew, UsesImuTranslationAndRotationAtUnorderedPointTimes)
{
  auto cloud = points();
  cloud->push_back(PointType(4.f, 0.f, 0.f, 1.f));
  sensor_type::Lidar scan{0, {0.0, 0.2, 0.1}, std::move(cloud)};
  const std::array trajectory{
    lio::PoseAtTime{0.0, Sophus::SE3d()},
    lio::PoseAtTime{0.2, Sophus::SE3d(
      Eigen::Quaterniond(Eigen::AngleAxisd(std::numbers::pi / 2.0, Eigen::Vector3d::UnitZ())),
      Eigen::Vector3d::UnitX())}};
  lio::deskew(scan, trajectory.front().pose, trajectory);
  EXPECT_FLOAT_EQ((*scan.raw_points)[0].x, 2.0f);
  EXPECT_NEAR((*scan.raw_points)[1].x, 1.0f, 1e-6);
  EXPECT_NEAR((*scan.raw_points)[1].y, 3.0f, 1e-6);
  EXPECT_NEAR((*scan.raw_points)[2].x, 0.5 + std::sqrt(8.0), 1e-6);
}

TEST(Deskew, PreservesPointOrderAcrossRepeatedTimesAndBlockBoundaries)
{
  auto cloud = std::make_unique<PointCloud>();
  std::vector<double> offsets(2051, 0.25);
  offsets[0] = -0.25;
  offsets[1] = -0.25;
  offsets[1024] = 0.0;
  offsets[1025] = 0.0;
  offsets.back() = -0.25;
  for (std::size_t i = 0; i < offsets.size(); ++i) {
    cloud->emplace_back(static_cast<float>(i), 1.f, 0.f, static_cast<float>(i));
  }
  sensor_type::Lidar scan{1000000000, std::move(offsets), std::move(cloud)};
  const std::array trajectory{
    lio::PoseAtTime{0.5, Sophus::SE3d(Eigen::Quaterniond::Identity(), -Eigen::Vector3d::UnitX())},
    lio::PoseAtTime{1.5, Sophus::SE3d(Eigen::Quaterniond::Identity(), Eigen::Vector3d::UnitX())}};
  lio::deskew(scan, Sophus::SE3d(), trajectory);
  for (std::size_t i = 0; i < scan.time_offsets.size(); ++i) {
    const auto & point = (*scan.raw_points)[i];
    EXPECT_EQ(point.x, static_cast<float>(i + 2.0 * scan.time_offsets[i]));
    EXPECT_EQ(point.intensity, static_cast<float>(i));
  }
}

TEST(Deskew, AnchorsInitialVelocityAtTheScanStampForEarlierAndLaterPoints)
{
  constexpr double gravity = 9.80665;
  const Eigen::Vector3d acceleration(2.0, 0.0, gravity);
  const Eigen::Vector3d stationary = Eigen::Vector3d::Zero();
  const std::array imu{
    sensor_type::Imu{0.0, acceleration, stationary},
    sensor_type::Imu{0.1, acceleration, stationary},
    sensor_type::Imu{0.2, acceleration, stationary}};
  sensor_type::Lidar scan{100000000, {-0.1, 0.1}, points()};
  lio::deskew_initial(scan, imu, gravity, Eigen::Matrix4d::Identity(), {},
    Eigen::Vector3d::UnitX());
  EXPECT_NEAR((*scan.raw_points)[0].x, 1.91, 1e-6);
  EXPECT_NEAR((*scan.raw_points)[1].x, 3.11, 1e-6);
}

TEST(Deskew, UsesTheHeaderAttitudeForTranslatingPointsDuringATurn)
{
  constexpr double gravity = 9.80665;
  const Eigen::Vector3d force(0.0, 0.0, gravity);
  const Eigen::Vector3d gyro = Eigen::Vector3d::UnitZ();
  const std::array imu{
    sensor_type::Imu{0.0, force, gyro}, sensor_type::Imu{0.1, force, gyro}};
  sensor_type::Lidar scan{100000000, {-0.1, 0.0}, points()};
  Eigen::Matrix4d pose = Eigen::Matrix4d::Identity();
  pose.topLeftCorner<3, 3>() = Eigen::AngleAxisd(0.5, gyro).toRotationMatrix();
  lio::deskew_initial(scan, imu, gravity, pose, {}, Eigen::Vector3d::UnitX(), true);
  EXPECT_NEAR((*scan.raw_points)[0].x, 2.0 * std::cos(0.1) - 0.1 * std::cos(0.5), 1e-6);
  EXPECT_NEAR((*scan.raw_points)[0].y, -2.0 * std::sin(0.1) + 0.1 * std::sin(0.5), 1e-6);
  EXPECT_FLOAT_EQ((*scan.raw_points)[1].x, 3.0f);
}

TEST_F(AinLioTest, ProcessesWithLastMapWhileWorkerBuildsAndPreservesStamp)
{
  BuildGate gate;
  std::mutex mutex;
  std::condition_variable notification;
  std::size_t wakeups = 0;
  AinLio lio(config(), true, false, [&gate] {gate.block();}, [&] {
    {
      std::scoped_lock lock(mutex);
      ++wakeups;
    }
    notification.notify_one();
  });
  ReleaseGate release{gate};
  lio.set_scan_voxel_size(0.25);
  lio.set_crop_area(Eigen::Vector4f(-1, -1, -1, 1), Eigen::Vector4f(1, 1, 1, 1));

  feed_scan(lio, 100000000001, 100.06);
  EXPECT_FALSE(lio.process());
  feed_scan(lio, 100100000001, 100.16);
  EXPECT_FALSE(lio.process());
  ASSERT_TRUE(gate.wait_until_entered(1));
  feed_scan(lio, 100200000001, 100.26, -0.02f);
  EXPECT_FALSE(lio.process());
  {
    std::unique_lock lock(mutex);
    const auto before_completion = wakeups;
    gate.release_through(1);
    ASSERT_TRUE(notification.wait_for(lock, 2s, [&] {return wakeups > before_completion;}));
  }

  auto result = lio.process();
  ASSERT_TRUE(result);
  EXPECT_FALSE(result->imu_only);
  EXPECT_EQ(result->stamp_ns, 100200000001);
  EXPECT_NEAR(result->pose(0, 3), 0.02, 0.012);
  const auto initial_target = result->map_stamp_ns;
  EXPECT_EQ(initial_target, 100100000001);
  ASSERT_TRUE(result->covariance);
  EXPECT_TRUE(result->covariance->allFinite());
  EXPECT_TRUE(result->covariance->isApprox(result->covariance->transpose()));
  EXPECT_GE(Eigen::SelfAdjointEigenSolver<Matrix6d>(*result->covariance).eigenvalues().minCoeff(),
    0.0);

  ASSERT_TRUE(gate.wait_until_entered(2));
  feed_scan(lio, 100300000001, 100.36);
  result = lio.process();
  ASSERT_TRUE(result);
  EXPECT_EQ(result->stamp_ns, 100300000001);
  EXPECT_EQ(result->map_stamp_ns, initial_target);

  gate.release_through(2);
  ASSERT_TRUE(gate.wait_until_entered(3));
  feed_scan(lio, 100400000001, 100.46);
  result = lio.process();
  ASSERT_TRUE(result);
  EXPECT_EQ(result->stamp_ns, 100400000001);
  EXPECT_EQ(result->map_stamp_ns, 100200000001);

  lio.set_crop_area(Eigen::Vector4f(-100, -100, -100, 1), Eigen::Vector4f(100, 100, 100, 1));
  feed_scan(lio, 100500000001, 100.56);
  result = lio.process();
  ASSERT_TRUE(result);
  EXPECT_TRUE(result->imu_only);
  ASSERT_TRUE(result->covariance);
  EXPECT_GT(result->covariance->trace(), 6e-6);

  feed_scan(lio, 100800000001, 100.86);
  EXPECT_FALSE(lio.process());

  lio.set_crop_area(Eigen::Vector4f(-1, -1, -1, 1), Eigen::Vector4f(1, 1, 1, 1));
  feed_scan(lio, 100900000001, 100.96, -0.02f);
  result = lio.process();
  ASSERT_TRUE(result);
  EXPECT_EQ(result->stamp_ns, 100900000001);
  EXPECT_FALSE(result->imu_only);
  ASSERT_TRUE(result->covariance);
  EXPECT_NEAR((*result->covariance)(0, 0), 0.01, 1e-6);

  lio.set_crop_area(Eigen::Vector4f(-100, -100, -100, 1), Eigen::Vector4f(100, 100, 100, 1));
  for (int i = 1; i <= 11; ++i) {
    feed_scan(lio, 100900000001 + 100000000LL * i, 100.96 + 0.1 * i);
    const auto predicted = lio.process();
    EXPECT_EQ(predicted.has_value(), i <= 10);
    if (predicted) {
      EXPECT_TRUE(predicted->imu_only);
    }
  }
}

TEST_F(AinLioTest, RejectsConvergedCorrectionThatDisagreesWithImu)
{
  BuildGate gate;
  std::mutex mutex;
  std::condition_variable notification;
  std::size_t wakeups = 0;
  auto cfg = config();
  cfg.max_pose_correction_translation = 0.005;
  AinLio lio(cfg, true, false, [&gate] {gate.block();}, [&] {
    {
      std::scoped_lock lock(mutex);
      ++wakeups;
    }
    notification.notify_one();
  });
  ReleaseGate release{gate};
  lio.set_scan_voxel_size(0.25);
  lio.set_crop_area(Eigen::Vector4f(-1, -1, -1, 1), Eigen::Vector4f(1, 1, 1, 1));

  feed_scan(lio, 100000000001, 100.06);
  EXPECT_FALSE(lio.process());
  feed_scan(lio, 100100000001, 100.16);
  EXPECT_FALSE(lio.process());
  ASSERT_TRUE(gate.wait_until_entered(1));
  feed_scan(lio, 100200000001, 100.26, -0.02f);
  gate.release_through(1);

  std::optional<AinLio::Result> result;
  const auto deadline = MapManager::Clock::now() + 2s;
  while (!result && MapManager::Clock::now() < deadline) {
    result = lio.process();
    if (!result) {
      std::this_thread::sleep_for(1ms);
    }
  }
  ASSERT_TRUE(result);
  EXPECT_EQ(result->stamp_ns, 100200000001);
  EXPECT_TRUE(result->imu_only);
  EXPECT_TRUE(result->pose.isApprox(Eigen::Matrix4d::Identity(), 1e-6));
  ASSERT_TRUE(result->covariance);
  EXPECT_TRUE(result->covariance->allFinite());

  for (int i = 3; i <= 12; ++i) {
    feed_scan(lio, 100000000001 + 100000000LL * i, 100.06 + 0.1 * i, -0.02f);
    const auto rejected = lio.process();
    EXPECT_EQ(rejected.has_value(), i <= 11);
    if (rejected) {
      EXPECT_TRUE(rejected->imu_only);
    }
  }
  EXPECT_FALSE(gate.wait_until_entered(2, 100ms));

  feed_scan(lio, 101300000001, 101.36);
  result = lio.process();
  ASSERT_TRUE(result);
  EXPECT_FALSE(result->imu_only);
  EXPECT_EQ(result->map_stamp_ns, 100100000001);
  ASSERT_TRUE(gate.wait_until_entered(2));

  feed_scan(lio, 101600000001, 101.66, -0.02f);
  result = lio.process();
  ASSERT_TRUE(result);
  EXPECT_FALSE(result->imu_only);
  EXPECT_EQ(result->map_stamp_ns, 100100000001);
  ASSERT_TRUE(result->covariance);
  EXPECT_NEAR((*result->covariance)(0, 0), 0.01, 1e-6);

  {
    std::unique_lock lock(mutex);
    const auto before_completion = wakeups;
    gate.release_through(2);
    ASSERT_TRUE(notification.wait_for(lock, 2s, [&] {return wakeups > before_completion;}));
  }
  feed_scan(lio, 101700000001, 101.76);
  result = lio.process();
  ASSERT_TRUE(result);
  EXPECT_EQ(result->map_stamp_ns, 101300000001);
}

TEST_F(AinLioTest, RejectsInvalidPoseCorrectionLimits)
{
  for (const double value : {0.0, -1.0, std::numeric_limits<double>::quiet_NaN()}) {
    auto cfg = config();
    cfg.max_pose_correction_translation = value;
    EXPECT_THROW(AinLio(cfg, true), std::invalid_argument);
  }
  for (const double value : {0.0, -1.0, std::numbers::pi + 0.1,
    std::numeric_limits<double>::quiet_NaN()})
  {
    auto cfg = config();
    cfg.max_pose_correction_rotation = value;
    EXPECT_THROW(AinLio(cfg, true), std::invalid_argument);
  }
}

TEST_F(AinLioTest, WorkerPreparedTargetMatchesReference)
{
  const auto cfg = config();
  MapManager map(
    cfg.voxel_map_resolution, cfg.max_submap_size, 0.5, 0.1, false, {},
    [cfg](const auto & target) {return lio::prepare_registration(cfg, target);});
  map.add_map_points(registration_points(), Eigen::Matrix4d::Identity(), 1, true);
  const auto completed = wait_for_map(map);
  ASSERT_TRUE(completed);
  ASSERT_TRUE(completed->registration);
  EXPECT_EQ(completed->registration->getInputTarget(), completed->points);
  expect_matches_reference(*completed->registration);
  Eigen::Matrix4d pose = Eigen::Matrix4d::Identity();
  pose(0, 3) = 3.0;
  map.add_map_points(registration_points(), pose, 2);
  const auto composite = wait_for_map(map);
  ASSERT_TRUE(composite);
  ASSERT_EQ(composite->stamp_ns, 2);
  ASSERT_EQ(composite->keyframe_count, 2u);
  ASSERT_TRUE(composite->registration);
  expect_matches_reference(*composite->registration);
}

TEST(MapManagerTest, KeepsOnlyLatestPendingRequestAndBoundsKeyframes)
{
  BuildGate gate;
  MapManager map(0.25, 2, 0.5, 0.1, false, [&gate] {gate.block();});
  ReleaseGate release{gate};
  const PointCloudConstPtr scan(points());
  auto pose = Eigen::Matrix4d(Eigen::Matrix4d::Identity());
  map.add_map_points(scan, pose, 1, true);
  ASSERT_TRUE(gate.wait_until_entered(1));
  EXPECT_FALSE(map.take_local_map());
  pose(0, 3) = 10.0;
  map.add_map_points(scan, pose, 2, false, true);
  pose(0, 3) = 20.0;
  map.add_map_points(scan, pose, 3);
  pose(0, 3) = 25.0;
  map.add_map_points(scan, pose, 4, false, true);
  gate.release_through(std::numeric_limits<std::size_t>::max());

  auto latest = wait_for_map(map);
  ASSERT_TRUE(latest);
  if (latest->stamp_ns == 1) {
    latest = wait_for_map(map);
    ASSERT_TRUE(latest);
  }
  EXPECT_EQ(latest->stamp_ns, 3);
  EXPECT_EQ(latest->keyframe_count, 2u);
  EXPECT_EQ(latest->points->size(), 4u);

  pose(0, 3) = 0.0;
  map.add_map_points(scan, pose, 5);
  EXPECT_FALSE(wait_for_map(map));

  pose(0, 3) = 30.0;
  map.add_map_points(scan, pose, 6);
  latest = wait_for_map(map);
  ASSERT_TRUE(latest);
  EXPECT_EQ(latest->stamp_ns, 6);
  EXPECT_EQ(latest->keyframe_count, 2u);

  pose(0, 3) = 0.0;
  map.add_map_points(scan, pose, 7);
  latest = wait_for_map(map);
  ASSERT_TRUE(latest);
  EXPECT_EQ(latest->stamp_ns, 7);
  EXPECT_EQ(latest->keyframe_count, 2u);

  EXPECT_THROW(MapManager(0.25, 0, 0.5, 0.1), std::invalid_argument);
}

TEST(MapManagerTest, ReusesNearbyKeyframesFromBoundedHistory)
{
  const PointCloudConstPtr scan(points());
  const std::array positions{0.0, 10.0, 20.0, 1.0, 30.0, 10.2};
  for (const bool incremental : {false, true}) {
    SCOPED_TRACE(incremental);
    MapManager map(0.25, 2, 0.5, 0.1, false, {}, {}, {}, false, 3, incremental);
    for (std::size_t i = 0; i < positions.size(); ++i) {
      Eigen::Matrix4d pose = Eigen::Matrix4d::Identity();
      pose(0, 3) = positions[i];
      const auto stamp = static_cast<std::int64_t>(i + 1);
      map.add_map_points(scan, pose, stamp, i == 0);
      const auto completed = wait_for_map(map);
      ASSERT_TRUE(completed);
      EXPECT_EQ(completed->stamp_ns, stamp);
      EXPECT_EQ(completed->keyframe_count, std::min<std::size_t>(i + 1, 2));
      if (i == 3 || i == 5) {
        const auto & cloud = *completed->points;
        EXPECT_EQ(cloud.size(), i == 3 ? 3u : 4u);
        const auto closest = std::ranges::min_element(cloud, {}, &PointType::x);
        ASSERT_NE(closest, cloud.end());
        EXPECT_FLOAT_EQ(closest->x, i == 3 ? 2.f : 3.f);
      }
    }
  }
  EXPECT_THROW(MapManager(0.25, 2, 0.5, 0.1, false, {}, {}, {}, false, 1), std::invalid_argument);
}

TEST(MapManagerTest, RefreshesHistoryMapWhenMovingPastLastKeyframe)
{
  MapManager map(0.25, 2, 0.5, 0.1, false, {}, {}, {}, false, 4);
  const PointCloudConstPtr scan(points());
  const std::array positions{0.0, 10.0, 20.0, 1.0, 20.1};
  for (std::size_t i = 0; i < positions.size(); ++i) {
    Eigen::Matrix4d pose = Eigen::Matrix4d::Identity();
    pose(0, 3) = positions[i];
    const auto stamp = static_cast<std::int64_t>(i + 1);
    map.add_map_points(scan, pose, stamp, i == 0);
    const auto completed = wait_for_map(map);
    ASSERT_TRUE(completed);
    EXPECT_EQ(completed->stamp_ns, stamp);
    if (i == 4) {
      EXPECT_TRUE(std::ranges::all_of(*completed->points,
        [](const auto & point) {return point.x >= 22.f;}));
    }
  }
}

TEST(MapManagerTest, RotationUsesCentroidsUntilTranslationStartsHistoryInAcquisitionOrder)
{
  MapManager map(1.0, 3, 1.0, 0.1, false, {}, {}, {}, true, 5, true, 64);
  const std::array positions{0.0, 0.1, 0.2, 1.5};
  for (std::size_t i = 0; i < positions.size(); ++i) {
    Eigen::Matrix4d pose = Eigen::Matrix4d::Identity();
    pose.topLeftCorner<3, 3>() =
      Eigen::AngleAxisd(0.3 * i, Eigen::Vector3d::UnitZ()).toRotationMatrix();
    pose(0, 3) = positions[i];
    const Eigen::Vector3f point = (pose.inverse() *
      Eigen::Vector4d(0.2 + i * 0.1, 0.5, 0.5, 1.0)).head<3>().cast<float>();
    auto scan = std::make_shared<PointCloud>();
    scan->emplace_back(point.x(), point.y(), point.z(), static_cast<float>(i));
    map.add_map_points(scan, pose, i + 1, i == 0);
    const auto completed = wait_for_map(map);
    ASSERT_TRUE(completed);
    ASSERT_EQ(completed->points->size(), 1u);
    EXPECT_EQ(completed->uses_history, i == 3);
    EXPECT_NEAR(completed->points->front().x, i == 3 ? 0.2 : 0.2 + 0.05 * i, 1e-6);
  }
}

TEST(MapManagerTest, MatchedTranslationStartsHistoryAndFailedBuildsPreserveIt)
{
  std::binary_semaphore finished(0);
  MapManager map(0.25, 2, 1.0, 0.1, false, {}, {}, [&] {finished.release();}, true, 0, true, 64);
  auto scan = std::make_shared<PointCloud>();
  scan->emplace_back(0.1f, 0.5f, 0.5f, 0.f);
  Eigen::Matrix4d pose = Eigen::Matrix4d::Identity();
  map.add_map_points(scan, pose, 1, true);
  ASSERT_TRUE(finished.try_acquire_for(2s));
  const auto initial = map.take_local_map();
  ASSERT_TRUE(initial);
  EXPECT_FALSE(initial->uses_history);
  pose(0, 3) = 0.3;
  map.add_map_points(scan, pose, 2, false, true);
  ASSERT_TRUE(finished.try_acquire_for(2s));
  const auto translated = map.take_local_map();
  ASSERT_TRUE(translated);
  EXPECT_TRUE(translated->uses_history);
  pose(0, 3) = 2.0;
  map.add_map_points(std::make_shared<const PointCloud>(), pose, 3);
  ASSERT_TRUE(finished.try_acquire_for(2s));
  EXPECT_FALSE(map.take_local_map());
  pose(0, 3) = 0.3;
  pose.topLeftCorner<3, 3>() =
    Eigen::AngleAxisd(0.2, Eigen::Vector3d::UnitZ()).toRotationMatrix();
  map.add_map_points(scan, pose, 4);
  ASSERT_TRUE(finished.try_acquire_for(2s));
  const auto rotated = map.take_local_map();
  ASSERT_TRUE(rotated);
  EXPECT_TRUE(rotated->uses_history);
}

TEST(LioConfigTest, PositionalInitializationPreservesTheImuFields)
{
  constexpr AinLio::LioConfig config{
    1., 1.e-4, 20, 0.25, 10, 4, 1., 0.15, 0.25, 20, 0, true, 9.80665, 1.};
  EXPECT_DOUBLE_EQ(config.gravity, 9.80665);
  EXPECT_DOUBLE_EQ(config.imu_calibration_time, 1.);
  EXPECT_EQ(config.voxel_history_capacity, 0);
  EXPECT_FALSE(config.compensate_imu_rotation);
}

TEST(MapManagerTest, FailedBuildKeepsCommittedSamplesAndDiscardsProvisionalOnes)
{
  const auto check = [](int window, int capacity) {
      std::binary_semaphore finished(0);
      const auto prepare = [attempt = 0](const PointCloudConstPtr &) mutable {
          if (++attempt == 3) {
            throw std::runtime_error("target preparation failed");
          }
          return std::unique_ptr<MapManager::Registration>{};
        };
      MapManager map(1.0, window, 0.0, 0.0, false, {}, prepare, [&] {finished.release();},
        true, 0, true, capacity);
      const auto observe = [&](double offset, int stamp) {
          auto scan = std::make_shared<PointCloud>();
          scan->emplace_back(0.1f, 0.f, 0.f, static_cast<float>(stamp));
          Eigen::Matrix4d pose = Eigen::Matrix4d::Identity();
          pose(0, 3) = offset;
          map.add_map_points(scan, pose, stamp, stamp == 1);
          if (!finished.try_acquire_for(2s)) {
            ADD_FAILURE() << "map notification missing";
          }
          return map.take_local_map();
        };
      ASSERT_TRUE(observe(0.0, 1));
      ASSERT_TRUE(observe(1.0, 2));
      EXPECT_FALSE(observe(2.0, 3));
      const auto revisit = observe(0.3, 4);
      ASSERT_TRUE(revisit);
      ASSERT_EQ(revisit->points->size(), static_cast<std::size_t>(window));
      EXPECT_FLOAT_EQ(revisit->points->front().x, 0.1f);
      EXPECT_FLOAT_EQ(revisit->points->front().intensity, 1.f);
      const auto retry = observe(2.3, 5);
      ASSERT_TRUE(retry);
      EXPECT_FLOAT_EQ(retry->points->back().x, 2.4f);
      EXPECT_FLOAT_EQ(retry->points->back().intensity, 5.f);
    };
  check(1, 2);
  check(2, 1);
  check(1, 64);
}

TEST(MapManagerTest, TranslationDoesNotReviveEvictedPointsOutsideTheActiveWindow)
{
  MapManager map(1.0, 1, 1.0, 0.1, false, {}, {}, {}, true, 2, true, 1);
  Eigen::Matrix4d pose = Eigen::Matrix4d::Identity();
  const auto observe = [&](float x, int stamp) {
      auto scan = std::make_shared<PointCloud>();
      scan->emplace_back(x, 0.f, 0.f, 0.f);
      map.add_map_points(scan, pose, stamp, stamp == 1);
      return wait_for_map(map);
    };
  ASSERT_TRUE(observe(0.1f, 1));
  pose.topLeftCorner<3, 3>() = Eigen::AngleAxisd(0.2, Eigen::Vector3d::UnitX()).toRotationMatrix();
  ASSERT_TRUE(observe(1.1f, 2));
  pose(0, 3) = 2.0;
  const auto moved = observe(-1.6f, 3);
  ASSERT_TRUE(moved);
  ASSERT_EQ(moved->points->size(), 1u);
  EXPECT_FLOAT_EQ(moved->points->front().x, 0.4f);
}

TEST(MapManagerTest, VoxelHistoryReusesTheFirstPointOnlyWhenTheVoxelIsVisible)
{
  MapManager map(1.0, 2, 0.0, 0.0, false, {}, {}, {}, true, 0, true, 64);
  const std::array offsets{0.0, 0.3, 3.0, 4.0, 0.5};
  for (std::size_t i = 0; i < offsets.size(); ++i) {
    auto scan = std::make_shared<PointCloud>();
    scan->emplace_back(0.1f, 0.5f, 0.5f, static_cast<float>(i));
    Eigen::Matrix4d pose = Eigen::Matrix4d::Identity();
    pose(0, 3) = offsets[i];
    map.add_map_points(scan, pose, i + 1, i == 0);
    const auto completed = wait_for_map(map);
    ASSERT_TRUE(completed);
    ASSERT_TRUE(completed->index);
    const auto & points = *completed->index->getInputCloud();
    ASSERT_EQ(points.size(), i < 2 ? 1u : 2u);
    EXPECT_FLOAT_EQ(points.front().x, i == 3 ? 3.1f : 0.1f);
    EXPECT_FLOAT_EQ(points.front().intensity, i == 3 ? 2.f : 0.f);
  }
}

TEST(MapManagerTest, VoxelHistoryEvictsTheOldestSampleAtCapacity)
{
  MapManager map(1.0, 1, 0.0, 0.0, false, {}, {}, {}, false, 0, true, 2);
  const auto scan = std::make_shared<PointCloud>();
  scan->emplace_back(0.1f, 0.5f, 0.5f, 0.f);
  const std::array offsets{0.0, 1.0, 2.0, 1.2, 0.3};
  const std::array expected{0.1f, 1.1f, 2.1f, 1.1f, 0.4f};
  for (std::size_t i = 0; i < offsets.size(); ++i) {
    Eigen::Matrix4d pose = Eigen::Matrix4d::Identity();
    pose(0, 3) = offsets[i];
    map.add_map_points(scan, pose, i + 1, i == 0);
    const auto completed = wait_for_map(map);
    ASSERT_TRUE(completed);
    ASSERT_EQ(completed->points->size(), 1u);
    EXPECT_FLOAT_EQ(completed->points->front().x, expected[i]);
  }
}

TEST(MapManagerTest, GrowingHistoryPreservesSamplesAndEvictsInInsertionOrder)
{
  for (const int capacity : {5, 64}) {
    MapManager map(1.0, 1, 0.0, 0.0, false, {}, {}, {}, false, 0, true, capacity);
    auto scan = std::make_shared<PointCloud>();
    scan->emplace_back(0.125f, 0.25f, 0.5f, 7.f);
    const auto observe = [&](int cell, float offset, int stamp) {
      Eigen::Matrix4d pose = Eigen::Matrix4d::Identity();
      pose(0, 3) = cell + offset;
      map.add_map_points(scan, pose, stamp, stamp == 1);
      return wait_for_map(map);
    };
    for (int cell = 0; cell <= capacity; ++cell) {
      ASSERT_TRUE(observe(cell, 0.f, cell + 1));
    }
    scan = std::make_shared<PointCloud>();
    scan->emplace_back(0.125f, 0.25f, 0.5f, 9.f);
    for (int cell = 1; cell < capacity; ++cell) {
      const auto result = observe(cell, 0.25f, capacity + 1 + cell);
      ASSERT_TRUE(result);
      ASSERT_EQ(result->points->size(), 1u);
      EXPECT_FLOAT_EQ(result->points->front().x, cell + 0.125f);
      EXPECT_FLOAT_EQ(result->points->front().intensity, 7.f);
    }
    const auto evicted = observe(0, 0.25f, 2 * capacity + 1);
    ASSERT_TRUE(evicted);
    ASSERT_EQ(evicted->points->size(), 1u);
    EXPECT_FLOAT_EQ(evicted->points->front().x, 0.375f);
    EXPECT_FLOAT_EQ(evicted->points->front().intensity, 9.f);
  }
}

TEST(MapManagerTest, ActiveSamplesSurviveHistoryEvictionAndKeepTheirIntensity)
{
  MapManager map(1.0, 2, 0.0, 0.0, false, {}, {}, {}, true, 0, true, 9);
  auto scan = std::make_shared<PointCloud>();
  for (int i = 0; i < 12; ++i) {
    scan->emplace_back(i + 0.1f, 0.5f, 0.5f, i + 1.f);
  }
  Eigen::Matrix4d pose = Eigen::Matrix4d::Identity();
  map.add_map_points(scan, pose, 1, true);
  ASSERT_TRUE(wait_for_map(map));

  auto next = std::make_shared<PointCloud>();
  next->emplace_back(0.1f, 0.5f, 0.5f, 30.f);
  for (int i = 2; i <= 3; ++i) {
    pose(0, 3) = i * 0.1;
    map.add_map_points(next, pose, i);
    const auto completed = wait_for_map(map);
    ASSERT_TRUE(completed);
    ASSERT_EQ(completed->points->size(), i == 2 ? 12u : 1u);
    EXPECT_FLOAT_EQ(completed->points->front().x, 0.1f);
    EXPECT_FLOAT_EQ(completed->points->front().intensity, 1.f);
  }
}

TEST(MapManagerTest, VoxelHistoryRejectsNegativeCapacityAndRebuiltMaps)
{
  EXPECT_THROW(
    MapManager(1.0, 2, 0.0, 0.0, false, {}, {}, {}, false, 0, true, -1),
    std::invalid_argument);
  EXPECT_THROW(
    MapManager(1.0, 2, 0.0, 0.0, false, {}, {}, {}, false, 0, false, 1),
    std::invalid_argument);
}

TEST(MapManagerTest, IncrementalMapMatchesRebuiltCentroids)
{
  MapManager map(1.0, 2, 0.0, 0.0, false, {}, {}, {}, true, 4, true);
  MapManager rebuilt(1.0, 2, 0.0, 0.0, false, {}, {}, {}, true, 4);
  const auto scan = std::make_shared<PointCloud>();
  scan->emplace_back(-0.05f, 0.5f, 0.5f, 1.f);
  scan->emplace_back(0.2f, 0.5f, 0.5f, 2.f);
  scan->emplace_back(0.6f, 0.5f, 0.5f, 4.f);
  scan->emplace_back(1.1f, 0.5f, 1.5f, 8.f);
  const std::array offsets{0.0, 0.1, 10.0, 20.0, 0.2};
  PointCloudConstPtr original;
  for (std::size_t i = 0; i < offsets.size(); ++i) {
    Eigen::Matrix4d pose = Eigen::Matrix4d::Identity();
    pose(0, 3) = offsets[i];
    rebuilt.add_map_points(scan, pose, static_cast<std::int64_t>(i + 1), i == 0);
    map.add_map_points(scan, pose, static_cast<std::int64_t>(i + 1), i == 0);
    const auto expected = wait_for_map(rebuilt);
    const auto completed = wait_for_map(map);
    ASSERT_TRUE(expected);
    ASSERT_TRUE(completed);
    ASSERT_TRUE(completed->index);
    EXPECT_EQ(completed->index->getInputCloud(), completed->points);
    ASSERT_EQ(completed->points->size(), expected->points->size());
    for (std::size_t j = 0; j < expected->points->size(); ++j) {
      const auto & actual = completed->points->at(j);
      const auto & reference = expected->points->at(j);
      EXPECT_TRUE(actual.getVector3fMap().isApprox(reference.getVector3fMap(), 1e-6f));
      EXPECT_FLOAT_EQ(actual.intensity, reference.intensity);
    }
    lio::PointToPlaneIndex::Search search(*completed->index);
    const auto & query = expected->points->back();
    ASSERT_EQ(search.nearest_five(query), std::min<std::size_t>(5, expected->points->size()));
    EXPECT_NEAR(search.distances.front(), 0.f, 1e-10f);
    if (i == 0) {
      original = completed->points;
    }
  }
  EXPECT_EQ(original->size(), 3u);
  EXPECT_FLOAT_EQ(original->front().x, -0.05f);
}

TEST(MapManagerTest, RebuiltMapMarksNonFinitePointsWhenTheGridExceedsTheIndexRange)
{
  auto scan = std::make_shared<PointCloud>();
  scan->emplace_back(0.f, 0.f, 0.f, 1.f);
  scan->emplace_back(65536.f, 65536.f, 1.f, 2.f);
  scan->emplace_back(std::numeric_limits<float>::quiet_NaN(), 0.f, 0.f, 3.f);
  scan->is_dense = false;
  MapManager map(1., 2, 0.5, 0.1, false);
  map.add_map_points(scan, Eigen::Matrix4d::Identity(), 1, true);
  const auto result = wait_for_map(map);
  ASSERT_TRUE(result);
  ASSERT_EQ(result->points->size(), scan->size());
  EXPECT_FALSE(result->points->is_dense);
  EXPECT_TRUE(std::isnan(result->points->back().x));
}

TEST(MapManagerTest, IncrementalMapExpiresNonFiniteIntensitiesAcrossWideVoxels)
{
  const auto finite = std::make_shared<PointCloud>();
  finite->emplace_back(0.2f, 0.5f, 0.5f, 2.f);
  finite->emplace_back(2.2f, 0.5f, 0.5f, 3.f);
  finite->emplace_back(4.2f, 0.5f, 0.5f, 4.f);
  finite->emplace_back(0.2f, 0.5f, 65536.5f, 5.f);
  finite->emplace_back(0.2f, 65535.5f, 65536.5f, 6.f);
  finite->emplace_back(65536.2f, 0.5f, 0.5f, 7.f);
  const float nan = std::numeric_limits<float>::quiet_NaN();
  const float infinity = std::numeric_limits<float>::infinity();
  const auto non_finite = std::make_shared<PointCloud>(*finite);
  non_finite->at(0).intensity = nan;
  non_finite->at(1).intensity = infinity;
  non_finite->at(2).intensity = -infinity;
  non_finite->emplace_back(nan, 0.f, 0.f, 1.f);
  non_finite->is_dense = false;

  for (const int capacity : {1, 2}) {
    SCOPED_TRACE(capacity);
    MapManager map(1.0, capacity, 0.0, 0.0, false, {}, {}, {}, false, 0, true);
    for (int stamp = 1; stamp <= 3; ++stamp) {
      auto pose = Eigen::Matrix4d(Eigen::Matrix4d::Identity());
      pose(0, 3) = 0.1 * (stamp - 1);
      map.add_map_points(stamp == 1 ? non_finite : finite, pose, stamp, stamp == 1);
      const auto updated = wait_for_map(map);
      ASSERT_TRUE(updated);
      ASSERT_EQ(updated->points->size(), finite->size());
      if (stamp <= capacity) {
        EXPECT_TRUE(std::isnan(updated->points->at(0).intensity));
        EXPECT_EQ(updated->points->at(1).intensity, infinity);
        EXPECT_EQ(updated->points->at(2).intensity, -infinity);
      } else {
        for (std::size_t i = 0; i < 3; ++i) {
          EXPECT_FLOAT_EQ(updated->points->at(i).intensity, finite->at(i).intensity);
        }
      }
      const auto mean_offset = pose(0, 3) - 0.05 * (std::min(stamp, capacity) - 1);
      EXPECT_FLOAT_EQ(updated->points->at(3).x, 65536.2f + static_cast<float>(mean_offset));
      EXPECT_FLOAT_EQ(updated->points->at(3).intensity, 7.f);
      EXPECT_FLOAT_EQ(updated->points->at(4).z, 65536.5f);
      EXPECT_FLOAT_EQ(updated->points->at(4).intensity, 5.f);
      EXPECT_FLOAT_EQ(updated->points->at(5).y, 65535.5f);
      EXPECT_FLOAT_EQ(updated->points->at(5).intensity, 6.f);
    }
  }
}

TEST_F(AinLioTest, RetriesInitialMapWithSameExternalPose)
{
  std::size_t builds = 0;
  AinLio lio(config(), false, false, [&builds] {
    if (++builds == 1) {
      throw std::runtime_error("synthetic map failure");
    }
  });
  lio.set_scan_voxel_size(0.25);
  lio.set_crop_area(Eigen::Vector4f(-1, -1, -1, 1), Eigen::Vector4f(1, 1, 1, 1));
  Eigen::Matrix4d prior = Eigen::Matrix4d::Identity();
  prior(0, 3) = 10.0;
  lio.insert_initial_pose({99.0, prior});
  feed_scan(lio, 100000000001, 100.06);
  EXPECT_FALSE(lio.process());
  feed_scan(lio, 100100000001, 100.16);
  EXPECT_FALSE(lio.process());
  feed_scan(lio, 100200000001, 100.26);
  feed_scan(lio, 100300000001, 100.36);

  std::optional<AinLio::Result> result;
  const auto deadline = MapManager::Clock::now() + 2s;
  while (!result && MapManager::Clock::now() < deadline) {
    result = lio.process();
    if (!result) {
      std::this_thread::sleep_for(1ms);
    }
  }
  ASSERT_TRUE(result);
  EXPECT_EQ(result->stamp_ns, 100300000001);
  EXPECT_NEAR(result->pose(0, 3), 10.0, 0.1);
}

TEST_F(AinLioTest, InitializesAfterContinuousStationarity)
{
  const std::array<Eigen::Vector3d, 3> moving_angular_velocities{{
    {0.0, 0.0, 0.4}, {0.0, 0.0, 0.0}, {0.0, 0.0, 0.0}}};
  for (std::size_t motion = 0; motion < moving_angular_velocities.size(); ++motion) {
    SCOPED_TRACE(motion);
    auto cfg = config();
    cfg.imu_calibration_time = 0.09;
    BuildGate gate;
    AinLio lio(cfg, true, false, [&gate] {gate.block();});
    ReleaseGate release{gate};
    lio.set_scan_voxel_size(0.25);
    lio.set_crop_area(Eigen::Vector4f(-1, -1, -1, 1), Eigen::Vector4f(1, 1, 1, 1));
    const auto stamp = [](int sample) {return 100000000000 + 10000000LL * sample;};
    const auto stationary = [&](int first, int last) {
        for (int i = first; i <= last; ++i) {
          lio.insert_imu({lio::seconds(stamp(i)), {0.0, 0.0, cfg.gravity}, {0.0, 0.0, 0.01}});
        }
      };
    const auto scan = [&](int sample) {
        lio.insert_points({stamp(sample), {}, registration_points()});
        EXPECT_FALSE(lio.process());
      };
    for (int i = 0; i <= 11; ++i) {
      Eigen::Vector3d acceleration(0.0, 0.0, cfg.gravity);
      if (motion == 1) {
        acceleration.z() += 1.0;
      } else if (motion == 2) {
        acceleration.x() = i % 2 == 0 ? 0.6 : -0.6;
      }
      lio.insert_imu({lio::seconds(stamp(i)), acceleration, moving_angular_velocities[motion]});
    }
    scan(11);
    EXPECT_FALSE(gate.wait_until_entered(1, 20ms));
    stationary(12, 15);
    scan(15);
    stationary(21, 27);
    scan(27);
    EXPECT_FALSE(gate.wait_until_entered(1, 20ms));
    stationary(28, 32);
    scan(32);
    ASSERT_TRUE(gate.wait_until_entered(1));
    stationary(33, 42);
    lio.insert_points({stamp(42), {}, registration_points()});
    gate.release_through(1);
    std::optional<AinLio::Result> result;
    const auto deadline = MapManager::Clock::now() + 2s;
    while (!result && MapManager::Clock::now() < deadline) {
      result = lio.process();
      std::this_thread::sleep_for(1ms);
    }
    ASSERT_TRUE(result);
    EXPECT_EQ(result->stamp_ns, stamp(42));
    EXPECT_EQ(result->map_stamp_ns, stamp(32));
    EXPECT_TRUE(result->pose.isApprox(Eigen::Matrix4d::Identity(), 1e-5));
  }
}

TEST(MapManagerTest, FailedBuildKeepsPreviousKeyframe)
{
  for (const bool incremental : {false, true}) {
    SCOPED_TRACE(incremental);
    int preparations = 0;
    std::binary_semaphore finished(0);
    MapManager map(
      0.25, 2, 0.5, 0.1, false, {}, [&preparations](const PointCloudConstPtr & target) {
        if (++preparations == 2) {
          throw std::runtime_error("synthetic registration preparation failure");
        }
        auto registration = std::make_unique<MapManager::Registration>();
        registration->setInputTarget(target);
        return registration;
      }, [&finished] {finished.release();}, false, 0, incremental);
    const PointCloudConstPtr scan(points());
    auto pose = Eigen::Matrix4d(Eigen::Matrix4d::Identity());
    map.add_map_points(scan, pose, 1, true);
    ASSERT_TRUE(finished.try_acquire_for(2s));
    ASSERT_TRUE(map.take_local_map());
    map.add_map_points(scan, pose, 2);
    ASSERT_TRUE(finished.try_acquire_for(2s));
    EXPECT_FALSE(map.update_pending());
    EXPECT_FALSE(map.take_local_map());
    pose(0, 3) = 10.0;
    map.add_map_points(std::make_shared<const PointCloud>(), pose, 3);
    ASSERT_TRUE(finished.try_acquire_for(2s));
    EXPECT_FALSE(map.update_pending());
    EXPECT_FALSE(map.take_local_map());
    pose(0, 3) = 20.0;
    map.add_map_points(scan, pose, 4);
    ASSERT_TRUE(finished.try_acquire_for(2s));
    EXPECT_FALSE(map.update_pending());
    EXPECT_FALSE(map.take_local_map());
    pose(0, 3) = 30.0;
    map.add_map_points(scan, pose, 5);
    ASSERT_TRUE(finished.try_acquire_for(2s));
    const auto latest = map.take_local_map();
    ASSERT_TRUE(latest);
    EXPECT_EQ(latest->stamp_ns, 5);
    ASSERT_TRUE(latest->registration);
    EXPECT_EQ(latest->registration->getInputTarget(), latest->points);
    ASSERT_EQ(latest->keyframe_count, 2u);
    ASSERT_EQ(latest->points->size(), 4u);
    std::vector<float> positions;
    for (const auto & point : *latest->points) {
      positions.push_back(point.x);
    }
    std::ranges::sort(positions);
    EXPECT_EQ(positions, (std::vector{2.f, 3.f, 32.f, 33.f}));
  }
}

TEST(FixedLagEstimator, LookaheadDeskewsButDoesNotAdvanceStateOrCovariance)
{
  constexpr double gravity = 9.80665;
  lio::FixedLagEstimator estimator(gravity);
  estimator.initialize(0.0, Eigen::Matrix4d::Identity(), gtsam::imuBias::ConstantBias());
  const Eigen::Vector3d acceleration(2.0, 0.0, gravity);
  const Eigen::Vector3d stationary = Eigen::Vector3d::Zero();
  const std::vector<sensor_type::Imu> imu{
    {0.0, acceleration, stationary},
    {0.1, acceleration, stationary},
    {0.2, acceleration, stationary},
    {0.3, acceleration, stationary},
  };

  sensor_type::Lidar scan{200000000, {0.0, 0.1}, points()};
  const auto predicted = estimator.prepare_scan(scan, imu);
  EXPECT_NEAR(predicted(0, 3), 0.04, 1e-12);
  EXPECT_NEAR((*scan.raw_points)[1].x, 3.05, 1e-6);

  const auto corrected = estimator.update(0.2, std::nullopt);
  EXPECT_TRUE(corrected.isApprox(predicted));
  EXPECT_GT(estimator.covariance()(0, 0), 1e-6);

  sensor_type::Lidar next{300000000, {}, points()};
  const auto second_prediction = estimator.prepare_scan(next, std::span(imu).subspan(2));
  EXPECT_NEAR(second_prediction(0, 3), 0.09, 1e-9);
  auto observation = second_prediction;
  observation(0, 3) += 0.01;
  const auto with_lidar = estimator.update(0.3, observation);
  EXPECT_NEAR(with_lidar(0, 3), observation(0, 3), 0.002);
  EXPECT_LT(estimator.covariance()(0, 0), 1e-6);
}

TEST(FixedLagEstimator, CanRestartWithNonzeroVelocity)
{
  constexpr double gravity = 9.80665;
  lio::FixedLagEstimator estimator(gravity);
  const Eigen::Vector3d velocity(2.0, 0.0, 0.0);
  estimator.initialize(0.0, Eigen::Matrix4d::Identity(), gtsam::imuBias::ConstantBias(), 0.1, 1.0,
    velocity);
  const Eigen::Vector3d acceleration(0.0, 0.0, gravity);
  const Eigen::Vector3d zero = Eigen::Vector3d::Zero();
  const std::array imu{
    sensor_type::Imu{0.0, acceleration, zero},
    sensor_type::Imu{0.1, acceleration, zero}};
  sensor_type::Lidar scan{100000000, {}, points()};
  EXPECT_NEAR(estimator.prepare_scan(scan, imu)(0, 3), 0.2, 1e-12);
}

TEST(FixedLagEstimator, AStationaryImuTiltingAboutItsOriginDoesNotTranslate)
{
  constexpr double gravity = 9.80665;
  const gtsam::Vector3 up(0., 0., gravity);
  const gtsam::Vector3 rate(1., 0., 0.);
  const gtsam::imuBias::ConstantBias bias({.02, -.03, .04}, {.01, .02, -.01});
  lio::FixedLagEstimator estimator(gravity, AinLio::SmootherType::FixedLag, 5.0, true);
  estimator.initialize(0., Eigen::Matrix4d::Identity(), bias);
  const auto turn = gtsam::Rot3::Expmap(.01 * rate);
  const std::array imu{
    sensor_type::Imu{0., up + bias.accelerometer(), rate + bias.gyroscope()},
    sensor_type::Imu{.01, turn.unrotate(up) + bias.accelerometer(), rate + bias.gyroscope()}};
  sensor_type::Lidar scan{10000000, {}, points()};
  const auto predicted = estimator.prepare_scan(scan, imu);
  EXPECT_LT(predicted.topRightCorner(3, 1).norm(), 1e-12);
}

namespace
{

PointCloud::Ptr plane_cloud(std::initializer_list<int> normals)
{
  auto cloud = std::make_shared<PointCloud>();
  for (const int axis : normals) {
    for (int i = -6; i <= 6; ++i) {
      for (int j = -6; j <= 6; ++j) {
        Eigen::Vector3f point = Eigen::Vector3f::Constant(3.0f);
        point((axis + 1) % 3) = 0.16f * i;
        point((axis + 2) % 3) = 0.16f * j;
        cloud->emplace_back(point.x(), point.y(), point.z(), 1.0f);
      }
    }
  }
  return cloud;
}

lio::PointToPlaneObservation match_planes(
  const PointCloud & source, const PointCloudConstPtr & map, const gtsam::Pose3 & prediction)
{
  pcl::KdTreeFLANN<PointType> index;
  index.setInputCloud(map);
  const AinLio::LioConfig defaults{};
  return lio::match_point_to_plane(source, index, prediction,
    defaults.point_to_plane_min_information, defaults.point_to_plane_min_information_ratio, 2);
}

using SmootherType = AinLio::SmootherType;
constexpr std::array tight_smoothers{SmootherType::GtsamFixedLag, SmootherType::FixedLag};
constexpr double gravity = 9.80665;

std::array<sensor_type::Imu, 4> imu_samples(double start, double dt)
{
  return {{{start, {0.2, 0.1, gravity}, {0.02, -0.01, 0.03}},
    {start + dt / 2, {0.2, 0.3, gravity}, {0.02, -0.01, 0.03}},
    {start + dt, {0.2, 0.3, gravity}, {0.02, -0.01, 0.03}},
    {start + 2 * dt, {0.8, 0.3, gravity}, {0.02, -0.01, 0.03}}}};
}

}  // namespace

TEST(PointToPlane, PreservesPclNeighborOrderAndResidualsAcrossThreads)
{
  const auto map = plane_cloud({0, 1, 2});
  pcl::KdTreeFLANN<PointType> reference;
  reference.setInputCloud(map);
  lio::PointToPlaneIndex index(map);
  lio::PointToPlaneIndex::Search search(index);
  pcl::Indices ids;
  std::vector<float> distances;
  for (const auto & query : *map) {
    ASSERT_EQ(reference.nearestKSearch(query, 5, ids, distances), 5);
    ASSERT_EQ(search.nearest_five(query), 5u);
    for (std::size_t i = 0; i < ids.size(); ++i) {
      EXPECT_EQ(search.indices[i], static_cast<std::size_t>(ids[i]));
      EXPECT_EQ(search.distances[i], distances[i]);
    }
  }

  for (bool balance : {false, true}) {
    const auto expected = lio::match_point_to_plane(*map, reference, {}, 1., 0.03, 1, balance);
    const auto actual = lio::match_point_to_plane(*map, index, {}, 1., 0.03, 4, balance);
    ASSERT_FALSE(expected.residuals.empty());
    ASSERT_EQ(actual.residuals.size(), expected.residuals.size());
    for (std::size_t i = 0; i < actual.residuals.size(); ++i) {
      const auto & a = actual.residuals[i];
      const auto & b = expected.residuals[i];
      EXPECT_EQ(a.point, b.point);
      EXPECT_EQ(a.center, b.center);
      EXPECT_EQ(a.normal, b.normal);
      EXPECT_EQ(a.weight, b.weight);
    }
    EXPECT_EQ(actual.eigenvalues, expected.eigenvalues);
    EXPECT_EQ(actual.directions, expected.directions);
  }
}

TEST(PointToPlane, ReassociationPreservesOrderedPlanesWhenNeighborsChange)
{
  const auto map = plane_cloud({0, 1, 2});
  const lio::PointToPlaneIndex index(map);
  const auto check = [&](bool balance) {
      lio::PointToPlaneIndex::Scan scan(*map, index);
      for (const auto offset : {0.002, 0.003, 0.08, 0.16, 0.0, 0.32, 0.12, 0.099}) {
        SCOPED_TRACE(offset);
        const gtsam::Pose3 pose(gtsam::Rot3(), gtsam::Point3(offset, 0.3 * offset, -offset));
        const auto expected = lio::match_point_to_plane(*map, index, pose, 1., 0.03, 1, balance);
        const auto actual = scan.match(pose, 1., 0.03, 4, balance);
        ASSERT_EQ(actual.residuals.size(), expected.residuals.size());
        for (std::size_t i = 0; i < actual.residuals.size(); ++i) {
          const auto & a = actual.residuals[i];
          const auto & b = expected.residuals[i];
          EXPECT_EQ(a.point, b.point);
          EXPECT_EQ(a.center, b.center);
          EXPECT_EQ(a.normal, b.normal);
          EXPECT_EQ(a.weight, b.weight);
        }
        EXPECT_EQ(actual.eigenvalues, expected.eigenvalues);
        EXPECT_EQ(actual.directions, expected.directions);
      }
    };
  check(false);
  check(true);
}

TEST(PointToPlane, ReassociationChecksTheLastTreeQueryAtTheFifthNeighborBoundary)
{
  auto map = std::make_shared<PointCloud>();
  for (const float x : {0.04f, 0.08f, 0.12f, 0.16f}) {
    map->emplace_back(x, 0.f, 0.f, 1.f);
  }
  PointCloud source;
  source.resize(20, PointType(0.f, 0.f, 0.f, 1.f));
  for (const auto & extra : {PointType(-0.214f, 0.312f, 0.f, 1.f),
    PointType(0.41f, 0.f, 0.f, 1.f), PointType(-0.42f, 0.f, 0.f, 1.f)})
  {
    map->push_back(extra);
    const lio::PointToPlaneIndex index(map);
    lio::PointToPlaneIndex::Scan scan(source, index);
    for (const auto x : {-0.02, -0.01, 0., 0.02, 0.1, -0.02}) {
      SCOPED_TRACE(x);
      const gtsam::Pose3 pose(gtsam::Rot3(), gtsam::Point3(x, 0., 0.));
      const auto expected = lio::match_point_to_plane(source, index, pose, 1., 0.03, 1);
      const auto actual = scan.match(pose, 1., 0.03, 2, false);
      EXPECT_EQ(actual.residuals.size(), expected.residuals.size());
      EXPECT_EQ(actual.eigenvalues, expected.eigenvalues);
      if (x == -0.02) {
        EXPECT_EQ(actual.residuals.size(), source.size());
      }
      if (x == 0.02 && map->size() >= 6) {
        EXPECT_TRUE(actual.residuals.empty());
      }
    }
  }
}

TEST(PointToPlane, ReassociationUsesTheTreeOrderForAnExactTieAtTheFifthPoint)
{
  auto map = std::make_shared<PointCloud>();
  for (const float x : {0.04f, 0.08f, 0.12f, 0.16f}) {
    map->emplace_back(x, 0.f, 0.f, 1.f);
  }
  map->emplace_back(0.25f, 0.25f, 0.f, 1.f);
  map->emplace_back(0.25f, -0.25f, 0.f, 1.f);
  const lio::PointToPlaneIndex index(map);
  PointCloud source;
  source.resize(20, PointType(0.f, 0.f, 0.f, 1.f));
  lio::PointToPlaneIndex::Scan scan(source, index);
  const gtsam::Pose3 offset(gtsam::Rot3(), gtsam::Point3(0., -0.01, 0.));
  const auto previous = scan.match(offset, 1., 0.03, 1, false);
  const auto expected = lio::match_point_to_plane(source, index, {}, 1., 0.03, 1);
  const auto actual = scan.match({}, 1., 0.03, 2, false);
  ASSERT_EQ(previous.residuals.size(), source.size());
  ASSERT_EQ(expected.residuals.size(), source.size());
  ASSERT_EQ(actual.residuals.size(), source.size());
  EXPECT_NE(previous.residuals.front().center.y(), expected.residuals.front().center.y());
  EXPECT_EQ(actual.residuals.front().center, expected.residuals.front().center);
}

TEST(PointToPlane, ReassociationRequiresFullRankAndStrictlyLowerCost)
{
  lio::PointToPlaneObservation observation{};
  observation.reference = gtsam::Pose3();
  observation.directions = gtsam::Matrix66::Identity();
  for (int axis = 0; axis < 3; ++axis) {
    const gtsam::Vector3 normal = gtsam::Vector3::Unit(axis);
    const gtsam::Point3 point = gtsam::Vector3::Unit((axis + 1) % 3);
    observation.residuals.push_back({point, point, normal, 1.0});
    observation.residuals.push_back({-point, -point, normal, 1.0});
  }
  EXPECT_FALSE(observation.reassociation_pose());
  const gtsam::Vector3 shift(0.01, -0.02, 0.03);
  for (auto & residual : observation.residuals) {
    residual.center += shift;
  }
  const auto pose = observation.reassociation_pose();
  ASSERT_TRUE(pose);
  EXPECT_TRUE(pose->translation().isApprox(shift));
  EXPECT_TRUE(pose->rotation().equals(gtsam::Rot3(), 1e-12));
  observation.directions.conservativeResize(6, 5);
  EXPECT_FALSE(observation.reassociation_pose());
}

TEST(PointToPlane, DetectsObservableDirectionsInPlaneHallwayAndCorner)
{
  const auto plane = plane_cloud({2});
  const auto hallway = plane_cloud({1, 2});
  const auto corner = plane_cloud({0, 1, 2});
  auto plane_observation = match_planes(*plane, plane, {});
  auto hallway_observation = match_planes(*hallway, hallway, {});
  EXPECT_EQ(plane_observation.rank(), 3);
  ASSERT_EQ(hallway_observation.rank(), 5);
  EXPECT_LT(hallway_observation.directions.row(3).norm(), 1e-9);
  EXPECT_EQ(match_planes(*corner, corner, {}).rank(), 6);
  const gtsam::Point3 offset(123.0, -234.0, 345.0);
  auto shifted = std::make_shared<PointCloud>(*hallway);
  for (auto & point : *shifted) {
    point.getVector3fMap() += offset.cast<float>();
  }
  EXPECT_EQ(match_planes(*hallway, shifted, gtsam::Pose3(gtsam::Rot3(), offset)).rank(), 5);
  EXPECT_EQ(match_planes(PointCloud{}, corner, {}).rank(), 0);

  const auto directions = hallway_observation.directions;
  const lio::PointToPlaneFactor factor(X(1), hallway_observation);
  const auto reference = gtsam::Pose3{};
  const gtsam::Vector6 tangent = (gtsam::Vector6() << 0.04, -0.06, 0.02, 1.0, 0.06, -0.02).finished();
  gtsam::Matrix jacobian;
  const auto pose = reference.retract(tangent);
  const auto error = factor.evaluateError(pose, jacobian);
  const Matrix6d nullspace = Matrix6d::Identity() - directions * directions.transpose();
  const auto raw_error = [&](const gtsam::Pose3 & state) {
      const auto projected = reference.retract(directions * (directions.transpose() *
        reference.localCoordinates(state)));
      gtsam::Vector residual(hallway_observation.residuals.size());
      for (Eigen::Index i = 0; i < residual.size(); ++i) {
        const auto & row = hallway_observation.residuals[i];
        residual(i) = row.weight * row.normal.dot(projected.transformFrom(row.point) - row.center);
      }
      return residual;
    };
  EXPECT_LT((error - factor.evaluateError(reference.retract(tangent + nullspace.col(3)))).norm(),
    1e-9);
  gtsam::Matrix numerical(error.size(), 6);
  const auto raw = raw_error(pose);
  gtsam::Matrix raw_jacobian(raw.size(), 6);
  constexpr double epsilon = 1e-6;
  for (int i = 0; i < 6; ++i) {
    const gtsam::Vector6 delta = epsilon * gtsam::Vector6::Unit(i);
    numerical.col(i) =
      (factor.evaluateError(pose.retract(delta)) - factor.evaluateError(pose.retract(-delta))) /
      (2 * epsilon);
    raw_jacobian.col(i) =
      (raw_error(pose.retract(delta)) - raw_error(pose.retract(-delta))) / (2 * epsilon);
  }
  EXPECT_TRUE(jacobian.isApprox(numerical, 1e-7));

  gtsam::Values values;
  values.insert(X(1), pose);
  const gtsam::JacobianFactor compressed(*factor.linearize(values));
  EXPECT_NEAR(factor.error(values), 0.5 * raw.squaredNorm(), 1e-9);
  EXPECT_TRUE((compressed.getA().transpose() * compressed.getA()).isApprox(
    raw_jacobian.transpose() * raw_jacobian, 1e-7));
  EXPECT_TRUE((compressed.getA().transpose() * compressed.getb()).isApprox(
    -raw_jacobian.transpose() * raw, 1e-7));
}

TEST(PointToPlane, RetainsLongitudinalMotionSupportedByAnOffCenterEndWall)
{
  const auto map = plane_cloud({1, 2});
  const gtsam::Pose3 prediction(gtsam::Rot3::Yaw(0.4), {0.05, 0.0, 0.0});
  const gtsam::Pose3 truth(prediction.rotation(), gtsam::Point3::Zero());
  const auto observe = [&] {
      PointCloud scan;
      pcl::transformPointCloud(*map, scan, truth.inverse().matrix());
      return match_planes(scan, map, prediction);
    };
  const gtsam::Vector6 correction = prediction.localCoordinates(truth);
  const auto hallway = observe();
  ASSERT_EQ(hallway.rank(), 5);
  EXPECT_LT((hallway.directions.transpose() * correction).norm(), 1e-8);

  for (int i = -1; i <= 1; ++i) {
    for (int j = -1; j <= 1; ++j) {
      map->emplace_back(4.0f, 1.0f + 0.16f * i, 0.16f * j, 1.0f);
    }
  }
  const auto corner = observe();
  ASSERT_EQ(corner.rank(), 6) << corner.translation_information_ratios.transpose();
  const lio::PointToPlaneFactor factor(X(1), corner);
  gtsam::Matrix jacobian;
  const auto error = factor.evaluateError(prediction, jacobian);
  EXPECT_GT(error.norm(), 1.0);
  EXPECT_LT((error + jacobian * correction).norm(), 1e-4);
}

TEST(PointToPlane, BalancesRepeatedCorrespondencesToSharedMapPoints)
{
  const auto corner = plane_cloud({0, 1, 2});
  pcl::KdTreeFLANN<PointType> index;
  index.setInputCloud(corner);
  PointCloud repeated = *corner;
  repeated += *corner;
  const auto reference = gtsam::Pose3(gtsam::Rot3::RzRyRx(0.01, -0.02, 0.03),
    gtsam::Point3(0.02, -0.01, 0.03));
  const auto first = lio::match_point_to_plane(*corner, index, reference, 1.0, 0.03, 2, true);
  const auto second = lio::match_point_to_plane(repeated, index, reference, 1.0, 0.03, 2, true);
  ASSERT_EQ(first.rank(), 6);
  ASSERT_EQ(second.rank(), first.rank());
  gtsam::Matrix j_first, j_second;
  const auto error_first = lio::PointToPlaneFactor(X(1), first).evaluateError(reference, j_first);
  const auto error_second = lio::PointToPlaneFactor(X(1), second).evaluateError(reference, j_second);
  EXPECT_NEAR(error_first.squaredNorm(), error_second.squaredNorm(), 1e-9);
  EXPECT_TRUE((j_first.transpose() * j_first).isApprox(j_second.transpose() * j_second, 1e-9));
}

TEST(PointToPlane, TracksHeadingOnlyWhenBothParallelWallsAreObserved)
{
  lio::ParallelWallHeading tracker;
  lio::PointToPlaneObservation walls{};
  walls.directions = gtsam::Matrix66::Identity();
  for (const double y : {-1.0, 1.0}) {
    for (int i = -24; i <= 24; ++i) {
      const gtsam::Point3 point(i * 0.25, y, 0.4);
      walls.residuals.push_back({point, point, gtsam::Vector3::UnitY(), 1.0});
    }
  }
  for (int i = 0; i < 6; ++i) {
    tracker.update(0.1 * i, gtsam::Rot3(), walls);
    EXPECT_FALSE(walls.wall_heading);
  }
  tracker.update(0.6, gtsam::Rot3(), walls);
  ASSERT_TRUE(walls.wall_heading);
  EXPECT_NEAR(std::abs(walls.wall_heading->normal_in_map.y()), 1.0, 1e-12);
  auto one_wall = walls;
  one_wall.wall_heading.reset();
  one_wall.residuals.resize(walls.residuals.size() / 2);
  tracker.update(0.7, gtsam::Rot3(), one_wall);
  EXPECT_FALSE(one_wall.wall_heading);
  for (int i = 8; i <= 20; ++i) {
    walls.wall_heading.reset();
    tracker.update(0.1 * i, gtsam::Rot3::Yaw(0.006), walls);
    EXPECT_EQ(walls.wall_heading.has_value(), i <= 12) << i;
  }
  tracker.update(2.8, gtsam::Rot3(), walls);
  EXPECT_FALSE(walls.wall_heading);
}

TEST(PointToPlane, WallHeadingSeparatesMapYawErrorFromLateralMotion)
{
  for (const double shift : {0.0, 0.04}) {
    lio::PointToPlaneObservation observation{};
    observation.directions = gtsam::Matrix66::Identity();
    observation.wall_heading = lio::WallHeadingObservation{
      gtsam::Vector3::UnitX(), gtsam::Vector3::UnitY()};
    for (double y : {-2.0, 2.0}) {
      for (int i = 0; i < 50; ++i) {
        const double x = 1.0 + 0.2 * i;
        const gtsam::Point3 point(x, y, 0.0);
        const gtsam::Point3 center(x, y + shift + 0.01 * x, 0.0);
        observation.residuals.push_back({point, center, gtsam::Vector3::UnitY(), 20.0});
      }
    }
    const lio::PointToPlaneFactor factor(X(1), observation);
    gtsam::Matrix jacobian;
    const auto error = factor.evaluateError(gtsam::Pose3(), jacobian);
    const auto lateral = jacobian.col(4);
    ASSERT_GT(lateral.squaredNorm(), 0.0);
    EXPECT_NEAR(-lateral.dot(error) / lateral.squaredNorm(), shift, 1e-10);
    double sum = 0.0;
    double squared_sum = 0.0;
    for (const auto & residual : observation.residuals) {
      sum += residual.point.x();
      squared_sum += residual.point.x() * residual.point.x();
    }
    const double information = 400.0 * (observation.residuals.size() - sum * sum / squared_sum);
    EXPECT_NEAR(lateral.squaredNorm(), information, 1e-8);
  }
}

TEST(PointToPlane, WallHeadingDoesNotConstrainLateralMotionAtASingleLeverArm)
{
  lio::PointToPlaneObservation observation{};
  observation.directions = gtsam::Matrix66::Identity();
  observation.wall_heading = lio::WallHeadingObservation{
    gtsam::Vector3::UnitX(), gtsam::Vector3::UnitY()};
  for (const double y : {-2.0, 2.0}) {
    const gtsam::Point3 point(4.0, y, 0.0);
    observation.residuals.push_back({point, point, gtsam::Vector3::UnitY(), 1.0});
  }
  const gtsam::Point3 front(8.0, 0.0, 0.0);
  observation.residuals.push_back({front, front, gtsam::Vector3::UnitX(), 1.0});
  const lio::PointToPlaneFactor factor(X(1), observation);
  gtsam::Matrix jacobian;
  factor.evaluateError(gtsam::Pose3(), jacobian);
  EXPECT_NEAR(jacobian.col(4).norm(), 0.0, 1e-12);
  EXPECT_NEAR(jacobian.col(3).norm(), 1.0, 1e-12);
  EXPECT_GT(jacobian.col(2).norm(), 0.0);
}

TEST(PointToPlane, ReplacesMapYawWithWallHeading)
{
  const auto corner = plane_cloud({0, 1, 2});
  auto observation = match_planes(*corner, corner, {});
  ASSERT_EQ(observation.rank(), 6);
  observation.wall_heading = lio::WallHeadingObservation{
    gtsam::Vector3::UnitX(), gtsam::Vector3::UnitY()};
  const lio::PointToPlaneFactor factor(X(1), observation);
  gtsam::Matrix jacobian;
  const auto error = factor.evaluateError(gtsam::Pose3(), jacobian);
  const auto yaw_column = jacobian.col(2);
  EXPECT_NEAR(yaw_column.head(error.size() - 1).norm(), 0.0, 1e-12);
  EXPECT_GT(yaw_column.tail<1>().norm(), 0.0);
  const auto pose = gtsam::Pose3(gtsam::Rot3::RzRyRx(0.1, -0.03, 0.15),
    gtsam::Point3(0.03, -0.01, 0.02));
  factor.evaluateError(pose, jacobian);
  gtsam::Matrix numerical(error.size(), 6);
  constexpr double step = 1e-6;
  for (int i = 0; i < 6; ++i) {
    const gtsam::Vector6 offset = step * gtsam::Vector6::Unit(i);
    numerical.col(i) = (factor.evaluateError(pose.retract(offset)) -
      factor.evaluateError(pose.retract(-offset))) / (2.0 * step);
  }
  EXPECT_TRUE(jacobian.isApprox(numerical, 1e-7));
}

TEST(PointToPlane, WallHeadingPreservesAnUnobservableDirection)
{
  const auto corner = plane_cloud({0, 1, 2});
  const gtsam::Pose3 reference(gtsam::Rot3::RzRyRx(0.05, -0.03, 0.10), gtsam::Point3::Zero());
  auto observation = match_planes(*corner, corner, reference);
  gtsam::Vector6 weak = gtsam::Vector6::Zero();
  weak(2) = 0.4;
  weak(3) = std::sqrt(1.0 - weak(2) * weak(2));
  observation.directions = gtsam::Matrix::Zero(6, 5);
  observation.directions(0, 0) = 1.0;
  observation.directions(1, 1) = 1.0;
  observation.directions(2, 2) = -weak(3);
  observation.directions(3, 2) = weak(2);
  observation.directions(4, 3) = 1.0;
  observation.directions(5, 4) = 1.0;
  observation.wall_heading = lio::WallHeadingObservation{
    reference.rotation().unrotate(gtsam::Vector3::UnitX()), gtsam::Vector3::UnitY()};
  const lio::PointToPlaneFactor factor(X(1), observation);
  gtsam::Matrix jacobian;
  const auto error = factor.evaluateError(reference, jacobian);
  EXPECT_TRUE(error.isApprox(factor.evaluateError(reference.retract(0.1 * weak)), 1e-10));
  EXPECT_LT((jacobian * weak).norm(), 1e-9);
  const auto pose = reference.retract(gtsam::Vector6::Constant(0.05));
  factor.evaluateError(pose, jacobian);
  gtsam::Matrix numerical(error.size(), 6);
  constexpr double step = 1e-6;
  for (int i = 0; i < 6; ++i) {
    const gtsam::Vector6 offset = step * gtsam::Vector6::Unit(i);
    numerical.col(i) = (factor.evaluateError(pose.retract(offset)) -
      factor.evaluateError(pose.retract(-offset))) / (2.0 * step);
  }
  EXPECT_TRUE(jacobian.isApprox(numerical, 1e-7));
}

TEST(PointToPlane, PreservesTranslationWithLongRangeWallReturns)
{
  auto hallway = std::make_shared<PointCloud>();
  for (int i = -55; i <= 55; ++i) {
    for (int j = -5; j <= 5; ++j) {
      const float x = 0.4f * i;
      const float offset = 0.16f * j;
      hallway->emplace_back(x, 3.0f, offset, 1.0f);
      hallway->emplace_back(x, offset, 3.0f, 1.0f);
    }
  }
  auto with_end_wall = std::make_shared<PointCloud>(*hallway);
  for (int i = -3; i <= 3; ++i) {
    for (int j = -3; j <= 3; ++j) {
      with_end_wall->emplace_back(22.0f, 0.16f * i, 0.16f * j, 1.0f);
    }
  }
  const auto match = [](const PointCloudConstPtr & cloud, double relative = 0.001) {
      pcl::KdTreeFLANN<PointType> index;
      index.setInputCloud(cloud);
      return lio::match_point_to_plane(*cloud, index, {}, 1.0, relative, 2);
    };
  auto observation = match(hallway);
  ASSERT_EQ(observation.rank(), 5);
  EXPECT_LT(observation.directions.row(3).norm(), 1e-9);
  observation.restrict_directions({});
  EXPECT_EQ(observation.rank(), 5);
  observation = match(with_end_wall);
  ASSERT_EQ(observation.rank(), 6);
  EXPECT_LT(observation.eigenvalues.minCoeff(), 0.001 * observation.eigenvalues.maxCoeff());
  observation.restrict_directions({});
  EXPECT_EQ(observation.rank(), 6);
  observation = match(with_end_wall, 0.2);
  ASSERT_EQ(observation.rank(), 5) << observation.translation_information_ratios.transpose();
  EXPECT_GT(observation.eigenvalues.minCoeff(), 1.0);
  EXPECT_LT(observation.directions.row(3).norm(), 1e-9);

  auto sparse_end_wall = std::make_shared<PointCloud>(*hallway);
  for (int i = -2; i <= 2; ++i) {
    for (int j = -2; j <= 2; ++j) {
      sparse_end_wall->emplace_back(22.0f, 0.16f * i, 0.16f * j, 1.0f);
    }
  }
  const gtsam::Pose3 rotated(gtsam::Rot3::Yaw(0.7), gtsam::Point3::Zero());
  PointCloud source;
  pcl::transformPointCloud(*sparse_end_wall, source, rotated.inverse().matrix());
  pcl::KdTreeFLANN<PointType> index;
  index.setInputCloud(sparse_end_wall);
  EXPECT_EQ(lio::match_point_to_plane(source, index, rotated, 1.0, 0.001, 2).rank(), 6);
}

TEST(FixedLagEstimator, TightlyCoupledLookaheadChangesOnlyTheDeskewedPoints)
{
  for (const auto type : tight_smoothers) {
    lio::FixedLagEstimator first(gravity, type), second(gravity, type);
    for (auto * estimator : {&first, &second}) {
      estimator->initialize(0.0, Eigen::Matrix4d::Identity(), {});
    }
    const auto imu = imu_samples(0.0, 0.1);
    auto changed = imu;
    changed.back().angular_velocity.z() += 1.0;
    sensor_type::Lidar scan_a{100000000, {0.0, 0.08}, points()};
    sensor_type::Lidar scan_b{100000000, {0.0, 0.08}, points()};
    EXPECT_TRUE(first.prepare_scan(scan_a, imu).isApprox(second.prepare_scan(scan_b, changed)));
    EXPECT_GT(((*scan_a.raw_points)[1].getVector3fMap() -
      (*scan_b.raw_points)[1].getVector3fMap()).norm(), 1e-3);
    EXPECT_TRUE(first.preintegration().equals(second.preintegration(), 1e-13));
    ASSERT_TRUE(first.update_imu_only(0.1));
    ASSERT_TRUE(second.update_imu_only(0.1));
    EXPECT_TRUE(first.state_covariance().isApprox(second.state_covariance(), 1e-12));

    sensor_type::Lidar next{150000000, {}, points()};
    const auto overlapping = imu_samples(0.1, lio::seconds(next.stamp_ns) - 0.1);
    first.prepare_scan(next, overlapping);
    EXPECT_NEAR(first.preintegration().deltaTij(), 0.05, 1e-12);
  }
}

TEST(FixedLagEstimator, RejectsFailedImuUpdateAndRetriesFromLastState)
{
  for (const auto type : tight_smoothers) {
    lio::FixedLagEstimator estimator(gravity, type);
    estimator.initialize(0.0, Eigen::Matrix4d::Identity(), {});
    const auto initial = estimator.state_covariance().eval();
    sensor_type::Lidar invalid{100000000, {}, points()};
    estimator.prepare_scan(invalid, {});
    std::string failure;
    EXPECT_FALSE(estimator.update_imu_only(0.1, &failure));
    EXPECT_FALSE(failure.empty());
    EXPECT_EQ(estimator.window_size(), 1u);
    EXPECT_TRUE(estimator.state().pose().matrix().isApprox(Eigen::Matrix4d::Identity(), 1e-12));
    EXPECT_TRUE(estimator.state().velocity().isZero(1e-12));
    EXPECT_TRUE(estimator.bias().vector().isZero(1e-12));
    EXPECT_TRUE(estimator.state_covariance().isApprox(initial, 1e-12));

    sensor_type::Lidar valid{200000000, {}, points()};
    const auto imu = imu_samples(0.0, 0.2);
    estimator.prepare_scan(valid, imu);
    ASSERT_TRUE(estimator.update_imu_only(0.2));
    EXPECT_EQ(estimator.window_size(), 2u);
    EXPECT_GT(estimator.state_covariance().trace(), initial.trace());
  }
}

TEST(FixedLagEstimator, WheelTravelSeedsBodyPlaneMotionAndConstrainsDriftWithoutFixingHeight)
{
  const gtsam::Pose3 initial(gtsam::Rot3::Rz(std::numbers::pi / 2.0), {0., 0., 1.});
  const Eigen::Vector3d velocity(0.3, 1.0, 0.2);
  for (const auto type : tight_smoothers) {
    lio::FixedLagEstimator unassisted(gravity, type, 0.5), assisted(gravity, type, 0.5);
    for (auto * estimator : {&unassisted, &assisted}) {
      estimator->initialize(0.0, initial.matrix(), {}, 0.01, 0.1, velocity);
    }
    for (int i = 1; i <= 30; ++i) {
      const auto stamp_ns = 100000000LL * i;
      const double stamp = lio::seconds(stamp_ns);
      const double start = lio::seconds(stamp_ns - 100000000LL);
      const std::array<sensor_type::Imu, 2> imu{{
        {start, {0.5, 0.3, gravity}, Eigen::Vector3d::Zero()},
        {stamp, {0.5, 0.3, gravity}, Eigen::Vector3d::Zero()}
      }};
      sensor_type::Lidar scan_a{stamp_ns, {}, points()};
      sensor_type::Lidar scan_b{stamp_ns, {}, points()};
      const lio::WheelTravel travel{{0.1, -0.03}, {0.005, 0.005}};
      unassisted.prepare_scan(scan_a, imu);
      const auto previous = assisted.state().pose();
      const gtsam::Pose3 prediction(assisted.prepare_scan(scan_b, imu, travel));
      EXPECT_NEAR(assisted.preintegration().deltaTij(), stamp - start, 1e-12);
      const auto seeded = gtsam::Pose3::Logmap(previous.between(prediction));
      EXPECT_NEAR((seeded.segment<2>(3) - travel.body).norm(), 0.0, 1e-9);
      ASSERT_TRUE(unassisted.update_imu_only(stamp));
      std::string failure;
      ASSERT_TRUE(assisted.update_imu_only(stamp, &failure, travel))
        << static_cast<int>(type) << ' ' << i << ' ' << failure;
    }
    EXPECT_GT(unassisted.velocity().y() - assisted.velocity().y(), 0.5);
    EXPECT_NEAR(assisted.state().bodyVelocity().x(), 1.0, 0.2);
    EXPECT_NEAR(assisted.velocity().x(), 0.3, 0.10);
    EXPECT_NEAR(assisted.state().pose().z(), 1.6, 0.10);
  }
}

TEST(FixedLagEstimator, CustomAndReferenceAgreeBeforeAndAfterMarginalizing)
{
  lio::FixedLagEstimator reference(gravity, SmootherType::GtsamFixedLag, 0.25);
  lio::FixedLagEstimator custom(gravity, SmootherType::FixedLag, 0.25);
  for (auto * estimator : {&reference, &custom}) {
    estimator->initialize(0.0, Eigen::Matrix4d::Identity(), {}, 0.03, 0.03);
  }
  const auto corner = plane_cloud({0, 1, 2});
  const auto hallway = plane_cloud({1, 2});
  const gtsam::Pose3 base_from_lidar(gtsam::Rot3::RzRyRx(0.07, -0.03, 0.1), {0.1, 0.07, 0.02});
  for (int i = 1; i < 10; ++i) {
    const double stamp = 0.1 * i;
    const auto imu = imu_samples(stamp - 0.1, 0.1);
    const auto raw = i % 2 == 0 ? hallway : corner;
    auto map = std::make_shared<PointCloud>();
    pcl::transformPointCloud(*raw, *map, base_from_lidar.matrix());
    auto source = std::make_unique<PointCloud>(*raw);
    for (auto & point : *source) {
      const gtsam::Point3 measured = point.getVector3fMap().cast<double>();
      point.getVector3fMap() = base_from_lidar.transformFrom(measured).cast<float>();
      point.z += 0.01f;
    }
    sensor_type::Lidar scan_a{100000000LL * i, {}, std::make_unique<PointCloud>(*source)};
    sensor_type::Lidar scan_b{100000000LL * i, {}, std::move(source)};
    const auto prediction = reference.prepare_scan(scan_a, imu);
    const auto custom_prediction = custom.prepare_scan(scan_b, imu);
    ASSERT_TRUE(prediction.isApprox(custom_prediction, 1e-4)) << i;
    auto observation = match_planes(*scan_a.raw_points, map, gtsam::Pose3(prediction));
    auto same_observation = observation;
    ASSERT_GE(observation.rank(), 5);
    const auto result_a = reference.update(stamp, prediction, observation, 1.0, 1.0, false);
    const auto result_b = custom.update(stamp, custom_prediction, same_observation, 1.0, 1.0, false);
    ASSERT_TRUE(result_a) << i;
    ASSERT_TRUE(result_b) << i;
    EXPECT_LT(reference.state().pose().localCoordinates(custom.state().pose()).norm(), 1e-4);
    EXPECT_LT((reference.velocity() - custom.velocity()).norm(), 1e-4);
    EXPECT_LT((reference.bias().vector() - custom.bias().vector()).norm(), 1e-4);
    const lio::StateCovariance covariance = custom.state_covariance();
    EXPECT_TRUE(covariance.allFinite());
    EXPECT_TRUE(covariance.isApprox(covariance.transpose(), 1e-12));
    EXPECT_GE(Eigen::SelfAdjointEigenSolver<gtsam::Matrix>(covariance).eigenvalues().minCoeff(), 0.0);
    EXPECT_LT((covariance - reference.state_covariance()).norm() /
      reference.state_covariance().norm(), 1e-3) << i;
    EXPECT_EQ(custom.window_size(), reference.window_size());
    EXPECT_EQ(custom.window_size(), std::min(3u, static_cast<unsigned>(i + 1)));
  }
}

TEST(FixedLagSmoother, PreservesBoundaryMarginalOfTheSameLinearSystem)
{
  namespace symbol = gtsam::symbol_shorthand;
  const lio::StateKeyArray first_keys{X(0), symbol::V(0), symbol::B(0)};
  const lio::StateKeyArray last_keys{X(1), symbol::V(1), symbol::B(1)};
  gtsam::Values first, last;
  first.insert(first_keys[0], gtsam::Pose3{});
  first.insert(first_keys[1], gtsam::Vector3(0, 0, 0));
  first.insert(first_keys[2], gtsam::imuBias::ConstantBias{});
  last.insert(last_keys[0], gtsam::Pose3{});
  last.insert(last_keys[1], gtsam::Vector3(0, 0, 0));
  last.insert(last_keys[2], gtsam::imuBias::ConstantBias{});
  auto initial = first;
  initial.insert(last);
  lio::StateCovariance root = lio::StateCovariance::Identity();
  root.diagonal().setLinSpaced(1.0, 2.0);
  root(3, 6) = 0.2;
  root(4, 10) = 0.1;
  const lio::StateCovariance prior_covariance = root * root.transpose();
  gtsam::NonlinearFactorGraph priors, incoming;
  priors.push_back(lio::state_prior(first_keys, first, prior_covariance));
  const lio::StateVector rhs = (lio::StateVector() <<
    0, 0, 0, 0.01, -0.03, 0, 0.02, 0, 0.01, 0, 0, 0, 0, 0, 0).finished();
  const lio::StateCovariance identity = lio::StateCovariance::Identity();
  const std::vector<std::pair<gtsam::Key, gtsam::Matrix>> blocks{
    {first_keys[0], -identity.leftCols<6>()}, {first_keys[1], -identity.middleCols<3>(6)},
    {first_keys[2], -identity.rightCols<6>()}, {last_keys[0], identity.leftCols<6>()},
    {last_keys[1], identity.middleCols<3>(6)}, {last_keys[2], identity.rightCols<6>()}};
  incoming.emplace_shared<gtsam::LinearContainerFactor>(
    gtsam::JacobianFactor(blocks, rhs), initial);
  auto params = lio::fixed_lag_parameters();
  params.absoluteErrorTol = 1e-12;
  params.relativeErrorTol = 1e-12;
  for (const double lag : {0.05, 0.25}) {
    lio::FixedLagSmoother smoother(lag, params);
    ASSERT_TRUE(smoother.update(0.0, first_keys, first, priors, {}));
    ASSERT_TRUE(smoother.update(0.1, last_keys, last, {}, incoming));
    const auto & solved = smoother.calculateEstimate();
    lio::StateVector actual;
    actual << gtsam::Pose3{}.localCoordinates(solved.at<gtsam::Pose3>(last_keys[0])),
      solved.at<gtsam::Vector3>(last_keys[1]),
      solved.at<gtsam::imuBias::ConstantBias>(last_keys[2]).vector();
    EXPECT_LT((actual - rhs).norm() / rhs.norm(), 1e-6);
    const lio::StateCovariance expected = prior_covariance + identity;
    EXPECT_LT((smoother.covariance() - expected).norm() / expected.norm(), 1e-6);
    EXPECT_EQ(smoother.size(), lag < 0.1 ? 1u : 2u);
  }
}

TEST_F(AinLioTest, DirectionalUpdatesAndGapRecoveryUseTheCompletedMap)
{
  const auto corner = plane_cloud({0, 1, 2});
  const auto hallway = plane_cloud({1, 2});
  for (const auto type : tight_smoothers) {
    auto cfg = config();
    cfg.smoother_type = type;
    cfg.voxel_map_resolution = 0.05;
    BuildGate gate;
    AinLio lio(cfg, true, false, [&gate] {gate.block();});
    ReleaseGate release{gate};
    lio.set_scan_voxel_size(0.05);
    lio.set_crop_area(Eigen::Vector4f(-1, -1, -1, 1), Eigen::Vector4f(1, 1, 1, 1));
    const auto feed = [&](int index, const PointCloud & cloud,
        std::initializer_list<int> missing = {}) {
        const auto stamp = 100000000001 + 100000000LL * index;
        std::vector<double> offsets(cloud.size(), 0.0);
        offsets.back() = 0.055;
        lio.insert_points({stamp, std::move(offsets), std::make_unique<PointCloud>(cloud)});
        for (int sample = -3; sample <= 6; ++sample) {
          if (std::find(missing.begin(), missing.end(), sample) == missing.end()) {
            lio.insert_imu({100.0 + index * 0.1 + sample * 0.01,
              {0.0, 0.0, gravity}, Eigen::Vector3d::Zero()});
          }
        }
      };
    feed(0, *corner);
    EXPECT_FALSE(lio.process());
    feed(1, *corner);
    EXPECT_FALSE(lio.process());
    ASSERT_TRUE(gate.wait_until_entered(1));
    feed(2, *hallway);
    gate.release_through(1);
    std::optional<AinLio::Result> result;
    const auto deadline = MapManager::Clock::now() + 2s;
    while (!result && MapManager::Clock::now() < deadline) {
      result = lio.process();
      std::this_thread::sleep_for(1ms);
    }
    ASSERT_TRUE(result);
    EXPECT_FALSE(result->imu_only);
    EXPECT_EQ(result->map_stamp_ns, 100100000001);
    ASSERT_TRUE(result->covariance);
    double covariance_trace = result->covariance->trace();

    auto distant = *corner;
    for (auto & point : distant) {
      point.x += 30.f;
    }
    for (int i = 3; i <= 13; ++i) {
      feed(i, distant);
      result = process_queued_scan(lio);
      if (i <= 12) {
        ASSERT_TRUE(result) << i;
        EXPECT_TRUE(result->imu_only);
        ASSERT_TRUE(result->covariance);
        EXPECT_GT(result->covariance->trace(), covariance_trace);
        covariance_trace = result->covariance->trace();
      } else {
        EXPECT_FALSE(result);
      }
    }
    EXPECT_FALSE(gate.wait_until_entered(2, 50ms));
    feed(14, *corner, {1, 2, 3, 4});
    EXPECT_FALSE(lio.process());
    feed(15, *hallway);
    EXPECT_FALSE(lio.process());
    feed(16, *corner);
    result = lio.process();
    ASSERT_TRUE(result);
    ASSERT_TRUE(result->covariance);
    EXPECT_FALSE(result->imu_only);
    EXPECT_EQ(result->map_stamp_ns, 100100000001);
    EXPECT_TRUE(result->covariance->allFinite());
    ASSERT_TRUE(gate.wait_until_entered(2));
    feed(17, *hallway);
    bool consumed = true;
    EXPECT_FALSE(lio.process(&consumed));
    EXPECT_FALSE(consumed);
    gate.release_through(std::numeric_limits<std::size_t>::max());
    result = process_queued_scan(lio);
    ASSERT_TRUE(result);
    EXPECT_EQ(result->stamp_ns, 101700000001);
    EXPECT_EQ(result->map_stamp_ns, 101600000001);
    EXPECT_FALSE(result->imu_only);
    ASSERT_TRUE(result->covariance);
    const double along_hallway_variance = (*result->covariance)(0, 0);

    feed(18, *hallway, {1, 2, 3, 4});
    EXPECT_FALSE(lio.process());
    feed(19, *hallway);
    result = process_queued_scan(lio);
    ASSERT_TRUE(result);
    EXPECT_FALSE(result->imu_only);
    ASSERT_TRUE(result->covariance);
    EXPECT_GT((*result->covariance)(0, 0), along_hallway_variance);
    feed(20, *hallway);
    result = process_queued_scan(lio);
    ASSERT_TRUE(result);
    EXPECT_FALSE(result->imu_only);
  }
}

TEST_F(AinLioTest, ReassociatingHistoricalPlanesReducesMotionErrorAtAStep)
{
  const auto corner = plane_cloud({0, 1, 2});
  PointCloud stepped = *corner;
  for (auto & point : stepped) {
    if (point.x == 3.0f && point.y > 0.0f) {
      point.x += 0.25f;
    }
  }
  double initial_error = 0.0;
  for (const int capacity : {0, 4096}) {
    SCOPED_TRACE(capacity);
    auto cfg = config();
    cfg.smoother_type = SmootherType::FixedLag;
    cfg.max_submap_size = 1;
    cfg.translation_threshold = 0.0;
    cfg.voxel_map_resolution = 0.02;
    cfg.use_incremental_voxel_map = true;
    cfg.voxel_history_capacity = capacity;
    BuildGate gate;
    std::binary_semaphore completed(0);
    std::atomic_bool building{false};
    AinLio lio(cfg, true, false, [&] {
      gate.block();
      building = true;
    }, [&] {
      if (building.exchange(false)) {
        completed.release();
      }
    });
    ReleaseGate release{gate};
    lio.set_scan_voxel_size(0.02);
    lio.set_crop_area(Eigen::Vector4f(-1, -1, -1, 1), Eigen::Vector4f(1, 1, 1, 1));
    int sample = -3;
    const auto feed = [&](int i, float x) {
        auto scan = std::make_unique<PointCloud>(stepped);
        for (auto & point : *scan) {
          point.x -= x;
        }
        for (; sample <= 10 * i + 6; ++sample) {
          lio.insert_imu({100.0 + sample * 0.01,
            {0.0, 0.0, gravity}, Eigen::Vector3d::Zero()});
        }
        lio.insert_points({100000000001 + 100000000LL * i, {}, std::move(scan)});
        return lio.process();
      };
    EXPECT_FALSE(feed(0, 0.f));
    EXPECT_FALSE(feed(1, 0.f));
    ASSERT_TRUE(gate.wait_until_entered(1));
    gate.release_through(1);
    ASSERT_TRUE(completed.try_acquire_for(2s));
    const auto first = feed(2, 0.04f);
    ASSERT_TRUE(first);
    ASSERT_FALSE(first->imu_only);
    ASSERT_TRUE(gate.wait_until_entered(2));
    gate.release_through(2);
    ASSERT_TRUE(completed.try_acquire_for(2s));
    const auto next = feed(7, 0.27f);
    ASSERT_TRUE(next);
    ASSERT_FALSE(next->imu_only);
    EXPECT_EQ(next->map_stamp_ns, 100200000001);
    const double travel = next->pose(0, 3) - first->pose(0, 3);
    const double error = std::abs(travel - 0.23);
    if (capacity == 0) {
      initial_error = error;
    } else {
      EXPECT_LT(error, initial_error);
      EXPECT_LT(error, cfg.voxel_map_resolution);
    }
  }
}

TEST_F(AinLioTest, AdoptsPreviousTargetOnlyWhenFallbackMatches)
{
  const auto near_corner = plane_cloud({0, 1, 2});
  PointCloud far_corner = *near_corner;
  PointCloud unmatched = *near_corner;
  for (auto & point : far_corner) {
    point.getVector3fMap() *= -1.0f;
  }
  for (auto & point : unmatched) {
    point.x += 60.0f;
  }
  const PointCloud initial = *near_corner + far_corner;
  auto cfg = config();
  cfg.smoother_type = SmootherType::FixedLag;
  cfg.max_submap_size = 1;
  cfg.max_keyframe_history = 2;
  cfg.voxel_map_resolution = 0.05;

  BuildGate gate;
  std::mutex mutex;
  std::condition_variable notification;
  std::size_t wakeups = 0;
  AinLio lio(cfg, true, false, [&] {gate.block();}, [&] {
    std::scoped_lock lock(mutex);
    ++wakeups;
    notification.notify_one();
  });
  ReleaseGate release{gate};
  lio.set_scan_voxel_size(0.05);
  lio.set_crop_area(Eigen::Vector4f(-1, -1, -1, 1), Eigen::Vector4f(1, 1, 1, 1));

  const auto stamp = [](int i) {return 100000000001 + 100000000LL * i;};
  const auto feed = [&](int i, const PointCloud & cloud) {
      for (int sample = -3; sample <= 6; ++sample) {
        lio.insert_imu({100.0 + i * 0.1 + sample * 0.01,
          {0.0, 0.0, gravity}, Eigen::Vector3d::Zero()});
      }
      lio.insert_points({stamp(i), {}, std::make_unique<PointCloud>(cloud)});
      return lio.process();
    };
  const auto complete = [&](std::size_t build) {
      std::unique_lock lock(mutex);
      const auto before = wakeups;
      gate.release_through(build);
      return notification.wait_for(lock, 2s, [&] {return wakeups > before;});
    };

  EXPECT_FALSE(feed(0, initial));
  EXPECT_FALSE(feed(1, initial));
  ASSERT_TRUE(gate.wait_until_entered(1));
  ASSERT_TRUE(complete(1));
  const auto matched = feed(2, initial);
  ASSERT_TRUE(matched);
  ASSERT_FALSE(matched->imu_only);
  ASSERT_TRUE(gate.wait_until_entered(2));
  ASSERT_TRUE(complete(2));
  const auto rejected = feed(3, unmatched);
  ASSERT_TRUE(rejected);
  EXPECT_TRUE(rejected->imu_only);
  EXPECT_EQ(rejected->map_stamp_ns, stamp(1));

  const auto active = feed(4, *near_corner);
  ASSERT_TRUE(active);
  EXPECT_FALSE(active->imu_only);
  EXPECT_EQ(active->map_stamp_ns, stamp(2));
  ASSERT_TRUE(gate.wait_until_entered(3));
  ASSERT_TRUE(complete(3));

  const auto rejected_after_update = feed(5, unmatched);
  ASSERT_TRUE(rejected_after_update);
  EXPECT_TRUE(rejected_after_update->imu_only);
  EXPECT_EQ(rejected_after_update->map_stamp_ns, stamp(2));
  const auto recovered = feed(6, far_corner);
  ASSERT_TRUE(recovered);
  EXPECT_FALSE(recovered->imu_only);
  EXPECT_EQ(recovered->map_stamp_ns, stamp(2));
  ASSERT_TRUE(gate.wait_until_entered(4));
  ASSERT_TRUE(complete(4));
  const auto continued = feed(7, far_corner);
  ASSERT_TRUE(continued);
  EXPECT_FALSE(continued->imu_only);
  EXPECT_EQ(continued->map_stamp_ns, stamp(6));
}

TEST_F(AinLioTest, TracksPastTheInitialMapInATranslationalNullspace)
{
  constexpr double acceleration_bias = 0.01;
  PointCloud hallway;
  for (int i = -12; i <= 12; ++i) {
    for (int j = -5; j <= 5; ++j) {
      const float x = i * 0.2f;
      const float offset = j * 0.2f;
      hallway.emplace_back(x, 2.f, offset + 0.8f, 1.f);
      hallway.emplace_back(x, -2.f, offset + 0.8f, 1.f);
      hallway.emplace_back(x, offset, -1.5f, 1.f);
    }
  }
  PointCloud entrance = hallway;
  for (int i = -5; i <= 5; ++i) {
    for (int j = -5; j <= 5; ++j) {
      entrance.emplace_back(-3.f, i * 0.18f, j * 0.18f + 0.8f, 1.f);
    }
  }
  for (const auto type : tight_smoothers) {
    auto cfg = config();
    cfg.smoother_type = type;
    cfg.imu_calibration_time = 0.06;
    cfg.max_submap_size = 10;
    cfg.voxel_map_resolution = 0.2;
    cfg.translation_threshold = 1.0;
    std::atomic_bool first_build{true};
    BuildGate gate;
    AinLio lio(cfg, true, false, [&] {
      if (first_build.exchange(false)) {
        gate.block();
      }
    });
    ReleaseGate release{gate};
    lio.set_scan_voxel_size(0.15);
    lio.set_crop_area(Eigen::Vector4f(-1, -1, -1, 1), Eigen::Vector4f(1, 1, 1, 1));
    const auto feed = [&](int scan, const PointCloud & points) {
        for (int i = scan * 10 - 5; i <= scan * 10 + 5; ++i) {
          const double acceleration =
            i >= 125 ? acceleration_bias : i >= 25 ? 2.0 : 0.0;
          lio.insert_imu({100.0 + 0.01 * i, {acceleration, 0.0, gravity}, Eigen::Vector3d::Zero()});
        }
        std::vector<double> offsets(points.size(), 0.0);
        offsets.back() = 0.05;
        lio.insert_points({100000000000 + 100000000LL * scan,
          std::move(offsets), std::make_unique<PointCloud>(points)});
      };
    feed(0, entrance);
    EXPECT_FALSE(lio.process());
    feed(1, entrance);
    EXPECT_FALSE(lio.process());
    ASSERT_TRUE(gate.wait_until_entered(1));
    gate.release_through(1);
    std::optional<AinLio::Result> result;
    for (int scan = 2; scan <= 75; ++scan) {
      feed(scan, hallway);
      result = process_queued_scan(lio);
      ASSERT_TRUE(result) << scan;
      EXPECT_FALSE(result->imu_only) << scan;
      ASSERT_TRUE(result->covariance);
      EXPECT_TRUE(result->covariance->allFinite()) << scan;
    }
    EXPECT_GT(result->map_stamp_ns, 105000000000);
    EXPECT_NEAR(result->pose(0, 3), 13.5 + 0.5 * acceleration_bias * 6.25 * 6.25, 0.05);
    EXPECT_GT((*result->covariance)(0, 0), 100 * (*result->covariance)(1, 1));
  }
}

TEST(Registration, ChecksTranslationAndRelativeRotationAgainstPrediction)
{
  constexpr double degree = std::numbers::pi / 180.0;
  const auto rotation = [](const double angle) {
    return Eigen::AngleAxisd(angle, Eigen::Vector3d::UnitZ()).toRotationMatrix();
  };
  Eigen::Matrix4d prediction = Eigen::Matrix4d::Identity();
  prediction.topLeftCorner<3, 3>() = rotation(179.0 * degree);
  prediction(0, 3) = 10.0;
  Eigen::Matrix4d observation = prediction;
  observation.topLeftCorner<3, 3>() = rotation(-179.0 * degree);
  observation(0, 3) += 0.4;
  const auto correction = lio::pose_correction(prediction, observation);
  EXPECT_NEAR(correction.translation, 0.4, 1e-9);
  EXPECT_NEAR(correction.rotation, 2.0 * degree, 1e-9);
  EXPECT_TRUE(correction.within(0.5, 15.0 * degree));

  observation(0, 3) += 0.2;
  EXPECT_FALSE(lio::pose_correction(prediction, observation).within(0.5, 15.0 * degree));

  observation(0, 3) = prediction(0, 3);
  observation.topLeftCorner<3, 3>() = rotation(-160.0 * degree);
  EXPECT_FALSE(lio::pose_correction(prediction, observation).within(0.5, 15.0 * degree));
}

TEST(Registration, RejectsAxisAlignedDegeneracyAndAccountsForMapOrigin)
{
  Matrix6d information = Matrix6d::Identity();
  information(5, 5) = 1e-9;
  EXPECT_FALSE(lio::registration_observable(information, Eigen::Vector3d::Zero()));

  const Eigen::Vector3d position(123.0, -456.0, 62.0);
  Matrix6d shift = Matrix6d::Identity();
  shift.bottomLeftCorner<3, 3>() = -Sophus::SO3d::hat(position);
  EXPECT_FALSE(lio::registration_observable(shift.transpose() * information * shift, position));
  EXPECT_TRUE(lio::registration_observable(shift.transpose() * shift, position));
}

TEST(PoseCovariance, RotatesAndReordersCovarianceIncludingCrossTerms)
{
  Matrix6d root = Matrix6d::Identity();
  root.diagonal() << 2, 3, 4, 5, 6, 7;
  root(3, 0) = 0.5;
  root(5, 1) = 0.25;
  auto local = Matrix6d(root * root.transpose());
  const Eigen::Matrix3d rotation =
    Eigen::AngleAxisd(1.0, Eigen::Vector3d(1, 2, 3).normalized()).toRotationMatrix();
  const gtsam::Pose3 pose(gtsam::Rot3(rotation), gtsam::Point3(10, -2, 3));
  gtsam::IncrementalFixedLagSmoother smoother(5.0);
  gtsam::NonlinearFactorGraph graph;
  graph.add(gtsam::PriorFactor<gtsam::Pose3>(
    X(0), pose, gtsam::noiseModel::Gaussian::Covariance(local)));
  gtsam::Values values;
  values.insert(X(0), pose);
  smoother.update(graph, values, {{X(0), 0.0}});
  const auto marginal = smoother.marginalCovariance(X(0));
  EXPECT_TRUE(marginal.isApprox(local));
  const auto map = lio::pose_covariance_in_map(marginal, rotation);

  const auto perturbation_in_map = [&](const auto & tangent) {
    const auto perturbed = pose.retract(tangent);
    Eigen::Vector<double, 6> change;
    change.head<3>() = perturbed.translation() - pose.translation();
    change.tail<3>() = gtsam::Rot3::Logmap(perturbed.rotation() * pose.rotation().inverse());
    return change;
  };
  Matrix6d numerical_jacobian;
  constexpr double epsilon = 1e-5;
  for (int i = 0; i < 6; ++i) {
    const Eigen::Vector<double, 6> tangent = epsilon * Eigen::Vector<double, 6>::Unit(i);
    numerical_jacobian.col(i) =
      (perturbation_in_map(tangent) - perturbation_in_map(-tangent)) / (2 * epsilon);
  }
  const Matrix6d expected = numerical_jacobian * local * numerical_jacobian.transpose();
  EXPECT_TRUE(map.isApprox(expected, 1e-8));
  EXPECT_TRUE(map.isApprox(map.transpose()));
  EXPECT_GT(Eigen::SelfAdjointEigenSolver<Matrix6d>(map).eigenvalues().minCoeff(), 0.0);
  local(0, 0) = std::numeric_limits<double>::quiet_NaN();
  EXPECT_THROW(lio::pose_covariance_in_map(local, rotation), std::runtime_error);
}
