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

#include <gtest/gtest.h>

#include <chrono>
#include <cstdint>
#include <cstring>
#include <limits>
#include <memory>
#include <stdexcept>
#include <string>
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

namespace
{

using sensor_msgs::msg::PointCloud2;
using sensor_msgs::msg::PointField;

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

}  // namespace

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
