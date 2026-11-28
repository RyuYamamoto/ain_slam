#include "global_map.hpp"

#include <gtest/gtest.h>

#include <algorithm>

namespace slam
{

TEST(GlobalMap, RepeatedWallReturnsTakePrecedenceOverOneDenseScanAtCapacity)
{
  auto burst = pcl::make_shared<Cloud>();
  for (int i = 0; i < 100; ++i) {
    burst->push_back(Point{0.29f, 0.05f, 0.f, 20.f});
  }
  auto wall = pcl::make_shared<Cloud>();
  wall->push_back(Point{0.07f, 0.05f, 0.f, 3.f});
  const std::vector<Keyframe> keys{{1, {}, burst, 0}, {2, {}, wall, 0}, {3, {}, wall, 0}};
  const auto map = GlobalMap::build(keys, {{}, {}, {}}, 0.2, 1);
  ASSERT_EQ(map.size(), 1u);
  EXPECT_FLOAT_EQ(map[0].x, 0.07f);
  EXPECT_FLOAT_EQ(map[0].intensity, 3.f);
}

TEST(GlobalMap, KeepsTwoRevisitedFacesAndAnIsolatedRegion)
{
  auto both = pcl::make_shared<Cloud>();
  both->push_back(Point{0.07f, 0.05f, 0.f, 3.f});
  both->push_back(Point{0.29f, 0.05f, 0.f, 5.f});
  auto isolated = pcl::make_shared<Cloud>();
  isolated->push_back(Point{20.f, 0.f, 0.f, 7.f});
  const std::vector<Keyframe> keys{{1, {}, both, 0}, {2, {}, both, 0}, {3, {}, isolated, 0}};
  const auto map = GlobalMap::build(keys, {{}, {}, {}}, 0.2, 3);
  ASSERT_EQ(map.size(), 3u);
  EXPECT_FLOAT_EQ(map[0].x, 0.07f);
  EXPECT_FLOAT_EQ(map[1].x, 0.29f);
  EXPECT_FLOAT_EQ(map[2].x, 20.f);
}

TEST(GlobalMap, UsesOneObservationPerKeyframeAndKeepsSparseDetailWhenItFits)
{
  auto dense = pcl::make_shared<Cloud>();
  for (int i = 0; i < 80; ++i) {
    dense->push_back(Point{0.01f, 0.f, 0.f, 2.f});
  }
  auto other = pcl::make_shared<Cloud>();
  other->push_back(Point{0.09f, 0.f, 0.f, 6.f});
  other->push_back(Point{0.15f, 0.f, 0.f, 8.f});
  const std::vector<Keyframe> keys{{1, {}, dense, 0}, {2, {}, other, 0}};
  const auto map = GlobalMap::build(keys, {{}, {}}, 0.1, 2);
  ASSERT_EQ(map.size(), 2u);
  EXPECT_FLOAT_EQ(map[0].x, 0.05f);
  EXPECT_FLOAT_EQ(map[0].intensity, 4.f);
  EXPECT_FLOAT_EQ(map[1].x, 0.15f);
}

TEST(GlobalMap, KeepsCentroidsInsideTheOriginalVoxelsAtEveryMapSize)
{
  auto scan = pcl::make_shared<Cloud>();
  for (float x : {4.05f, 4.25f, 4.85f, 5.25f, 20.05f, 70.25f, 120.f, 200.f}) {
    scan->push_back(Point{x, 0.f, 0.f, x});
  }
  const std::vector<Keyframe> keys{{1, {}, scan, 0}, {2, {}, scan, 0}};
  const auto map = GlobalMap::build(keys, {{}, {}}, 0.2, 2);
  ASSERT_EQ(map.size(), 2u);
  for (const auto & point : map) {
    EXPECT_TRUE(std::any_of(scan->begin(), scan->end(), [&](const Point & input) {
      return input.x == point.x && input.intensity == point.intensity;
    }));
  }
}

TEST(GlobalMap, FillsTheRemainingCapacityWithDistinctSingleViewVoxels)
{
  auto scan = pcl::make_shared<Cloud>();
  for (float x : {0.05f, 0.25f}) {
    for (float y : {0.05f, 0.25f}) {
      scan->push_back(Point{x, y, 0.f, 1.f});
    }
  }
  const std::vector<Keyframe> keys{{1, {}, scan, 0}};
  const auto map = GlobalMap::build(keys, {{}}, 0.2, 3);
  ASSERT_EQ(map.size(), 3u);
  std::reverse(scan->begin(), scan->end());
  const auto reversed = GlobalMap::build(keys, {{}}, 0.2, 3);
  ASSERT_EQ(reversed.size(), map.size());
  for (std::size_t i = 0; i < map.size(); ++i) {
    EXPECT_FLOAT_EQ(map[i].x, reversed[i].x);
    EXPECT_FLOAT_EQ(map[i].y, reversed[i].y);
    if (i > 0) {
      EXPECT_TRUE(map[i].x != map[i - 1].x || map[i].y != map[i - 1].y);
    }
  }
}

TEST(GlobalMap, RebuildsEachCloudAtItsOwnCorrectedPose)
{
  auto cloud = pcl::make_shared<Cloud>();
  cloud->push_back(Point{1.05f, 0.05f, 0, 2});
  cloud->push_back(Point{1.1f, 0.05f, 0, 4});
  const gtsam::Pose3 old_pose{gtsam::Rot3{}, {5, 0, 0}};
  const std::vector<Keyframe> keys{{1, {}, cloud, 0}, {2, old_pose, cloud, 5}};
  const auto original = GlobalMap::build(keys, {{}, old_pose}, 0.25, 100);
  ASSERT_EQ(original.size(), 2u);
  EXPECT_GT(original.back().x, 6.0);
  const gtsam::Pose3 corrected{gtsam::Rot3::Yaw(1.5707963267948966), {0, 0, 0}};
  const auto rebuilt = GlobalMap::build(keys, {{}, corrected}, 0.25, 100);
  ASSERT_EQ(rebuilt.size(), 2u);
  EXPECT_NEAR(rebuilt.front().x, -0.05, 1e-6);
  EXPECT_NEAR(rebuilt.front().y, 1.075, 1e-6);
  EXPECT_FLOAT_EQ(rebuilt.back().intensity, 3.0f);
  EXPECT_EQ(GlobalMap::build(keys, {{}, corrected}, 0.25, 1).size(), 1u);
}

TEST(GlobalMap, CoarsensAcrossTheEntireMapAtCapacity)
{
  auto scan = pcl::make_shared<Cloud>();
  scan->push_back(Point{2.0f, 0.0f, 0.0f, 2.0f});
  scan->push_back(Point{-1.0f, 0.0f, 0.0f, 4.0f});
  scan->push_back(Point{-2.0f, 0.0f, 0.0f, 100.0f});
  scan->push_back(Point{2.5f, 0.0f, 0.0f, 6.0f});
  const std::vector<Keyframe> keys{{1, {}, scan, 0}};
  const auto map = GlobalMap::build(keys, {{}}, 1.0, 2);
  ASSERT_EQ(map.size(), 2u);
  EXPECT_TRUE((map[0].x == -2.0f && map[0].intensity == 100.0f) ||
    (map[0].x == -1.0f && map[0].intensity == 4.0f));
  EXPECT_FLOAT_EQ(map[1].x, 2.25f);
  EXPECT_FLOAT_EQ(map[1].intensity, 4.0f);
  EXPECT_TRUE(GlobalMap::build(keys, {{}}, 1.0, 0).empty());
}

TEST(GlobalMap, IncludesNewRegionsWhenTheMapReachedCapacity)
{
  auto cloud = pcl::make_shared<Cloud>();
  cloud->push_back(Point{-10.f, 0.f, 0.f, 2.f});
  cloud->push_back(Point{-9.f, 0.f, 0.f, 4.f});
  cloud->push_back(Point{400.f, 0.f, 0.f, 6.f});
  const std::vector<Keyframe> keys{{1, {}, cloud, 0}};
  const auto map = GlobalMap::build(keys, {{}}, 1.0, 2);
  ASSERT_EQ(map.size(), 2u);
  EXPECT_FLOAT_EQ(map.back().x, 400.f);
  const auto single = GlobalMap::build(keys, {{}}, 1.0, 1);
  ASSERT_EQ(single.size(), 1u);
  EXPECT_TRUE(std::any_of(cloud->begin(), cloud->end(), [&](const Point & input) {
    return input.x == single.front().x && input.intensity == single.front().intensity;
  }));
}

}  // namespace slam
