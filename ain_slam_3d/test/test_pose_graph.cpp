#include "pose_graph.hpp"

#include <gtest/gtest.h>

namespace slam
{
namespace
{

gtsam::Pose3 pose(double x, double y, double yaw)
{
  return {gtsam::Rot3::Yaw(yaw), {x, y, 0}};
}

TEST(PoseGraph, PreservesUncorrectedOdometryAndReducesLoopResidual)
{
  PoseGraph graph;
  const std::vector<gtsam::Pose3> odom{
    pose(1, 2, 0.25), pose(4, 2, 0.3), pose(4, 5, 1.7), pose(1, 5, -2.8),
    pose(1.6, 2.2, 0.36)};
  for (std::size_t i = 0; i < odom.size(); ++i) {
    graph.add_keyframe(i * 1'000'000'000LL, odom[i], {});
  }
  EXPECT_TRUE(graph.correction().equals(gtsam::Pose3(), 1e-9));
  EXPECT_FALSE(graph.needs_keyframe(odom.back(), 1.0, 0.2));
  EXPECT_TRUE(graph.needs_keyframe(pose(1.6, 2.2, 0.60), 1.0, 0.2));
  const auto before = graph.odometry_edges();
  const auto relative = odom.front().between(pose(1.1, 2.1, 0.28));
  const auto error = [&](const auto & poses) {
      return gtsam::Pose3::Logmap(relative.between(poses.front().between(poses.back()))).norm();
    };
  const auto previous = error(graph.poses());
  ASSERT_EQ(graph.add_loop({0, 4, relative, gtsam::Matrix66::Identity() * 1000}), "");
  EXPECT_LT(error(graph.poses()), 0.5 * previous);
  EXPECT_FALSE(graph.correction().equals(gtsam::Pose3(), 1e-2));
  EXPECT_TRUE((graph.correction() * odom.back()).equals(graph.poses().back(), 1e-9));
  ASSERT_EQ(graph.odometry_edges().size(), before.size());
  for (std::size_t i = 0; i < before.size(); ++i) {
    EXPECT_TRUE(graph.odometry_edges()[i].equals(odom[i].between(odom[i + 1]), 1e-9));
  }
}

TEST(PoseGraph, RestoresCommittedGraphWhenLoopDeformsOdometry)
{
  PoseGraph graph;
  graph.add_keyframe(1, pose(0, 0, 0), {});
  graph.add_keyframe(2, pose(1, 0, 0), {});
  const auto committed = graph.poses();
  EXPECT_EQ(graph.add_loop({0, 1, pose(1.65, 0, 0), gtsam::Matrix66::Identity() * 1e6}),
    "odometry_edge_deformation");
  EXPECT_TRUE(graph.poses().back().equals(committed.back(), 1e-9));
  graph.add_keyframe(3, pose(2, 0, 0), {});
  EXPECT_TRUE(graph.poses().back().equals(pose(2, 0, 0), 1e-9));
}

TEST(PoseGraph, RejectsLongitudinalAliasDespiteSmallPerEdgeDeformations)
{
  PoseGraph graph;
  for (int i = 0; i <= 28; ++i) {
    graph.add_keyframe(i * 1'000'000'000LL, pose(i * (29.6 / 28.), 0., 0.), {});
  }
  const gtsam::Matrix66 scan_information = gtsam::Matrix66::Identity() * 1000.;
  EXPECT_EQ(graph.add_loop({0, 28, pose(8.7, 0, 0), scan_information}),
    "inconsistent_odometry");
  EXPECT_NEAR(graph.poses().back().x(), 29.6, 1e-10);
  EXPECT_EQ(graph.add_loop({0, 28, pose(29.4, 0.1, 0), scan_information}), "");
  EXPECT_NEAR(graph.poses().back().x(), 29.4, 0.05);
}

TEST(PoseGraph, HoldsObservedGravityWhenALoopConflictsWithTilt)
{
  PoseGraph graph;
  const auto roll = gtsam::Rot3::Roll(.12);
  const auto observed_up = roll.unrotate(gtsam::Vector3::UnitZ());
  for (int i = 0; i <= 30; ++i) {
    graph.add_keyframe(
      i * 1'000'000'000LL, gtsam::Pose3(roll, {double(i), 0., 0.}), {}, observed_up);
  }
  const gtsam::Pose3 loop(gtsam::Rot3::Roll(.30), {30., 0., 0.});
  ASSERT_EQ(graph.add_loop({0, 30, loop, gtsam::Matrix66::Identity() * 1000.}), "");
  for (std::size_t i = 1; i < 28; ++i) {
    const auto corrected_up = graph.poses()[i].rotation().unrotate(gtsam::Vector3::UnitZ());
    EXPECT_LT((corrected_up - observed_up).norm(), .025);
  }
  EXPECT_NEAR(graph.keyframes().back().odom_pose.rotation().roll(), .12, 1e-9);
}

TEST(PoseGraph, CorrectsAttitudeDriftWithoutChangingOdometry)
{
  PoseGraph graph;
  for (int i = 0; i <= 16; ++i) {
    graph.add_keyframe(i * 1'000'000'000LL,
      gtsam::Pose3(gtsam::Rot3::RzRyRx(.01 * i, -.005 * i, .2), {double(i), 0., 0.}), {},
      gtsam::Vector3::UnitZ());
  }
  const auto & local = graph.keyframes().back().odom_pose;
  const auto & corrected = graph.poses().back();
  EXPECT_NEAR(local.rotation().roll(), .16, 1e-9);
  EXPECT_LT(std::abs(corrected.rotation().roll()), .04);
  EXPECT_LT(std::abs(corrected.rotation().pitch()), .04);
  EXPECT_NEAR(corrected.rotation().yaw(), local.rotation().yaw(), .02);
  EXPECT_TRUE((graph.correction() * local).equals(corrected, 1e-9));
}

TEST(PoseGraph, RefinesVerifiedLoopsAndRejectsAnIncompatibleUpdate)
{
  PoseGraph graph;
  for (int i = 0; i <= 32; ++i) {
    graph.add_keyframe(i * 1'000'000'000LL, pose(double(i), 0., .1), {}, gtsam::Vector3::UnitZ());
  }
  const auto from = graph.keyframes().front().odom_pose;
  const auto relative = [&](double x, double y) {return from.between(pose(x, y, .1));};
  const gtsam::Matrix66 weight = gtsam::Matrix66::Identity() * 1000;
  const std::vector<LoopConstraint> measurements{
    {0, 30, relative(29.7, .12), weight},
    {0, 31, relative(30.7, .12), weight},
    {0, 32, relative(31.7, .12), weight},
    {0, 32, relative(8., -5.), weight}};
  const auto refined = PoseGraph::refine(graph.keyframes(), measurements);
  ASSERT_TRUE(refined);
  ASSERT_EQ(refined->inliers, 3u);
  EXPECT_NEAR(refined->poses.back().x(), 31.7, .06);
  EXPECT_NEAR(graph.keyframes().back().odom_pose.x(), 32., 1e-12);
}

TEST(PoseGraph, CorrectsNewerKeyframesWhenLoopArrivesAfterItsSource)
{
  PoseGraph graph;
  const std::vector<gtsam::Pose3> odom{
    pose(1, 2, 0.25), pose(4, 2, 0.3), pose(4, 5, 1.7), pose(1, 5, -2.8),
    pose(1.6, 2.2, 0.36), pose(2.6, 2.8, 0.40), pose(3.6, 3.1, 0.48)};
  for (std::size_t i = 0; i < odom.size(); ++i) {
    graph.add_keyframe(i * 1'000'000'000LL, odom[i], {});
  }
  const auto odometry_edges = graph.odometry_edges();
  const auto relative = odom.front().between(pose(1.1, 2.1, 0.28));
  const auto error = [&] {
      return gtsam::Pose3::Logmap(relative.between(
        graph.poses().front().between(graph.poses()[4]))).norm();
    };
  const double previous_error = error();
  ASSERT_EQ(graph.add_loop({0, 4, relative, gtsam::Matrix66::Identity() * 1000}), "");
  EXPECT_LT(error(), 0.5 * previous_error);
  EXPECT_FALSE(graph.poses().back().equals(odom.back(), 1e-2));
  EXPECT_TRUE((graph.correction() * odom.back()).equals(graph.poses().back(), 1e-9));
  for (std::size_t i = 0; i < odometry_edges.size(); ++i) {
    EXPECT_TRUE(graph.odometry_edges()[i].equals(odometry_edges[i], 1e-9));
  }
}

TEST(PoseGraph, ConfirmedLoopReplacesProvisionalMapWithoutChangingConfirmedHistory)
{
  PoseGraph graph;
  PoseGraph reference;
  for (int i = 0; i < 6; ++i) {
    graph.add_keyframe(i * 1'000'000'000LL, pose(i, 0, 0), {});
    reference.add_keyframe(i * 1'000'000'000LL, pose(i, 0, 0), {});
  }
  const gtsam::Matrix66 information = gtsam::Matrix66::Identity() * 1600;
  ASSERT_EQ(graph.add_loop({0, 5, pose(4.2, 0, 0), information, true}), "");
  EXPECT_LT(graph.map_poses().back().x(), 4.5);
  EXPECT_TRUE(graph.poses().back().equals(reference.poses().back(), 1e-12));
  graph.add_keyframe(6'000'000'000LL, pose(6, 0, 0), {});
  reference.add_keyframe(6'000'000'000LL, pose(6, 0, 0), {});
  EXPECT_LT(graph.map_poses().back().x(), 5.5);
  EXPECT_TRUE((graph.correction() * pose(6, 0, 0)).equals(graph.map_poses().back(), 1e-12));

  const LoopConstraint confirmed{0, 6, pose(6.2, 0, 0), information};
  ASSERT_EQ(graph.add_loop(confirmed), "");
  ASSERT_EQ(reference.add_loop(confirmed), "");
  ASSERT_EQ(graph.poses().size(), reference.poses().size());
  for (std::size_t i = 0; i < graph.poses().size(); ++i) {
    EXPECT_TRUE(graph.map_poses()[i].equals(reference.poses()[i], 1e-12));
    EXPECT_TRUE(graph.poses()[i].equals(reference.poses()[i], 1e-12));
  }
}

TEST(PoseGraph, RejectedLoopKeepsThePublishedAndConfirmedEstimates)
{
  PoseGraph graph;
  graph.add_keyframe(1, pose(0, 0, 0), {});
  graph.add_keyframe(2, pose(1, 0, 0), {});
  const gtsam::Matrix66 information = gtsam::Matrix66::Identity() * 1e6;
  ASSERT_EQ(graph.add_loop({0, 1, pose(0.8, 0, 0), information, true}), "");
  const auto before = graph.map_poses().back();
  EXPECT_EQ(graph.add_loop({0, 1, pose(10, 0, 0), information, false}), "inconsistent_odometry");
  EXPECT_EQ(graph.add_loop({0, 1, pose(10, 0, 0), information * 1e4, true}),
    "inconsistent_odometry");
  EXPECT_TRUE(graph.map_poses().back().equals(before, 1e-12));
  EXPECT_TRUE(graph.poses().back().equals(pose(1, 0, 0), 1e-12));
}

}  // namespace
}  // namespace slam
