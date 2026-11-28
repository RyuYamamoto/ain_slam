#include "gravity_factors.hpp"
#include "pose_graph.hpp"

#include <gtest/gtest.h>

#include <algorithm>
#include <array>
#include <cmath>

namespace slam
{
namespace
{

TEST(GravityWindow, RemovesPlatformAccelerationOnAnIncline)
{
  const auto rotation = gtsam::Rot3::Ry(-.15);
  const gtsam::Vector3 up(0., 0., 9.80665);
  const gtsam::Vector3 motion(.4, -.2, .3), bias(-.28, .03, .21), lever(.2, -.1, .05);
  const gtsam::Vector3 force = rotation.unrotate(up + motion) + bias;
  GravityWindow window;
  for (int i = 0; i <= 40; ++i) {
    const std::int64_t stamp = i * 100'000'000LL;
    const double time = .1 * i;
    const std::array<AccelerationSample, 2> samples{{{stamp - 100'000'000, force}, {stamp, force}}};
    window.add(stamp, {rotation, .5 * time * time * motion}, lever, samples);
  }
  const auto measured = window.take();
  ASSERT_TRUE(measured);
  EXPECT_NEAR((measured->specific_force - measured->bias_rotation * bias -
    rotation.unrotate(up)).norm(), 0., 1e-10);
  EXPECT_FALSE(window.take());
  window.add(5'000'000'000, gtsam::Pose3{}, lever, {});
  EXPECT_FALSE(window.take());
}

TEST(GravityWindow, CorrectsRotationAboutAnOffsetImu)
{
  GravityWindow window;
  const gtsam::Vector3 lever(.6, -.2, .1), gravity(0, 0, 9.80665);
  const gtsam::Vector3 centripetal(-lever.x(), -lever.y(), 0);
  for (int i = 0; i <= 80; ++i) {
    const std::int64_t stamp = i * 50'000'000LL;
    const auto rotation = gtsam::Rot3::Rz(.05 * i);
    const gtsam::Vector3 force = gravity + centripetal;
    const std::array<AccelerationSample, 2> samples{{{stamp - 50'000'000, force}, {stamp, force}}};
    window.add(stamp, {rotation, gtsam::Point3::Zero()}, lever, samples);
  }
  const auto observation = window.take();
  ASSERT_TRUE(observation);
  EXPECT_LT((observation->specific_force - gravity).norm(), .001);
}

TEST(GravityWindow, RequiresNonparallelWallPlanes)
{
  Cloud wall, corner;
  for (int a = 0; a < 80; ++a) {
    for (int b = 0; b < 60; ++b) {
      Point p;
      p.x = .3f; p.y = .075f * a; p.z = .075f * b;
      wall.push_back(p);
      corner.push_back(p);
      p.x = .075f * a; p.y = -.3f;
      corner.push_back(p);
    }
  }
  EXPECT_FALSE(up_from_walls(wall, gtsam::Rot3{}));
  const auto measured = up_from_walls(corner, gtsam::Rot3::Rx(.06));
  ASSERT_TRUE(measured);
  EXPECT_LT((measured->up_in_base - gtsam::Vector3::UnitZ()).norm(), .001);
}

TEST(PoseGraphGravity, RecoversVerticalAndPreservesAnInclinedRoute)
{
  std::vector<Keyframe> keys;
  std::vector<gtsam::Pose3> truth;
  const gtsam::Rot3 tilt = gtsam::Rot3::Rx(.035);
  const gtsam::Vector3 bias(-.28, .02, .22);
  for (int i = 0; i < 40; ++i) {
    const double angle = i * 2. * std::acos(-1.) / 39.;
    const auto rotation = gtsam::Rot3::RzRyRx(.15 * std::sin(2 * angle), -.11, angle);
    const gtsam::Vector3 t(6. * std::sin(angle), 4. * (1. - std::cos(angle)), std::sin(angle));
    truth.emplace_back(rotation, t);
    const gtsam::Pose3 local(tilt * rotation, tilt.rotate(t));
    const GravityObservation obs{rotation.unrotate(gtsam::Vector3(0., 0., 9.80665)) + bias,
      gtsam::Matrix33::Identity()};
    keys.push_back({i * 5'000'000'000LL, local, {}, 0., {}, {}, obs, {}});
  }
  const std::vector<LoopConstraint> loops{{0, keys.size() - 1, truth.front().between(truth.back()),
    gtsam::Matrix66::Identity() * 100.}};
  std::vector<gtsam::Pose3> confirmed;
  for (const auto & key : keys) {
    confirmed.push_back(key.odom_pose);
  }
  const auto result = PoseGraph::refine(keys, loops, confirmed);
  ASSERT_TRUE(result);
  EXPECT_EQ(result->inliers, 1u);
  EXPECT_LT((result->poses[10].translation() - truth[10].translation()).norm(), .025);
  EXPECT_LT(gtsam::Rot3::Logmap(result->poses[0].rotation().between(truth[0].rotation())).norm(), .006);
  for (std::size_t i = 1; i + 1 < keys.size(); ++i) {
    const auto & measured = confirmed[i];
    confirmed[i] = {gtsam::Rot3::Rz(.012) * measured.rotation(),
      measured.translation() + gtsam::Vector3(.08, -.05, 0.)};
  }
  const auto held = PoseGraph::refine(keys, loops, confirmed);
  ASSERT_TRUE(held);
  const auto map_from_confirmed = held->poses[0] * confirmed[0].inverse();
  for (std::size_t i = 0; i < keys.size(); ++i) {
    const auto corrected = map_from_confirmed.inverse() * held->poses[i];
    EXPECT_LT((corrected.translation() - confirmed[i].translation()).head<2>().norm(), .002);
    EXPECT_NEAR(corrected.rotation().yaw(), confirmed[i].rotation().yaw(), .002);
  }
  constexpr std::size_t pivot = 10;
  confirmed[pivot] = {gtsam::Rot3::Ry(std::acos(-1.) / 6.), confirmed[pivot].translation()};
  gtsam::NonlinearFactorGraph factors;
  gtsam::Values calibration;
  ASSERT_TRUE(add_gravity_factors(keys, confirmed, factors, calibration));
  const auto unary = std::find_if(factors.begin(), factors.end(), [](const auto & factor) {
    return factor->size() == 1 && factor->front() == pivot;
  });
  ASSERT_NE(unary, factors.end());
  const auto & reference = confirmed[pivot];
  gtsam::Values trial;
  trial.insert(pivot, gtsam::Pose3(gtsam::Rot3::Rx(.087) * reference.rotation(), reference.translation()));
  EXPECT_GT((*unary)->error(trial), 1.);
  trial.update(pivot, gtsam::Pose3(reference.rotation() * gtsam::Rot3::Rx(.087), reference.translation()));
  EXPECT_NEAR((*unary)->error(trial), 0., 1e-9);
  for (auto & key : keys) {
    key.odom_pose = gtsam::Pose3{};
  }
  EXPECT_FALSE(PoseGraph::refine(keys, loops, confirmed));
}

}  // namespace
}  // namespace slam
