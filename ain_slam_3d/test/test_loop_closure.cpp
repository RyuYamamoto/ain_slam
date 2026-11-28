#include "loop_closure.hpp"

#include <gtest/gtest.h>

#include <algorithm>

namespace slam
{
namespace
{

gtsam::Pose3 pose(double x, double y, double yaw = 0.0)
{
  return {gtsam::Rot3::Yaw(yaw), {x, y, 0}};
}

Cloud::Ptr scene(const gtsam::Pose3 & viewpoint, bool planar = false, double z = 0.0)
{
  auto cloud = pcl::make_shared<Cloud>();
  for (int i = 0; i < 31; ++i) {
    for (int j = 0; j < 23; ++j) {
      const double x = 0.18 * i - 2.0;
      const double y = 0.18 * j - 2.0;
      const auto add = [&](const gtsam::Point3 & p) {
          const auto q = viewpoint.transformTo(p);
          cloud->push_back(Point{float(q.x()), float(q.y()), float(q.z()), 0.0f});
        };
      add({x, y, -1.0 + z});
      if (!planar) {
        add({-2.0, x, y + 1.0 + z});
        add({x, 3.0, y + 0.5 + z});
        if (i < 12 && j < 18) {
          add({0.45, y, x + 2.8 + z});
        }
      }
    }
  }
  return cloud;
}

TEST(LocalScanMatching, PreservesAnInclineWithoutAcceptingAParallelSurface)
{
  const gtsam::Pose3 incline(gtsam::Rot3::Ry(.17), {0., 0., 3.});
  const auto next = pose(1., .25, .2);
  const std::vector<Keyframe> keys{{0, incline, scene({}, true), 0.},
    {1'000'000'000, incline * next, scene(next, true), 1.}};
  const std::vector<gtsam::Pose3> confirmed{incline, incline * next};
  LocalScanMatching matcher;
  const auto factors = matcher.factors(keys, confirmed);
  ASSERT_EQ(factors.size(), 1u);
  gtsam::Values values;
  values.insert(0, incline);
  values.insert(1, incline * next);
  EXPECT_NEAR(factors.error(values), 0., 1e-10);
  values.update(1, incline * pose(.3, -.2) * next);
  EXPECT_NEAR(factors.error(values), 0., 1e-5);
  values.update(1, incline * gtsam::Pose3(gtsam::Rot3::Rx(.04), {0., 0., .1}) * next);
  EXPECT_GT(factors.error(values), 1.);
  const std::vector<gtsam::Pose3> revised{incline, values.at<gtsam::Pose3>(1)};
  const auto recentered = matcher.factors(keys, revised);
  ASSERT_EQ(recentered.size(), 1u);
  EXPECT_NEAR(recentered.error(values), 0., 1e-10);
  const auto tangent = revised[1].rotation().rotate(gtsam::Vector3(0., .3, 0.));
  values.update(0, gtsam::Pose3(incline.rotation(), incline.translation() + tangent));
  EXPECT_NEAR(recentered.error(values), 0., 1e-6);
  auto wrong = keys;
  wrong[1].cloud = scene(next, true, .20);
  LocalScanMatching other;
  EXPECT_TRUE(other.factors(wrong, confirmed).empty());
}

TEST(LocalScanMatching, DropsWeakDirectionsAfterDiscardingTheOtherSurface)
{
  lio::PointToPlaneObservation surface{{}, {}, gtsam::Matrix66::Identity(), {}, .1};
  for (int x = -5; x <= 5; ++x) {
    for (int y = -5; y <= 5; ++y) {
      for (const auto sign : {-1., 1.}) {
        const gtsam::Vector3 p(.2 * x, .2 * y, 0.);
        const gtsam::Vector3 n = gtsam::Vector3(.01 * sign, 0., 1.).normalized();
        surface.residuals.push_back({p, p, n, 20.});
      }
    }
  }
  const auto jacobian = lio::PointToPlaneFactor(0, surface).observed_jacobian({}, .1, .005);
  ASSERT_GT(jacobian.rows(), 0);
  EXPECT_LT(jacobian.col(3).norm(), 1e-8);
  EXPECT_GT(jacobian.col(5).norm(), 1.);
}

Cloud::ConstPtr place_scene(const gtsam::Pose3 & viewpoint)
{
  auto cloud = scene(viewpoint);
  for (int i = 0; i < 49; ++i) {
    for (int j = 0; j < 31; ++j) {
      if ((i < 32 && j < 14) || (i > 36 && j > 15)) {
        const gtsam::Point3 world{.25 * i - 8.0, .25 * j - 7.0, i > 36 ? 1.5 : 2.6};
        const auto p = viewpoint.transformTo(world);
        cloud->push_back(Point{float(p.x()), float(p.y()), float(p.z()), 0.0f});
      }
    }
  }
  return cloud;
}

Cloud::ConstPtr shared_scene(const gtsam::Pose3 & viewpoint, bool planar)
{
  auto cloud = pcl::make_shared<Cloud>();
  for (int i = 0; i < 70; ++i) {
    for (int j = 0; j < 62; ++j) {
      const double x = .4 * i - 13.7;
      const double y = .4 * j - 12.1;
      const auto add = [&](const gtsam::Point3 & point) {
          const auto p = viewpoint.transformTo(point);
          cloud->push_back({float(p.x()), float(p.y()), float(p.z())});
        };
      add({x, y, -1.2});
      if (!planar && j < 26) {
        add({x, 2.4, y + 13.5});
        add({-4.7, x, y + 13.5});
        if (i < 42) {
          add({x, -5.7, y + 13.5});
          add({5.2, x, y + 13.5});
        }
      }
    }
  }
  return cloud;
}

struct Track
{
  std::vector<Keyframe> keys;
  std::vector<gtsam::Pose3> poses;
  void add(double travel, const gtsam::Pose3 & odom, Cloud::ConstPtr cloud)
  {
    poses.push_back(odom);
    keys.push_back({static_cast<std::int64_t>(keys.size()) * 11'000'000'000LL, odom, cloud, travel});
  }
};

bool has_reason(const LoopClosure::Result & result, const std::string & reason)
{
  return std::any_of(result.attempts.begin(), result.attempts.end(),
    [&](const auto & attempt) {return attempt.reason == reason;});
}

LoopClosure::Result detect_shared_scene(bool planar, bool intersects = false)
{
  LoopClosure closure({});
  Track track;
  for (int i = 0; i < 4; ++i) {
    const auto viewpoint = pose(-6 + 4 * i, 13);
    track.add(4 * i, viewpoint, shared_scene(viewpoint, planar));
  }
  EXPECT_FALSE(closure.detect(track.keys, track.poses).constraint);
  const auto drift = pose(.22, -.18, .01);
  for (int i = 0; i < 4; ++i) {
    const auto viewpoint = pose(6 - 4 * i, intersects && i == 0 ? 11.5 : -13, 3.14);
    track.add(58 + 4 * i, drift * viewpoint, shared_scene(viewpoint, planar));
    track.keys.back().stamp_ns += 40'000'000'000LL;
  }
  return closure.detect(track.keys, track.poses);
}

TEST(LoopClosure, ConfirmsCommonGeometryFromSeparatedTraversals)
{
  const auto result = detect_shared_scene(false);
  ASSERT_FALSE(result.attempts.empty());
  ASSERT_TRUE(result.constraint) << result.attempts.back().reason;
  EXPECT_TRUE(result.constraint->provisional);
  EXPECT_TRUE(has_reason(result, "shared_submap_confirmed"));
  EXPECT_EQ(result.constraint->target, 3u);
  EXPECT_EQ(result.constraint->source, 7u);
  EXPECT_TRUE(result.constraint->relative_pose.equals(
      pose(6, 13).between(pose(-6, -13, 3.14)), 0.12));
}

TEST(LoopClosure, RejectsCommonGroundWithoutObservableTranslation)
{
  const auto result = detect_shared_scene(true);
  EXPECT_FALSE(result.constraint);
  ASSERT_FALSE(result.attempts.empty());
  EXPECT_TRUE(has_reason(result, "shared_submap_weak_observation")) << result.attempts.back().reason;
}

TEST(LoopClosure, LeavesIntersectingTraversalsToTheExistingRevisitSearch)
{
  const auto result = detect_shared_scene(false, true);
  EXPECT_FALSE(result.constraint);
  EXPECT_TRUE(std::none_of(result.attempts.begin(), result.attempts.end(), [](const auto & attempt) {
    return attempt.reason.starts_with("shared_submap_");
  }));
}

TEST(LoopClosure, VerifiesRevisitUsingGeometryBelowThePlaceRecognitionHeightBand)
{
  const LoopClosure closure({});
  Track track;
  const auto revisited = pose(.35, -.25, .06);
  track.add(0, pose(0, 0), scene(pose(0, 0), false, -5.));
  track.add(20, pose(20, 0), scene(pose(20, 0), false, -5.));
  track.add(65, pose(65, 0), scene(revisited, false, -5.));
  const auto result = closure.verify_revisit(track.keys, 0, 2, pose(.30, -.20, .04));
  ASSERT_TRUE(result.constraint) << result.attempts.front().reason;
  EXPECT_TRUE(result.constraint->relative_pose.equals(revisited, .06));
  EXPECT_GT(result.attempts.front().overlap, .75);
}

TEST(LoopClosure, RejectsInvalidRevisitAndGroundOnlyGeometry)
{
  const LoopClosure closure({});
  Track track;
  track.add(0, pose(0, 0), scene(pose(0, 0), true));
  track.add(20, pose(20, 0), scene(pose(0, 0), true));
  track.add(65, pose(65, 0), scene(pose(0, 0), true));
  const auto invalid = closure.verify_revisit(track.keys, 0, 1, {});
  EXPECT_FALSE(invalid.constraint);
  EXPECT_TRUE(has_reason(invalid, "invalid_revisit_proposal"));
  const auto planar = closure.verify_revisit(track.keys, 0, 2, {});
  EXPECT_FALSE(planar.constraint);
  EXPECT_TRUE(has_reason(planar, "weak_observation")) << planar.attempts.front().reason;
}

TEST(LoopClosure, ConfirmsRevisitAcrossConsecutiveScans)
{
  LoopClosure closure({});
  Track track;
  track.add(0, {}, scene({}));
  track.add(15, pose(20, 0), scene(pose(20, 0)));
  track.add(30, pose(0.45, 0.12, 0.09), scene(pose(0.15, 0, 0.05)));
  const auto first = closure.detect(track.keys, track.poses);
  EXPECT_TRUE(has_reason(first, "awaiting_reobservation"));
  EXPECT_FALSE(first.constraint);
  closure.accept({0, 2, pose(0.2, 0, 0), gtsam::Matrix66::Identity(), true});
  const auto actual = pose(0.7, 0.4, 0.13);
  track.add(31, pose(1.0, 0.52, 0.17), scene(actual));
  const auto second = closure.detect(track.keys, track.poses);
  ASSERT_TRUE(second.constraint);
  EXPECT_FALSE(second.constraint->provisional);
  EXPECT_EQ(second.constraint->target, 0u);
  EXPECT_EQ(second.constraint->source, 3u);
  EXPECT_TRUE(second.constraint->relative_pose.equals(actual, 0.12));
}

TEST(LoopClosure, ConfirmsReverseRevisitWithoutAnOdometryPositionCandidate)
{
  LoopClosure closure({});
  Track track;
  track.add(0, {}, place_scene({}));
  track.add(15, pose(20, 0), place_scene(pose(20, 0)));
  const auto drift = pose(38.0, 9.0, -3.1);
  const auto first = pose(0.2, -0.15, 3.1);
  track.add(40, drift * first, place_scene(first));
  const auto first_result = closure.detect(track.keys, track.poses);
  EXPECT_TRUE(has_reason(first_result, "awaiting_reobservation"));
  EXPECT_FALSE(first_result.constraint);
  const auto second = pose(1.3, -0.30, 3.1);
  track.add(41.2, drift * second, place_scene(second));
  const auto second_result = closure.detect(track.keys, track.poses);
  ASSERT_TRUE(second_result.constraint);
  EXPECT_EQ(second_result.constraint->target, 0u);
  EXPECT_EQ(second_result.constraint->source, 3u);
  EXPECT_TRUE(second_result.constraint->relative_pose.equals(second, 0.12));
}

TEST(LoopClosure, RejectsIndistinguishablePlacesOutsideTheOdometrySearchRadius)
{
  LoopClosure closure({});
  Track track;
  track.add(0, {}, place_scene({}));
  track.add(24, pose(24, 0), place_scene({}));
  track.add(43, pose(43, 0), pcl::make_shared<Cloud>());
  const auto drift = pose(70.0, 9.0, -3.1);
  const auto first = pose(0.2, -0.15, 3.1);
  track.add(75, drift * first, place_scene(first));
  const auto ambiguous = closure.detect(track.keys, track.poses);
  EXPECT_TRUE(has_reason(ambiguous, "ambiguous_candidate"));
  EXPECT_FALSE(ambiguous.constraint);
  const auto second = pose(1.3, -0.30, 3.1);
  track.add(76.2, drift * second, place_scene(second));
  const auto repeated = closure.detect(track.keys, track.poses);
  EXPECT_TRUE(has_reason(repeated, "ambiguous_candidate"));
  EXPECT_FALSE(repeated.constraint);
}

TEST(LoopClosure, RejectsLowOverlapAfterCandidateSearch)
{
  LoopClosure closure({});
  Track track;
  track.add(0, {}, scene({}));
  track.add(15, pose(20, 0), scene(pose(20, 0)));
  track.add(30, pose(0.2, 0), scene({}, false, 12.0));
  const auto result = closure.detect(track.keys, track.poses);
  EXPECT_TRUE(has_reason(result, "low_overlap"));
  EXPECT_FALSE(result.constraint);
}

TEST(LoopClosure, RejectsPlanarMatchWithWeakObservation)
{
  LoopClosure closure({});
  Track track;
  track.add(0, {}, scene({}, true));
  track.add(15, pose(20, 0), scene(pose(20, 0), true));
  track.add(30, {}, scene({}, true));
  const auto result = closure.detect(track.keys, track.poses);
  EXPECT_TRUE(has_reason(result, "weak_observation"));
  EXPECT_FALSE(result.constraint);
}

TEST(LoopClosure, RejectsAmbiguousFullRankMatchesInSeparateCorridors)
{
  LoopClosure closure({});
  Track track;
  track.add(0, pose(0, -0.7), scene({}));
  track.add(10, pose(0, 0.7), scene({}));
  track.add(27, pose(20, 0), scene(pose(20, 0)));
  track.add(40, pose(0, 0), scene({}));
  const auto result = closure.detect(track.keys, track.poses);
  const auto ambiguous = std::count_if(result.attempts.begin(), result.attempts.end(),
    [](const auto & attempt) {return attempt.reason == "ambiguous_candidate";});
  EXPECT_EQ(ambiguous, 2);
  EXPECT_FALSE(result.constraint);
}

}  // namespace
}  // namespace slam
