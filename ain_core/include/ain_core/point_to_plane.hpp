// Copyright 2026 Ryu Yamamoto
// SPDX-License-Identifier: Apache-2.0

#ifndef AIN_CORE__POINT_TO_PLANE_HPP_
#define AIN_CORE__POINT_TO_PLANE_HPP_

#include <gtsam/geometry/Pose3.h>
#include <gtsam/nonlinear/NonlinearFactor.h>
#include <pcl/kdtree/kdtree_flann.h>
#include <pcl/point_types.h>

#include <array>
#include <memory>
#include <optional>
#include <vector>

namespace lio
{

struct PointToPlaneResidual
{
  gtsam::Point3 point;
  gtsam::Point3 center;
  gtsam::Vector3 normal;
  double weight;
};

struct WallHeadingObservation
{
  gtsam::Vector3 tangent_in_scan;
  gtsam::Vector3 normal_in_map;
};

struct PointToPlaneObservation
{
  gtsam::Pose3 reference;
  std::vector<PointToPlaneResidual> residuals;
  gtsam::Matrix directions;
  gtsam::Vector6 eigenvalues{gtsam::Vector6::Zero()};
  double min_information;
  gtsam::Matrix33 translation_information{gtsam::Matrix33::Zero()};
  gtsam::Vector3 translation_information_ratios{gtsam::Vector3::Zero()};
  std::optional<WallHeadingObservation> wall_heading{};

  Eigen::Index rank() const {return directions.cols();}
  std::optional<gtsam::Pose3> reassociation_pose() const;
  void restrict_directions(const gtsam::Pose3 & pose);
};

class PointToPlaneIndex
{
public:
  using Cloud = pcl::PointCloud<pcl::PointXYZI>;
  explicit PointToPlaneIndex(const Cloud::Ptr & cloud);
  ~PointToPlaneIndex();
  const Cloud::ConstPtr & getInputCloud() const {return cloud_;}

  class Scan;

  class Search
  {
  public:
    explicit Search(const PointToPlaneIndex & target);
    ~Search();
    std::size_t nearest_five(const pcl::PointXYZI & point);
    std::optional<float> nearest_five_with_bound(const pcl::PointXYZI & point);
    std::array<std::size_t, 5> indices;
    std::array<float, 5> distances;

  private:
    struct Workspace;
    const PointToPlaneIndex & target_;
    std::unique_ptr<Workspace> workspace_;
  };

private:
  struct Tree;
  Cloud::ConstPtr cloud_;
  std::unique_ptr<Tree> tree_;
};

class PointToPlaneIndex::Scan
{
public:
  Scan(const Cloud & source, const PointToPlaneIndex & target);
  ~Scan();
  PointToPlaneObservation match(
    const gtsam::Pose3 & reference, double min_information, double min_information_ratio,
    int threads, bool balance_support);

private:
  struct Neighborhood;
  const Cloud & source_;
  const PointToPlaneIndex & target_;
  std::vector<Neighborhood> neighborhoods_;
};

PointToPlaneObservation match_point_to_plane(
  const pcl::PointCloud<pcl::PointXYZI> & source, const PointToPlaneIndex & target,
  const gtsam::Pose3 & reference, double min_information, double min_information_ratio,
  int threads, bool balance_support = false);

// The target tree must already have an input cloud.
PointToPlaneObservation match_point_to_plane(
  const pcl::PointCloud<pcl::PointXYZI> & source,
  const pcl::KdTreeFLANN<pcl::PointXYZI> & target,
  const gtsam::Pose3 & reference, double min_information, double min_information_ratio,
  int threads, bool balance_support = false);

class PointToPlaneFactor : public gtsam::NoiseModelFactor1<gtsam::Pose3>
{
public:
  PointToPlaneFactor(gtsam::Key key, const PointToPlaneObservation & observation);
  gtsam::Matrix observed_jacobian(
    const gtsam::Pose3 & pose, double min_information, double min_information_ratio) const;
  gtsam::Vector evaluateError(
    const gtsam::Pose3 & pose, boost::optional<gtsam::Matrix &> jacobian = boost::none) const override;

private:
  gtsam::Pose3 projected_pose(
    const gtsam::Pose3 & pose, gtsam::Matrix66 * derivative) const;
  gtsam::Pose3 reference_;
  bool projected_;
  gtsam::Matrix66 projection_;
  gtsam::Matrix coefficients_;
  std::optional<WallHeadingObservation> wall_heading_;
  std::optional<gtsam::Matrix66> wall_projection_;
};

}  // namespace lio

#endif
