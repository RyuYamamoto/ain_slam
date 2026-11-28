// Copyright 2026 Ryu Yamamoto
// SPDX-License-Identifier: Apache-2.0

#include "odometry_internal.hpp"
#include "ain_core/point_to_plane.hpp"

#include <Eigen/QR>
#include <gtsam/linear/JacobianFactor.h>
#include <pcl/io/pcd_io.h>

#ifdef LIO_WITH_SMALL_GICP
#include <small_gicp/ann/kdtree_omp.hpp>
#include <small_gicp/registration/registration_helper.hpp>
#include <small_gicp/util/normal_estimation_omp.hpp>
#endif

#include <fstream>
#include <iostream>
#include <sys/resource.h>

namespace
{

using Clock = std::chrono::steady_clock;
constexpr int max_iterations = 24;

double elapsed_ms(Clock::time_point start)
{
  return std::chrono::duration<double, std::milli>(Clock::now() - start).count();
}

struct Result
{
  gtsam::Pose3 pose;
  bool converged;
  int rank;
};

Result align_point_to_plane(
  const PointCloud & source, const pcl::KdTreeFLANN<PointType> & target,
  gtsam::Pose3 pose, int threads)
{
  int rank = 0;
  const AinLio::LioConfig defaults{};
  for (int i = 0; i < max_iterations; ++i) {
    auto observation = lio::match_point_to_plane(source, target, pose,
      defaults.point_to_plane_min_information, defaults.point_to_plane_min_information_ratio,
      threads);
    rank = observation.rank();
    if (!rank) {
      break;
    }
    const auto directions = observation.directions;
    constexpr gtsam::Key key = 0;
    const lio::PointToPlaneFactor factor(key, observation);
    gtsam::Values values;
    values.insert(key, pose);
    const gtsam::JacobianFactor linearized(*factor.linearize(values));
    const gtsam::Matrix observed = linearized.getA() * directions;
    const gtsam::Vector6 step = directions * observed.colPivHouseholderQr().solve(linearized.getb());
    pose = pose.retract(step);
    if (step.head<3>().norm() < 0.00175 && step.tail<3>().norm() < 0.001) {
      return {pose, true, rank};
    }
  }
  return {pose, false, rank};
}

gtsam::Pose3 read_pose(const char * filename)
{
  std::ifstream input(filename);
  Eigen::Matrix4d matrix;
  for (int row = 0; row < 4; ++row) {
    for (int col = 0; col < 4; ++col) {
      if (!(input >> matrix(row, col))) {
        throw std::runtime_error("invalid pose matrix");
      }
    }
  }
  return gtsam::Pose3(matrix);
}

#ifdef LIO_WITH_SMALL_GICP
auto prepare_small_gicp(const PointCloud & cloud, int threads)
{
  auto points = std::make_shared<small_gicp::PointCloud>();
  points->resize(cloud.size());
  for (std::size_t i = 0; i < cloud.size(); ++i) {
    points->point(i) << cloud[i].getVector3fMap().cast<double>(), 1.0;
  }
  const auto tree = std::make_shared<small_gicp::KdTree<small_gicp::PointCloud>>(
    points, small_gicp::KdTreeBuilderOMP(threads));
  small_gicp::estimate_normals_covariances_omp(*points, *tree, 10, threads);
  return std::pair(points, tree);
}
#endif

}  // namespace

int main(int argc, char ** argv)
{
  if (argc != 8) {
    std::cerr << "usage: registration METHOD MAP.pcd SCAN.pcd INITIAL.txt REFERENCE.txt THREADS REPEATS\n";
    return 2;
  }
  try {
    const std::string method(argv[1]);
    const auto map = std::make_shared<PointCloud>();
    const auto scan = std::make_shared<PointCloud>();
    if (pcl::io::loadPCDFile(argv[2], *map) != 0 || pcl::io::loadPCDFile(argv[3], *scan) != 0 ||
      map->size() < 20 || scan->size() < 20)
    {
      throw std::runtime_error("invalid point cloud");
    }
    const auto initial = read_pose(argv[4]);
    const auto reference = read_pose(argv[5]);
    const int threads = std::stoi(argv[6]);
    const int repeats = std::stoi(argv[7]);
    if (threads < 1 || repeats < 1) {
      throw std::runtime_error("threads and repeats must be positive");
    }

    std::cout << "method,trial,target_ms,align_ms,translation_error_m,rotation_error_rad,"
      "converged,observability,process_peak_rss_kib\n";
    for (int trial = 0; trial < repeats; ++trial) {
      const auto prepare = Clock::now();
      double target_ms = 0.0;
      double align_ms = 0.0;
      Result result;
      if (method == "fast-vgicp") {
        AinLio::LioConfig config{};
        config.resolution = 0.5;
        config.max_correspondence_distance = 1.0;
        config.correspondence_randomness = 10;
        config.transformation_epsilon = 0.001;
        config.max_iteration = max_iterations;
        config.omp_num_thread = threads;
        auto registration = lio::prepare_registration(config, map);
        target_ms = elapsed_ms(prepare);
        const auto started = Clock::now();
        registration->setInputSource(scan);
        PointCloud aligned;
        registration->align(aligned, initial.matrix().cast<float>());
        align_ms = elapsed_ms(started);
        const auto pose = gtsam::Pose3(registration->getFinalTransformation().cast<double>());
        result = {pose, registration->hasConverged(),
          lio::registration_observable(registration->getFinalHessian(), pose.translation()) ? 6 : -1};
      } else if (method == "point-to-plane") {
        pcl::KdTreeFLANN<PointType> tree;
        tree.setInputCloud(map);
        target_ms = elapsed_ms(prepare);
        const auto started = Clock::now();
        result = align_point_to_plane(*scan, tree, initial, threads);
        align_ms = elapsed_ms(started);
#ifdef LIO_WITH_SMALL_GICP
      } else if (method == "small-gicp" || method == "small-vgicp" || method == "small-plane") {
        small_gicp::RegistrationSetting settings;
        const bool voxel = method == "small-vgicp";
        settings.type = voxel ? small_gicp::RegistrationSetting::VGICP :
          method == "small-plane" ? small_gicp::RegistrationSetting::PLANE_ICP :
          small_gicp::RegistrationSetting::GICP;
        settings.voxel_resolution = 0.5;
        settings.num_threads = threads;
        settings.max_iterations = max_iterations;
        const auto [target, tree] = prepare_small_gicp(*map, threads);
        const auto voxels = voxel ?
          small_gicp::create_gaussian_voxelmap(*target, settings.voxel_resolution) : nullptr;
        target_ms = elapsed_ms(prepare);
        const auto started = Clock::now();
        const auto source = prepare_small_gicp(*scan, threads).first;
        const Eigen::Isometry3d initial_guess(initial.matrix());
        const auto registered = voxel ? small_gicp::align(*voxels, *source, initial_guess, settings) :
          small_gicp::align(*target, *source, *tree, initial_guess, settings);
        align_ms = elapsed_ms(started);
        result = {gtsam::Pose3(registered.T_target_source.matrix()), registered.converged,
          static_cast<int>(registered.H.fullPivLu().rank())};
#endif
      } else {
        throw std::runtime_error("registration method unavailable");
      }
      const auto correction = lio::pose_correction(reference.matrix(), result.pose.matrix());
      rusage usage{};
      getrusage(RUSAGE_SELF, &usage);
      std::cout << method << ',' << trial << ',' << target_ms << ',' << align_ms << ','
        << correction.translation << ',' << correction.rotation << ',' << result.converged << ','
        << result.rank << ',' << usage.ru_maxrss << '\n';
    }
  } catch (const std::exception & error) {
    std::cerr << error.what() << '\n';
    return 1;
  }
}
