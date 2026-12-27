// Copyright 2026 Ryu Yamamoto
// SPDX-License-Identifier: Apache-2.0

#include <lidar_inertial_odometry/lidar_inertial_odometry.hpp>

#include <chrono>
#include <iostream>
#include <memory>
#include <numbers>
#include <semaphore>
#include <utility>
#include <vector>

int main()
{
  AinLio::LioConfig config{};
  config.voxel_map_resolution = 0.05;
  config.max_submap_size = 2;
  config.translation_threshold = 1.0;
  config.rotation_threshold = std::numbers::pi / 4.0;
  config.omp_num_thread = 1;
  config.gravity = 9.80665;
  config.imu_calibration_time = 0.04;
  config.smoother_type = AinLio::SmootherType::FixedLag;

  std::counting_semaphore<> ready(0);
  AinLio lio(config, true, false, {}, [&ready] {ready.release();});
  lio.set_scan_voxel_size(0.05);
  lio.set_crop_area({-1, -1, -1, 1}, {1, 1, 1, 1});

  PointCloud corner;
  for (int i = -6; i <= 6; ++i) {
    for (int j = -6; j <= 6; ++j) {
      const float x = 0.16f * i;
      const float y = 0.16f * j;
      corner.emplace_back(3.f, x, y, 1.f);
      corner.emplace_back(x, 3.f, y, 1.f);
      corner.emplace_back(x, y, 3.f, 1.f);
    }
  }

  for (int scan = 0; scan < 3; ++scan) {
    const auto stamp_ns = 100'000'000'000LL + scan * 100'000'000LL;
    std::vector<double> offsets(corner.size());
    for (std::size_t i = 0; i < offsets.size(); ++i) {
      offsets[i] = 0.05 * i / offsets.size();
    }
    lio.insert_points({stamp_ns, std::move(offsets), std::make_unique<PointCloud>(corner)});
    for (int sample = -3; sample <= 6; ++sample) {
      const double stamp = (stamp_ns + sample * 10'000'000LL) * 1e-9;
      lio.insert_imu({stamp, {0.0, 0.0, config.gravity}, Eigen::Vector3d::Zero()});
    }
  }

  const auto deadline = std::chrono::steady_clock::now() + std::chrono::seconds(5);
  while (ready.try_acquire_until(deadline)) {
    if (const auto result = lio.process()) {
      std::cout << result->stamp_ns << " ns\n" << result->pose << '\n';
      return result->pose.allFinite() && !result->imu_only ? 0 : 1;
    }
  }
  std::cerr << "No pose received before the deadline\n";
  return 1;
}
