// SPDX-License-Identifier: Apache-2.0

#include "place_recognition.hpp"

#include <opencv2/imgproc.hpp>
#include <pcl/filters/voxel_grid.h>

#include <algorithm>
#include <array>
#include <cmath>
#include <limits>
#include <numbers>

namespace slam
{
namespace
{

constexpr int grid_side = 128;
constexpr int fft_side = 192;
constexpr float cell = 0.4f;
constexpr float half_grid = grid_side / 2.0f;
constexpr int rings = 27;
constexpr int angles = 72;
constexpr int harmonics = 5;
constexpr double angle_step = std::numbers::pi / angles;
constexpr double submap_length = 6.0;
constexpr std::size_t submap_keys = 7;
constexpr int max_shift = 25;

bool structural(const Eigen::Vector3f & point)
{
  return point.z() >= 0.55f && point.z() <= 5.0f &&
         point.head<2>().squaredNorm() <= 22.0f * 22.0f;
}

cv::Mat polar_spectrum(const cv::Mat & image)
{
  cv::Mat complex, channels[2], amplitude;
  cv::dft(image, complex, cv::DFT_COMPLEX_OUTPUT);
  cv::split(complex, channels);
  cv::magnitude(channels[0], channels[1], amplitude);
  cv::Mat polar(rings, angles, CV_32F);
  constexpr auto offset = grid_side / 2;
  const auto at = [&](int x, int y) {
      return amplitude.at<float>((y + offset) % grid_side, (x + offset) % grid_side);
    };
  const float scale = std::max(1.0f, amplitude.at<float>(0, 0));
  for (int a = 0; a < angles; ++a) {
    const auto c = std::cos(a * angle_step);
    const auto s = std::sin(a * angle_step);
    for (int r = 1; r <= rings; ++r) {
      const auto x = offset + r * c;
      const auto y = offset + r * s;
      const int i = std::floor(x);
      const int j = std::floor(y);
      const auto u = x - i;
      const auto v = y - j;
      polar.at<float>(r - 1, a) = std::lerp(
        std::lerp(at(i, j), at(i + 1, j), u),
        std::lerp(at(i, j + 1), at(i + 1, j + 1), u), v) / scale;
    }
  }
  return polar;
}

cv::Mat translation_spectrum(const cv::Mat & image)
{
  cv::Mat padded = cv::Mat::zeros(fft_side, fft_side, CV_32F);
  image.copyTo(padded(cv::Rect(0, 0, grid_side, grid_side)));
  cv::Mat spectrum;
  cv::dft(padded, spectrum);
  return spectrum;
}

std::array<int, 3> yaw_modes(const cv::Mat & source, const cv::Mat & target)
{
  cv::Mat product, summed, correlation;
  cv::mulSpectrums(target, source, product, cv::DFT_ROWS, true);
  cv::reduce(product, summed, 0, cv::REDUCE_SUM);
  cv::idft(summed, correlation, cv::DFT_REAL_OUTPUT);
  auto * scores = correlation.ptr<float>();
  std::array<int, 3> modes{};
  for (auto & mode : modes) {
    mode = std::max_element(scores, scores + angles) - scores;
    for (int a = -3; a <= 3; ++a) {
      scores[(mode + a + angles) % angles] = -std::numeric_limits<float>::infinity();
    }
  }
  return modes;
}

}  // namespace

void PlaceRecognition::add_keyframes(const std::vector<Keyframe> & keys)
{
  while (places_.size() < keys.size()) {
    const auto key = places_.size();
    auto begin = key;
    while (begin > 0 && key - begin + 1 < submap_keys &&
      keys[key].distance - keys[begin - 1].distance < submap_length)
    {
      --begin;
    }
    const auto & anchor = keys[key].odom_pose;
    const auto & center = keys[(begin + key) / 2].odom_pose.translation();
    const gtsam::Pose3 level(gtsam::Rot3::Yaw(anchor.rotation().yaw()), center);
    cv::Mat image = cv::Mat::zeros(grid_side, grid_side, CV_32F);
    for (auto i = begin; i <= key; ++i) {
      const Eigen::Matrix4f to_level = level.between(keys[i].odom_pose).matrix().cast<float>();
      for (const auto & pt : *keys[i].cloud) {
        const auto p = (to_level.topLeftCorner<3, 3>() * pt.getVector3fMap() +
          to_level.topRightCorner<3, 1>()).eval();
        if (!structural(p)) {
          continue;
        }
        const auto x = std::lround(p.x() / cell + half_grid);
        const auto y = std::lround(p.y() / cell + half_grid);
        image.at<float>(y, x) = 1.0f;
      }
    }
    if (cv::countNonZero(image) < 100) {
      places_.push_back({begin, level, {}, {}, {}});
      continue;
    }
    cv::GaussianBlur(image, image, {0, 0}, 0.65);
    cv::Mat angular;
    cv::dft(polar_spectrum(image), angular, cv::DFT_ROWS | cv::DFT_COMPLEX_OUTPUT);
    Eigen::VectorXf descriptor(rings * harmonics);
    for (int r = 0; r < rings; ++r) {
      for (int h = 0; h < harmonics; ++h) {
        const auto v = angular.at<cv::Vec2f>(r, h);
        descriptor[r * harmonics + h] = std::sqrt(std::hypot(v[0], v[1]) / angles);
      }
      angular.at<cv::Vec2f>(r, 0) = cv::Vec2f{};
    }
    image.convertTo(image, CV_8U, 255.0);
    places_.push_back({begin, level, std::move(image), std::move(angular), std::move(descriptor)});
  }
}

std::vector<PlaceRecognition::Candidate> PlaceRecognition::find(
  const std::vector<Keyframe> & keys, const std::vector<std::size_t> & eligible) const
{
  const auto source_key = keys.size() - 1;
  const auto & source = places_[source_key];
  if (source.image.empty()) {
    return {};
  }
  std::vector<std::pair<float, std::size_t>> ranked;
  for (auto i : eligible) {
    if (!places_[i].image.empty()) {
      ranked.emplace_back((source.descriptor - places_[i].descriptor).squaredNorm(), i);
    }
  }
  std::sort(ranked.begin(), ranked.end());
  std::vector<std::size_t> selected;
  std::array<cv::Mat, 2 * angles> spectra, rotated_images;
  cv::Mat src;
  source.image.convertTo(src, CV_32F);
  const cv::Point2f center(half_grid, half_grid);
  std::vector<Candidate> result;
  for (const auto & [distance, i] : ranked) {
    if (std::any_of(selected.begin(), selected.end(), [&](const auto other) {
        return std::abs(keys[i].distance - keys[other].distance) < 4.0;
      }))
    {
      continue;
    }
    selected.push_back(i);
    const auto & target = places_[i];
    cv::Mat dst;
    target.image.convertTo(dst, CV_32F);
    const auto dst_spectrum = translation_spectrum(dst);
    for (const auto mode : yaw_modes(source.spectrum, target.spectrum)) {
      for (const int angle : {mode, mode + angles}) {
        const auto yaw = angle * angle_step;
        if (spectra[angle].empty()) {
          const auto matrix = cv::getRotationMatrix2D(center, -180.0 * yaw / std::numbers::pi, 1.0);
          cv::warpAffine(src, rotated_images[angle], matrix, src.size());
          spectra[angle] = translation_spectrum(rotated_images[angle]);
        }
        cv::Mat product, correlation;
        cv::mulSpectrums(dst_spectrum, spectra[angle], product, 0, true);
        cv::idft(product, correlation, cv::DFT_SCALE | cv::DFT_REAL_OUTPUT);
        const auto normalizer = cv::norm(dst) * cv::norm(rotated_images[angle]);
        for (int peak = 0; peak < 2; ++peak) {
          auto best = 0.48 * normalizer;
          int dx = 0;
          int dy = 0;
          for (int y = -max_shift; y <= max_shift; ++y) {
            const auto * row = correlation.ptr<float>((y + fft_side) % fft_side);
            for (int x = -max_shift; x <= max_shift; ++x) {
              const auto value = row[(x + fft_side) % fft_side];
              if (value > best) {
                best = value;
                dx = x;
                dy = y;
              }
            }
          }
          if (best <= 0.48 * normalizer) {
            break;
          }
          const gtsam::Pose3 coarse(gtsam::Rot3::Yaw(yaw), {dx * cell, dy * cell, 0.0});
          result.push_back({
            i, keys[i].odom_pose.between(target.odom_pose) * coarse *
            source.odom_pose.between(keys[source_key].odom_pose), best / normalizer});
          for (int y = dy - 5; y <= dy + 5; ++y) {
            for (int x = dx - 5; x <= dx + 5; ++x) {
              correlation.at<float>((y + fft_side) % fft_side, (x + fft_side) % fft_side) = 0.0f;
            }
          }
        }
      }
    }
    if (selected.size() == 6) {
      break;
    }
  }
  std::sort(result.begin(), result.end(), [](const auto & a, const auto & b) {
    return a.correlation > b.correlation;
  });
  return result;
}

Cloud::Ptr PlaceRecognition::submap(const std::vector<Keyframe> & keys, std::size_t key) const
{
  auto cloud = pcl::make_shared<Cloud>();
  const auto & place = places_[key];
  const Eigen::Matrix4f to_key = keys[key].odom_pose.between(place.odom_pose).matrix().cast<float>();
  for (auto i = place.begin; i <= key; ++i) {
    const Eigen::Matrix4f to_level =
      place.odom_pose.between(keys[i].odom_pose).matrix().cast<float>();
    for (auto pt : *keys[i].cloud) {
      const Eigen::Vector3f p = to_level.topLeftCorner<3, 3>() * pt.getVector3fMap() +
        to_level.topRightCorner<3, 1>();
      if (structural(p)) {
        pt.getVector3fMap() = to_key.topLeftCorner<3, 3>() * p + to_key.topRightCorner<3, 1>();
        cloud->push_back(pt);
      }
    }
  }
  auto filtered = pcl::make_shared<Cloud>();
  pcl::VoxelGrid<Point> voxel;
  voxel.setInputCloud(cloud);
  voxel.setLeafSize(0.3f, 0.3f, 0.3f);
  voxel.filter(*filtered);
  return filtered;
}

}  // namespace slam
