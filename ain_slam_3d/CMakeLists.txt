cmake_minimum_required(VERSION 3.16)
project(ain_slam_3d LANGUAGES C CXX)

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)
add_compile_options(-Wall -Wextra -Wpedantic)

find_package(ament_cmake REQUIRED)
find_package(ain_lio REQUIRED)
find_package(ain_core REQUIRED)
find_package(fast_gicp REQUIRED)
find_package(GTSAM REQUIRED CONFIG)
find_package(PCL REQUIRED COMPONENTS common kdtree registration filters)
find_package(OpenCV REQUIRED COMPONENTS core imgproc)
find_package(rclcpp REQUIRED)
find_package(geometry_msgs REQUIRED)
find_package(nav_msgs REQUIRED)
find_package(sensor_msgs REQUIRED)
find_package(pcl_conversions REQUIRED)
find_package(tf2_eigen REQUIRED)
find_package(tf2_ros REQUIRED)

add_library(slam_graph STATIC
  src/pose_graph.cpp src/gravity_factors.cpp src/gravity_observation.cpp
  src/loop_closure.cpp src/place_recognition.cpp src/global_map.cpp)
target_include_directories(slam_graph PUBLIC src)
ament_target_dependencies(slam_graph fast_gicp)
target_link_libraries(slam_graph
  ain_core::ain_core gtsam pcl_common pcl_kdtree pcl_registration pcl_filters opencv_core opencv_imgproc)

add_executable(ain_slam_3d src/ain_slam_3d_node.cpp)
ament_target_dependencies(ain_slam_3d
  ain_lio rclcpp geometry_msgs nav_msgs sensor_msgs pcl_conversions tf2_eigen tf2_ros)
target_link_libraries(ain_slam_3d slam_graph)
install(TARGETS ain_slam_3d DESTINATION lib/${PROJECT_NAME})
install(DIRECTORY config launch rviz DESTINATION share/${PROJECT_NAME})

if(BUILD_TESTING)
  find_package(ament_cmake_gtest REQUIRED)
  find_package(ament_cmake_ros REQUIRED)
  foreach(test_name test_pose_graph test_loop_closure test_global_map test_gravity_observation)
    ament_add_gtest(${test_name} test/${test_name}.cpp)
    target_link_libraries(${test_name} slam_graph)
  endforeach()
  ament_add_ros_isolated_pytest_test(test_lio_gravity test/test_lio_gravity.py
    ENV "SLAM_EXECUTABLE=$<TARGET_FILE:ain_slam_3d>")
endif()

ament_package()
