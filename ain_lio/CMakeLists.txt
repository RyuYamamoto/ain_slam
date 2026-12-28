cmake_minimum_required(VERSION 3.12)
project(ain_lio)

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)

if(CMAKE_COMPILER_IS_GNUCXX OR CMAKE_CXX_COMPILER_ID MATCHES "Clang")
  add_compile_options(-Wall -Wextra -Wpedantic)
endif()

find_package(Eigen3 REQUIRED CONFIG)
find_package(PCL REQUIRED COMPONENTS common filters registration)
find_package(TBB REQUIRED)
find_package(OpenMP REQUIRED COMPONENTS CXX)
find_package(GTSAM REQUIRED CONFIG)
find_package(GTSAM_UNSTABLE REQUIRED CONFIG)
find_package(Sophus REQUIRED CONFIG)
find_package(ament_cmake_auto REQUIRED)
ament_auto_find_build_dependencies()
find_package(rosidl_default_generators REQUIRED)
rosidl_generate_interfaces(${PROJECT_NAME}
  "msg/LioScan.msg"
  DEPENDENCIES std_msgs geometry_msgs sensor_msgs
)
rosidl_get_typesupport_target(lio_typesupport ${PROJECT_NAME} rosidl_typesupport_cpp)
ament_export_dependencies(rosidl_default_runtime)

add_library(ain_lio_internal INTERFACE)
target_include_directories(ain_lio_internal SYSTEM INTERFACE ${fast_gicp_INCLUDE_DIRS})
target_link_libraries(ain_lio_internal INTERFACE
  ain_core::ain_core ${fast_gicp_LIBRARIES} pcl_filters pcl_registration
  TBB::tbb OpenMP::OpenMP_CXX gtsam gtsam_unstable Sophus::Sophus)

add_library(ain_lio_core SHARED
  src/ain_lio.cpp
  src/optimization.cpp
  src/map_manager.cpp
)
set_target_properties(ain_lio_core PROPERTIES EXPORT_NAME core)
target_compile_features(ain_lio_core PUBLIC cxx_std_20)
target_include_directories(ain_lio_core PUBLIC
  "$<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/include>"
  "$<INSTALL_INTERFACE:include>")
target_link_libraries(ain_lio_core
  PUBLIC Eigen3::Eigen pcl_common
  PRIVATE ain_lio_internal)

install(TARGETS ain_lio_core EXPORT ain_lio_coreTargets LIBRARY DESTINATION lib)
install(EXPORT ain_lio_coreTargets NAMESPACE ain_lio:: DESTINATION lib/cmake/ain_lio_core)
install(FILES cmake/ain_lio_coreConfig.cmake DESTINATION lib/cmake/ain_lio_core)
ament_export_libraries(ain_lio_core)

ament_auto_add_library(ain_lio_component SHARED src/ain_lio_node.cpp)
set_target_properties(ain_lio_component PROPERTIES OUTPUT_NAME ${PROJECT_NAME})

rclcpp_components_register_node(ain_lio_component
  PLUGIN "AinLioNode"
  EXECUTABLE lidar_inertial_odometry_node
  EXECUTOR MultiThreadedExecutor
)

target_link_libraries(ain_lio_component ain_lio_core pcl_filters "${lio_typesupport}")

if(BUILD_TESTING)
  find_package(ament_cmake_gtest REQUIRED)
  find_package(ament_cmake_pytest REQUIRED)
  find_package(ament_cmake_ros REQUIRED)
  ament_add_pytest_test(test_compare_replays test/test_compare_replays.py
    APPEND_ENV PYTHONPATH=${CMAKE_CURRENT_SOURCE_DIR}/benchmark)
  ament_add_pytest_test(test_heading_transfer test/test_heading_transfer.py
    APPEND_ENV PYTHONPATH=${CMAKE_CURRENT_SOURCE_DIR}/benchmark)
  ament_add_gtest(test_lidar_inertial_odometry test/test_lidar_inertial_odometry.cpp)
  target_include_directories(test_lidar_inertial_odometry PRIVATE src)
  target_link_libraries(test_lidar_inertial_odometry ain_lio_core ain_lio_internal)

  ament_add_ros_isolated_gtest(test_lidar_inertial_odometry_node
    test/test_lidar_inertial_odometry_node.cpp)
  target_compile_definitions(test_lidar_inertial_odometry_node PRIVATE
    LIO_CONFIG_PATH="${CMAKE_CURRENT_SOURCE_DIR}/config/lidar_inertial_odometry.params.yaml")
  target_link_libraries(test_lidar_inertial_odometry_node ain_lio_component)
endif()

option(BUILD_REGISTRATION_BENCHMARK "Build the fixed-input registration benchmark" OFF)
if(BUILD_REGISTRATION_BENCHMARK)
  find_package(PCL REQUIRED COMPONENTS io)
  find_package(small_gicp QUIET CONFIG)
  add_executable(lio_registration_benchmark benchmark/registration.cpp)
  target_include_directories(lio_registration_benchmark PRIVATE src)
  target_link_libraries(lio_registration_benchmark ain_lio_core ain_lio_internal pcl_io)
  if(small_gicp_FOUND)
    target_compile_definitions(lio_registration_benchmark PRIVATE LIO_WITH_SMALL_GICP)
    target_link_libraries(lio_registration_benchmark small_gicp::small_gicp)
  endif()
endif()

ament_auto_package(INSTALL_TO_SHARE launch rviz config)
