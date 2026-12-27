cmake_minimum_required(VERSION 3.12)
project(ain_core LANGUAGES CXX)

find_package(ament_cmake REQUIRED)
find_package(Eigen3 REQUIRED CONFIG)
find_package(GTSAM REQUIRED CONFIG)
find_package(OpenMP REQUIRED COMPONENTS CXX)
find_package(PCL REQUIRED COMPONENTS common kdtree)
find_package(flann REQUIRED CONFIG)

add_library(${PROJECT_NAME} SHARED
  src/fixed_lag_smoother.cpp
  src/point_to_plane.cpp
  src/point_to_plane_index.cpp
)
target_compile_features(${PROJECT_NAME} PUBLIC cxx_std_17 PRIVATE cxx_std_20)
set_target_properties(${PROJECT_NAME} PROPERTIES CXX_EXTENSIONS OFF)
if(CMAKE_CXX_COMPILER_ID MATCHES "GNU|Clang")
  target_compile_options(${PROJECT_NAME} PRIVATE -Wall -Wextra -Wpedantic)
endif()
target_include_directories(${PROJECT_NAME} PUBLIC
  "$<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/include>"
  "$<INSTALL_INTERFACE:include/${PROJECT_NAME}>"
)
target_link_libraries(${PROJECT_NAME}
  PUBLIC Eigen3::Eigen gtsam pcl_common pcl_kdtree
  PRIVATE OpenMP::OpenMP_CXX flann::flann_cpp
)

install(DIRECTORY include/ DESTINATION include/${PROJECT_NAME})
install(TARGETS ${PROJECT_NAME} EXPORT export_${PROJECT_NAME}
  ARCHIVE DESTINATION lib
  LIBRARY DESTINATION lib
  RUNTIME DESTINATION bin
)
ament_export_targets(export_${PROJECT_NAME} HAS_LIBRARY_TARGET)
ament_export_dependencies(Eigen3 GTSAM PCL)
ament_package()
