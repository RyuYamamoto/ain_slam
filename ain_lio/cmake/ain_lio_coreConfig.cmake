include(CMakeFindDependencyMacro)
find_dependency(Eigen3 CONFIG)
find_dependency(PCL COMPONENTS common)
include("${CMAKE_CURRENT_LIST_DIR}/ain_lio_coreTargets.cmake")
