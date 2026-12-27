cmake_minimum_required(VERSION 3.12)
project(standalone_lio LANGUAGES CXX)

find_package(ain_lio_core REQUIRED CONFIG)

add_executable(standalone_lio main.cpp)
target_link_libraries(standalone_lio PRIVATE ain_lio::core)
