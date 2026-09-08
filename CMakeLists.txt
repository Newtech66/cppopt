cmake_minimum_required(VERSION 3.28)
project(CppOpt)

find_package(Eigen3 REQUIRED NO_MODULE)

option(BUILD_SHARED_LIBS "Build as shared libraries" ON)

add_library(cppopt_common)
target_compile_features(cppopt_common PUBLIC cxx_std_17)
target_link_libraries(cppopt_common PUBLIC Eigen3::Eigen)
target_compile_definitions(cppopt_common PRIVATE "EIGEN_NO_AUTOMATIC_RESIZING")

add_library(cppopt_nesterov_todd)
target_compile_features(cppopt_nesterov_todd PUBLIC cxx_std_17)
target_link_libraries(cppopt_nesterov_todd
  PUBLIC
    Eigen3::Eigen
    cppopt_common
)
target_compile_definitions(cppopt_common PRIVATE "EIGEN_NO_AUTOMATIC_RESIZING")

add_subdirectory(include)
add_subdirectory(src)

install(
  TARGETS cppopt_common cppopt_nesterov_todd
  FILE_SET common_headers_pub
  FILE_SET nesterov_todd_headers_int
)
