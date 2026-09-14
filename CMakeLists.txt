cmake_minimum_required(VERSION 3.28)
project(CppOpt)

find_package(Eigen3 REQUIRED NO_MODULE)
find_package(spdlog REQUIRED)

set(CMAKE_CXX_FLAGS_DEBUG "-g -O2")
set(CMAKE_CXX_FLAGS_RELEASE "-O2 -DNDEBUG")

option(BUILD_TESTS "Build the tests directory" ON)

add_library(cppopt_sym)
target_compile_features(cppopt_sym PUBLIC cxx_std_17)
target_link_libraries(cppopt_sym
  PUBLIC
    Eigen3::Eigen
  PRIVATE
    spdlog::spdlog
)
target_compile_definitions(cppopt_sym PRIVATE "EIGEN_NO_AUTOMATIC_RESIZING")

add_subdirectory(include)
add_subdirectory(src)

if(BUILD_TESTS)
  add_subdirectory(tests)
endif()

install(
  TARGETS cppopt_sym
  FILE_SET core_public_headers
  FILE_SET sym_public_headers
)
