cmake_minimum_required(VERSION 3.28)
project(CppOpt)

find_package(Eigen3 REQUIRED NO_MODULE)
find_package(spdlog REQUIRED)
find_package(BLAS REQUIRED)
find_package(LAPACK REQUIRED)
find_package(OpenMP REQUIRED)

option(BUILD_TESTS "Build the tests directory" ON)

set(CMAKE_CXX_FLAGS_RELEASE "")

add_library(cppopt_sym)
target_compile_features(cppopt_sym PUBLIC cxx_std_17)
target_link_libraries(cppopt_sym
  PUBLIC
    Eigen3::Eigen
    BLAS::BLAS
    LAPACK::LAPACK
    OpenMP::OpenMP_CXX
  PRIVATE
    spdlog::spdlog
)
target_compile_definitions(cppopt_sym
  PUBLIC
    "EIGEN_NO_AUTOMATIC_RESIZING"
    "EIGEN_USE_BLAS"
    "EIGEN_USE_LAPACKE"
    "NDEBUG"
)
target_compile_options(cppopt_sym
  PUBLIC "-g" "-O3" "-ffast-math" "-march=native"
)
target_link_options(cppopt_sym
  PUBLIC "-llapacke"
)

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
