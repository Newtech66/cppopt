cmake_minimum_required(VERSION 3.28)
project(CppOptExamples)

find_package(Eigen3 REQUIRED NO_MODULE)

add_executable(max_cut)
target_compile_features(max_cut PRIVATE cxx_std_17)
target_include_directories(max_cut PRIVATE "../install/include")
target_link_directories(max_cut PRIVATE "../install/lib")
target_link_libraries(max_cut
  PRIVATE
    Eigen3::Eigen
    cppopt_nesterov_todd
    cppopt_common
)
target_sources(max_cut
  PRIVATE
    max_cut.cpp
)
