cmake_minimum_required(VERSION 3.28)
project(CppOptExamples)

find_package(Eigen3 REQUIRED NO_MODULE)

function(add_test arg1)
  add_executable(${arg1})
  target_compile_features(${arg1} PRIVATE cxx_std_17)
  target_include_directories(${arg1} PRIVATE "../install/include")
  target_link_directories(${arg1} PRIVATE "../install/lib")
  target_link_libraries(${arg1}
    PRIVATE
      Eigen3::Eigen
      cppopt_nesterov_todd
      cppopt_common
  )
  target_sources(${arg1}
    PRIVATE
      ${arg1}.cpp
  )
endfunction()

add_test(example_1)
add_test(example_2)
add_test(example_3)
add_test(example_4)
add_test(tens_to_mat_test)
add_test(mat_to_tens_test)