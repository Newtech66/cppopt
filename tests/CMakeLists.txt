function(add_test arg1)
  add_executable(${arg1})
  target_compile_features(${arg1} PRIVATE cxx_std_17)
  target_link_libraries(${arg1}
    PRIVATE
      Eigen3::Eigen
      cppopt_sym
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
add_test(example_5)
add_test(example_6)
add_test(example_7)
add_test(example_8)
add_test(example_9)
add_test(example_10)
add_test(example_11)