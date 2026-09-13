target_sources(cppopt_common
  PRIVATE
  FILE_SET common_headers_pri
  TYPE HEADERS
  FILES
    stepper_funcs.hpp
    primal_dual_vars.hpp
    problem_mats.hpp

  PUBLIC
  FILE_SET common_headers_pub
  TYPE HEADERS
  FILES
    cone_specifications.hpp
    conversions.hpp
    iterate.hpp
    problem_description.hpp
    solution.hpp
)

add_subdirectory(nesterov_todd)
