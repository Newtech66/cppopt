target_sources(cppopt_common
  PRIVATE
  FILE_SET common_headers_pri
  TYPE HEADERS
  BASE_DIRS ../
  FILES
    stepper_funcs.hpp

  PUBLIC
  FILE_SET common_headers_pub
  TYPE HEADERS
  BASE_DIRS ../
  FILES
    cone_specifications.hpp
    conversions.hpp
    iterate.hpp
    solution.hpp
    problem_description.hpp
    problem_mats.hpp
)
