target_sources(cppopt_common
  PRIVATE
  FILE_SET common_headers_pri
  TYPE HEADERS
  BASE_DIRS ../
  FILES
    problem_mats.hpp
    stepper_funcs.hpp

  PUBLIC
  FILE_SET common_headers_pub
  TYPE HEADERS
  BASE_DIRS ../
  FILES
    cone_specifications.hpp
    conversions.hpp
    iterate.hpp
    problem_description.hpp
)
