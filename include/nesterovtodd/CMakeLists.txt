target_sources(cppopt_nesterov_todd
  PRIVATE
    FILE_SET common_headers_pub
    TYPE HEADERS
  
  PRIVATE
    FILE_SET common_headers_pri
    TYPE HEADERS

  PRIVATE
  FILE_SET nesterov_todd_headers_pri
  TYPE HEADERS
  BASE_DIRS ../
  FILES
    cone.hpp
    product_cone.hpp
    psd_cone.hpp
    step.hpp

  INTERFACE
  FILE_SET nesterov_todd_headers_int
  TYPE HEADERS
  BASE_DIRS ../
  FILES
    solve.hpp
)
