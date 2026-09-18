target_sources(cppopt_sym
  PRIVATE
  FILE_SET core_private_headers
  TYPE HEADERS
  FILES
    core/cone.hpp
    core/lss.hpp
    core/primal_dual_vars.hpp
    core/problem_mats.hpp
    core/utilities.hpp

  PUBLIC
  FILE_SET core_public_headers
  TYPE HEADERS
  FILES
    core/cone_data.hpp
    core/conversions.hpp
    core/iterate.hpp
    core/problem_description.hpp
    core/solution.hpp

  PRIVATE
  FILE_SET sym_private_headers
  TYPE HEADERS
  FILES
    nesterovtodd/cone.hpp
    nesterovtodd/product_cone.hpp
    nesterovtodd/psd_cone.hpp
    nesterovtodd/step.hpp

  PUBLIC
  FILE_SET sym_public_headers
  TYPE HEADERS
  FILES
    nesterovtodd/solve.hpp
)
