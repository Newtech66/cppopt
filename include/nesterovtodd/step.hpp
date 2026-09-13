#ifndef NESTEROV_TODD_STEP_HEADER
#define NESTEROV_TODD_STEP_HEADER

#include "product_cone.hpp"
#include <core/iterate.hpp>
#include <core/lss.hpp>
#include <core/problem_mats.hpp>

namespace sym {
  void step(Iterate& w, const ProblemMats& pmats, ProductCone& pcone,
            core::LSS& lss, int n_primal, int n_lincon, int n_conic);
} // namespace sym

#endif /*NESTEROV_TODD_STEP_HEADER*/
