#ifndef NESTEROV_TODD_STEP_HEADER
#define NESTEROV_TODD_STEP_HEADER

#include "product_cone.hpp"
#include <core/iterate.hpp>
#include <core/problem_mats.hpp>
#include <lss/lss_basic.hpp>
#include <lss/lss_no_lincon.hpp>

namespace sym {
  void step(Iterate& w, const ProblemMats& pmats, ProductCone& pcone,
            core::LSSBasic& lss, int n_primal, int n_lincon, int n_conic);
  void step(Iterate& w, const ProblemMats& pmats, ProductCone& pcone,
            core::LSSNoLinCon& lss, int n_primal, int n_lincon, int n_conic);
} // namespace sym

#endif /*NESTEROV_TODD_STEP_HEADER*/
