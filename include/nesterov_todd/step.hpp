#ifndef NESTEROV_TODD_STEP_HEADER
#define NESTEROV_TODD_STEP_HEADER

#include "common/iterate.hpp"
#include "common/problem_mats.hpp"
#include "nesterov_todd/product_cone.hpp"

namespace Sym {
  void step(Iterate& w, const ProblemMats& pmats, ProductCone& pcone,
            AuxMats& auxmats);
}

#endif /*NESTEROV_TODD_STEP_HEADER*/
