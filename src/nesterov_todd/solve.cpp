#include "nesterov_todd/solve.hpp"
#include "common/iterate.hpp"
#include "common/problem_mats.hpp"
#include "nesterov_todd/product_cone.hpp"
#include "nesterov_todd/step.hpp"

using namespace Eigen;

namespace Sym {
  Solution solve(ProblemDescription& probdesc) {
    // w needs to be inited
    Iterate w;
    // Need to split ProblemDescription into ProblemMats and ProductCone.
    ProblemMats pmats(probdesc);
    ProductCone pcone(probdesc);
    auto [n_primal, n_lincon, n_conic] = probdesc.dimensions();
    AuxMats auxmats(n_conic);
    while (not should_terminate(w)) {
      step(w, pmats, pcone, auxmats);
    }
    return Solution(w);
  }
} // namespace Sym
