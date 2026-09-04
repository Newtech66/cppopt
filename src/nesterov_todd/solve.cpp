#include "common/iterate.hpp"
#include "common/problem_description.hpp"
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
    AuxMats auxmats;
    while (not should_terminate(w)) {
      step(w, pmats, pcone, auxmats);
    }
    return Solution(w);
  }
} // namespace Sym
