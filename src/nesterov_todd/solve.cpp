#include "nesterov_todd/product_cone.hpp"
#include "problem_description.hpp"
#include "problem_mats.hpp"

using namespace Eigen;

namespace Sym {
  Solution solve(ProblemDescription& probdesc) {
    Solution w;
    // Need to split ProblemDescription into ProblemMats and ProductCone.
    ProblemMats pmats;
    ProductCone pcone;
  }

} // namespace Sym
