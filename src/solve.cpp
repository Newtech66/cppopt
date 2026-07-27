#include "iterate.hpp"
#include "problem_mats.hpp"
#include "product_cone.hpp"
#include <Eigen/Core>

using namespace Eigen;

// it might be possible to pass-by-value since solve is not called very often
Iterate solve(const ProblemMats &pmats, const ProductCone &pcone) {
    Iterate w;
    if (pcone.is_symmetric) {
        initialize_iterate(pmats, pcone, w);
        while (!should_terminate(w, pmats)) {
            nesterov_todd_step(w, pmats, pcone);
        }
    } else {
        // There will be steps for avoiding inverse Hessian-vector product here.
        initialize_iterate(pmats, pcone, w);
        while (!should_terminate(w, pmats)) {
            skajaa_ye_step(w, pmats, pcone);
        }
    }
    return w;
}
