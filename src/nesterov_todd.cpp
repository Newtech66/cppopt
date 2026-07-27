#include "iterate.hpp"
#include "problem_mats.hpp"
#include "product_cone.hpp"
#include "stepper_funcs.hpp"
#include <Eigen/Core>
#include <vector>

using namespace Eigen;

void nesterov_todd_step(Iterate &w, const ProblemMats &pmats, ProductCone &pcone,
                        AuxMats &auxmats) {
    // First we need to compute the scaling point ww, the scaling matrix W, and
    // the scaled variable lambda. The scaling matrix is a block diagonal matrix,
    // so we store it as such. lambda is computed from each cone and stitched
    // together at the end. These three objects are constant over the entire step.
    pcone.set_point_nt(w.s, w.pdv.z);
    // All auxiliary matrices are fixed for all substeps. So we can precompute them.
    pcone.batched_hessian_vector_product(pmats.G, auxmats.HG);
    // Probably better if there was only one call to hessian_matrix_product.
    pcone.hessian_vector_product(pmats.h, auxmats.Hh);
    auxmats.GtHG.noalias() = pmats.G.transpose() * auxmats.HG;
    auxmats.GtHGi.compute(auxmats.GtHG);
    auxmats.AGtHGiAti.compute(pmats.A * auxmats.GtHGi.solve(pmats.A.transpose()));
    // The result of the 3x3 computation with (dx2, dy2, dz2) is always
    // fixed. So that can be precomputed as well.
    PrimalDualVars b1, b2;
    solve_3_by_3_fixed(pmats, auxmats, b2);
    // Also precompute mu
    double mu = (pcone.lam_squared_norm() + w.k * w.t) / (pcone.degree() + 1);
    // First we compute the prediction direction.
    Iterate wp, res;
    eval_newton_matrix(w, pmats, res.pdv, res.t);
    res.s = w.pdv.z;
    res.k = w.t * w.k;
    res *= -1;
    // Compute b1
    b1.x = res.pdv.x;
    b1.y = res.pdv.y;
    pcone.hessian_vector_product(res.pdv.z, b1.z);
    b1.z += res.s;
    // solve 3x3 system
    solve_3_by_3_generic(pmats, auxmats, b1);
    // solve Newton system
    solve_6_by_6(pmats, res, w, b1, b2, wp);
    // now compute the step size and centering parameter
    double alphap = pcone.max_step_size(wp.s, wp.pdv.z);
    double sigma = (1 - alphap) * (1 - alphap) * (1 - alphap);
    // Then compute the combined direction.
    res.pdv *= sigma - 1;
    res.t *= sigma - 1;
    res.k += -wp.t * wp.k + sigma * mu;
    // compute res.s (very hard)
    pcone.compute_residual_nt(sigma, mu, wp.s, wp.pdv.z, res.s);
    // Compute b1
    b1.x = res.pdv.x;
    b1.y = res.pdv.y;
    // HVPs are very expensive...it could be avoided by making solve_3_by_3_generic not inplace
    // But I don't know about the performance impact
    pcone.hessian_vector_product(res.pdv.z, b1.z);
    b1.z += res.s;
    // solve 3x3 system
    solve_3_by_3_generic(pmats, auxmats, b1);
    // solve Newton system
    solve_6_by_6(pmats, res, w, b1, b2, wp);
    alphap = pcone.max_step_size(wp.s, wp.pdv.z);
    w += 0.99 * alphap * wp;
}
