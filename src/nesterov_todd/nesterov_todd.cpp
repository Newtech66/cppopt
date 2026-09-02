#include "common/iterate.hpp"
#include "problem_mats.hpp"
#include "product_cone.hpp"
#include "stepper_funcs.hpp"
#include <Eigen/Core>

using namespace Eigen;

void nesterov_todd_step(Iterate &w, const ProblemMats &pmats,
                        SymProductCone &pcone, AuxMats &auxmats) {
    pcone.set_point(w.s, w.pdv.z);
    double mu = (pcone.lam_squared_norm() + w.k * w.t) / (pcone.degree() + 1);
    // All auxiliary matrices are fixed for all substeps. So we can precompute
    // them.
    pcone.hessian_G_product(auxmats.HG);
    auxmats.GtHG.noalias() = pmats.G.transpose() * auxmats.HG;
    auxmats.GtHGi.compute(auxmats.GtHG);
    auxmats.AGtHGiAti.compute(pmats.A *
                              auxmats.GtHGi.solve(pmats.A.transpose()));
    // The result of the 3x3 computation with (dx2, dy2, dz2) is always
    // fixed. So that can be precomputed as well.
    Iterate r;
    PrimalDualVars b1, b2;
    r.pdv.x = pmats.c;
    r.pdv.y = pmats.b;
    r.pdv.z = pmats.h;
    r.s.Zero(r.pdv.z.size());
    pcone.hessian_vector_product(r.pdv.z, auxmats.Hv);
    solve_3_by_3(pmats, auxmats, r, b2);
    // First we compute the prediction direction.
    Iterate dw;
    eval_newton_system(w, pmats, r.pdv, r.t);
    r.s = w.pdv.z;
    r.k = w.t * w.k;
    r *= -1;
    pcone.hessian_vector_product(r.pdv.z, auxmats.Hv);
    solve_3_by_3(pmats, auxmats, r, b1);
    solve_6_by_6(pmats, r, w, b1, b2, dw);
    // now compute the step size and centering parameter
    double alpha = pcone.max_step_size(dw.s, dw.pdv.z);
    double sig = (1 - alpha) * (1 - alpha) * (1 - alpha);
    // Then compute the combined direction.
    r.pdv *= sig - 1;
    r.t *= sig - 1;
    pcone.compute_residual(sig, mu, dw.s, dw.pdv.z, r.s);
    r.k += -dw.t * dw.k + sig * mu;
    auxmats.Hv *= sig - 1;
    solve_3_by_3(pmats, auxmats, r, b1);
    solve_6_by_6(pmats, r, w, b1, b2, dw);
    alpha = pcone.max_step_size(dw.s, dw.pdv.z);
    // call update_point?
    w += 0.99 * alpha * dw;
}
