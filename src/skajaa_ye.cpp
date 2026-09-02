#include "iterate.hpp"
#include "problem_mats.hpp"
#include "product_cone.hpp"
#include "stepper_funcs.hpp"
#include <Eigen/Core>

using namespace Eigen;

// I need to correct for the mu factors in the Hessian throughout
void skajaa_ye_step(Iterate &w, const ProblemMats &pmats,
                    NonSymProductCone &pcone, AuxMats &auxmats) {
    pcone.set_point(w.s);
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
    Vector<double, Dynamic> toa;
    r.pdv.x = pmats.c;
    r.pdv.y = mu * pmats.b;
    r.pdv.z = mu * pmats.h;
    r.s.Zero(r.pdv.z.size());
    toa.resizeLike(r.s);
    pcone.hessian_vector_product(r.pdv.z, auxmats.Hv);
    solve_3_by_3(pmats, auxmats, r, b2);
    b2.x /= mu;
    // First we compute the prediction direction.
    Iterate w_pred, w_cent, w_pred_toa, w_cent_toa;
    eval_newton_matrix(w, pmats, r.pdv, r.t);
    r.pdv.y *= mu;
    r.pdv.z *= mu;
    r.s = w.pdv.z;
    r.k = w.t * w.k;
    r *= -1;
    pcone.hessian_vector_product(r.pdv.z, auxmats.Hv);
    solve_3_by_3(pmats, auxmats, r, b1);
    b1.x /= mu;
    solve_6_by_6(pmats, r, w, b1, b2, w_pred);
    // Then we compute the centering direction
    r.pdv.x.setZero();
    r.pdv.y.setZero();
    r.pdv.z.setZero();
    r.t = 0;
    r.s -= mu * pcone.gradient();
    r.k += mu;
    auxmats.Hv.setZero();
    solve_3_by_3(pmats, auxmats, r, b1);
    b1.x /= mu;
    solve_6_by_6(pmats, r, w, b1, b2, w_cent);
    // Then we compute the TOA to the prediction direction
    pcone.hessian_vector_product(w_pred.s, r.s);
    pcone.third_derivative(w.s, w_pred.s, toa);
    r.s += toa;
    r.s *= mu;
    r.k = w_pred.t * w_pred.k;
    solve_3_by_3(pmats, auxmats, r, b1);
    b1.x /= mu;
    solve_6_by_6(pmats, r, w, b1, b2, w_pred_toa);
    // Then we compute the TOA to the centering direction
    pcone.third_derivative(w.s, w_cent.s, r.s);
    r.s *= mu;
    r.k = 0;
    solve_3_by_3(pmats, auxmats, r, b1);
    b1.x /= mu;
    solve_6_by_6(pmats, r, w, b1, b2, w_cent_toa);
    // Now we have to take the step, this is hard
}
