#include "common/iterate.hpp"
#include "common/problem_mats.hpp"
#include "common/stepper_funcs.hpp"
#include "nesterov_todd/product_cone.hpp"

namespace Sym {
  void precompute_auxmats(const ProblemMats& pmats, const ProductCone& pcone,
                          AuxMats& auxmats) {
    // We can precompute auxiliary matrices which are fixed for all substeps.
    pcone.hessian_G_product(auxmats.HG);
    auxmats.GtHG.noalias() = pmats.G.transpose() * auxmats.HG;
    auxmats.GtHGi.compute(auxmats.GtHG);
    auxmats.AGtHGiAti.compute(pmats.A *
                              auxmats.GtHGi.solve(pmats.A.transpose()));
  }

  void step(Iterate& w, const ProblemMats& pmats, ProductCone& pcone,
            AuxMats& auxmats, int n_primal, int n_lincon, int n_conic) {
    Iterate r(n_primal, n_lincon, n_conic), dw(n_primal, n_lincon, n_conic);
    PrimalDualVars b1(n_primal, n_lincon, n_conic),
        b2(n_primal, n_lincon, n_conic);
    pcone.set_point(w.s, w.pdv.z);
    precompute_auxmats(pmats, pcone, auxmats);
    double mu = (pcone.lam_squared_norm() + w.k * w.t) / (pcone.degree() + 1);
    // We can precompute the 3x3 system with (c, b, Hh).
    r.pdv.x = pmats.c;
    r.pdv.y = pmats.b;
    r.pdv.z = pmats.h;
    r.s.Zero(r.pdv.z.size());
    pcone.hessian_vector_product(r.pdv.z, auxmats.Hv);
    solve_3_by_3(pmats, auxmats, r, b2);
    // First we compute the prediction direction.
    eval_newton_system(w, pmats, r.pdv, r.t);
    r.s = w.pdv.z;
    r.k = w.t * w.k;
    r *= -1;
    pcone.hessian_vector_product(r.pdv.z, auxmats.Hv);
    solve_3_by_3(pmats, auxmats, r, b1);
    solve_6_by_6(pmats, r, w, b1, b2, dw);
    // Then compute the combined direction.
    double alpha = pcone.max_step_size(dw.s, dw.pdv.z);
    double sig = (1 - alpha) * (1 - alpha) * (1 - alpha);
    r.pdv *= sig - 1;
    r.t *= sig - 1;
    pcone.compute_residual(sig, mu, dw.s, dw.pdv.z, r.s);
    r.k += -dw.t * dw.k + sig * mu;
    auxmats.Hv *= sig - 1;
    solve_3_by_3(pmats, auxmats, r, b1);
    solve_6_by_6(pmats, r, w, b1, b2, dw);
    // Then we update the point. Instead of adding to the iterate, we could call
    // an update_point method to implement the specialized update formulae.
    alpha = pcone.max_step_size(dw.s, dw.pdv.z);
    w += 0.99 * alpha * dw;
  }
} // namespace Sym
