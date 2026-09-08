#include "common/iterate.hpp"
#include "common/problem_mats.hpp"
#include "common/stepper_funcs.hpp"
#include "nesterov_todd/product_cone.hpp"
#include <iostream>

namespace Sym {
  void precompute_auxmats(
      const ProblemMats& pmats, const ProductCone& pcone, AuxMats& auxmats,
      Eigen::LDLT<Eigen::Matrix<double, Eigen::Dynamic, Eigen::Dynamic>>& GtHGi,
      Eigen::LDLT<Eigen::Matrix<double, Eigen::Dynamic, Eigen::Dynamic>>&
          AGtHGiAti) {
    // We can precompute auxiliary matrices which are fixed for all substeps.
    pcone.hessian_G_product(auxmats.HG);
    auxmats.GtHG.noalias() = pmats.G.transpose() * auxmats.HG;
    GtHGi.compute(auxmats.GtHG);
    AGtHGiAti.compute(pmats.A * GtHGi.solve(pmats.A.transpose()));
  }

  void step(Iterate& w, const ProblemMats& pmats, ProductCone& pcone,
            AuxMats& auxmats, int n_primal, int n_lincon, int n_conic) {
    Iterate r(n_primal, n_lincon, n_conic), dw(n_primal, n_lincon, n_conic);
    PrimalDualVars b1(n_primal, n_lincon, n_conic),
        b2(n_primal, n_lincon, n_conic);
    pcone.set_point(w.s(), w.z());
    Eigen::LDLT<Eigen::Matrix<double, Eigen::Dynamic, Eigen::Dynamic>> GtHGi;
    Eigen::LDLT<Eigen::Matrix<double, Eigen::Dynamic, Eigen::Dynamic>>
        AGtHGiAti;
    precompute_auxmats(pmats, pcone, auxmats, GtHGi, AGtHGiAti);
    double mu = (pcone.lam_squared_norm() + w.k * w.t) / (pcone.degree() + 1);
    std::cout << pcone.lam_squared_norm() << " " << w.s().dot(w.z()) << std::endl;
    // We can precompute the 3x3 system with (c, b, Hh).
    r.x() = pmats.c;
    r.y() = pmats.b;
    r.z() = pmats.h;
    r.s().setZero();
    pcone.hessian_vector_product(r.z(), auxmats.Hv);
    solve_3_by_3(pmats, auxmats, r, b2, GtHGi, AGtHGiAti);
    // First we compute the prediction direction.
    eval_newton_system(w, pmats, r);
    r.s() = w.z();
    r.k = w.t * w.k;
    r *= -1;
    pcone.hessian_vector_product(r.z(), auxmats.Hv);
    solve_3_by_3(pmats, auxmats, r, b1, GtHGi, AGtHGiAti);
    solve_6_by_6(pmats, r, w, b1, b2, dw);
    // Then compute the combined direction.
    double alpha = pcone.max_step_size(dw.s(), dw.z());
    double sig = (1 - alpha) * (1 - alpha) * (1 - alpha);
    r.x() *= 1 - sig;
    r.y() *= 1 - sig;
    r.z() *= 1 - sig;
    r.t *= 1 - sig;
    pcone.compute_residual(sig, mu, dw.s(), dw.z(), r.s());
    r.k += -dw.t * dw.k + sig * mu;
    auxmats.Hv *= 1 - sig;
    solve_3_by_3(pmats, auxmats, r, b1, GtHGi, AGtHGiAti);
    solve_6_by_6(pmats, r, w, b1, b2, dw);
    // Then we update the point. Instead of adding to the iterate, we could call
    // an update_point method to implement the specialized update formulae.
    alpha = pcone.max_step_size(dw.s(), dw.z());
    w += 0.99 * alpha * dw;
  }
} // namespace Sym
