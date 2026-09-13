#include <lss/lss_basic.hpp>
#include <nesterovtodd/product_cone.hpp>

namespace sym {
  template <typename LSS>
  void step(Iterate& w, const ProblemMats& pmats, ProductCone& pcone, LSS& lss,
            int n_primal, int n_lincon, int n_conic) {
    Iterate r(n_primal, n_lincon, n_conic), dw(n_primal, n_lincon, n_conic);
    PrimalDualVars b1(n_primal, n_lincon, n_conic),
        b2(n_primal, n_lincon, n_conic);
    pcone.set_point(w.s(), w.z());
    lss.set_point(pcone, pmats.G, pmats.A);
    Eigen::LDLT<Eigen::Matrix<double, Eigen::Dynamic, Eigen::Dynamic>> GtHGi,
        AGtHGiAti;
    double mu = (pcone.lam_squared_norm() + w.k * w.t) / (pcone.degree() + 1);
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
    pcone.compute_residual(sig, mu, w.s(), w.z(), dw.s(), dw.z(), r.s());
    r.k += -dw.t * dw.k + sig * mu;
    auxmats.Hv *= 1 - sig;
    solve_3_by_3(pmats, auxmats, r, b1, GtHGi, AGtHGiAti);
    solve_6_by_6(pmats, r, w, b1, b2, dw);
    // Then we update the point. Instead of adding to the iterate, we could call
    // an update_point method to implement the specialized update formulae.
    alpha = pcone.max_step_size(dw.s(), dw.z());
    w += 0.9 * alpha * dw;
  }
} // namespace sym
