#include "nesterovtodd/solve.hpp"
#include "core/logging.hpp"
#include "core/lss.hpp"
#include "core/problem_mats.hpp"
#include "core/utilities.hpp"
#include "nesterovtodd/product_cone.hpp"
#include "nesterovtodd/step.hpp"
#include <Eigen/Core>
#include <chrono>

using namespace Eigen;

namespace sym {
  void update_status(const Iterate& w, const ProblemMats& pmats,
                     SolverState& state) {
    const double eps_g = 1e-8, eps_f = 1e-8, eps_i = 1e-12, eps_ip = 1e-13;
    double q1{}, q2{}, q3{}, q4n{}, q5n{}, q6n{};
    Eigen::Vector<double, Eigen::Dynamic> q4(w.x().size());
    Eigen::Vector<double, Eigen::Dynamic> q5(w.y().size());
    Eigen::Vector<double, Eigen::Dynamic> q6(w.z().size());
    q1 = w.s().dot(w.z());
    q2 = pmats.c.dot(w.x());
    q3 = pmats.b.dot(w.y()) + pmats.h.dot(w.z());
    core::sparse_dense_prod<Eigen::Vector<double, Eigen::Dynamic>>(
        pmats.sddAt, w.y(), false, 1.0, 0.0, q4);
    core::sparse_dense_prod<Eigen::Vector<double, Eigen::Dynamic>>(
        pmats.sddG, w.z(), true, 1.0, 1.0, q4);
    core::sparse_dense_prod<Eigen::Vector<double, Eigen::Dynamic>>(
        pmats.sddAt, w.x(), true, 1.0, 0.0, q5);
    q6 = w.s();
    core::sparse_dense_prod<Eigen::Vector<double, Eigen::Dynamic>>(
        pmats.sddG, w.x(), false, 1.0, 1.0, q6);
    q4n = q4.lpNorm<Eigen::Infinity>();
    q5n = (q5.size() ? q5.lpNorm<Eigen::Infinity>() : 0.0);
    q6n = q6.lpNorm<Eigen::Infinity>();
    // Check for zero duality gap
    if (std::min(q1 / w.t, std::abs(q2 + q3)) <=
            eps_g *
                std::max(w.t, std::min(std::abs(q2), std::abs(q3)) / w.t) and
        (pmats.c + q4 / w.t).lpNorm<Eigen::Infinity>() <=
            eps_f * (1 + pmats.c.lpNorm<Eigen::Infinity>()) and
        (q5.size() ? (pmats.b - q5 / w.t).lpNorm<Eigen::Infinity>() <=
                         eps_f * (1 + pmats.b.lpNorm<Eigen::Infinity>())
                   : true) and
        (pmats.h - q6 / w.t).lpNorm<Eigen::Infinity>() <=
            eps_f * (1 + pmats.h.lpNorm<Eigen::Infinity>())) {
      // Primal-dual optimal (x, y, z) / tau
      state = SolverState::OPTIMAL;
      return;
    }
    // Check for approximate certificate of primal infeasibility
    if (q3 < 0 and q4n <= -eps_i * q3) {
      state = SolverState::PRIMAL_INFEASIBLE;
      return;
    }
    // Check for approximate certificate of dual infeasibility
    if (q2 < 0 and std::max(q5n, q6n) <= -eps_i * q2) {
      state = SolverState::DUAL_INFEASIBLE;
      return;
    }
    // Check for ill-posed
    double mx = std::max({w.x().lpNorm<Eigen::Infinity>(),
                          (q5.size() ? w.y().lpNorm<Eigen::Infinity>() : 0.0),
                          w.z().lpNorm<Eigen::Infinity>()});
    if (mx > 0 and std::max({q4n, q5n, q6n}) <= eps_ip * mx) {
      state = SolverState::ILL_POSED;
      return;
    }
  }

  void init_iterate(Iterate& w, const ProductCone& pcone, int n_primal,
                    int n_lincon) {
    w.t = w.k = 1;
    w.x().setZero();
    w.y().setZero();
    pcone.default_point(w.s(), w.z());
  }

  Solution solve(ProblemDescription& probdesc) {
    // Need to split ProblemDescription into ProblemMats and ProductCone.
    core::Logger logger;
    logger.show_banner();
    ProblemMats pmats(probdesc);
    ProductCone pcone(probdesc);
    auto [n_primal, n_lincon, n_conic] = probdesc.dimensions();
    Iterate w(n_primal, n_lincon, n_conic);
    init_iterate(w, pcone, n_primal, n_lincon);
    auto lss = core::LSS(n_primal, n_lincon, n_conic);
    logger.show_problem_summary(probdesc);
    logger.show_table_header();
    SolverState state = SolverState::NOT_CONVERGED;
    auto start = std::chrono::high_resolution_clock::now();
    int cnt = 0;
    while (true) {
      step(w, pmats, pcone, lss, n_primal, n_lincon, n_conic);
      update_status(w, pmats, state);
      cnt++;
      auto end = std::chrono::high_resolution_clock::now();
      std::chrono::duration<float> time = end - start;
      logger.make_table_row(
          w, pmats, pcone.degree(),
          std::chrono::duration_cast<std::chrono::duration<float>>(time)
              .count());
      if (cnt >= 50 or state != SolverState::NOT_CONVERGED) {
        break;
      }
    }
    auto end = std::chrono::high_resolution_clock::now();
    std::chrono::duration<float> time = end - start;
    logger.show_solution_summary(
        w, pmats, state,
        std::chrono::duration_cast<std::chrono::duration<float>>(time).count());
    return {w};
  }
} // namespace sym
