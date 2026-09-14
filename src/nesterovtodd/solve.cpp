#include <chrono>
#include <core/logging.hpp>
#include <core/lss.hpp>
#include <core/problem_mats.hpp>
#include <nesterovtodd/product_cone.hpp>
#include <nesterovtodd/solve.hpp>
#include <nesterovtodd/step.hpp>

using namespace Eigen;

namespace sym {
  bool should_terminate(const Iterate& w, const ProblemMats& pmats) {
    const double eps_g = 1e-8, eps_f = 1e-8, eps_i = 1e-12, eps_ip = 1e-13;
    double q1 = w.s().dot(w.z()) / w.t;
    double q2 = pmats.c.dot(w.x());
    double q3 = pmats.b.dot(w.y()) + pmats.h.dot(w.z());
    Eigen::Vector<double, Eigen::Dynamic> q4 =
        pmats.A.transpose() * w.y() + pmats.G.transpose() * w.z();
    Eigen::Vector<double, Eigen::Dynamic> q5 = pmats.A * w.x();
    Eigen::Vector<double, Eigen::Dynamic> q6 = pmats.G * w.x() + w.s();
    double q4n = q4.lpNorm<Eigen::Infinity>();
    double q5n = q5.lpNorm<Eigen::Infinity>();
    double q6n = q6.lpNorm<Eigen::Infinity>();
    // Check for zero duality gap
    if (std::min(q1, std::abs(q2 + q3)) <=
            eps_g *
                std::max(w.t, std::min(std::abs(q2), std::abs(q3)) / w.t) and
        (pmats.c + q4 / w.t).lpNorm<Eigen::Infinity>() <=
            eps_f * (1 + pmats.c.lpNorm<Eigen::Infinity>()) and
        (pmats.b - q5 / w.t).lpNorm<Eigen::Infinity>() <=
            eps_f * (1 + pmats.b.lpNorm<Eigen::Infinity>()) and
        (pmats.h - q6 / w.t).lpNorm<Eigen::Infinity>() <=
            eps_f * (1 + pmats.h.lpNorm<Eigen::Infinity>())) {
      // Primal-dual optimal (x, y, z) / tau
      return true;
    }
    // Check for approximate certificate of primal infeasibility
    if (q3 < 0 and q4n <= -eps_i * q3) {
      return true;
    }
    // Check for approximate certificate of dual infeasibility
    if (q2 < 0 and std::max(q5n, q6n) <= -eps_i * q2) {
      return true;
    }
    // Check for ill-posed
    if (std::max({w.x().cwiseAbs().maxCoeff(), w.y().cwiseAbs().maxCoeff(),
                  w.z().cwiseAbs().maxCoeff()}) > 0 and
        std::max({q4n, q5n, q6n}) <=
            eps_ip * std::max({w.x().lpNorm<Eigen::Infinity>(),
                               w.y().lpNorm<Eigen::Infinity>(),
                               w.z().lpNorm<Eigen::Infinity>()})) {
      return true;
    }
    return false;
  }

  bool should_terminate_no_lincon(const Iterate& w, const ProblemMats& pmats) {
    const double eps_g = 1e-8, eps_f = 1e-8, eps_i = 1e-12, eps_ip = 1e-13;
    double q1 = w.s().dot(w.z()) / w.t;
    double q2 = pmats.c.dot(w.x());
    double q3 = pmats.h.dot(w.z());
    Eigen::Vector<double, Eigen::Dynamic> q4 = pmats.G.transpose() * w.z();
    Eigen::Vector<double, Eigen::Dynamic> q6 = pmats.G * w.x() + w.s();
    double q4n = q4.lpNorm<Eigen::Infinity>();
    double q6n = q6.lpNorm<Eigen::Infinity>();
    // Check for zero duality gap
    if (std::min(q1, std::abs(q2 + q3)) <=
            eps_g *
                std::max(w.t, std::min(std::abs(q2), std::abs(q3)) / w.t) and
        (pmats.c + q4 / w.t).lpNorm<Eigen::Infinity>() <=
            eps_f * (1 + pmats.c.lpNorm<Eigen::Infinity>()) and
        (pmats.h - q6 / w.t).lpNorm<Eigen::Infinity>() <=
            eps_f * (1 + pmats.h.lpNorm<Eigen::Infinity>())) {
      // Primal-dual optimal (x, y, z) / tau
      return true;
    }
    // Check for approximate certificate of primal infeasibility
    if (q3 < 0 and q4n <= -eps_i * q3) {
      return true;
    }
    // Check for approximate certificate of dual infeasibility
    if (q2 < 0 and q6n <= -eps_i * q2) {
      return true;
    }
    // Check for ill-posed
    if (std::max({w.x().cwiseAbs().maxCoeff(), w.z().cwiseAbs().maxCoeff()}) >
            0 and
        std::max({q4n, q6n}) <=
            eps_ip * std::max({w.x().lpNorm<Eigen::Infinity>(),
                               w.z().lpNorm<Eigen::Infinity>()})) {
      return true;
    }
    return false;
  }

  void init_iterate(Iterate& w, const ProductCone& pcone, int n_primal,
                    int n_lincon) {
    w.t = w.k = 1;
    w.x().setZero();
    if (n_lincon) {
      w.y().setZero();
    }
    pcone.default_point(w.s(), w.z());
  }

  Solution solve(ProblemDescription& probdesc) {
    // Need to split ProblemDescription into ProblemMats and ProductCone.
    core::Logger logger;
    logger.show_banner();
    logger.show_problem_summary(probdesc);
    ProblemMats pmats(probdesc);
    ProductCone pcone(probdesc);
    auto [n_primal, n_lincon, n_conic] = probdesc.dimensions();
    Iterate w(n_primal, n_lincon, n_conic);
    init_iterate(w, pcone, n_primal, n_lincon);
    auto lss = core::LSS(n_primal, n_lincon, n_conic);
    logger.show_table_header();
    while (true) {
      auto start = std::chrono::high_resolution_clock::now();
      step(w, pmats, pcone, lss, n_primal, n_lincon, n_conic);
      auto end = std::chrono::high_resolution_clock::now();
      double mu = (pcone.lam_squared_norm() + w.k * w.t) / (pcone.degree() + 1);
      std::chrono::duration<float> time = end - start;
      logger.make_table_row(
          w, pmats, mu,
          std::chrono::duration_cast<std::chrono::milliseconds>(time).count());
      if ((n_lincon > 0 and should_terminate(w, pmats)) or
          (n_lincon == 0 and should_terminate_no_lincon(w, pmats))) {
        break;
      }
    }
    return Solution(w);
  }
} // namespace sym
