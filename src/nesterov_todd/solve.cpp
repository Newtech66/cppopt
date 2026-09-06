#include "nesterov_todd/solve.hpp"
#include "common/iterate.hpp"
#include "common/problem_mats.hpp"
#include "nesterov_todd/product_cone.hpp"
#include "nesterov_todd/step.hpp"
#include <iostream>

using namespace Eigen;

namespace Sym {
  bool should_terminate(const Iterate& w, const ProblemMats& pmats) {
    const double eps_g = 1e-8, eps_f = 1e-8, eps_i = 1e-8, eps_ip = 1e-8;
    double q1 = w.s.dot(w.pdv.z) / w.t;
    double q2 = pmats.c.dot(w.pdv.x);
    double q3 = pmats.b.dot(w.pdv.y) + pmats.h.dot(w.pdv.z);
    Eigen::Vector<double, Eigen::Dynamic> q4 =
        pmats.A.transpose() * w.pdv.y + pmats.G.transpose() * w.pdv.z;
    Eigen::Vector<double, Eigen::Dynamic> q5 = pmats.A * w.pdv.x;
    Eigen::Vector<double, Eigen::Dynamic> q6 = pmats.G * w.pdv.x + w.s;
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
    if (std::max({w.pdv.x.cwiseAbs().maxCoeff(), w.pdv.y.cwiseAbs().maxCoeff(),
                  w.pdv.z.cwiseAbs().maxCoeff()}) > 0 and
        std::max({q4n, q5n, q6n}) <=
            eps_ip * std::max({w.pdv.x.lpNorm<Eigen::Infinity>(),
                               w.pdv.y.lpNorm<Eigen::Infinity>(),
                               w.pdv.z.lpNorm<Eigen::Infinity>()})) {
      return true;
    }
    return false;
  }

  void init_iterate(Iterate& w, const ProductCone& pcone, int n_primal,
                    int n_lincon) {
    w.t = w.k = 1;
    w.pdv.x.setZero();
    w.pdv.y.setZero();
    pcone.default_point(w.s, w.pdv.z);
  }

  Solution solve(ProblemDescription& probdesc) {
    // Need to split ProblemDescription into ProblemMats and ProductCone.
    std::cout << "OK1!" << std::endl;
    ProblemMats pmats(probdesc);
    std::cout << "OK2!" << std::endl;
    ProductCone pcone(probdesc);
    std::cout << "OK3!" << std::endl;
    auto [n_primal, n_lincon, n_conic] = probdesc.dimensions();
    AuxMats auxmats(n_primal, n_conic);
    std::cout << "OK4!" << std::endl;
    Iterate w(n_primal, n_lincon, n_conic);
    init_iterate(w, pcone, n_primal, n_lincon);
    std::cout << "OK5!" << std::endl;
    const int max_steps = 100;
    int steps = 0;
    std::cout << "OK6!" << std::endl;
    while (steps < max_steps and not should_terminate(w, pmats)) {
      step(w, pmats, pcone, auxmats, n_primal, n_lincon, n_conic);
    }
    return Solution(w);
  }
} // namespace Sym
