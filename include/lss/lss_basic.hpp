#ifndef LSS_LSS_BASIC_HEADER
#define LSS_LSS_BASIC_HEADER

#include <Eigen/Cholesky>
#include <Eigen/Core>
#include <core/cone.hpp>
#include <core/iterate.hpp>
#include <core/primal_dual_vars.hpp>
#include <core/problem_mats.hpp>

namespace core {
  class LSSBasic {
    using Matrix = Eigen::Matrix<double, Eigen::Dynamic, Eigen::Dynamic>;
    using Vector = Eigen::Vector<double, Eigen::Dynamic>;

  private:
    Matrix HG, GtHG;
    Eigen::LLT<Matrix> GtHGi, AGtHGiAti;

  public:
    LSSBasic(int n_primal, int n_conic) {
      HG.resize(n_conic, n_primal);
      GtHG.resize(n_primal, n_primal);
    }

    void set_point(const Cone* cone, const Eigen::Ref<const Matrix>& G,
                   const Eigen::Ref<const Matrix>& A) {
      cone->hessian_G_product(HG);
      GtHG.noalias() = G.transpose() * HG;
      GtHGi.compute(GtHG);
      AGtHGiAti.compute(A * GtHGi.solve(A.transpose()));
    }

    void eval_newton_system(const Iterate& w, const ProblemMats& pmats,
                            Iterate& out) const;
    void solve_6_by_6(const ProblemMats& pmats, const Iterate& res,
                      const Iterate& w, const PrimalDualVars& b1,
                      const PrimalDualVars& b2, Iterate& dwout) const;
    void solve_3_by_3(
        const ProblemMats& pmats, const Iterate& r,
        const Eigen::Ref<const Eigen::Vector<double, Eigen::Dynamic>>& Hrz,
        PrimalDualVars& out) const;
  };
} // namespace core
#endif /*LSS_LSS_BASIC_HEADER*/
