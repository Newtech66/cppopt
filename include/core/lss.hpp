#ifndef LSS_LSS_BASIC_HEADER
#define LSS_LSS_BASIC_HEADER

#include "cone.hpp"
#include "ir.hpp"
#include "iterate.hpp"
#include "primal_dual_vars.hpp"
#include "problem_mats.hpp"
#include <Eigen/Cholesky>
#include <Eigen/Core>

namespace core {
  class LSS {
    using Matrix = Eigen::Matrix<double, Eigen::Dynamic, Eigen::Dynamic>;
    using Vector = Eigen::Vector<double, Eigen::Dynamic>;

  private:
    bool linear_constraints_exist;
    Matrix HG, GtHG, AGtHGiAt;
    Eigen::LDLT<Matrix> GtHGi, AGtHGiAti;

  public:
    LSS(int n_primal, int n_lincon, int n_conic) {
      HG.resize(n_conic, n_primal);
      GtHG.resize(n_primal, n_primal);
      linear_constraints_exist = (n_lincon > 0);
      if (linear_constraints_exist) {
        AGtHGiAt.resize(n_lincon, n_lincon);
      }
    }

    void set_point(const Cone& cone, const Eigen::Ref<const Matrix>& G,
                   const Eigen::Ref<const Matrix>& A) {
      cone.hessian_G_product(HG);
      GtHG.noalias() = G.transpose() * HG;
      GtHGi.compute(GtHG);
      if (linear_constraints_exist) {
        AGtHGiAt.noalias() = A * solve_ir_mat(GtHG, A.transpose(), GtHGi);
        AGtHGiAti.compute(AGtHGiAt);
      }
    }

    void eval_residuals(const Iterate& w, const ProblemMats& pmats,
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
