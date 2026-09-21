#ifndef LSS_LSS_BASIC_HEADER
#define LSS_LSS_BASIC_HEADER

#include "cone.hpp"
#include "core/problem_description.hpp"
#include "core/utilities.hpp"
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
    Vector temp;
    Matrix GtHG, GtHGiAt, AGtHGiAt;
    Eigen::LDLT<Matrix> GtHGi, AGtHGiAti;

  public:
    LSS(int n_primal, int n_lincon, int n_conic) {
      GtHG.resize(n_primal, n_primal);
      AGtHGiAt.resize(n_lincon, n_lincon);
      GtHGiAt.resize(n_primal, n_lincon);
    }

    void set_point(const Cone& cone, const ProblemMats& pmats) {
      cone.Gt_hessian_G(GtHG);
      GtHGi.compute(GtHG);
      GtHGiAt = GtHGi.solve(pmats.At);
      core::sparse_dense_prod<Matrix>(pmats.sddAt, GtHGiAt, true, 1.0, 0.0,
                                      AGtHGiAt);
      AGtHGiAti.compute(AGtHGiAt);
    }

    void eval_residuals(const Iterate& w, const ProblemMats& pmats,
                        Iterate& out) const;
    void solve_6_by_6(const ProblemMats& pmats, const Iterate& res,
                      const Iterate& w, const PrimalDualVars& b1,
                      const PrimalDualVars& b2, Iterate& dwout) const;
    void solve_3_by_3(
        const ProblemMats& pmats, const Cone& cone, const Iterate& r,
        const Eigen::Ref<const Eigen::Vector<double, Eigen::Dynamic>>& Hrz,
        PrimalDualVars& out);
  };
} // namespace core
#endif /*LSS_LSS_BASIC_HEADER*/
