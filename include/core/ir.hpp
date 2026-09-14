#ifndef CORE_IR_HEADER
#define CORE_IR_HEADER

#include <Eigen/Core>

namespace core {
  template <typename SolverType>
  Eigen::Vector<double, Eigen::Dynamic> solve_ir_vec(
      const Eigen::Ref<
          const Eigen::Matrix<double, Eigen::Dynamic, Eigen::Dynamic>>& A,
      const Eigen::Vector<double, Eigen::Dynamic>& b,
      const Eigen::SolverBase<SolverType>& decomp) {
    return decomp.solve(b);
  }

  template <typename SolverType>
  Eigen::Matrix<double, Eigen::Dynamic, Eigen::Dynamic> solve_ir_mat(
      const Eigen::Ref<
          const Eigen::Matrix<double, Eigen::Dynamic, Eigen::Dynamic>>& A,
      const Eigen::Matrix<double, Eigen::Dynamic, Eigen::Dynamic>& b,
      const Eigen::SolverBase<SolverType>& decomp) {
    return decomp.solve(b);
  }
} // namespace core

#endif /*CORE_IR_HEADER*/
