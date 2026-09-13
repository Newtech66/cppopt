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
    Eigen::Vector<double, Eigen::Dynamic> x = decomp.solve(b);
    return x;
    // Eigen::Vector<double, Eigen::Dynamic> r =
    //     (b.cast<__float128>() - A.cast<__float128>() * x.cast<__float128>())
    //         .cast<double>();
    // Eigen::Vector<double, Eigen::Dynamic> d = decomp.solve(r);
    // Eigen::Vector<double, Eigen::Dynamic> r2 =
    //     (r.cast<__float128>() - A.cast<__float128>() * d.cast<__float128>())
    //         .cast<double>();
    // return ((r2.norm() < r.norm()) ? x + d : x);
  }

  template <typename SolverType>
  Eigen::Matrix<double, Eigen::Dynamic, Eigen::Dynamic> solve_ir_mat(
      const Eigen::Ref<
          const Eigen::Matrix<double, Eigen::Dynamic, Eigen::Dynamic>>& A,
      const Eigen::Matrix<double, Eigen::Dynamic, Eigen::Dynamic>& b,
      const Eigen::SolverBase<SolverType>& decomp) {
    Eigen::Matrix<double, Eigen::Dynamic, Eigen::Dynamic> x = decomp.solve(b);
    return x;
    // Eigen::Matrix<double, Eigen::Dynamic, Eigen::Dynamic> r =
    //     (b.cast<__float128>() - A.cast<__float128>() * x.cast<__float128>())
    //         .cast<double>();
    // Eigen::Matrix<double, Eigen::Dynamic, Eigen::Dynamic> d = decomp.solve(r);
    // Eigen::Matrix<double, Eigen::Dynamic, Eigen::Dynamic> r2 =
    //     (r.cast<__float128>() - A.cast<__float128>() * d.cast<__float128>())
    //         .cast<double>();
    // return ((r2.norm() < r.norm()) ? x + d : x);
  }
} // namespace core

#endif /*CORE_IR_HEADER*/
