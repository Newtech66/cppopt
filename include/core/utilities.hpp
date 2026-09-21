#ifndef CORE_UTILITIES_HEADER
#define CORE_UTILITIES_HEADER

#include <Eigen/Core>
#include <Eigen/SparseCore>

namespace core {
  struct SparseDenseDecomposition {
    Eigen::SparseMatrix<double> sparse;
    Eigen::Matrix<double, Eigen::Dynamic, Eigen::Dynamic> dense;
    Eigen::Transpositions<Eigen::Dynamic> perm;
  };
} // namespace core

namespace core {
  auto sparse_dense_decompose(
      Eigen::Matrix<double, Eigen::Dynamic, Eigen::Dynamic> M)
      -> SparseDenseDecomposition;
  /// \brief Compute v = alpha * M (or M.T) * w + beta * v.
  template <typename T>
  void sparse_dense_prod(const SparseDenseDecomposition& M,
                         const Eigen::Ref<const T>& w, bool transpose,
                         double alpha, double beta, Eigen::Ref<T> v);
} // namespace core

#endif /*CORE_UTILITIES_HEADER*/
