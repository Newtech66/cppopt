#ifndef CORE_UTILITIES_HEADER
#define CORE_UTILITIES_HEADER

#include <Eigen/Core>
#include <Eigen/SparseCore>
#include <tuple>

namespace core {
  auto dense_sparse_decompose(
      Eigen::Matrix<double, Eigen::Dynamic, Eigen::Dynamic> M)
      -> std::tuple<Eigen::SparseMatrix<double>,
                    Eigen::Matrix<double, Eigen::Dynamic, Eigen::Dynamic>,
                    Eigen::Transpositions<Eigen::Dynamic>>;
} // namespace core

#endif /*CORE_UTILITIES_HEADER*/
