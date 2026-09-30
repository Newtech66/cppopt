#include "core/utilities.hpp"
#include <Eigen/Core>
#include <iostream>
#include <vector>

namespace core {
  auto sparse_dense_decompose(
      Eigen::Matrix<double, Eigen::Dynamic, Eigen::Dynamic> M)
      -> SparseDenseDecomposition {
    constexpr double eps = 1e-30; // If x > eps, x is nnz
    constexpr double frac = 0.05; // If nnz / total <= frac, col is sparse
    std::vector<int> denseInds;
    int nnz{};
    for (int j = 0; j < M.cols(); j++) {
      int cnt =
          M(Eigen::placeholders::all, j).cwiseAbs().cwiseGreater(eps).count();
      if (cnt > frac * M.rows()) {
        denseInds.push_back(j);
      } else {
        nnz += cnt;
      }
    }
    Eigen::Transpositions<Eigen::Dynamic> T(M.cols());
    T.setIdentity();
    int availablePos = 0;
    for (auto currentPos : denseInds) {
      T(currentPos) = availablePos;
      availablePos++;
    }
    M = M * T;
    Eigen::Matrix<double, Eigen::Dynamic, Eigen::Dynamic> denseM =
        M(Eigen::placeholders::all, Eigen::seqN(0, denseInds.size()));
    Eigen::SparseMatrix<double> sparseM(M.rows(), M.cols() - denseInds.size());
    sparseM.reserve(nnz);
    std::vector<Eigen::Triplet<double>> triplets;
    for (int j = denseInds.size(); j < M.cols(); j++) {
      for (int i = 0; i < M.rows(); i++) {
        if (std::abs(M(i, j)) > eps) {
          triplets.emplace_back(i, j - denseInds.size(), M(i, j));
        }
      }
    }
    sparseM.setFromTriplets(triplets.begin(), triplets.end());
    sparseM.makeCompressed();
    std::cout << "Sparse cols (nnz) = " << M.cols() - denseInds.size() << " ("
              << sparseM.nonZeros() << ") in " << M.rows() << " x " << M.cols()
              << " matrix.\n";
    return SparseDenseDecomposition{sparseM, denseM, T};
  }

  template <typename T>
  void sparse_dense_prod(const SparseDenseDecomposition& M,
                         const Eigen::Ref<const T>& w, bool transpose,
                         double alpha, double beta, Eigen::Ref<T> v) {
    auto inds1 = Eigen::seqN(0, M.dense.cols());
    auto inds2 = Eigen::seqN(M.dense.cols(), M.sparse.cols());
    if (!transpose) {
      // M' = M * P
      // alpha * M * w + beta * v
      // = alpha * M' * P^-1 * w + beta * v
      // [D S] * [w1] = D * w1 + S * w2
      //         [w2]
      T temp = M.perm * w;
      v *= beta;
      v.noalias() += alpha * M.dense * temp(inds1, Eigen::placeholders::all);
      v.noalias() += alpha * M.sparse * temp(inds2, Eigen::placeholders::all);
    } else {
      // M.T' = P * M.T
      // alpha * M.T * w + beta * v
      // = alpha * P^-1 * M.T' * w + beta * P^-1 * P * v
      // [D.T] * w = [D.T * w]
      // [S.T]       [S.T * w]
      T temp = M.perm * v;
      temp *= beta;
      temp(inds1, Eigen::placeholders::all).noalias() +=
          alpha * M.dense.transpose() * w;
      temp(inds2, Eigen::placeholders::all).noalias() +=
          alpha * M.sparse.transpose() * w;
      v = M.perm.transpose() * temp;
    }
  }
} // namespace core

namespace core {
  template void sparse_dense_prod<Eigen::Vector<double, Eigen::Dynamic>>(
      const SparseDenseDecomposition& M,
      const Eigen::Ref<const Eigen::Vector<double, Eigen::Dynamic>>& w,
      bool transpose, double alpha, double beta,
      Eigen::Ref<Eigen::Vector<double, Eigen::Dynamic>> v);
  template void
  sparse_dense_prod<Eigen::Matrix<double, Eigen::Dynamic, Eigen::Dynamic>>(
      const SparseDenseDecomposition& M,
      const Eigen::Ref<
          const Eigen::Matrix<double, Eigen::Dynamic, Eigen::Dynamic>>& w,
      bool transpose, double alpha, double beta,
      Eigen::Ref<Eigen::Matrix<double, Eigen::Dynamic, Eigen::Dynamic>> v);
} // namespace core
