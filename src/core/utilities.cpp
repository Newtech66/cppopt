#include "core/utilities.hpp"
#include <Eigen/Core>
#include <vector>

namespace core {
  auto dense_sparse_decompose(
      Eigen::Matrix<double, Eigen::Dynamic, Eigen::Dynamic> M)
      -> std::tuple<Eigen::SparseMatrix<double>,
                    Eigen::Matrix<double, Eigen::Dynamic, Eigen::Dynamic>,
                    Eigen::Transpositions<Eigen::Dynamic>> {
    // first we need to analyse the columns and determine which are dense and
    // which are sparse
    constexpr double eps = 1e-16; // If x > eps, x is nnz
    constexpr double frac = 0.01; // If nnz / total > frac, col is dense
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
    // construct transpositions
    Eigen::Transpositions<Eigen::Dynamic> T(M.cols());
    T.setIdentity();
    int availablePos = 0;
    for (auto currentPos : denseInds) {
      T(currentPos) = availablePos;
      availablePos++;
    }
    M = M * T;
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
    Eigen::Matrix<double, Eigen::Dynamic, Eigen::Dynamic> denseM =
        M(Eigen::placeholders::all, Eigen::seqN(0, denseInds.size()));
    // TODO: can we use std::move below? Will it improve performance?
    return {sparseM, denseM, T};
  }
} // namespace core
