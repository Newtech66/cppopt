#include "common/conversions.hpp"
#include <cmath>

using namespace Eigen;

const double sqrt2 = std::sqrt(2);
const double isqrt2 = 1.0 / sqrt2;

void vec_to_mat(const Ref<const Vector<double, Dynamic>>& vec,
                Ref<Matrix<double, Dynamic, Dynamic>> out) {
  // only writes to the lower half of the matrix
  int N1 = out.rows();
  for (int j = 0; j < N1; j++) {
    out(j, j) = vec(N1 * j - j * (j - 1) / 2);
    for (int i = j + 1; i < N1; i++) {
      out(i, j) = isqrt2 * vec(N1 * j - j * (j + 1) / 2 + i);
    }
  }
}

void mat_to_vec(const Ref<const Matrix<double, Dynamic, Dynamic>>& mat,
                Ref<Vector<double, Dynamic>> out) {
  // only reads from the lower half of the matirx
  int N1 = mat.rows();
  for (int j = 0; j < N1; j++) {
    out(N1 * j - j * (j - 1) / 2) = mat(j, j);
    for (int i = j + 1; i < N1; i++) {
      out(N1 * j - j * (j + 1) / 2 + i) = sqrt2 * mat(i, j);
    }
  }
}

template <typename Derived> struct MatToTensGen {
  const DenseBase<Derived>& ref;
  int rows;
  MatToTensGen(const DenseBase<Derived>& M, int r) : ref(M), rows(r) {};

  double operator()(const array<Index, 3>& coords) const {
    auto [j, i] = std::minmax(coords[0], coords[1]);
    return (j == i ? 1.0 : isqrt2) *
           ref(rows * j - j * (j + 1) / 2 + i, coords[2]);
  }
};

void mat_to_tens(const Ref<const Matrix<double, Dynamic, Dynamic>>& M,
                 Tensor<double, 3>& out) {
  // writes to the entire tensor
  int N1 = out.dimension(0); // matrix size
  int N2 = out.dimension(2); // batches
  out = out.generate(MatToTensGen(M, N1));
}

void tens_to_mat(const TensorRef<const Tensor<double, 3>>& T,
                 Ref<Matrix<double, Dynamic, Dynamic>> out) {
  // only reads from the lower half of matrix i
  // the last dimension must be the batch dimension
  int N1 = T.dimension(0);
  int N2 = T.dimension(2);
  for (int k = 0; k < N2; k++) {
    for (int j = 0; j < N1; j++) {
      out(N1 * j - j * (j - 1) / 2, k) = T(j, j, k);
      for (int i = j + 1; i < N1; i++) {
        out(N1 * j - j * (j + 1) / 2 + i, k) = sqrt2 * T(i, j, k);
      }
    }
  }
}
