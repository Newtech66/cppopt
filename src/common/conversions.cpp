#include "common/conversions.hpp"

using namespace Eigen;

void vec_to_mat(const Ref<const Vector<double, Dynamic>>& vec,
                Ref<Matrix<double, Dynamic, Dynamic>> out) {
  // only writes to the lower half of the matrix
  int N1 = out.rows();
  for (int j = 0; j < N1; j++) {
    for (int i = j; i < N1; i++) {
      out(i, j) = vec(N1 * j - j * (j + 1) / 2 + i);
    }
  }
}

void mat_to_vec(const Ref<const Matrix<double, Dynamic, Dynamic>>& mat,
                Ref<Vector<double, Dynamic>> out) {
  // only reads from the lower half of the matirx
  int N1 = mat.rows();
  for (int j = 0; j < N1; j++) {
    for (int i = j; i < N1; i++) {
      out(N1 * j - j * (j + 1) / 2 + i) = mat(i, j);
    }
  }
}

void tens_to_mat(const TensorRef<const Tensor<double, 3>>& T,
                 Ref<Matrix<double, Dynamic, Dynamic>> out) {
  // only reads from the lower half of matrix i
  // the last dimension must be the batch dimension
  int N1 = T.dimension(0);
  int N2 = T.dimension(2);
  for (int k = 0; k < N2; k++) {
    for (int j = 0; j < N1; j++) {
      for (int i = j; i < N1; i++) {
        out(N1 * j - j * (j + 1) / 2 + i, k) = T(i, j, k);
      }
    }
  }
}

template <typename Derived> struct MatToTensGen {
  const DenseBase<Derived>& ref;
  int rows;
  MatToTensGen(const DenseBase<Derived>& M, int r) : ref(M), rows(r) {};

  double operator()(const array<Index, 3>& coords) const {
    auto [j, i] = std::minmax(coords[0], coords[1]);
    return ref(rows * j - j * (j + 1) / 2 + i, coords[2]);
  }
};

void mat_to_tens(const Ref<const Matrix<double, Dynamic, Dynamic>>& M,
                 Tensor<double, 3>& out) {
  // writes to the entire tensor
  int N1 = out.dimension(0); // matrix size
  int N2 = out.dimension(2); // batches
  out = out.generate(MatToTensGen(M, N1));
}
