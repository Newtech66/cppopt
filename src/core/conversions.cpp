#include <cmath>
#include <complex>
#include <core/conversions.hpp>

using namespace Eigen;

const double sqrt2 = std::sqrt(2);
const double isqrt2 = 1.0 / sqrt2;

template <>
void vec_to_mat<false>(const Ref<const Vector<double, Dynamic>>& vec,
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

template <>
void mat_to_vec<false>(const Ref<const Matrix<double, Dynamic, Dynamic>>& mat,
                       Ref<Vector<double, Dynamic>> out) {
  // only reads from the lower half of the matrix
  int N1 = mat.rows();
  for (int j = 0; j < N1; j++) {
    out(N1 * j - j * (j - 1) / 2) = mat(j, j);
    for (int i = j + 1; i < N1; i++) {
      out(N1 * j - j * (j + 1) / 2 + i) = sqrt2 * mat(i, j);
    }
  }
}

template <>
void mat_to_tens<false>(const Ref<const Matrix<double, Dynamic, Dynamic>>& M,
                        Tensor<double, 3>& out) {
  // writes to the entire tensor
  int N1 = out.dimension(0); // matrix size
  int N2 = out.dimension(2); // batches
  for (int k = 0; k < N2; k++) {
    for (int j = 0; j < N1; j++) {
      for (int i = 0; i < j; i++) {
        out(i, j, k) = isqrt2 * M(N1 * i - i * (i + 1) / 2 + j, k);
      }
      out(j, j, k) = M(N1 * j - j * (j - 1) / 2, k);
      for (int i = j + 1; i < N1; i++) {
        out(i, j, k) = isqrt2 * M(N1 * j - j * (j + 1) / 2 + i, k);
      }
    }
  }
}

template <>
void tens_to_mat<false>(const TensorRef<const Tensor<double, 3>>& T,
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

template <>
void vec_to_mat<true>(const Ref<const Vector<double, Dynamic>>& vec,
                      Ref<Matrix<std::complex<double>, Dynamic, Dynamic>> out) {
  // only writes to the lower half of the matrix
  int N1 = out.rows();
  for (int j = 0; j < N1; j++) {
    out(j, j) = std::complex(vec(2 * N1 * j - j * (j - 1)),
                             vec(2 * N1 * j - j * (j - 1) + 1));
    for (int i = j + 1; i < N1; i++) {
      out(i, j) =
          std::complex(isqrt2 * vec(2 * N1 * j - j * (j + 1) + 2 * i),
                       isqrt2 * vec(2 * N1 * j - j * (j + 1) + 2 * i + 1));
    }
  }
}

template <>
void mat_to_vec<true>(
    const Ref<const Matrix<std::complex<double>, Dynamic, Dynamic>>& mat,
    Ref<Vector<double, Dynamic>> out) {
  // only reads from the lower half of the matrix
  int N1 = mat.rows();
  for (int j = 0; j < N1; j++) {
    out(2 * N1 * j - j * (j - 1)) = mat(j, j).real();
    out(2 * N1 * j - j * (j - 1) + 1) = mat(j, j).imag();
    for (int i = j + 1; i < N1; i++) {
      out(2 * N1 * j - j * (j + 1) + 2 * i) = sqrt2 * mat(i, j).real();
      out(2 * N1 * j - j * (j + 1) + 2 * i + 1) = sqrt2 * mat(i, j).imag();
    }
  }
}

template <>
void mat_to_tens<true>(const Ref<const Matrix<double, Dynamic, Dynamic>>& M,
                       Tensor<std::complex<double>, 3>& out) {
  // writes to the entire tensor
  int N1 = out.dimension(0); // matrix size
  int N2 = out.dimension(2); // batches
  for (int k = 0; k < N2; k++) {
    for (int j = 0; j < N1; j++) {
      for (int i = 0; i < j; i++) {
        out(i, j, k) =
            std::complex(isqrt2 * M(2 * N1 * i - i * (i + 1) + 2 * j, k),
                         isqrt2 * M(2 * N1 * i - i * (i + 1) + 2 * j + 1, k));
      }
      out(j, j, k) = std::complex(M(2 * N1 * j - j * (j - 1), k),
                                  M(2 * N1 * j - j * (j - 1) + 1, k));
      for (int i = j + 1; i < N1; i++) {
        out(i, j, k) =
            std::complex(isqrt2 * M(2 * N1 * j - j * (j + 1) + 2 * i, k),
                         isqrt2 * M(2 * N1 * j - j * (j + 1) + 2 * i + 1, k));
      }
    }
  }
}

template <>
void tens_to_mat<true>(
    const TensorRef<const Tensor<std::complex<double>, 3>>& T,
    Ref<Matrix<double, Dynamic, Dynamic>> out) {
  // only reads from the lower half of matrix i
  // the last dimension must be the batch dimension
  int N1 = T.dimension(0);
  int N2 = T.dimension(2);
  for (int k = 0; k < N2; k++) {
    for (int j = 0; j < N1; j++) {
      out(2 * N1 * j - j * (j - 1), k) = T(j, j, k).real();
      out(2 * N1 * j - j * (j - 1) + 1, k) = T(j, j, k).imag();
      for (int i = j + 1; i < N1; i++) {
        out(2 * N1 * j - j * (j + 1) + 2 * i, k) = sqrt2 * T(i, j, k).real();
        out(2 * N1 * j - j * (j + 1) + 2 * i + 1, k) =
            sqrt2 * T(i, j, k).imag();
      }
    }
  }
}
