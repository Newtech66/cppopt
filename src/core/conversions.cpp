#include "core/conversions.hpp"
#include <complex>

using namespace Eigen;

constexpr double sqrt2 = 1.4142135623730950488016887242096980786;
constexpr double isqrt2 = 0.70710678118654752440084436210484903928;

template <>
void vec_to_mat<false>(const Ref<const Vector<double, Dynamic>>& vec,
                       Ref<Matrix<double, Dynamic, Dynamic>> out) {
  int N1 = out.rows(); //< Matrix size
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
  int N1 = mat.rows(); //< Matrix size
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
  int N1 = out.dimension(0); //< Matrix size
  int N2 = out.dimension(2); //< Batch count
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
  int N1 = T.dimension(0); //< Matrix size
  int N2 = T.dimension(2); //< Batch count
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
  int N1 = out.rows(); //< Matrix size
  for (int j = 0; j < N1; j++) {
    out(j, j) = std::complex(vec(2 * N1 * j - j * j), 0.0);
    for (int i = j + 1; i < N1; i++) {
      out(i, j) =
          std::complex(isqrt2 * vec(2 * N1 * j - j * j + 2 * (i - j) - 1),
                       isqrt2 * vec(2 * N1 * j - j * j + 2 * (i - j)));
    }
  }
}

template <>
void mat_to_vec<true>(
    const Ref<const Matrix<std::complex<double>, Dynamic, Dynamic>>& mat,
    Ref<Vector<double, Dynamic>> out) {
  // only reads from the lower half of the matrix
  int N1 = mat.rows(); //< Matrix size
  for (int j = 0; j < N1; j++) {
    out(2 * N1 * j - j * j) = mat(j, j).real();
    for (int i = j + 1; i < N1; i++) {
      out(2 * N1 * j - j * j + 2 * (i - j) - 1) = sqrt2 * mat(i, j).real();
      out(2 * N1 * j - j * j + 2 * (i - j)) = sqrt2 * mat(i, j).imag();
    }
  }
}

template <>
void mat_to_tens<true>(const Ref<const Matrix<double, Dynamic, Dynamic>>& M,
                       Tensor<std::complex<double>, 3>& out) {
  int N1 = out.dimension(0); //< Matrix size
  int N2 = out.dimension(2); //< Batch count
  for (int k = 0; k < N2; k++) {
    for (int j = 0; j < N1; j++) {
      for (int i = 0; i < j; i++) {
        out(i, j, k) =
            std::complex(isqrt2 * M(2 * N1 * i - i * i + 2 * (j - i) - 1, k),
                         -isqrt2 * M(2 * N1 * i - i * i + 2 * (j - i), k));
      }
      out(j, j, k) = std::complex(M(2 * N1 * j - j * j, k), 0.0);
      for (int i = j + 1; i < N1; i++) {
        out(i, j, k) =
            std::complex(isqrt2 * M(2 * N1 * j - j * j + 2 * (i - j) - 1, k),
                         isqrt2 * M(2 * N1 * j - j * j + 2 * (i - j), k));
      }
    }
  }
}

template <>
void tens_to_mat<true>(
    const TensorRef<const Tensor<std::complex<double>, 3>>& T,
    Ref<Matrix<double, Dynamic, Dynamic>> out) {
  int N1 = T.dimension(0); //< Matrix size
  int N2 = T.dimension(2); //< Batch count
  for (int k = 0; k < N2; k++) {
    for (int j = 0; j < N1; j++) {
      out(2 * N1 * j - j * j, k) = T(j, j, k).real();
      for (int i = j + 1; i < N1; i++) {
        out(2 * N1 * j - j * j + 2 * (i - j) - 1, k) =
            sqrt2 * T(i, j, k).real();
        out(2 * N1 * j - j * j + 2 * (i - j), k) = sqrt2 * T(i, j, k).imag();
      }
    }
  }
}
