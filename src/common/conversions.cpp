#include "common/conversions.hpp"

using namespace Eigen;

void vec_to_mat(
    const Eigen::Ref<const Eigen::Vector<double, Eigen::Dynamic>>& vec,
    Eigen::Ref<Eigen::Matrix<double, Eigen::Dynamic, Eigen::Dynamic>> out) {
  int msz = out.rows();
  for (int i = 0; i < msz; i++) {
    for (int j = i; j < msz; j++) {
      out(j, i) = vec(j * (j + 1) / 2 + i);
    }
  }
}

void mat_to_vec(const Eigen::Ref<
                    const Eigen::Matrix<double, Eigen::Dynamic, Eigen::Dynamic>>
                    mat,
                Eigen::Ref<Eigen::Vector<double, Eigen::Dynamic>> out) {
  int msz = mat.rows();
  for (int i = 0; i < msz; i++) {
    for (int j = i; j < msz; j++) {
      out(j * (j + 1) / 2 + i) = mat(j, i);
    }
  }
}

void tens_to_mat(
    const Eigen::TensorRef<const Eigen::Tensor<double, 3>>& T,
    Eigen::Ref<Eigen::Matrix<double, Eigen::Dynamic, Eigen::Dynamic>> out) {
  int N1 = T.dimension(0);
  int N2 = T.dimension(2);
  for (int i = 0; i < N2; i++) {
    for (int j = 0; j < N1; j++) {
      for (int k = 0; k <= j; k++) {
        out(j * (j + 1) / 2 + k, i) = T(j, k, i);
      }
    }
  }
}

template <typename Derived> struct MatToTensGen {
  const DenseBase<Derived>& ref;
  int rows;
  MatToTensGen(const DenseBase<Derived>& M, int r) : ref(M), rows(r) {};

  double operator()(const array<Index, 3>& coords) const {
    auto [i, j] = std::minmax(coords[0], coords[1]);
    return ref(rows * i - i * (i - 1) / 2 + j - i, coords[2]);
  }
};

void mat_to_tens(Eigen::Matrix<double, Eigen::Dynamic, Eigen::Dynamic> M,
                 Eigen::Tensor<double, 3>& out) {
  int N1 = out.dimension(0); // matrix size
  int N2 = out.dimension(2); // batches
  TensorMap<Tensor<double, 2>> TM(M.data(), N1 * (N1 + 1) / 2, N2);
  out = out.generate(MatToTensGen(M, N1));
  for (int i = 0; i < N1; i++) {
    array<Index, 2> off1{i, 0};
    array<Index, 2> off2{N1 * i - i * (i - 1) / 2, 0};
    array<Index, 2> sz{N1 - i, N2};
    out.chip(i, 0).slice(off1, sz) = out.chip(i, 1).slice(off1, sz) =
        TM.slice(off2, sz);
  }
}
