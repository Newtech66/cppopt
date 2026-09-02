#include "conversions.hpp"

void vec_to_mat(const Vector<double, Dynamic> &vec,
                Matrix<double, Dynamic, Dynamic> &out) {
    int msz = out.rows();
    for (int i = 0; i < msz; i++) {
        for (int j = i; j < msz; j++) {
            out(j, i) = vec(j * (j + 1) / 2 + i);
        }
    }
}

void mat_to_vec(const Matrix<double, Dynamic, Dynamic> &mat,
                Vector<double, Dynamic> &out) {
    int msz = mat.rows();
    for (int i = 0; i < msz; i++) {
        for (int j = i; j < msz; j++) {
            out(j * (j + 1) / 2 + i) = mat(j, i);
        }
    }
}

void tens_to_mat(const Tensor<double, 3> &T,
                 Matrix<double, Dynamic, Dynamic> &out) {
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
    const DenseBase<Derived> &ref;
    int rows;
    MatToTensGen(const DenseBase<Derived> &M, int r) : ref(M), rows(r) {};
    double operator()(const array<Index, 3> &coords) const {
        auto [i, j] = std::minmax(coords[0], coords[1]);
        return ref(rows * i - i * (i - 1) / 2 + j - i, coords[2]);
    }
};

void mat_to_tens(const Matrix<double, Dynamic, Dynamic> &M,
                 Tensor<double, 3> &out) {
    int N1 = out.dimension(0); // matrix size
    int N2 = out.dimension(2); // batches
    out = out.generate(MatToTensGen(M, N1));
}
