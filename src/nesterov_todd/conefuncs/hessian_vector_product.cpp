#include "hessian_vector_product.hpp"

void hessian_vector_product(const PSD *cone,
                            const Eigen::Vector<double, Eigen::Dynamic> &v,
                            Eigen::Vector<double, Eigen::Dynamic> &out) {
    Matrix<double, Dynamic, Dynamic> V(matrix_size, matrix_size);
    vec_to_mat(v, V);
    V = -pi * V.selfadjointView<Lower>() * pi;
    mat_to_vec(V, out);
}
