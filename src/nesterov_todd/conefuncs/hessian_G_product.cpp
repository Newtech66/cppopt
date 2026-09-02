#include "hessian_G_product.hpp"

void hessian_G_product(
    const PSD *cone,
    Eigen::Matrix<double, Eigen::Dynamic, Eigen::Dynamic> &out) {
    // pi_01 Gfrag_012 pi_01 (2 is the batch dimension)
    Tensor<double, 3> Tout(matrix_size, matrix_size, out.cols());
    Tout = Gfrag.contract(Tpi, array<IndexPair<int>, 1>{IndexPair<int>(1, 0)})
               .contract(Tpi, array<IndexPair<int>, 1>{IndexPair<int>(0, 1)});
    tens_to_mat(Tout, out);
}
