#include "max_step_size.hpp"

void max_step_size(const PSD *cone,
                   const Eigen::Vector<double, Eigen::Dynamic> &ds,
                   const Eigen::Vector<double, Eigen::Dynamic> &dz) {
    Matrix<double, Dynamic, Dynamic> dS(matrix_size, matrix_size);
    Matrix<double, Dynamic, Dynamic> dZ(matrix_size, matrix_size);
    vec_to_mat(ds, dS);
    vec_to_mat(dz, dZ);
    Matrix<double, Dynamic, Dynamic> rho(matrix_size, matrix_size);
    Matrix<double, Dynamic, Dynamic> sig(matrix_size, matrix_size);
    rho.noalias() =
        lamih.asDiagonal() * dS.selfadjointView<Lower>() * lamih.asDiagonal();
    sig.noalias() =
        lamih.asDiagonal() * dZ.selfadjointView<Lower>() * lamih.asDiagonal();
    SelfAdjointEigenSolver<Matrix<double, Dynamic, Dynamic>> saes;
    saes.compute(rho);
    double y_rho =
        *std::min_element(saes.eigenvalues().begin(), saes.eigenvalues().end());
    saes.compute(sig);
    double y_sig =
        *std::min_element(saes.eigenvalues().begin(), saes.eigenvalues().end());
    return 1 / std::max({0.0, -y_rho, -y_sig});
}
