#include "compute_residual.hpp"

void compute_residual(const PSD *cone, double sig, double mu,
                      const Eigen::Vector<double, Eigen::Dynamic> &ds,
                      const Eigen::Vector<double, Eigen::Dynamic> &dz,
                      Eigen::Vector<double, Eigen::Dynamic> &out) {
    out = (sig * mu) * p;
    out.noalias() -= R * lam.asDiagonal() * R.transpose();
    Matrix<double, Dynamic, Dynamic> dS(matrix_size, matrix_size);
    Matrix<double, Dynamic, Dynamic> dZ(matrix_size, matrix_size);
    Matrix<double, Dynamic, Dynamic> temp(matrix_size, matrix_size);
    vec_to_mat(ds, dS);
    vec_to_mat(dz, dZ);
    temp.noalias() =
        dS.selfadjointView<Lower>() * (dZ.selfadjointView<Lower>() * p);
    out -= (temp + temp.transpose()) / 2;
}
