#include "psd_cone.hpp"
#include <Eigen/Cholesky>
#include <Eigen/Eigenvalues>
#include <algorithm>

void PSDCone::set_point(const Ref<const Vector<double, Dynamic>> &s) {
    // vec_to_mat(s, p);
    // pi.setIdentity();
    // p.ldlt().solveInPlace(pi);
}

void PSDCone::hessian_G_product(Matrix<double, Dynamic, Dynamic> &out) const {
    // pi_01 Gfrag_012 pi_01 (2 is the batch dimension)
    Tensor<double, 3> Tout(matrix_size, matrix_size, out.cols());
    Tout = Gfrag.contract(Tpi, array<IndexPair<int>, 1>{IndexPair<int>(1, 0)})
               .contract(Tpi, array<IndexPair<int>, 1>{IndexPair<int>(0, 1)});
    tens_to_mat(Tout, out);
}

void PSDCone::hessian_vector_product(const Ref<const Vector<double, Dynamic>> &v,
                                     Vector<double, Dynamic> &out) const {
    if (last_called == SolversEnum::NesterovTodd) {
        hessian_vector_product_nt(v, out);
    }
}

void PSDCone::hessian_vector_product_nt(const Ref<const Vector<double, Dynamic>> &v,
                                        Vector<double, Dynamic> &out) const {
    Matrix<double, Dynamic, Dynamic> V(matrix_size, matrix_size);
    vec_to_mat(v, V);
    V = -pi * V.selfadjointView<Lower>() * pi;
    mat_to_vec(V, out);
}

void PSDCone::set_point_nt(const Ref<const Vector<double, Dynamic>> &s,
                           const Ref<const Vector<double, Dynamic>> &z) {
    Matrix<double, Dynamic, Dynamic> S(matrix_size, matrix_size);
    Matrix<double, Dynamic, Dynamic> Z(matrix_size, matrix_size);
    Matrix<double, Dynamic, Dynamic> UZ(matrix_size, matrix_size);
    vec_to_mat(s, S);
    vec_to_mat(z, Z);
    // can we use LDLT here?
    LLT<Matrix<double, Dynamic, Dynamic>> cholS, cholZ;
    cholS.compute(S);
    cholZ.compute(Z);
    UZ = cholZ.matrixU();
    BDCSVD<Matrix<double, Dynamic, Dynamic>, ComputeThinV> svd;
    UZ = UZ * cholS.matrixL();
    svd.compute(UZ);
    lam = svd.singularValues();
    lamih = lam.cwiseInverse().cwiseSqrt();
    R.noalias() = cholS.matrixL() * svd.matrixV() * lamih.asDiagonal();
    Ri.noalias() = lam.cwiseSqrt().asDiagonal() * svd.matrixV().adjoint();
    // the solve can be avoided using lamih.asDiagonal() * svd.matrixU().adjoint() * UZ
    // but this requires computing the U matrix in the SVD
    cholS.matrixL().solveInPlace<OnTheRight>(Ri);
    p.noalias() = R * R.transpose();
    pi.noalias() = Ri.transpose() * Ri;
}

double PSDCone::max_step_size(const Ref<const Vector<double, Dynamic>> &ds,
                              const Ref<const Vector<double, Dynamic>> &dz) const {
    Matrix<double, Dynamic, Dynamic> dS(matrix_size, matrix_size);
    Matrix<double, Dynamic, Dynamic> dZ(matrix_size, matrix_size);
    vec_to_mat(ds, dS);
    vec_to_mat(dz, dZ);
    Matrix<double, Dynamic, Dynamic> rho(matrix_size, matrix_size);
    Matrix<double, Dynamic, Dynamic> sig(matrix_size, matrix_size);
    rho.noalias() = lamih.asDiagonal() * dS.selfadjointView<Lower>() * lamih.asDiagonal();
    sig.noalias() = lamih.asDiagonal() * dZ.selfadjointView<Lower>() * lamih.asDiagonal();
    SelfAdjointEigenSolver<Matrix<double, Dynamic, Dynamic>> saes;
    saes.compute(rho);
    double y_rho = *std::min_element(saes.eigenvalues().begin(), saes.eigenvalues().end());
    saes.compute(sig);
    double y_sig = *std::min_element(saes.eigenvalues().begin(), saes.eigenvalues().end());
    return 1 / std::max({0.0, -y_rho, -y_sig});
}

void PSDCone::compute_residual_nt(double sig, double mu,
                                  const Ref<const Vector<double, Dynamic>> &ds,
                                  const Ref<const Vector<double, Dynamic>> &dz,
                                  Vector<double, Dynamic> &out) const {
    out = (sig * mu) * p;
    out.noalias() -= R * lam.asDiagonal() * R.transpose();
    Matrix<double, Dynamic, Dynamic> dS(matrix_size, matrix_size);
    Matrix<double, Dynamic, Dynamic> dZ(matrix_size, matrix_size);
    Matrix<double, Dynamic, Dynamic> temp(matrix_size, matrix_size);
    vec_to_mat(ds, dS);
    vec_to_mat(dz, dZ);
    temp.noalias() = dS.selfadjointView<Lower>() * (dZ.selfadjointView<Lower>() * p);
    out -= (temp + temp.transpose()) / 2;
}
