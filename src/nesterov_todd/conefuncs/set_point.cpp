#include "set_point.hpp"

void set_point(PSD *cone, const Eigen::Vector<double, Eigen::Dynamic> &s,
               const Eigen::Vector<double, Eigen::Dynamic> &z) {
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
    // the solve can be avoided using lamih.asDiagonal() *
    // svd.matrixU().adjoint() * UZ but this requires computing the U matrix in
    // the SVD
    cholS.matrixL().solveInPlace<OnTheRight>(Ri);
    p.noalias() = R * R.transpose();
    pi.noalias() = Ri.transpose() * Ri;
}
