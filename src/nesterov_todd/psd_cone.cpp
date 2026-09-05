#include "nesterov_todd/psd_cone.hpp"
#include "conversions.hpp"
#include <Eigen/Cholesky>
#include <Eigen/Eigenvalues>
#include <Eigen/SVD>

namespace Sym {
  PSD::PSD(const PSDData& data) : data(data) {
    // TODO: Handle Gfrag
    p.resize(data.matrix_size, data.matrix_size);
    pi.resizeLike(p);
    R.resizeLike(p);
    Ri.resizeLike(p);
    lam.resize(data.matrix_size);
    lamih.resizeLike(lam);
  }

  void PSD::default_point(Eigen::Ref<Vector> s, Eigen::Ref<Vector> z) const {
    mat_to_vec(Matrix::Identity(data.matrix_size, data.matrix_size), s);
    mat_to_vec(Matrix::Identity(data.matrix_size, data.matrix_size), z);
  }

  void PSD::set_point(const Eigen::Ref<const Vector>& s,
                      const Eigen::Ref<const Vector>& z) {
    Matrix S(data.matrix_size, data.matrix_size);
    Matrix Z(data.matrix_size, data.matrix_size);
    Matrix UZ(data.matrix_size, data.matrix_size);
    vec_to_mat(s, S);
    vec_to_mat(z, Z);
    // can we use LDLT here?
    Eigen::LLT<Matrix> cholS, cholZ;
    cholS.compute(S);
    cholZ.compute(Z);
    UZ = cholZ.matrixU();
    Eigen::BDCSVD<Matrix, Eigen::ComputeThinV> svd;
    UZ = UZ * cholS.matrixL();
    svd.compute(UZ);
    lam = svd.singularValues();
    lamih = lam.cwiseInverse().cwiseSqrt();
    R.noalias() = cholS.matrixL() * svd.matrixV() * lamih.asDiagonal();
    Ri.noalias() = lam.cwiseSqrt().asDiagonal() * svd.matrixV().adjoint();
    // the solve can be avoided using lamih.asDiagonal() *
    // svd.matrixU().adjoint() * UZ but this requires computing the U matrix in
    // the SVD
    cholS.matrixL().solveInPlace<Eigen::OnTheRight>(Ri);
    p.noalias() = R * R.transpose();
    pi.noalias() = Ri.transpose() * Ri;
  }

  void PSD::hessian_G_product(Eigen::Ref<Matrix> out) const {
    // pi_01 Gfrag_012 pi_01 (2 is the batch dimension)
    Eigen::Tensor<double, 3> Tout(data.matrix_size, data.matrix_size,
                                  out.cols());
    Eigen::TensorMap<const Eigen::Tensor<double, 2>> Tpi(
        pi.data(), data.matrix_size, data.matrix_size);
    Tout = Gfrag
               .contract(Tpi,
                         std::array<Eigen::IndexPair<int>, 1>{
                             Eigen::IndexPair<int>(1, 0)})
               .contract(Tpi, std::array<Eigen::IndexPair<int>, 1>{
                                  Eigen::IndexPair<int>(0, 1)});
    tens_to_mat(Tout, out);
  }

  void PSD::hessian_vector_product(const Eigen::Ref<const Vector>& v,
                                   Eigen::Ref<Vector> out) const {
    Matrix V(data.matrix_size, data.matrix_size);
    vec_to_mat(v, V);
    V = -pi * V.selfadjointView<Eigen::Lower>() * pi;
    mat_to_vec(V, out);
  }

  double PSD::lam_squared_norm() const { return lam.squaredNorm(); }

  double PSD::max_step_size(const Eigen::Ref<const Vector>& ds,
                            const Eigen::Ref<const Vector>& dz) const {
    Matrix dS(data.matrix_size, data.matrix_size);
    Matrix dZ(data.matrix_size, data.matrix_size);
    Matrix temp(data.matrix_size, data.matrix_size);
    vec_to_mat(ds, dS);
    vec_to_mat(dz, dZ);
    Eigen::SelfAdjointEigenSolver<Matrix> saes;
    temp = lamih.asDiagonal() * dS.selfadjointView<Eigen::Lower>() *
           lamih.asDiagonal();
    saes.compute(temp);
    double y_rho =
        *std::min_element(saes.eigenvalues().begin(), saes.eigenvalues().end());
    temp = lamih.asDiagonal() * dZ.selfadjointView<Eigen::Lower>() *
           lamih.asDiagonal();
    saes.compute(temp);
    double y_sig =
        *std::min_element(saes.eigenvalues().begin(), saes.eigenvalues().end());
    return 1 / std::max({0.0, -y_rho, -y_sig});
  }

  void PSD::compute_residual(double sig, double mu,
                             const Eigen::Ref<const Vector>& ds,
                             const Eigen::Ref<const Vector>& dz,
                             Eigen::Ref<Vector> out) const {
    out = (sig * mu) * p;
    out.noalias() -= R * lam.asDiagonal() * R.transpose();
    Matrix dS(data.matrix_size, data.matrix_size);
    Matrix dZ(data.matrix_size, data.matrix_size);
    Matrix temp(data.matrix_size, data.matrix_size);
    vec_to_mat(ds, dS);
    vec_to_mat(dz, dZ);
    temp.noalias() = dS.selfadjointView<Eigen::Lower>() *
                     (dZ.selfadjointView<Eigen::Lower>() * p);
    out -= (temp + temp.transpose()) / 2;
  }
} // namespace Sym
