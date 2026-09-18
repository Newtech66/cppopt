#include "nesterovtodd/psd_cone.hpp"
#include "core/conversions.hpp"
#include <Eigen/Cholesky>
#include <Eigen/Core>
#include <Eigen/Eigenvalues>
#include <Eigen/SVD>
#include <Eigen/SparseCore>

namespace sym {
  template <>
  void PSD<false>::StHS(Eigen::Ref<RMatrix> out) const {
    
  }

  template <bool is_complex>
  PSD<is_complex>::PSD(
      const PSDData& data, const Eigen::Ref<const RMatrix>& denseG,
      const Eigen::Ref<const Eigen::SparseMatrix<double>>& sparseG)
      : matrix_size(data.matrix_size), denseG(denseG), sparseG(sparseG) {
    degree_ = data.degree();
    num_variables_ = data.num_variables();
    denseGtens.resize(matrix_size, matrix_size, denseG.cols());
    sparseGtens.resize(matrix_size, matrix_size, sparseG.cols());
    mat_to_tens<is_complex>(denseG, denseGtens);
    mat_to_tens<is_complex>(sparseG.toDense(), sparseGtens);
    p.resize(matrix_size, matrix_size);
    pi.resizeLike(p);
    R.resizeLike(p);
    Ri.resizeLike(p);
    gam.resizeLike(p);
    lam.resize(matrix_size);
    lamih.resizeLike(lam);
    Id.setIdentity(matrix_size, matrix_size);
  }

  template <bool is_complex>
  void PSD<is_complex>::default_point(Eigen::Ref<RVector> s,
                                      Eigen::Ref<RVector> z) const {
    mat_to_vec<is_complex>(Id, s);
    mat_to_vec<is_complex>(Id, z);
  }

  template <bool is_complex>
  void PSD<is_complex>::set_point(const Eigen::Ref<const RVector>& s,
                                  const Eigen::Ref<const RVector>& z) {
    IMatrix S(matrix_size, matrix_size);
    IMatrix Z(matrix_size, matrix_size);
    IMatrix UZ(matrix_size, matrix_size);
    vec_to_mat<is_complex>(s, S);
    vec_to_mat<is_complex>(z, Z);
    Eigen::LLT<IMatrix> cholS, cholZ;
    cholS.compute(S);
    cholZ.compute(Z);
    Eigen::BDCSVD<IMatrix, Eigen::ComputeThinV | Eigen::ComputeThinU> svd;
    UZ = cholZ.matrixL().adjoint();
    UZ = UZ * cholS.matrixL();
    svd.compute(UZ);
    lam = svd.singularValues();
    lamih = lam.cwiseInverse().cwiseSqrt();
    R.noalias() = cholS.matrixL() * svd.matrixV() * lamih.asDiagonal();
    Ri.noalias() = lamih.asDiagonal() * svd.matrixU().adjoint() *
                   cholZ.matrixL().adjoint();
    p.noalias() = R * R.adjoint();
    pi.noalias() = Ri.adjoint() * Ri;
    for (int j = 0; j < matrix_size; j++) {
      for (int i = 0; i < matrix_size; i++) {
        gam(i, j) = 2.0 / (lam(i) + lam(j));
      }
    }
  }

  template <bool is_complex>
  void PSD<is_complex>::Gt_hessian_G(Eigen::Ref<RMatrix> out) const {
    // [Dt]H[D S] = [DtHD DtHS]
    // [St]         [StHD StHS]
    auto N2 = denseG.cols();
    auto inds1 = Eigen::seqN(0, N2);
    auto inds2 = Eigen::seqN(N2, out.rows() - N2);
    Eigen::TensorMap<const Eigen::Tensor<exttype, 2>> Tpi(
        pi.data(), matrix_size, matrix_size);
    constexpr std::array<Eigen::IndexPair<int>, 1> prod_dims{
        Eigen::IndexPair<int>(1, 0)};
    RMatrix HD;
    HD.resizeLike(denseG);
    tens_to_mat<is_complex>(Tpi.contract(denseGtens, prod_dims)
                                .contract(Tpi, prod_dims)
                                .shuffle(std::array<Eigen::Index, 3>{0, 2, 1}),
                            HD);
    out(inds1, inds1) = denseG.transpose() * HD;
    out(inds2, inds1) = sparseG.transpose() * HD;
    StHS(out(inds2, inds2));
    // TODO: can this line be removed?
    out = out.selfadjointView<Eigen::Lower>();
  }

  template <bool is_complex>
  void
  PSD<is_complex>::hessian_vector_product(const Eigen::Ref<const RVector>& v,
                                          Eigen::Ref<RVector> out) const {
    IMatrix V(matrix_size, matrix_size);
    vec_to_mat<is_complex>(v, V);
    V = pi * V.template selfadjointView<Eigen::Lower>() * pi;
    mat_to_vec<is_complex>(V, out);
  }

  template <bool is_complex>
  void PSD<is_complex>::A_inv_hessian_At(Eigen::Ref<RMatrix> out) const {
    throw std::logic_error("The PSD cone does not implement (A H^-1 A.T) yet!");
  }

  template <bool is_complex>
  void PSD<is_complex>::inv_hessian_vector_product(
      const Eigen::Ref<const RVector>& v, Eigen::Ref<RVector> out) const {
    IMatrix V(matrix_size, matrix_size);
    vec_to_mat<is_complex>(v, V);
    V = p * V.template selfadjointView<Eigen::Lower>() * p;
    mat_to_vec<is_complex>(V, out);
  }

  template <bool is_complex> double PSD<is_complex>::lam_squared_norm() const {
    return lam.squaredNorm();
  }

  template <bool is_complex>
  double
  PSD<is_complex>::max_step_size(const Eigen::Ref<const RVector>& ds,
                                 const Eigen::Ref<const RVector>& dz) const {
    IMatrix dS(matrix_size, matrix_size);
    IMatrix dZ(matrix_size, matrix_size);
    IMatrix temp(matrix_size, matrix_size);
    vec_to_mat<is_complex>(ds, dS);
    vec_to_mat<is_complex>(dz, dZ);
    Eigen::SelfAdjointEigenSolver<IMatrix> saes;
    temp.noalias() = lamih.asDiagonal() * Ri *
                     dS.template selfadjointView<Eigen::Lower>() *
                     Ri.adjoint() * lamih.asDiagonal();
    saes.compute(temp, Eigen::EigenvaluesOnly);
    double y_rho = saes.eigenvalues()[0];
    temp.noalias() = lamih.asDiagonal() * R.adjoint() *
                     dZ.template selfadjointView<Eigen::Lower>() * R *
                     lamih.asDiagonal();
    saes.compute(temp, Eigen::EigenvaluesOnly);
    double y_sig = saes.eigenvalues()[0];
    return 1 / std::max({0.0, -y_rho, -y_sig});
  }

  template <bool is_complex>
  void PSD<is_complex>::compute_residual(double sig, double mu,
                                         const Eigen::Ref<const RVector>& s,
                                         const Eigen::Ref<const RVector>& z,
                                         const Eigen::Ref<const RVector>& ds,
                                         const Eigen::Ref<const RVector>& dz,
                                         Eigen::Ref<RVector> out) const {
    IMatrix dS(matrix_size, matrix_size);
    IMatrix dZ(matrix_size, matrix_size);
    IMatrix temp(matrix_size, matrix_size);
    vec_to_mat<is_complex>(ds, dS);
    vec_to_mat<is_complex>(dz, dZ);
    temp.noalias() = Ri * dS.template selfadjointView<Eigen::Lower>() *
                     dZ.template selfadjointView<Eigen::Lower>() * R;
    temp = Ri.adjoint() * temp.cwiseProduct(gam) * Ri;
    vec_to_mat<is_complex>(s, dS);
    vec_to_mat<is_complex>(z, dZ);
    mat_to_vec<is_complex>(-dZ - (temp + temp.adjoint()) / 2.0 +
                               sig * mu * dS.ldlt().solve(Id),
                           out);
  }
} // namespace sym

namespace sym {
  template class PSD<false>;
  template class PSD<true>;
} // namespace sym
