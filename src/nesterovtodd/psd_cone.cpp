#include <Eigen/Cholesky>
#include <Eigen/Core>
#include <Eigen/Eigenvalues>
#include <Eigen/SVD>
#include <core/conversions.hpp>
#include <core/ir.hpp>
#include <nesterovtodd/psd_cone.hpp>

namespace sym {
  template <bool is_complex>
  PSD<is_complex>::PSD(const PSDData& data, const Eigen::Ref<const RMatrix>& G)
      : matrix_size(data.matrix_size) {
    degree_ = data.degree();
    num_variables_ = data.num_variables();
    Gfrag.resize(matrix_size, matrix_size, G.cols());
    mat_to_tens<is_complex>(G, Gfrag);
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
    // Can we use LDLT here? Seems not.
    Eigen::LLT<IMatrix> cholS, cholZ;
    cholS.compute(S);
    cholZ.compute(Z);
    Eigen::BDCSVD<IMatrix, Eigen::ComputeThinV | Eigen::ComputeThinU> svd;
    UZ = cholZ.matrixU();
    UZ = UZ * cholS.matrixL();
    svd.compute(UZ);
    lam = svd.singularValues();
    lamih = lam.cwiseInverse().cwiseSqrt();
    R.noalias() = cholS.matrixL() * svd.matrixV() * lamih.asDiagonal();
    Ri.noalias() =
        lamih.asDiagonal() * svd.matrixU().adjoint() * cholZ.matrixU();
    p.noalias() = R * R.adjoint();
    pi.noalias() = Ri.adjoint() * Ri;
    for (int j = 0; j < matrix_size; j++) {
      for (int i = 0; i < matrix_size; i++) {
        gam(i, j) = 2 / (lam(i) + lam(j));
      }
    }
  }

  template <bool is_complex>
  void PSD<is_complex>::hessian_G_product(Eigen::Ref<RMatrix> out) const {
    // -pi_01 Gfrag_012 pi_01 (2 is the batch dimension)
    using namespace Eigen;
    Tensor<exttype, 3> Tout(matrix_size, matrix_size, out.cols());
    TensorMap<const Tensor<exttype, 2>> Tpi(pi.data(), matrix_size,
                                            matrix_size);
    constexpr array<IndexPair<int>, 1> prod_dims{IndexPair<int>(1, 0)};
    // The calculation went like pi_12 G_345 p_67 with contractions between
    // (2, 3) and (4, 6) resulting in Tout_157, i.e. the result must be
    // transposed.
    Tout = Tpi.contract(Gfrag, prod_dims)
               .contract(Tpi, prod_dims)
               .shuffle(std::array<Index, 3>{0, 2, 1});
    tens_to_mat<is_complex>(Tout, out);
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
    saes.compute(temp);
    double y_rho =
        *std::min_element(saes.eigenvalues().begin(), saes.eigenvalues().end());
    temp.noalias() = lamih.asDiagonal() * R.adjoint() *
                     dZ.template selfadjointView<Eigen::Lower>() * R *
                     lamih.asDiagonal();
    saes.compute(temp);
    double y_sig =
        *std::min_element(saes.eigenvalues().begin(), saes.eigenvalues().end());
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
