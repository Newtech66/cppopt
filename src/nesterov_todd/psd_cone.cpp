#include "nesterov_todd/psd_cone.hpp"
#include "common/conversions.hpp"
#include <Eigen/Cholesky>
#include <Eigen/Core>
#include <Eigen/Eigenvalues>
#include <Eigen/SVD>

namespace Sym {
  PSD::PSD(const PSDData& data, const Eigen::Ref<const Matrix>& G)
      : matrix_size(data.matrix_size) {
    degree_ = data.degree();
    num_variables_ = data.num_variables();
    // TODO: Handle Gfrag
    Gfrag.resize(matrix_size, matrix_size, G.cols());
    mat_to_tens(G, Gfrag);
    p.resize(matrix_size, matrix_size);
    pi.resizeLike(p);
    R.resizeLike(p);
    Ri.resizeLike(p);
    gam.resizeLike(p);
    lam.resize(matrix_size);
    lamih.resizeLike(lam);
    Id.setIdentity(matrix_size, matrix_size);
  }

  void PSD::default_point(Eigen::Ref<Vector> s, Eigen::Ref<Vector> z) const {
    mat_to_vec(Id, s);
    mat_to_vec(Id, z);
  }

  void PSD::set_point(const Eigen::Ref<const Vector>& s,
                      const Eigen::Ref<const Vector>& z) {
    Matrix S(matrix_size, matrix_size);
    Matrix Z(matrix_size, matrix_size);
    Matrix UZ(matrix_size, matrix_size);
    vec_to_mat(s, S);
    vec_to_mat(z, Z);
    // TODO: can we use LDLT here?
    Eigen::LLT<Matrix> cholS, cholZ;
    cholS.compute(S);
    cholZ.compute(Z);
    Eigen::BDCSVD<Matrix, Eigen::ComputeThinV | Eigen::ComputeThinU> svd;
    UZ = cholZ.matrixU();
    UZ = UZ * cholS.matrixL();
    svd.compute(UZ);
    lam = svd.singularValues();
    lamih = lam.cwiseInverse().cwiseSqrt();
    R.noalias() = cholS.matrixL() * svd.matrixV() * lamih.asDiagonal();
    // the solve can be avoided using lamih.asDiagonal() *
    // svd.matrixU().adjoint() * cholZ.matrixU() but this requires computing the
    // U matrix in the SVD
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

  void PSD::hessian_G_product(Eigen::Ref<Matrix> out) const {
    // -pi_01 Gfrag_012 pi_01 (2 is the batch dimension)
    using namespace Eigen;
    Tensor<double, 3> Tout(matrix_size, matrix_size, out.cols());
    TensorMap<const Tensor<double, 2>> Tpi(pi.data(), matrix_size, matrix_size);
    constexpr array<IndexPair<int>, 1> prod_dims{IndexPair<int>(1, 0)};
    // The calculation went like pi_12 G_345 p_67 with contractions between
    // (2, 3) and (4, 6) resulting in Tout_157, i.e. the result must be
    // transposed. TODO: Handle complex cases later.
    Tout = Tpi.contract(Gfrag, prod_dims)
               .contract(Tpi, prod_dims)
               .shuffle(std::array<Index, 3>{0, 2, 1});
    tens_to_mat(Tout, out);
  }

  void PSD::hessian_vector_product(const Eigen::Ref<const Vector>& v,
                                   Eigen::Ref<Vector> out) const {
    Matrix V(matrix_size, matrix_size);
    vec_to_mat(v, V);
    V = pi * V.selfadjointView<Eigen::Lower>() * pi;
    mat_to_vec(V, out);
  }

  double PSD::lam_squared_norm() const { return lam.squaredNorm(); }

  double PSD::max_step_size(const Eigen::Ref<const Vector>& ds,
                            const Eigen::Ref<const Vector>& dz) const {
    Matrix dS(matrix_size, matrix_size);
    Matrix dZ(matrix_size, matrix_size);
    Matrix temp(matrix_size, matrix_size);
    vec_to_mat(ds, dS);
    vec_to_mat(dz, dZ);
    Eigen::SelfAdjointEigenSolver<Matrix> saes;
    temp.noalias() = lamih.asDiagonal() * Ri *
                     dS.selfadjointView<Eigen::Lower>() * Ri.adjoint() *
                     lamih.asDiagonal();
    saes.compute(temp);
    double y_rho =
        *std::min_element(saes.eigenvalues().begin(), saes.eigenvalues().end());
    temp.noalias() = lamih.asDiagonal() * R.adjoint() *
                     dZ.selfadjointView<Eigen::Lower>() * R *
                     lamih.asDiagonal();
    saes.compute(temp);
    double y_sig =
        *std::min_element(saes.eigenvalues().begin(), saes.eigenvalues().end());
    return 1 / std::max({0.0, -y_rho, -y_sig});
  }

  void PSD::compute_residual(double sig, double mu,
                             const Eigen::Ref<const Vector>& s,
                             const Eigen::Ref<const Vector>& z,
                             const Eigen::Ref<const Vector>& ds,
                             const Eigen::Ref<const Vector>& dz,
                             Eigen::Ref<Vector> out) const {
    Matrix dS(matrix_size, matrix_size);
    Matrix dZ(matrix_size, matrix_size);
    Matrix temp(matrix_size, matrix_size);
    vec_to_mat(ds, dS);
    vec_to_mat(dz, dZ);
    temp.noalias() = Ri * dS.selfadjointView<Eigen::Lower>() *
                     dZ.selfadjointView<Eigen::Lower>() * R;
    temp = Ri.adjoint() * temp.cwiseProduct(gam) * Ri;
    vec_to_mat(s, dS);
    vec_to_mat(z, dZ);
    mat_to_vec(-dZ - (temp + temp.adjoint()) / 2.0 +
                   sig * mu *
                       dS.selfadjointView<Eigen::Lower>().ldlt().solve(Id),
               out);
  }
} // namespace Sym

/*
W^-1 L diam ((W^-T s) circ (W z))
W^-1 L diam ((R^-1 s R^-T) circ (R^T z R))
Let U = (R^-1 s R^-T) and V = R^T z R
W^-1 L diam((UV + (UV).H) / 2)
UV = R^-1 sz R
L diam UV = Q
Ri.H [(Q + Q.H) / 2] Ri
Ri.H Q Ri + Ri.H Q.H Ri
          = (Ri.H Q Ri).H
Ri.H Q Ri = P
(P + P.H) / 2

r = c (a dot b)
r_ij = c_ik a_kj b_kj
r = ((ca) dot b)
r_ij = c_ik a_kj b_ij
*/
