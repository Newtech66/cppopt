#include "nesterovtodd/psd_cone.hpp"
#include "core/conversions.hpp"
#include <Eigen/Cholesky>
#include <Eigen/Core>
#include <Eigen/Eigenvalues>
#include <Eigen/SVD>
#include <Eigen/SparseCore>
#include <complex>

constexpr double sqrt2 = 1.4142135623730950488016887242096980786;
constexpr double isqrt2 = 0.70710678118654752440084436210484903928;

namespace sym {
  template <> void PSD<false>::StHS(Eigen::Ref<RMatrix> out) const {
    out.setZero();
    int nnz = sparseG.nonZeros();
    for (int i = 0; i < nnz; i++) {
      auto [ia, ja, a] = index_lookup[i];
      if (ia != ja) {
        for (int j = i; j < nnz; j++) {
          auto [ib, jb, b] = index_lookup[j];
          if (ib != jb) {
            out(b, a) += vals[i] * vals[j] *
                         (pi(ib, ia) * pi(jb, ja) + pi(jb, ia) * pi(ib, ja));
          } else {
            out(b, a) += sqrt2 * vals[i] * vals[j] * pi(ia, ib) * pi(ja, ib);
          }
        }
      } else {
        for (int j = i; j < nnz; j++) {
          auto [ib, jb, b] = index_lookup[j];
          if (ib != jb) {
            out(b, a) += sqrt2 * vals[i] * vals[j] * pi(ib, ia) * pi(jb, ia);
          } else {
            out(b, a) += vals[i] * vals[j] * pi(ib, ia) * pi(ib, ia);
          }
        }
      }
    }
    out.triangularView<Eigen::StrictlyLower>() = (out + out.transpose()).eval();
  }

  template <> void PSD<true>::StHS(Eigen::Ref<RMatrix> out) const {
    out.setZero();
    int nnz = sparseG.nonZeros();
    for (int i = 0; i < nnz; i++) {
      auto [ia, ja, a] = index_lookup[i];
      bool ca = cmplx_id[i];
      for (int j = i; j < nnz; j++) {
        auto [ib, jb, b] = index_lookup[j];
        bool cb = cmplx_id[j];
        if (ia != ja) {
          if (ib != jb) {
            if (ca) {
              if (cb) {
                out(b, a) += vals[i] * vals[j] *
                             (pi(ib, ia).real() * pi(jb, ja).real() +
                              pi(ib, ia).imag() * pi(jb, ja).imag() -
                              pi(jb, ia).real() * pi(ib, ja).real() -
                              pi(jb, ia).imag() * pi(ib, ja).imag());
              } else {
                out(b, a) += vals[i] * vals[j] *
                             (-pi(ib, ia).imag() * pi(jb, ja).real() +
                              pi(ib, ia).real() * pi(jb, ja).imag() -
                              pi(jb, ia).imag() * pi(ib, ja).real() +
                              pi(jb, ia).real() * pi(ib, ja).imag());
              }
            } else {
              if (cb) {
                out(b, a) -= vals[i] * vals[j] *
                             (-pi(ib, ia).imag() * pi(jb, ja).real() +
                              pi(ib, ia).real() * pi(jb, ja).imag() +
                              pi(jb, ia).imag() * pi(ib, ja).real() -
                              pi(jb, ia).real() * pi(ib, ja).imag());
              } else {
                out(b, a) += vals[i] * vals[j] *
                             (pi(ib, ia).real() * pi(jb, ja).real() +
                              pi(ib, ia).imag() * pi(jb, ja).imag() +
                              pi(jb, ia).real() * pi(ib, ja).real() +
                              pi(jb, ia).imag() * pi(ib, ja).imag());
              }
            }
          } else {
            if (ca) {
              out(b, a) += sqrt2 * vals[i] * vals[j] *
                           (pi(ia, ib).imag() * pi(ja, ib).real() -
                            pi(ia, ib).real() * pi(ja, ib).imag());
            } else {
              out(b, a) += sqrt2 * vals[i] * vals[j] *
                           (pi(ia, ib).real() * pi(ja, ib).real() +
                            pi(ia, ib).imag() * pi(ja, ib).imag());
            }
          }
        } else {
          if (ib != jb) {
            if (cb) {
              out(b, a) -= isqrt2 * vals[i] * vals[j] *
                           (-pi(ib, ia).imag() * pi(jb, ia).real() +
                            pi(ib, ia).real() * pi(jb, ia).imag() +
                            pi(jb, ia).imag() * pi(ib, ia).real() -
                            pi(jb, ia).real() * pi(ib, ia).imag());
            } else {
              out(b, a) += isqrt2 * vals[i] * vals[j] *
                           (pi(ia, ib).real() * pi(jb, ia).real() -
                            pi(ia, ib).imag() * pi(jb, ia).imag() +
                            pi(ia, jb).real() * pi(ib, ia).real() -
                            pi(ia, jb).imag() * pi(ib, ia).imag());
            }
          } else {
            out(b, a) += vals[i] * vals[j] *
                         (pi(ia, ib).real() * pi(ia, ib).real() +
                          pi(ia, ib).imag() * pi(ia, ib).imag());
          }
        }
      }
    }
    // out.triangularView<Eigen::StrictlyLower>() = (out + out()).eval();
  }

  template <bool is_complex> void PSD<is_complex>::generate_index_lookup() {
    int nnz = sparseG.nonZeros();
    index_lookup.reserve(nnz);
    vals.reserve(nnz);
    if constexpr (is_complex) {
      cmplx_id.reserve(nnz);
      for (int a = 0; a < matrix_size; a++) {
        for (Eigen::SparseMatrix<double, Eigen::RowMajor>::InnerIterator ita(
                 sparseG, a);
             ita; ++ita) {
          vals.push_back(ita.value());
          index_lookup.push_back({a, a, static_cast<int>(ita.col())});
          cmplx_id.push_back(false);
        }
      }
      for (int a = matrix_size, i = 1, j = 0; a < sparseG.outerSize(); a += 2) {
        for (Eigen::SparseMatrix<double, Eigen::RowMajor>::InnerIterator ita(
                 sparseG, a);
             ita; ++ita) {
          vals.push_back(ita.value());
          index_lookup.push_back({i, j, static_cast<int>(ita.col())});
          cmplx_id.push_back(false);
        }
        if (i == matrix_size - 1) {
          j++;
          i = j + 1;
        } else {
          i++;
        }
      }
      for (int a = matrix_size + 1, i = 1, j = 0; a < sparseG.outerSize();
           a += 2) {
        for (Eigen::SparseMatrix<double, Eigen::RowMajor>::InnerIterator ita(
                 sparseG, a);
             ita; ++ita) {
          vals.push_back(ita.value());
          index_lookup.push_back({i, j, static_cast<int>(ita.col())});
          cmplx_id.push_back(true);
        }
        if (i == matrix_size - 1) {
          j++;
          i = j + 1;
        } else {
          i++;
        }
      }
    } else {
      for (int a = 0; a < matrix_size; a++) {
        for (Eigen::SparseMatrix<double, Eigen::RowMajor>::InnerIterator ita(
                 sparseG, a);
             ita; ++ita) {
          vals.push_back(ita.value());
          index_lookup.push_back({a, a, static_cast<int>(ita.col())});
        }
      }
      for (int a = matrix_size, i = 1, j = 0; a < sparseG.outerSize(); a++) {
        for (Eigen::SparseMatrix<double, Eigen::RowMajor>::InnerIterator ita(
                 sparseG, a);
             ita; ++ita) {
          vals.push_back(ita.value());
          index_lookup.push_back({i, j, static_cast<int>(ita.col())});
        }
        if (i == matrix_size - 1) {
          j++;
          i = j + 1;
        } else {
          i++;
        }
      }
    }
  }

  template <bool is_complex>
  PSD<is_complex>::PSD(
      const PSDData& data, const Eigen::Ref<const RMatrix>& denseG,
      const Eigen::Ref<const Eigen::SparseMatrix<double>>& sparseG)
      : matrix_size(data.matrix_size), denseG(denseG), sparseG(sparseG) {
    degree_ = data.degree();
    num_variables_ = data.num_variables();
    denseGtens.resize(matrix_size, matrix_size, denseG.cols());
    m2t<is_complex>(denseG, denseGtens);
    p.resize(matrix_size, matrix_size);
    pi.resizeLike(p);
    R.resizeLike(p);
    Ri.resizeLike(p);
    gam.resizeLike(p);
    chi.resizeLike(p);
    lamih.resize(matrix_size);
    generate_index_lookup();
  }

  template <bool is_complex>
  void PSD<is_complex>::default_point(Eigen::Ref<RVector> s,
                                      Eigen::Ref<RVector> z) const {
    m2v<is_complex>(IMatrix::Identity(matrix_size, matrix_size), s);
    m2v<is_complex>(IMatrix::Identity(matrix_size, matrix_size), z);
  }

  template <bool is_complex>
  void PSD<is_complex>::set_point(const Eigen::Ref<const RVector>& s,
                                  const Eigen::Ref<const RVector>& z) {
    IMatrix S(matrix_size, matrix_size);
    IMatrix Z(matrix_size, matrix_size);
    IMatrix UZ(matrix_size, matrix_size);
    v2m<is_complex>(s, S);
    v2m<is_complex>(z, Z);
    Eigen::LLT<IMatrix> cholS, cholZ;
    cholS.compute(S);
    cholZ.compute(Z);
    Eigen::BDCSVD<IMatrix, Eigen::ComputeThinV | Eigen::ComputeThinU> svd;
    UZ = cholZ.matrixL().adjoint();
    UZ = UZ * cholS.matrixL();
    svd.compute(UZ);
    RVector lam = svd.singularValues();
    lamSquaredNorm = lam.squaredNorm();
    lamih = lam.cwiseInverse().cwiseSqrt();
    R.noalias() = cholS.matrixL() * svd.matrixV();
    R *= lamih.asDiagonal();
    Ri.noalias() = svd.matrixU().adjoint() * cholZ.matrixL().adjoint();
    Ri = lamih.asDiagonal() * Ri;
    p.noalias() = R * R.adjoint();
    pi.noalias() = Ri.adjoint() * Ri;
    for (int j = 0; j < matrix_size; j++) {
      for (int i = 0; i < matrix_size; i++) {
        gam(i, j) = 2.0 / (lam(i) + lam(j));
      }
    }
    chi.triangularView<Eigen::Lower>() = lamih * lamih.transpose();
  }

  template <bool is_complex>
  void PSD<is_complex>::Gt_hessian_G(Eigen::Ref<RMatrix> out) const {
    // [Dt]H[D S] = [DtHD DtHS]
    // [St]         [StHD StHS]
    auto inds1 = Eigen::seqN(0, denseG.cols());
    auto inds2 = Eigen::seqN(denseG.cols(), sparseG.cols());
    Eigen::TensorMap<const Eigen::Tensor<exttype, 2>> Tpi(
        pi.data(), matrix_size, matrix_size);
    constexpr std::array<Eigen::IndexPair<int>, 1> prod_dims{
        Eigen::IndexPair<int>(1, 0)};
    RMatrix HD;
    HD.resizeLike(denseG);
    t2m<is_complex>(Tpi.contract(denseGtens, prod_dims)
                        .contract(Tpi, prod_dims)
                        .shuffle(std::array<Eigen::Index, 3>{0, 2, 1}),
                    HD);
    out(inds1, inds1).noalias() = denseG.transpose() * HD;
    out(inds2, inds1).noalias() = sparseG.transpose() * HD;
    StHS(out(inds2, inds2));
    out = out.selfadjointView<Eigen::Lower>();
  }

  template <bool is_complex>
  void
  PSD<is_complex>::hessian_vector_product(const Eigen::Ref<const RVector>& v,
                                          Eigen::Ref<RVector> out) const {
    IMatrix V(matrix_size, matrix_size);
    v2m<is_complex>(v, V);
    m2v<is_complex>(pi * V.template selfadjointView<Eigen::Lower>() * pi, out);
  }

  template <bool is_complex>
  void PSD<is_complex>::A_inv_hessian_At(Eigen::Ref<RMatrix> out) const {
    throw std::logic_error("The PSD cone does not implement (A H^-1 A.T) yet!");
  }

  template <bool is_complex>
  void PSD<is_complex>::inv_hessian_vector_product(
      const Eigen::Ref<const RVector>& v, Eigen::Ref<RVector> out) const {
    IMatrix V(matrix_size, matrix_size);
    v2m<is_complex>(v, V);
    m2v<is_complex>(p * V.template selfadjointView<Eigen::Lower>() * p, out);
  }

  template <bool is_complex> double PSD<is_complex>::lam_squared_norm() const {
    return lamSquaredNorm;
  }

  template <bool is_complex>
  double
  PSD<is_complex>::max_step_size(const Eigen::Ref<const RVector>& ds,
                                 const Eigen::Ref<const RVector>& dz) const {
    IMatrix dS(matrix_size, matrix_size);
    IMatrix dZ(matrix_size, matrix_size);
    IMatrix temp(matrix_size, matrix_size);
    v2m<is_complex>(ds, dS);
    v2m<is_complex>(dz, dZ);
    Eigen::SelfAdjointEigenSolver<IMatrix> saes;
    temp.noalias() =
        Ri * dS.template selfadjointView<Eigen::Lower>() * Ri.adjoint();
    temp.template triangularView<Eigen::Lower>() = temp.cwiseProduct(chi);
    saes.compute(temp, Eigen::EigenvaluesOnly);
    double y_rho = saes.eigenvalues()[0];
    temp.noalias() =
        R.adjoint() * dZ.template selfadjointView<Eigen::Lower>() * R;
    temp.template triangularView<Eigen::Lower>() = temp.cwiseProduct(chi);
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
    v2m<is_complex>(ds, dS);
    v2m<is_complex>(dz, dZ);
    temp.noalias() = Ri * dS.template selfadjointView<Eigen::Lower>() *
                     dZ.template selfadjointView<Eigen::Lower>() * R;
    temp = Ri.adjoint() * temp.cwiseProduct(gam) * Ri;
    v2m<is_complex>(s, dS);
    v2m<is_complex>(z, dZ);
    m2v<is_complex>(
        -dZ - (temp + temp.adjoint()) / 2.0 +
            sig * mu *
                dS.ldlt().solve(IMatrix::Identity(matrix_size, matrix_size)),
        out);
  }
} // namespace sym

namespace sym {
  template class PSD<false>;
  template class PSD<true>;
} // namespace sym
