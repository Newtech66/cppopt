#include "nesterovtodd/psd_cone.hpp"
#include "core/conversions.hpp"
#include <Eigen/Cholesky>
#include <Eigen/Core>
#include <Eigen/Eigenvalues>
#include <Eigen/SVD>
#include <Eigen/SparseCore>
#include <algorithm>
#include <complex>

constexpr double sqrt2 = 1.4142135623730950488016887242096980786;

namespace sym {
  template <> void PSD<false>::StHS(Eigen::Ref<RMatrix> out) const {
    out.triangularView<Eigen::Lower>().setZero();
    int cols = sparseG.cols();
    for (int a = 0; a < cols; a++) {
      for (int b = a; b < cols; b++) {
        for (int k = column_offsets[a]; k < column_offsets[a + 1]; k++) {
          auto [ia, ja] = index_lookup[k];
          for (int l = column_offsets[b]; l < column_offsets[b + 1]; l++) {
            auto [ib, jb] = index_lookup[l];
            if (ia != ja and ib != jb) {
              out(b, a) += vals[k] * vals[l] *
                           (pi(ia, ib) * pi(jb, ja) + pi(ia, jb) * pi(ib, ja));
            } else if (ia == ja and ib == jb) {
              out(b, a) += vals[k] * vals[l] * pi(ib, ia) * pi(ib, ia);
            } else {
              out(b, a) += sqrt2 * vals[k] * vals[l] * pi(ib, ia) * pi(jb, ja);
            }
          }
        }
      }
    }
    out.triangularView<Eigen::StrictlyUpper>() =
        out.triangularView<Eigen::StrictlyLower>().transpose();
  }

  template <> void PSD<true>::StHS(Eigen::Ref<RMatrix> out) const {
    int cols = sparseG.cols();
#pragma omp parallel loop
    for (int a = 0; a < cols; a++) {
      double res = 0.0;
      for (int k = column_offsets[a]; k < column_offsets[a + 1]; k++) {
        auto [ia, ja] = index_lookup[k];
        if (ia == ja) {
          res += vals[k].real() * vals[k].real() * std::norm(pi(ia, ia));
          for (int l = k + 1; l < column_offsets[a + 1]; l++) {
            auto [ib, jb] = index_lookup[l];
            if (ib == jb) {
              res +=
                  2 * vals[k].real() * vals[l].real() * std::norm(pi(ib, ia));
            } else {
              auto h = vals[l] * pi(ia, ib) * pi(jb, ia);
              res += 2 * sqrt2 * vals[k].real() * h.real();
            }
          }
        } else {
          auto xx = pi(ia, ia) * pi(ja, ja);
          auto zz = pi(ia, ja) * pi(ia, ja);
          res += vals[k].real() * vals[k].real() * (xx.real() + zz.real()) +
                 vals[k].imag() * vals[k].real() * (xx.imag() + zz.imag()) +
                 vals[k].real() * vals[k].imag() * (-xx.imag() + zz.imag()) +
                 vals[k].imag() * vals[k].imag() * (xx.real() - zz.real());
          for (int l = k + 1; l < column_offsets[a + 1]; l++) {
            auto [ib, jb] = index_lookup[l];
            auto xx = std::conj(pi(ib, ia)) * pi(jb, ja);
            auto zz = std::conj(pi(jb, ia)) * pi(ib, ja);
            res += 2 *
                   (vals[k].real() * vals[l].real() * (xx.real() + zz.real()) +
                    vals[k].imag() * vals[l].real() * (xx.imag() + zz.imag()) +
                    vals[k].real() * vals[l].imag() * (-xx.imag() + zz.imag()) +
                    vals[k].imag() * vals[l].imag() * (xx.real() - zz.real()));
          }
        }
      }
      out(a, a) = res;
    }
#pragma omp parallel loop collapse(2)
    for (int s = 1; s < cols; s++) {
      for (int a = 0; a < cols - s; a++) {
        double res = 0.0;
        for (int k = column_offsets[a]; k < column_offsets[a + 1]; k++) {
          auto [ia, ja] = index_lookup[k];
          if (ia == ja) {
            for (int l = column_offsets[a + s]; l < column_offsets[a + s + 1];
                 l++) {
              auto [ib, jb] = index_lookup[l];
              if (ib == jb) {
                res += vals[k].real() * vals[l].real() * std::norm(pi(ib, ia));
              } else {
                auto h = vals[l] * pi(ia, ib) * pi(jb, ia);
                res += sqrt2 * vals[k].real() * h.real();
              }
            }
          } else {
            for (int l = column_offsets[a + s]; l < column_offsets[a + s + 1];
                 l++) {
              auto [ib, jb] = index_lookup[l];
              if (ib == jb) {
                auto h = vals[k] * pi(ib, ia) * std::conj(pi(ib, ja));
                res += sqrt2 * vals[l].real() * h.real();
              } else {
                auto xx = std::conj(pi(ib, ia)) * pi(jb, ja);
                auto zz = std::conj(pi(jb, ia)) * pi(ib, ja);
                res +=
                    vals[k].real() * vals[l].real() * (xx.real() + zz.real()) +
                    vals[k].imag() * vals[l].real() * (xx.imag() + zz.imag()) +
                    vals[k].real() * vals[l].imag() * (-xx.imag() + zz.imag()) +
                    vals[k].imag() * vals[l].imag() * (xx.real() - zz.real());
              }
            }
          }
        }
        out(a + s, a) = res;
      }
    }
    out.triangularView<Eigen::StrictlyUpper>() =
        out.triangularView<Eigen::StrictlyLower>().transpose();
  }

  template <bool is_complex> void PSD<is_complex>::generate_index_lookup() {
    int msz = matrix_size;
    column_offsets.reserve(sparseG.cols() + 1);
    vals.reserve(sparseG.nonZeros());
    index_lookup.reserve(sparseG.nonZeros());
    if constexpr (is_complex) {
      auto to_mat_idx = [msz](int p) -> std::array<int, 2> {
        if (p < msz)
          return {p, p};
        p -= msz;
        int l = 0, r = msz - 1, mid{}, ansj{-1};
        while (l <= r) {
          mid = l + (r - l) / 2;
          if (msz * mid - mid * (mid + 1) / 2 <= p / 2) {
            ansj = mid;
            l = mid + 1;
          } else {
            r = mid - 1;
          }
        }
        int ansi = ansj + 1 + p / 2 - (msz * ansj - ansj * (ansj + 1) / 2);
        return {ansi, ansj};
      };
      for (int a = 0; a < sparseG.cols(); a++) {
        column_offsets.push_back(vals.size());
        int lasti{-1}, lastj{-1};
        for (typename decltype(sparseG)::InnerIterator ita(sparseG, a); ita;
             ++ita) {
          auto [i, j] = to_mat_idx(ita.row());
          if (i == j) {
            vals.emplace_back(ita.value());
            index_lookup.push_back({i, j});
          } else {
            if (lasti == i and lastj == j) {
              vals.back().imag(ita.value());
            } else {
              if ((ita.row() - matrix_size) % 2 == 0) {
                vals.emplace_back(ita.value(), 0);
                index_lookup.push_back({i, j});
              } else {
                vals.emplace_back(0, ita.value());
                index_lookup.push_back({i, j});
              }
            }
          }
          lasti = i;
          lastj = j;
        }
      }
      column_offsets.push_back(vals.size());
    } else {
      auto to_mat_idx = [msz](int p) -> std::array<int, 2> {
        if (p < msz)
          return {p, p};
        p -= msz;
        int l = 0, r = msz - 1, mid{}, ansj{-1};
        while (l <= r) {
          mid = l + (r - l) / 2;
          if (msz * mid - mid * (mid + 1) / 2 <= p) {
            ansj = mid;
            l = mid + 1;
          } else {
            r = mid - 1;
          }
        }
        int ansi = ansj + 1 + p - (msz * ansj - ansj * (ansj + 1) / 2);
        return {ansi, ansj};
      };
      for (int a = 0; a < sparseG.cols(); a++) {
        column_offsets.push_back(vals.size());
        for (typename decltype(sparseG)::InnerIterator ita(sparseG, a); ita;
             ++ita) {
          vals.push_back(ita.value());
          index_lookup.push_back(to_mat_idx(ita.row()));
        }
      }
      column_offsets.push_back(vals.size());
    }
    vals.shrink_to_fit();
    column_offsets.shrink_to_fit();
    index_lookup.shrink_to_fit();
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
