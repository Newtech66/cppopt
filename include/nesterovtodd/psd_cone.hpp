#ifndef NESTEROV_TODD_PSD_CONE_HEADER
#define NESTEROV_TODD_PSD_CONE_HEADER

#include "cone.hpp"
#include "core/cone_data.hpp"
#include <Eigen/Core>
#include <Eigen/SparseCore>
#include <contrib/Eigen/Tensor>
#include <tuple>
#include <type_traits>
#include <vector>

namespace sym {
  template <bool is_complex> class PSD final : public Cone {
    using exttype =
        std::conditional_t<is_complex, std::complex<double>, double>;
    using RMatrix = Eigen::Matrix<double, Eigen::Dynamic, Eigen::Dynamic>;
    using RVector = Eigen::Vector<double, Eigen::Dynamic>;
    using IMatrix = Eigen::Matrix<exttype, Eigen::Dynamic, Eigen::Dynamic>;
    using IVector = Eigen::Vector<exttype, Eigen::Dynamic>;

  private:
    int matrix_size;
    double lamSquaredNorm;
    IMatrix p, pi, R, Ri;
    RVector lamih;
    RMatrix chi, gam, denseG;
    Eigen::Tensor<exttype, 3> denseGtens;
    Eigen::SparseMatrix<double> sparseG;
    // stores offset in vals to i-th column
    std::vector<int> column_offsets;
    // values
    std::vector<double> vals;
    // internal (row, col) of value
    std::vector<std::array<int, 2>> index_lookup;
    // is complex?
    std::vector<bool> cmplx_id;

    /// \brief Sparse-Hessian-Sparse product
    void StHS(Eigen::Ref<RMatrix> out) const;
    /// \brief Generate lookup table for sparse indices
    void generate_index_lookup();

  public:
    PSD(const PSDData& data, const Eigen::Ref<const RMatrix>& denseG,
        const Eigen::Ref<const Eigen::SparseMatrix<double>>& sparseG);
    void default_point(Eigen::Ref<RVector> s,
                       Eigen::Ref<RVector> z) const override;
    void set_point(const Eigen::Ref<const RVector>& s,
                   const Eigen::Ref<const RVector>& z) override;
    void Gt_hessian_G(Eigen::Ref<RMatrix> out) const override;
    void hessian_vector_product(const Eigen::Ref<const RVector>& v,
                                Eigen::Ref<RVector> out) const override;
    void A_inv_hessian_At(Eigen::Ref<RMatrix> out) const override;
    void inv_hessian_vector_product(const Eigen::Ref<const RVector>& v,
                                    Eigen::Ref<RVector> out) const override;
    double lam_squared_norm() const override;
    double max_step_size(const Eigen::Ref<const RVector>& ds,
                         const Eigen::Ref<const RVector>& dz) const override;
    void compute_residual(double sig, double mu,
                          const Eigen::Ref<const RVector>& s,
                          const Eigen::Ref<const RVector>& z,
                          const Eigen::Ref<const RVector>& ds,
                          const Eigen::Ref<const RVector>& dz,
                          Eigen::Ref<RVector> out) const override;
  };
} // namespace sym

#endif /*NESTEROV_TODD_PSD_CONE_HEADER*/
