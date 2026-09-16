#ifndef NESTEROV_TODD_PSD_CONE_HEADER
#define NESTEROV_TODD_PSD_CONE_HEADER

#include "cone.hpp"
#include <Eigen/Core>
#include <core/cone_data.hpp>
#include <type_traits>
#include <unsupported/Eigen/Tensor>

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
    Eigen::Tensor<exttype, 3> Gfrag;
    IMatrix p, pi, R, Ri, Id;
    RVector lam, lamih;
    RMatrix gam;

  public:
    PSD(const PSDData& data, const Eigen::Ref<const RMatrix>& G);
    void default_point(Eigen::Ref<RVector> s,
                       Eigen::Ref<RVector> z) const override;
    void set_point(const Eigen::Ref<const RVector>& s,
                   const Eigen::Ref<const RVector>& z) override;
    void hessian_G_product(Eigen::Ref<RMatrix> out) const override;
    void hessian_vector_product(const Eigen::Ref<const RVector>& v,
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
