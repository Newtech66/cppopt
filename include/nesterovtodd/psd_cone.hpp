#ifndef NESTEROV_TODD_PSD_CONE_HEADER
#define NESTEROV_TODD_PSD_CONE_HEADER

#include "cone.hpp"
#include <Eigen/Core>
#include <core/cone_data.hpp>
#include <unsupported/Eigen/Tensor>

namespace sym {
  class PSD final : public Cone {
    using Matrix = Eigen::Matrix<double, Eigen::Dynamic, Eigen::Dynamic>;
    using Vector = Eigen::Vector<double, Eigen::Dynamic>;

  private:
    int matrix_size;
    Matrix p, pi, R, Ri, gam, Id;
    Vector lam, lamih;

  public:
    PSD(const PSDData& data, const Eigen::Ref<const Matrix>& G);
    void default_point(Eigen::Ref<Vector> s,
                       Eigen::Ref<Vector> z) const override;
    void set_point(const Eigen::Ref<const Vector>& s,
                   const Eigen::Ref<const Vector>& z) override;
    void hessian_G_product(Eigen::Ref<Matrix> out,
                           const Eigen::Ref<const Matrix>& G) const override;
    void hessian_vector_product(const Eigen::Ref<const Vector>& v,
                                Eigen::Ref<Vector> out) const override;
    double lam_squared_norm() const override;
    double max_step_size(const Eigen::Ref<const Vector>& ds,
                         const Eigen::Ref<const Vector>& dz) const override;
    void compute_residual(double sig, double mu,
                          const Eigen::Ref<const Vector>& s,
                          const Eigen::Ref<const Vector>& z,
                          const Eigen::Ref<const Vector>& ds,
                          const Eigen::Ref<const Vector>& dz,
                          Eigen::Ref<Vector> out) const override;
  };
} // namespace sym

#endif /*NESTEROV_TODD_PSD_CONE_HEADER*/
