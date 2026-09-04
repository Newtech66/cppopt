#ifndef NESTEROV_TODD_CONES_CONE_HEADER
#define NESTEROV_TODD_CONES_CONE_HEADER

#include <Eigen/Core>

namespace Sym {
  class Cone {
    using Matrix = Eigen::Matrix<double, Eigen::Dynamic, Eigen::Dynamic>;
    using Vector = Eigen::Vector<double, Eigen::Dynamic>;

  public:
    virtual int degree() const = 0;
    virtual int num_variables() const = 0;
    virtual void default_point(Eigen::Ref<Vector> s,
                               Eigen::Ref<Vector> z) const = 0;
    virtual void set_point(const Eigen::Ref<const Vector>& s,
                           const Eigen::Ref<const Vector>& z) = 0;
    virtual void hessian_G_product(Eigen::Ref<Matrix> out) const = 0;
    virtual void hessian_vector_product(const Eigen::Ref<const Vector>& v,
                                        Eigen::Ref<Vector> out) const = 0;
    virtual double lam_squared_norm() const = 0;
    virtual double max_step_size(const Eigen::Ref<const Vector>& ds,
                                 const Eigen::Ref<const Vector>& dz) const = 0;
    virtual void compute_residual(double sig, double mu,
                                  const Eigen::Ref<const Vector>& ds,
                                  const Eigen::Ref<const Vector>& dz,
                                  Eigen::Ref<Vector> out) const = 0;
    virtual ~Cone() = default;
  };
} // namespace Sym

#endif /*NESTEROV_TODD_CONES_CONE_HEADER*/
