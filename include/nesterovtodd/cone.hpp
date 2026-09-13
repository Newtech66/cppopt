#ifndef NESTEROV_TODD_CONE_HEADER
#define NESTEROV_TODD_CONE_HEADER

#include <Eigen/Core>
#include <core/cone.hpp>

namespace sym {
  class Cone : public core::Cone {
    using Matrix = Eigen::Matrix<double, Eigen::Dynamic, Eigen::Dynamic>;
    using Vector = Eigen::Vector<double, Eigen::Dynamic>;

  public:
    virtual double lam_squared_norm() const = 0;
    virtual double max_step_size(const Eigen::Ref<const Vector>& ds,
                                 const Eigen::Ref<const Vector>& dz) const = 0;
    virtual void compute_residual(double sig, double mu,
                                  const Eigen::Ref<const Vector>& s,
                                  const Eigen::Ref<const Vector>& z,
                                  const Eigen::Ref<const Vector>& ds,
                                  const Eigen::Ref<const Vector>& dz,
                                  Eigen::Ref<Vector> out) const = 0;
  };
} // namespace sym

#endif /*NESTEROV_TODD_CONE_HEADER*/
