#ifndef NESTEROV_TODD_CONE_HEADER
#define NESTEROV_TODD_CONE_HEADER

#include "core/cone.hpp"
#include <Eigen/Core>

namespace sym {
  class Cone : public core::Cone {
    using Matrix = Eigen::Matrix<double, Eigen::Dynamic, Eigen::Dynamic>;
    using RVector = Eigen::Vector<double, Eigen::Dynamic>;

  public:
    virtual double lam_squared_norm() const = 0;
    virtual double max_step_size(const Eigen::Ref<const RVector>& ds,
                                 const Eigen::Ref<const RVector>& dz) const = 0;
    virtual void compute_residual(double sig, double mu,
                                  const Eigen::Ref<const RVector>& s,
                                  const Eigen::Ref<const RVector>& z,
                                  const Eigen::Ref<const RVector>& ds,
                                  const Eigen::Ref<const RVector>& dz,
                                  Eigen::Ref<RVector> out) const = 0;
  };
} // namespace sym

#endif /*NESTEROV_TODD_CONE_HEADER*/
