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
    virtual void set_point(const Vector& s, const Vector& z) = 0;
    virtual void hessian_G_product(Matrix& out) const = 0;
    virtual void hessian_vector_product(const Vector& v, Vector& out) const = 0;
    virtual double lam_squared_norm() const = 0;
    virtual double max_step_size(const Vector& ds, const Vector& dz) const = 0;
    virtual void compute_residual(double sig, double mu, const Vector& ds,
                                  const Vector& dz, Vector& out) const = 0;
  };
} // namespace Sym

#endif /*NESTEROV_TODD_CONES_CONE_HEADER*/
