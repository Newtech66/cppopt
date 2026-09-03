#ifndef PRODUCT_CONE_HEADER
#define PRODUCT_CONE_HEADER

#include "conversions.hpp"
#include <Eigen/Core>
#include <vector>

namespace Sym {
  class ProductCone {
    using Matrix = Eigen::Matrix<double, Eigen::Dynamic, Eigen::Dynamic>;
    using Vector = Eigen::Vector<double, Eigen::Dynamic>;

  private:
    int degree_;
    std::vector<SymCone*> cones;

  public:
    // Data functions
    int degree() const { return degree_; }
    // Cone addition functions
    void set_point(const Vector& s, const Vector& z);
    void hessian_G_product(Matrix& out) const;
    void hessian_vector_product(const Vector& v, Vector& out) const;
    double lam_squared_norm() const;
    double max_step_size(const Vector& ds, const Vector& dz) const;
    void compute_residual(double sig, double mu, const Vector& ds,
                          const Vector& dz, const Vector& res) const;
  };
} // namespace Sym

#endif /*PRODUCT_CONE_HEADER*/
