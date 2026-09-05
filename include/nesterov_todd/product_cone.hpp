#ifndef NESTEROV_TODD_PRODUCT_CONE_HEADER
#define NESTEROV_TODD_PRODUCT_CONE_HEADER

#include "common/problem_description.hpp"
#include "cone.hpp"
#include <Eigen/Core>

namespace Sym {
  class ProductCone final : public Cone {
    using Matrix = Eigen::Matrix<double, Eigen::Dynamic, Eigen::Dynamic>;
    using Vector = Eigen::Vector<double, Eigen::Dynamic>;

  private:
    int degree_, num_variables_;
    std::vector<std::pair<int, Cone*>> cones;

  public:
    ProductCone(const ProblemDescription& probdesc);

    int degree() const { return degree_; }

    int num_variables() const { return num_variables_; }

    void default_point(Eigen::Ref<Vector> s,
                       Eigen::Ref<Vector> z) const override;
    void set_point(const Eigen::Ref<const Vector>& s,
                   const Eigen::Ref<const Vector>& z) override;
    void hessian_G_product(Eigen::Ref<Matrix> out) const override;
    void hessian_vector_product(const Eigen::Ref<const Vector>& v,
                                Eigen::Ref<Vector> out) const override;
    double lam_squared_norm() const override;
    double max_step_size(const Eigen::Ref<const Vector>& ds,
                         const Eigen::Ref<const Vector>& dz) const override;
    void compute_residual(double sig, double mu,
                          const Eigen::Ref<const Vector>& ds,
                          const Eigen::Ref<const Vector>& dz,
                          Eigen::Ref<Vector> out) const override;
    ~ProductCone();
  };
} // namespace Sym

#endif /*NESTEROV_TODD_PRODUCT_CONE_HEADER*/
