#ifndef NESTEROV_TODD_PRODUCT_CONE_HEADER
#define NESTEROV_TODD_PRODUCT_CONE_HEADER

#include "cone.hpp"
#include "core/problem_description.hpp"
#include "core/utilities.hpp"
#include <Eigen/Core>
#include <Eigen/SparseCore>
#include <vector>

namespace sym {
  class ProductCone final : public Cone {
    using Matrix = Eigen::Matrix<double, Eigen::Dynamic, Eigen::Dynamic>;
    using Vector = Eigen::Vector<double, Eigen::Dynamic>;
    using SpMatrix = Eigen::SparseMatrix<double>;

  private:
    std::vector<std::unique_ptr<Cone>> cones;
    std::vector<int> offsets;
    core::SparseDenseDecomposition tempG, tempAt;
    std::vector<Eigen::Transpositions<Eigen::Dynamic>> permsG, permsAt;

    template <typename T>
    void process_cone(const T& conedata, const ProblemDescription& probdesc);

  public:
    ProductCone(const ProblemDescription& probdesc);
    void default_point(Eigen::Ref<Vector> s,
                       Eigen::Ref<Vector> z) const override;
    void set_point(const Eigen::Ref<const Vector>& s,
                   const Eigen::Ref<const Vector>& z) override;
    void Gt_hessian_G(Eigen::Ref<Matrix> out) const override;
    void hessian_vector_product(const Eigen::Ref<const Vector>& v,
                                Eigen::Ref<Vector> out) const override;
    void A_inv_hessian_At(Eigen::Ref<Matrix> out) const override;
    void inv_hessian_vector_product(const Eigen::Ref<const Vector>& v,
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

#endif /*NESTEROV_TODD_PRODUCT_CONE_HEADER*/
