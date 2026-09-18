#ifndef CORE_CONE_HEADER
#define CORE_CONE_HEADER

#include <Eigen/Core>
#include <Eigen/SparseCore>

namespace core {
  class Cone {
    using Matrix = Eigen::Matrix<double, Eigen::Dynamic, Eigen::Dynamic>;
    using Vector = Eigen::Vector<double, Eigen::Dynamic>;

  protected:
    int degree_{}, num_variables_{};

  public:
    int degree() const { return degree_; };

    int num_variables() const { return num_variables_; };

    virtual void default_point(Eigen::Ref<Vector> s,
                               Eigen::Ref<Vector> z) const = 0;
    virtual void set_point(const Eigen::Ref<const Vector>& s,
                           const Eigen::Ref<const Vector>& z) = 0;
    virtual void Gt_hessian_G(Eigen::Ref<Matrix> out) const = 0;
    virtual void hessian_vector_product(const Eigen::Ref<const Vector>& v,
                                        Eigen::Ref<Vector> out) const = 0;
    virtual void A_inv_hessian_At(Eigen::Ref<Matrix> out) const = 0;
    virtual void inv_hessian_vector_product(const Eigen::Ref<const Vector>& v,
                                            Eigen::Ref<Vector> out) const = 0;
  };
} // namespace core

#endif /*CORE_CONE_HEADER*/
