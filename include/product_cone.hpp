#ifndef PRODUCT_CONE_HEADER
#define PRODUCT_CONE_HEADER

#include "psd_cone.hpp"
#include "util.hpp"
#include <Eigen/Core>
#include <vector>

using namespace Eigen;

class ProductCone {
  private:
    int degree_;
    int total_offset;
    std::vector<std::pair<int, PSDCone>> psd;

  public:
    // Data functions
    int degree() const { return degree_; }
    bool is_symmetric() const { return true; }
    // Cone addition functions
    void add_psd_cone(int matrix_size) {
        psd.emplace_back(std::piecewise_construct, std::forward_as_tuple(total_offset),
                         std::forward_as_tuple(matrix_size));
        total_offset += psd.back().second.num_variables();
    };
    // Generic functions
    void set_point(const Ref<const Vector<double, Dynamic>> &s);
    void hessian_G_product(const Ref<const Matrix<double, Dynamic, Dynamic>> &out) const;
    void hessian_vector_product(const Ref<const Vector<double, Dynamic>> &v,
                                Ref<Vector<double, Dynamic>> &out) const;
    // Nesterov-Todd functions
    void set_point_nt(const Ref<const Vector<double, Dynamic>> &s,
                      const Ref<const Vector<double, Dynamic>> &z);
    double lam_squared_norm() const;
    double max_step_size(const Ref<const Vector<double, Dynamic>> &ds,
                         const Ref<const Vector<double, Dynamic>> &dz) const;
    void compute_residual_nt(double sig, double mu, const Ref<const Vector<double, Dynamic>> &ds,
                             const Ref<const Vector<double, Dynamic>> &dz,
                             const Ref<const Vector<double, Dynamic>> &res) const;
};

#endif /*PRODUCT_CONE_HEADER*/
