#ifndef PRODUCT_CONE_HEADER
#define PRODUCT_CONE_HEADER

#include "psd_cone.hpp"
#include "util.hpp"
#include <Eigen/Core>
#include <vector>

using namespace Eigen;

class SymProductCone {
  private:
    int degree_;
    int total_offset;
    std::vector<std::pair<int, PSDConeNT>> psd;

  public:
    // Data functions
    int degree() const { return degree_; }
    bool is_symmetric() const { return true; }
    // Cone addition functions
    void add_psd_cone(int matrix_size) {
        psd.push_back({total_offset, PSDConeNT(matrix_size)});
        total_offset += psd.back().second.num_variables();
    };
    // Generic functions
    void set_point(const Vector<double, Dynamic> &s);
    void hessian_G_product(Matrix<double, Dynamic, Dynamic> &out) const;
    void hessian_vector_product(const Vector<double, Dynamic> &v,
                                Vector<double, Dynamic> &out) const;
    // Nesterov-Todd functions
    void set_point_nt(const Vector<double, Dynamic> &s, const Vector<double, Dynamic> &z);
    double lam_squared_norm() const;
    double max_step_size(const Vector<double, Dynamic> &ds,
                         const Vector<double, Dynamic> &dz) const;
    void compute_residual_nt(double sig, double mu, const Vector<double, Dynamic> &ds,
                             const Vector<double, Dynamic> &dz,
                             const Vector<double, Dynamic> &res) const;
};

#endif /*PRODUCT_CONE_HEADER*/
