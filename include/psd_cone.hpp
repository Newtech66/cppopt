#ifndef PSD_CONE_HEADER
#define PSD_CONE_HEADER

#include "util.hpp"
#include <Eigen/Core>
#include <unsupported/Eigen/Tensor>

using namespace Eigen;

class PSDCone {
  private:
    // Data stuff
    int matrix_size;
    SolversEnum last_called;
    // Generic stuff
    Tensor<double, 3> Gfrag;
    Matrix<double, Dynamic, Dynamic> p, pi;
    TensorMap<double, 3> Tpi;
    // Nesterov-Todd stuff
    Matrix<double, Dynamic, Dynamic> R, Ri;
    Vector<double, Dynamic> lam, lamih;
    void hessian_vector_product_nt(const Ref<const Vector<double, Dynamic>> &v,
                                   Vector<double, Dynamic> &out) const;

  public:
    // Data functions
    int num_variables() const { return matrix_size * (matrix_size + 1) / 2; }
    // Generic functions
    void set_point(const Ref<const Vector<double, Dynamic>> &s);
    void hessian_G_product(Matrix<double, Dynamic, Dynamic> &out) const;
    void hessian_vector_product(const Ref<const Vector<double, Dynamic>> &v,
                                Vector<double, Dynamic> &out) const;
    // Nesterov-Todd functions
    void set_point_nt(const Ref<const Vector<double, Dynamic>> &s,
                      const Ref<const Vector<double, Dynamic>> &z);
    double lam_squared_norm() const { return lam.squaredNorm(); }
    double max_step_size(const Ref<const Vector<double, Dynamic>> &ds,
                         const Ref<const Vector<double, Dynamic>> &dz) const;
    void compute_residual_nt(double sig, double mu, const Ref<const Vector<double, Dynamic>> &ds,
                             const Ref<const Vector<double, Dynamic>> &dz,
                             Vector<double, Dynamic> &out) const;
};

#endif /*PSD_CONE_HEADER*/
