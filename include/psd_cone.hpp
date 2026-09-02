#ifndef PSD_CONE_HEADER
#define PSD_CONE_HEADER

#include "conversions.hpp"
#include <Eigen/Core>
#include <unsupported/Eigen/Tensor>

using namespace Eigen;

class PSDConeNT {
  private:
    // Data stuff
    int matrix_size;
    // Generic stuff
    Tensor<double, 3> Gfrag;
    Matrix<double, Dynamic, Dynamic> p, pi;
    TensorMap<double, 3> Tpi;
    // Nesterov-Todd stuff
    Matrix<double, Dynamic, Dynamic> R, Ri;
    Vector<double, Dynamic> lam, lamih;

  public:
    int num_variables() const { return matrix_size * (matrix_size + 1) / 2; }
    void set_point(const Vector<double, Dynamic> &s,
                   const Vector<double, Dynamic> &z);
    void hessian_G_product(Matrix<double, Dynamic, Dynamic> &out) const;
    void hessian_vector_product(const Vector<double, Dynamic> &v,
                                Vector<double, Dynamic> &out) const;
    double lam_squared_norm() const { return lam.squaredNorm(); }
    double max_step_size(const Vector<double, Dynamic> &ds,
                         const Vector<double, Dynamic> &dz) const;
    void compute_residual(double sig, double mu,
                          const Vector<double, Dynamic> &ds,
                          const Vector<double, Dynamic> &dz,
                          Vector<double, Dynamic> &out) const;
};

#endif /*PSD_CONE_HEADER*/
