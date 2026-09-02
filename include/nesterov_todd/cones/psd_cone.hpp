#ifndef PSD_CONE_HEADER
#define PSD_CONE_HEADER

#include "conversions.hpp"
#include <Eigen/Core>
#include <unsupported/Eigen/Tensor>

class PSD {
    using Matrix = Eigen::Matrix<double, Eigen::Dynamic, Eigen::Dynamic>;
    using Vector = Eigen::Vector<double, Eigen::Dynamic>;

  private:
    // Data stuff
    int matrix_size;
    // Generic stuff
    Eigen::Tensor<double, 3> Gfrag;
    Matrix p, pi;
    Eigen::TensorMap<double, 3> Tpi;
    // Nesterov-Todd stuff
    Matrix R, Ri;
    Vector lam, lamih;

  public:
    int num_variables() const { return matrix_size * (matrix_size + 1) / 2; }
};

#endif /*PSD_CONE_HEADER*/
