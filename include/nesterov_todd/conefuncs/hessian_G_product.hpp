#ifndef NESTEROV_TODD_CONEFUNCS_HESSIAN_G_PRODUCT_HEADER
#define NESTEROV_TODD_CONEFUNCS_HESSIAN_G_PRODUCT_HEADER

#include "../cones/psd_cone.hpp"
#include <Eigen/Core>

void hessian_G_product(
    const PSD *cone,
    Eigen::Matrix<double, Eigen::Dynamic, Eigen::Dynamic> &out);

#endif /*NESTEROV_TODD_CONEFUNCS_HESSIAN_G_PRODUCT_HEADER*/
