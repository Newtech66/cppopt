#ifndef NESTEROV_TODD_CONEFUNCS_HESSIAN_VECTOR_PRODUCT_HEADER
#define NESTEROV_TODD_CONEFUNCS_HESSIAN_VECTOR_PRODUCT_HEADER

#include "../cones/psd_cone.hpp"
#include <Eigen/Core>

void hessian_vector_product(const PSD* cone,
                            const Eigen::Vector<double, Eigen::Dynamic>& v,
                            Eigen::Vector<double, Eigen::Dynamic>& out);

#endif /*NESTEROV_TODD_CONEFUNCS_HESSIAN_VECTOR_PRODUCT_HEADER*/
