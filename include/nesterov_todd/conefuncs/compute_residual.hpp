#ifndef NESTEROV_TODD_CONEFUNCS_COMPUTE_RESIDUAL_HEADER
#define NESTEROV_TODD_CONEFUNCS_COMPUTE_RESIDUAL_HEADER

#include "../cones/psd_cone.hpp"
#include <Eigen/Core>

void compute_residual(const PSD* cone, double sig, double mu,
                      const Eigen::Vector<double, Eigen::Dynamic>& ds,
                      const Eigen::Vector<double, Eigen::Dynamic>& dz,
                      Eigen::Vector<double, Eigen::Dynamic>& out);

#endif /*NESTEROV_TODD_CONEFUNCS_COMPUTE_RESIDUAL_HEADER*/
