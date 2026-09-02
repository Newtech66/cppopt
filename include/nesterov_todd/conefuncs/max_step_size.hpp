#ifndef NESTEROV_TODD_CONEFUNCS_MAX_STEP_SIZE_HEADER
#define NESTEROV_TODD_CONEFUNCS_MAX_STEP_SIZE_HEADER

#include "../cones/psd_cone.hpp"
#include <Eigen/Core>

void max_step_size(const PSD *cone,
                   const Eigen::Vector<double, Eigen::Dynamic> &ds,
                   const Eigen::Vector<double, Eigen::Dynamic> &dz);

#endif /*NESTEROV_TODD_CONEFUNCS_MAX_STEP_SIZE_HEADER*/
