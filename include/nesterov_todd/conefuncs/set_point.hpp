#ifndef CONEFUNCS_SET_POINT_HEADER
#define CONEFUNCS_SET_POINT_HEADER

#include "../cones/psd_cone.hpp"
#include <Eigen/Core>

void set_point(PSD *cone, const Eigen::Vector<double, Eigen::Dynamic> &s,
               const Eigen::Vector<double, Eigen::Dynamic> &z);

#endif /*CONEFUNCS_SET_POINT_HEADER*/
