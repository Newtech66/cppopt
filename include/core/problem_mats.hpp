#ifndef COMMON_PROBLEM_MATS_HEADER
#define COMMON_PROBLEM_MATS_HEADER

#include "problem_description.hpp"
#include <Eigen/Core>

struct ProblemMats {
  Eigen::Matrix<double, Eigen::Dynamic, Eigen::Dynamic> A, G;
  Eigen::Vector<double, Eigen::Dynamic> c, b, h;
  ProblemMats(const ProblemDescription& probdesc);
};

#endif /*COMMON_PROBLEM_MATS_HEADER*/
