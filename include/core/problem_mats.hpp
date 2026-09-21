#ifndef COMMON_PROBLEM_MATS_HEADER
#define COMMON_PROBLEM_MATS_HEADER

#include "core/utilities.hpp"
#include "problem_description.hpp"
#include <Eigen/Core>

struct ProblemMats {
  using Matrix = Eigen::Matrix<double, Eigen::Dynamic, Eigen::Dynamic>;
  using Vector = Eigen::Vector<double, Eigen::Dynamic>;

public:
  Matrix At, G;
  Vector c, b, h;
  core::SparseDenseDecomposition sddAt, sddG;
  ProblemMats(const ProblemDescription& probdesc);
};

#endif /*COMMON_PROBLEM_MATS_HEADER*/
