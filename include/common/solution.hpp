#ifndef COMMON_SOLUTION_HEADER
#define COMMON_SOLUTION_HEADER

#include "iterate.hpp"
#include "problem_mats.hpp"
#include <Eigen/Core>

class Solution {
  const Iterate w;

public:
  Solution(const Iterate& w);
  Eigen::Vector<double, Eigen::Dynamic> primal_variables();
  Eigen::Vector<double, Eigen::Dynamic> dual_variables();
};

#endif /*COMMON_SOLUTION_HEADER*/
