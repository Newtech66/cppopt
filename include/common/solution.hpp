#ifndef COMMON_SOLUTION_HEADER
#define COMMON_SOLUTION_HEADER

#include "iterate.hpp"
#include "problem_mats.hpp"
#include <Eigen/Core>

class Solution {
  const Iterate w;

public:
  Solution(const Iterate& w) : w(w) {};

  Eigen::Vector<double, Eigen::Dynamic> primal_variables() { return w.pdv.x; };

  Eigen::Vector<double, Eigen::Dynamic> conic_variables() { return w.s; };
};

#endif /*COMMON_SOLUTION_HEADER*/
