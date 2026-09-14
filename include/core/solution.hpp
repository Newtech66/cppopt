#ifndef COMMON_SOLUTION_HEADER
#define COMMON_SOLUTION_HEADER

#include "iterate.hpp"
#include <Eigen/Core>

enum class SolverState {
  NOT_CONVERGED,
  OPTIMAL,
  PRIMAL_INFEASIBLE,
  DUAL_INFEASIBLE,
  ILL_POSED
};

class Solution {
  const Iterate w;

public:
  Solution(const Iterate& w) : w(w) {};

  Eigen::Vector<double, Eigen::Dynamic> primal_variables() {
    return w.x() / w.t;
  };
};

#endif /*COMMON_SOLUTION_HEADER*/
