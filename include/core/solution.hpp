#ifndef COMMON_SOLUTION_HEADER
#define COMMON_SOLUTION_HEADER

#include "iterate.hpp"
#include <Eigen/Core>
#include <cstdint>
#include <utility>

enum class SolverState : std::uint8_t {
  NOT_CONVERGED,
  OPTIMAL,
  PRIMAL_INFEASIBLE,
  DUAL_INFEASIBLE,
  ILL_POSED
};

class Solution {
  Iterate w;

public:
  Solution(Iterate w) : w(std::move(w)) {};

  Eigen::Vector<double, Eigen::Dynamic> primal_variables() {
    return w.x() / w.t;
  };
};

#endif /*COMMON_SOLUTION_HEADER*/
