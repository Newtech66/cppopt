#include "iterate.cpp"
#include "problem_data.cpp"
#include <Eigen/Core>

using namespace Eigen;

// it might be possible to pass-by-value since solve is not called very often
template <int n, int p, int q>
Iterate<n, p, q> solve(const ProblemMats<n, p, q> &pmats,
                       const ProblemCones &pcones) {
  auto w = initialize_iterate(pmats, pcones);
  while (!termination_criteria(w, pmats, pcones)) {
    take_step(w, pmats, pcones);
  }
  return w;
}