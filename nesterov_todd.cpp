#include "iterate.cpp"
#include "problem_data.cpp"
#include <Eigen/Core>

using namespace Eigen;

template <int n, int p, int q>
void nesterov_todd_step(Iterate<n, p, q> &w, const ProblemMats<n, p, q> &pmats,
                        const ProblemCones &pcones) {
  // First we compute the prediction direction
  Iterate<n, p, q> wp, resp;
  eval_newton_matrix(w, pmats, resp);
  resp.s = w.z;
  resp.k = w.t * w.k;
  resp *= -1;
  // First we need to compute the scaling matrix W and the scaled variable
  // lambda The scaling matrix is a block diagonal matrix, so we store it as
  // such And lambda is computed from each cone and stitched together at the end
  // These two objects are constant over the entire step
  // Finally compute the
}