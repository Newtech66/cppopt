#include "iterate.cpp"
#include "problem_mats.cpp"
#include <Eigen/Core>

using namespace Eigen;

template <int n, int p, int q>
void nesterov_todd_step(Iterate<n, p, q> &w, const ProblemMats<n, p, q> &pmats,
                        const ProblemCones &pcones) {
    // First we need to compute the scaling point ww, the scaling matrix W, and
    // the scaled variable lambda. The scaling matrix is a block diagonal matrix,
    // so we store it as such. lambda is computed from each cone and stitched
    // together at the end. These three objects are constant over the entire step.
    Vector<double, q> ww, lam;
    // All auxiliary matrices are fixed for all substeps. So we can precompute
    // them. The result of the 3x3 computation with (dx2, dy2, dz2) is always
    // fixed. So that can be precomputed as well.
    Vector<double, n> temp;
    // First we compute the prediction direction.
    Iterate<n, p, q> wp, resp;
    eval_newton_matrix(w, pmats, resp.pdv);
    resp.s = w.z;
    resp.k = w.t * w.k;
    resp *= -1;
    // Then compute the combined direction.
}
