#include "iterate.cpp"
#include "problem_mats.cpp"
#include <Eigen/Core>

using namespace Eigen;

template <int n, int p, int q>
void eval_newton_matrix(const Iterate<n, p, q> &w, const ProblemMats<n, p, q> &pmats,
                        PrimalDualVars<n, p, q> &outpdv, double &outt) {
    outpdv.x = pmats.A.transpose() * w.y + pmats.G.transpose() * w.z + w.t * pmats.c;
    outpdv.y = -pmats.A * w.x + w.t * pmats.b;
    outpdv.z = -pmats.G * w.x + w.t * pmats.h - w.s;
    outt = -pmats.c.dot(w.x) - pmats.b.dot(w.y) - pmats.h.dot(w.z) - w.k;
}
