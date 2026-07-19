#include "iterate.cpp"
#include "problem_data.cpp"
#include <Eigen/Core>

using namespace Eigen;

template <int n, int p, int q>
void eval_newton_matrix(const Iterate<n, p, q> &w,
                        const ProblemMats<n, p, q> &pmats,
                        Iterate<n, p, q> &out) {
  out.x = pmats.A.transpose() * w.y + pmats.G.transpose() * w.z + w.t * pmats.c;
  out.y = -pmats.A * w.x + w.t * pmats.b;
  out.z = -pmats.G * w.x + w.t * pmats.h - w.s;
  out.t = -pmats.c.dot(w.x) - pmats.b.dot(w.y) - pmats.h.dot(w.z) - w.k;
}