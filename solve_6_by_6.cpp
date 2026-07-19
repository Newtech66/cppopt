#include "iterate.cpp"
#include "problem_data.cpp"
#include <Eigen/Core>

using namespace Eigen;

template <int n, int p, int q>
void solve_6_by_6(const ProblemMats<n, p, q> &pmats,
                  const Iterate<n, p, q> &res, const Iterate<n, p, q> &w,
                  const Iterate<n, p, q> &dw1, const Iterate<n, p, q> &dw2,
                  Iterate<n, p, q> &dwout) {
  // w = (x, y, z, s, t, k)
  dwout.t = (res.t + res.k / w.t + pmats.c.dot(dw1.x) + pmats.b.dot(dw1.y) +
             pmats.h.dot(dw1.z)) /
            (w.k / w.t + pmats.c.dot(dw2.x) + pmats.b.dot(dw2.y) +
             pmats.h.dot(dw2.z));
  dwout.x = dw1.x - dwout.t * dw2.x;
  dwout.y = dw1.y - dwout.t * dw2.y;
  dwout.z = dw1.z - dwout.t * dw2.z;
  dwout.s = -pmats.G * dwout.x + dwout.t * pmats.h - res.z;
  dwout.k = (res.k - w.k * dwout.t) / w.t;
}