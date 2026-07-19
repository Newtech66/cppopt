#include "iterate.cpp"
#include "problem_mats.cpp"
#include <Eigen/Core>

using namespace Eigen;

template <int n, int p, int q>
void solve_6_by_6(const ProblemMats<n, p, q> &pmats, const Iterate<n, p, q> &res,
                  const Iterate<n, p, q> &w, const Iterate<n, p, q> &dw1,
                  const Iterate<n, p, q> &dw2, Iterate<n, p, q> &dwout) {
    // w = (x, y, z, s, t, k)
    dwout.t =
        (res.t + res.k / w.t + pmats.c.dot(dw1.pdv.x) + pmats.b.dot(dw1.pdv.y) +
         pmats.h.dot(dw1.pdv.z)) /
        (w.k / w.t + pmats.c.dot(dw2.pdv.x) + pmats.b.dot(dw2.pdv.y) + pmats.h.dot(dw2.pdv.z));
    dwout.pdv.x = dw1.pdv.x - dwout.t * dw2.pdv.x;
    dwout.pdv.y = dw1.pdv.y - dwout.t * dw2.pdv.y;
    dwout.pdv.z = dw1.pdv.z - dwout.t * dw2.pdv.z;
    dwout.s = -pmats.G * dwout.pdv.x + dwout.t * pmats.h - res.pdv.pdv.z;
    dwout.k = (res.k - w.k * dwout.t) / w.t;
}
