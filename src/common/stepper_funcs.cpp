#include "common/stepper_funcs.hpp"
#include "common/iterate.hpp"
#include "common/problem_mats.hpp"

void eval_newton_system(const Iterate& w, const ProblemMats& pmats,
                        Iterate& out) {
  out.x().noalias() =
      pmats.A.transpose() * w.y() + pmats.G.transpose() * w.z() + w.t * pmats.c;
  out.y().noalias() = -pmats.A * w.x() + w.t * pmats.b;
  out.z().noalias() = -pmats.G * w.x() + w.t * pmats.h - w.s();
  out.t = -pmats.c.dot(w.x()) - pmats.b.dot(w.y()) - pmats.h.dot(w.z()) - w.k;
}

void solve_6_by_6(const ProblemMats& pmats, const Iterate& res,
                  const Iterate& w, const PrimalDualVars& b1,
                  const PrimalDualVars& b2, Iterate& dwout) {
  dwout.t = (res.t + res.k / w.t + pmats.c.dot(b1.x()) + pmats.b.dot(b1.y()) +
             pmats.h.dot(b1.z())) /
            (w.k / w.t + pmats.c.dot(b2.x()) + pmats.b.dot(b2.y()) +
             pmats.h.dot(b2.z()));
  dwout.x() = b1.x() - dwout.t * b2.x();
  dwout.y() = b1.y() - dwout.t * b2.y();
  dwout.z() = b1.z() - dwout.t * b2.z();
  dwout.s().noalias() = -pmats.G * dwout.x() + dwout.t * pmats.h - res.z();
  dwout.k = (res.k - w.k * dwout.t) / w.t;
}

void solve_3_by_3(
    const ProblemMats& pmats, const AuxMats& auxmats, const Iterate& r,
    PrimalDualVars& out,
    const Eigen::LDLT<Eigen::Matrix<double, Eigen::Dynamic, Eigen::Dynamic>>&
        GtHGi,
    const Eigen::LDLT<Eigen::Matrix<double, Eigen::Dynamic, Eigen::Dynamic>>&
        AGtHGiAti) {
  out.x().noalias() =
      r.x() - auxmats.HG.transpose() * r.z() - pmats.G.transpose() * r.s();
  out.y() = AGtHGiAti.solve(r.y() + pmats.A * GtHGi.solve(out.x()));
  out.x() = GtHGi.solve(out.x() - pmats.A.transpose() * out.y());
  out.z().noalias() = auxmats.Hv + r.s() + auxmats.HG * out.x();
}
