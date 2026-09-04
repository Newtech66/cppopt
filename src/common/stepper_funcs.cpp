#include "common/stepper_funcs.hpp"
#include "common/iterate.hpp"
#include "common/problem_mats.hpp"

void eval_newton_system(const Iterate& w, const ProblemMats& pmats,
                        PrimalDualVars& outpdv, double& outt) {
  outpdv.x = pmats.A.transpose() * w.pdv.y + pmats.G.transpose() * w.pdv.z +
             w.t * pmats.c;
  outpdv.y = -pmats.A * w.pdv.x + w.t * pmats.b;
  outpdv.z = -pmats.G * w.pdv.x + w.t * pmats.h - w.s;
  outt =
      -pmats.c.dot(w.pdv.x) - pmats.b.dot(w.pdv.y) - pmats.h.dot(w.pdv.z) - w.k;
}

void solve_6_by_6(const ProblemMats& pmats, const Iterate& res,
                  const Iterate& w, const PrimalDualVars& b1,
                  const PrimalDualVars& b2, Iterate& dwout) {
  dwout.t =
      (res.t + res.k / w.t + pmats.c.dot(b1.x) + pmats.b.dot(b1.y) +
       pmats.h.dot(b1.z)) /
      (w.k / w.t + pmats.c.dot(b2.x) + pmats.b.dot(b2.y) + pmats.h.dot(b2.z));
  dwout.pdv = b1 - dwout.t * b2;
  dwout.s.noalias() = -pmats.G * dwout.pdv.x + dwout.t * pmats.h - res.pdv.z;
  dwout.k = (res.k - w.k * dwout.t) / w.t;
}

void solve_3_by_3(const ProblemMats& pmats, const AuxMats& auxmats,
                  const Iterate& r, PrimalDualVars& out) {
  out.y.noalias() =
      r.pdv.x - auxmats.HG.transpose() * r.pdv.z - pmats.G.transpose() * r.s;
  out.x.noalias() = out.y;
  auxmats.GtHGi.solveInPlace(out.y);
  out.y = r.pdv.y + pmats.A * out.y;
  auxmats.AGtHGiAti.solveInPlace(out.y);
  out.x.noalias() -= pmats.A.transpose() * out.y;
  auxmats.GtHGi.solveInPlace(out.x);
  out.z.noalias() = auxmats.Hv + r.s + auxmats.HG * out.x;
}
