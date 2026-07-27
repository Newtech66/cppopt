#include "stepper_funcs.hpp"
#include "iterate.hpp"
#include "problem_mats.hpp"

void eval_newton_matrix(const Iterate &w, const ProblemMats &pmats, PrimalDualVars &outpdv,
                        double &outt) {
    outpdv.x = pmats.A.transpose() * w.pdv.y + pmats.G.transpose() * w.pdv.z + w.t * pmats.c;
    outpdv.y = -pmats.A * w.pdv.x + w.t * pmats.b;
    outpdv.z = -pmats.G * w.pdv.x + w.t * pmats.h - w.s;
    outt = -pmats.c.dot(w.pdv.x) - pmats.b.dot(w.pdv.y) - pmats.h.dot(w.pdv.z) - w.k;
}

void solve_6_by_6(const ProblemMats &pmats, const Iterate &res, const Iterate &w,
                  const PrimalDualVars &b1, const PrimalDualVars &b2, Iterate &dwout) {
    dwout.t = (res.t + res.k / w.t + pmats.c.dot(b1.x) + pmats.b.dot(b1.y) + pmats.h.dot(b1.z)) /
              (w.k / w.t + pmats.c.dot(b2.x) + pmats.b.dot(b2.y) + pmats.h.dot(b2.z));
    dwout.pdv = b1 - dwout.t * b2;
    dwout.s = -pmats.G * dwout.pdv.x + dwout.t * pmats.h - res.pdv.z;
    dwout.k = (res.k - w.k * dwout.t) / w.t;
}

void solve_3_by_3_fixed(const ProblemMats &pmats, const AuxMats &auxmats, PrimalDualVars &out) {
    Vector<double, Dynamic> temp = pmats.c - auxmats.HG.transpose() * pmats.h;
    out.y = auxmats.AGtHGiAti.solve(pmats.b + pmats.A * auxmats.GtHGi.solve(temp));
    out.x = auxmats.GtHGi.solve(temp - pmats.A.transpose() * out.y);
    out.z = auxmats.Hh + auxmats.HG * out.x;
}

void solve_3_by_3_generic(const ProblemMats &pmats, const AuxMats &auxmats,
                          PrimalDualVars &bAndOut) {
    bAndOut.x.noalias() -= pmats.G.transpose() * bAndOut.z;
    auxmats.GtHGi.solveInPlace(bAndOut.x);
    bAndOut.y.noalias() += pmats.A * bAndOut.x;
    auxmats.AGtHGiAti.solveInPlace(bAndOut.y);
    bAndOut.x -= auxmats.GtHGi.solve(pmats.A.transpose() * bAndOut.y);
    bAndOut.z.noalias() += auxmats.HG * bAndOut.x;
}
