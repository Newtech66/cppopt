#include "stepper_funcs.hpp"

void eval_newton_matrix(const Iterate &w, const ProblemMats &pmats, PrimalDualVars &outpdv,
                        double &outt) {
    outpdv.x = pmats.A.transpose() * w.pdv.y + pmats.G.transpose() * w.pdv.z + w.t * pmats.c;
    outpdv.y = -pmats.A * w.pdv.x + w.t * pmats.b;
    outpdv.z = -pmats.G * w.pdv.x + w.t * pmats.h - w.s;
    outt = -pmats.c.dot(w.pdv.x) - pmats.b.dot(w.pdv.y) - pmats.h.dot(w.pdv.z) - w.k;
}

void solve_6_by_6(const ProblemMats &pmats, const Iterate &res, const Iterate &w,
                  const Iterate &dw1, const Iterate &dw2, Iterate &dwout) {
    dwout.t =
        (res.t + res.k / w.t + pmats.c.dot(dw1.pdv.x) + pmats.b.dot(dw1.pdv.y) +
         pmats.h.dot(dw1.pdv.z)) /
        (w.k / w.t + pmats.c.dot(dw2.pdv.x) + pmats.b.dot(dw2.pdv.y) + pmats.h.dot(dw2.pdv.z));
    dwout.pdv.x = dw1.pdv.x - dwout.t * dw2.pdv.x;
    dwout.pdv.y = dw1.pdv.y - dwout.t * dw2.pdv.y;
    dwout.pdv.z = dw1.pdv.z - dwout.t * dw2.pdv.z;
    dwout.s = -pmats.G * dwout.pdv.x + dwout.t * pmats.h - res.pdv.z;
    dwout.k = (res.k - w.k * dwout.t) / w.t;
}
