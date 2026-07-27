#ifndef STEPPER_FUNCS_HEADER
#define STEPPER_FUNCS_HEADER
#include "iterate.hpp"
#include "problem_mats.hpp"

void eval_newton_matrix(const Iterate &w, const ProblemMats &pmats, PrimalDualVars &outpdv,
                        double &outt);
void solve_6_by_6(const ProblemMats &pmats, const Iterate &res, const Iterate &w,
                  const PrimalDualVars &b1, const PrimalDualVars &b2, Iterate &dwout);
void solve_3_by_3_fixed(const ProblemMats &pmats, const AuxMats &auxmats, PrimalDualVars &out);
void solve_3_by_3_generic(const ProblemMats &pmats, const AuxMats &auxmats,
                          PrimalDualVars &bAndOut);

#endif /*STEPPER_FUNCS_HEADER*/
