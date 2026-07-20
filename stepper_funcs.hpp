#ifndef STEPPER_FUNCS_HEADER
#define STEPPER_FUNCS_HEADER
#include "iterate.hpp"
#include "problem_mats.hpp"

void eval_newton_matrix(const Iterate &w, const ProblemMats &pmats, PrimalDualVars &outpdv,
                        double &outt);
void solve_6_by_6(const ProblemMats &pmats, const Iterate &res, const Iterate &w,
                  const Iterate &dw1, const Iterate &dw2, Iterate &dwout);

#endif /*STEPPER_FUNCS_HEADER*/
