#ifndef COMMON_STEPPER_FUNCS_HEADER
#define COMMON_STEPPER_FUNCS_HEADER
#include "common/problem_mats.hpp"
#include "iterate.hpp"

void eval_newton_system(const Iterate& w, const ProblemMats& pmats,
                        PrimalDualVars& outpdv, double& outt);
void solve_6_by_6(const ProblemMats& pmats, const Iterate& res,
                  const Iterate& w, const PrimalDualVars& b1,
                  const PrimalDualVars& b2, Iterate& dwout);
void solve_3_by_3(const ProblemMats& pmats, const AuxMats& auxmats,
                  const Iterate& r, PrimalDualVars& out);

#endif /*COMMON_STEPPER_FUNCS_HEADER*/
