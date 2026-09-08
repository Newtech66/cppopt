#ifndef COMMON_STEPPER_FUNCS_HEADER
#define COMMON_STEPPER_FUNCS_HEADER

#include "iterate.hpp"
#include "primal_dual_vars.hpp"
#include "problem_mats.hpp"

void eval_newton_system(const Iterate& w, const ProblemMats& pmats,
                        Iterate& out);
void solve_6_by_6(const ProblemMats& pmats, const Iterate& res,
                  const Iterate& w, const PrimalDualVars& b1,
                  const PrimalDualVars& b2, Iterate& dwout);
void solve_3_by_3(
    const ProblemMats& pmats, const AuxMats& auxmats, const Iterate& r,
    PrimalDualVars& out,
    const Eigen::LDLT<Eigen::Matrix<double, Eigen::Dynamic, Eigen::Dynamic>>&
        GtHGi,
    const Eigen::LDLT<Eigen::Matrix<double, Eigen::Dynamic, Eigen::Dynamic>>&
        AGtHGiAti);

#endif /*COMMON_STEPPER_FUNCS_HEADER*/
