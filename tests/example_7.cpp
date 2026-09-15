/*
https://docs.mosek.com/latest/toolbox/debugging-numerical.html#doc-shared-pitfalls-lindep
min 0
s.t x_1 + x_2 = 1
    x_3 + x_4 = 1
    -x_1 - x_3 = -1 + eps
    -x_2 - x_4 = -1
    x_1..4 >=0
This is infeasible for any eps != 0.
*/

#include <core/conversions.hpp>
#include <core/problem_description.hpp>
#include <core/solution.hpp>
#include <nesterovtodd/solve.hpp>

using namespace Eigen;

int main() {
  ProblemDescription pd(4, 4, 4);
  pd.A <<  1,  1,  0,  0,
           0,  0,  1,  1,
          -1,  0, -1,  0,
           0, -1,  0, -1;
  pd.b << 1, 1, -1, -1;
  pd.add_psd(1);
  pd.add_psd(1);
  pd.add_psd(1);
  pd.add_psd(1);
  // This should report optimal.
  sym::solve(pd);
  pd.b << 1, 1, -1 + 1e-10, -1;
  // This should report primal infeasible.
  sym::solve(pd);
}
