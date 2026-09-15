/*
https://webdocs.cs.ualberta.ca/~zacharyf/courses/combopt_2016/notes/lec32.pdf
max -X_11 => -min X_11
s.t X_12 = 1
    X ⪰ 0
Any matrix like
[X_11 1]
[1 X_22]
works, but this is only PSD iff X_11, X_22 >= 0 and X_11 * X_22 >= 1.
So X_11 tends to 0 is possible but never achieved.
*/

#include <core/conversions.hpp>
#include <core/problem_description.hpp>
#include <core/solution.hpp>
#include <nesterovtodd/solve.hpp>

using namespace Eigen;

int main() {
  ProblemDescription pd(3, 1, 3);
  pd.c << 1, 0, 0;
  pd.A(0, 1) = 1;
  pd.b.setOnes();
  pd.add_psd(2, false);
  sym::solve(pd);
  ProblemDescription pd2(2, 0, 3);
  pd2.c << 1, 0;
  pd2.G << 1, 0, 0, 0, 0, 1;
  pd2.G *= -1;
  pd2.h << 0, 1, 0;
  pd2.add_psd(2, false);
  sym::solve(pd2);
}
