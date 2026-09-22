/*
https://qics.dev/examples/sdp/maxcut.html
max ⟨C,X⟩ => -min ⟨-C,X⟩
s.t X_ii = 1 i=1,...,5
    X ⪰ 0
C = [ 2 -1 -1  0  0]
    [-1  3 -1 -1  0]
    [-1 -1  3  0 -1]
    [ 0 -1  0  2 -1]
    [ 0  0 -1 -1  2]
*/

#include <core/conversions.hpp>
#include <core/problem_description.hpp>
#include <core/solution.hpp>
#include <nesterovtodd/solve.hpp>
#include <iostream>

using namespace Eigen;

int main() {
  ProblemDescription pd(15, 5, 15);
  MatrixXd C(5, 5);
  C <<  2, -1, -1,  0,  0,
       -1,  3, -1, -1,  0,
       -1, -1,  3,  0, -1,
        0, -1,  0,  2, -1,
        0,  0, -1, -1,  2;
  m2v<false>(-C, pd.c);
  pd.A.diagonal().setConstant(1);
  pd.b.setOnes();
  pd.add_psd(5, false);
  Solution sol = sym::solve(pd);
  Matrix<double, Dynamic, Dynamic> X_opt(5, 5);
  v2m<false>(sol.primal_variables(), X_opt);
  X_opt = X_opt.selfadjointView<Eigen::Lower>();
  std::cout << "The optimal matrix is:\n";
  std::cout << X_opt << "\n";
}
