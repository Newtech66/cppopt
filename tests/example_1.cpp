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
  mat_to_vec<false>(-C, pd.c);
  pd.A(0, 0) = pd.A(1, 5) = pd.A(2, 9) = pd.A(3, 12) = pd.A(4, 14) = 1;
  pd.b.setOnes();
  pd.add_psd(5, false);
  Solution sol = sym::solve(pd);
  Matrix<double, Dynamic, Dynamic> X_opt(5, 5);
  vec_to_mat<false>(sol.primal_variables(), X_opt);
  X_opt = X_opt.selfadjointView<Eigen::Lower>();
  std::cout << "The optimal matrix is:\n";
  std::cout << X_opt << std::endl;
  std::cout << "The optimal primal objective is:\n";
  std::cout << -pd.c.dot(sol.primal_variables()) << std::endl;
}
