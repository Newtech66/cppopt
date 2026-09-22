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

The problem is expressed in conic form.
*/

#include <core/conversions.hpp>
#include <core/problem_description.hpp>
#include <core/solution.hpp>
#include <iostream>
#include <nesterovtodd/solve.hpp>

using namespace Eigen;

int main() {
  ProblemDescription pd(10, 0, 15);
  pd.c << -1, -1, 0, 0, -1, -1, 0, 0, -1, -1;
  pd.c *= -std::sqrt(2);
  pd.G.setZero();
  pd.G(seqN(5, 10), placeholders::all).diagonal().setConstant(-1);
  pd.h(seqN(0, 5)).setConstant(1);
  pd.add_psd(5, false);
  Solution sol = sym::solve(pd);
  Matrix<double, Dynamic, Dynamic> X_opt(5, 5);
  v2m<false>(-pd.G * sol.primal_variables() + pd.h, X_opt);
  X_opt = X_opt.selfadjointView<Eigen::Lower>();
  std::cout << "The optimal matrix is:\n";
  std::cout << X_opt << '\n';
  std::cout << "The optimal primal objective is:\n";
  std::cout << -12 + pd.c.dot(sol.primal_variables()) << '\n';
}
