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
#include <nesterovtodd/solve.hpp>
#include <iostream>

using namespace Eigen;

int main() {
  ProblemDescription pd(10, 0, 15);
  pd.c << -1, -1, 0, 0, -1, -1, 0, 0, -1, -1;
  pd.c *= -std::sqrt(2);
  pd.G.setZero();
  pd.G(1, 0) = pd.G(2, 1) = pd.G(3, 2) = pd.G(4, 3) = pd.G(6, 4) = pd.G(7, 5) =
      pd.G(8, 6) = pd.G(10, 7) = pd.G(11, 8) = pd.G(13, 9) = 1;
  pd.G *= -1;
  pd.h(0) = pd.h(5) = pd.h(9) = pd.h(12) = pd.h(14) = 1;
  pd.add_psd(5, false);
  Solution sol = sym::solve(pd);
  Matrix<double, Dynamic, Dynamic> X_opt(5, 5);
  vec_to_mat<false>(-pd.G * sol.primal_variables() + pd.h, X_opt);
  X_opt = X_opt.selfadjointView<Eigen::Lower>();
  std::cout << "The optimal matrix is:\n";
  std::cout << X_opt << std::endl;
  std::cout << "The optimal primal objective is:\n";
  std::cout << -12 + pd.c.dot(sol.primal_variables()) << std::endl;
}
