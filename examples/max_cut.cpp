/*
https://qics.dev/examples/sdp/maxcut.html
max ⟨ C,X ⟩
s.t X_ii = 1 i=1,...,5
    X ⪰ 0
C = [ 2 -1 -1  0  0]
    [-1  3 -1 -1  0]
    [-1 -1  3  0 -1]
    [ 0 -1  0  2 -1]
    [ 0  0 -1 -1  2]
*/

#include <common/conversions.hpp>
#include <common/problem_description.hpp>
#include <common/solution.hpp>
#include <iostream>
#include <nesterov_todd/solve.hpp>

using namespace Eigen;

int main() {
  /*
  The ProblemDescription class holds all the relevant data about a problem.

  n_primal = number of primal variables
  n_lincon = number of linear constraints
  n_conic = number of conic variables
  */
  ProblemDescription pd(15, 5, 15);
  /*
  Initial value of c, A, b, h is 0. Initial value of G is -Id.
  */
  pd.c({0, 1, 2, 3, 4}) << 2, -2, -2, 0, 0;
  pd.c({5, 6, 7, 8}) << 3, -2, -2, 0;
  pd.c({9, 10, 11}) << 3, 0, -2;
  pd.c({12, 13}) << 2, -2;
  pd.c({14}) << 2;
  pd.c *= -1;
  pd.A(0, 0) = pd.A(1, 5) = pd.A(2, 9) = pd.A(3, 12) = pd.A(4, 14) = 1;
  pd.b.setOnes();
  /*
  There are likewise other methods to add other cones.
  There is internal validation to ensure that the sum of variables from all
  cones adds up to n_conic.

  I considered adding a method to remove cones, but let's keep complexity low.
  */
  pd.add_psd(5);
  /*
  I chose solve(pd) over pd.solve(). Why? I don't know.
  Consider a SolverOptions class or similar to pass user options.
  The solve() function returns a Solution class that holds data about the
  final result. It should only have getter methods and no setters.
  */
  std::cout << "c:\n";
  std::cout << pd.c << "\n";
  std::cout << "b:\n";
  std::cout << pd.b << "\n";
  std::cout << "A:\n";
  std::cout << pd.A << "\n";
  Solution sol = Sym::solve(pd);
  Matrix<double, Dynamic, Dynamic> X_opt(5, 5);
  X_opt.setZero();
  vec_to_mat(sol.primal_variables(), X_opt);
  std::cout << "The optimal matrix is:\n";
  std::cout << X_opt << std::endl;
  std::cout << "The optimal primal objective is:\n";
  std::cout << -pd.c.dot(sol.primal_variables()) << std::endl;
}
