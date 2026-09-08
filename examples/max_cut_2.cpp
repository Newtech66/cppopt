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
  ProblemDescription pd(10, 0, 15);
  /*
  Initial value of c, A, b, h is 0. Initial value of G is -Id.
  */
  pd.c << -1, -1, 0, 0, -1, -1, 0, 0, -1, -1;
  pd.c *= -std::sqrt(2);
  pd.G.setZero();
  pd.G(1, 0) = pd.G(2, 1) = pd.G(3, 2) = pd.G(4, 3) = pd.G(6, 4) = pd.G(7, 5) =
      pd.G(8, 6) = pd.G(10, 7) = pd.G(11, 8) = pd.G(13, 9) = 1;
  pd.G *= -1;
  pd.h(0) = pd.h(5) = pd.h(9) = pd.h(12) = pd.h(14) = 1;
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
  std::cout << "h:\n";
  std::cout << pd.h << "\n";
  std::cout << "G:\n";
  std::cout << pd.G << "\n";
  Solution sol = Sym::solve(pd);
  Matrix<double, Dynamic, Dynamic> X_opt(5, 5);
  vec_to_mat(-pd.G * sol.primal_variables() + pd.h, X_opt);
  std::cout << "The optimal matrix is:\n";
  std::cout << X_opt << std::endl;
  std::cout << "The optimal primal objective is:\n";
  std::cout << -12 - pd.c.dot(sol.primal_variables()) << std::endl;
}
