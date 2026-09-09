/*
http://www.opt.c.titech.ac.jp/kojima/articles/b-308.pdf
SDPA User's Manual Example 1 
*/

#include <common/conversions.hpp>
#include <common/problem_description.hpp>
#include <common/solution.hpp>
#include <nesterov_todd/solve.hpp>
#include <iostream>

using namespace Eigen;

int main() {
  /*
  The ProblemDescription class holds all the relevant data about a problem.

  n_primal = number of primal variables
  n_lincon = number of linear constraints
  n_conic = number of conic variables
  */
  ProblemDescription pd(3, 3, 3);
  /*
  Initial value of c, A, b, h is 0. Initial value of G is -Id.
  */
  MatrixXd F0(2, 2), F1(2, 2), F2(2, 2), F3(2, 2);
  F0 <<  -11, 0, 0, 23;
  F1 << 10, 4, 4, 0;
  F2 << 0, 0, 0, -8;
  F3 << 0, -8, -8, -2;
  mat_to_vec(-F0, pd.c);
  mat_to_vec(F1, pd.A(placeholders::all, 0));
  mat_to_vec(F2, pd.A(placeholders::all, 1));
  mat_to_vec(F3, pd.A(placeholders::all, 2));
  pd.A.transposeInPlace();
  pd.b << 48, -8, 20;
  /*
  There are likewise other methods to add other cones.
  There is internal validation to ensure that the sum of variables from all
  cones adds up to n_conic.

  I considered adding a method to remove cones, but let's keep complexity low.
  */
  pd.add_psd(2);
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
  Matrix<double, Dynamic, Dynamic> X_opt(2, 2);
  vec_to_mat(sol.primal_variables(), X_opt);
  X_opt = X_opt.selfadjointView<Eigen::Lower>();
  std::cout << "The optimal matrix is:\n";
  std::cout << X_opt << std::endl;
  std::cout << "The optimal primal objective is:\n";
  std::cout << -pd.c.dot(sol.primal_variables()) << std::endl;
}
