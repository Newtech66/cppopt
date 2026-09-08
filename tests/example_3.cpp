/*
https://opt.alibabacloud.com/doc/0.25.0/en/html/model/sdp/SDP%20problem-example.html
max ⟨C,X⟩ => -min ⟨-C,X⟩
s.t ⟨A,X⟩ = 1
    X ⪰ 0
C = [-3  0  1]
    [ 0 -2  0]
    [ 1  0 -3]
A = [ 3  0  1]
    [ 0  4  0]
    [ 1  0  5]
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
  ProblemDescription pd(6, 1, 6);
  /*
  Initial value of c, A, b, h is 0. Initial value of G is -Id.
  */
  MatrixXd C(3, 3);
  C << -3,  0,  1,
        0, -2,  0,
        1,  0, -3;
  mat_to_vec(-C, pd.c);
  MatrixXd A(3, 3);
  A <<  3,  0,  1,
        0,  4,  0,
        1,  0,  5;
  mat_to_vec(A, pd.A.transpose());
  pd.b.setOnes();
  /*
  There are likewise other methods to add other cones.
  There is internal validation to ensure that the sum of variables from all
  cones adds up to n_conic.

  I considered adding a method to remove cones, but let's keep complexity low.
  */
  pd.add_psd(3);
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
  Matrix<double, Dynamic, Dynamic> X_opt(3, 3);
  vec_to_mat(sol.primal_variables(), X_opt);
  X_opt = X_opt.selfadjointView<Eigen::Lower>();
  std::cout << "The optimal matrix is:\n";
  std::cout << X_opt << std::endl;
  std::cout << "The optimal primal objective is:\n";
  std::cout << -pd.c.dot(sol.primal_variables()) << std::endl;
}
