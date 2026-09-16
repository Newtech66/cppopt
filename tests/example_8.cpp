/*
https://qics.dev/examples/sdp/maxcut.html#complex-max-cut
min ⟨C,X⟩
s.t X_ii = 1 i=1,...,5
    X ⪰ 0
where C = diag(v)(I-UU†)diag(v)
*/

#include <core/conversions.hpp>
#include <core/problem_description.hpp>
#include <core/solution.hpp>
#include <iostream>
#include <nesterovtodd/solve.hpp>

using namespace Eigen;

int main() {
  const int n = 5, m = 4;
  ProblemDescription pd(25, 5, 25);
  MatrixXcd U(n, m);
  MatrixXcd C(n, n);
  VectorXd v(n);
  U.setRandom();
  v.setRandom();
  C = v.asDiagonal() * (MatrixXcd::Identity(n, n) - U * U.adjoint()) *
      v.asDiagonal();
  mat_to_vec<true>(C, pd.c);
  pd.A(0, 0) = pd.A(1, 9) = pd.A(2, 16) = pd.A(3, 21) = pd.A(4, 24) = 1;
  pd.b << 1, 1, 1, 1, 1;
  pd.add_psd(5, true);
  std::cout << "C:\n" << C << std::endl;
  std::cout << "c:\n" << pd.c << std::endl;
  std::cout << "A:\n" << pd.A << std::endl;
  std::cout << "b:\n" << pd.b << std::endl;
  Solution sol = sym::solve(pd);
  MatrixXcd X_opt(5, 5);
  vec_to_mat<true>(sol.primal_variables(), X_opt);
  X_opt = X_opt.selfadjointView<Eigen::Lower>();
  std::cout << "The optimal matrix is:\n";
  std::cout << X_opt << std::endl;
}
