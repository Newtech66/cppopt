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
  m2v<true>(C, pd.c);
  pd.A.diagonal().setConstant(1);
  pd.b << 1, 1, 1, 1, 1;
  pd.add_psd(5, true);
  std::cout << "C:\n" << C << '\n';
  std::cout << "c:\n" << pd.c << '\n';
  std::cout << "A:\n" << pd.A << '\n';
  std::cout << "b:\n" << pd.b << '\n';
  Solution sol = sym::solve(pd);
  MatrixXcd X_opt(5, 5);
  v2m<true>(sol.primal_variables(), X_opt);
  X_opt = X_opt.selfadjointView<Eigen::Lower>();
  std::cout << "The optimal matrix is:\n";
  std::cout << X_opt << '\n';
}
