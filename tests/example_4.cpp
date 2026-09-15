/*
http://www.opt.c.titech.ac.jp/kojima/articles/b-308.pdf
SDPA User's Manual Example 1
*/

#include <core/conversions.hpp>
#include <core/problem_description.hpp>
#include <core/solution.hpp>
#include <iostream>
#include <nesterovtodd/solve.hpp>

using namespace Eigen;

int main() {
  ProblemDescription pd(3, 3, 3);
  MatrixXd F0(2, 2), F1(2, 2), F2(2, 2), F3(2, 2);
  F0 << -11, 0, 0, 23;
  F1 << 10, 4, 4, 0;
  F2 << 0, 0, 0, -8;
  F3 << 0, -8, -8, -2;
  mat_to_vec<false>(-F0, pd.c);
  mat_to_vec<false>(F1, pd.A(placeholders::all, 0));
  mat_to_vec<false>(F2, pd.A(placeholders::all, 1));
  mat_to_vec<false>(F3, pd.A(placeholders::all, 2));
  pd.A.transposeInPlace();
  pd.b << 48, -8, 20;
  pd.add_psd(2, false);
  Solution sol = sym::solve(pd);
  Matrix<double, Dynamic, Dynamic> X_opt(2, 2);
  vec_to_mat<false>(sol.primal_variables(), X_opt);
  X_opt = X_opt.selfadjointView<Eigen::Lower>();
  std::cout << "The optimal matrix is:\n";
  std::cout << X_opt << std::endl;
  std::cout << "The optimal primal objective is:\n";
  std::cout << -pd.c.dot(sol.primal_variables()) << std::endl;
}
