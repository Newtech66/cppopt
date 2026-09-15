/*
http://www.opt.c.titech.ac.jp/kojima/articles/b-308.pdf
https://qics.dev/examples/sdp/product.html
SDPA User's Manual Example 2
*/

#include <core/conversions.hpp>
#include <core/problem_description.hpp>
#include <core/solution.hpp>
#include <iostream>
#include <nesterovtodd/solve.hpp>

using namespace Eigen;

int main() {
  ProblemDescription pd(5, 0, 11);
  pd.c << 1.1, -10, 6.6, 19, 4.1;
  MatrixXd T1(2, 2), T2(3, 3);
  VectorXd T3(2), T4(11);
  // F0
  T1 << -1.4, -3.2, -3.2, -28;
  T2 << 15, -12, 2.1, -12, 16, -3.8, 2.1, -3.8, 15;
  T3 << 1.8, -4.0;
  mat_to_vec<false>(T1, T4(seqN(0, 3)));
  mat_to_vec<false>(T2, T4(seqN(3, 6)));
  T4(seqN(9, 2)) = T3;
  pd.h = -T4;
  // F1
  T1 << 0.5, 5.2, 5.2, -5.3;
  T2 << 7.8, -2.4, 6.0, -2.4, 4.2, 6.5, 6.0, 6.5, 2.1;
  T3 << -4.5, -3.5;
  mat_to_vec<false>(T1, T4(seqN(0, 3)));
  mat_to_vec<false>(T2, T4(seqN(3, 6)));
  T4(seqN(9, 2)) = T3;
  pd.G(placeholders::all, 0) = -T4;
  // F2
  T1 << 1.7, 7.0, 7.0, -9.3;
  T2 << -1.9, -0.9, -1.3, -0.9, -0.8, -2.1, -1.3, -2.1, 4.0;
  T3 << -0.2, -3.7;
  mat_to_vec<false>(T1, T4(seqN(0, 3)));
  mat_to_vec<false>(T2, T4(seqN(3, 6)));
  T4(seqN(9, 2)) = T3;
  pd.G(placeholders::all, 1) = -T4;
  // F3
  T1 << 6.3, -7.5, -7.5, -3.3;
  T2 << 0.2, 8.8, 5.4, 8.8, 3.4, -0.4, 5.4, -0.4, 7.5;
  T3 << -3.3, -4.0;
  mat_to_vec<false>(T1, T4(seqN(0, 3)));
  mat_to_vec<false>(T2, T4(seqN(3, 6)));
  T4(seqN(9, 2)) = T3;
  pd.G(placeholders::all, 2) = -T4;
  // F4
  T1 << -2.4, -2.5, -2.5, -2.9;
  T2 << 3.4, -3.2, -4.5, -3.2, 3.0, -4.8, -4.5, -4.8, 3.6;
  T3 << 4.8, 9.7;
  mat_to_vec<false>(T1, T4(seqN(0, 3)));
  mat_to_vec<false>(T2, T4(seqN(3, 6)));
  T4(seqN(9, 2)) = T3;
  pd.G(placeholders::all, 3) = -T4;
  // F5
  T1 << -6.5, -5.4, -5.4, -6.6;
  T2 << 6.7, -7.2, -3.6, -7.2, 7.3, -3.0, -3.6, -3.0, -1.4;
  T3 << 6.1, -1.5;
  mat_to_vec<false>(T1, T4(seqN(0, 3)));
  mat_to_vec<false>(T2, T4(seqN(3, 6)));
  T4(seqN(9, 2)) = T3;
  pd.G(placeholders::all, 4) = -T4;
  pd.add_psd(2, false);
  pd.add_psd(3, false);
  // The following lines should be replaced with the non-negative orthant
  // when that is implemented.
  pd.add_psd(1, false);
  pd.add_psd(1, false);
  Solution sol = sym::solve(pd);
  VectorXd dual = -pd.G * sol.primal_variables() + pd.h;
  MatrixXd X_opt;
  std::cout << "Optimal variable X_opt (in block form):\n";
  std::cout << "Block 1:\n";
  X_opt.resize(2, 2);
  vec_to_mat<false>(dual(seqN(0, 3)), X_opt);
  X_opt = X_opt.selfadjointView<Lower>();
  std::cout << X_opt << std::endl;
  std::cout << "Block 2:\n";
  X_opt.resize(3, 3);
  vec_to_mat<false>(dual(seqN(3, 6)), X_opt);
  X_opt = X_opt.selfadjointView<Lower>();
  std::cout << X_opt << std::endl;
  std::cout << "Block 3:\n";
  X_opt.resize(2, 2);
  X_opt.setZero();
  X_opt = dual(seqN(9, 2)).asDiagonal();
  std::cout << X_opt << std::endl;
}
