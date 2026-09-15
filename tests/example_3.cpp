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

#include <core/conversions.hpp>
#include <core/problem_description.hpp>
#include <core/solution.hpp>
#include <nesterovtodd/solve.hpp>
#include <iostream>

using namespace Eigen;

int main() {
  ProblemDescription pd(6, 1, 6);
  MatrixXd C(3, 3);
  C << -3,  0,  1,
        0, -2,  0,
        1,  0, -3;
  mat_to_vec<false>(-C, pd.c);
  MatrixXd A(3, 3);
  A <<  3,  0,  1,
        0,  4,  0,
        1,  0,  5;
  mat_to_vec<false>(A, pd.A.transpose());
  pd.b.setOnes();
  pd.add_psd(3, false);
  Solution sol = sym::solve(pd);
  Matrix<double, Dynamic, Dynamic> X_opt(3, 3);
  vec_to_mat<false>(sol.primal_variables(), X_opt);
  X_opt = X_opt.selfadjointView<Eigen::Lower>();
  std::cout << "The optimal matrix is:\n";
  std::cout << X_opt << std::endl;
  std::cout << "The optimal primal objective is:\n";
  std::cout << -pd.c.dot(sol.primal_variables()) << std::endl;
}
