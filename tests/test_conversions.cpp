/* Test all conversion routines (v2m, m2v, m2t, t2m).
*/

#include <complex>
#include <core/conversions.hpp>
#include <Eigen/Core>
#include <contrib/Eigen/Tensor>
#include <iostream>

using namespace Eigen;

int main() {
  MatrixXcd A(5, 5);
  VectorXd b(25);
  A.setRandom();
  A = A.selfadjointView<Lower>();
  A.diagonal().imag().setZero();
  std::cout << "A:\n" << A << "\n";
  m2v<true>(A, b);
  std::cout << "m2v(A):\n" << b << "\n";
  v2m<true>(b, A);
  std::cout << "v2m(m2v(A)):\n" << A << "\n";
  MatrixXd B(25, 3);
  B.setRandom();
  std::cout << "B:\n" << B << "\n";
  Tensor<std::complex<double>, 3> T(5, 5, 3);
  m2t<true>(B, T);
  std::cout << "m2t(B):\n" << T.shuffle(std::array<int, 3>{2, 0, 1}) << "\n";
  t2m<true>(T, B);
  std::cout << "t2m(m2t(B)):\n" << B << "\n";
}
