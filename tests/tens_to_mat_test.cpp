#include <common/conversions.hpp>
#include <iostream>

using namespace Eigen;

int main() {
  Tensor<double, 3> T(3, 3, 2);
  T.setRandom();
  MatrixXd A(6, 2);
  tens_to_mat(T, A);
  std::cout << "T:\n" << T.shuffle(std::array<Index, 3>{2, 0, 1}) << std::endl;
  MatrixXd B(3, 3);
  vec_to_mat(A(placeholders::all, 0), B);
  std::cout << "B0:\n" << B << std::endl;
  vec_to_mat(A(placeholders::all, 1), B);
  std::cout << "B1:\n" << B << std::endl;
}