#ifndef COMMON_PROBLEM_DESCRIPTION_HEADER
#define COMMON_PROBLEM_DESCRIPTION_HEADER

#include "cone_specifications.hpp"
#include <Eigen/Core>
#include <Eigen/SparseCore>

class ProblemDescription {
  using SparseMatrix = Eigen::SparseMatrix<double>;
  using Matrix = Eigen::Matrix<double, Eigen::Dynamic, Eigen::Dynamic>;
  using Vector = Eigen::Vector<double, Eigen::Dynamic>;

private:
  Vector c, b, h;
  Matrix A, G;
  SparseMatrix A_sparse, G_sparse;
  std::vector<std::pair<ConeTypes, int>> cones;
  std::vector<PSDData> psd;

public:
  // Dense methods
  void set_A(const Matrix& A);
  void set_G(const Matrix& G);
  void set_c(const Vector& c);
  void set_b(const Vector& b);
  void set_h(const Vector& h);
  // Sparse methods
  void set_A(const SparseMatrix& A);
  void set_G(const SparseMatrix& G);
  // Cone methods
  void add_psd(int dim);
};

#endif /*COMMON_PROBLEM_DESCRIPTION_HEADER*/
