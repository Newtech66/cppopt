#include "common/problem_mats.hpp"

ProblemMats::ProblemMats(const ProblemDescription& probdesc) {
  auto [n_primal, n_lincon, n_conic] = probdesc.dimensions();
  this->A = probdesc.A;
  this->G = probdesc.G;
  this->c = probdesc.c;
  this->b = probdesc.b;
  this->h = probdesc.h;
  if (not(A.rows() == n_lincon and A.cols() == n_primal)) {
    throw std::range_error("Dimensions of A are incorrect!");
  }
  if (not(G.rows() == n_conic and G.cols() == n_primal)) {
    throw std::range_error("Dimensions of G are incorrect!");
  }
  if (c.rows() != n_primal) {
    throw std::range_error("Dimensions of c are incorrect!");
  }
  if (b.rows() != n_lincon) {
    throw std::range_error("Dimensions of b are incorrect!");
  }
  if (h.rows() != n_conic) {
    throw std::range_error("Dimensions of h are incorrect!");
  }
}
