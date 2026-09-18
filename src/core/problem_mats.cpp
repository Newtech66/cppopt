#include "core/problem_mats.hpp"

ProblemMats::ProblemMats(const ProblemDescription& probdesc)
    : A(probdesc.A), G(probdesc.G), c(probdesc.c), b(probdesc.b),
      h(probdesc.h) {
  auto [n_primal, n_lincon, n_conic] = probdesc.dimensions();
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
