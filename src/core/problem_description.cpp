#include <core/problem_description.hpp>

ProblemDescription::ProblemDescription(int n_primal, int n_lincon, int n_conic)
    : n_primal(n_primal), n_lincon(n_lincon), n_conic(n_conic) {
  A.setZero(n_lincon, n_primal);
  G.setIdentity(n_conic, n_primal);
  G *= -1;
  c.setZero(n_primal);
  b.setZero(n_lincon);
  h.setZero(n_conic);
}

const std::vector<std::pair<ConeTypes, int>>&
ProblemDescription::list_cones() const {
  return cones;
}

void ProblemDescription::add_psd(int dim, bool is_complex) {
  cones.emplace_back(ConeTypes::PSD, psd.size());
  psd.emplace_back(dim, is_complex);
}

const PSDData& ProblemDescription::get_psd_at(int index) const {
  return psd.at(index);
}
