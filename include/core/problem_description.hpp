#ifndef COMMON_PROBLEM_DESCRIPTION_HEADER
#define COMMON_PROBLEM_DESCRIPTION_HEADER

#include "cone_data.hpp"
#include <Eigen/Core>

class ProblemDescription {
  using Matrix = Eigen::Matrix<double, Eigen::Dynamic, Eigen::Dynamic>;
  using Vector = Eigen::Vector<double, Eigen::Dynamic>;

private:
  int n_primal, n_lincon, n_conic;
  std::vector<std::pair<ConeTypes, int>> cones;
  std::vector<PSDData> psd;

public:
  Matrix A, G;
  Vector c, b, h;
  ProblemDescription(int n_primal, int n_lincon, int n_conic);

  std::array<int, 3> dimensions() const {
    return {n_primal, n_lincon, n_conic};
  }

  // Cone methods
  const std::vector<std::pair<ConeTypes, int>>& list_cones() const;
  void add_psd(int dim, bool is_complex);
  const PSDData& get_psd_at(int index) const;
};

#endif /*COMMON_PROBLEM_DESCRIPTION_HEADER*/
