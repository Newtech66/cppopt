#include <Eigen/Core>
#include <core/conversions.hpp>
#include <core/problem_description.hpp>
#include <core/solution.hpp>
#include <fstream>
#include <iostream>
#include <istream>
#include <nesterovtodd/solve.hpp>
#include <stdexcept>
#include <string>
#include <vector>

using namespace Eigen;

template <typename Derived>
std::istream& operator>>(std::istream& is, MatrixBase<Derived>& m) {
  for (int i = 0; i < m.rows(); i++) {
    for (int j = 0; j < m.cols(); j++) {
      is >> m(i, j);
    }
  }
  return is;
}

int main() {
  std::ifstream in("../../internal/data-files/input3.in");
  if (!in) {
    throw std::runtime_error("File could not be found!");
  }
  int n_primal, n_lincon, n_cones, n_conic = 0;
  in >> n_primal >> n_lincon >> n_cones;
  std::vector<std::pair<std::string, int>> data(n_cones);
  for (int i = 0; i < n_cones; i++) {
    in >> data[i].first >> data[i].second;
    if (data[i].first == "COMPLEXPSD") {
      n_conic += data[i].second * data[i].second;
    }
  }
  ProblemDescription pd(n_primal, n_lincon, n_conic);
  for (const auto& [_, sz] : data) {
    pd.add_psd(sz, true);
  }
  in >> pd.c;
  in >> pd.A;
  in >> pd.b;
  MatrixXd Gf(2 * data[0].second * data[0].second, n_primal);
  VectorXd hf(2 * data[0].second * data[0].second);
  in >> Gf;
  in >> hf;
  for (int i = 0, k = 0; i < data[0].second; i++) {
    for (int j = 0; j < data[0].second; j++, k++) {
      if (i < j) {
        continue;
      }
      if (i == j) {
        pd.G(2 * data[0].second * j - j * j, placeholders::all) =
            Gf(k, placeholders::all);
        pd.h(2 * data[0].second * j - j * j) = hf(k);
      } else {
        pd.G(2 * data[0].second * j - j * j + 2 * (i - j) - 1,
             placeholders::all) = std::sqrt(2) * Gf(k, placeholders::all);
        pd.h(2 * data[0].second * j - j * j + 2 * (i - j) - 1) = hf(k);
      }
    }
  }
  for (int i = 0, k = 0; i < data[0].second; i++) {
    for (int j = 0; j < data[0].second; j++, k++) {
      if (i < j) {
        continue;
      }
      if (i == j) {
        pd.G(2 * data[0].second * j - j * j, placeholders::all) =
            Gf(k, placeholders::all);
        pd.h(2 * data[0].second * j - j * j) = hf(k);
      } else {
        pd.G(2 * data[0].second * j - j * j + 2 * (i - j), placeholders::all) =
            std::sqrt(2) * Gf(k, placeholders::all);
        pd.h(2 * data[0].second * j - j * j + 2 * (i - j)) = hf(k);
      }
    }
  }
  sym::solve(pd);
}
