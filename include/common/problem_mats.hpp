#ifndef PROBLEM_MATS_HEADER
#define PROBLEM_MATS_HEADER

#include "problem_description.hpp"
#include <Eigen/Cholesky>
#include <Eigen/Core>

struct ProblemMats {
  Eigen::Matrix<double, Eigen::Dynamic, Eigen::Dynamic> A, G;
  Eigen::Vector<double, Eigen::Dynamic> c, b, h;
  ProblemMats(const ProblemDescription& probdesc);
};

struct AuxMats {
  Eigen::Matrix<double, Eigen::Dynamic, Eigen::Dynamic> HG;
  Eigen::Matrix<double, Eigen::Dynamic, Eigen::Dynamic> GtHG;
  Eigen::Vector<double, Eigen::Dynamic> Hv;
  // by default, LDLT only reads the lower triangle of a matrix
  Eigen::LDLT<Eigen::Matrix<double, Eigen::Dynamic, Eigen::Dynamic>> GtHGi;
  Eigen::LDLT<Eigen::Matrix<double, Eigen::Dynamic, Eigen::Dynamic>> AGtHGiAti;

  AuxMats(int n_conic) {
    HG.resize(n_conic, n_conic);
    GtHG.resize(n_conic, n_conic);
    Hv.resize(n_conic);
  }
};

#endif /*PROBLEM_MATS_HEADER*/
