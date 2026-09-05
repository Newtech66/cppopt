#ifndef COMMON_PROBLEM_MATS_HEADER
#define COMMON_PROBLEM_MATS_HEADER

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
  // Perhaps these should not belong here. These classes can be created
  // inside the stepper with little overhead.
  Eigen::LDLT<Eigen::Matrix<double, Eigen::Dynamic, Eigen::Dynamic>> GtHGi;
  Eigen::LDLT<Eigen::Matrix<double, Eigen::Dynamic, Eigen::Dynamic>> AGtHGiAti;

  AuxMats(int n_primal, int n_conic) {
    HG.resize(n_conic, n_primal);
    GtHG.resize(n_primal, n_primal);
    Hv.resize(n_conic);
  }
};

#endif /*COMMON_PROBLEM_MATS_HEADER*/
