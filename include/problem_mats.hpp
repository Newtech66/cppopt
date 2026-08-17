#ifndef PROBLEM_MATS_HEADER
#define PROBLEM_MATS_HEADER

#include <Eigen/Cholesky>
#include <Eigen/Core>

using namespace Eigen;

struct ProblemMats {
    Matrix<double, Dynamic, Dynamic> A, G;
    Vector<double, Dynamic> c, b, h;
};

struct AuxMats {
    Matrix<double, Dynamic, Dynamic> HG;
    Matrix<double, Dynamic, Dynamic> GtHG;
    Vector<double, Dynamic> Hv;
    // by default, LDLT only reads the lower triangle of a matrix
    LDLT<Matrix<double, Dynamic, Dynamic>> GtHGi;
    LDLT<Matrix<double, Dynamic, Dynamic>> AGtHGiAti;
};
// TODO: add constructors

#endif /*PROBLEM_MATS_HEADER*/
