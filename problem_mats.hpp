#ifndef PROBLEM_MATS_HEADER
#define PROBLEM_MATS_HEADER

#include <Eigen/Core>

using namespace Eigen;

struct ProblemMats {
    Matrix<double, Dynamic, Dynamic> A, G;
    Vector<double, Dynamic> c, b, h;
};

#endif /*PROBLEM_MATS_HEADER*/
