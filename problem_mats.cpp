#include <Eigen/Core>

using namespace Eigen;

template <int n, int p, int q> struct ProblemMats {
    Matrix<double, p, n> A;
    Matrix<double, q, n> G;
    Vector<double, n> c;
    Vector<double, p> b;
    Vector<double, q> h;
};
