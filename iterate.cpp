#include <Eigen/Core>

using namespace Eigen;

template <int n, int p, int q> struct PrimalDualVars {
    Vector<double, n> x;
    Vector<double, p> y;
    Vector<double, q> z;
};

template <int n, int p, int q> struct Iterate {
    PrimalDualVars<n, p, q> pdv;
    Vector<double, q> s;
    double t, k;
};
// TODO: must implement scalar multiplication and division operations
