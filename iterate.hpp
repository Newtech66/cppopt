#ifndef ITERATE_HEADER
#define ITERATE_HEADER

#include <Eigen/Core>

using namespace Eigen;

struct PrimalDualVars {
    Vector<double, Dynamic> x, y, z;
};

struct Iterate {
    PrimalDualVars pdv;
    Vector<double, Dynamic> s;
    double t, k;
};
// TODO: Implement constructors.
// TODO: Implement scalar multiplication and division operations.

#endif /*ITERATE_HEADER*/
