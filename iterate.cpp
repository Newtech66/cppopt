#include <Eigen/Core>

using namespace Eigen;

template <int n, int p, int q> struct Iterate {
  Vector<double, n> x;
  Vector<double, p> y;
  Vector<double, q> z, s;
  double t, k;
};
// must implement scalar multiplication and division operations
