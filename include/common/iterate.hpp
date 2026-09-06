#ifndef COMMON_ITERATE_HEADER
#define COMMON_ITERATE_HEADER

#include <Eigen/Core>

struct PrimalDualVars {
  Eigen::Vector<double, Eigen::Dynamic> x, y, z;

  PrimalDualVars(int n_primal, int n_lincon, int n_conic) {
    x.resize(n_primal);
    y.resize(n_lincon);
    z.resize(n_conic);
  }

  PrimalDualVars& operator+=(const PrimalDualVars& rhs) {
    this->x += rhs.x;
    this->y += rhs.y;
    this->z += rhs.z;
    return *this;
  }

  PrimalDualVars& operator-=(const PrimalDualVars& rhs) {
    this->x -= rhs.x;
    this->y -= rhs.y;
    this->z -= rhs.z;
    return *this;
  }

  PrimalDualVars& operator*=(const double& rhs) {
    this->x *= rhs;
    this->y *= rhs;
    this->z *= rhs;
    return *this;
  }

  PrimalDualVars& operator/=(const double& rhs) {
    this->x /= rhs;
    this->y /= rhs;
    this->z /= rhs;
    return *this;
  }
};

inline PrimalDualVars operator+(PrimalDualVars lhs, const PrimalDualVars& rhs) {
  lhs += rhs;
  return lhs;
}

inline PrimalDualVars operator-(PrimalDualVars lhs, const PrimalDualVars& rhs) {
  lhs -= rhs;
  return lhs;
}

inline PrimalDualVars operator*(PrimalDualVars lhs, const double& rhs) {
  lhs *= rhs;
  return lhs;
}

inline PrimalDualVars operator*(const double& lhs, PrimalDualVars rhs) {
  rhs *= lhs;
  return rhs;
}

inline PrimalDualVars operator/(PrimalDualVars lhs, const double& rhs) {
  lhs /= rhs;
  return lhs;
}

inline PrimalDualVars operator/(const double& lhs, PrimalDualVars rhs) {
  rhs /= lhs;
  return rhs;
}

struct Iterate {
  PrimalDualVars pdv;
  Eigen::Vector<double, Eigen::Dynamic> s;
  double t, k;

  Iterate(int n_primal, int n_lincon, int n_conic)
      : pdv(PrimalDualVars(n_primal, n_lincon, n_conic)) {
    s.resize(n_conic);
  }

  Iterate& operator+=(const Iterate& rhs) {
    this->pdv += rhs.pdv;
    this->s += rhs.s;
    this->t += rhs.t;
    this->k += rhs.k;
    return *this;
  }

  Iterate& operator-=(const Iterate& rhs) {
    this->pdv -= rhs.pdv;
    this->s -= rhs.s;
    this->t -= rhs.t;
    this->k -= rhs.k;
    return *this;
  }

  Iterate& operator*=(const double& rhs) {
    this->pdv *= rhs;
    this->s *= rhs;
    this->t *= rhs;
    this->k *= rhs;
    return *this;
  }

  Iterate& operator/=(const double& rhs) {
    this->pdv /= rhs;
    this->s /= rhs;
    this->t /= rhs;
    this->k /= rhs;
    return *this;
  }
};

inline Iterate operator+(Iterate lhs, const Iterate& rhs) {
  lhs += rhs;
  return lhs;
}

inline Iterate operator-(Iterate lhs, const Iterate& rhs) {
  lhs -= rhs;
  return lhs;
}

inline Iterate operator*(Iterate lhs, const double& rhs) {
  lhs *= rhs;
  return lhs;
}

inline Iterate operator*(const double& lhs, Iterate rhs) {
  rhs *= lhs;
  return rhs;
}

inline Iterate operator/(Iterate lhs, const double& rhs) {
  lhs /= rhs;
  return lhs;
}

inline Iterate operator/(const double& lhs, Iterate rhs) {
  rhs /= lhs;
  return rhs;
}

#endif /*COMMON_ITERATE_HEADER*/
