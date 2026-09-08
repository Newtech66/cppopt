#ifndef COMMON_PRIMAL_DUAL_VARS_HEADER
#define COMMON_PRIMAL_DUAL_VARS_HEADER

#include <Eigen/Core>

struct PrimalDualVars {
  using Vector = Eigen::Vector<double, Eigen::Dynamic>;

private:
  int n_primal, n_lincon, n_conic;

public:
  Vector xyz;

  PrimalDualVars(int n_primal, int n_lincon, int n_conic)
      : n_primal(n_primal), n_lincon(n_lincon), n_conic(n_conic) {
    xyz.resize(n_primal + n_lincon + n_conic);
  }

  Eigen::Ref<Vector> x() { return xyz(Eigen::seqN(0, n_primal)); }

  Eigen::Ref<Vector> y() { return xyz(Eigen::seqN(n_primal, n_lincon)); }

  Eigen::Ref<Vector> z() {
    return xyz(Eigen::seqN(n_primal + n_lincon, n_conic));
  }

  const Eigen::Ref<const Vector> x() const {
    return xyz(Eigen::seqN(0, n_primal));
  }

  const Eigen::Ref<const Vector> y() const {
    return xyz(Eigen::seqN(n_primal, n_lincon));
  }

  const Eigen::Ref<const Vector> z() const {
    return xyz(Eigen::seqN(n_primal + n_lincon, n_conic));
  }

  PrimalDualVars& operator+=(const PrimalDualVars& rhs) {
    this->xyz += rhs.xyz;
    return *this;
  }

  PrimalDualVars& operator-=(const PrimalDualVars& rhs) {
    this->xyz -= rhs.xyz;
    return *this;
  }

  PrimalDualVars& operator*=(const double& rhs) {
    this->xyz *= rhs;
    return *this;
  }

  PrimalDualVars& operator/=(const double& rhs) {
    this->xyz /= rhs;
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

#endif /*COMMON_PRIMAL_DUAL_VARS_HEADER*/
