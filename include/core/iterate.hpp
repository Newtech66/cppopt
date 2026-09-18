#ifndef COMMON_ITERATE_HEADER
#define COMMON_ITERATE_HEADER

#include <Eigen/Core>

struct Iterate {
  using Vector = Eigen::Vector<double, Eigen::Dynamic>;

private:
  int n_primal, n_lincon, n_conic;

public:
  Vector xyzs;
  double t{}, k{};

  Iterate(int n_primal, int n_lincon, int n_conic)
      : n_primal(n_primal), n_lincon(n_lincon), n_conic(n_conic) {
    xyzs.resize(n_primal + n_lincon + n_conic + n_conic);
  }

  Eigen::Ref<Vector> x() { return xyzs(Eigen::seqN(0, n_primal)); }

  Eigen::Ref<Vector> y() { return xyzs(Eigen::seqN(n_primal, n_lincon)); }

  Eigen::Ref<Vector> z() {
    return xyzs(Eigen::seqN(n_primal + n_lincon, n_conic));
  }

  Eigen::Ref<Vector> s() {
    return xyzs(Eigen::seqN(n_primal + n_lincon + n_conic, n_conic));
  }

  const Eigen::Ref<const Vector> x() const {
    return xyzs(Eigen::seqN(0, n_primal));
  }

  const Eigen::Ref<const Vector> y() const {
    return xyzs(Eigen::seqN(n_primal, n_lincon));
  }

  const Eigen::Ref<const Vector> z() const {
    return xyzs(Eigen::seqN(n_primal + n_lincon, n_conic));
  }

  const Eigen::Ref<const Vector> s() const {
    return xyzs(Eigen::seqN(n_primal + n_lincon + n_conic, n_conic));
  }

  Iterate& operator+=(const Iterate& rhs) {
    this->xyzs += rhs.xyzs;
    this->t += rhs.t;
    this->k += rhs.k;
    return *this;
  }

  Iterate& operator-=(const Iterate& rhs) {
    this->xyzs -= rhs.xyzs;
    this->t -= rhs.t;
    this->k -= rhs.k;
    return *this;
  }

  Iterate& operator*=(const double& rhs) {
    this->xyzs *= rhs;
    this->t *= rhs;
    this->k *= rhs;
    return *this;
  }

  Iterate& operator/=(const double& rhs) {
    this->xyzs /= rhs;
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
