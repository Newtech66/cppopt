#ifndef ITERATE_HEADER
#define ITERATE_HEADER

#include <Eigen/Core>

using namespace Eigen;

struct PrimalDualVars {
    Vector<double, Dynamic> x, y, z;
    PrimalDualVars &operator+=(const PrimalDualVars &rhs) {
        this->x += rhs.x;
        this->y += rhs.y;
        this->z += rhs.z;
        return *this;
    }
    PrimalDualVars &operator-=(const PrimalDualVars &rhs) {
        this->x -= rhs.x;
        this->y -= rhs.y;
        this->z -= rhs.z;
        return *this;
    }
    PrimalDualVars &operator*=(const double &rhs) {
        this->x *= rhs;
        this->y *= rhs;
        this->z *= rhs;
        return *this;
    }
    PrimalDualVars &operator/=(const double &rhs) {
        this->x *= rhs;
        this->y *= rhs;
        this->z *= rhs;
        return *this;
    }
};

inline PrimalDualVars operator+(PrimalDualVars lhs, const PrimalDualVars &rhs) {
    lhs += rhs;
    return lhs;
}

inline PrimalDualVars operator-(PrimalDualVars lhs, const PrimalDualVars &rhs) {
    lhs -= rhs;
    return lhs;
}

inline PrimalDualVars operator*(PrimalDualVars lhs, const double &rhs) {
    lhs *= rhs;
    return lhs;
}

inline PrimalDualVars operator*(const double &lhs, PrimalDualVars rhs) {
    rhs *= lhs;
    return rhs;
}

inline PrimalDualVars operator/(PrimalDualVars lhs, const double &rhs) {
    lhs /= rhs;
    return lhs;
}

inline PrimalDualVars operator/(const double &lhs, PrimalDualVars rhs) {
    rhs /= lhs;
    return rhs;
}

struct Iterate {
    PrimalDualVars pdv;
    Vector<double, Dynamic> s;
    double t, k;
    Iterate &operator+=(const Iterate &rhs) {
        this->pdv += rhs.pdv;
        this->s += rhs.s;
        this->t += rhs.t;
        this->k += rhs.k;
        return *this;
    }
    Iterate &operator-=(const Iterate &rhs) {
        this->pdv -= rhs.pdv;
        this->s -= rhs.s;
        this->t -= rhs.t;
        this->k -= rhs.k;
        return *this;
    }
    Iterate &operator*=(const double &rhs) {
        this->pdv *= rhs;
        this->s *= rhs;
        this->t *= rhs;
        this->k *= rhs;
        return *this;
    }
    Iterate &operator/=(const double &rhs) {
        this->pdv /= rhs;
        this->s /= rhs;
        this->t /= rhs;
        this->k /= rhs;
        return *this;
    }
};

inline Iterate operator+(Iterate lhs, const Iterate &rhs) {
    lhs += rhs;
    return lhs;
}

inline Iterate operator-(Iterate lhs, const Iterate &rhs) {
    lhs -= rhs;
    return lhs;
}

inline Iterate operator*(Iterate lhs, const double &rhs) {
    lhs *= rhs;
    return lhs;
}

inline Iterate operator*(const double &lhs, Iterate rhs) {
    rhs *= lhs;
    return rhs;
}

inline Iterate operator/(Iterate lhs, const double &rhs) {
    lhs /= rhs;
    return lhs;
}

inline Iterate operator/(const double &lhs, Iterate rhs) {
    rhs /= lhs;
    return rhs;
}
// TODO: Implement constructors.

#endif /*ITERATE_HEADER*/
