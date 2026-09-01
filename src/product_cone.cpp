#include "product_cone.hpp"

void SymProductCone::set_point(const Vector<double, Dynamic> &s, const Vector<double, Dynamic> &z) {
    for (auto &[offset, cone] : psd) {
        auto inds = seqN(offset, cone.num_variables());
        cone.set_point(s(inds), z(inds));
    }
}

void SymProductCone::hessian_G_product(Matrix<double, Dynamic, Dynamic> &out) const{
    for (auto &[offset, cone] : psd) {
        cone.hessian_G_product(out(seqN(offset, cone.num_variables()), placeholders::all));
    }
}

void SymProductCone::hessian_vector_product(const Vector<double, Dynamic> &v,
                                            Vector<double, Dynamic> &out) const {
    for (auto &[offset, cone] : psd) {
        auto inds = seqN(offset, cone.num_variables());
        cone.hessian_vector_product(v(inds), out(inds));
    }
}

double SymProductCone::lam_squared_norm() const {
    double res = 0.0;
    for (auto &[offset, cone] : psd) {
        res += cone.lam_squared_norm();
    }
    return res;
}

double SymProductCone::max_step_size(const Vector<double, Dynamic> &ds,
                                     const Vector<double, Dynamic> &dz) const {
    double res = 0.0;
    for (auto &[offset, cone] : psd) {
        auto inds = seqN(offset, cone.num_variables());
        res = std::min(res, cone.max_step_size(ds(inds), dz(inds)));
    }
    return res;
}

void SymProductCone::compute_residual(double sig, double mu, const Vector<double, Dynamic> &ds,
                                         const Vector<double, Dynamic> &dz,
                                         const Vector<double, Dynamic> &res) const {
    for (auto &[offset, cone] : psd) {
        auto inds = seqN(offset, cone.num_variables());
        cone.compute_residual(sig, mu, ds(inds), dz(inds), res(inds));
    }
}
