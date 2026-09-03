#include "nesterov_todd/cones/product_cone.hpp"
#include <algorithm>

namespace Sym {
  void ProductCone::set_point(const Eigen::Vector<double, Eigen::Dynamic>& s,
                              const Eigen::Vector<double, Eigen::Dynamic>& z) {
    std::for_each(cones.begin(), cones.end(),
                  [&](SymCone* cone) { cone->set_point(); });
  }

  void ProductCone::hessian_G_product(
      Eigen::Matrix<double, Eigen::Dynamic, Eigen::Dynamic>& out) const {
    for (auto& [offset, cone] : psd) {
      cone.hessian_G_product(
          out(seqN(offset, cone.num_variables()), placeholders::all));
    }
  }

  void ProductCone::hessian_vector_product(
      const Eigen::Vector<double, Eigen::Dynamic>& v,
      Eigen::Vector<double, Eigen::Dynamic>& out) const {
    for (auto& [offset, cone] : psd) {
      auto inds = seqN(offset, cone.num_variables());
      cone.hessian_vector_product(v(inds), out(inds));
    }
  }

  double ProductCone::lam_squared_norm() const {
    double res = 0.0;
    for (auto& [offset, cone] : psd) {
      res += cone.lam_squared_norm();
    }
    return res;
  }

  double ProductCone::max_step_size(
      const Eigen::Vector<double, Eigen::Dynamic>& ds,
      const Eigen::Vector<double, Eigen::Dynamic>& dz) const {
    double res = 0.0;
    for (auto& [offset, cone] : psd) {
      auto inds = seqN(offset, cone.num_variables());
      res = std::min(res, cone.max_step_size(ds(inds), dz(inds)));
    }
    return res;
  }

  void ProductCone::compute_residual(
      double sig, double mu, const Eigen::Vector<double, Eigen::Dynamic>& ds,
      const Eigen::Vector<double, Eigen::Dynamic>& dz,
      const Eigen::Vector<double, Eigen::Dynamic>& res) const {
    for (auto& [offset, cone] : psd) {
      auto inds = seqN(offset, cone.num_variables());
      cone.compute_residual(sig, mu, ds(inds), dz(inds), res(inds));
    }
  }
} // namespace Sym
