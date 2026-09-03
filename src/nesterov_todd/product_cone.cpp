#include "nesterov_todd/product_cone.hpp"
#include "nesterov_todd/cone.hpp"
#include <algorithm>
#include <numeric>

namespace Sym {
  void ProductCone::set_point(const Vector& s, const Vector& z) {
    std::for_each(cones.begin(), cones.end(), [&](std::pair<int, Cone*> item) {
      auto [offset, cone] = item;
      auto inds = Eigen::seqN(offset, cone->num_variables());
      cone->set_point(s(inds), z(inds));
    });
  }

  void ProductCone::hessian_G_product(Matrix& out) const {
    std::for_each(cones.begin(), cones.end(), [&](std::pair<int, Cone*> item) {
      auto [offset, cone] = item;
      auto inds = Eigen::seqN(offset, cone->num_variables());
      cone->hessian_G_product(out(inds, Eigen::placeholders::all));
    });
  }

  void ProductCone::hessian_vector_product(const Vector& v, Vector& out) const {
    std::for_each(cones.begin(), cones.end(), [&](std::pair<int, Cone*> item) {
      auto [offset, cone] = item;
      auto inds = Eigen::seqN(offset, cone->num_variables());
      cone->hessian_vector_product(v(inds), out(inds));
    });
  }

  double ProductCone::lam_squared_norm() const {
    return std::accumulate(cones.begin(), cones.end(), 0.0,
                           [&](double sum, std::pair<int, Cone*> item) {
      return sum + item.second->lam_squared_norm();
    });
  }

  double ProductCone::max_step_size(const Vector& ds, const Vector& dz) const {
    std::vector<double> step_sizes(cones.size());
    std::transform(cones.begin(), cones.end(), step_sizes.begin(),
                   [&](std::pair<int, Cone*> item) {
      auto [offset, cone] = item;
      auto inds = Eigen::seqN(offset, cone->num_variables());
      return cone->max_step_size(ds(inds), dz(inds));
    });
    return *std::min_element(step_sizes.begin(), step_sizes.end());
  }

  void ProductCone::compute_residual(double sig, double mu, const Vector& ds,
                                     const Vector& dz, Vector& out) const {
    std::for_each(cones.begin(), cones.end(), [&](std::pair<int, Cone*> item) {
      auto [offset, cone] = item;
      auto inds = Eigen::seqN(offset, cone->num_variables());
      cone->compute_residual(sig, mu, ds(inds), dz(inds), out(inds));
    });
  }
} // namespace Sym
