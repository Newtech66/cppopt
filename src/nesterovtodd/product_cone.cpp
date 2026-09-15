#include <algorithm>
#include <core/problem_description.hpp>
#include <nesterovtodd/cone.hpp>
#include <nesterovtodd/product_cone.hpp>
#include <nesterovtodd/psd_cone.hpp>

namespace sym {
  ProductCone::ProductCone(const ProblemDescription& probdesc) {
    degree_ = num_variables_ = 0;
    for (auto [conetype, index] : probdesc.list_cones()) {
      switch (conetype) {
      case ConeTypes::PSD: {
        const auto& conedata = probdesc.get_psd_at(index);
        auto inds = Eigen::seqN(num_variables_, conedata.num_variables());
        if (conedata.is_complex) {
          cones.emplace_back(
              num_variables_,
              std::make_unique<PSD<true>>(
                  conedata, probdesc.G(inds, Eigen::placeholders::all)));
        } else {
          cones.emplace_back(
              num_variables_,
              std::make_unique<PSD<false>>(
                  conedata, probdesc.G(inds, Eigen::placeholders::all)));
        }
        degree_ += conedata.degree();
        num_variables_ += conedata.num_variables();
        break;
      }
      default:
        throw std::logic_error(
            "Unsupported cone for symmetric (Nesterov-Todd) solver!");
      }
    }
    auto [n_primal, n_lincon, n_conic] = probdesc.dimensions();
    if (num_variables_ != n_conic) {
      throw std::range_error(
          "Number of conic variables does not match number of conic variables "
          "derived from cone specifications!");
    }
  }

  void ProductCone::default_point(Eigen::Ref<Vector> s,
                                  Eigen::Ref<Vector> z) const {
    std::for_each(cones.begin(), cones.end(),
                  [&](const std::pair<int, std::unique_ptr<Cone>>& item) {
      const auto& [offset, cone] = item;
      auto inds = Eigen::seqN(offset, cone->num_variables());
      cone->default_point(s(inds), z(inds));
    });
  }

  void ProductCone::set_point(const Eigen::Ref<const Vector>& s,
                              const Eigen::Ref<const Vector>& z) {
    std::for_each(cones.begin(), cones.end(),
                  [&](std::pair<int, std::unique_ptr<Cone>>& item) {
      auto& [offset, cone] = item;
      auto inds = Eigen::seqN(offset, cone->num_variables());
      cone->set_point(s(inds), z(inds));
    });
  }

  void ProductCone::hessian_G_product(Eigen::Ref<Matrix> out) const {
    std::for_each(cones.begin(), cones.end(),
                  [&](const std::pair<int, std::unique_ptr<Cone>>& item) {
      const auto& [offset, cone] = item;
      auto inds = Eigen::seqN(offset, cone->num_variables());
      cone->hessian_G_product(out(inds, Eigen::placeholders::all));
    });
  }

  void ProductCone::hessian_vector_product(const Eigen::Ref<const Vector>& v,
                                           Eigen::Ref<Vector> out) const {
    std::for_each(cones.begin(), cones.end(),
                  [&](const std::pair<int, std::unique_ptr<Cone>>& item) {
      const auto& [offset, cone] = item;
      auto inds = Eigen::seqN(offset, cone->num_variables());
      cone->hessian_vector_product(v(inds), out(inds));
    });
  }

  double ProductCone::lam_squared_norm() const {
    double res = 0.0;
    for (const auto& [_, cone] : cones) {
      res += cone->lam_squared_norm();
    }
    return res;
  }

  double ProductCone::max_step_size(const Eigen::Ref<const Vector>& ds,
                                    const Eigen::Ref<const Vector>& dz) const {
    std::vector<double> step_sizes(cones.size());
    std::transform(cones.begin(), cones.end(), step_sizes.begin(),
                   [&](const std::pair<int, std::unique_ptr<Cone>>& item) {
      const auto& [offset, cone] = item;
      auto inds = Eigen::seqN(offset, cone->num_variables());
      return cone->max_step_size(ds(inds), dz(inds));
    });
    return *std::min_element(step_sizes.begin(), step_sizes.end());
  }

  void ProductCone::compute_residual(double sig, double mu,
                                     const Eigen::Ref<const Vector>& s,
                                     const Eigen::Ref<const Vector>& z,
                                     const Eigen::Ref<const Vector>& ds,
                                     const Eigen::Ref<const Vector>& dz,
                                     Eigen::Ref<Vector> out) const {
    std::for_each(cones.begin(), cones.end(),
                  [&](const std::pair<int, std::unique_ptr<Cone>>& item) {
      const auto& [offset, cone] = item;
      auto inds = Eigen::seqN(offset, cone->num_variables());
      cone->compute_residual(sig, mu, s(inds), z(inds), ds(inds), dz(inds),
                             out(inds));
    });
  }
} // namespace sym
