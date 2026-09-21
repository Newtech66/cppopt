#include "nesterovtodd/product_cone.hpp"
#include "core/cone_data.hpp"
#include "core/problem_description.hpp"
#include "core/utilities.hpp"
#include "nesterovtodd/cone.hpp"
#include "nesterovtodd/psd_cone.hpp"
#include <Eigen/Core>
#include <algorithm>
#include <iostream>

namespace sym {
  template <typename T>
  void ProductCone::process_cone(const T& conedata,
                                 const ProblemDescription& probdesc) {
    auto inds = Eigen::seqN(num_variables_, conedata.num_variables());
    tempG = core::sparse_dense_decompose(
        probdesc.G(inds, Eigen::placeholders::all));
    std::cout << "Transposition matrix:\n" << Eigen::PermutationMatrix<Eigen::Dynamic>(tempG.perm).toDenseMatrix() << "\n";
    permsG.push_back(tempG.perm);
    // tempAt = core::sparse_dense_decompose(
    //     probdesc.A(inds, Eigen::placeholders::all).transpose());
    // permsAt.push_back(tempAt.perm);
    offsets.push_back(num_variables_);
    degree_ += conedata.degree();
    num_variables_ += conedata.num_variables();
  }

  ProductCone::ProductCone(const ProblemDescription& probdesc) {
    degree_ = num_variables_ = 0;
    for (auto [conetype, index] : probdesc.list_cones()) {
      switch (conetype) {
      case ConeTypes::PSD: {
        const auto& conedata = probdesc.get_psd_at(index);
        process_cone(conedata, probdesc);
        if (conedata.is_complex) {
          cones.emplace_back(
              std::make_unique<PSD<true>>(conedata, tempG.dense, tempG.sparse));
        } else {
          cones.emplace_back(std::make_unique<PSD<false>>(conedata, tempG.dense,
                                                          tempG.sparse));
        }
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
    for (int i = 0; i < cones.size(); i++) {
      auto inds = Eigen::seqN(offsets[i], cones[i]->num_variables());
      cones[i]->default_point(s(inds), z(inds));
    }
  }

  void ProductCone::set_point(const Eigen::Ref<const Vector>& s,
                              const Eigen::Ref<const Vector>& z) {
    for (int i = 0; i < cones.size(); i++) {
      auto inds = Eigen::seqN(offsets[i], cones[i]->num_variables());
      cones[i]->set_point(s(inds), z(inds));
    }
  }

  void ProductCone::Gt_hessian_G(Eigen::Ref<Matrix> out) const {
    out.setZero();
    Matrix temp;
    temp.resizeLike(out);
    for (int i = 0; i < cones.size(); i++) {
      cones[i]->Gt_hessian_G(temp);
      out += (permsG[i].transpose() * temp * permsG[i].transpose()).eval();
    }
  }

  void ProductCone::hessian_vector_product(const Eigen::Ref<const Vector>& v,
                                           Eigen::Ref<Vector> out) const {
    for (int i = 0; i < cones.size(); i++) {
      auto inds = Eigen::seqN(offsets[i], cones[i]->num_variables());
      cones[i]->hessian_vector_product(v(inds), out(inds));
    }
  }

  void ProductCone::A_inv_hessian_At(Eigen::Ref<Matrix> out) const {
    Matrix temp;
    temp.resizeLike(out);
    for (int i = 0; i < cones.size(); i++) {
      cones[i]->A_inv_hessian_At(temp);
      out += (permsAt[i].transpose() * temp * permsG[i].transpose()).eval();
    }
  }

  void
  ProductCone::inv_hessian_vector_product(const Eigen::Ref<const Vector>& v,
                                          Eigen::Ref<Vector> out) const {
    for (int i = 0; i < cones.size(); i++) {
      auto inds = Eigen::seqN(offsets[i], cones[i]->num_variables());
      cones[i]->inv_hessian_vector_product(v(inds), out(inds));
    }
  }

  double ProductCone::lam_squared_norm() const {
    double res = 0.0;
    for (const auto& cone : cones) {
      res += cone->lam_squared_norm();
    }
    return res;
  }

  double ProductCone::max_step_size(const Eigen::Ref<const Vector>& ds,
                                    const Eigen::Ref<const Vector>& dz) const {
    std::vector<double> step_sizes(cones.size());
    for (int i = 0; i < cones.size(); i++) {
      auto inds = Eigen::seqN(offsets[i], cones[i]->num_variables());
      step_sizes[i] = cones[i]->max_step_size(ds(inds), dz(inds));
    }
    return *std::min_element(step_sizes.begin(), step_sizes.end());
  }

  void ProductCone::compute_residual(double sig, double mu,
                                     const Eigen::Ref<const Vector>& s,
                                     const Eigen::Ref<const Vector>& z,
                                     const Eigen::Ref<const Vector>& ds,
                                     const Eigen::Ref<const Vector>& dz,
                                     Eigen::Ref<Vector> out) const {
    for (int i = 0; i < cones.size(); i++) {
      auto inds = Eigen::seqN(offsets[i], cones[i]->num_variables());
      cones[i]->compute_residual(sig, mu, s(inds), z(inds), ds(inds), dz(inds),
                                 out(inds));
    }
  }
} // namespace sym
