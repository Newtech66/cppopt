#include "core/lss.hpp"
#include "core/utilities.hpp"

namespace core {
  void LSS::eval_residuals(const Iterate& w, const ProblemMats& pmats,
                           Iterate& out) const {
    out.x() = w.t * pmats.c;
    core::sparse_dense_prod<Eigen::Vector<double, Eigen::Dynamic>>(
        pmats.sddG, w.z(), true, 1.0, 1.0, out.x());
    core::sparse_dense_prod<Eigen::Vector<double, Eigen::Dynamic>>(
        pmats.sddAt, w.y(), false, 1.0, 1.0, out.x());
    out.y() = w.t * pmats.b;
    core::sparse_dense_prod<Eigen::Vector<double, Eigen::Dynamic>>(
        pmats.sddAt, w.x(), true, -1.0, 1.0, out.y());
    out.z() = w.t * pmats.h - w.s();
    core::sparse_dense_prod<Eigen::Vector<double, Eigen::Dynamic>>(
        pmats.sddG, w.x(), false, -1.0, 1.0, out.z());
    out.t = -pmats.c.dot(w.x()) - pmats.b.dot(w.y()) - pmats.h.dot(w.z()) - w.k;
  }

  void LSS::solve_6_by_6(const ProblemMats& pmats, const Iterate& res,
                         const Iterate& w, const PrimalDualVars& b1,
                         const PrimalDualVars& b2, Iterate& dwout) const {
    dwout.t = (res.t + res.k / w.t + pmats.c.dot(b1.x()) + pmats.b.dot(b1.y()) +
               pmats.h.dot(b1.z())) /
              (w.k / w.t + pmats.c.dot(b2.x()) + pmats.b.dot(b2.y()) +
               pmats.h.dot(b2.z()));
    dwout.x() = b1.x() - dwout.t * b2.x();
    dwout.y() = b1.y() - dwout.t * b2.y();
    dwout.z() = b1.z() - dwout.t * b2.z();
    dwout.s() = dwout.t * pmats.h - res.z();
    core::sparse_dense_prod<Eigen::Vector<double, Eigen::Dynamic>>(
        pmats.sddG, dwout.x(), false, -1.0, 1.0, dwout.s());
    dwout.k = (res.k - w.k * dwout.t) / w.t;
  }

  void LSS::solve_3_by_3(
      const ProblemMats& pmats, const Cone& cone, const Iterate& r,
      const Eigen::Ref<const Eigen::Vector<double, Eigen::Dynamic>>& Hrz,
      PrimalDualVars& out) {
    out.x() = r.x();
    core::sparse_dense_prod<Eigen::Vector<double, Eigen::Dynamic>>(
        pmats.sddG, Hrz + r.s(), true, -1.0, 1.0, out.x());
    out.x() = GtHGi.solve(out.x());
    out.y() = r.y();
    core::sparse_dense_prod<Eigen::Vector<double, Eigen::Dynamic>>(
        pmats.sddAt, out.x(), true, 1.0, 1.0, out.y());
    out.y() = AGtHGiAti.solve(out.y());
    temp.conservativeResizeLike(out.x());
    core::sparse_dense_prod<Eigen::Vector<double, Eigen::Dynamic>>(
        pmats.sddAt, out.y(), false, 1.0, 0.0, temp);
    temp = GtHGi.solve(temp);
    out.x() -= temp;
    temp.conservativeResizeLike(out.z());
    core::sparse_dense_prod<Eigen::Vector<double, Eigen::Dynamic>>(
        pmats.sddG, out.x(), false, 1.0, 0.0, temp);
    cone.hessian_vector_product(temp, out.z());
    out.z() += Hrz + r.s();
  }
} // namespace core
