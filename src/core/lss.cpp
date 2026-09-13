#include <core/ir.hpp>
#include <core/lss.hpp>

namespace core {
  void LSS::eval_residuals(const Iterate& w, const ProblemMats& pmats,
                           Iterate& out) const {
    out.x().noalias() = pmats.G.transpose() * w.z() + w.t * pmats.c;
    out.z().noalias() = -pmats.G * w.x() + w.t * pmats.h - w.s();
    out.t = -pmats.c.dot(w.x()) - pmats.h.dot(w.z()) - w.k;
    if (linear_constraints_exist) {
      out.x() += pmats.A.transpose() * w.y();
      out.y().noalias() = -pmats.A * w.x() + w.t * pmats.b;
      out.t -= pmats.b.dot(w.y());
    }
  }

  void LSS::solve_6_by_6(const ProblemMats& pmats, const Iterate& res,
                         const Iterate& w, const PrimalDualVars& b1,
                         const PrimalDualVars& b2, Iterate& dwout) const {
    dwout.t = (res.t + res.k / w.t + pmats.c.dot(b1.x()) +
               (linear_constraints_exist ? pmats.b.dot(b1.y()) : 0.0) +
               pmats.h.dot(b1.z())) /
              (w.k / w.t + pmats.c.dot(b2.x()) +
               (linear_constraints_exist ? pmats.b.dot(b2.y()) : 0.0) +
               pmats.h.dot(b2.z()));
    dwout.x() = b1.x() - dwout.t * b2.x();
    if (linear_constraints_exist) {
      dwout.y() = b1.y() - dwout.t * b2.y();
    }
    dwout.z() = b1.z() - dwout.t * b2.z();
    dwout.s().noalias() = -pmats.G * dwout.x() + dwout.t * pmats.h - res.z();
    dwout.k = (res.k - w.k * dwout.t) / w.t;
  }

  void LSS::solve_3_by_3(
      const ProblemMats& pmats, const Iterate& r,
      const Eigen::Ref<const Eigen::Vector<double, Eigen::Dynamic>>& Hrz,
      PrimalDualVars& out) const {
    out.x().noalias() =
        solve_ir_vec(GtHG, r.x() - pmats.G.transpose() * (Hrz + r.s()), GtHGi);
    if (linear_constraints_exist) {
      out.y().noalias() =
          solve_ir_vec(AGtHGiAt, r.y() + pmats.A * out.x(), AGtHGiAti);
      out.x() -= solve_ir_vec(GtHG, pmats.A.transpose() * out.y(), GtHGi);
    }
    out.z().noalias() = Hrz + r.s() + HG * out.x();
  }
} // namespace core
