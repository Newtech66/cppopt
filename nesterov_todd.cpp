#include "iterate.hpp"
#include "problem_mats.hpp"
#include "stepper_funcs.hpp"
#include <Eigen/Cholesky>
#include <Eigen/Core>

using namespace Eigen;

struct NTAux {
    Matrix<double, Dynamic, Dynamic> HG;
    Matrix<double, Dynamic, Dynamic> GtHG;
    Matrix<double, Dynamic, Dynamic> AGtHGiAt;
    // by default, LDLT only reads the lower triangle of a matrix
    LDLT<Matrix<double, Dynamic, Dynamic>> GtHGi;
    LDLT<Matrix<double, Dynamic, Dynamic>> AGtHGiAi;
    Vector<double, Dynamic> ww, lam;
};

void nesterov_todd_step(Iterate &w, const ProblemMats &pmats, const ProductCone &pcone,
                        NTAux &auxdat) {
    // First we need to compute the scaling point ww, the scaling matrix W, and
    // the scaled variable lambda. The scaling matrix is a block diagonal matrix,
    // so we store it as such. lambda is computed from each cone and stitched
    // together at the end. These three objects are constant over the entire step.
    // ...
    // All auxiliary matrices are fixed for all substeps. So we can precompute
    // them.
    pcone.hessian_matrix_product(pmats.G, auxdat.HG);
    auxdat.GtHG.noalias() = pmats.G.transpose() * auxdat.HG;
    auxdat.GtHGi.compute(auxdat.GtHG);

    // The result of the 3x3 computation with (dx2, dy2, dz2) is always
    // fixed. So that can be precomputed as well.
    // First we compute the prediction direction.
    Iterate wp, resp;
    eval_newton_matrix(w, pmats, resp.pdv, resp.t);
    resp.s = w.pdv.z;
    resp.k = w.t * w.k;
    resp *= -1;
    // Then compute the combined direction.
}
