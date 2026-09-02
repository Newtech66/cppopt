#include "problem_description.hpp"

using namespace Eigen;

Iterate solve(ProblemDescription &probdesc) {
    probdesc.preprocess();
    Iterate w;
    // We set the problem here
    if (probdesc.is_symmetric()) {
        SymProductCone pc(probdesc);
    } else {
        throw std::logic_error("Non-symmetric solver not implemented.");
    }
    return w;
}
