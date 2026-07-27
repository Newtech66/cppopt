#include "product_cone.hpp"

void ProductCone::set_point_nt(const Ref<const Vector<double, Dynamic>> &s,
                               const Ref<const Vector<double, Dynamic>> &z) {
    for (auto &[offset, cone] : psd) {
        cone.set_point_nt(s(seqN(offset, cone.num_variables())));
    }
}
