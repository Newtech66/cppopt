#ifndef PRODUCT_CONE_HEADER
#define PRODUCT_CONE_HEADER

#include <Eigen/Core>
#include <vector>

using namespace Eigen;

class ProductCone {
    std::vector<PSDCone> psdcones;
};

#endif /*PRODUCT_CONE_HEADER*/
