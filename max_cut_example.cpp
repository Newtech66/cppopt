/*
https://qics.dev/examples/sdp/maxcut.html
max ⟨ C,X ⟩
s.t X_ii = 1 i=1,...,5
    X ⪰ 0
C = [ 2 -1 -1  0  0]
    [-1  3 -1 -1  0]
    [-1 -1  3  0 -1]
    [ 0 -1  0  2 -1]
    [ 0  0 -1 -1  2]
*/

#include "problem_mats.hpp"
#include "product_cone.hpp"
#include "iterate.hpp"

int main(){
    ProblemMats pm;
    pm.c << 2, -2, -2,  0,  0,
                3, -2, -2,  0,
                    3,  0, -2,
                        2, -2,
                            2;
    pm.c *= -1;
    pm.A = MatrixXd::Zero(5, 15);
    pm.A(0, 0) = pm.A(1, 5) = pm.A(2, 9) = pm.A(3, 12) = pm.A(4, 14) = 1;
    pm.b = VectorXd::Ones(5);
    pm.G = -MatrixXd::Identity(15, 15);
    pm.h = VectorXd::Zero(15);
    ProductCone pc;
    pc.add_psd_cone(5);
    Iterate w = solve(pm, pc);
}