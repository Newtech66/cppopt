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
    ProblemDescription pd;
    pd.c << 2, -2, -2,  0,  0,
                3, -2, -2,  0,
                    3,  0, -2,
                        2, -2,
                            2;
    pd.c *= -1;
    pd.A = MatrixXd::Zero(5, 15);
    pd.A(0, 0) = pd.A(1, 5) = pd.A(2, 9) = pd.A(3, 12) = pd.A(4, 14) = 1;
    pd.b = VectorXd::Ones(5);
    pd.G = -MatrixXd::Identity(15, 15);
    pd.h = VectorXd::Zero(15);
    pd.add_psd_cone(5);
    Iterate w = solve(pd);
}