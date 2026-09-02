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

#include "cppopt.hpp"

int main(){
    /*
    The ProblemDescription class holds all the relevant data about a problem.

    n_primal = number of primal variables
    n_lincon = number of linear constraints
    n_conic = number of conic variables
    */
    ProblemDescription pd(n_primal, n_lincon, n_conic);
    /*
    Initial value of c, A, b, h is 0. Initial value of G is -Id.
    All methods verify that the passed values match the expected dimensions.
    */
    pd.set_c(/*c*/);
    pd.set_A(/*A*/);
    pd.set_b(/*b*/);
    pd.set_G(/*G*/);
    pd.set_h(/*h*/);
    /*
    There are likewise other methods to add other cones.
    There is internal validation to ensure that the sum of variables from all
    cones adds up to n_conic.

    I considered adding a method to remove cones, but let's keep complexity low.
    */
    pd.add_psd(/*size*/, /*is_complex*/);
    /*
    I chose solve(pd) over pd.solve(). Why? I don't know.
    Consider a SolverOptions class or similar to pass user options. 
    The solve() function returns a Solution class that holds data about the
    final result. It should only have getter methods and no setters.
    */
    Solution sol = solve(pd, /*options?*/);
}