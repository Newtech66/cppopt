# Basic idea:
Both the symmetric and non-symmetric algorithms are based on the solution of a
sequence of linear problems obtained by choosing a method of linearizing about
a point along the central path and a strategy of picking a direction to move in
and by how much. The direction is obtained by solving a set of linear equations
and the step size (I think) is chosen aggressively to go as far as possible while
still being inside the cone (at least for Nesterov-Todd and Skajaa-Ye). The linear
system in question is always the homogeneous self-dual embedding.

# Steppers (symmetric and non-symmetric):
These are the stepping strategies for solving a problem. For now, the plan is to
support Nesterov-Todd for symmetric problems and Skajaa-Ye (with Hypatia improvements)
for non-symmetric problems. However, there are newer alternatives, see [1,2] for example.

[1] https://arxiv.org/abs/2608.09206

[2] https://arxiv.org/abs/2502.16020

# Linear system solver (LSS):
This is a class supporting 4 functions:
- `set_point` - Update the internal state and cache some results which can be
                reused for multiple computations at the new point.
- `eval_residuals` - Evaluate the residuals of the Newton system for the given input.
- `solve_6_by_6` - Solve the 6 by 6 matrix given the solutions to the two 3 by 3 subproblems.
- `solve_3_by_3` - Solve the 3 by 3 matrix given an RHS.

I imagine I will need a default LSS, an LSS supporting zero linear constraints,
and I also have to support sparsity. This is also likely where I must handle the
alternate solution paths for the G = -Id and GtHG singular possibilities.

# Iterative refinement:
Iterative refinement is a numerical technique to improve the solutions to a
system of linear equations. It is applicable to the linear system solvers.
However, per [1], to properly implement iterative refinement, the residuals must
be calculated in higher precision arithmetic. This makes me unsure of being able
to support it. It also makes me wonder whether QICS's implementation of iterative
refinement actually works. It is possible it works though [2].

[1] https://blogs.mathworks.com/cleve/2015/02/16/iterative-refinement-for-solutions-to-linear-systems/

[2] https://nhigham.com/2023/03/13/what-is-iterative-refinement/

[3] https://arxiv.org/pdf/2309.07865v3 (Stable IR)

# Passes:
I also want to add a Pass abstract class. This class rewrites a problem
(so a `problem description -> problem description` map). It has two methods:
- `encode` - Apply a rewriting pass to the given problem.
- `decode` - Apply the reverse of `encode` to the given problem assuming this
             was the most recently applied pass.

Possibilities for passes include:
- Rescaling the problem matrices
- Rewriting the problem to avoid inverse Hessian-vector products
- Applying facial reduction algorithms for SDPs

I may need a PassManager class that keeps track of the applied passes.

# Solver options:
I have an idea for an Options struct that can be passed in order to have finer
control over the solution method.

# Logging:
Logging is an important feature. It is nice to have a banner with the solver
name, version, author, copyright. ~~Then a summary of the problem parameters,
passes applied, timing information for preprocessing. Then a table of the
solution progress. Finally a summary of the end result.~~ Different levels of
verbosity should be supported. ~~It would be nice to have colourful output.~~

# Current limitations:
- No rewriting passes.
- LSS does not yet account for G=-Id and GtHG singular.
- No iterative refinement (it was attempted but did not work well).
- Sparsity is not exploited anywhere.
- No solver options.

# Other notes:
- For cache locality: note that the default storage order in Eigen is column-major.
- Nesterov-Todd appears to work if I scale the step by 0.9. However QICS and CVXOPT
  claim 0.99 works, yet it does not work for me always. Why?
- Documentation is missing.

