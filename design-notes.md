Both the symmetric and non-symmetric algorithms are based on the solution of a
sequence of linear problems obtained by choosing a method of linearizing about
a point along the central path and a strategy of picking a direction to move in
and by how much.

Therefore, it makes sense to keep the machinery of solving the linear system
(and subsystems) as its own independent thing.

Sparse support is unknown (but I think adding sparse support for the A matrix
should be simple. G is not so simple).

I also want to add a Layer abstract class. This class represents a preprocessing
step that takes a ProblemDescription as input and outputs another ProblemDescription.
It has two methods, encode() and decode(), which convert to and from the modified
problem. There can also be a LayerManager class that keeps track of multiple layers.
Possibilities for layers include:
- Rescaling problem variables
- Modifying problem to avoid inverse Hessian-vector products
- Facial reduction algorithms for SDPs

<span style="color:red">**(CURRENT PRIORITY 1)**</span>
I need to add logging.

<span style="color:red">**(CURRENT PRIORITY 2)**</span>
I am not using the alternate solution paths for the G = -Id and GtHG singular
possibilities. I also need to support no linear constraints because Eigen errors
out on operations with an empty matrix. I imagine the solution to this is having
multiple KKTSolver classes (that name is because that is what it is called in
QICS and the 3x3 problem is called the KKT condition in the CVXOPT paper).

There is no support for iterative refinement of Newton system residuals.

For cache locality: note that the default storage order in Eigen is column-major.

Setting up .clang-tidy would be nice.

Maybe make a working space struct to avoid reallocations.

Right now all examples give the right answer but with scaling the steps to 0.9
instead of 0.99. Why?
