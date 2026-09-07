Both the symmetric and non-symmetric algorithms are based on the solution of a
sequence of linear problems obtained by choosing a method of linearizing about
a point along the central path and a strategy of picking a direction to move in
and by how much.

Therefore, it makes sense to keep the machinery of solving the linear system
(and subsystems) as its own independent thing.

Each stepping algorithm uses its own sets of methods and auxiliary structures
for every cone it supports, so we should keep a folder for each solver within
which we define all the cones supported and all the cone functions required.
We can do this using namespaces.

We cannot expose ProductCone to the end user because it exposes functions that
should only be used internally. We cannot put ProductCone inside ProblemDescription
because a priori we don't know if we will use the Sym or the NonSym version. We
should not put ProblemDescription in these namespaces because the problem description
should not have to care about symmetric or nonsymmetric.

We can do the following. Let ProblemDescription be a user-facing class that
provides basic checks for the matrices and stores the cone data. Later, inside
the solve function, we split this apart into specific classes for the matrices
and the cones. This means to me that I have to create new classes for cone
specifications.

Solution API has not been decided upon, sparse support is unknown (but I think
adding sparse support for the A matrix should be simple. G is not so simple).
Gfrag has not been figured out.

I also want to add a Layer abstract class. This class represents a preprocessing
step that takes a ProblemDescription as input and outputs another ProblemDescription.
It has two methods, encode() and decode(), which convert to and from the modified
problem. There can also be a LayerManager class that keeps track of multiple layers.
Possibilities for layers include:
- Rescaling problem variables
- Modifying problem to avoid inverse Hessian-vector products
- Facial reduction algorithms for SDPs

I need to add logging.

I am not using the alternate solution paths for the G = -Id and GtHG singular
possibilities.

There is no support for iterative refinement of Newton system residuals.

The vectorization goes like, (1,1)->(2,1)->...->(N,1)->(2,2)->...
This means the lower part of the matrix is always written to. All the vectorization
methods should write fully for the time being. vec_to_mat only writes to the lower
half of a matrix.

For cache locality: note that the default storage order in Eigen is column-major.

Setting up .clang-tidy would be nice.

Right now the project builds but the max_cut example does not give the right answer.

Maybe make a working space struct to avoid reallocations.
