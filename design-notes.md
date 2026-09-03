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
