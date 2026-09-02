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