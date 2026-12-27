# Linearly unstable Kähler–Einstein flag manifolds with second Betti number one

We show that the invariant Kähler–Einstein metric on $SO(2k+3)/(U(k)\times SO(3))$ is linearly unstable for every $k\ge1$, with coindex at least $2k+3$. The same holds for the twistor space $G_2/U(2)$ of $G_2/SO(4)$, with coindex at least $7$. These flag manifolds have second Betti number one and, apart from $k=1$, are not symmetric, so this answers a question recorded by Schwahn and Semmelmann in the negative. The destabilising tensors are obtained, using the complex structure, from pull-backs of eigen-two-forms of small eigenvalue on a symmetric space over which the flag manifold fibres with totally geodesic fibres. A direct computation shows that the invariant Kähler–Einstein metric on $\mathrm{Sp}(k+p)/(\mathrm U(k)\times\mathrm{Sp}(p))$, $k\ge2$, is linearly unstable whenever an explicit polynomial in $k$ and $p$ is negative, which includes all cases with $p\le3$. The pull-back argument also applies to the twistor space of a positive quaternion-Kähler manifold of dimension at least $8$ whenever it carries a two-form commuting with the quaternionic structure and having Laplace eigenvalue below twice the Einstein constant of the twistor space.

Paper: [main.pdf](main.pdf), DOI [10.5281/zenodo.25688196](https://doi.org/10.5281/zenodo.25688196)

## Checks

- `check_identity.py` repeats the algebra of the symplectic family in exact rational arithmetic, and again with k and p as symbols.
- `check_stability.py` computes the Einstein operator on one isotypic component of symmetric tensors over several flag manifolds, without using pull-backs.
- `check_symplectic.py` builds the metric, the curvature and the test tensors on Sp(k+p)/(U(k)×Sp(p)) from matrices and compares the quotient with the closed formula. With any argument it uses random coefficients.

Each `.txt` file is the output of the script it is named after. The scripts need Python 3; the last two also need NumPy.
