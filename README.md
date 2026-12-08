# 1D Finite Element Method Solver

A from-scratch implementation of the Finite Element Method (FEM) in one dimension with linear elements, validated against an exact solution, including a numerical study of the convergence order.

## Problem

The code solves the second-order boundary value problem

$$
-\left(a(x)\,u'(x)\right)' = f(x), \quad x \in (0, L), \qquad u(0) = u(L) = 0
$$

with homogeneous Dirichlet boundary conditions, where $a(x)$ is a given coefficient and $f(x)$ is the source term.

## Method

1. **Weak formulation**: multiply by a test function $v \in H_0^1(0,L)$ and integrate by parts:
   $\int_0^L a\,u'\,v'\,dx = \int_0^L f\,v\,dx$.
2. **Discretization**: uniform (or arbitrary) mesh with piecewise linear (P1) "hat" basis functions.
3. **Assembly**: global stiffness matrix $K$ and load vector $F$ built element by element.
4. **Boundary conditions**: homogeneous Dirichlet imposed by removing the boundary degrees of freedom.
5. **Solve**: linear system $K\,U = F$.

## Validation

The numerical solution is compared with the exact solution (computed with `exact_solver`) and the error is measured in the $L^2$ and $H^1$ norms for a sequence of refined meshes. The observed convergence orders are the expected ones for P1 elements:

| Norm | Expected order |
|------|----------------|
| $L^2$ | 2 |
| $H^1$ | 1 |

> Add here your convergence plot, e.g. `![Convergence](results/convergence.png)`, and the measured orders.

## Project structure

```
.
├── fem1d.py            # FEM solver (assembly + solve)
├── exact_solver.py     # Exact solution (shooting method)
├── convergence.py      # Convergence order study
├── results/            # Plots and tables
└── README.md
```

> Adjust the file names to match your repository.

## Usage

```bash
git clone https://github.com/<your-user>/<repo-name>.git
cd <repo-name>
pip install numpy scipy matplotlib
python convergence.py
```

## Requirements

- Python 3.9+
- NumPy
- SciPy
- Matplotlib

## Possible extensions

- Higher-order elements (P2)
- Other boundary conditions (Neumann, Robin)
- 2D problems on triangular meshes

## Author

Dario Rodrigez, Physics student at the University of Oviedo.
