# 1D Euler equations: finite volume solvers

Python solvers for the one-dimensional Euler equations of an ideal gas, validated against exact solutions of Riemann (shock tube) problems.

## Equations

Conservation of mass, momentum and energy for w = (ρ, ρu, E), with pressure p = (γ - 1)(E - ½ρu²).

## Solvers

| Script | Scheme |
|---|---|
| `euler_first_order.py` | First-order finite volume scheme. Approximate-Jacobian (Roe-type) numerical flux with Harten's entropy fix. |
| `euler_osher_muscl.py` | Second-order finite volume scheme (MUSCL–Hancock: limited piecewise linear reconstruction and half-step predictor) with the Osher numerical flux with P-ordering. |

Both use a time step from the CFL condition with the maximum wave speed |u| + a, and transmissive (zero-gradient) boundary conditions.

## Input

Each test case is defined in an `.ini` file in `data/` with one value per line, in this order: domain length, diaphragm position, number of cells, γ, final time, left state (ρ, u, p), right state (ρ, u, p), CFL number and PSCALE (not used by the scripts). The exact Riemann solution is read from the matching `XE<case>.csv` file.

## Results

Test 0 (modified Sod shock tube: left state ρ = 1, u = 0, p = 1; right state ρ = 0.125, u = 0, p = 0.1; 100 cells, γ = 1.4, CFL = 0.9, t = 0.2). Mean absolute error against the exact solution at the cell centres:

| Variable | First order (Harten entropy fix) | Second order (MUSCL–Hancock, Osher) |
|---|---|---|
| Density | 1.3e-2 | 5.6e-3 |
| Velocity | 2.1e-2 | 9.5e-3 |
| Pressure | 1.2e-2 | 4.7e-3 |

The second-order scheme reduces the error by a factor of about 2.4 on the same mesh, with sharper rarefaction, contact and shock profiles.

![First-order scheme](docs/test0_first_order.png)
![Second-order scheme](docs/test0_osher_muscl.png)

## Usage

```
pip install numpy matplotlib
python euler_first_order.py
```

Set the test case number with the `example` variable at the top of each script.
