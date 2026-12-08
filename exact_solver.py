from scipy.integrate import solve_ivp

# Annotation: Solve_ivp is a function that operates better than the FEM method on 1D, nevetheless, 
# on other ocasions the FEM method is better, for example in 2D and 3D problems.

# -(au')' = f 
from scipy.integrate import solve_ivp
from scipy.optimize import brentq

def solve_exact_ode(a, a_prime, f, u0=0.0, u1=0.0, x0=0.0, x1=1.0):
    """Resolves -(a*u')' = f with u(x0)=u0, u(x1)=u1 for shooting."""
    # a(x) can't be zero in the interval [x0, x1] for this method to work.
    # if it fails, try to increase the brentq bounds in the shoot function.
    def ode_system(x, y):
        u, v = y
        return [v, (-f(x) - a_prime(x)*v) / a(x)]

    def shoot(s):
        sol = solve_ivp(ode_system, [x0, x1], [u0, s],
                        rtol=1e-10, atol=1e-12)
        return sol.y[0, -1] - u1

    s = brentq(shoot, -100, 100, xtol=1e-12)
    sol = solve_ivp(ode_system, [x0, x1], [u0, s],rtol=1e-10, atol=1e-12, dense_output=True)
    return sol   