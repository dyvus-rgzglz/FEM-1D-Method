import numpy as np 
import matplotlib.pyplot as plt
from scipy.integrate import quad
from exact_solver import solve_exact_ode

'''In this program the FEM method with n linear elementes will be applied
 to a boundary value problem and compared with its exact solution'''

#The problem is a second-order linear differential eq, 
#with homogeneous Dirichlet BC: -(au')' = f , x∈(0,1)

#Function definitions
def a(x):
    return (x-0.5)**2 + 0.01                            # Material function

def a_prime(x):                                         
    return 2*(x-0.5)                                    # Derivative of the material function

def f(x):
    return 1                                            # Source term, f = 1

def u_ex(x):
    return 0.5*np.log(0.26/((x-0.5)**2 + 0.01))         # Exact solution u(x)

def du_ex(x):
    return (0.5 - x)/a(x)                               # Derivative u'(x)

'''
Exact solver for other source and material functions, using the shooting method and solve_ivp
def a_new(x):
...
    return 
def a_prime_new(x):
...
    return
def f_new(x):

    return 
sol = solve_exact_ode(a_new, a_prime_new, f_new)

def u_ex(x):
    return sol.sol(x)[0]

def du_ex(x):
    return sol.sol(x)[1]
'''
#Weak formulation:
#Find u ∈ V s.t. ∫(0,1)au'v' dx = ∫(0,1)v dx for all v∈V

#Aproximate solution using linear finite elements
#U = ∑_j c_j φ_j and substituting in the weak form we obtain the system of linear eq.:
#∑_j c_j ∫(0,1) a φ'_j φ'_i dx = ∫(0,1) φ_i 

'''Solves the boundary value problem using the finite element method with N elements'''
def solve_fem(N, a, f, u_ex, du_ex, alpha, beta):
#N: number of elements; a: material function; f: source term;
#u_ex: exact solution; du_ex: derivative of exact solution; alpha, beta: boundary conditions
    h=1/N                                                   #Element size, e.g. for N=4, h=0.25
    xe=np.linspace(0,1,N+1)                                 #Node positions (0,0.25,0.5,0.75,1)
    elements = np.array([[i, i+1] for i in range(N)])       #Conectivity array, the element i conects the node i with the i+1
                                                            # [0 1] Element 1
                                                            # [1 2] Element 2
                                                            # [N-1 N] Element N
                                                            #There are N elements, N+1 nodes

    StiffnessMatrix = np.zeros((N+1,N+1))                   #Global stiffness matrix A : Ac = b
    LoadVector = np.zeros(N+1)                              #Load vector b
    phi_ = np.array([[1, -1], [-1, 1]])                     #Local matrix for the basis function derivatives, φ'_i φ'_j

    for e in elements:
        i, j = e                                                        #For each element i, get the node indices i and j=i+1
        A_value, _ = quad(a, xe[i], xe[i+1])                            #Compute the integrals of a(x)/f(x) over 
        B_value, _ = quad(f, xe[i], xe[i+1])                            #the element [x_i, x_{i+1}]
        StiffnessMatrix[np.ix_([i,j], [i,j])] += A_value/h**2 * phi_    #Sum the local stiffness matrix to the global stiffness matrix
        LoadVector[i] += B_value / 2                                    #Load vector computation
        LoadVector[j] += B_value / 2
        
    #Initial conditions
    u_h = np.zeros(N+1)
    u_h[0], u_h[-1] = alpha, beta

    rhs = LoadVector[1:-1].copy()
    rhs[0]  -= StiffnessMatrix[1, 0] * alpha        # Node 1 and N-1 with Dirichlet BC, contribution 
    rhs[-1] -= StiffnessMatrix[N-1, N] * beta       # from the boundary condition at node 0 and N
    u_h[1:-1] = np.linalg.solve(StiffnessMatrix[1:-1, 1:-1], rhs)

    ## --- Error computation ---
    # Nodal error: e_i = u(x_i) - u_h(x_i),
    node_error = u_ex(xe) - u_h
    mean_nodal_error = np.mean(np.abs(node_error))

    # Energy norm, ||u-u_h||_E = sqrt(∫(0,1) a(u'-u_h')^2 dx)
    local_energy_err = []
    energy_norm_sq = 0
    for e in elements:
        i, j = e
        du_h = (u_h[j] - u_h[i])/h              # Derivative of the approximate 
        def integrand (x):                      # solution u_h over the element i

            return a(x) * (du_ex(x) - du_h)**2  # Norm integrand

        val, _ = quad(integrand, xe[i], xe[j])  # Calculation of the integral over the element i
        local_energy_err.append(np.sqrt(val)) # Save the local energy error for each element
        energy_norm_sq += val                   # Sum the local energy error to compute the global energy error

    energy_norm = np.sqrt(energy_norm_sq)

    return xe, u_h, mean_nodal_error, node_error, local_energy_err, energy_norm
    # Returns the node positions, approximate solution, mean error, nodal error, local energy error and global energy norm

'''Solution of the boundary value problem using the finite element method with N elements'''
N = 10 #Number of elements
xe, u_h ,mean_nodal_error, node_error, local_energy_err, energy_norm = solve_fem(N=N, a=a, f=f, u_ex=u_ex, du_ex=du_ex, alpha=0, beta=0)

xx = np.linspace(0,1,500)
# Comparison with the exact solution
plt.plot(xx, u_ex(xx), "-", color="royalblue", label="Exact")
plt.plot(xe, u_h, "o", color="crimson", markersize=4.5, label=f"FEM (N={N})")
plt.legend()
plt.xlabel("x")
plt.ylabel("u(x)")
plt.title("Comparison of the exact solution and the FEM approximation")

'''Estimation of order of convergence of the FEM method (q)'''
#We assume error to be e = C * h^q, where C is a constant and q is the order of convergence
#so e1/e2 = (h1/h2)^q => log(e1/e2) = q * log(h1/h2) => q = log(e1/e2)/log(h1/h2)

N_values = 4 * 2**np.arange(8)  # Number of elements to test
energy_errors = []
mean_errors = []
for i in N_values:
    xe, u_h, mean_nodal_error, node_error, local_energy_err, energy_norm = solve_fem(N=i, a=a, f=f, u_ex=u_ex, du_ex=du_ex, alpha=0, beta=0)
    energy_errors.append(energy_norm)
    mean_errors.append(mean_nodal_error)
    print(f"N={i}, energy_norm = {energy_norm:.3e}")
    print(f"N={i}, mean_nodal_error = {mean_nodal_error:.3e}")

# Estimate the order of convergence
h_values = [1/N for N in N_values]
q_energy = []
q_mean = []
for k in range(1, len(N_values)):
    q_energy.append(np.log(energy_errors[k]/energy_errors[k-1]) / np.log(h_values[k]/h_values[k-1]))
    q_mean.append(np.log(mean_errors[k]/mean_errors[k-1]) / np.log(h_values[k]/h_values[k-1]))

print("Estimated order of convergence (energy norm):", [round(float(q), 2) for q in q_energy])
print(f"Average order of convergence: {np.mean(q_energy):.4f}")
print(f"Average order of convergence (excluding first value): {np.mean(q_energy[1:]):.4f}")

print("\nEstimated order of convergence (mean error):", [round(float(q), 2) for q in q_mean])
print(f"Average order of convergence: {np.mean(q_mean):.4f}")
print(f"Average order of convergence (excluding first value): {np.mean(q_mean[1:]):.4f}")

plt.figure(figsize=(8, 4))
plt.loglog(h_values, energy_errors[0]*(h_values/h_values[0]), 'k--') # MIRAR
plt.loglog(h_values, energy_errors, marker='o', label='Energy Error')
plt.loglog(h_values, mean_errors, marker='o', label='Mean Error')
plt.xlabel('log(h = 1/N)')
plt.ylabel('log(Error)')
plt.tight_layout()
plt.legend()


'''Plot local errors'''
x__centers = (xe[:-1] + xe[1:]) / 2  # Element centers for plotting local errors
plt.figure(figsize=(8, 4))
plt.plot(xe, node_error, marker='o', label='Node Error')
plt.xlabel('x')
plt.ylabel('u(x) - u_h(x)')

plt.plot(x__centers, local_energy_err, marker='o', label='Local Energy Error')
plt.xlabel('x')
plt.ylabel('||u-u_h||_E')
plt.legend()
plt.show()


#tablas, norma L2, a posteriori

k_max = int(np.argmax(local_energy_err))    #Find the argument of the element with the maximum local energy error
x_max = 0.5 * (xe[k_max] + xe[k_max+1])     #Compute the center of the element 
print(f"max = {local_energy_err[k_max]:.4e} en x ≈ {x_max:.3f} (elemento {k_max})")

print(f'''The local energy error is largest near x = {x_max:.3f}, where the coefficient a(x) attains its
 minimum value. This is consistent with the a priori error estimate: the FEM approximation of 
u' is poorest where the solution has the highest curvature, which occurs where the stiffness is lowest''')