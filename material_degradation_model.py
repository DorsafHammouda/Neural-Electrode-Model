# Compartment 1: Material Degradation
import numpy as np
from scipy.integrate import solve_ivp

# Fitted Weibull parameters
tau = 13.29927
n = 3.36805

# Model parameters
m0 = 0.0660      # Initial magnesium mass (mg)
MW_Mg = 24.305   # Magnesium molar mass (mg/mmol)
V_eff = 0.0009   # Effective fluid volume (L)
k_clear = 7.2    # Clearance rate (day^-1)
eta = 1.0        # Assumed ion release fraction

# Initial conditions
C0 = [1.0]
c0 = 0.0


# Weibull degradation model
def weibull_model(t, tau, n):
    return np.exp(-(t / tau)**n)


# Material degradation ODE
def degradation_ode(t, C):

    # Time-dependent degradation rate
    k_t = (n / tau) * (t / tau)**(n - 1)

    # Change in material integrity
    dCdt = -k_t * C

    return dCdt


# Magnesium ion concentration ODE
def ion_ode(t, c):

    # Remaining magnesium mass
    mass = m0 * weibull_model(t, tau, n)

    # Time-dependent degradation rate
    degradation_rate = (n / tau) * (t / tau)**(n - 1)

    # Rate of magnesium mass loss
    dm_dt = -degradation_rate * mass

    # Magnesium ion release
    ion_release = eta * (-dm_dt) / (MW_Mg * V_eff)

    # Change in ion concentration
    dc_dt = ion_release - k_clear * c

    return dc_dt


# Solve both differential equations
def simulate_material_degradation(t_eval=None):

    if t_eval is None:
        t_eval = np.linspace(0, 28, 300)

    t_span = (0, t_eval[-1])

    # Solve material degradation ODE
    solution = solve_ivp(
        degradation_ode,
        t_span,
        C0,
        t_eval=t_eval,
        rtol=1e-8,
        atol=1e-10
    )

    if not solution.success:
        raise RuntimeError(solution.message)

    # Solve magnesium ion concentration ODE
    ion_solution = solve_ivp(
        ion_ode,
        t_span,
        [c0],
        t_eval=solution.t,
        rtol=1e-8,
        atol=1e-10
    )

    if not ion_solution.success:
        raise RuntimeError(ion_solution.message)

    # Extract model outputs
    C = solution.y[0]
    D = 1 - C
    m = m0 * C
    c = ion_solution.y[0]

    return solution.t, C, D, m, c


# Test model outputs
if __name__ == "__main__":

    t, C, D, m, c = simulate_material_degradation()

    print("Final material integrity:", C[-1])
    print("Final material degradation:", D[-1])
    print("Peak concentration:", np.max(c))
    print("Day of peak:", t[np.argmax(c)])
    print("Final concentration:", c[-1])
