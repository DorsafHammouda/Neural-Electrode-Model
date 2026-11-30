import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from scipy.integrate import solve_ivp

# Parameters for the cytotoxicity ODE model

# Time domain [days] (0 to 28 days)
t_start = 0.0
t_end = 28.0
num_points = 300
t_eval = np.linspace(t_start, t_end, num_points)

# Placeholder input vectors from already-solved compartments (replace with real outputs)
c_mg_vec = 0.041 * np.exp(-((t_eval - 12.0) ** 2) / (2.0 * (4.0 ** 2)))
I_fbr_vec = 1.0 + 0.55 * (1.0 - np.exp(-t_eval / 8.0))

# Cytotoxicity ODE parameters (replace k_max_mg, K_mg, n_tox, k_fbr with fitted/tuned values)
k_max_mg = 0.138720     # Maximum Mg2+-induced cellular damage rate [day^-1]
K_mg = 3.382287         # Half-maximal Mg2+ damage concentration [mmol/L]
n_tox = 1.004713         # Hill sensitivity coefficient for Mg2+ [unitless]
k_fbr = 0.000023       # FBR inflammation coupling rate [day^-1]
I_b = 1.0           # Baseline normalized microglial response [unitless]

# Initial condition
V0 = 1.0

# Cytotoxicity ODE Function
def cytotoxicity_ode(t, state):
    """
    Cytotoxicity ODE computing dV/dt and cytotoxicity index T(t) [%].
    Unpacks state = [V].
    Interpolates placeholder external input vectors c_mg_vec and I_fbr_vec at time t.
    """
    (V,) = state

    V_safe = np.clip(V, 0.0, 1.0)
    c_t = max(0.0, float(np.interp(t, t_eval, c_mg_vec)))
    I_t = float(np.interp(t, t_eval, I_fbr_vec))

    mg_damage = k_max_mg * (c_t ** n_tox) / ((K_mg ** n_tox) + (c_t ** n_tox))
    fbr_excess = max(0.0, I_t - I_b)
    fbr_damage = k_fbr * fbr_excess

    dV_dt = -(mg_damage + fbr_damage) * V_safe
    T_pct = 100.0 * (1.0 - V_safe)

    return [dV_dt], T_pct

# Numerical Solver / Integrator
sol = solve_ivp(
    fun=lambda t, y: cytotoxicity_ode(t, y)[0],
    t_span=(t_start, t_end),
    y0=[V0],
    method="RK45",
    t_eval=t_eval,
    rtol=1e-6,
    atol=1e-9,
)

V_out = sol.y[0]
T_out = np.array([cytotoxicity_ode(t, [v])[1] for t, v in zip(sol.t, V_out)])

# Format Example Output Dataframe
df_tox = pd.DataFrame({
    "time_days": sol.t,
    "c_mg_mmol_L": c_mg_vec,
    "I_fbr_norm": I_fbr_vec,
    "viability_V": V_out,
    "cytotoxicity_pct_T": T_out,
})
print(df_tox.head())

# Plot Cytotoxicity over time !!
fig, ax = plt.subplots(figsize=(7.5, 4.5))
ax.plot(df_tox["time_days"], df_tox["cytotoxicity_pct_T"], color="crimson", lw=2, label="Cytotoxicity T(t)")
ax.axhline(2.5, color="black", linestyle="--", lw=1.2, label="2.5% Reference")
ax.set_xlabel("Time (days)")
ax.set_ylabel("Cytotoxicity (%)")
ax.set_ylim(0, max(2.75, df_tox["cytotoxicity_pct_T"].max() * 1.15))
ax.set_title("Cytotoxicity Over Time (0–28 Days)")
ax.grid(True, alpha=0.3)
ax.legend()
plt.tight_layout()
plt.show()
