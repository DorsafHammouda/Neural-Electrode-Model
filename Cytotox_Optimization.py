import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from scipy.integrate import solve_ivp
from scipy.optimize import curve_fit, least_squares

# PARAMETERS, DATA & INITIAL CONDITIONS (Outside functions)
t_start = 0.0
t_end = 28.0
num_points = 300
t_eval = np.linspace(t_start, t_end, num_points)

# External compartment input vectors (replace with solved vectors from MD & FBR)
c_mg_vec = 0.041 * np.exp(-((t_eval - 12.08) ** 2) / (2.0 * (4.0 ** 2)))
I_fbr_vec = 1.0 + 0.55 * (1.0 - np.exp(-t_eval / 8.0))

# Unoptimized / default constants from image
k_max_def = 0.05
K_def = 0.50
n_def = 2.0
k_fbr_def = 0.002
I_b = 1.0

# Initial state: V(0) = 1.0
V0 = 1.0

# ODE FUNCTION (State unpacked; computation & output inside)
def cytotoxicity_ode(t, state, k_max_val, K_val, n_val, k_fbr_val):
    """
    Computes dV/dt and cytotoxicity index T(t) [%] for given parameters.
    Unpacks state = [V].
    """
    (V,) = state

    V_safe = np.clip(V, 0.0, 1.0)
    c_t = max(0.0, float(np.interp(t, t_eval, c_mg_vec)))
    I_t = float(np.interp(t, t_eval, I_fbr_vec))

    mg_damage = k_max_val * (c_t ** n_val) / ((K_val ** n_val) + (c_t ** n_val))
    fbr_excess = max(0.0, I_t - I_b)
    fbr_damage = k_fbr_val * fbr_excess

    dV_dt = -(mg_damage + fbr_damage) * V_safe
    T_pct = 100.0 * (1.0 - V_safe)

    return [dV_dt], T_pct


def run_simulation(k_max_val, K_val, n_val, k_fbr_val):
    """Numerically solves cytotoxicity ODE using RK45 (ode45 equivalent)."""
    sol = solve_ivp(
        fun=lambda t, y: cytotoxicity_ode(t, y, k_max_val, K_val, n_val, k_fbr_val)[0],
        t_span=(t_start, t_end),
        y0=[V0],
        method="RK45",
        t_eval=t_eval,
        rtol=1e-6,
        atol=1e-9,
    )
    V_sol = sol.y[0]
    T_sol = np.array([
        cytotoxicity_ode(t, [v], k_max_val, K_val, n_val, k_fbr_val)[1]
        for t, v in zip(sol.t, V_sol)
    ])
    return V_sol, T_sol

# 3. FIT EXPERIMENTAL DATA (STANDARDIZED) & OPTIMIZE ODE CONSTANTS FOR OVERLAP
df_exp = pd.read_csv("magnesium_cytotoxicity (2).csv")
V_exp = np.clip(df_exp["mtt_reduction_percent"].to_numpy(dtype=float) / 100.0, 0.0, 1.0)
c_exp = df_exp["mg_concentration_mmol_L"].to_numpy(dtype=float)
t_exp = df_exp["time_days"].to_numpy(dtype=float)

def hill_exp_model(X, km, kh, nh):
    c, t = X
    c_pos = np.maximum(c, 0.0)
    return np.exp(-km * ((c_pos ** nh) / ((kh ** nh) + (c_pos ** nh))) * t)

popt_exp, _ = curve_fit(
    hill_exp_model,
    xdata=(c_exp, t_exp),
    ydata=V_exp,
    p0=[1.0, 10.0, 1.0],
    bounds=([0.0, 1e-4, 0.1], [100.0, 500.0, 10.0]),
    maxfev=20000,
)
k_max_std, K_std, n_std = popt_exp

# Standardized reference curve and default unoptimized curve
V_std, T_std = run_simulation(k_max_std, K_std, n_std, 0.0)
V_def, T_def = run_simulation(k_max_def, K_def, n_def, k_fbr_def)

# Optimize unknown constants [k_max_mg, K_mg, n_tox, k_fbr] to overlap T_std
def overlap_residuals(params):
    km, kh, nh, kf = params
    V_sim, T_sim = run_simulation(km, kh, nh, kf)
    return np.concatenate([T_sim - T_std, 100.0 * (V_sim - V_std)])

res_opt = least_squares(
    overlap_residuals,
    x0=[k_max_def, K_def, n_def, k_fbr_def],
    bounds=([0.0, 1e-4, 0.1, 0.0], [100.0, 500.0, 10.0, 1.0]),
    ftol=1e-10,
    xtol=1e-10,
    gtol=1e-10,
)
k_max_opt, K_opt, n_opt, k_fbr_opt = res_opt.x
V_opt, T_opt = run_simulation(k_max_opt, K_opt, n_opt, k_fbr_opt)

# Offset summaries
rmse_def = np.sqrt(np.mean((T_def - T_std) ** 2))
mae_def = np.mean(np.abs(T_def - T_std))
max_offset_def = np.max(np.abs(T_def - T_std))
rmse_opt = np.sqrt(np.mean((T_opt - T_std) ** 2))

df_compare = pd.DataFrame({
    "time_days": t_eval,
    "T_standardized_pct": T_std,
    "T_default_pct": T_def,
    "T_optimized_pct": T_opt,
    "offset_default_minus_std": T_def - T_std,
    "offset_opt_minus_std": T_opt - T_std,
})
print(df_compare.tail())
print(f"Default Offset -> RMSE: {rmse_def:.4f}%, MAE: {mae_def:.4f}%, MaxAbs: {max_offset_def:.4f}%")
print(f"Optimized Params -> k_max_mg={k_max_opt:.6f}, K_mg={K_opt:.6f}, n_tox={n_opt:.6f}, k_fbr={k_fbr_opt:.6f}")
print(f"Optimized Offset RMSE: {rmse_opt:.8f}%")

# 4. PLOTS (Standardized vs Unoptimized vs Optimized + Offset)
fig, axes = plt.subplots(1, 2, figsize=(13, 5))

axes[0].plot(t_eval, T_std, "k-", lw=2.5, label="Standardized (Data-Fitted)")
axes[0].plot(t_eval, T_def, "r--", lw=2.0, label=f"Unoptimized Default (RMSE={rmse_def:.4f}%)")
axes[0].plot(t_eval, T_opt, "g:", lw=2.5, label=f"Optimized Constants (RMSE={rmse_opt:.2e}%)")
axes[0].fill_between(t_eval, T_std, T_def, color="red", alpha=0.12, label="Offset Region")
axes[0].set_title("Cytotoxicity T(t): Standardized vs. Default vs. Optimized")
axes[0].set_xlabel("Time (days)")
axes[0].set_ylabel("Cytotoxicity (%)")
axes[0].grid(True, alpha=0.3)
axes[0].legend(fontsize=8.5)

axes[1].plot(t_eval, T_def - T_std, "r--", lw=2.0, label="Default Offset (T_def - T_std)")
axes[1].plot(t_eval, T_opt - T_std, "g-", lw=2.0, label="Optimized Offset (T_opt - T_std)")
axes[1].axhline(0.0, color="k", lw=1.0, ls=":")
axes[1].set_title("Offset Over Time Relative to Standardized Model")
axes[1].set_xlabel("Time (days)")
axes[1].set_ylabel("Cytotoxicity Offset (%)")
axes[1].grid(True, alpha=0.3)
axes[1].legend(fontsize=8.5)

plt.tight_layout()
plt.show()
