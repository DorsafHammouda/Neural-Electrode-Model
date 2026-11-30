# BENG 330 Final Project
# Compartment 1: Material Degradation

# Model assumptions and limitations:
# Normalized sample mass is a proxy for metallic mass.
# Corrosion products are not explicitly modeled.
# Ion concentration parameters are assumed, not validated.
# Concentration represents excess magnesium above baseline.
# Feedback from other compartments is not included.

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from scipy.optimize import curve_fit
from scipy.integrate import solve_ivp
from pathlib import Path


# Organize project folders

BASE_DIR = Path(__file__).resolve().parent

DATA_DIR = BASE_DIR / "data"
FIGURES_DIR = BASE_DIR / "figures"
RESULTS_DIR = BASE_DIR / "results"

for folder in (DATA_DIR, FIGURES_DIR, RESULTS_DIR):
    folder.mkdir(exist_ok=True)

# Move original dataset into data folder
source = BASE_DIR / "Magnesium degredation.xlsx"
dataset = DATA_DIR / source.name

if not dataset.exists() and source.exists():
    source.rename(dataset)


# STEP 1: Import experimental magnesium degradation data

data = pd.read_excel(dataset)

# Display the dataset
print(data)
print(data.columns)

# Extract experimental data
t_data = data["time_days"].to_numpy()
mass_data = data["normalized_sample_mass"].to_numpy()

print(data[["time_days", "normalized_sample_mass"]])


# STEP 2: Fit first-order degradation model

def degradation_model(t, k_d):
    return np.exp(-k_d * t)


# Estimate degradation rate constant
params, covariance = curve_fit(
    degradation_model,
    t_data,
    mass_data,
    p0=[0.05],
    bounds=(0, np.inf)
)

k_d = params[0]

print(f"Degradation rate constant: {k_d:.5f} day^-1")

# Evaluate model fit
mass_predicted = degradation_model(t_data, k_d)

# Calculate R-squared
SS_res = np.sum((mass_data - mass_predicted)**2)
SS_tot = np.sum((mass_data - np.mean(mass_data))**2)

R_squared = 1 - SS_res / SS_tot

# Calculate RMSE
RMSE = np.sqrt(np.mean((mass_data - mass_predicted)**2))

print(f"R-squared: {R_squared:.4f}")
print(f"RMSE: {RMSE:.4f}")


# STEP 3: Fit alternative degradation model (Weibull)

def weibull_model(t, tau, n):
    return np.exp(-(t / tau)**n)


# Fit Weibull model to experimental data
params, covariance = curve_fit(
    weibull_model,
    t_data,
    mass_data,
    p0=[12, 2],
    bounds=([0.001, 0.001], [np.inf, np.inf])
)

tau, n = params

# Calculate predicted values
mass_pred_weibull = weibull_model(t_data, tau, n)

# Calculate goodness of fit
SS_res = np.sum((mass_data - mass_pred_weibull)**2)
SS_tot = np.sum((mass_data - np.mean(mass_data))**2)

r_squared_weibull = 1 - SS_res / SS_tot

rmse_weibull = np.sqrt(np.mean(
    (mass_data - mass_pred_weibull)**2
))

# Display results
print("\nWeibull Model Results")
print(f"Tau: {tau:.5f} days")
print(f"Shape parameter: {n:.5f}")
print(f"R-squared: {r_squared_weibull:.4f}")
print(f"RMSE: {rmse_weibull:.4f}")

# Simulate degradation over 28 days
t_sim = np.linspace(0, 28, 300)


# STEP 4: Compare both degradation models

# First-order model
mass_first_order = degradation_model(t_sim, k_d)

# Weibull model
mass_weibull = weibull_model(t_sim, tau, n)

# Create comparison graph
plt.figure(figsize=(10, 6))

plt.scatter(
    t_data, mass_data,
    color="blue",
    label="Experimental data"
)

plt.plot(
    t_sim, mass_first_order,
    color="red",
    linestyle="--",
    label=f"First-order model (R² = {R_squared:.4f})"
)

plt.plot(
    t_sim, mass_weibull,
    color="green",
    linewidth=2,
    label=f"Weibull model (R² = {r_squared_weibull:.4f})"
)

plt.xlabel("Time (days)")
plt.ylabel("Normalized Sample Mass")
plt.title("Comparison of Magnesium Degradation Models")
plt.xlim(0, 28)
plt.grid(True, alpha=0.3)
plt.legend()
plt.tight_layout()

# Save graph
plt.savefig(
    FIGURES_DIR / "01_model_comparison.png",
    dpi=300
)


# STEP 5: Material degradation differential equation

def degradation_ode(t, C):

    # Time-dependent degradation rate
    k_t = (n / tau) * (t / tau)**(n - 1)

    # Change in material integrity
    dCdt = -k_t * C

    return dCdt


# Initial condition
C0 = [1.0]

# Simulation period
t_span = (0, 28)
t_eval = np.linspace(0, 28, 300)

# Solve the differential equation
solution = solve_ivp(
    degradation_ode,
    t_span,
    C0,
    t_eval=t_eval,
    rtol=1e-8,
    atol=1e-10
)

# Check numerical solver
if not solution.success:
    raise RuntimeError(solution.message)

# Extract material integrity and degradation
C = solution.y[0]
D = 1 - C

# Plot material integrity and degradation
plt.figure(figsize=(9, 5))

plt.plot(
    solution.t, C,
    color="green",
    label="Material integrity C(t)"
)

plt.plot(
    solution.t, D,
    color="red",
    label="Material degradation D(t)"
)

plt.xlabel("Time (days)")
plt.ylabel("Normalized Fraction")
plt.title("Material Degradation ODE Simulation")
plt.xlim(0, 28)
plt.ylim(0, 1.05)
plt.grid(True, alpha=0.3)
plt.legend()
plt.tight_layout()

plt.savefig(
    FIGURES_DIR / "02_material_degradation.png",
    dpi=300
)


# STEP 6: Verification of numerical degradation solution

# Analytical Weibull solution
C_exact = weibull_model(solution.t, tau, n)

# Difference between numerical and analytical solutions
max_error = np.max(np.abs(C - C_exact))

print("\nModel Verification")

print("Solver successful:", solution.success)

print("Maximum numerical error:", max_error)

print("Initial material integrity:", C[0])

print("Final material integrity:", C[-1])

print("Final material degradation:", D[-1])

print(
    "Integrity and degradation sum to 1:",
    np.allclose(C + D, 1)
)

print(
    "Material integrity stays between 0 and 1:",
    np.all((C >= 0) & (C <= 1))
)


# STEP 7: Convert material integrity to magnesium mass

# Initial magnesium mass estimated using Zhang et al. (2020)
# Mg density = 1.738 mg/mm^3
# Wire diameter = 0.127 mm
# Immersed wire length = 3 mm

m0 = 0.0660  # Initial magnesium mass (mg)

# Remaining magnesium mass
m = m0 * C


# STEP 8: Magnesium ion concentration model

# Model parameters

MW_Mg = 24.305  # Magnesium molar mass (mg/mmol)

V_eff = 0.0009  # Fluid volume (L), Zhang et al. (2020)

k_clear = 7.2  # CSF clearance approximation (day^-1), Robson et al. (2004)

eta = 1.0  # Maximum dissolved ion release fraction, assumed

c0 = 0.0  # Initial excess concentration (mmol/L)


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


# Solve magnesium ion concentration ODE
ion_solution = solve_ivp(
    ion_ode,
    t_span,
    [c0],
    t_eval=solution.t,
    rtol=1e-8,
    atol=1e-10
)

# Check numerical solver
if not ion_solution.success:
    raise RuntimeError(ion_solution.message)

# Extract magnesium ion concentration
c = ion_solution.y[0]

# Plot magnesium ion concentration
plt.figure(figsize=(9, 5))

plt.plot(
    ion_solution.t, c,
    color="purple",
    label="Magnesium ion concentration"
)

plt.xlabel("Time (days)")
plt.ylabel("Excess Magnesium Concentration (mmol/L)")
plt.title("Magnesium Ion Concentration Over Time")
plt.xlim(0, 28)
plt.grid(True, alpha=0.3)
plt.legend()
plt.tight_layout()

plt.savefig(
    FIGURES_DIR / "03_magnesium_concentration.png",
    dpi=300
)

# Display results
print("\nMagnesium Ion Concentration Results")

print("Solver successful:", ion_solution.success)

print("Peak concentration:", np.max(c), "mmol/L")

print(
    "Day of peak concentration:",
    ion_solution.t[np.argmax(c)]
)

print("Final concentration:", c[-1], "mmol/L")


# STEP 9: Verification of magnesium ion concentration model

# Maximum theoretical concentration assuming no clearance
max_possible_c = eta * m0 / (MW_Mg * V_eff)

print("\nIon Concentration Verification")

print("Solver successful:", ion_solution.success)

print(
    "Initial concentration is zero:",
    np.isclose(c[0], 0)
)

print(
    "Concentration remains nonnegative:",
    np.all(c >= -1e-8)
)

print(
    "Maximum possible concentration:",
    max_possible_c, "mmol/L"
)

print(
    "Concentration stays within theoretical limit:",
    np.all(c <= max_possible_c + 1e-8)
)

print(
    "Concentration decreases after peak:",
    np.all(np.diff(c[np.argmax(c):]) <= 1e-8)
)


# STEP 10A: Material degradation sensitivity analysis

# Vary Weibull time scale by +/- 20%
tau_values = [
    tau * 0.8,
    tau,
    tau * 1.2
]

labels = [
    "Faster degradation (-20% tau)",
    "Baseline degradation",
    "Slower degradation (+20% tau)"
]

print("\nMaterial Degradation Sensitivity Analysis")

for tau_test, label in zip(tau_values, labels):

    C_test = weibull_model(t_sim, tau_test, n)

    print(f"\n{label}")

    print(f"Tau: {tau_test:.4f} days")

    print(f"Day 28 integrity: {C_test[-1]:.6f}")


# STEP 10B: Magnesium ion clearance sensitivity analysis

# Vary clearance rate by +/- 20%
clearance_values = [
    k_clear * 0.8,
    k_clear,
    k_clear * 1.2
]

clearance_labels = [
    "Slower clearance (-20%)",
    "Baseline clearance",
    "Faster clearance (+20%)"
]

clearance_colors = [
    "red",
    "purple",
    "blue"
]


# Ion concentration ODE with variable clearance rate

def ion_ode_sensitivity(t, c, k_clear_test):

    # Remaining magnesium mass
    mass = m0 * weibull_model(t, tau, n)

    # Time-dependent degradation rate
    degradation_rate = (n / tau) * (t / tau)**(n - 1)

    # Rate of magnesium mass loss
    dm_dt = -degradation_rate * mass

    # Magnesium ion release
    ion_release = eta * (-dm_dt) / (MW_Mg * V_eff)

    # Change in ion concentration
    dc_dt = ion_release - k_clear_test * c

    return dc_dt


# Plot clearance sensitivity analysis
plt.figure(figsize=(9, 5))

print("\nIon Clearance Sensitivity Analysis")

for k_test, label, color in zip(
    clearance_values,
    clearance_labels,
    clearance_colors
):

    test_solution = solve_ivp(
        ion_ode_sensitivity,
        t_span,
        [c0],
        args=(k_test,),
        t_eval=t_eval,
        rtol=1e-8,
        atol=1e-10
    )

    # Check numerical solver
    if not test_solution.success:
        raise RuntimeError(test_solution.message)

    c_test = test_solution.y[0]

    plt.plot(
        test_solution.t,
        c_test,
        color=color,
        label=label
    )

    peak_index = np.argmax(c_test)

    print(f"\n{label}")

    print(f"Clearance rate: {k_test:.4f} day^-1")

    print(f"Peak concentration: {np.max(c_test):.4f} mmol/L")

    print(f"Day of peak: {test_solution.t[peak_index]:.2f}")

    print(f"Day 28 concentration: {c_test[-1]:.6e} mmol/L")

    print("Solver successful:", test_solution.success)


plt.xlabel("Time (days)")
plt.ylabel("Excess Magnesium Concentration (mmol/L)")
plt.title("Sensitivity Analysis of Magnesium Ion Clearance")
plt.xlim(0, 28)
plt.grid(True, alpha=0.3)
plt.legend()
plt.tight_layout()

plt.savefig(
    FIGURES_DIR / "04_clearance_sensitivity.png",
    dpi=300
)


# STEP 11: Export material degradation model outputs

model_outputs = pd.DataFrame({
    "time_days": solution.t,
    "material_integrity": C,
    "material_degradation": D,
    "remaining_magnesium_mass_mg": m,
    "excess_magnesium_concentration_mmol_L": c
})

# Export CSV file
model_outputs.to_csv(
    RESULTS_DIR / "material_degradation_outputs.csv",
    index=False
)

print("\nModel outputs exported successfully!")
print(model_outputs.head())


# STEP 12: Leave-one-out cross-validation

# Each experimental observation is excluded from fitting once.
# The excluded observation is then predicted.
# This assesses internal predictive performance.
# It does not constitute independent experimental validation.

# Create arrays to store predictions
cv_first = np.empty(len(t_data))
cv_weibull = np.empty(len(t_data))

# Repeat for every experimental data point
for i in range(len(t_data)):

    # Exclude one observation
    train = np.arange(len(t_data)) != i

    # Fit first-order model using remaining observations
    p_first, _ = curve_fit(
        degradation_model,
        t_data[train],
        mass_data[train],
        p0=[0.05],
        bounds=(0, np.inf)
    )

    # Fit Weibull model using remaining observations
    p_weibull, _ = curve_fit(
        weibull_model,
        t_data[train],
        mass_data[train],
        p0=[12, 2],
        bounds=([0.001, 0.001], [np.inf, np.inf])
    )

    # Predict the excluded observation
    cv_first[i] = degradation_model(
        t_data[i], *p_first
    )

    cv_weibull[i] = weibull_model(
        t_data[i], *p_weibull
    )


# Calculate cross-validation performance

print("\nLeave-one-out cross-validation")

for name, pred in [
    ("First-order", cv_first),
    ("Weibull", cv_weibull)
]:

    ss = np.sum((mass_data - pred)**2)

    print(
        f"{name}: RMSE = {np.sqrt(ss / len(t_data)):.4f}, "
        f"pooled predictive R-squared = {1 - ss / SS_tot:.4f}"
    )


# Export cross-validation results

pd.DataFrame({
    "time_days": t_data,
    "observed_mass": mass_data,
    "first_order_LOOCV": cv_first,
    "weibull_LOOCV": cv_weibull
}).to_csv(
    RESULTS_DIR / "degradation_cross_validation.csv",
    index=False
)


# Display output locations

print("\nAll outputs saved successfully!")
print("Dataset:", DATA_DIR)
print("Figures:", FIGURES_DIR)
print("Results:", RESULTS_DIR)


# Display all four graphs
plt.show()