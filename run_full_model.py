"""
Run the full coupled neural electrode model (days 0-28).

Data flow
---------
  Material degradation -> remaining Mg fraction C(t), excess Mg2+ c(t) [mmol/L]
  Cytotoxicity        <- c(t) and microglial response I(t)  -> T(t) [%]
  FBR                 <- T(t)                               -> I(t), scar G(t) [um]
  Impedance           <- C(t) and G(t)                      -> |Z_total|(t) [Ohm]

Cytotoxicity and FBR depend on each other (T needs I, I needs T), so they are
solved by fixed-point iteration: run cytotoxicity, then FBR, and repeat until
the outputs stop changing.

Each compartment's own code is imported unchanged.

Run from the repository root:  python run_full_model.py
"""

import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from scipy.integrate import solve_ivp

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / "impedance"))

import FBR_model as fbr                                    # noqa: E402
import material_degradation_model as degradation           # noqa: E402
from impedance_demo import plot_all_outputs                # noqa: E402
from impedance_model import calculate_impedance            # noqa: E402

OUT_DIR = ROOT / "full_model_results"
T_EVAL = np.linspace(0, 28, 300)   # shared time grid (days)
MAX_ITERATIONS = 50
TOLERANCE = 1e-8
FIG_DPI = 300      # poster quality


def load_cytotoxicity_module():
    """Import Comp_Final_Proj.py. It runs its own placeholder demo on import, so hide that plot."""
    original_show = plt.show
    plt.show = lambda *args, **kwargs: None
    try:
        import Comp_Final_Proj as cyto
    finally:
        plt.show = original_show
        plt.close("all")
    return cyto


def run_cytotoxicity(cyto, t, c_mg, I):
    """Solve the cytotoxicity ODE with real inputs in place of its placeholder vectors."""
    cyto.t_eval, cyto.c_mg_vec, cyto.I_fbr_vec = t, c_mg, I
    sol = solve_ivp(
        lambda tt, y: cyto.cytotoxicity_ode(tt, y)[0],
        (t[0], t[-1]), [cyto.V0], method="RK45", t_eval=t, rtol=1e-6, atol=1e-9,
    )
    if not sol.success:
        raise RuntimeError(sol.message)
    V = sol.y[0]
    T = np.array([cyto.cytotoxicity_ode(tt, [v])[1] for tt, v in zip(t, V)])
    return V, T


def run_fbr(t, T):
    """Solve the FBR model. It starts on day 1, so before day 1 I = I0 and G = G0 (= 0)."""
    after = t > fbr.t0
    t_fbr = np.concatenate(([fbr.t0], t[after]))
    _, I_fbr, G_fbr = fbr.simulate_fbr(fbr.cytotoxicity_from_samples(t, T), t_fbr)
    I = np.full_like(t, fbr.I0)
    G = np.full_like(t, fbr.G0)
    I[after], G[after] = I_fbr[1:], G_fbr[1:]
    return I, G


def main():
    t = T_EVAL

    # 1. Material degradation (independent of the other compartments)
    t, C, D, m, c_mg = degradation.simulate_material_degradation(t)

    # 2. Cytotoxicity <-> FBR fixed-point iteration
    cyto = load_cytotoxicity_module()
    I = np.full_like(t, fbr.Ib)   # first guess: no microglial activation
    G = np.zeros_like(t)
    for iteration in range(1, MAX_ITERATIONS + 1):
        V, T = run_cytotoxicity(cyto, t, c_mg, I)
        I_new, G_new = run_fbr(t, T)
        change = max(np.max(np.abs(I_new - I)), np.max(np.abs(G_new - G)))
        I, G = I_new, G_new
        if change < TOLERANCE:
            break
    else:
        raise RuntimeError(f"Cytotoxicity-FBR coupling did not converge (last change {change:.2e}).")
    print(f"Cytotoxicity-FBR coupling converged in {iteration} iterations.")

    # 3. Impedance (with FBR scar, and without scar for comparison)
    Z = calculate_impedance(C, G)
    Z_no_scar = calculate_impedance(C, 0.0)

    # --- Report and save -------------------------------------------------
    print("\n day | Mg left | Mg2+ (mM) | cytotox (%) | microglia I | scar (um) | |Z| (kOhm)")
    for day in (0, 1, 7, 14, 21, 28):
        i = np.argmin(np.abs(t - day))
        print(f"{day:4d} | {C[i]:7.3g} | {c_mg[i]:9.4f} | {T[i]:11.4f} | "
              f"{I[i]:11.3f} | {G[i]:9.2f} | {Z['Z_total_mag_ohm'][i] / 1e3:,.1f}")

    OUT_DIR.mkdir(exist_ok=True)
    header = ("time_days,material_integrity,mg_concentration_mmol_L,cytotoxicity_pct,"
              "microglial_response,scar_thickness_um,radius_m,Z_total_mag_ohm")
    np.savetxt(OUT_DIR / "full_model_outputs.csv",
               np.column_stack([t, C, c_mg, T, I, G, Z["radius_m"], Z["Z_total_mag_ohm"]]),
               delimiter=",", header=header, comments="")

    panels = [
        ("Remaining Mg fraction", C, False),
        ("Excess Mg²⁺ (mmol/L)", c_mg, False),
        ("Cytotoxicity (%)", T, False),
        ("Microglial response I", I, False),
        ("Glial scar thickness (µm)", G, False),
        ("|Z_total| at 1 kHz (kΩ)", Z["Z_total_mag_ohm"] / 1e3, True),
    ]
    fig, axes = plt.subplots(3, 2, figsize=(10, 9), sharex=True)
    for ax, (label, values, log) in zip(axes.flat, panels):
        ax.plot(t, values)
        if log:
            ax.set_yscale("log")
        ax.set_ylabel(label)
        ax.grid(alpha=0.3, which="both")
    for ax in axes[-1]:
        ax.set_xlabel("Time (days)")
    fig.suptitle("Coupled magnesium neural electrode model")
    fig.tight_layout()
    fig.savefig(OUT_DIR / "full_model.png", dpi=FIG_DPI)

    # Impedance with vs without glial scar (same degradation)
    fig, ax = plt.subplots(figsize=(7, 4.5))
    ax.plot(t, Z_no_scar["Z_total_mag_ohm"] / 1e3, label="Degradation only (no scar)")
    ax.plot(t, Z["Z_total_mag_ohm"] / 1e3, label="Degradation + glial scar (FBR model)")
    ax.set_yscale("log")
    ax.set_xlabel("Time (days)")
    ax.set_ylabel("|Z_total| at 1 kHz (kΩ)")
    ax.set_title("Effect of glial scarring on electrode impedance")
    ax.legend()
    ax.grid(alpha=0.3, which="both")
    fig.tight_layout()
    fig.savefig(OUT_DIR / "impedance_scar_comparison.png", dpi=FIG_DPI)

    # Impedance-only figures (with FBR scar)
    fig, ax = plt.subplots(figsize=(7, 4.5))
    ax.plot(t, Z["Z_total_mag_ohm"] / 1e3)
    ax.set_yscale("log")
    ax.set_xlabel("Time (days)")
    ax.set_ylabel("|Z_total| at 1 kHz (kΩ)")
    ax.set_title("Total electrode impedance")
    ax.grid(alpha=0.3, which="both")
    fig.tight_layout()
    fig.savefig(OUT_DIR / "impedance_total.png", dpi=FIG_DPI)

    fig = plot_all_outputs(t, Z, "Impedance compartment outputs (full coupled model)")
    # Scar is 0 for the first ~2 days; show 6 decades below the peak instead of plunging to 0 on the log axis.
    scar_ax = fig.axes[5]
    scar_ax.set_ylim(bottom=np.nanmax(Z["R_scar_ohm"]) / 1e3 / 1e6)
    fig.savefig(OUT_DIR / "impedance_all_outputs.png", dpi=FIG_DPI)

    print("\n day | |Z| no scar (kOhm) | |Z| with scar (kOhm) | scar adds")
    for day in (0, 7, 14, 21, 28):
        i = np.argmin(np.abs(t - day))
        z0, z1 = Z_no_scar["Z_total_mag_ohm"][i], Z["Z_total_mag_ohm"][i]
        print(f"{day:4d} | {z0 / 1e3:18,.1f} | {z1 / 1e3:20,.1f} | {100 * (z1 / z0 - 1):5.0f}%")

    print(f"\nOutputs saved to {OUT_DIR}")
    plt.show()


if __name__ == "__main__":
    main()
