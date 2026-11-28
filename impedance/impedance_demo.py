"""
Run the impedance compartment using the material degradation compartment output.

Inputs
------
- Remaining mass fraction: `material_integrity` column of the degradation
  compartment's results/material_degradation_outputs.csv (normalized 0-1).
  A copy is stored in impedance/inputs/ (refresh it if that model changes).
- Glial scar thickness: the FBR compartment is not available yet, so a
  SYNTHETIC linear scar ramp (testing only, not a biological prediction) is
  used on the same time points. Replace it once FBR outputs exist.

Run:  python impedance/impedance_demo.py
Figures are saved to impedance/figures/.
"""

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

from impedance_model import calculate_impedance

HERE = Path(__file__).parent
FIG_DIR = HERE / "figures"
DEGRADATION_CSV = HERE / "inputs" / "material_degradation_outputs.csv"


def load_degradation(path=DEGRADATION_CSV):
    """Return (time_days, remaining mass fraction) from the degradation compartment."""
    data = np.genfromtxt(path, delimiter=",", names=True)
    return data["time_days"], data["material_integrity"]


def synthetic_scar(time_days):
    """SYNTHETIC scar thickness (um): linear 0 -> 100 um over the simulation. Testing only."""
    return 100 * time_days / time_days[-1]


def plot_total_impedance(time_days, scenario_results):
    """Primary figure: total impedance magnitude vs time (log scale)."""
    fig, ax = plt.subplots(figsize=(7, 4.5))
    for name, res in scenario_results.items():
        ax.plot(time_days, res["Z_total_mag_ohm"] / 1e3, label=name)
    ax.set_yscale("log")
    ax.set_xlabel("Time (days)")
    ax.set_ylabel("|Z_total| at 1 kHz (kΩ)")
    ax.set_title("Total electrode impedance")
    ax.legend()
    ax.grid(alpha=0.3, which="both")
    fig.tight_layout()
    return fig


def plot_all_outputs(time_days, res, title):
    """Eight-panel figure of intermediate and final outputs for one scenario."""
    # (label, values, use log scale)
    panels = [
        ("Electrode radius (µm)", res["radius_m"] * 1e6, False),
        ("Exposed surface area (m²)", res["area_m2"], False),
        ("Charge transfer resistance (MΩ)", res["R_ct_ohm"] / 1e6, True),
        ("Double-layer capacitance (nF)", res["C_dl_F"] * 1e9, False),
        ("|Z_interface| (kΩ)", np.abs(res["Z_interface_ohm"]) / 1e3, True),
        ("Glial scar resistance (kΩ)", res["R_scar_ohm"] / 1e3, True),
        ("Normal tissue resistance (kΩ)", res["R_normal_ohm"] / 1e3, True),
        ("|Z_total| (kΩ)", res["Z_total_mag_ohm"] / 1e3, True),
    ]
    fig, axes = plt.subplots(4, 2, figsize=(10, 11), sharex=True)
    for ax, (label, values, log) in zip(axes.flat, panels):
        ax.plot(time_days, values)
        if log:
            ax.set_yscale("log")
        ax.set_ylabel(label)
        ax.grid(alpha=0.3, which="both")
    for ax in axes[-1]:
        ax.set_xlabel("Time (days)")
    fig.suptitle(title)
    fig.tight_layout()
    return fig


def main():
    time_days, mass_fraction = load_degradation()
    scar_um = synthetic_scar(time_days)

    results = {
        "Degradation model, no scar": calculate_impedance(mass_fraction, 0.0),
        "Degradation model + [placeholder] scar": calculate_impedance(mass_fraction, scar_um),
    }

    for name, res in results.items():
        print(name)
        for day in (0, 7, 14, 21, 28):
            i = np.argmin(np.abs(time_days - day))
            print(f"  day {day:2d}: q = {mass_fraction[i]:.3g}, "
                  f"|Z| = {res['Z_total_mag_ohm'][i] / 1e3:,.1f} kOhm")

    FIG_DIR.mkdir(exist_ok=True)
    plot_total_impedance(time_days, results).savefig(FIG_DIR / "total_impedance.png", dpi=150)
    plot_all_outputs(
        time_days, results["Degradation model + [placeholder] scar"],
        "Impedance outputs: degradation model + [placeholder] scar",
    ).savefig(FIG_DIR / "all_outputs.png", dpi=150)
    print(f"Figures saved to {FIG_DIR}")
    plt.show()


if __name__ == "__main__":
    main()
