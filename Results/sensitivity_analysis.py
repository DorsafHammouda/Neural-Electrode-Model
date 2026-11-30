"""Sensitivity analyses of kt, kg and constant cytotoxicity scenarios."""
import numpy as np
import matplotlib.pyplot as plt
from scipy.integrate import solve_ivp
from FBR_model import P_implant, kr, Ib, I0, G0, Gmax, kt, solve_fbr
from parameter_estimation import calculate_kg, reference_I, maturation_days
from pathlib import Path
OUTPUT = Path(__file__).resolve().parent / 'results'


def kt_sensitivity():
    alpha = [0, 0.5, 1, 2, 10]
    times = np.linspace(1, 28, 300)
    plt.figure(figsize=(9, 6))
    print('alpha\tkt\tI(28)')
    for a in alpha:
        k = a * kt
        # Preserve original single-state solver and default tolerances.
        sol = solve_ivp(lambda t, I: P_implant-kr*(I-Ib)+k*10,
                        (1, 28), [I0], t_eval=times)
        plt.plot(sol.t, sol.y[0], label=f'alpha = {a}, kt = {k:.5f}')
        print(f'{a}\t{k:.5f}\t{sol.y[0,-1]:.4f}')
    plt.axhline(Ib, color='gray', linestyle='--', label='Reference intensity')
    plt.xlabel('Days Post-Implantation')
    plt.ylabel('Normalized Microglial Response')
    plt.title('Sensitivity Analysis of Cytotoxicity Coupling Coefficient')
    plt.legend(); plt.grid(True); plt.tight_layout()
    plt.savefig(OUTPUT / 'kt_sensitivity.png', dpi=180)
    plt.show()


def kg_sensitivity():
    # Simulation time
    t_eval = np.linspace(1, 84, 1000)

    maturation_days = [42, 63, 84]

    plt.figure(figsize=(9, 6))

    for t_mature in maturation_days:

        kg, integral = calculate_kg(t_mature)

        # Glial scar formation ODE
        def scar_model(t, G):
            return kg * max(0, reference_I(t)-Ib) * (Gmax-G)

        # Solve ODE
        sol = solve_ivp(
            scar_model,
            (1, 84),
            [G0],
            t_eval=t_eval,
            rtol=1e-8,
            atol=1e-10
        )

        plt.plot(
            sol.t, sol.y[0],
            label=f'kg = {kg:.5f} ({t_mature} days)'
        )

        # Predicted thickness at day 28
        G28 = np.interp(28, sol.t, sol.y[0])

        print(f'kg = {kg:.5f}')
        print(f'Day 28 thickness: {G28:.2f} um')
        print()

    # Maximum and maturation thickness
    plt.axhline(y=100, color='black', linestyle='--',
                label='Maximum Scar Thickness')

    plt.axhline(y=95, color='gray', linestyle=':',
                label='95% Maturation')

    plt.xlabel('Days Post-Implantation')
    plt.ylabel('Glial Scar Thickness (µm)')
    plt.title('Sensitivity Analysis of Glial Scar Growth Coefficient')
    plt.legend()
    plt.grid(True)
    plt.tight_layout()
    plt.savefig(OUTPUT / 'kg_sensitivity.png', dpi=180)
    plt.show()


def cytotoxicity_scenarios():
    times = np.linspace(1, 84, 1000)
    results = {}
    for T in [0, 10, 25, 50]:
        sol = solve_fbr(T, times)
        results[T] = sol
        I28 = np.interp(28, sol.t, sol.y[0])
        G28 = np.interp(28, sol.t, sol.y[1])
        print(f'Cytotoxicity: {T}%\nDay 28 microglial response: {I28:.4f}\nDay 28 scar thickness: {G28:.2f} um')
        np.savetxt(OUTPUT / f'FBR_T{T}_percent.csv', np.column_stack((sol.t, *sol.y)),
                   delimiter=',', header='time_days,I_normalized,G_um', comments='')
    for idx, ylabel, title, filename in [
        (0, 'Normalized Microglial Response', 'Effect of Cytotoxicity on Microglial Reactivity', 'coupled_microglial_response.png'),
        (1, 'Glial Scar Thickness (µm)', 'Effect of Cytotoxicity on Glial Scar Formation', 'coupled_glial_scar.png')]:
        plt.figure(figsize=(8, 5))
        for T, sol in results.items():
            plt.plot(sol.t, sol.y[idx], label=f'T = {T}%')
        if idx == 1:
            plt.axhline(Gmax, color='black', linestyle='--', label='Maximum Scar Thickness')
        plt.xlabel('Days Post-Implantation'); plt.ylabel(ylabel); plt.title(title)
        plt.legend(); plt.grid(True); plt.tight_layout()
        plt.savefig(OUTPUT / filename, dpi=180); plt.show()


if __name__ == '__main__':
    OUTPUT.mkdir(exist_ok=True)
    kt_sensitivity()
    kg_sensitivity()
    cytotoxicity_scenarios()
