"""Verify the actual imported FBR model, not an independent copy of its ODEs."""
import numpy as np
import matplotlib.pyplot as plt
from scipy.integrate import quad
from FBR_model import P_implant, kr, Ib, I0, G0, Gmax, kg, solve_fbr
# Analytical solution for I(t), with T = 0
def I_analytical(t):
    return Ib + P_implant/kr + (
        I0 - Ib - P_implant/kr
    ) * np.exp(-kr*(t-1))


# Analytical solution for G(t)
def G_analytical(t):

    integral, error = quad(
        lambda s: max(0, I_analytical(s)-Ib),
        1, t
    )

    return Gmax - (Gmax-G0)*np.exp(-kg*integral)

def main():
    from pathlib import Path
    output = Path(__file__).resolve().parent / "results"
    output.mkdir(exist_ok=True)
    t_eval = np.linspace(1, 84, 1000)
    T_values = [0, 10, 25, 50]
    results = {T: solve_fbr(T, t_eval) for T in T_values}
    # Evaluate analytical solutions
    I_exact = I_analytical(t_eval)

    G_exact = np.array([
        G_analytical(t) for t in t_eval
    ])

    # Numerical solutions for T = 0
    I_num = results[0].y[0]
    G_num = results[0].y[1]

    # Calculate RMSE
    RMSE_I = np.sqrt(np.mean((I_num-I_exact)**2))
    RMSE_G = np.sqrt(np.mean((G_num-G_exact)**2))

    print(f'RMSE for I(t): {RMSE_I:.10e}')
    print(f'RMSE for G(t): {RMSE_G:.10e} um')

    # Plot comparison for I(t)
    plt.figure(figsize=(8, 5))

    plt.plot(t_eval, I_exact, label='Analytical')
    plt.plot(t_eval, I_num, '--', label='Numerical')

    plt.xlabel('Days Post-Implantation')
    plt.ylabel('Normalized Microglial Response')
    plt.title('Verification of Microglial Response Model')
    plt.legend()
    plt.grid(True)
    plt.tight_layout()
    plt.savefig(output / "I_verification.png", dpi=180)
    plt.show()

    # Plot comparison for G(t)
    plt.figure(figsize=(8, 5))

    plt.plot(t_eval, G_exact, label='Analytical')
    plt.plot(t_eval, G_num, '--', label='Numerical')

    plt.xlabel('Days Post-Implantation')
    plt.ylabel('Glial Scar Thickness (µm)')
    plt.title('Verification of Glial Scar Formation Model')
    plt.legend()
    plt.grid(True)
    plt.tight_layout()
    plt.savefig(output / "G_verification.png", dpi=180)
    plt.show()

    #### Numerical convergence test
    tolerances = [1e-4, 1e-6, 1e-8]

    for tol in tolerances:

        sol = solve_fbr(0, t_eval,
            rtol=tol,
            atol=tol/100
        )

        error_I = np.sqrt(
            np.mean((sol.y[0]-I_exact)**2)
        )

        error_G = np.sqrt(
            np.mean((sol.y[1]-G_exact)**2)
        )

        print(f'Tolerance: {tol:.0e}')
        print(f'RMSE I: {error_I:.8e}')
        print(f'RMSE G: {error_G:.8e} um')
        print()


    ## Boundary and limiting condition verification
    print('Boundary and Limiting Condition Tests')

    for T in T_values:

        I_test = results[T].y[0]
        G_test = results[T].y[1]

        print(f'\nCytotoxicity = {T}%')

        print('Initial I condition:',
              np.isclose(I_test[0], I0))

        print('Initial G condition:',
              np.isclose(G_test[0], G0))

        print('Non-negative scar thickness:',
              np.all(G_test >= -1e-8))

        print('Maximum scar thickness satisfied:',
              np.all(G_test <= Gmax + 1e-8))

        print('Monotonic scar growth:',
              np.all(np.diff(G_test) >= -1e-8))

    # Explicit pass/fail checks at the selected numerical tolerance.
    assert RMSE_I < 1e-6 and RMSE_G < 1e-4
    for sol in results.values():
        assert np.isclose(sol.y[0, 0], I0) and np.isclose(sol.y[1, 0], G0)
        assert np.all(sol.y[1] >= -1e-8) and np.all(sol.y[1] <= Gmax + 1e-8)
        assert np.all(np.diff(sol.y[1]) >= -1e-8)
    print('Verification assertions passed.')



if __name__ == "__main__":
    main()
