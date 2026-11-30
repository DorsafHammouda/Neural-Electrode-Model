"""Reference Iba-1 fit and literature-informed kt and kg estimation."""
import numpy as np
import matplotlib.pyplot as plt
from scipy.optimize import curve_fit
from scipy.integrate import quad
from FBR_model import P_implant, kr, Ib, I0, t0, Gmax, G0
from pathlib import Path

DATA = Path(__file__).resolve().parent / 'data'
G_mature = 0.95 * Gmax
maturation_days = [42, 63, 84]


def reference_I(t):
    return Ib + P_implant/kr + (I0-Ib-P_implant/kr)*np.exp(-kr*(t-t0))


def calculate_kg(t_mature):
    integral, _ = quad(lambda t: max(0, reference_I(t)-Ib), t0, t_mature)
    return -np.log((Gmax-G_mature)/(Gmax-G0))/integral, integral


def main():
    from pathlib import Path
    output = Path(__file__).resolve().parent / "results"
    output.mkdir(exist_ok=True)
    # Digitized Wellman Fig. 3C values (rounded as in original script).
    t_exp, I_exp = np.loadtxt(DATA / 'Iba1_experimental.csv', delimiter=',', skiprows=1).T
    # Experimental initial condition
    I1 = I_exp[0]

    # Reference normalized intensity
    Ib = 1

    # Analytical solution of the ODE
    def model(t, P_implant, kr):
        return Ib + P_implant / kr + \
            (I1 - Ib - P_implant / kr) * np.exp(-kr * (t - 1))

    # Initial parameter guesses
    p0 = [0.03, 0.03]

    # Nonlinear least-squares fitting
    p, covariance = curve_fit(
        model, t_exp, I_exp,
        p0=p0,
        bounds=([0, 1e-8], [np.inf, np.inf])
    )

    # Estimated coefficients
    P_implant = p[0]
    kr = p[1]

    print(f"P_implant = {P_implant:.5f} day^-1")
    print(f"kr = {kr:.5f} day^-1")

    # Continuous model prediction
    t = np.linspace(1, 28, 300)
    I = model(t, P_implant, kr)

    # Calculate RMSE
    I_pred = model(t_exp, P_implant, kr)
    RMSE = np.sqrt(np.mean((I_pred - I_exp)**2))

    print(f"RMSE = {RMSE:.5f}")

    # Plot experimental data and fitted model
    plt.figure(figsize=(8, 5))

    plt.scatter(t_exp, I_exp, color='black',
                label='Experimental Data')

    plt.plot(t, I, color='blue', linewidth=2,
             label='Fitted Model')

    plt.xlabel('Days Post-Insertion')
    plt.ylabel('Normalized Iba-1 Intensity')
    plt.title('Microglial Response Model')
    plt.legend()
    plt.grid(True)
    plt.tight_layout()
    plt.savefig(output / "Iba1_regression.png", dpi=180)
    plt.show()

    # Use the frozen, rounded reference parameters in the final model.
    from FBR_model import P_implant as P_reference
    print(f'Nominal kt = {P_reference/100:.5f} day^-1/%')
    for t_mature in maturation_days:
        kg_value, integral = calculate_kg(t_mature)
        print(f'Maturation: {t_mature} days; integral: {integral:.6f}; kg: {kg_value:.5f} day^-1')



if __name__ == "__main__":
    main()
