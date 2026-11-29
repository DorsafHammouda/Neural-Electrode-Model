"""Coupled FBR model. Time: days; T: percent; I: dimensionless; G: micrometers."""
import numpy as np
from scipy.integrate import solve_ivp

P_implant = 0.056
kr = 0.09589
kt = 0.00056
Ib = 1.0
kg = 0.10175
Gmax = 100.0
I0 = 0.929526
G0 = 0.0
t0 = 1.0


def FBR_model(t, y, T, kt_value=kt, kg_value=kg):
    """Return [dI/dt, dG/dt]; T is a scalar or callable T(t) in percent."""
    I, G = y
    toxicity = float(T(t) if callable(T) else T)
    if not np.isfinite(toxicity) or not 0 <= toxicity <= 100:
        raise ValueError("Cytotoxicity must be finite and between 0 and 100 percent.")
    dIdt = P_implant - kr*(I-Ib) + kt_value*toxicity
    dGdt = kg_value*max(0, I-Ib)*(Gmax-G)
    return [dIdt, dGdt]


def solve_fbr(T, t_eval=None, *, kt_value=kt, kg_value=kg,
              rtol=1e-8, atol=1e-10, max_step=np.inf):
    """Return SciPy solution; integration begins on day 1."""
    if t_eval is None:
        t_eval = np.linspace(1, 84, 1000)
    t_eval = np.asarray(t_eval, dtype=float)
    if (t_eval.ndim != 1 or len(t_eval) < 2 or not np.all(np.isfinite(t_eval))
            or t_eval[0] < t0 or not np.all(np.diff(t_eval) > 0)):
        raise ValueError("t_eval must be finite, strictly increasing and start at or after day 1.")
    if not np.all(np.isfinite([kt_value, kg_value])) or min(kt_value, kg_value) < 0:
        raise ValueError("Growth and coupling coefficients must be finite and nonnegative.")
    sol = solve_ivp(FBR_model, (t0, t_eval[-1]), [I0, G0],
                    args=(T, kt_value, kg_value), t_eval=t_eval,
                    rtol=rtol, atol=atol, max_step=max_step)
    if not sol.success:
        raise RuntimeError(sol.message)
    return sol


def simulate_fbr(T, t_eval=None, **kwargs):
    """Return three arrays: time (days), I (dimensionless), G (micrometers)."""
    sol = solve_fbr(T, t_eval, **kwargs)
    return sol.t, sol.y[0], sol.y[1]


def cytotoxicity_from_samples(days, values):
    """Linear interpolation of teammate data, without extrapolation."""
    days = np.asarray(days, dtype=float)
    values = np.asarray(values, dtype=float)
    if (days.ndim != 1 or values.shape != days.shape or len(days) < 2
            or not np.all(np.isfinite(days)) or not np.all(np.diff(days) > 0)
            or not np.all(np.isfinite(values)) or np.any((values < 0) | (values > 100))):
        raise ValueError("Provide increasing days and matching finite cytotoxicity percentages.")
    def T(t):
        if t < days[0] or t > days[-1]:
            raise ValueError("Cytotoxicity data must cover the entire integration interval.")
        return float(np.interp(t, days, values))
    return T
