"""
Electrical impedance compartment of the magnesium neural electrode model.

Calculates electrode impedance from two inputs supplied by other compartments:
    - remaining metallic magnesium mass fraction q (0-1), from material degradation
    - glial scar thickness (um), from the foreign body response (FBR) compartment

The model is purely algebraic (no ODEs). It works on single values or on NumPy
arrays covering a whole simulation (one value per time point).

Circuit (all in series):
    Z_total = Z_interface + R_scar + R_normal
    Z_interface = Re / (1 + j*2*pi*f*Re*Ce)     (ideal parallel RC)

All internal calculations use SI units (m, m^2, Ohm, F, S/m, Hz).
"""

import numpy as np

# ---------------------------------------------------------------------------
# Baseline model parameters (SI units). Edit here to change the model.
# Values are literature-informed and provisional; see the project spec.
# ---------------------------------------------------------------------------
PARAMS = {
    "initial_radius_m": 63.5e-6,          # 127 um diameter Mg microwire
    "exposed_length_m": 50e-6,            # exposed recording length
    "mg_density_kg_m3": 1738.0,           # documentation only; not used below
    "R_specific_ohm_m2": 0.128,           # area-specific charge transfer resistance (1280 Ohm*cm^2)
    "C_specific_F_m2": 0.25,              # area-specific double-layer capacitance (25 uF/cm^2)
    "sigma_normal_S_m": 0.38,             # normal brain tissue conductivity
    "sigma_scar_S_m": 0.028,              # glial scar conductivity
    "path_length_m": 200e-6,              # effective current-path length L
    "frequency_Hz": 1000.0,               # measurement frequency
}

UM_TO_M = 1e-6


def _validate(q, scar_m, params):
    """Raise ValueError for invalid inputs. Inputs are never silently modified."""
    for key in ("initial_radius_m", "exposed_length_m", "R_specific_ohm_m2",
                "C_specific_F_m2", "sigma_normal_S_m", "sigma_scar_S_m",
                "path_length_m", "frequency_Hz"):
        if not params[key] > 0:
            raise ValueError(f"Parameter '{key}' must be positive (got {params[key]}).")

    if np.any(np.isnan(q)) or np.any(np.isnan(scar_m)):
        raise ValueError("Inputs must not contain NaN.")
    if np.any((q < 0) | (q > 1)):
        raise ValueError("Remaining mass fraction must be between 0 and 1.")
    if np.any(scar_m < 0):
        raise ValueError("Glial scar thickness must not be negative.")
    if np.any(scar_m > params["path_length_m"]):
        raise ValueError(
            "Glial scar thickness must not exceed the effective current-path length "
            f"({params['path_length_m'] / UM_TO_M:g} um)."
        )


def _unwrap(x):
    """Return a NumPy scalar for 0-d arrays so scalar inputs give scalar outputs."""
    return x[()] if np.ndim(x) == 0 else x


def calculate_impedance(mass_fraction, scar_thickness_um, params=PARAMS):
    """
    Calculate electrode impedance from degradation and scarring inputs.

    Parameters
    ----------
    mass_fraction : float or array
        Fraction of metallic magnesium mass remaining (0-1).
    scar_thickness_um : float or array
        Glial scar thickness in micrometres. Must correspond to the same
        time points as mass_fraction (arrays are broadcast together).
    params : dict
        Model parameters (defaults to PARAMS).

    Returns
    -------
    dict with keys
        radius_m, area_m2, R_ct_ohm, C_dl_F, Z_interface_ohm (complex),
        R_scar_ohm, R_normal_ohm, Z_total_ohm (complex), Z_total_mag_ohm,
        functional (bool).
        When mass_fraction == 0 the electrode is nonfunctional: radius and area
        are 0, capacitance is 0, and all quantities that would need division by
        the area (resistances and impedances) are NaN.
    """
    q = np.asarray(mass_fraction, dtype=float)
    scar_m = np.asarray(scar_thickness_um, dtype=float) * UM_TO_M  # um -> m
    q, scar_m = np.broadcast_arrays(q, scar_m)
    _validate(q, scar_m, params)

    r0 = params["initial_radius_m"]
    length = params["exposed_length_m"]
    L = params["path_length_m"]
    f = params["frequency_Hz"]

    # --- Geometry: uniform radial corrosion, constant length ---------------
    radius = r0 * np.sqrt(q)                                   # r = r0 * sqrt(q)
    area = 2 * np.pi * radius * length + np.pi * radius**2     # side + one end face

    # Electrode is functional only while some metal remains.
    functional = q > 0
    # Replace zero area with NaN so divisions give NaN instead of dividing by zero.
    area_safe = np.where(functional, area, np.nan)

    # --- Electrode interface: ideal parallel RC ----------------------------
    R_ct = params["R_specific_ohm_m2"] / area_safe             # Re = R_specific / A
    C_dl = params["C_specific_F_m2"] * area                    # Ce = C_specific * A
    # NaN (nonfunctional) entries stay NaN; silence NumPy's warning for those only.
    with np.errstate(invalid="ignore"):
        Z_interface = R_ct / (1 + 1j * 2 * np.pi * f * R_ct * C_dl)

    # --- Surrounding tissue: two resistive layers in series ---------------
    R_scar = scar_m / (params["sigma_scar_S_m"] * area_safe)
    R_normal = (L - scar_m) / (params["sigma_normal_S_m"] * area_safe)

    # --- Total: keep complex until the final magnitude --------------------
    Z_total = Z_interface + R_scar + R_normal
    Z_total_mag = np.abs(Z_total)

    results = {
        "radius_m": radius,
        "area_m2": area,
        "R_ct_ohm": R_ct,
        "C_dl_F": C_dl,
        "Z_interface_ohm": Z_interface,
        "R_scar_ohm": R_scar,
        "R_normal_ohm": R_normal,
        "Z_total_ohm": Z_total,
        "Z_total_mag_ohm": Z_total_mag,
        "functional": functional,
    }
    return {key: _unwrap(value) for key, value in results.items()}
