"""
Tests for the impedance compartment using SYNTHETIC inputs (testing only).

Run either way:
    python impedance/test_impedance_model.py
    python -m pytest impedance
"""

import numpy as np

from impedance_model import PARAMS, calculate_impedance

t = np.linspace(0, 28, 29)
NO_DEG = np.ones_like(t)
NO_SCAR = np.zeros_like(t)
DEG = 1 - 0.5 * t / 28        # synthetic degradation ramp
SCAR = 100 * t / 28           # synthetic scar ramp (um)


def expect_error(q, scar, params=PARAMS):
    try:
        calculate_impedance(q, scar, params)
    except ValueError:
        return
    raise AssertionError(f"Expected ValueError for q={q}, scar={scar}")


def test_initial_area():
    res = calculate_impedance(1.0, 0.0)
    assert np.isclose(res["area_m2"], 3.26e-8, rtol=0.01)
    assert np.isclose(res["radius_m"], 63.5e-6)


def test_no_degradation_no_scar_is_constant():
    z = calculate_impedance(NO_DEG, NO_SCAR)["Z_total_mag_ohm"]
    assert np.allclose(z, z[0])


def test_degradation_only_increases():
    res = calculate_impedance(DEG, NO_SCAR)
    assert np.all(np.diff(res["area_m2"]) < 0)
    assert np.all(np.diff(res["Z_total_mag_ohm"]) > 0)


def test_scarring_only_increases():
    res = calculate_impedance(NO_DEG, SCAR)
    assert np.all(np.diff(res["Z_total_mag_ohm"]) > 0)
    assert np.allclose(res["area_m2"], res["area_m2"][0])


def test_combined_exceeds_each_effect():
    z_deg = calculate_impedance(DEG, NO_SCAR)["Z_total_mag_ohm"]
    z_scar = calculate_impedance(NO_DEG, SCAR)["Z_total_mag_ohm"]
    z_both = calculate_impedance(DEG, SCAR)["Z_total_mag_ohm"]
    assert np.all(z_both[1:] > z_deg[1:])
    assert np.all(z_both[1:] > z_scar[1:])


def test_complex_sum_not_magnitude_sum():
    res = calculate_impedance(1.0, 50.0)
    mag_sum = abs(res["Z_interface_ohm"]) + res["R_scar_ohm"] + res["R_normal_ohm"]
    assert np.isclose(res["Z_total_mag_ohm"], abs(res["Z_total_ohm"]))
    assert res["Z_total_mag_ohm"] < mag_sum


def test_complete_degradation_gives_nan():
    q = np.array([1.0, 0.5, 0.0])
    res = calculate_impedance(q, np.array([0.0, 50.0, 100.0]))
    assert list(res["functional"]) == [True, True, False]
    assert res["radius_m"][-1] == 0 and res["area_m2"][-1] == 0
    for key in ("R_ct_ohm", "Z_interface_ohm", "R_scar_ohm", "R_normal_ohm",
                "Z_total_ohm", "Z_total_mag_ohm"):
        assert np.isnan(res[key][-1]), key
        assert np.all(np.isfinite(res[key][:-1])), key


def test_scalar_matches_array():
    scalar = calculate_impedance(0.7, 40.0)["Z_total_mag_ohm"]
    array = calculate_impedance(np.array([0.7]), np.array([40.0]))["Z_total_mag_ohm"]
    assert np.ndim(scalar) == 0
    assert np.isclose(scalar, array[0])


def test_invalid_inputs_rejected():
    expect_error(1.2, 0.0)
    expect_error(-0.1, 0.0)
    expect_error(1.0, -1.0)
    expect_error(1.0, 201.0)            # exceeds 200 um path length
    expect_error(np.nan, 0.0)
    expect_error(1.0, 0.0, {**PARAMS, "sigma_scar_S_m": 0.0})
    expect_error(1.0, 0.0, {**PARAMS, "R_specific_ohm_m2": -1.0})


if __name__ == "__main__":
    tests = [f for name, f in sorted(globals().items()) if name.startswith("test_")]
    for test in tests:
        test()
        print(f"PASS  {test.__name__}")
    print(f"All {len(tests)} tests passed.")
