"""Analytic transform checks; no OpenMM, GPU, or source-tree mutation."""
from pathlib import Path
import importlib.util
import numpy as np
import pytest


def module():
    path = Path(__file__).with_name("hippo_window_compare.py")
    assert path.is_file(), "reproducible window comparison is not implemented"
    spec = importlib.util.spec_from_file_location("window_compare", path)
    result = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(result)
    return result


def test_legendre_transform_preserves_compact_window_tail_and_zero_mode():
    m = module()
    omega = np.array([0.0, 0.3, 7.0, 50.0])
    actual = m.legendre_transform([1.0], omega)
    np.testing.assert_allclose(actual, 2*np.sinc(omega/np.pi), rtol=3e-14, atol=1e-15)
    assert abs(actual[-1]) > 0.001


def test_taper_product_and_fourier_match_independent_quadrature():
    m = module()
    coefficients = m.taper_legendre([1.0], 2)
    z, weights = np.polynomial.legendre.leggauss(200)
    omega = np.array([0.0, 1.3, 18.0, 75.0])
    expected = np.exp(-1j*omega[:,None]*z) @ (weights*(1-z*z)**2)
    np.testing.assert_allclose(m.legendre_transform(coefficients, omega), expected, atol=3e-14, rtol=1e-10)
    assert m.legendre_transform(coefficients, [0])[0].real == pytest.approx(16/15)
    assert np.polynomial.legendre.legval(1, coefficients) == pytest.approx(0, abs=1e-15)
    assert np.polynomial.legendre.legval(1, np.polynomial.legendre.legder(coefficients)) == pytest.approx(0, abs=1e-15)


def test_piecewise_transform_keeps_asymmetry_and_derivative_join_errors():
    m = module()
    # Stencil order starts at positive z: W=2 on [0,1], W=1 on [-1,0].
    fit = {"P": 2, "spread_poly_order": 1, "spread_coeffs": [2.0, 1.0]}
    omega = np.array([0.0, 0.4, 3.0, 40.0])
    expected = np.empty(4, dtype=complex)
    expected[0] = 3
    expected[1:] = (2*(1-np.exp(-1j*omega[1:])) + np.exp(1j*omega[1:])-1)/(1j*omega[1:])
    np.testing.assert_allclose(m.fitted_transform(fit, omega), expected, atol=3e-15)
    info = m.fitted_boundaries(fit)
    assert info["maximum_internal_jump_by_derivative"][0] == pytest.approx(1)
    assert info["endpoint_values"] == pytest.approx([1,2])


def test_alias_transfer_is_explicit_finite_alias_sum():
    m = module()
    omega = np.array([0.2, 1.2, 2.3])
    p, terms = 9, 4
    expected = sum((omega/(omega+np.pi*p*j))**2 for j in range(-terms,terms+1) if j)
    actual = m.alias_transfer(lambda x: m.legendre_transform([1], x), omega, p, terms)
    np.testing.assert_allclose(actual, expected, rtol=1e-12, atol=1e-15)
    with pytest.raises(ValueError):
        m.alias_transfer(lambda x: np.zeros_like(x, dtype=complex), omega, p, terms)


def test_frozen_source_profiles_and_moduli_are_reproduced():
    import json
    m = module()
    data = json.loads(Path(__file__).with_name("hippo_window_coefficients.json").read_text(encoding="utf-8"))
    checks = m.validate_data(data)
    assert checks["source_value_max_absolute_error"] < 2e-14
    assert checks["source_first_derivative_max_absolute_error"] < 2e-12
    assert checks["scipy_peak_normalized_profile_max_absolute_error"] < 5e-13
    assert checks["source_moduli_max_relative_error"] < 2e-8
    assert checks["source_moduli_checked_count"] == 2*(32+42+81)
    assert checks["quadrature_128_retained_band_max_absolute_error"] < 2e-13
    assert checks["quadrature_512_extended_band_max_absolute_error"] < 3e-12
    assert checks["fitted_piecewise_quadrature_max_absolute_error"] < 2e-12


def test_report_separates_ideal_fit_and_molecular_evidence(tmp_path):
    import json
    m = module()
    data_path = Path(__file__).with_name("hippo_window_coefficients.json")
    data = json.loads(data_path.read_text(encoding="utf-8"))
    report = m.build_report(data, eta_values=[1.0, 2.0], alias_terms=8, quadrature_order=32,
                            frequency_max=80, frequency_step=0.25)
    assert report["scope"]["molecular_force_error_measured"] is False
    assert report["scope"]["plain_HIPPO_MD_measured"] is False
    assert report["proxy_definition"]["eta"] == "pi/(h*K_c), K_c=c_s/r_c"
    assert len(report["alias_rows"]) == 5*2
    assert len(report["windows"]) == 5
    assert report["windows"]["archived_q2"]["ideal_zero_extension_smoothness"] == "C1; second derivative jumps"
    assert report["windows"]["archived_q2_fitted"]["asymptotic_power_claim"] is None
    for row in report["alias_rows"]:
        assert row["aliases_each_direction"] == 8
        assert np.isfinite(row["unweighted_rms"])
        assert row["split_weighted_rms"] >= 0
    m.write_report(report, data_path, tmp_path/"out")
    saved = json.loads((tmp_path/"out"/"summary.json").read_text(encoding="utf-8"))
    assert saved["molecular_grid_requirement"] is None
    assert saved["input_coefficient_sha256"]
    assert all((tmp_path/"out"/name).is_file() for name in ["spectrum.csv", "alias_proxy.csv", "windows.csv"])
    with pytest.raises(FileExistsError):
        m.write_report(report, data_path, tmp_path/"out")


def test_source_corruption_is_rejected_before_numerical_study():
    import json
    m = module()
    data = json.loads(Path(__file__).with_name("hippo_window_coefficients.json").read_text(encoding="utf-8"))
    data["profiles"]["split_cs"]["probe_values"][4] += 0.001
    with pytest.raises(ValueError, match="source.*validation"):
        m.build_report(data, eta_values=[1], alias_terms=2, quadrature_order=8, frequency_max=20)


def test_resolution_comparison_retains_absolute_change_without_claiming_force_accuracy():
    m = module()
    low = {"alias_rows": [{"window": "plain", "eta": 1.0, "unweighted_rms": 0.02,
                           "split_weighted_rms": 3e-6, "split_weighted_t_power_1_rms": 4e-6,
                           "split_weighted_t_power_3_rms": 5e-6}],
           "numerical_parameters": {"aliases_each_direction": 32, "quadrature_order": 128}}
    high = {"alias_rows": [{"window": "plain", "eta": 1.0, "unweighted_rms": 0.021,
                            "split_weighted_rms": 3.01e-6, "split_weighted_t_power_1_rms": 4.01e-6,
                            "split_weighted_t_power_3_rms": 5.01e-6}],
            "numerical_parameters": {"aliases_each_direction": 64, "quadrature_order": 256}}
    check = m.compare_resolution(low, high)
    assert check["molecular_force_accuracy_claim"] is False
    assert check["rows"][0]["unweighted_rms_absolute_change"] == pytest.approx(0.001)
    assert check["rows"][0]["split_weighted_rms_absolute_change"] == pytest.approx(1e-8)


def test_tail_integration_uses_anchored_resolution_and_matches_exact_sine_integral():
    from scipy.special import sici
    m = module()
    lower, upper = 9*np.pi/2, 2048.0
    primitive = lambda w: 4*sici(2*w)[0]+2*(np.cos(2*w)-1)/w
    expected = primitive(upper)-primitive(lower)
    actual = m.integrate_spectral_tail(lambda w: 2*np.sinc(w/np.pi), lower, upper)
    assert actual["fine_integral"] == pytest.approx(expected, rel=2e-8)
    assert actual["absolute_resolution_change"] == pytest.approx(abs(actual["fine_integral"]-actual["coarse_integral"]))
    assert actual["frequency_bounds"] == [lower, upper]
    assert actual["maximum_temporary_nodes"] <= 2049
    assert actual["segments"][0]["fine_step"] <= 1/64
    assert actual["segments"][1]["fine_step"] <= 1/16
    with pytest.raises(ValueError):
        m.integrate_spectral_tail(lambda w: np.full_like(w, np.nan), lower, upper)
