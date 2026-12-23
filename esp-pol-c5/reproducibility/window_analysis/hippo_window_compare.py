#!/usr/bin/env python3
"""CPU-only compact-window analysis. Requires NumPy/SciPy; never imports OpenMM.

Fourier convention: B(omega)=integral[-1,1] W(z) exp(-i omega z) dz.
Normal reproduction uses the compact adjacent coefficient JSON, not a source tree.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import os
from pathlib import Path
import subprocess
import tempfile

# Bound standalone CPU runs before loading numerical libraries.
for _thread_variable in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[_thread_variable] = "1"

import numpy as np
from numpy.polynomial import Legendre, Polynomial, legendre as leg
from scipy.special import spherical_jn


def _bessel_integrals(degrees, omega):
    omega = np.asarray(omega, dtype=float)
    if not np.all(np.isfinite(omega)):
        raise ValueError("frequencies must be finite")
    absolute = np.abs(omega).reshape(-1)
    degrees = np.asarray(degrees, dtype=int)
    j = spherical_jn(degrees[:, None], absolute[None, :])
    j *= np.where(omega.reshape(-1)[None, :] < 0, (-1.0)**degrees[:, None], 1.0)
    return 2*(-1j)**degrees[:, None]*j


def legendre_transform(coefficients, omega):
    """Exact Fourier integral of a finite Legendre series on [-1,1].

    This evaluates the genuine nonzero compact-window tails outside c_w.
    It does not impose the eigenprofile cutoff used by a plain modulus table.
    """
    coefficients = np.asarray(coefficients, dtype=float)
    omega = np.asarray(omega, dtype=float)
    if coefficients.ndim != 1 or not coefficients.size or not np.all(np.isfinite(coefficients)):
        raise ValueError("finite nonempty one-dimensional coefficients required")
    answer = coefficients @ _bessel_integrals(np.arange(len(coefficients)), omega)
    return answer.reshape(omega.shape)


def taper_legendre(coefficients, q):
    if q not in (0, 2):
        raise ValueError("this study compares only q=0 and q=2")
    return leg.legmul(coefficients, leg.poly2leg([1, 0, -2, 0, 1])) if q else np.asarray(coefficients, dtype=float)


def _fitted_polynomials(fit):
    p, order = int(fit["P"]), int(fit["spread_poly_order"])
    values = np.asarray(fit["spread_coeffs"], dtype=float)
    if p <= 0 or order <= 0 or values.shape != (p*order,) or not np.all(np.isfinite(values)):
        raise ValueError("malformed fitted stencil")
    return [Polynomial(row[::-1]) for row in values.reshape(p, order)]


def fitted_transform(fit, omega):
    """Exact integral of the source's piecewise FLOAT-coefficient polynomial.

    Arithmetic here is double: this is the represented coefficient function,
    not an emulation of all GPU Horner rounding or coordinate quantization.
    Tiny odd components and join jumps are retained rather than symmetrized.
    """
    omega = np.asarray(omega, dtype=float)
    result = np.zeros(omega.shape, dtype=complex)
    p = int(fit["P"])
    for ip, poly in enumerate(_fitted_polynomials(fit)):
        # f=(x+1)/2, z=1-(1+2ip)/P+x/P, x in [-1,1].
        local = poly(Polynomial([0.5, 0.5])).convert(kind=Legendre).coef
        center = 1-(1+2*ip)/p
        result += np.exp(-1j*omega*center)*legendre_transform(local, omega/p)/p
    return result


def fitted_values(fit, z):
    z = np.asarray(z, dtype=float)
    p = int(fit["P"])
    ip = np.clip(np.floor((1-z)*p/2).astype(int), 0, p-1)
    f = z*p/2-p/2+1+ip
    output = np.zeros_like(z)
    for i, poly in enumerate(_fitted_polynomials(fit)):
        mask = ip == i
        output[mask] = poly(f[mask])
    return np.where(np.abs(z) <= 1, output, 0)


def fitted_boundaries(fit):
    polynomials = _fitted_polynomials(fit)
    p = int(fit["P"])
    jumps, endpoints = [], []
    for derivative in range(4):
        polys = [poly.deriv(derivative)*(p/2)**derivative for poly in polynomials]
        jumps.append(max((abs(polys[i](0)-polys[i+1](1)) for i in range(p-1)), default=0))
        endpoints.append([float(polys[-1](0)), float(polys[0](1))])
    return {"endpoint_values": endpoints[0], "endpoint_derivatives_0_to_3": endpoints,
            "maximum_internal_jump_by_derivative": [float(x) for x in jumps]}


def alias_transfer(transform, omega, p, aliases):
    """Sum of |B(omega+pi*P*m)/B(omega)|^2 over +/-1..aliases.

    This is a finite one-dimensional random-phase alias-energy proxy. It is
    neither a coherent worst-case bound nor a molecular force error estimate.
    """
    if p <= 0 or aliases <= 0:
        raise ValueError("positive stencil and alias truncation required")
    omega = np.asarray(omega, dtype=float)
    denominator = np.abs(transform(omega))**2
    if np.any(~np.isfinite(denominator)) or np.any(denominator <= np.finfo(float).tiny):
        raise ValueError("invalid or zero retained Fourier amplitude")
    total = np.zeros(omega.shape)
    # Keep bounded work arrays even when omega is a dense quadrature grid.
    for alias in range(1, aliases+1):
        total += np.abs(transform(omega+np.pi*p*alias))**2
        total += np.abs(transform(omega-np.pi*p*alias))**2
    if not np.all(np.isfinite(total)):
        raise ValueError("nonfinite alias spectrum")
    return total/denominator


def study_windows(data):
    cw = data["profiles"]["archived_cw"]
    cs = data["profiles"]["split_cs"]
    definitions = [
        ("plain_same_cw", "Plain PSWF, same archived c_w", cw, 0),
        ("archived_q2", "Archived HIPPO tapered PSWF", cw, 2),
        ("plain_candidate", "Plain HIPPO candidate, c_w=c_s", cs, 0),
    ]
    result = []
    for key, label, profile, q in definitions:
        coefficients = taper_legendre(profile["legendre_coefficients"], q)
        result.append({"id": key, "label": label, "q": q, "c_w": profile["c"],
                       "representation": "source_Legendre_ideal_window", "coefficients": coefficients,
                       "transform": lambda omega, c=coefficients: legendre_transform(c, omega)})
    for key, fit in data["fitted_windows"].items():
        result.append({"id": key+"_fitted", "label": key+" source float coefficients",
                       "q": fit["q"], "c_w": fit["c_w"], "fit": fit,
                       "representation": "piecewise_source_float_coefficients_evaluated_in_double",
                       "transform": lambda omega, fit=fit: fitted_transform(fit, omega)})
    return result


def _quadrature_transform(coefficients, omega, order):
    z, weights = leg.leggauss(order)
    values = leg.legval(z, coefficients)
    return np.exp(-1j*np.asarray(omega)[:, None]*z) @ (weights*values)


def validate_data(data):
    """Independent source-evaluator, SciPy and GL checks on retained coefficients."""
    from scipy.special import pro_ang1
    checks = {"source_value_max_absolute_error": 0.0,
              "source_first_derivative_max_absolute_error": 0.0,
              "scipy_peak_normalized_profile_max_absolute_error": 0.0,
              "quadrature_128_retained_band_max_absolute_error": 0.0,
              "quadrature_512_extended_band_max_absolute_error": 0.0,
              "source_moduli_max_relative_error": 0.0, "source_moduli_checked_count": 0,
              "fitted_piecewise_quadrature_max_absolute_error": 0.0}
    for profile in data["profiles"].values():
        coefficients = profile["legendre_coefficients"]
        z = np.asarray(profile["probe_z"])
        checks["source_value_max_absolute_error"] = max(checks["source_value_max_absolute_error"],
            float(np.max(np.abs(leg.legval(z, coefficients)-profile["probe_values"]))))
        checks["source_first_derivative_max_absolute_error"] = max(checks["source_first_derivative_max_absolute_error"],
            float(np.max(np.abs(leg.legval(z, leg.legder(coefficients))-profile["probe_first_derivatives"]))))
        scipy_z = np.linspace(-0.999, 0.999, 101)
        scipy_values = pro_ang1(0, 0, profile["c"], scipy_z)[0]/pro_ang1(0, 0, profile["c"], 0)[0]
        own = leg.legval(scipy_z, coefficients)/leg.legval(0, coefficients)
        checks["scipy_peak_normalized_profile_max_absolute_error"] = max(checks["scipy_peak_normalized_profile_max_absolute_error"],
            float(np.max(np.abs(scipy_values-own))))
    for window in study_windows(data)[:3]:
        c = window["coefficients"]
        for order, frequencies, key in [
            (128, np.linspace(0, np.pi*9/2, 33), "quadrature_128_retained_band_max_absolute_error"),
            (512, np.array([0, 13, 24, 80, 128, 256, 512]), "quadrature_512_extended_band_max_absolute_error"),
        ]:
            error = np.max(np.abs(window["transform"](frequencies)-_quadrature_transform(c, frequencies, order)))
            checks[key] = max(checks[key], float(error))
    for fit in data["fitted_windows"].values():
        # Independent direct monomial integration on each source stencil cell.
        x, weights = leg.leggauss(256)
        fractional = (x+1)/2
        frequencies = np.array([0, 14, 32, 128, 512, 2048])
        rows = np.asarray(fit["spread_coeffs"]).reshape(fit["P"], fit["spread_poly_order"])
        direct = np.zeros(len(frequencies), dtype=complex)
        for ip, coefficients in enumerate(rows):
            z = 2*(fractional+fit["P"]/2-1-ip)/fit["P"]
            direct += np.exp(-1j*frequencies[:, None]*z) @ (weights*np.polyval(coefficients, fractional))/fit["P"]
        checks["fitted_piecewise_quadrature_max_absolute_error"] = max(checks["fitted_piecewise_quadrature_max_absolute_error"],
            float(np.max(np.abs(direct-fitted_transform(fit, frequencies)))))
        key = "archived_q2" if fit["q"] else "plain_candidate"
        window = next(w for w in study_windows(data) if w["id"] == key)
        for table in fit["source_moduli"]:
            n = table["n"]
            k = np.arange(n, dtype=int)
            k[k > (n-1)//2] -= n
            omega = np.pi*fit["P"]*k/n
            b = 0.5*fit["P"]*window["transform"](omega).real
            threshold = max(1e-30, b[0]**2*1e-20)
            inv = np.where(b*b > threshold, 1/(b*b), 0)
            source = np.asarray(table["inverse_moduli_double"])
            checks["source_moduli_max_relative_error"] = max(checks["source_moduli_max_relative_error"],
                float(np.max(np.abs(inv-source)/np.maximum(np.abs(source), 1e-300))))
            checks["source_moduli_checked_count"] += n
    return checks


def _energy(window):
    if "coefficients" in window:
        c = np.asarray(window["coefficients"])
        return float(np.sum(2*c*c/(2*np.arange(len(c))+1)))
    total = 0.0
    for poly in _fitted_polynomials(window["fit"]):
        c = poly(Polynomial([0.5, 0.5])).convert(kind=Legendre).coef
        total += np.sum(2*c*c/(2*np.arange(len(c))+1))/int(window["fit"]["P"])
    return float(total)



def integrate_spectral_tail(transform, lower, upper):
    """Nyquist-anchored finite-tail integral, independent of the plotting grid.

    Near the lower limit use fine spacing <=1/64; after omega=64 use <=1/16.
    Each segment has uniform spacing and an even number of intervals. Both
    endpoints are exact. A doubled-spacing control records discretization
    change, not a certified error bound. Temporary arrays have <=2049 nodes.
    """
    from scipy.integrate import simpson
    lower, upper = float(lower), float(upper)
    if not np.isfinite(lower+upper) or lower < 0 or upper <= lower:
        raise ValueError("finite ordered nonnegative frequency bounds required")
    bounds = [lower] + ([64.0] if lower < 64 < upper else []) + [upper]
    fine_total, coarse_total, max_nodes = 0.0, 0.0, 0
    segments = []
    for left, right in zip(bounds[:-1], bounds[1:]):
        coarse_target_step = 1/32 if left < 64 else 1/8
        coarse_intervals = 2*int(math.ceil((right-left)/(2*coarse_target_step)))
        integrals = []
        for intervals in [coarse_intervals, 2*coarse_intervals]:
            step = (right-left)/intervals
            total = 0.0
            for start in range(0, intervals, 2048):
                stop = min(start+2048, intervals)
                points = left+np.arange(start, stop+1)*step
                values = np.abs(transform(points))**2
                if not np.all(np.isfinite(values)):
                    raise ValueError("nonfinite spectral tail integrand")
                total += float(simpson(values, dx=step))
                max_nodes = max(max_nodes, len(points))
            integrals.append(total)
        coarse, fine = integrals
        coarse_total += coarse
        fine_total += fine
        segments.append({"bounds": [left, right], "coarse_intervals": coarse_intervals,
                         "fine_intervals": 2*coarse_intervals,
                         "coarse_step": (right-left)/coarse_intervals,
                         "fine_step": (right-left)/(2*coarse_intervals),
                         "coarse_integral": coarse, "fine_integral": fine,
                         "absolute_resolution_change": abs(fine-coarse)})
    change = abs(fine_total-coarse_total)
    return {"method": "segmented uniform composite Simpson; Nyquist-anchored endpoints",
            "frequency_bounds": [lower, upper], "fine_integral": fine_total,
            "coarse_integral": coarse_total, "absolute_resolution_change": change,
            "relative_resolution_change": change/fine_total if fine_total else 0.0,
            "segments": segments, "maximum_temporary_nodes": max_nodes,
            "resolution_change_is_certified_error_bound": False,
            "frequencies_above_upper_bound_included": False}


def build_report(data, eta_values=None, alias_terms=64, quadrature_order=128,
                 frequency_max=2048, frequency_step=0.25):
    """Bounded spectral and one-dimensional alias-proxy calculation.

    eta is mesh Nyquist / retained physical wave number. Window support is
    P grid points, so its physical width shrinks as h shrinks. Therefore a
    fixed-P window's *own* leakage past mesh Nyquist does not change with eta;
    the retained physical band's distance from aliases does change.
    """
    from scipy.integrate import simpson
    validation = validate_data(data)
    validation_limits = {
        "source_value_max_absolute_error": 2e-14,
        "source_first_derivative_max_absolute_error": 2e-12,
        "scipy_peak_normalized_profile_max_absolute_error": 5e-13,
        "quadrature_128_retained_band_max_absolute_error": 2e-13,
        "quadrature_512_extended_band_max_absolute_error": 3e-12,
        "source_moduli_max_relative_error": 2e-8,
        "fitted_piecewise_quadrature_max_absolute_error": 2e-12,
    }
    if any(not np.isfinite(validation[k]) or validation[k] >= bound for k, bound in validation_limits.items()):
        raise ValueError("source/numerical validation failed: "+json.dumps(validation))
    if eta_values is None:
        eta_values = [1, 1.03125, 1.0625, 1.125, 1.25, 1.5, 1.75, 2, 2.5, 3, 4]
    eta_values = np.asarray(eta_values, dtype=float)
    if (eta_values.ndim != 1 or not eta_values.size or not np.all(np.isfinite(eta_values))
            or np.any(eta_values < 1) or np.any(np.diff(eta_values) <= 0)):
        raise ValueError("strictly increasing finite eta >= 1 required")
    if alias_terms < 2 or quadrature_order < 8 or frequency_step <= 0 or frequency_max <= np.pi*9/2:
        raise ValueError("invalid bounded numerical resolution")
    p, cs = int(data["P"]), float(data["profiles"]["split_cs"]["c"])
    omega_nyquist = np.pi*p/2
    omega = np.arange(0, frequency_max+frequency_step/2, frequency_step)
    omega = np.unique(np.r_[omega, omega_nyquist])
    z = np.linspace(-1, 1, 1001)
    nodes, weights = leg.leggauss(quadrature_order)
    t, weights = (nodes+1)/2, weights/2
    split_coefficients = data["profiles"]["split_cs"]["legendre_coefficients"]
    split = leg.legval(t, split_coefficients)/leg.legval(0, split_coefficients)
    retained_omega = np.pi*p*t[None, :]/(2*eta_values[:, None])
    spectrum_rows = [{"omega_rad": float(w)} for w in omega]
    window_rows = [{"z": float(point)} for point in z]
    alias_rows, windows, convergence = [], {}, []
    for window in study_windows(data):
        key, transform = window["id"], window["transform"]
        b0 = complex(transform(np.array([0.0]))[0])
        spectrum = np.abs(transform(omega)/b0)
        for row, value in zip(spectrum_rows, spectrum):
            row[key] = float(value)
        values = leg.legval(z, window["coefficients"]) if "coefficients" in window else fitted_values(window["fit"], z)
        midpoint = leg.legval(0, window["coefficients"]) if "coefficients" in window else fitted_values(window["fit"], np.array([0.0]))[0]
        for row, value in zip(window_rows, values/midpoint):
            row[key] = float(value)
        energy = _energy(window)
        spectral_energy = float(simpson(np.abs(transform(omega))**2, x=omega)/np.pi)
        tail_quadrature = integrate_spectral_tail(transform, omega_nyquist, frequency_max)
        leakage = tail_quadrature["fine_integral"]/np.pi/energy
        tail_quadrature["fine_fraction_of_real_space_energy"] = leakage
        tail_quadrature["coarse_fraction_of_real_space_energy"] = tail_quadrature["coarse_integral"]/np.pi/energy
        tail_quadrature["fraction_absolute_resolution_change"] = tail_quadrature["absolute_resolution_change"]/np.pi/energy
        info = {"q": window["q"], "c_w": window["c_w"], "P": p,
                "representation": window["representation"], "B0_real": float(b0.real), "B0_imag": float(b0.imag),
                "peak_value": float(midpoint), "real_space_energy": energy,
                "finite_frequency_Parseval_relative_difference": (spectral_energy-energy)/energy,
                "finite_frequency_leakage_past_mesh_Nyquist_fraction": leakage,
                "leakage_upper_omega": float(frequency_max), "leakage_quadrature": tail_quadrature,
                "finite_frequency_estimate_omits_higher_frequencies": True,
                "endpoint_fields_normalization": "Raw source amplitude; not divided by W(0)"}
        if "coefficients" in window:
            c = window["coefficients"]
            info["endpoint_derivatives_0_to_3"] = [
                [float(leg.legval(-1, leg.legder(c, d))), float(leg.legval(1, leg.legder(c, d)))] for d in range(4)]
            info["ideal_zero_extension_smoothness"] = "jump discontinuity" if window["q"] == 0 else "C1; second derivative jumps"
            info["asymptotic_power_claim"] = -1 if window["q"] == 0 else -3
        else:
            info.update(fitted_boundaries(window["fit"]))
            info["boundary_derivative_arithmetic"] = "Analytic derivatives of stored float spread coefficients evaluated in double; separately rounded GPU derivative arrays and runtime Horner arithmetic are not emulated."
            info["asymptotic_power_claim"] = None
            info["fitted_tail_caveat"] = "Finite coefficient rounding and piece joins can dominate ultimate tails; no ideal q2 tail-order claim."
        # Envelope maxima in pi-wide bins suppress misleading fits to oscillatory zeros.
        centers, peaks = [], []
        for left in np.arange(64*np.pi, frequency_max-np.pi, np.pi):
            mask = (omega >= left) & (omega < left+np.pi)
            if np.any(mask):
                centers.append(left+np.pi/2)
                peaks.append(float(np.max(spectrum[mask])))
        if len(peaks) > 10:
            info["finite_band_log_envelope_slope"] = float(np.polyfit(np.log(centers), np.log(peaks), 1)[0])
            info["envelope_fit_omega_bounds"] = [float(centers[0]-np.pi/2), float(centers[-1]+np.pi/2)]
        windows[key] = info
        full = alias_transfer(transform, retained_omega, p, alias_terms)
        half = alias_transfer(transform, retained_omega, p, alias_terms//2)
        # Separate endpoint evaluation for a sampled maximum; integrals use GL.
        endpoint = alias_transfer(transform, np.pi*p/(2*eta_values), p, alias_terms)
        for i, eta in enumerate(eta_values):
            row = {"window": key, "eta": float(eta), "h_Kc": float(np.pi/eta),
                   "retained_omega_edge": float(np.pi*p/(2*eta)),
                   "aliases_each_direction": int(alias_terms), "quadrature_order": int(quadrature_order),
                   "unweighted_rms": float(np.sqrt(np.sum(weights*full[i]))),
                   "sampled_max_including_band_edge": float(np.sqrt(max(np.max(full[i]), endpoint[i])))}
            for d in [0, 1, 3]:
                measure = weights*(split*t**d)**2
                name = "split_weighted_rms" if d == 0 else f"split_weighted_t_power_{d}_rms"
                value = float(np.sqrt(np.sum(measure*full[i])/np.sum(measure)))
                half_value = float(np.sqrt(np.sum(measure*half[i])/np.sum(measure)))
                row[name] = value
                row[name+"_alias_truncation_change"] = value-half_value
            alias_rows.append(row)
        convergence.append({"window": key,
            "maximum_unweighted_rms_change_half_to_full_aliases": float(np.max(np.sqrt(full@weights)-np.sqrt(half@weights))),
            "maximum_split_weighted_rms_change_half_to_full_aliases": max(
                r["split_weighted_rms_alias_truncation_change"] for r in alias_rows if r["window"] == key)})
    return {"schema_version": 1, "scope": {"CPU_only": True, "molecular_force_error_measured": False,
             "plain_HIPPO_MD_measured": False, "production_source_modified": False},
            "normalizations": {"window": "W(z)/W(0)", "spectrum": "abs(B(omega)/B(0))",
                 "Fourier_convention": "B(omega)=integral_-1^1 W(z)*exp(-i*omega*z) dz",
                 "omega_units": "dimensionless angular frequency, radians per unit z",
                 "no_hard_Fourier_cutoff": True},
            "proxy_definition": {"P": p, "c_s": cs, "cutoff_nm": 0.7,
                "eta": "pi/(h*K_c), K_c=c_s/r_c", "omega": "K*P*h/2",
                "alias_shift": "pi*P*m", "retained_fraction_t": "K/K_c in [0,1]",
                "r_squared": "sum_m!=0 |B(omega+pi*P*m)/B(omega)|^2, finite symmetric alias sum",
                "unweighted_rms": "sqrt(integral_0^1 r_squared(t) dt)",
                "split_weighted_rms": "sqrt(integral_0^1 G(t)^2*r_squared(t) dt / integral_0^1 G(t)^2 dt)",
                "G": "psi_0(c_s,t)/psi_0(c_s,0); zero-order normalized splitting eigenprofile",
                "t_power_variants": "replace G(t) by t^d*G(t), d=1 or 3; generic derivative-band emphasis only",
                "interpretation": "1D incoherent/random-phase window alias-energy proxy; no 3D angular coupling, particle correlations, multipoles, force gathering, boundaries, or polarization feedback",
                "proxy_threshold": 1e-4, "threshold_is_molecular_force_budget": False,
                "mesh_Nyquist_in_window_units": float(omega_nyquist),
                "fixed_P_leakage_eta_dependence": "none: physical window width scales with h; only retained physical-band alias transfer changes"},
            "molecular_grid_requirement": None, "plain_MD_error_and_performance": None,
            "numerical_parameters": {"eta_values": eta_values.tolist(), "aliases_each_direction": int(alias_terms),
                "quadrature_order": int(quadrature_order), "frequency_max": float(frequency_max), "frequency_step": float(frequency_step)},
            "validation": validation, "alias_truncation_checks": convergence,
            "windows": windows, "alias_rows": alias_rows, "spectrum_rows": spectrum_rows, "window_rows": window_rows}


def compare_resolution(low, high):
    """Report changes, not a molecular accuracy gate or infinite-alias proof."""
    lows = {(row["window"], row["eta"]): row for row in low["alias_rows"]}
    highs = {(row["window"], row["eta"]): row for row in high["alias_rows"]}
    if lows.keys() != highs.keys():
        raise ValueError("resolution comparison requires identical windows and eta points")
    rows = []
    for key, a in lows.items():
        b = highs[key]
        row = {"window": key[0], "eta": key[1]}
        for metric in ["unweighted_rms", "split_weighted_rms", "split_weighted_t_power_1_rms", "split_weighted_t_power_3_rms"]:
            change = abs(b[metric]-a[metric])
            row[metric+"_absolute_change"] = float(change)
            row[metric+"_relative_change"] = float(change/max(abs(b[metric]), np.finfo(float).tiny))
        rows.append(row)
    return {"molecular_force_accuracy_claim": False, "low_resolution": low["numerical_parameters"],
            "high_resolution": high["numerical_parameters"], "rows": rows,
            "finite_alias_remainder_claim": "Doubling check only; infinite alias sum is not computed or certified."}


def _sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def write_report(report, data_path, output):
    output = Path(output)
    output.mkdir(parents=True, exist_ok=False)
    for key, filename in [("spectrum_rows", "spectrum.csv"), ("window_rows", "windows.csv"), ("alias_rows", "alias_proxy.csv")]:
        rows = report[key]
        with (output/filename).open("w", newline="", encoding="utf-8") as handle:
            writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)
    summary = {key: value for key, value in report.items() if key not in ("spectrum_rows", "window_rows", "alias_rows")}
    import platform
    import scipy
    summary["numerical_runtime"] = {"python": platform.python_version(), "numpy": np.__version__, "scipy": scipy.__version__, "requested_threads": 1}
    summary["input_coefficient_sha256"] = _sha(data_path)
    summary["driver_sha256"] = _sha(__file__)
    summary["output_files_sha256"] = {name: _sha(output/name) for name in ["spectrum.csv", "windows.csv", "alias_proxy.csv"]}
    (output/"summary.json").write_text(json.dumps(summary, indent=2, ensure_ascii=True, allow_nan=False)+"\n", encoding="utf-8")


def audit_source_header(header, data):
    """Optional audit only: compile probe in auto-cleaned local temporary space."""
    header = Path(header).resolve()
    if _sha(header) != data["source"]["header_sha256"]:
        raise ValueError("source header does not match the frozen coefficient provenance")
    probe = Path(__file__).with_name("hippo_window_probe.cpp")
    if _sha(probe) != data["source"]["extractor_sha256"]:
        raise ValueError("extractor has changed since coefficient generation")
    with tempfile.TemporaryDirectory(prefix="hippo_window_audit_") as temporary:
        executable = str(Path(temporary)/"probe")
        subprocess.run(["c++", "-O2", "-std=c++17", "-I", str(header.parent), str(probe), "-o", executable],
                       check=True, timeout=90, capture_output=True)
        raw = subprocess.run([executable], check=True, timeout=60, capture_output=True, text=True, encoding="utf-8")
        actual = json.loads(raw.stdout)
    expected = {key: value for key, value in data.items() if key != "source"}
    if actual != expected:
        raise ValueError("frozen-header extraction differs from retained coefficients")
    return {"header_sha256": _sha(header), "probe_matches_retained_coefficients": True}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", required=True, help="fresh output directory")
    parser.add_argument("--coefficients", type=Path, default=Path(__file__).with_name("hippo_window_coefficients.json"))
    parser.add_argument("--source-header", type=Path, help="optional exact frozen header audit; compiles a temporary CPU probe")
    parser.add_argument("--check-convergence", action="store_true", help="one bounded doubling check: 128 aliases each way and 256 GL nodes")
    args = parser.parse_args()
    data = json.loads(args.coefficients.read_text(encoding="utf-8"))
    audit = audit_source_header(args.source_header, data) if args.source_header else None
    report = build_report(data)
    if args.check_convergence:
        refined = build_report(data, alias_terms=128, quadrature_order=256, frequency_max=80)
        report["doubled_resolution_check"] = compare_resolution(report, refined)
    if audit:
        report["optional_source_audit"] = audit
    write_report(report, args.coefficients, args.output)
    print(json.dumps({"output": str(Path(args.output).resolve()), "windows": len(report["windows"]),
                      "molecular_force_error_measured": False, "validation": report["validation"]}, ensure_ascii=True))


if __name__ == "__main__":
    main()
