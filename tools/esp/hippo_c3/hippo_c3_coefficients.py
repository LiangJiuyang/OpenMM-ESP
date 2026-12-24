"""CPU-only, independently checked Coulomb C3 coefficients for HIPPO diagnostics.

The PSWF Legendre eigensystem and affine constraints follow the attributed
esp_spread sources; scipy.special.pro_ang1 plus its Fourier eigenfunction
identity provides an independent evaluator. Polynomial degrees are searched,
and float32 arithmetic errors are reported separately from fits.
"""
from __future__ import annotations
import argparse
from functools import lru_cache
import hashlib
import json
import math
from pathlib import Path

import numpy as np
from numpy.polynomial import chebyshev as C, legendre as L, polynomial as Q
from scipy.linalg import eigh_tridiagonal
from scipy.special import pro_ang1

SCHEMA = "hippo-c3-coefficients-v1"



def pswf_basis(c=14.471, count=10, size=48):
    """Rows are even L2-orthonormal PSWFs in ascending Legendre coefficients."""
    if not 0 < c < 40 or not 1 <= count <= size:
        raise ValueError("positive bandwidth <40 and count<=size required")
    k = np.arange(0, 2*size, 2, dtype=float)
    diagonal = k*(k+1)+c*c*(2*k*(k+1)-1)/((2*k+3)*(2*k-1))
    off = c*c*(k[:-1]+2)*(k[:-1]+1)/((2*k[:-1]+3)*np.sqrt((2*k[:-1]+1)*(2*k[:-1]+5)))
    _, v = eigh_tridiagonal(diagonal, off)
    basis = np.zeros((count, 2*size))
    basis[:, ::2] = v[:, :count].T*np.sqrt(k+.5)
    basis *= np.where(L.legval(0., basis.T) < 0, -1., 1.)[:, None]
    return basis


@lru_cache(maxsize=32)
def _independent_context(c, count, quadrature=240):
    x, w = L.leggauss(quadrature)
    values, lambdas = [], []
    for j in range(count):
        v = pro_ang1(0, 2*j, c, x)[0]
        origin = float(pro_ang1(0, 2*j, c, 0.)[0])
        scale = np.sign(origin)/np.sqrt(w@(v*v))
        v, origin = scale*v, scale*origin
        values.append(v)
        lambdas.append(float(w@v/origin))
    return x, w, np.array(values), np.array(lambdas)


def independent_pswf_eval(x, c, coefficients, derivative=0):
    """Differentiate the Fourier identity of SciPy's independently built PSWFs.

    Even mode lambda is real and signed: int psi_n = lambda_n psi_n(0).
    Orders 0..5 are adequate for global-peak error checks, including endpoints.
    """
    if derivative not in range(6):
        raise ValueError("derivative must be 0..5")
    a = np.asarray(coefficients, dtype=float)
    t, w, basis, lambdas = _independent_context(float(c), len(a))
    weight = w*((a/lambdas)@basis)*(c*t)**derivative
    xx = np.asarray(x, dtype=float)
    flat = xx.ravel()
    result = np.empty(len(flat))
    for start in range(0, len(flat), 1024):
        sl = slice(start, start+1024)
        result[sl] = np.cos(c*flat[sl, None]*t+derivative*np.pi/2)@weight
    return result.reshape(xx.shape)


def _affine(A, rhs):
    A, rhs = np.asarray(A, float), np.asarray(rhs, float)
    scale = np.linalg.norm(A, axis=1)
    B, d = A/scale[:, None], rhs/scale
    u, s, vt = np.linalg.svd(B, full_matrices=True)
    if s[-1] < max(B.shape)*np.finfo(float).eps*s[0]:
        raise ValueError("rank-deficient endpoint constraints")
    point = vt[:len(d)].T@((u.T@d)/s)
    point += vt[:len(d)].T@((u.T@(d-B@point))/s)
    return point, vt[len(d):].T, B, d


def _concentration_solution(c, basis, A, rhs):
    point, Z, B, d = _affine(A, rhs)
    t, w = L.leggauss(320)
    values = L.legval(t, basis.T).T
    lambdas = (w@values)/L.legval(0., basis.T)
    mu = c*lambdas*lambdas/(2*np.pi)
    # The eigenvalue defects of the leading modes are near floating point
    # precision. Record the floor instead of claiming more concentration digits.
    defect = np.maximum(1-mu, 2e-14)
    if Z.shape[1]:
        H = Z.T@(defect[:, None]*Z)
        point -= Z@np.linalg.solve(H, Z.T@(defect*point))
    # Return to the affine manifold once after the optimization.
    point += np.linalg.lstsq(B, d-B@point, rcond=None)[0]
    return point, lambdas, dict(concentrations=mu.tolist(),
        diagonal_defect_floor=2e-14, energy=float(np.sum(defect*point*point)),
        scaled_constraint_residual=float(np.max(abs(B@point-d))))


def _scalar_power(split):
    p = L.leg2poly(np.asarray(split["legendre_coefficients"], dtype=np.longdouble))
    return p[::2]/np.arange(1, len(p)+1, 2, dtype=np.longdouble)/np.longdouble(split["c0"])


def _scalar_reference(z, split, derivative=0):
    return np.asarray(Q.polyval(np.asarray(z, np.longdouble), Q.polyder(_scalar_power(split), derivative)), float)


def design_split(c=14.471, count=8, smoothness=3):
    """Order-p scalar: the first p integrand jets vanish at the cutoff."""
    if smoothness not in (2, 3) or count < smoothness+1:
        raise ValueError("insufficient basis or unsupported scalar smoothness")
    basis = pswf_basis(c, count)
    A = np.vstack([2*basis[:, 0]]+[L.legval(1., L.legder(basis.T, d)) for d in range(smoothness)])
    a, lambdas, objective = _concentration_solution(c, basis, A, [1.]+[0.]*smoothness)
    psi = a@basis
    gauge = L.legval(0., psi)
    psi, a = psi/gauge, a/gauge
    c0 = psi[0]
    split = dict(c_s=float(c), scalar_smoothness=smoothness, basis_count=count,
        pswf_coefficients=a.tolist(), lambdas=lambdas.tolist(),
        legendre_coefficients=psi.tolist(), psi0=float(L.legval(0., psi)),
        c0=float(c0), phi_at_one=1., concentration=objective,
        integrand_endpoint_jets=[float(L.legval(1., L.legder(psi, d))) for d in range(5)],
        coefficient_convention="even L2-orthonormal PSWFs with positive origin; integrand psi(0)=1")
    bare = 1.
    cutoff = []
    for d in range(6):
        if d: bare *= 2*d-1
        cutoff.append(float(bare-(-2.)**d*_scalar_reference(1., split, d)))
    split["near_cutoff_radial_jets"] = cutoff
    split["cutoff_statement"] = f"C{smoothness} only; radial orders{smoothness+1}/{smoothness+2} can jump to zero beyond cutoff"
    return split


def design_window(P, c=14.471, count=5, smoothness=3):
    """Integral-one compact window; basis_count is separate from stencil P."""
    if P not in (5, 6, 7):
        raise ValueError("fixed diagnostic stencils are P5/P6/P7")
    if smoothness not in (2, 3) or count < smoothness+2:
        raise ValueError("insufficient basis or unsupported window smoothness")
    basis = pswf_basis(c, count)
    A = np.vstack([P*basis[:, 0]]+[(2/P)**d*L.legval(1., L.legder(basis.T, d)) for d in range(smoothness+1)])
    a, lambdas, objective = _concentration_solution(c, basis, A, [1.]+[0.]*(smoothness+1))
    psi = a@basis
    return dict(P=P, c_w=float(c), basis_count=count, window_endpoint_order=smoothness,
        pswf_coefficients=a.tolist(), legendre_coefficients=psi.tolist(),
        lambdas=lambdas.tolist(), concentration=objective, integral=float(P*psi[0]),
        endpoint_jets=[float((2/P)**d*L.legval(1., L.legder(psi, d))) for d in range(4)],
        coefficient_convention="even L2-orthonormal PSWFs, positive origin; integral in grid units=1")


def _cheb_endpoint_matrix(degree, orders, points):
    eye = np.eye(degree+1)
    return np.array([[C.chebval(x, C.chebder(row, d)) for row in eye] for x, d in zip(points, orders)])


def _constrained_cheb_fit(x, values, degree, points, orders, targets):
    A = _cheb_endpoint_matrix(degree, orders, points)
    point, Z, B, d = _affine(A, targets)
    if Z.shape[1]:
        V = C.chebvander(x, degree)
        point += Z@np.linalg.lstsq(V@Z, values-V@point, rcond=None)[0]
    point += np.linalg.lstsq(B, d-B@point, rcond=None)[0]
    return point


def _float32_horner(x, coefficients, fused=False):
    xx = np.asarray(x, np.float32)
    co = np.asarray(coefficients, np.float32)
    value = np.zeros_like(xx)
    for term in co[::-1]:
        if fused:
            value = (value.astype(float)*xx.astype(float)+float(term)).astype(np.float32)
        else:
            value = np.add(np.multiply(value, xx, dtype=np.float32), term, dtype=np.float32)
    return value.astype(float)


def _joins(co):
    outer, adjacent = [], []
    for d in range(4):
        pp = [Q.polyder(row, d) for row in co]
        outer.append(max(abs(Q.polyval(.5, pp[0])), abs(Q.polyval(-.5, pp[-1]))))
        adjacent.append(max(abs(Q.polyval(-.5, pp[l])-Q.polyval(.5, pp[l+1])) for l in range(len(co)-1)))
    return outer, adjacent


def fit_window(window, max_degree=20, tolerance=1e-7, check_points=1001):
    """Search degrees7 upward; constrain both endpoint jets0..3 per lane."""
    P, c = window["P"], window["c_w"]
    source = np.asarray(window["legendre_coefficients"])
    endpoint_order = window.get("window_endpoint_order", 3)
    xt = np.cos(np.pi*(np.arange(192)+.5)/192)
    xx = np.linspace(-.5, .5, check_points)
    y = np.array([(2*xx+P-1-2*lane)/P for lane in range(P)])
    truth = [independent_pswf_eval(y, c, window["pswf_coefficients"], d)*(2/P)**d for d in range(4)]
    peaks = np.array([np.max(abs(t)) for t in truth])
    search = []
    for degree in range(7, max_degree+1):
        lanes = []
        for lane in range(P):
            ends = (np.array([-1., 1.])+P-1-2*lane)/P
            targets = [0. if abs(yend) >= 1 and d <= endpoint_order else float(L.legval(yend, L.legder(source, d)))/P**d
                       for yend in ends for d in range(4)]
            values = L.legval((xt+P-1-2*lane)/P, source)
            co = _constrained_cheb_fit(xt, values, degree, [-1.]*4+[1.]*4,
                                        list(range(4))*2, targets)
            lanes.append(C.cheb2poly(co)*2.**np.arange(degree+1))
        co = np.array(lanes)
        # Exact even symmetry avoids converting equivalent lanes differently.
        signs = (-1.)**np.arange(degree+1)
        for lane in range(P//2):
            average = (co[lane]+co[-1-lane]*signs)/2
            co[lane], co[-1-lane] = average, average*signs
        if P%2: co[P//2, 1::2] = 0.
        derivs = [[Q.polyder(row, d) for row in co] for d in range(4)]
        errors = [float(np.max(abs(np.array([Q.polyval(xx, row) for row in rows])-truth[d]))/peaks[d]) for d, rows in enumerate(derivs)]
        search.append(dict(degree=degree, relative_errors=errors, accepted_fp64=max(errors)<=tolerance))
        if max(errors)<=tolerance:
            break
    else:
        raise RuntimeError(f"P{P}: no acceptable degree<= {max_degree}; {search[-1]}")
    runtime = [co.astype(np.float32)]
    for d in range(1,4):
        previous=runtime[-1]
        runtime.append(np.multiply(previous[:,1:],np.arange(1,previous.shape[1],dtype=np.float32),dtype=np.float32))
    f32, fma = [], []
    for d, rows in enumerate(runtime):
        for fused, output in ((False, f32), (True, fma)):
            got = np.array([_float32_horner(xx, row, fused=fused) for row in rows])
            output.append(float(np.max(abs(got-truth[d]))/peaks[d]))
    outer, adjacent = _joins(co)
    endpoint_jets, runtime_joins = [], []
    for rows in runtime:
        endpoint_jets.append([float(_float32_horner(.5,rows[0])),float(_float32_horner(-.5,rows[-1]))])
        runtime_joins.append(max(abs(float(_float32_horner(-.5,rows[l]))-float(_float32_horner(.5,rows[l+1]))) for l in range(P-1)))
    # Every lane covers exactly one grid unit. Integrate the stored base,
    # rather than silently renormalizing after quantization.
    integral=float(sum(Q.polyval(.5,Q.polyint(row.astype(float)))-Q.polyval(-.5,Q.polyint(row.astype(float))) for row in runtime[0]))
    return dict(P=P, c_w=c, degree=degree, coefficient_count=degree+1,
        coordinate="x=dr-0.5; source_argument=(2*dr+P-2-2*lane)/P",
        layout="lane-major ascending monomial in centered x; text is degree-major",
        coefficients=co.tolist(), derivative_coefficients={str(d):np.array(derivs[d]).tolist() for d in range(1,4)},
        runtime_float32_coefficients=runtime[0].tolist(),
        runtime_float32_derivative_coefficients={str(d):runtime[d].tolist() for d in range(1,4)},
        fp64_relative_errors=errors, fp32_relative_errors=f32, fp32_fma_relative_errors=fma,
        fp32_outer_endpoint_jets=endpoint_jets, fp32_adjacent_join_absolute_errors=runtime_joins,
        fp32_outer_endpoint_relative_errors=(np.max(abs(np.array(endpoint_jets)),axis=1)/peaks).tolist(),
        fp32_adjacent_join_relative_errors=(np.array(runtime_joins)/peaks).tolist(),
        fp32_integral=integral, fp32_integral_absolute_error=abs(integral-1.),
        fp32_derivative_buffer_policy="recursively differentiate stored float32 base, one float32 multiply/rounding per coefficient",
        global_derivative_peaks=peaks.tolist(), tolerance=tolerance,
        float32_evaluation="multiply_then_add_float32 and simulated one-rounding float32 FMA; coefficients quantized first",
        float32_tolerance_passed=max(f32)<=tolerance, fp32_fma_tolerance_passed=max(fma)<=tolerance,
        outer_endpoint_absolute_errors=outer, adjacent_join_absolute_errors=adjacent,
        check_points_per_lane=check_points, search=search,
        independent_reference="SciPy pro_ang1 Fourier identity, 240-point GL; derivatives0..3")


def fit_scalar(split, cutoff_nm=.7, max_degree=36, tolerance=1e-7):
    """One h(z)=Phi(sqrt(z))/sqrt(z), six exact differentiated Cheb series."""
    if not math.isfinite(cutoff_nm) or cutoff_nm<=0:
        raise ValueError("positive finite cutoff required")
    xx = np.cos(np.pi*(np.arange(256)+.5)/256)
    values = _scalar_reference((xx+1)/2, split)
    z = np.linspace(0., 1., 2001)
    truth = [_scalar_reference(z, split, d) for d in range(6)]
    peaks = np.array([np.max(abs(t)) for t in truth])
    # C3 matching to z^-1/2 at z=1, expressed in t=2z-1.
    origin=[float(_scalar_reference(0.,split,d))/2**d for d in range(3)]
    targets = [1., -.25, .1875, -.234375]+origin
    search = []
    for degree in range(7, max_degree+1):
        h = _constrained_cheb_fit(xx, values, degree, [1.]*4+[-1.]*3, list(range(4))+list(range(3)), targets)
        errors = [float(np.max(abs(C.chebval(2*z-1, C.chebder(h, d, scl=2.))-truth[d]))/peaks[d]) for d in range(6)]
        search.append(dict(degree=degree, relative_errors=errors, accepted=max(errors)<=tolerance))
        if max(errors)<=tolerance: break
    else:
        raise RuntimeError(f"scalar no acceptable degree<= {max_degree}; {search[-1]}")
    p, c0 = np.asarray(split["legendre_coefficients"]), split["c0"]
    xq, wq = L.leggauss(240)
    source_charge=split["psi0"]/c0
    source_A0=float(L.legval(0., L.legder(p,2))/(3*c0))
    source_B0=float(L.legval(0., L.legder(p,4))/(15*c0))
    source_plasma=float((wq@(xq*xq*L.legval(xq,p)))/(8*c0))
    charge=float(C.chebval(-1.,h))
    A0=float(2*C.chebval(-1.,C.chebder(h,scl=2.)))
    B0=float(4*C.chebval(-1.,C.chebder(h,2,scl=2.)))
    xhalf,whalf=(xq+1)/2,wq/2
    plasma=float((1-2*(whalf@(xhalf*xhalf*C.chebval(2*xhalf*xhalf-1,h))))/4)
    radials = [((-2.)**d/cutoff_nm**(2*d+1)*C.chebder(h,d,scl=2.)).tolist() for d in range(6)]
    bare,near,stored=1.,[],[]
    for d in range(6):
        if d: bare*=2*d-1
        near.append(float(bare-(-2.)**d*C.chebval(1.,C.chebder(h,d,scl=2.))))
        stored.append(float(bare/cutoff_nm**(2*d+1)-C.chebval(1.,radials[d])))
    cutoff_targets=[1.,-.5,.75,-1.875]
    return dict(degree=degree, coefficient_count=degree+1, cutoff_nm=cutoff_nm,
        scalar_h_degree_in_z=degree, scalar_phi_degree_in_x=2*degree+1,
        argument="t=2z-1; z=(r/cutoff_nm)^2", h_chebyshev=h.tolist(),
        radial_chebyshev=radials, radial_degrees=[degree-d for d in range(6)],
        radial_definition="R_m[F]=(-2)^m/cutoff_nm^(2m+1) * d_z^m h(z)",
        near_definition="bare Coulomb radial minus far inside cutoff; zero outside; exception correction=-far",
        relative_errors=errors, tolerance=tolerance, search=search,
        check_points=2001, reference="long-double power conversion of source Legendre integrand and exact analytic integration/differentiation",
        charge_self_factor=charge, psi0_for_retained_h=charge*c0, dipole_far_field_A0=A0,
        quadrupole_far_field_B0=B0, plasma_energy_factor=plasma,
        source_self_constants=dict(charge_self_factor=source_charge,dipole_far_field_A0=source_A0,
            quadrupole_far_field_B0=source_B0,plasma_energy_factor=source_plasma),
        source_to_retained_self_absolute_errors=dict(charge_self_factor=abs(charge-source_charge),
            dipole_far_field_A0=abs(A0-source_A0),quadrupole_far_field_B0=abs(B0-source_B0),plasma_energy_factor=abs(plasma-source_plasma)),
        correction_units="dimensionless; host scales charge/rc, A0/rc^3, B0/rc^5, plasma*rc^2",
        source_near_cutoff_radial_jets=split["near_cutoff_radial_jets"],
        retained_near_cutoff_radial_jets=near,stored_f64_near_cutoff_radial_jets_per_nm=stored,
        stored_f64_h_cutoff_jet_residuals=[float(C.chebval(1.,C.chebder(h,d,scl=2.))-target) for d,target in enumerate(cutoff_targets)],
        near_cutoff_radial_jets=near, scalar_smoothness=3)


def fit_fourier_split(split, max_degree=36, tolerance=1e-11):
    """Fit chi(y)=sum b lambda psi(y)/C0, even argument t=2*y^2-1."""
    coefficients = np.asarray(split["pswf_coefficients"])*split["lambdas"]/split["c0"]
    poly = coefficients@pswf_basis(split["c_s"], len(coefficients))
    x = np.cos(np.pi*(np.arange(256)+.5)/256)
    values = L.legval(np.sqrt((x+1)/2), poly)
    y = np.linspace(0., 1., 2001)
    truth = independent_pswf_eval(y, split["c_s"], coefficients)
    peak = np.max(abs(truth))
    search = []
    for degree in range(3, max_degree+1):
        co = C.chebfit(x, values, degree)
        error = float(np.max(abs(C.chebval(2*y*y-1,co)-truth))/peak)
        search.append(dict(degree=degree, relative_error=error, accepted=error<=tolerance))
        if error <= tolerance: break
    else: raise RuntimeError(f"Fourier split fit failed: {search[-1]}")
    return dict(degree=degree, coefficient_count=degree+1, chebyshev=co.tolist(),
        argument="t=2*y^2-1; y=|k|*cutoff_nm/c_s in[0,1]",
        multiplier="2*pi*chi(y)/|k|^2 in band; zero beyond c_s/cutoff_nm; zero mode treated separately",
        relative_error=error, tolerance=tolerance, search=search, check_points=2001)


def fitted_window_fourier(q, fit, quadrature=64):
    """Integrate actual fitted polynomial lanes, not the PSWF target."""
    x, w = L.leggauss(quadrature)
    x, w = x/2, w/2
    qq = np.asarray(q, float)
    answer = np.zeros(qq.shape)
    P = fit["P"]
    for lane, co in enumerate(fit["runtime_float32_coefficients"]):
        u = x+(P-1)/2-lane
        answer += np.cos(qq[..., None]*u)@(w*Q.polyval(x,co))
    return answer


def window_deconvolution(fit, meshes=(21, 42, 81)):
    result = {}
    for n in meshes:
        if n not in (21, 42, 81):
            raise ValueError("supported diagnostic meshes: 21, 42 and 81")
        q = 2*np.pi*np.fft.fftfreq(n)
        f = fitted_window_fourier(q, fit)
        check = fitted_window_fourier(q, fit, 96)
        if np.min(abs(f)) < 1e-10:
            raise RuntimeError("unstable fitted window Fourier deconvolution")
        result[str(n)] = dict(fourier=f.tolist(), inverse_moduli=(1/f**2).tolist(),
            frequency_order="2*pi*numpy.fft.fftfreq(N), grid units",
            window_source="stored float32 base polynomial, integrated in float64 without renormalization",
            quadrature_absolute_difference=float(np.max(abs(f-check))),
            minimum_absolute_response=float(np.min(abs(f))))
    return result


def source_attribution():
    """Original mathematical source identities, independent of local paths."""
    return json.loads(Path(__file__).with_name("source_attribution.json").read_text())["coulomb"]


def assemble_record(split, window, window_fit, scalar_fit, fourier_fit):
    result = dict(format=SCHEMA, P=window["P"], c_s=split["c_s"], c_w=window["c_w"],
        scalar_smoothness=3, window_endpoint_order=3, split=split, window=window,
        window_fit=window_fit, scalar_fit=scalar_fit, fourier_split_fit=fourier_fit,
        deconvolution=window_deconvolution(window_fit), source_attribution=source_attribution(),
        simulation_validation="not established by CPU coefficient checks",
        scope="Coulomb only; dispersion remains the independently frozen baseline",
        minimum_basis_statement="five even PSWFs are required for the normalized C3 window, independently of stencil P5/P6/P7")
    wf,sf=window_fit,scalar_fit
    checks=dict(source_integral=abs(window["integral"]-1.)<=1e-10,
        source_window_endpoint=max(abs(v) for v in window["endpoint_jets"])<=2e-8,
        source_split_endpoint=max(abs(v) for v in split["integrand_endpoint_jets"][:3])<=2e-8,
        double_window_approximation=max(wf["fp64_relative_errors"])<=1e-7,
        double_window_endpoints=max(wf["outer_endpoint_absolute_errors"]+wf["adjacent_join_absolute_errors"])<=2e-8,
        double_scalar_approximation=max(sf["relative_errors"])<=1e-7,
        retained_C3_scalar_cutoff=max(abs(v) for v in sf["stored_f64_h_cutoff_jet_residuals"])<=2e-8,
        double_fourier_approximation=fourier_fit["relative_error"]<=fourier_fit["tolerance"],
        float32_rounding=max(wf["fp32_relative_errors"]+wf["fp32_fma_relative_errors"])<=1e-6,
        float32_endpoint_rounding=max(wf["fp32_outer_endpoint_relative_errors"]+wf["fp32_adjacent_join_relative_errors"])<=1e-6,
        float32_integral_rounding=wf["fp32_integral_absolute_error"]<=1e-6)
    checks={key:bool(value) for key,value in checks.items()}
    result["cpu_integrity"]=dict(checks=checks, approximation_tolerance=1e-7,
        fp32_rounding_budget=1e-6, fp32_rounding_budget_is_physical_accuracy_gate=False,
        target_met_fp32_at_1e7=max(wf["fp32_relative_errors"])<=1e-7,
        admissible=all(checks.values()), readiness_for_GPU_diagnostic=all(checks.values()),
        physical_acceptance="unchanged full-System force/dipole RRMS1e-4, not established here")
    result["coefficient_id"] = hashlib.sha256(json.dumps(result,sort_keys=True,allow_nan=False,separators=(",",":")).encode()).hexdigest()
    return result


def write_text_coefficients(path, record):
    """Strict counted whitespace arrays, consumed by the isolated C++ loader."""
    window, scalar, fourier = record["window_fit"], record["scalar_fit"], record["fourier_split_fit"]
    lines = [SCHEMA]
    for key, value in dict(coefficient_id=record["coefficient_id"], P=record["P"], c_s=record["c_s"], c_w=record["c_w"],
            cutoff_nm=scalar["cutoff_nm"], scalar_smoothness=3, window_endpoint_order=3,
            spread_order=window["coefficient_count"], d1_order=window["degree"], d2_order=window["degree"]-1,
            d3_order=window["degree"]-2, far_h_degree=scalar["degree"], split_degree=fourier["degree"],
            psi0=scalar["psi0_for_retained_h"], c0=record["split"]["c0"],
            dipole_far_field_A0=scalar["dipole_far_field_A0"], quadrupole_far_field_B0=scalar["quadrupole_far_field_B0"],
            plasma_energy_factor=scalar["plasma_energy_factor"]).items():
        lines.append(f"{key} {value:.17g}" if isinstance(value,float) else f"{key} {value}")
    arrays = {"spread":np.asarray(window["coefficients"]).T.ravel()}
    arrays.update({f"d{d}":np.asarray(window["runtime_float32_derivative_coefficients"][str(d)]).T.ravel() for d in range(1,4)})
    arrays["far_h_cheb"] = scalar["h_chebyshev"]
    arrays.update({f"far_r{d}_cheb":row for d,row in enumerate(scalar["radial_chebyshev"])})
    arrays["split_cheb"] = fourier["chebyshev"]
    arrays.update({f"inv_moduli{n}":row["inverse_moduli"] for n,row in record["deconvolution"].items()})
    for key, values in arrays.items():
        lines.append(f"{key} {len(values)} "+" ".join(f"{v:.17g}" for v in values))
    Path(path).write_text("\n".join(lines)+"\nend\n")


def _alias_screen(window, meshes=(42,81), quadrature=64):
    """1D cell-alias screening, not a multipolar production-error estimate."""
    P = window["P"]
    x,w = L.leggauss(quadrature)
    cuts = [0., .5, 1.] if P%2 else [0., 1.]
    u = np.concatenate([(b-a)/2*x+(a+b)/2 for a,b in zip(cuts[:-1],cuts[1:])])
    wu = np.concatenate([(b-a)/2*w for a,b in zip(cuts[:-1],cuts[1:])])
    ell = np.arange(-P//2-1, P//2+3)
    dist = ell[:,None]-u
    inside = abs(dist)<=P/2
    profile = L.legval(np.clip(2*dist/P,-1,1), window["legendre_coefficients"])*inside
    y,wg = L.leggauss(160)
    density = L.legval(y, window["legendre_coefficients"])
    rows = {}
    for n in meshes:
        q = 2*np.pi*np.arange(n//2+1)/n
        main = (P/2)*(np.cos(q[:,None]*(P/2)*y)@(wg*density))
        response = np.einsum("qlu,lu->qu", np.exp(1j*q[:,None,None]*dist), profile)
        alias = (abs(response-main[:,None])**2)@wu/main**2
        # A controlled central band supplements concentration; it does not
        # pretend that all physical multipolar weights are known on CPU.
        keep = q<=np.pi/2
        rows[str(n)] = dict(central_band_rms=float(np.sqrt(np.mean(alias[keep]))),
            maximum_alias_ratio=float(np.max(alias)), minimum_response=float(np.min(main)),
            central_band="|q|<=pi/2; uniform one-dimensional coordinate weights")
    return rows


def _independent_agreement(record, bandwidth_key, derivatives):
    x=np.linspace(-1.,1.,513)
    p=np.asarray(record["legendre_coefficients"])
    errors=[]
    for d in range(derivatives+1):
        source=L.legval(x,L.legder(p,d))
        independent=independent_pswf_eval(x,record[bandwidth_key],record["pswf_coefficients"],d)
        errors.append(float(np.max(abs(source-independent))/np.max(abs(source))))
    return errors


def select_window(P,counts=(5,6,8,10)):
    candidates,screen=[],[]
    for count in counts:
        candidate=design_window(P=P,count=count)
        errors=_independent_agreement(candidate,"c_w",3)
        certified=max(errors)<=1e-9
        aliases=_alias_screen(candidate)
        row=dict(basis_count=count,concentration_energy=candidate["concentration"]["energy"],
            independent_reference_relative_errors=errors,independent_reference_certified=certified,alias_screen=aliases)
        if not certified:
            row["exclusion_reason"]="independent SciPy Fourier-identity derivative evaluator cannot certify this basis at1e-9; tiny Fourier eigenvalues amplify its error"
        screen.append(row)
        candidate.update(row)
        if certified:
            candidates.append((max(part["central_band_rms"] for part in aliases.values()),candidate))
    if not candidates:
        raise RuntimeError("no independently certifiable C3 window source")
    selected=min(candidates,key=lambda pair:pair[0])[1]
    return selected,screen


def generate(output, counts=(5,6,8,10), cutoff_nm=.7):
    output = Path(output).resolve()
    output.mkdir(parents=True, exist_ok=True)
    split_candidates=[]
    for count in counts:
        candidate=design_split(count=count)
        errors=_independent_agreement(candidate,"c_s",5)
        candidate["independent_reference_relative_errors"]=errors
        candidate["independent_reference_certified"]=max(errors)<=1e-9
        split_candidates.append(candidate)
    certified=[s for s in split_candidates if s["independent_reference_certified"]]
    if not certified:
        raise RuntimeError("no independently certifiable C3 scalar source")
    split=min(certified,key=lambda row:row["concentration"]["energy"])
    scalar = fit_scalar(split,cutoff_nm=cutoff_nm)
    fourier = fit_fourier_split(split)
    records, summaries, catalog = [], [], []
    files={}
    for P in (5,6,7):
        window,screen=select_window(P,counts)
        window["screened_candidates"]=screen
        fit = fit_window(window)
        record = assemble_record(split,window,fit,scalar,fourier)
        records.append(record)
        jp,tp=output/f"P{P}.json",output/f"P{P}.txt"
        jp.write_text(json.dumps(record,indent=2,allow_nan=False)+"\n")
        write_text_coefficients(tp,record)
        for path in (jp,tp): files[str(path)]=hashlib.sha256(path.read_bytes()).hexdigest()
        item=dict(P=P, basis_count=window["basis_count"], window_degree=fit["degree"],
            window_coefficient_count=fit["coefficient_count"], fp64_relative_errors=fit["fp64_relative_errors"],
            fp32_relative_errors=fit["fp32_relative_errors"], fp32_fma_relative_errors=fit["fp32_fma_relative_errors"],
            fp32_tolerance_passed=fit["float32_tolerance_passed"], coefficient_id=record["coefficient_id"])
        summaries.append(item)
        catalog.append(dict(order=P,coefficient_json_path=str(jp),coefficient_text_path=str(tp),
            window_basis_count=window["basis_count"],window_degree=fit["degree"],window_coefficient_count=fit["coefficient_count"],
            scalar_basis_count=split["basis_count"],scalar_h_degree_in_z=scalar["degree"],scalar_phi_degree_in_x=2*scalar["degree"]+1,
            far_radial_degrees=scalar["radial_degrees"],fourier_split_degree_in_y_squared=fourier["degree"],
            scalar_coefficient_count=scalar["coefficient_count"],fourier_coefficient_count=fourier["coefficient_count"],
            coefficient_id=record["coefficient_id"],**record["cpu_integrity"]))
    summary = dict(format=SCHEMA, scalar_basis_count=split["basis_count"], scalar_degree=scalar["degree"],
        scalar_h_degree_in_z=scalar["degree"],scalar_phi_degree_in_x=2*scalar["degree"]+1,
        far_radial_degrees=scalar["radial_degrees"],
        scalar_coefficient_count=scalar["coefficient_count"], scalar_relative_errors=scalar["relative_errors"],
        fourier_degree=fourier["degree"], fourier_coefficient_count=fourier["coefficient_count"],
        scalar_smoothness=3, window_endpoint_order=3, near_cutoff_radial_jets=scalar["retained_near_cutoff_radial_jets"],
        windows=summaries, source_attribution=source_attribution(),
        error_normalization="per derivative: max absolute approximation/evaluation error divided by that source derivative's global peak over the full support",
        limitations=["CPU approximation checks do not establish production multipolar accuracy or stability",
                    "Double approximation target1e-7 and declared FP32 rounding budget1e-6 are distinct; physical1e-4 gates remain unchanged",
                    "Nonzero float32 endpoint jets are reported, not overwritten or labelled exact C3",
                    "C3 does not imply radial4/5 vanish at cutoff",
                    "Coulomb-only diagnostic; fixed meshes42/81, optional21, no expansion"],
        split_screen=[dict(basis_count=s["basis_count"],concentration=s["concentration"],
            independent_reference_certified=s["independent_reference_certified"],
            independent_reference_relative_errors=s["independent_reference_relative_errors"]) for s in split_candidates])
    sp=output/"summary.json"
    sp.write_text(json.dumps(summary,indent=2,allow_nan=False)+"\n")
    files[str(sp)]=hashlib.sha256(sp.read_bytes()).hexdigest()
    manifest=dict(format=SCHEMA,status="cpu_coefficients_ready" if any(c["admissible"] for c in catalog) else "cpu_coefficients_inadmissible",
        candidates=catalog,files_sha256=files,source_attribution=source_attribution(),
        generator_path=str(Path(__file__).resolve()),generator_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        fixed_meshes={"H-21k":[42]*3,"H-171k":[81]*3},optional_auxiliary_mesh=[21]*3,
        error_normalization=summary["error_normalization"],minimum_basis_statement=records[0]["minimum_basis_statement"],
        simulation_validation="not established by CPU coefficient checks")
    (output/"manifest.json").write_text(json.dumps(manifest,indent=2,allow_nan=False)+"\n")
    return summary


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output",type=Path,default=Path("hippo_c3_coefficients/coulomb"))
    parser.add_argument("--cutoff-nm",type=float,default=.7)
    args=parser.parse_args()
    result=generate(args.output,cutoff_nm=args.cutoff_nm)
    print(json.dumps({k:result[k] for k in ("scalar_basis_count","scalar_degree","scalar_coefficient_count","fourier_degree","windows")},indent=2))


if __name__ == "__main__": main()
