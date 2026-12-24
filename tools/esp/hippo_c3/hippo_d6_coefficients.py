"""CPU-only C3 inverse-sixth PSWF construction and independent source oracles.

The true compact-real-space transform is used for force-tail optimization.
The existing Coulomb coefficient module is imported read-only for its PSWF
eigensystem and independently built SciPy Fourier-identity evaluator.
"""
from __future__ import annotations
from functools import lru_cache
import argparse
import hashlib
import json
from pathlib import Path
import math
import numpy as np
from numpy.polynomial import legendre as L, polynomial as Q, chebyshev as C
from scipy.special import sici, roots_genlaguerre
from scipy.optimize import least_squares, minimize_scalar
from .hippo_c3_coefficients import pswf_basis, independent_pswf_eval, _affine, _independent_context, _constrained_cheb_fit, _concentration_solution, fit_window, window_deconvolution, fitted_window_fourier

SCHEMA = "hippo-d6-c3-v1"


@lru_cache(maxsize=16)
def _quadrature(order):
    x, w = L.leggauss(order)
    return (x+1)/2, w/2


@lru_cache(maxsize=8)
def _tail_quadrature(order=128):
    t, w = roots_genlaguerre(order, 4)
    return t, w/24


def _exterior_transform(q, quadrature=128):
    """Integral_1^infinity x^-4 sinc(q*x) dx, normalized sinc."""
    q = np.abs(np.asarray(q, dtype=float))
    flat = q.ravel()
    value = np.empty(flat.shape)
    small = flat <= 8
    k = flat[small]
    # Algebraically combined I5/k avoids loss from dividing a tiny I5.
    si = sici(k)[0]
    value[small] = (np.sinc(k/np.pi)/4 + np.cos(k)/12
        - k*np.sin(k)/24 - k*k*np.cos(k)/24
        + k**3*(np.pi/2-si)/24)
    if np.any(~small):
        k = flat[~small]
        t, weights = _tail_quadrature(quadrature)
        integral = (1/(t[:, None]-1j*k[None, :])).T@weights
        value[~small] = np.imag(np.exp(1j*k)*integral)/k
    return value.reshape(q.shape)


def _h6_power(legendre):
    """Regular H6(z) coefficients; cancellation is performed symbolically."""
    even = L.leg2poly(np.asarray(legendre, dtype=np.longdouble))[::2]
    j = np.arange(3, len(even), dtype=np.longdouble)
    return -(j-1)*(j-2)*even[3:]/2


def _source_h6(z, split, derivative=0):
    p = _h6_power(split["legendre_coefficients"])
    return np.asarray(Q.polyval(np.asarray(z, dtype=np.longdouble),
                               Q.polyder(p, derivative)), dtype=float)


def _compact_basis(q, basis, quadrature=320):
    x, w = _quadrature(quadrature)
    smooth = np.array([Q.polyval(x.astype(np.longdouble)**2, _h6_power(p))
                       for p in basis], dtype=float)
    interior = np.sinc(np.asarray(q)[:, None]*x[None, :]/np.pi)@(w*x*x*smooth).T
    origin = L.legval(0., basis.T)
    return 4*np.pi*(interior+_exterior_transform(q)[:, None]*origin)


def design_split(c=14.471, count=8, tail_start=None, tail_max=128.,
                 regularization_relative=1e-14, smoothness=3):
    """Constrain origin and cutoff jets, then minimize the force-weighted compact tail."""
    if smoothness not in (2, 3) or count < smoothness+2:
        raise ValueError("insufficient basis or unsupported dispersion smoothness")
    if not 0 < regularization_relative <= 1e-10:
        raise ValueError("declared positive conditioning regularization <=1e-10 required")
    basis = pswf_basis(c, count)
    rows = [L.legval(0., basis.T)]
    for j in range(smoothness+1):
        derivs = [L.legval(1., L.legder(basis.T, j+d)) for d in range(3)]
        rows.append(((j-2)*(j-4)*derivs[0]+(2*j-5)*derivs[1]+derivs[2])/8)
    A, rhs = np.array(rows), np.array([1.]+[0.]*(smoothness+1))
    point, Z, B, d = _affine(A, rhs)
    feasible = point.copy()
    start = c if tail_start is None else float(tail_start)
    if not 0 < start < tail_max or tail_max < 96:
        raise ValueError("positive tail interval covering q>=96 required")
    # Uniform radial-shell quadrature. Report its finite domain explicitly.
    q = np.linspace(start, tail_max, 1025)
    weights = np.full(q.shape, (tail_max-start)/(len(q)-1))
    weights[[0, -1]] *= .5
    fourier = _compact_basis(q, basis)
    weighted = np.sqrt(weights)*q*q
    operator = weighted[:, None]*fourier
    norm2 = float(np.linalg.norm(operator, 2)**2)
    ridge = regularization_relative*norm2
    if Z.shape[1]:
        reduced = operator@Z
        lhs = np.vstack((reduced, np.sqrt(ridge)*Z))
        target = np.concatenate((-operator@point, -np.sqrt(ridge)*point))
        point += Z@np.linalg.lstsq(lhs, target, rcond=None)[0]
    point += np.linalg.lstsq(B, d-B@point, rcond=None)[0]
    polynomial = point@basis
    physical = A@point-rhs
    singular = np.linalg.svd(B, compute_uv=False)
    result = dict(c_s=float(c), scalar_smoothness=smoothness, basis_count=count,
        constraint_rank=len(rows), free_dimension=int(Z.shape[1]),
        pswf_coefficients=point.tolist(), legendre_coefficients=polynomial.tolist(),
        w_origin=float(L.legval(0., polynomial)),
        g_cutoff_jets=physical[1:].tolist(),
        scaled_constraint_residual=float(np.max(abs(B@point-d))),
        constraint_singular_values=singular.tolist(),
        coefficient_convention="even L2-orthonormal PSWFs with positive origin; physical w(0)=1",
        optional_integral_constraint=False,
        force_tail_optimization=dict(transform_convention="true_compact_real_space",
            radial_weight="q^4", qmin=float(start),qmax=float(tail_max),
            quadrature_nodes=len(q), finite_tail_domain=True,
            regularization_relative=float(regularization_relative),
            regularization_absolute=float(ridge),
            conditioning_policy="Tikhonov coefficient norm; no configuration-specific cancellation",
            feasible_origin_tail_energy=float(np.sum((operator@feasible)**2)),
            optimized_tail_energy=float(np.sum((operator@point)**2)),
            source="analytic regular H6 basis plus compact exterior inverse-sixth integral"))
    zcheck = np.linspace(0., 1., 513)
    result["independent_h6_relative_errors"] = [
        float(np.max(abs(_source_h6(zcheck, result, d)-independent_h6(zcheck, result, d)))/
              np.max(abs(_source_h6(zcheck, result, d)))) for d in range(4)]
    return result


def independent_h6(z, split, derivative=0):
    """SciPy PSWF Fourier-identity moments, regular at the origin.

    This does not subtract an approximate w(0) from unity or divide by x^6.
    Taylor moments are accumulated in long double through x^100. This is
    independent of the source Legendre eigensystem/power conversion.
    """
    if derivative not in range(4):
        raise ValueError("independent H6 derivative must be0..3")
    t, w, values, lambdas = _independent_context(float(split["c_s"]),
                                               split["basis_count"])
    integrand = (w*((np.array(split["pswf_coefficients"])/lambdas)@values)).astype(np.longdouble)
    ct = (split["c_s"]*t).astype(np.longdouble)
    power = np.ones(t.shape, dtype=np.longdouble)
    terms = []
    for j in range(51):
        if j:
            power *= ct*ct/((2*j-1)*(2*j))
        moment = np.sum(integrand*power)
        if j >= 3:
            terms.append(-np.longdouble((j-1)*(j-2)/2)*(-1 if j%2 else 1)*moment)
    return np.asarray(Q.polyval(np.asarray(z, dtype=np.longdouble),
                               Q.polyder(np.array(terms), derivative)), float)


def scalar_eval(z, scalar, derivative=0):
    """Evaluate retained H6(z) and analytic z derivatives of that same series."""
    if not isinstance(derivative, int) or derivative < 0:
        raise ValueError("nonnegative integer derivative required")
    return np.asarray(C.chebval(2*np.asarray(z, np.longdouble)-1,
        C.chebder(np.asarray(scalar["h6_cheb"], np.longdouble),
                  derivative, scl=2.)), dtype=float)


def _polish_cutoff(h):
    """Correct four low Chebyshev terms using long-double endpoint residuals."""
    h = np.array(h, dtype=float)
    # Endpoint derivatives of T0..T3 in z; integer triangular inverse.
    A = np.array([[float(C.chebval(1., C.chebder(row, d, scl=2.)))
                   for row in np.eye(4)] for d in range(4)])
    targets = np.array([1., -3., 12., -60.], np.longdouble)
    for _ in range(4):
        got = np.array([C.chebval(np.longdouble(1),
                     C.chebder(h.astype(np.longdouble), d, scl=2.))
                     for d in range(4)])
        h[:4] += np.linalg.solve(A, np.asarray(targets-got, float))
    return h


def fit_scalar(split, cutoff_nm=.7, tolerance=1e-7,
               degrees=(8,10,12,14,16,18,20,22,24,26,28,30,32)):
    """Retain the first constrained H6 meeting independent value/d1 goals."""
    if not np.isfinite(cutoff_nm) or cutoff_nm <= 0:
        raise ValueError("positive finite cutoff required")
    if max(split["independent_h6_relative_errors"]) > 1e-8:
        raise RuntimeError("independent PSWF H6 oracle is not certifiable at1e-8")
    x = np.cos(np.pi*(np.arange(256)+.5)/256)
    values = _source_h6((x+1)/2, split)
    z = np.concatenate(([0.],np.geomspace(1e-14,.01,80),np.linspace(.01,1.,2001)))
    truth = [independent_h6(z, split, d) for d in range(4)]
    peaks = np.array([np.max(abs(v)) for v in truth])
    search = []
    target = np.array([1.,-3.,12.,-60.])
    for degree in degrees:
        h = _constrained_cheb_fit(x,values,degree,[1.]*4,list(range(4)),
                                 target/2.**np.arange(4))
        h = _polish_cutoff(h)
        temporary = dict(h6_cheb=h.tolist())
        errors = [float(np.max(abs(scalar_eval(z,temporary,d)-truth[d]))/peaks[d])
                  for d in range(4)]
        jets = [float(scalar_eval(1., temporary, d)-target[d]) for d in range(4)]
        accepted = max(errors[:2]) <= tolerance and max(abs(v) for v in jets) <= 1e-10
        search.append(dict(degree=int(degree),relative_errors=errors,
                           cutoff_jet_residuals=jets, accepted=bool(accepted)))
        if accepted:
            break
    else:
        raise RuntimeError(f"no retained inverse-sixth scalar met fixed targets: {search}")
    return dict(degree=int(degree), coefficient_count=len(h), h6_cheb=h.tolist(),
        cutoff_nm=float(cutoff_nm), scalar_smoothness=3,
        argument="t=2z-1; z=(r/cutoff_nm)^2", relative_errors=errors,
        derivative_peak_normalization=peaks.tolist(), cutoff_jet_residuals=jets,
        tolerance=float(tolerance),search=search,
        source_self_value=float(_source_h6(0.,split)/cutoff_nm**6),
        self_value=float(scalar_eval(0.,temporary)/cutoff_nm**6),
        self_energy_sign="positive one-half self_value times sum(c6_i squared)",
        all_jets_checked=[0,1,2,3],
        independent_reference="SciPy pro_ang1 Fourier-identity moments; regular origin series",
        boundary_preserving_form="20-45z+36z^2-10z^3+(1-z)^4 P(z)",
        storage="FP64 Chebyshev coefficients; analytic derivative of same retained H6")



@lru_cache(maxsize=12)
def _force_alias_weight_arrays(coefficients,cutoff_nm,box_nm,aliases):
    from .hippo_d6_tables import compact_fourier
    m=np.rint(np.fft.fftfreq(42)*42).astype(int)
    norm2=m[:,None,None]**2+m[None,:,None]**2+m[None,None,:]**2
    shells,inverse=np.unique(norm2,return_inverse=True)
    qnorm=2*np.pi*cutoff_nm/box_nm*np.sqrt(shells)
    scalar=dict(h6_cheb=list(coefficients),cutoff_nm=cutoff_nm)
    transform=compact_fourier(qnorm,scalar)
    density=(transform*transform)[inverse].reshape(norm2.shape)
    grid_norm2=(2*np.pi/42)**2*norm2
    mass=density.sum(axis=(1,2))
    force=(grid_norm2*density).sum(axis=(1,2))
    normalization=np.sum(force)
    q=2*np.pi*np.fft.fftfreq(42)
    shifts=2*np.pi*np.array([j for j in range(-aliases,aliases+1) if j])
    # Leading deposition and analytic force-gather aliases both contribute.
    # Sum over ky,kz of (|k|^2+|k+2*pi*m*e_x|^2)|Mhat|^2.
    weights=(2*force[:,None]+2*q[:,None]*shifts[None,:]*mass[:,None]
             +shifts[None,:]**2*mass[:,None])/normalization
    return q,weights,shifts,force/normalization


def force_alias_weights(scalar,aliases=8,box_nm=None):
    if box_nm is None or not np.isfinite(box_nm) or box_nm<=0:
        raise ValueError("an explicit positive cubic design box length is required")
    q,weights,shifts,axis=_force_alias_weight_arrays(tuple(scalar["h6_cheb"]),
        scalar["cutoff_nm"],float(box_nm),aliases)
    return dict(q=q.tolist(),weights=weights.tolist(),shifts=shifts.tolist(),
        axis_force_weights=axis.tolist(),gather_alias_derivative=True,
        definition="sum_ky,kz (|k|^2+|k+2*pi*m*e_x|^2)*|Mhat6(k)|^2 / sum_all |k|^2*|Mhat6(k)|^2",
        zero_mode="Fourier zero included in gathering alias term; exact zero-mode force is zero",
        scope="leading deposition plus gathering axis aliases; cross-axis/higher-product aliases not asserted exact")

def _window_hat_matrix(P,c,count,q,quadrature=192):
    basis=pswf_basis(c,count)
    x,w=L.leggauss(quadrature)
    values=L.legval(x,basis.T).T
    q=np.asarray(q,float)
    answer=(P/2)*(np.cos(q[...,None]*(P/2)*x)@(w[:,None]*values))
    return basis,answer


def _window_candidate(P,c,count,q,weights,aliases):
    basis=pswf_basis(c,count)
    A=np.vstack([P*basis[:,0]]+
        [(2/P)**d*L.legval(1.,L.legder(basis.T,d)) for d in range(4)])
    rhs=np.array([1.,0.,0.,0.,0.])
    origin,Z,B,d=_affine(A,rhs)
    initial,_,concentration=_concentration_solution(c,basis,A,rhs)
    _,main=_window_hat_matrix(P,c,count,q)
    shifted=q[:,None]+2*np.pi*np.array([j for j in range(-aliases,aliases+1) if j])
    _,side=_window_hat_matrix(P,c,count,shifted)
    sqrtw=np.sqrt(weights)
    def residual_t(t):
        a=origin+Z@t
        response=main@a
        if np.min(abs(response))<1e-12:
            response=np.where(abs(response)<1e-12,1e-12,response)
        return (sqrtw*(side@a)/response[:,None]).ravel()
    def jacobian(t):
        a=origin+Z@t
        response=main@a
        numerator=side@a
        return (sqrtw[:,:,None]*((side@Z)*response[:,None,None]
            -numerator[:,:,None]*(main@Z)[:,None,:])/response[:,None,None]**2).reshape(-1,Z.shape[1])
    initial_t=Z.T@(initial-origin)
    initial_objective=float(np.sum(residual_t(initial_t)**2))
    best=(initial_objective,initial_t,0)
    for t in (initial_t,np.zeros(Z.shape[1])):
        fit=least_squares(residual_t,t,jac=jacobian,xtol=1e-13,ftol=1e-13,
                          gtol=1e-13,max_nfev=200)
        objective=float(np.sum(residual_t(fit.x)**2))
        if objective < best[0]:
            best=(objective,fit.x,int(fit.nfev))
    a=origin+Z@best[1]
    a+=np.linalg.lstsq(B,d-B@a,rcond=None)[0]
    p=a@basis
    return dict(P=P,c_w=float(c),basis_count=count,window_endpoint_order=3,
        constraint_rank=5,free_dimension=int(Z.shape[1]),
        pswf_coefficients=a.tolist(),legendre_coefficients=p.tolist(),
        integral=float(P*p[0]),
        endpoint_jets=[float((2/P)**d*L.legval(1.,L.legder(p,d))) for d in range(4)],
        initial_objective=initial_objective,optimized_objective=float(best[0]),
        optimizer_evaluations=best[2],initial_concentration=concentration,
        minimum_main_response=float(np.min(abs(main@a))),
        coefficient_convention="even L2-orthonormal PSWFs; integral-one physical grid-coordinate window")


def design_window(P, scalar, count=8, bandwidths=(10.,12.,14.471,17.,20.),
                  mesh=42, box_nm=None, aliases=8, refine=True):
    """Optimize a separate C3 window with scalar-force weights on fixed42^3.

    This alias operator is a configuration-independent spectral proxy. It
    neither uses atom coordinates nor compensates a scalar-kernel error.
    """
    if P not in (5,6,7) or count<5:
        raise ValueError("dispersion P5/P6/P7 and at least five offline modes required")
    if mesh!=42 or box_nm is None or not np.isfinite(box_nm) or box_nm<=0:
        raise ValueError("fixed cubic mesh42 and explicit positive design box length required")
    if aliases<4:
        raise ValueError("at least four aliases on either side required")
    force_weights=force_alias_weights(scalar,aliases=aliases,box_nm=box_nm)
    q,weights=np.asarray(force_weights["q"]),np.asarray(force_weights["weights"])
    candidates={}
    def obtain(c):
        key=float(c)
        if key not in candidates:
            candidate=_window_candidate(P,key,count,q,weights,aliases)
            xcheck=np.linspace(-1.,1.,513)
            p=np.asarray(candidate["legendre_coefficients"])
            errors=[]
            for derivative in range(4):
                truth=L.legval(xcheck,L.legder(p,derivative))
                check=independent_pswf_eval(xcheck,key,candidate["pswf_coefficients"],derivative)
                errors.append(float(np.max(abs(truth-check))/np.max(abs(truth))))
            candidate["independent_reference_relative_errors"]=errors
            candidate["independent_reference_certified"]=max(errors)<=1e-8
            if not candidate["independent_reference_certified"]:
                candidate["exclusion_reason"]="independent SciPy Fourier-identity derivatives cannot certify source at1e-8; small eigenvalues amplify oracle error"
            candidates[key]=candidate
        return candidates[key]
    for c in bandwidths:
        obtain(c)
    certified=[row for row in candidates.values() if row["independent_reference_certified"]]
    if not certified:
        raise RuntimeError(f"P{P}: no independently certifiable bandwidth candidate")
    selected=min(certified,key=lambda x:x["optimized_objective"])
    if refine and len(bandwidths)>1:
        ordered=sorted(float(c) for c in bandwidths)
        index=ordered.index(selected["c_w"])
        low=ordered[max(0,index-1)]
        high=ordered[min(len(ordered)-1,index+1)]
        if high>low:
            def certified_objective(c):
                row=obtain(c)
                return row["optimized_objective"] if row["independent_reference_certified"] else 1e30
            result=minimize_scalar(certified_objective,
                method="bounded",bounds=(low,high),options=dict(xatol=2e-3,maxiter=24))
            obtain(result.x)
        selected=min((row for row in candidates.values() if row["independent_reference_certified"]),
                     key=lambda x:x["optimized_objective"])
    selected=dict(selected)
    selected["force_alias_optimization"]=dict(mesh=[42,42,42],box_nm=float(box_nm),
        box_source="explicit cubic design box length; no coordinate/error inputs",
        objective="force-weighted scalar Fourier axis aliases",
        weights=force_weights["definition"],gather_alias_derivative=True,
        zero_mode=force_weights["zero_mode"],
        aliases_each_side=aliases,bandwidth_search=[
            dict(c_w=row["c_w"],initial_objective=row["initial_objective"],
                 optimized_objective=row["optimized_objective"],
                 independent_reference_relative_errors=row["independent_reference_relative_errors"],
                 independent_reference_certified=row["independent_reference_certified"],
                 exclusion_reason=row.get("exclusion_reason"))
            for row in sorted(candidates.values(),key=lambda x:x["c_w"])],
        initial_objective=selected["initial_objective"],
        optimized_objective=selected["optimized_objective"],
        physical_accuracy_established=False,
        limitation="leading one-dimensional axis-alias proxy; full-System physical gates remain required")
    return selected


def fit_dispersion_window(window,max_degree=20,tolerance=1e-7):
    """Read-only reuse of verified C3 lane fit, trimming and actual-buffer d1."""
    result=fit_window(window,max_degree=max_degree,tolerance=tolerance)
    result["dispersion_only"]=True
    result["P_C_fixed"]=7
    result["P_disp"]=window["P"]
    return result




def _sha256(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def source_attribution():
    """Original mathematical source identities, independent of local paths."""
    return json.loads(Path(__file__).with_name("source_attribution.json").read_text())["dispersion"]


def coefficient_arrays(record):
    window=record["window_fit"]
    arrays=dict(
        h6_cheb=(record["scalar_fit"]["h6_cheb"],"<f8"),
        hermite_coefficients=(np.asarray(record["hermite"]["coefficients"]).ravel(),"<f8"),
        spread=(np.asarray(window["runtime_float32_coefficients"]).T.ravel(),"<f4"),
        d1=(np.asarray(window["runtime_float32_derivative_coefficients"]["1"]).T.ravel(),"<f4"),
        inv_moduli42=(record["deconvolution"]["42"]["inverse_moduli_float32"],"<f4"),
        fourier_values=(record["fourier_table"]["values"],"<f8"))
    return {name:np.asarray(value,dtype=dtype) for name,(value,dtype) in arrays.items()}


def write_text_coefficients(path,record):
    """Strict counted schema; actual rounded buffers round-trip through text."""
    scalar=record["scalar_fit"];window=record["window_fit"];fourier=record["fourier_table"]
    fields=dict(coefficient_id=record["coefficient_id"],P_disp=record["P_disp"],
        c_s=record["c_s"],c_w=record["c_w"],cutoff_nm=scalar["cutoff_nm"],
        scalar_smoothness=3,window_endpoint_order=3,
        spread_order=window["coefficient_count"],d1_order=window["degree"],
        scalar_h_degree=scalar["degree"],hermite_points=record["hermite"]["intervals"],
        fourier_nodes=fourier["nodes"],fourier_qmax=fourier["qmax"],
        self_value=scalar["self_value"],fourier_zero=fourier["fourier_zero"])
    lines=[SCHEMA]
    for key,value in fields.items():
        lines.append(f"{key} {value:.17g}" if isinstance(value,float) else f"{key} {value}")
    for key,value in coefficient_arrays(record).items():
        lines.append(f"{key} {len(value)} "+" ".join(f"{float(v):.17g}" for v in value))
    Path(path).write_text("\n".join(lines)+"\nend\n")


def _storage_alias_report(fit,scalar,box_nm=None):
    force_weights=force_alias_weights(scalar,aliases=8,box_nm=box_nm)
    q,weights=np.asarray(force_weights["q"]),np.asarray(force_weights["weights"])
    shifts=np.array([j for j in range(-8,9) if j])
    main=fitted_window_fourier(q,fit)
    side=fitted_window_fourier(q[:,None]+2*np.pi*shifts[None,:],fit,quadrature=96)
    return dict(objective=float(np.sum(weights*(side/main[:,None])**2)),
        aliases_each_side=8,minimum_main_response=float(np.min(abs(main))),
        source="actual stored FP32 base polynomial, integrated in FP64",
        physical_accuracy_established=False)


def assemble_record(split,scalar,hermite,fourier,window,fit,oracle_checks=None):
    from .hippo_d6_tables import join_check,gradient_check,independent_integral_check,periodic_cell_check
    if oracle_checks is None:
        oracle_checks=dict(integral=independent_integral_check(scalar),periodic=periodic_cell_check(scalar))
    deconv=window_deconvolution(fit,meshes=(42,))
    for row in deconv.values():
        actual=np.asarray(row["inverse_moduli"],np.float32)
        row["inverse_moduli_float32"]=actual.tolist()
        row["storage_dtype"]="float32"
        row["float32_relative_rounding_error"]=float(
            np.max(abs(actual-np.asarray(row["inverse_moduli"]))/row["inverse_moduli"]))
    joins=join_check(hermite);gradient=gradient_check(hermite)
    minimum_side=float(np.sqrt(3)*np.pi*scalar["cutoff_nm"]*42/fourier["qmax"])
    checks=dict(
        independent_adaptive_integral=oracle_checks["integral"]["passed"],
        independent_periodic_cell=oracle_checks["periodic"]["passed"],
        physical_origin=abs(split["w_origin"]-1)<=1e-10,
        source_cutoff=max(abs(v) for v in split["g_cutoff_jets"])<=1e-10,
        independent_scalar_oracle=max(split["independent_h6_relative_errors"])<=1e-8,
        scalar_value_first_derivative=max(scalar["relative_errors"][:2])<=1e-7,
        scalar_cutoff_jets=max(abs(v) for v in scalar["cutoff_jet_residuals"])<=1e-10,
        hermite_representation=hermite["global_comparison"]["passed"],
        hermite_c3_joins=joins["passed"],energy_gradient=gradient["passed"],
        compact_fourier_quadrature=fourier["quadrature_absolute_difference"]/abs(fourier["fourier_zero"])<=1e-10,
        compact_fourier_interpolation=fourier["interpolation_check"]["passed"],
        hermite_fourier_discrepancy=fourier["hermite_to_global_transform_relative_bound"]<=1e-10,
        positive_fourier_coverage=fourier["qmax"]>0,
        source_window_normalization=abs(window["integral"]-1)<=1e-10,
        source_window_endpoint=max(abs(v) for v in window["endpoint_jets"])<=1e-9,
        independent_window_oracle=window["independent_reference_certified"],
        window_fit=max(fit["fp64_relative_errors"])<=1e-7,
        window_float32_rounding=max(fit["fp32_relative_errors"]+fit["fp32_fma_relative_errors"])<=1e-6,
        window_float32_joins=max(fit["fp32_outer_endpoint_relative_errors"]+
                                 fit["fp32_adjacent_join_relative_errors"])<=1e-6,
        window_float32_integral=fit["fp32_integral_absolute_error"]<=1e-6,
        deconvolution_quadrature=deconv["42"]["quadrature_absolute_difference"]<=1e-12,
        deconvolution_float32=deconv["42"]["float32_relative_rounding_error"]<=1e-7)
    checks={key:bool(value) for key,value in checks.items()}
    record=dict(format=SCHEMA,P_disp=window["P"],P_C_fixed=7,
        c_s=split["c_s"],c_w=window["c_w"],scalar_smoothness=3,window_endpoint_order=3,
        split=split,scalar_fit=scalar,hermite=hermite,fourier_table=fourier,
        window=window,window_fit=fit,deconvolution=deconv,
        hermite_joins=joins,energy_gradient_check=gradient,
        independent_integral_check=oracle_checks["integral"],periodic_cell_check=oracle_checks["periodic"],
        actual_window_force_alias=_storage_alias_report(fit,scalar,window["force_alias_optimization"]["box_nm"]),
        fourier_coverage=dict(qmax=fourier["qmax"],mesh=[42,42,42],
            minimum_cubic_box_side_nm=minimum_side,
            coverage_policy="all eight reciprocal FFT corners checked at each force evaluation"),
        source_attribution=source_attribution(),
        simulation_validation="not established by CPU coefficient checks",
        GPU_executed=False,
        cpu_integrity=dict(checks=checks,admissible=all(checks.values()),
            backend_cpu_admissibility={"global":bool(all(checks.values())),"hermite":bool(all(checks.values()))},
            scalar_representation_tolerance=1e-7,window_fp32_rounding_budget=1e-6,
            physical_accuracy_gate="all calibration/heldout total-force,affected-force,dipole RRMS<=1e-4",
            physical_accuracy_established=False))
    record["array_hashes"]={name:dict(sha256=hashlib.sha256(value.tobytes()).hexdigest(),
        dtype=str(value.dtype),count=len(value),byte_count=value.nbytes)
        for name,value in coefficient_arrays(record).items()}
    record["coefficient_id"]=hashlib.sha256(json.dumps(record,sort_keys=True,
        allow_nan=False,separators=(",",":")).encode()).hexdigest()
    return record


def generate(output,cutoff_nm=.7,box_nm=None):
    if not math.isfinite(cutoff_nm) or cutoff_nm != .7:
        raise ValueError("C3 coefficient preparation supports the fixed 0.7 nm cutoff")
    from .hippo_d6_tables import build_hermite,build_fourier_table,independent_integral_check,periodic_cell_check
    output=Path(output).resolve()
    output.mkdir(parents=True,exist_ok=True)
    split=design_split()
    scalar=fit_scalar(split,cutoff_nm=cutoff_nm)
    hermite=build_hermite(scalar,intervals=4096)
    fourier=build_fourier_table(scalar,nodes=4096,qmax=32.,hermite=hermite)
    oracle_checks=dict(integral=independent_integral_check(scalar),periodic=periodic_cell_check(scalar))
    candidates={};files={};summaries={}
    for P in (5,6,7):
        window=design_window(P,scalar=scalar,box_nm=box_nm)
        fit=fit_dispersion_window(window)
        record=assemble_record(split,scalar,hermite,fourier,window,fit,oracle_checks=oracle_checks)
        jp,tp=output/f"P{P}.json",output/f"P{P}.txt"
        jp.write_text(json.dumps(record,indent=2,allow_nan=False)+"\n")
        write_text_coefficients(tp,record)
        for path in (jp,tp):
            files[str(path)]=_sha256(path)
        row=dict(P_disp=P,P_C_fixed=7,mesh=[42,42,42],coefficient_id=record["coefficient_id"],
            coefficient_json_path=str(jp),coefficient_text_path=str(tp),
            coefficient_json_sha256=files[str(jp)],coefficient_text_sha256=files[str(tp)],
            scalar_h_degree=scalar["degree"],window_degree=fit["degree"],
            c_s=split["c_s"],c_w=window["c_w"],
            admissible=record["cpu_integrity"]["admissible"],
            backend_cpu_admissibility=record["cpu_integrity"]["backend_cpu_admissibility"],
            cpu_integrity=record["cpu_integrity"],array_hashes=record["array_hashes"])
        candidates[str(P)]=row
        summaries[str(P)]=dict(c_w=window["c_w"],basis_count=window["basis_count"],
            degree=fit["degree"],fp64_relative_errors=fit["fp64_relative_errors"],
            fp32_relative_errors=fit["fp32_relative_errors"],
            fp32_fma_relative_errors=fit["fp32_fma_relative_errors"],
            source_alias_objective=window["force_alias_optimization"]["optimized_objective"],
            actual_storage_alias_objective=record["actual_window_force_alias"]["objective"],
            admissible=row["admissible"])
    summary=dict(format=SCHEMA,status="cpu_prepared_unfrozen",
        scalar_basis_count=split["basis_count"],scalar_h_degree=scalar["degree"],
        scalar_relative_errors=scalar["relative_errors"],
        scalar_cutoff_jet_residuals=scalar["cutoff_jet_residuals"],
        self_value=scalar["self_value"],fourier_zero=fourier["fourier_zero"],
        hermite_intervals=hermite["intervals"],hermite_joins=record["hermite_joins"],
        fourier_nodes=fourier["nodes"],fourier_qmax=fourier["qmax"],
        fourier_interpolation=fourier["interpolation_check"],windows=summaries,
        independent_integral_check=oracle_checks["integral"],periodic_cell_check=oracle_checks["periodic"],
        split_force_tail_optimization=split["force_tail_optimization"],
        simulation_validation="not established by CPU coefficient checks",
        GPU_executed=False,
        limitations=["C3 cutoff jets and value/d1 accuracy certified; d2/d3 errors are reported separately",
                     "Stored FP32 windows have measured endpoint/join rounding residuals",
                     "Window objective is a spectral alias proxy, not full-System physical qualification",
                     "Finite split-tail objective q14.471..128 does not certify every omitted reciprocal mode",
                     "Global scalar transformed; uniform Hermite discrepancy is explicitly bounded",
                     "No GPU execution or NVE/NPT qualification"])
    sp=output/"summary.json"
    sp.write_text(json.dumps(summary,indent=2,allow_nan=False)+"\n")
    files[str(sp)]=_sha256(sp)
    manifest=dict(format=SCHEMA,status="cpu_prepared_unfrozen",candidates=candidates,
        files_sha256=files,source_attribution=source_attribution(),
        generator_path=str(Path(__file__).resolve()),generator_sha256=_sha256(__file__),
        P_C_fixed=7,mesh=[42,42,42],GPU_executed=False,
        simulation_validation="not established by CPU coefficient checks")
    (output/"manifest.json").write_text(json.dumps(manifest,indent=2,allow_nan=False)+"\n")
    return manifest


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output",type=Path,default=Path("hippo_c3_coefficients/dispersion"))
    parser.add_argument("--cutoff-nm",type=float,default=.7)
    parser.add_argument("--box-nm",type=float,required=True,help="positive cubic design box length")
    args=parser.parse_args()
    result=generate(args.output,args.cutoff_nm,args.box_nm)
    print(json.dumps(dict(status=result["status"],candidates={P:{
        key:row[key] for key in ("admissible","scalar_h_degree","window_degree","c_w","coefficient_id")}
        for P,row in result["candidates"].items()}),indent=2))


if __name__=="__main__":
    main()
