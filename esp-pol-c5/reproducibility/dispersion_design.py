"""Rebuild the C5 inverse-sixth kernel for H-21k from its scalar design.

The geometric definitions and thresholds follow the project files listed
in reproducibility/ANALYSIS_NOTES.md. This module is independent of the CUDA build.
"""
import math
from pathlib import Path
from functools import lru_cache
import numpy as np
from numpy.polynomial import chebyshev as C, polynomial as Q, legendre as L
from scipy.linalg import eigh_tridiagonal
from scipy.special import pro_ang1, roots_genlaguerre, sici

lg = L
CUT_JET = np.array([1., -3., 12., -60., 360., -2520.])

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
    """Cancel the constant, quadratic and quartic terms before evaluation."""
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

def independent_h6(z, split, derivative=0):
    """SciPy PSWF Fourier-identity moments, regular at the origin.

    This does not subtract an approximate w(0) from unity or divide by x^6.
    Taylor moments are accumulated in long double through x^100. This is
    independent of the source Legendre eigensystem/power conversion.
    """
    if derivative not in range(4):
        raise ValueError("independent H6 derivative must be 0..3")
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

def compact_fourier(q, scalar, cutoff_nm=None, quadrature=256):
    """True 3D radial FT of retained H6 inside and r^-6 outside, in nm^-3."""
    rc=scalar["cutoff_nm"] if cutoff_nm is None else float(cutoff_nm)
    if not math.isfinite(rc) or rc<=0:
        raise ValueError("positive finite cutoff required")
    q=np.asarray(q,float)
    if np.any(~np.isfinite(q)):
        raise ValueError("finite Fourier arguments required")
    x,w=_quadrature(quadrature)
    smooth=scalar_eval(x*x,scalar)
    flat=np.abs(q).ravel()
    result=np.empty(flat.shape)
    for start in range(0,len(flat),1024):
        subset=flat[start:start+1024]
        interior=np.sinc(subset[:,None]*x[None,:]/np.pi)@(w*x*x*smooth)
        result[start:start+1024]=4*np.pi/rc**3*(interior+_exterior_transform(subset))
    return result.reshape(q.shape)

def design_s6(cs=14.471, count=8):
    """Optimize the compact transform subject to the C5 cutoff constraints."""
    if count < 7:
        raise ValueError("S6 C5 needs at least seven even PSWF modes")
    basis = pswf_basis(cs, count)
    endpoint = [lg.legval(1., lg.legder(basis.T, order)) for order in range(8)]
    rows = [lg.legval(0., basis.T)]
    for j in range(6):
        rows.append(((j-2)*(j-4)*endpoint[j] + (2*j-5)*endpoint[j+1] + endpoint[j+2])/8)
    constraints = np.stack(rows)
    target = np.r_[1., np.zeros(6)]
    point, null, scaled, rhs = _affine(constraints, target)
    q = np.linspace(cs, 128., 1025)
    quadrature = np.full(len(q), (q[-1]-q[0])/(len(q)-1))
    quadrature[[0, -1]] *= .5
    operator = (np.sqrt(quadrature)*q**2)[:, None]*_compact_basis(q, basis)
    initial_tail = float(np.linalg.norm(operator@point)**2)
    ridge = 1e-7*np.linalg.norm(operator, 2)
    reduced = np.vstack((operator@null, ridge*null))
    objective = -np.r_[operator@point, ridge*point]
    point += null@np.linalg.lstsq(reduced, objective, rcond=None)[0]
    point += np.linalg.lstsq(scaled, rhs-scaled@point, rcond=None)[0]
    residual = constraints@point-target
    if not np.isfinite(residual).all() or max(abs(residual)) > 1e-8:
        raise ValueError("S6 C5 cutoff constraints did not converge")
    return {
        "c_s": cs,
        "basis_count": count,
        "scalar_smoothness": 5,
        "constraint_rank": int(np.linalg.matrix_rank(scaled)),
        "pswf_coefficients": point.tolist(),
        "legendre_coefficients": (point@basis).tolist(),
        "origin_residual": float(residual[0]),
        "cutoff_residuals": residual[1:].tolist(),
        "tail_q_range": [cs, 128.],
        "feasible_tail_energy": initial_tail,
        "optimized_tail_energy": float(np.linalg.norm(operator@point)**2),
    }

def fit_s6(split, cutoff_nm=.7):
    """Fit one scalar and differentiate it for all six cutoff jets."""
    train = np.cos(np.pi*(np.arange(256)+.5)/256)
    samples = _source_h6((train+1)/2, split)
    grid = np.linspace(0., 1., 2049)
    truth = [_source_h6(grid, split, order) for order in range(6)]
    peak = [max(abs(row)) for row in truth]
    independent = [
        float(max(abs(independent_h6(grid, split, order)-truth[order]))/peak[order])
        for order in range(4)
    ]
    if max(independent) > 1e-8:
        raise ValueError("independent PSWF dispersion evaluation disagrees")
    for degree in range(8, 37):
        h = _constrained_cheb_fit(
            train, samples, degree, [1.]*6, list(range(6)), CUT_JET/2.**np.arange(6),
        )
        scalar = {"h6_cheb": h.tolist(), "cutoff_nm": cutoff_nm, "degree": degree,
                  "scalar_smoothness": 5}
        errors = [
            float(max(abs(scalar_eval(grid, scalar, order)-row))/scale)
            for order, (row, scale) in enumerate(zip(truth, peak))
        ]
        cutoff = [float(scalar_eval(1., scalar, j)-target) for j, target in enumerate(CUT_JET)]
        if max(errors) <= 1e-7 and max(abs(np.asarray(cutoff))) < 1e-9:
            return {
                **scalar,
                "cutoff_residuals": cutoff,
                "relative_errors": errors,
                "independent_relative_errors": independent,
                "self_value": float(scalar_eval(0., scalar)/cutoff_nm**6),
                "fourier_zero": float(compact_fourier(np.array([0.]), scalar)[0]),
            }
    raise ValueError("C5 dispersion scalar did not meet fit and cutoff tolerances")

def reproduce():
    """Generate the retained H-21k design without any fitted polynomial input."""
    split = design_s6(11.5, 7)
    assert split["constraint_rank"] == 7
    fit = fit_s6(split, cutoff_nm=0.7)
    assert fit["degree"] == 15
    return split, fit


def check():
    # Only now open the measured profile for comparison.
    split, fit = reproduce()
    root = Path(__file__).resolve().parent / "source_data" / "c5" / "profiles"
    path = root / "H21-C5-D6-N42-cs11.5-B96.profile"
    rows = {}
    with path.open() as stream:
        for line in stream:
            parts = line.split(maxsplit=1)
            if len(parts)==2 and parts[0] in {"h6_cheb","self_value","fourier_zero","c_s","cutoff_nm"}:
                rows[parts[0]] = np.fromstring(parts[1], sep=" ")
    n, *stored = rows["h6_cheb"]
    assert n == len(stored) == 16
    assert rows["c_s"].item() == split["c_s"] and rows["cutoff_nm"].item() == fit["cutoff_nm"]
    diff = np.max(np.abs(np.asarray(fit["h6_cheb"]) - stored))
    assert diff < 1.e-9, diff
    q = np.linspace(0., 1., 2049)
    ref = dict(h6_cheb=stored, cutoff_nm=0.7)
    for kernel in [fit, ref]:
        for j, target in enumerate(CUT_JET):
            reconstructed = scalar_eval(q, kernel, j)
            source = _source_h6(q, split, j)
            assert max(abs(reconstructed-source)) <= 1.e-7*max(abs(source))
            assert abs(scalar_eval(1., kernel, j)-target) < 1.e-9
        np.testing.assert_allclose(scalar_eval(0., kernel)/.7**6,
                                   rows["self_value"].item(), rtol=1.e-10, atol=0)
        np.testing.assert_allclose(compact_fourier([0.],kernel)[0],
                                   rows["fourier_zero"].item(), rtol=1.e-10, atol=0)
    print("L2-normalized weights (positive at zero)", split["pswf_coefficients"])
    print("Seven-mode constraint residuals", split["origin_residual"], split["cutoff_residuals"])
    print("Reconstructed h6_cheb", fit["h6_cheb"])
    print("Maximum absolute coefficient deviation", diff)
    print("Maximum absolute endpoint residual", max(abs(np.array(fit["cutoff_residuals"]))))
    print("Peak-normalized errors by derivative order", fit["relative_errors"])
    print("Independent errors (orders 0 through 3)",fit["independent_relative_errors"])
    print("Self value and zero mode", fit["self_value"], fit["fourier_zero"])


if __name__ == "__main__":
    check()
