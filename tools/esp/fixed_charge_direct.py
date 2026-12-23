"""Audit or refit the fixed-charge direct-space potentials against the released scalars.

The gradient dH/dz is fitted in u=(1-z)(1+alpha*z), with z=(r/rc)^2.
The potential is its analytic integral. Refit with --output PATH (SciPy required); running
without arguments checks the embedded coefficients using only NumPy.
"""
import argparse
from math import prod
from pathlib import Path

import numpy as np
from numpy.polynomial import Chebyshev, Polynomial


DIRECTORY = Path(__file__).resolve().parent


def read_fields(path, names):
    fields = {}
    for line in path.read_text().splitlines():
        if not line or line.split(None, 1)[0] not in names:
            continue
        name, size, *values = line.split()
        if int(size) != len(values):
            raise ValueError(f"Incorrect number of coefficients for {name} in {path}")
        fields[name] = np.array(values, dtype=float)
    if fields.keys() != set(names):
        raise ValueError(f"Missing coefficient fields in {path}")
    return fields


def maximum(poly):
    roots = poly.deriv().roots()
    points = [-1.0, 1.0, *(x.real for x in roots if abs(x.imag) < 1e-8 and -1 < x.real < 1)]
    return max(abs(poly(np.asarray(points))))


def lower_degree_curvature_bound(reference, alpha, degree):
    """Curvature error lower bound for a gradient of the given degree in this map."""
    # Alternating Lobatto weights annihilate every polynomial of degree < degree.
    # Apply them to H''(z)/u'(z), which would be G'(u) for an exactly fitting G.
    i = np.arange(degree+1)
    u = (1+np.cos(i*np.pi/degree))/2
    z = 2*(1-u)/(1-alpha+np.sqrt((1-alpha)**2+4*alpha*(1-u)))
    weights = (-1.0)**i/(alpha-1-2*alpha*z)
    weights[[0, -1]] *= 0.5
    curvature = 4*reference.deriv(2)
    return abs(weights@curvature(2*z-1))/(sum(abs(weights))*maximum(curvature))


def check_radial_pair(g, alpha, order, z, gradient, potential, exponent):
    """Check both endpoint constraints after casting only the residual coefficients to float."""
    s = Polynomial([0, 1])
    exact_g = Polynomial(g)(s*(1+alpha-alpha*s))
    exact_h = 1-exact_g.integ(lbnd=0)
    # Coefficients of (1-s)^(-exponent) and its z derivative at the cutoff.
    bare_h = [1.0]
    for j in range(1, order+1):
        bare_h.append(bare_h[-1]*(exponent+j-1)/j)
    bare_g = [-j*bare_h[j] for j in range(1, order+1)]
    for polynomial, bare, expected in ((exact_g, bare_g, gradient), (exact_h, bare_h, potential)):
        n = len(bare)
        np.testing.assert_allclose(polynomial.coef[:n], bare, rtol=1e-12, atol=1e-11)
        tail = polynomial.coef[n:]
        anchor = sum(tail)
        residual = -np.cumsum(tail[:0:-1])[::-1]
        for coefficients, tolerance in ((residual, 1e-10), (residual.astype(np.float32), 1e-7)):
            result = Polynomial(bare)+s**n*(anchor+(1-s)*Polynomial(coefficients.astype(float)))
            np.testing.assert_array_equal(result.coef[:n], bare)
            np.testing.assert_allclose(result(1), polynomial(1), rtol=0, atol=1e-10)
            assert maximum(result(1-z)-expected) < tolerance*maximum(expected)


def fit_hopper_pair(g, alpha, order, exponent):
    """Transform the same radial gradient to t=s+beta*s^2 and fit its shared value residual."""
    s = Polynomial([0, 1])
    original = Polynomial(g)(s*(1+alpha-alpha*s))
    bare = np.array([1.0, exponent, exponent*(exponent+1)/2, exponent*(exponent+1)*(exponent+2)/6])[:order+1]
    bare_gradient = -np.arange(1, order+1)*bare[1:]
    original.coef[:order] = bare_gradient
    potential = 1-original.integ()

    # The dyadic beta makes the first three cutoff coefficients exactly representable
    # after converting from powers of s to powers of t. Correct the small map change.
    beta = round(-alpha/(1+alpha)*2**20)/2**20
    t = s*(1+beta*s)
    mapped = g*(1+alpha)**np.arange(len(g))
    mapped[:2] = bare_gradient[:2]
    if order == 3:
        mapped[2] = bare_gradient[2]-beta*mapped[1]
    delta = original-Polynomial(mapped)(t)
    tail = Polynomial(delta.coef[order:])
    count = len(mapped)-order
    nodes = (1+beta)*(1+np.cos((np.arange(count)+0.5)*np.pi/count))/2
    radii = 2*nodes/(1+np.sqrt(1+4*beta*nodes))
    correction = Chebyshev.fit(nodes, tail(radii)/(1+beta*radii)**order, count-1, domain=[0, 1+beta])
    mapped[order:] += correction.convert(kind=Polynomial).coef
    mapped = mapped.astype(np.float32).astype(float)

    # H = Taylor_p(s) + s^(p+1)*(anchor + (1-s)*R). Approximate R using
    # a suffix of the force Horner series that is already available on device.
    residual = Polynomial(-np.cumsum(potential.coef[:order+1:-1])[::-1])
    shared = Polynomial(mapped[order+2:])(t)
    degrees = {(2, 0.5): (2, 3), (2, 3.0): (1, 4), (3, 0.5): (2, 2), (3, 3.0): (0, 5)}
    offset_degree, scale_degree = degrees[order, exponent]
    x = (1+np.cos((np.arange(96)+0.5)*np.pi/96))/2
    weights = x**(order+1)*(1-x)+0.006
    basis = [Chebyshev.basis(i, domain=[0, 1]).convert(kind=Polynomial)
             for i in range(max(offset_degree, scale_degree)+1)]
    columns = basis[:offset_degree+1]+[term*shared for term in basis[:scale_degree+1]]
    matrix = np.column_stack([term(x) for term in columns])
    coeff = np.linalg.lstsq(matrix*weights[:, None], residual(x)*weights, rcond=1e-13)[0]
    offset = sum(value*term for value, term in zip(coeff[:offset_degree+1], basis))
    scale = sum(value*term for value, term in zip(coeff[offset_degree+1:], basis))
    return beta, mapped, offset.coef.astype(np.float32).astype(float), scale.coef.astype(np.float32).astype(float)


def check_hopper_pair(beta, mapped, offset, scale, order, exponent, z, gradient, potential, origin):
    s = 1-z
    t = s+beta*s*s
    force = Polynomial(mapped)(t)
    shared = Polynomial(mapped[order+2:])(t)
    residual = Polynomial(offset)(s)+Polynomial(scale)(s)*shared
    bare = [1.0]
    for i in range(1, order+1):
        bare.append(bare[-1]*(exponent+i-1)/i)
    value = origin-sum(bare)+z*residual
    for coefficient in reversed(bare):
        value = s*value+coefficient
    # Compare in the Chebyshev basis over the closed interval, including after
    # FP32 coefficient rounding. The sum of absolute coefficients bounds the peak.
    relative = lambda error, reference: sum(abs(error.coef))/maximum(reference)
    assert relative(force-gradient, gradient) < 1e-7
    assert relative(force.deriv()-gradient.deriv(), gradient.deriv()) < 2e-7
    assert relative(value-potential, potential) < 1e-8
    assert relative(2*value.deriv()-gradient, gradient) < 1e-7
    np.testing.assert_allclose(value(-1), origin, rtol=0, atol=2e-12)
    radii = Polynomial([0, 1])
    cutoff_gradient = Polynomial(mapped)(radii+beta*radii**2)
    np.testing.assert_array_equal(cutoff_gradient.coef[:order], -np.arange(1, order+1)*np.array(bare[1:]))
    for j in range(order+1):
        np.testing.assert_allclose(value.deriv(j)(1), potential.deriv(j)(1), rtol=0, atol=2e-10)



def refit(reference, coordinate, degree, continuity):
    from scipy.linalg import null_space
    from scipy.optimize import linprog

    # Use a Chebyshev basis during fitting. Both domain endpoints have good conditioning.
    gradients = [Chebyshev.basis(j)(1-2*coordinate) for j in range(degree+1)]
    # dz/dt=1/2. Anchor the potential at the released self value H(0).
    basis = [gradient.integ(lbnd=-1)*0.5 for gradient in gradients]
    origin = reference(-1)
    nodes = np.cos(np.arange(73)*np.pi/72)
    design = []
    targets = []
    constraints = []
    endpoints = []
    for order in range(continuity+1):
        deriv = reference.deriv(order)
        columns = [poly.deriv(order) for poly in basis]
        constraints.append([poly(1) for poly in columns])
        offset = origin if order == 0 else 0
        endpoints.append(deriv(1)-offset)
        if order <= 2:
            scale = maximum(deriv)
            design.append(np.column_stack([poly(nodes) for poly in columns])/scale)
            targets.extend((deriv(nodes)-offset)/scale)

    eq = np.array(constraints)
    scale = np.linalg.norm(eq, axis=1)
    eq = eq/scale[:, None]
    particular = np.linalg.lstsq(eq, endpoints/scale, rcond=None)[0]
    free = null_space(eq)
    matrix = np.vstack(design)
    reduced = matrix@free
    particular += free@np.linalg.lstsq(reduced, targets-matrix@particular, rcond=None)[0]
    residual = targets-matrix@particular
    rescale = max(abs(residual))
    inequalities = np.column_stack((np.vstack((reduced, -reduced)), -np.ones(2*len(targets))))
    result = linprog([0]*free.shape[1]+[1], A_ub=inequalities, b_ub=np.r_[residual, -residual]/rescale,
                     bounds=[(None, None)]*free.shape[1]+[(0, None)], method="highs")
    if not result.success:
        raise RuntimeError(result.message)
    fitted = Chebyshev(particular+free@(rescale*result.x[:-1])).convert(kind=Polynomial)
    return fitted(Polynomial([1, -2])).coef


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, help="refit with the stored coordinate maps and write the new fields")
    parser.add_argument("--input", type=Path, default=DIRECTORY/"fixed_charge_direct.txt")
    args = parser.parse_args()
    fields = read_fields(args.input, [f"c{p}_{key}" for p in (2, 3) for key in ("alpha", "charge", "dispersion")])
    pair_names = [f"c{p}_pair_beta" for p in (2, 3)]
    pair_names += [f"c{p}_{channel}_{field}" for p in (2, 3) for channel in ("charge", "dispersion")
                   for field in ("pair_gradient", "value_offset", "value_scale")]
    # Earlier inputs contain only the original gradients or their separate value residuals.
    has_pairs = any(line.split() and line.split()[0] in pair_names for line in args.input.read_text().splitlines())
    stored = read_fields(args.input, pair_names) if has_pairs else {}
    c2 = read_fields(DIRECTORY/"fixed_charge_c2.txt", ("far_h_cheb", "h6_cheb"))
    hippo = DIRECTORY/"hippo_c3"/"coefficients"
    refs = {2: (c2["far_h_cheb"], c2["h6_cheb"]),
            3: (read_fields(hippo/"coulomb-P7.txt", ["far_h_cheb"])["far_h_cheb"],
                read_fields(hippo/"dispersion-P5.txt", ["h6_cheb"])["h6_cheb"])}
    # Audit in the native Chebyshev coordinate t to avoid expanding a high-degree power series in z.
    z = Chebyshev([0.5, 0.5])
    for order, channels in refs.items():
        prefix = f"c{order}_"
        alpha, = fields[prefix+"alpha"]
        assert -1 < alpha < 0
        coordinate = (1-z)*(1+alpha*z)
        np.testing.assert_allclose([coordinate(-1), coordinate(1)], [1, 0], rtol=0, atol=2e-14)
        slope = coordinate.deriv()
        critical = [x.real for x in slope.deriv().roots() if abs(x.imag) < 1e-8 and -1 < x.real < 1]
        assert max(slope(np.array([-1, 1, *critical]))) < 0
        for name, exponent, coefficients in zip(("charge", "dispersion"), (0.5, 3.0), channels):
            key = prefix+name
            reference = Chebyshev(coefficients)
            assert len(fields[key]) == (9 if order == 2 else 10)
            if args.output:
                fields[key] = refit(reference, coordinate, len(fields[key])-1, order)
            gradient = Polynomial(fields[key])(coordinate)
            potential = gradient.integ(lbnd=1)*0.5+1
            # Check the same compact primitive evaluated on the device independently
            # against the integral in t, including its analytical derivative.
            q = np.zeros(len(fields[key])+1)
            for k in reversed(range(len(fields[key]))):
                q[k] = ((1+alpha)**2*(k+1)*q[k+1]-fields[key][k])/(2*alpha*(2*k+1))
            du = alpha-1-2*alpha*z
            compact = 1+2*alpha*(1-z)*q[0]+du*coordinate*Polynomial(q[1:-1])(coordinate)
            assert maximum(compact-potential) < 1e-10
            assert maximum(2*compact.deriv()-gradient) < 1e-10
            # Round the correction coefficients as in CUDA. Its multiplicity
            # at u=0 preserves the cutoff derivatives in mixed precision.
            g = fields[key]
            beta, mapped, offset, scale = fit_hopper_pair(g, alpha, order, exponent)
            updates = {prefix+"pair_beta": [beta], key+"_pair_gradient": mapped,
                       key+"_value_offset": offset, key+"_value_scale": scale}
            if stored and not args.output:
                for field, value in updates.items():
                    np.testing.assert_allclose(stored[field], value, rtol=2e-7, atol=1e-12)
                mapped, offset, scale = (stored[key+suffix] for suffix in ("_pair_gradient", "_value_offset", "_value_scale"))
                beta, = stored[prefix+"pair_beta"]
            fields.update(updates)
            check_hopper_pair(beta, mapped, offset, scale, order, exponent, z, gradient, potential, reference(-1))
            check_radial_pair(g, alpha, order, z, gradient, potential, exponent)
            tails = -np.cumsum(g[:order:-1])[::-1]
            rounded = Polynomial(tails.astype(np.float32).astype(float))
            mixed = (Polynomial(g[:order])(coordinate) +
                     coordinate**order*(sum(g[order:])+(1-coordinate)*rounded(coordinate)))
            np.testing.assert_allclose((mixed-gradient)(-1), 0, rtol=0, atol=2e-10)
            for j in range(order):
                np.testing.assert_allclose((mixed-gradient).deriv(j)(1), 0, rtol=0, atol=2e-10)
            error = potential-reference
            np.testing.assert_allclose(error(-1), 0, rtol=0, atol=1e-10)
            for j in range(order+1):
                # At t=1 compare directly to the bare z^(-exponent) interaction.
                bare = (-0.5)**j*prod(exponent+i for i in range(j))
                np.testing.assert_allclose(potential.deriv(j)(1), bare, rtol=0, atol=2e-10)
            relative = [maximum(error.deriv(j))/maximum(reference.deriv(j)) for j in range(3)]
            print(f"{key} peak-normalized value, gradient, curvature errors", *relative)
            assert max(relative) < 1e-7
            bound = lower_degree_curvature_bound(reference, alpha, len(g)-2)
            print(f"{key} curvature error lower bound one degree below", bound)
            assert bound > 1e-7
    if args.output:
        with args.output.open("w") as stream:
            for key, values in fields.items():
                print(key, len(values), *(f"{x:.17g}" for x in values), file=stream)


if __name__ == "__main__":
    main()
