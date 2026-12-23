"""Generate and audit five-point assignment windows for the fixed-charge ESP profiles.

Three polynomials describe the central grid cell and its two positive neighbors.
Reflection gives the negative cells. The fit enforces a partition of unity at
every grid offset, C2 or C3 joins between cells, and vanishing endpoint jets.
Within these constraints it minimizes derivative aliasing weighted by the
profile's reciprocal Coulomb split. The physical splitting is fixed.
"""
import argparse
from pathlib import Path

import numpy as np
from numpy.polynomial import Polynomial, chebyshev as C

HERE = Path(__file__).resolve().parent
# Polynomial degree per grid cell and mesh density used in the spectral fit.
FIT = {2: (8, 7.0), 3: (5, 8.0)}


def coulomb_spectrum(order):
    file = HERE/("fixed_charge_c2.txt" if order == 2 else "hippo_c3/coefficients/coulomb-P7.txt")
    values = next(line.split()[2:] for line in file.read_text().splitlines() if line.startswith("split_cheb "))
    return np.array(values, dtype=float)


def fit(order):
    from scipy.linalg import null_space

    degree, density = FIT[order]
    basis = [(lane, j) for lane in range(3) for j in range(degree+1) if lane or j%2 == 0]

    def evaluate(lane, x, derivative=0):
        columns = [C.chebval(2*x, C.chebder([0]*j+[1.], derivative, scl=2))*(center == abs(lane))
                   for center, j in basis]
        values = np.array(columns).T
        return values*np.array([(-1.)**j for _, j in basis]) if lane < 0 else values

    constraints, targets = [], []
    for derivative in range(order+1):
        constraints.append(evaluate(2, 0.5, derivative))
        targets.append(0)
        for lane in (0, 1):
            constraints.append(evaluate(lane, 0.5, derivative)-evaluate(lane+1, -0.5, derivative))
            targets.append(0)
    for j in range(0, degree+1, 2):
        constraints.append([(1 if lane == 0 else 2) if i == j else 0 for lane, i in basis])
        targets.append(float(j == 0))
    norm = np.linalg.norm(constraints, axis=1)
    constraints = np.array(constraints)/norm[:, None]
    particular = np.linalg.lstsq(constraints, np.array(targets)/norm, rcond=1e-13)[0]
    free = null_space(constraints, rcond=2e-13)

    x, weights = np.polynomial.legendre.leggauss(90)
    x, weights = x/2, weights/2
    positions = np.concatenate([lane+x for lane in range(-2, 3)])
    quad = np.vstack([evaluate(lane, x)*weights[:, None] for lane in range(-2, 3)])
    omega = np.linspace(0, np.pi, 82)
    replicas = omega[:, None]+2*np.pi*np.r_[np.arange(-10, 0), np.arange(1, 11)]
    base = np.cos(omega[:, None]*positions)@quad
    aliases = (np.cos(replicas.ravel()[:, None]*positions)@quad).reshape(len(omega), 20, -1)
    aliases *= replicas[:, :, None]  # Analytic force interpolation differentiates the window.
    q = density*omega
    split = np.maximum(0, C.chebval(2*(q/14.471)**2-1, coulomb_spectrum(order)))
    spectral_weight = np.where(q < 14.471, split/np.sqrt(1+0.06*q*q), 0)
    response = np.sinc(omega/(2*np.pi))**5
    for _ in range(4):
        objective = aliases*(spectral_weight/np.maximum(0.1, response))[:, None, None]
        matrix = objective.reshape(-1, len(basis))
        coeff = particular+free@np.linalg.lstsq(matrix@free, -matrix@particular, rcond=1e-12)[0]
        response = base@coeff

    # Convert to CUDA's degree-major powers of the centered within-cell coordinate.
    lanes = np.zeros((5, degree+1))
    for (center, j), value in zip(basis, coeff):
        lanes[2-center, j] = value
        lanes[2+center, j] = value*(-1)**j
    power = np.zeros_like(lanes)
    for lane, row in enumerate(lanes):
        values = C.cheb2poly(row)
        power[lane, :len(values)] = values*2.**np.arange(len(values))
    return power.astype(np.float32).T.ravel().astype(float)


def audit(flat, order):
    rows = [Polynomial(row) for row in flat.reshape(-1, 5).T]
    points = np.linspace(-0.5, 0.5, 257)
    values = np.array([row(points) for row in rows])
    np.testing.assert_allclose(values, values[::-1, ::-1], rtol=0, atol=2e-7)
    np.testing.assert_allclose(values.sum(axis=0), 1, rtol=0, atol=2e-7)
    for j in range(order+1):
        derivatives = [row.deriv(j) for row in rows]
        peak = max(np.max(abs(f(points))) for f in derivatives)
        joins = [derivatives[i](0.5)-derivatives[i-1](-0.5) for i in range(1, 5)]
        assert max(abs(np.array([derivatives[0](0.5), derivatives[-1](-0.5), *joins]))) < 2e-7*peak
    # The actual deconvolution divides by the squared transform of these same rounded weights.
    x, weights = np.polynomial.legendre.leggauss(32)
    omega = np.linspace(0, np.pi, 129)
    response = sum(np.cos(omega[:, None]*(x/2+2-i))@(weights*f(x/2)/2) for i, f in enumerate(rows))
    assert np.min(response) > 0.04
    print(f"C{order} P5 degree {len(rows[0].coef)-1}, minimum Fourier response {min(response):.6f}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, help="regenerate coefficients (requires SciPy)")
    args = parser.parse_args()
    if args.output:
        data = {p: fit(p) for p in FIT}
        for p, v in data.items():
            audit(v, p)
        with args.output.open("w") as f:
            for p, v in data.items():
                print(f"c{p}_window", len(v), *(f"{x:.17g}" for x in v), file=f)
    else:
        for line in (HERE/"fixed_charge_p5.txt").read_text().splitlines():
            name, size, *values = line.split()
            order = int(name[1])
            assert int(size) == len(values) == 5*(FIT[order][0]+1)
            audit(np.array(values, dtype=float), order)


if __name__ == "__main__":
    main()
