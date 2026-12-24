"""Regenerate the fixed-charge C2 Coulomb, dispersion, and mesh coefficient file."""
import argparse
from pathlib import Path

import numpy as np
from numpy.polynomial import chebyshev as C, polynomial as P
from scipy.special import poch

from hippo_c3 import hippo_c3_coefficients as charge
from hippo_c3 import hippo_d6_coefficients as dispersion
from hippo_c3.hippo_d6_tables import compact_fourier, compact_fourier_oracle


def fit_split(split, reference, exponent):
    # t = 2(r/rc)^2 - 1. Match z^(-exponent) and its first two derivatives.
    t = np.cos(np.pi*(np.arange(256)+0.5)/256)
    targets = [(-0.5)**j*poch(exponent, j) for j in range(4)]
    coeff = charge._constrained_cheb_fit(t, reference((t+1)/2, split), 18,
                                          [1.]*3, range(3), targets[:3])
    jets = [C.chebval(1., C.chebder(coeff, j)) for j in range(4)]
    np.testing.assert_allclose(jets[:3], targets[:3], rtol=0, atol=1e-10)
    assert abs(jets[3]-targets[3]) > 1e-5
    z = np.linspace(0, 1, 513)
    for d in range(3):
        truth = reference(z, split, d)
        error = np.max(abs(C.chebval(2*z-1, C.chebder(coeff, d, scl=2))-truth))
        assert error < 1e-7*np.max(abs(truth))
    return coeff


def direct_power_coefficients(cheb):
    # Convert the retained series without truncating or refitting it.
    power = C.cheb2poly(np.asarray(cheb, dtype=np.longdouble)).astype(float)
    t = np.linspace(-1, 1, 8193)
    for j in range(3):
        np.testing.assert_allclose(P.polyval(t, P.polyder(power, j)),
                                   C.chebval(t, C.chebder(cheb, j)), rtol=2e-13, atol=2e-12)
    return power


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    coulomb = charge.design_split(smoothness=2)
    h1 = fit_split(coulomb, charge._scalar_reference, 0.5)
    chi = charge.fit_fourier_split(coulomb)["chebyshev"]
    h6 = fit_split(dispersion.design_split(smoothness=2), dispersion._source_h6, 3.)
    scalar = {"h6_cheb": h6, "cutoff_nm": 0.7}
    q = np.arange(4100)/128.
    transform = compact_fourier(q, scalar)
    ix = [0, 1, 12, 176, 1500, 3000, 4099]
    np.testing.assert_allclose(transform[ix], compact_fourier_oracle(q[ix], scalar),
                               rtol=1e-9, atol=1e-9)
    window = charge.design_window(7, smoothness=2)
    fit = charge.fit_window(window)
    assert max(abs(np.array(window["endpoint_jets"][:3]))) < 1e-10
    assert abs(window["endpoint_jets"][3]) > 1e-5
    # Enforce continuity to float precision on the coefficients consumed by CUDA.
    assert np.max(np.abs(fit["fp32_outer_endpoint_jets"][:3])) < 1e-7
    assert max(fit["fp32_adjacent_join_relative_errors"][:3]) < 2e-7
    spread = np.asarray(fit["runtime_float32_coefficients"]).T.ravel()
    fields = dict(spread=spread, far_h_cheb=h1, split_cheb=chi, h6_cheb=h6,
                  fourier_values=transform, far_h_power=direct_power_coefficients(h1),
                  h6_power=direct_power_coefficients(h6))
    with args.output.open("w") as out:
        for name, values in fields.items():
            print(name, len(values), *(format(v, ".17g") for v in values), file=out)


if __name__ == "__main__":
    main()
