#!/usr/bin/env python3
"""Reproduce the CUDA Standard damping coefficients using exact rational arithmetic.

Run this file to check the installed source tree. The --write flag updates the
two CUDA constant arrays. Powers in the Pauli polynomials can be negative.
"""
import argparse
from collections import defaultdict
from fractions import Fraction
from math import comb, factorial
from pathlib import Path
import struct


def polynomial(terms):
    coefficients = defaultdict(Fraction)
    for power, value in terms:
        coefficients[power] += value
    return {k: v for k, v in coefficients.items() if v}


def add(left, right, factor=1):
    return polynomial(list(left.items()) + [(k, factor*v) for k, v in right.items()])


def scale(poly, factor, shift=0):
    return polynomial((k+shift, factor*v) for k, v in poly.items())


def derivative(poly):
    return polynomial((k-1, k*v) for k, v in poly.items() if k)


def product(left, right):
    return polynomial((k+j, v*w) for k, v in left.items() for j, w in right.items())


def slater_term(order):
    """Coefficient of d^order in the symmetric Slater charge-pair potential.

    With exponents mean*(1±d), factor out exp(-x), x=mean*r. Expanding
    the two unequal-exponent terms together cancels the poles at d=0.
    """
    terms = []
    for base, extra, pole, divisor in [([1, Fraction(1, 2)], 0, 2, 16), ([1], 2, 3, 32)]:
        for power, coeff in enumerate(base):
            for j in range(5):
                for h in range(extra+power+1):
                    ell = order+pole-j-h
                    if ell >= 0:
                        weight = Fraction(2*(-1)**(j+ell), divisor*factorial(ell))
                        terms.append((power+ell, weight*coeff*comb(4, j)*comb(extra+power, h)))
    return polynomial(terms)


def density_polynomials(d):
    # F_m = 1-exp(-x)*P_m. Differentiate P_0 for the multipole forces,
    # the mutual polarization field and the dispersion force.
    p = {}
    for j in range(3):
        p = add(p, slater_term(2*j), d**(2*j))
    result = [p]
    for m in range(5):
        p = add(p, scale(add(p, derivative(p), -1), Fraction(1, 2*m+1), 1))
        result.append(p)
    dispersion = add(scale(result[2], Fraction(3, 2)), result[1], Fraction(-1, 2))
    return result + [dispersion, add(dispersion, derivative(dispersion), -1)]


def pauli_polynomials(d):
    # The squared overlap is 64*(1-d²)^3*exp(-2x)*T(x,d)^2,
    # where x=(alpha_i+alpha_j)*r/4. Retain terms through d^6 in T^2.
    series = []
    for j in range(4):
        lead = Fraction(1, factorial(2*j+1))
        series.append({2*j: lead, 2*j+1: lead, 2*j+2: Fraction(2*j+2, factorial(2*j+3))})
    p = {}
    for n in range(4):
        for j in range(n+1):
            p = add(p, product(series[j], series[n-j]), d**(2*n))
    p = scale(p, 64*(1-d*d)**3)
    result = [p]
    # Apply -(1/x) d/dx to exp(-2x)*P. The CUDA helper restores the length units.
    for _ in range(5):
        p = scale(add(scale(p, 2), derivative(p), -1), 1, -1)
        result.append(p)
    return result


def float32(value):
    return struct.unpack("<f", struct.pack("<f", float(value)))[0]


def literal(value):
    s = format(float32(value), ".9g")
    return s+"f" if "." in s or "e" in s else s+".0f"


def constant_array(name, build, exponents):
    a, b = [Fraction.from_float(float32(e)) for e in exponents]
    coefficients = [[], []]
    for equal, unlike in zip(build(Fraction(0)), build((a-b)/(a+b))):
        powers = set(equal) | set(unlike)
        for row, poly in zip(coefficients, (equal, unlike)):
            row.extend(poly.get(j, 0) for j in range(min(powers), max(powers)+1))
    lines = [f"static __device__ __constant__ float hippoPme{name}[2][{len(coefficients[0])}] = {{"]
    for row in coefficients:
        lines.append("    {")
        for j in range(0, len(row), 8):
            lines.append("        "+", ".join(literal(v) for v in row[j:j+8])+",")
        lines.append("    },")
    return "\n".join(lines+["};"])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--write", action="store_true")
    args = parser.parse_args()
    kernel = (Path(__file__).resolve().parents[2]/"plugins/amoeba/platforms/common/src/kernels/hippoPmeDamping.cc")
    source = kernel.read_text()
    begin = source.index("static __device__ __constant__ float hippoPmeDensity")
    end = source.index("template <int degree>", begin)
    generated = "\n\n".join([constant_array("Density", density_polynomials, (47.075, 47.909)),
                              constant_array("Repulsion", pauli_polynomials, (43.097, 46.450))])+"\n\n"
    if args.write:
        kernel.write_text(source[:begin]+generated+source[end:])
    elif source[begin:end] != generated:
        raise SystemExit("CUDA water damping constants differ from the Slater expansion")


if __name__ == "__main__":
    main()
