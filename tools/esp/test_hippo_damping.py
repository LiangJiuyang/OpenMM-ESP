#!/usr/bin/env python3
"""CPU regression for mixed-precision HIPPO scalar damping arithmetic.

Run ``python3 tools/esp/test_hippo_damping.py`` with a C++11 compiler available
as CXX (default: c++).  No OpenMM installation, GPU, NumPy or pytest is needed.
Only the four scalar helpers are extracted from the actual GPU source files.
Inputs and outputs remain float32, as in mixed-precision parameter buffers;
EXP is float expf, so a helper must explicitly select double exp where needed.

The independent oracle evaluates analytic Slater potentials with 80-digit
Decimal arithmetic, then applies R = -(1/r) d/dr using Taylor coefficients.
It does not translate the helper bodies or use their floating-point arithmetic.
The samples retain the HIPPO water O/H exponents and distances of the original
mixed-arithmetic regression: density 47.075/47.909 per nm, Pauli 43.097/46.45
per nm, r = 0.096..0.7 nm, with swapped and equal-exponent controls.  These
near-equal cases test cancellation; they do not guarantee arbitrary exponents
or full-system force accuracy.  Four float output ulps allow final rounding.
Compiler and executable are single processes with timeouts; all generated
sources and binaries are removed, including after a failed test.
"""

import argparse
from collections import namedtuple
from decimal import Decimal, localcontext
import math
import os
from pathlib import Path
import re
import shlex
import struct
import subprocess
import tempfile
import unittest


SOURCE_DIR = Path(__file__).resolve().parents[2]
KERNELS = Path("plugins/amoeba/platforms/common/src/kernels")
FUNCTIONS = (
    ("hippoComputeField.cc", "computeMutualFieldDampingFactors"),
    ("hippoInteractionHeader.cc", "computeOverlapDampingFactors"),
    ("hippoInteractionHeader.cc", "computeDispersionDampingFactors"),
    ("hippoInteractionHeader.cc", "computeRepulsionDampingFactors"),
)
Case = namedtuple("Case", "kind pair alpha_i alpha_j radius")
D = Decimal
ZERO = D(0)
ONE = D(1)
TERMS = 7  # Sufficient for five radial derivatives and the dispersion derivative.


def float32(value):
    return struct.unpack("!f", struct.pack("!f", value))[0]


def float_ulp(value):
    magnitude = abs(float32(value))
    bits = struct.unpack("!I", struct.pack("!f", magnitude))[0]
    following = struct.unpack("!f", struct.pack("!I", bits+1))[0]
    return following-magnitude


def samples():
    result = []
    pairs = (("OH", 47.075, 47.909), ("HO", 47.909, 47.075),
             ("OO", 47.075, 47.075), ("HH", 47.909, 47.909))
    pauli_pairs = (("OH", 43.097, 46.45), ("HO", 46.45, 43.097),
                   ("OO", 43.097, 43.097), ("HH", 46.45, 46.45))
    for kind, values, distances in (
        ("E", pairs, (.096, .12, .15, .18, .2, .25, .3, .4, .5, .7)),
        ("R", pauli_pairs, (.096, .12, .15, .2, .3, .5, .7)),
    ):
        for pair, alpha_i, alpha_j in values:
            for radius in distances:
                result.append(Case(kind, pair, float32(alpha_i), float32(alpha_j), float32(radius)))
    return result


# Taylor coefficients store f(r+delta), so coefficient k is f^(k)(r)/k!.
def constant(value):
    return [D(value)]+[ZERO]*(TERMS-1)


def add(*series):
    return [sum(values, ZERO) for values in zip(*series)]


def scale(series, factor):
    return [value*factor for value in series]


def multiply(left, right):
    return [sum((left[j]*right[k-j] for j in range(k+1)), ZERO) for k in range(TERMS)]


def divide_by_radius(series, radius):
    reciprocal = [D((-1)**k)/radius**(k+1) for k in range(TERMS)]
    return multiply(series, reciprocal)


def radial_derivative(series, radius):
    derivative = [-D(k+1)*series[k+1] for k in range(TERMS-1)]+[ZERO]
    return divide_by_radius(derivative, radius)


def radius_power(radius, power):
    return [D(math.comb(power, k))*radius**(power-k) if k <= power else ZERO
            for k in range(TERMS)]


def exponential_polynomial(alpha, coefficients, radius):
    """Taylor expansion of exp(-alpha*r) times a polynomial in r."""
    polynomial = [sum((coefficients[j]*D(math.comb(j, k))*radius**(j-k)
                       for j in range(k, len(coefficients))), ZERO) for k in range(TERMS)]
    exponential = [(-alpha*radius).exp()*(-alpha)**k/D(math.factorial(k)) for k in range(TERMS)]
    return multiply(polynomial, exponential)


def normalized_damping(potential, radius):
    """R^n V divided by R^n(1/r), for n=0..5, retaining Taylor derivatives."""
    result = []
    odd_factorial = ONE
    for n in range(6):
        if n:
            odd_factorial *= 2*n-1
        result.append(scale(multiply(potential, radius_power(radius, 2*n+1)), ONE/odd_factorial))
        potential = radial_derivative(potential, radius)
    return result


def electrostatic_reference(alpha_i, alpha_j, radius):
    # Point-Slater and Slater-Slater Coulomb potentials.  Higher damping orders
    # follow from radial differentiation, independently of shader polynomials.
    point = []
    for alpha in (alpha_i, alpha_j):
        damping = add(constant(1), scale(exponential_polynomial(alpha, [ONE, alpha/2], radius), -ONE))
        point.append(normalized_damping(divide_by_radius(damping, radius), radius))
    if alpha_i == alpha_j:
        alpha = alpha_i
        near = exponential_polynomial(alpha,
                [ONE, 11*alpha/16, 3*alpha**2/16, alpha**3/48], radius)
    else:
        a = alpha_j**2/(alpha_j**2-alpha_i**2)
        b = alpha_i**2/(alpha_i**2-alpha_j**2)
        near = add(scale(exponential_polynomial(alpha_i, [1+2*b, alpha_i/2], radius), a*a),
                   scale(exponential_polynomial(alpha_j, [1+2*a, alpha_j/2], radius), b*b))
    pair = normalized_damping(divide_by_radius(add(constant(1), scale(near, -ONE)), radius), radius)
    dispersion = add(scale(pair[2], D(3)/2), scale(pair[1], -ONE/2))
    return {
        "mutual": [pair[1][0], pair[2][0]],
        "overlap": [item[0] for item in point[0][:5]+point[1][:5]+pair],
        "dispersion": [dispersion[0], dispersion[1]],
    }


def repulsion_reference(alpha_i, alpha_j, radius):
    # The Pauli radial potential is one half the normalized squared overlap of
    # two Slater orbitals.  R^n of this potential gives all six helper outputs.
    a, b = alpha_i/2, alpha_j/2
    if a == b:
        overlap = exponential_polynomial(a, [ONE, a, a*a/3], radius)
        prefactor = D(128)
    else:
        inverse_difference = ONE/(a*a-b*b)
        offset = 4*a*b*inverse_difference
        overlap = divide_by_radius(add(exponential_polynomial(b, [-offset, a], radius),
                                       exponential_polynomial(a, [offset, b], radius)), radius)
        prefactor = 8192*a**3*b**3*inverse_difference**4
    potential = scale(multiply(overlap, overlap), prefactor/2)
    result = []
    for unused in range(6):
        result.append(potential[0])
        potential = radial_derivative(potential, radius)
    return {"repulsion": result}


def reference(case):
    with localcontext() as context:
        context.prec = 80
        alpha_i, alpha_j, radius = map(D.from_float, case[2:])
        function = electrostatic_reference if case.kind == "E" else repulsion_reference
        return {name: [float32(float(value)) for value in values]
                for name, values in function(alpha_i, alpha_j, radius).items()}


def extract(source_dir, filename, function):
    source = (source_dir/KERNELS/filename).read_text()
    source = source.replace("HIPPO_DAMPING_FUNCTION("+function+")", "DEVICE void "+function)
    return function_body(source, function)


def threshold_definition(source_dir):
    """The preprocessor block with the limit for nearly equal exponents.  Both files must contain the same one."""
    blocks = set()
    for filename in {name for name, unused in FUNCTIONS}:
        source = (source_dir/KERNELS/filename).read_text()
        blocks.update(re.findall(r"#if [^\n]*\n#define HIPPO_EQUAL_EXPONENTS .*?#endif\n", source, re.S))
    if len(blocks) > 1:
        raise ValueError("The kernels define different limits for nearly equal exponents")
    return "".join(blocks)


def function_body(source, function):
    match = re.search(r"DEVICE\s+void\s+"+function+r"\s*\(", source)
    if match is None:
        raise ValueError("Missing scalar damping helper: "+function)
    end = source.index("{", match.start())+1
    depth = 1
    while depth and end < len(source):
        depth += (source[end] == "{")-(source[end] == "}")
        end += 1
    if depth:
        raise ValueError("Unbalanced damping helper: "+function)
    return source[match.start():end]


def standard_helpers(source_dir):
    directory = source_dir/KERNELS
    # Emulate CUDA storage qualifiers and retain the actual shader fallback and dispatch.
    helpers = ["#define __device__\n#define __constant__\n#define __noinline__",
               (directory/"hippoPmeDamping.cc").read_text()]
    for filename, name in FUNCTIONS:
        analytic = extract(source_dir, filename, name)
        helpers.append(analytic.replace("DEVICE void "+name+"(", "HIPPO_DAMPING_FUNCTION("+name+")(", 1))
        helpers.append(function_body((directory/filename).read_text(), name))
    return "\n".join(helpers)


def measure(source_dir, cases, standard=False, single=False):
    helpers = standard_helpers(source_dir) if standard else "\n".join(extract(source_dir, *item) for item in FUNCTIONS)
    helpers = threshold_definition(source_dir)+helpers
    program = r"""
#include <cmath>
#include <iomanip>
#include <iostream>
#define DEVICE
#define EXP(x) ::expf(static_cast<float>(x))
using real = float;
using std::exp;
"""+("using mixed = float;\n" if single else "#define USE_MIXED_PRECISION 1\nusing mixed = double;\n")+helpers+r"""
int main() {
    std::cout << std::setprecision(17);
    char kind;
    float alphaI, alphaJ, radius;
    while (std::cin >> kind >> alphaI >> alphaJ >> radius) {
        float output[20];
        int count;
        if (kind == 'E') {
            computeMutualFieldDampingFactors(alphaI, alphaJ, radius, output, output+1);
            computeOverlapDampingFactors(alphaI, alphaJ, radius,
                    output+2, output+3, output+4, output+5, output+6,
                    output+7, output+8, output+9, output+10, output+11,
                    output+12, output+13, output+14, output+15, output+16, output+17);
            computeDispersionDampingFactors(alphaI, alphaJ, radius, output+18, output+19);
            count = 20;
        }
        else {
            computeRepulsionDampingFactors(alphaI, alphaJ, radius,
                    output, output+1, output+2, output+3, output+4, output+5);
            count = 6;
        }
        for (int i = 0; i < count; i++)
            std::cout << (i ? " " : "") << output[i];
        std::cout << '\n';
    }
}
"""
    compiler = shlex.split(os.environ.get("CXX", "c++"))
    environment = dict(os.environ, OMP_NUM_THREADS="1")
    with tempfile.TemporaryDirectory(prefix="hippo_damping_") as temporary:
        directory = Path(temporary)
        cpp, binary = directory/"probe.cpp", directory/"probe"
        cpp.write_text(program)
        compilation = subprocess.run(compiler+["-O2", "-std=c++11", "-ffp-contract=off", "-fno-fast-math",
                                     str(cpp), "-o", str(binary)],
                                     capture_output=True, text=True, timeout=120, env=environment)
        if compilation.returncode:
            raise RuntimeError("Damping probe compilation failed:\n"+compilation.stderr)
        inputs = "".join("{} {:.17g} {:.17g} {:.17g}\n".format(case.kind, *case[2:]) for case in cases)
        completed = subprocess.run([str(binary)], input=inputs, capture_output=True,
                                   text=True, timeout=30, env=environment)
        if completed.returncode:
            raise RuntimeError("Damping probe failed:\n"+completed.stderr)
    rows = [[float(value) for value in line.split()] for line in completed.stdout.splitlines()]
    if len(rows) != len(cases):
        raise ValueError("Damping probe returned an unexpected number of cases")
    return rows


class HippoStandardDampingTest(unittest.TestCase):
    def test_water_and_analytic_fallback(self):
        cases = []
        for kind, pair in (("E", (47.075, 47.909)), ("R", (43.097, 46.450))):
            for ai, aj in (pair, pair[::-1], (pair[0], pair[0]), (pair[1], pair[1]), (pair[0], pair[1]+.001)):
                for radius in (.07, 5/64, .09, .096, .13, .18, .25, .3, .4, .55, .7, .72, .8, .9, 1.05, 1.2, 1.35, 1.5-1e-6, 1.5, 1.6):
                    cases.append(Case(kind, "water", float32(ai), float32(aj), float32(radius)))
        standard = measure(SOURCE_DIR, cases, standard=True)
        accurate = measure(SOURCE_DIR, cases)
        for case, row, fallback in zip(cases, standard, accurate):
            tags = (47.075, 47.909) if case.kind == "E" else (43.097, 46.45)
            types = tuple(map(float32, tags))
            if not (5/64 <= case.radius < 1.5 and case.alpha_i in types and case.alpha_j in types):
                self.assertEqual(row, fallback, case)
                continue
            if case.kind == "R" and case.radius > .71:
                # Long cutoffs must not fall back to double precision.
                self.assertNotEqual(row, fallback, case)
            for group, target in reference(case).items():
                offset = {"mutual": 0, "overlap": 2, "dispersion": 18, "repulsion": 0}[group]
                for value, expected in zip(row[offset:offset+len(target)], target):
                    # At 0.9 nm the repulsion energy is less than 1e-11 of its value at 0.2 nm.
                    tolerance = (7e-6 if case.radius <= .9 else 2e-4)*abs(expected) if group == "repulsion" else 3e-6
                    self.assertLessEqual(abs(value-expected), tolerance, (group, case, value, expected))


class HippoMixedDampingTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.cases = samples()
        cls.actual = measure(SOURCE_DIR, cls.cases)
        cls.expected = [reference(case) for case in cls.cases]

    def check_helper(self, helper):
        worst = (0.0, "", 0.0, 0, 0.0, 0.0)
        count = 0
        for case, row, expected in zip(self.cases, self.actual, self.expected):
            self.assertEqual(20 if case.kind == "E" else 6, len(row))
            if helper not in expected:
                continue
            begin = {"mutual": 0, "overlap": 2, "dispersion": 18, "repulsion": 0}[helper]
            for index, value in enumerate(expected[helper]):
                actual = row[begin+index]
                error = abs(actual-value)/float_ulp(value) if math.isfinite(actual) else math.inf
                worst = max(worst, (error, case.pair, case.radius, index, actual, value))
                count += 1
        self.assertGreater(count, 0)
        self.assertLessEqual(worst[0], 4.0,
                "{}: worst (float ulps, pair, r/nm, output, actual, Decimal reference) = {}".format(helper, worst))

    def test_mutual_field(self):
        self.check_helper("mutual")

    def test_overlap(self):
        self.check_helper("overlap")

    def test_dispersion(self):
        self.check_helper("dispersion")

    def test_repulsion(self):
        self.check_helper("repulsion")


class HippoNearlyEqualExponentsTest(unittest.TestCase):
    """The formulas for different exponents lose all digits if the exponents differ only by rounding."""

    def check(self, differences, limits, single):
        cases = []
        for kind, alpha in (("E", 47.075), ("R", 43.097)):
            for difference in differences:
                for pair in ((alpha, alpha*(1+difference)), (alpha*(1+difference), alpha)):
                    for radius in (.096, .15, .2, .3, .5, .7):
                        cases.append(Case(kind, "%g" % difference, *map(float32, pair), float32(radius)))
        worst = {}
        for case, row in zip(cases, measure(SOURCE_DIR, cases, single=single)):
            for group, target in reference(case).items():
                offset = {"mutual": 0, "overlap": 2, "dispersion": 18, "repulsion": 0}[group]
                for value, expected in zip(row[offset:offset+len(target)], target):
                    self.assertTrue(math.isfinite(value), (group, case, value))
                    # The damping functions are of order one.  Repulsion decays with the distance.
                    error = abs(value-expected)/(abs(expected) if group == "repulsion" else 1)
                    worst[group] = max(worst.get(group, (0,)), (error, case, value, expected))
        for group, limit in limits.items():
            self.assertLessEqual(worst[group][0], limit, (group, worst[group]))

    def test_mixed_precision(self):
        self.check((1e-7, 1e-6, 1e-5, 1e-4, 4.9e-4, 5.1e-4, 1e-3, 5e-3),
                   {"mutual": 1e-6, "overlap": 1e-6, "dispersion": 1e-5, "repulsion": 2e-5}, False)

    def test_single_precision(self):
        self.check((1e-7, 1e-5, 1e-3, 5e-3, 9e-3),
                   {"mutual": 1e-4, "overlap": 1e-4, "dispersion": 1e-3, "repulsion": 2e-3}, True)

    def test_undamped(self):
        for row in measure(SOURCE_DIR, [Case("E", "zero", 0.0, 0.0, float32(.3))]):
            self.assertTrue(all(math.isfinite(value) for value in row), row)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__, add_help=False)
    parser.add_argument("--source-dir", type=Path, default=SOURCE_DIR,
                        help="OpenMM source tree to inspect (default: this repository)")
    arguments, remaining = parser.parse_known_args()
    SOURCE_DIR = arguments.source_dir
    unittest.main(argv=[str(Path(__file__)), *remaining])
