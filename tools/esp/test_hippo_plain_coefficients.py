#!/usr/bin/env python3
"""CPU equivalence check for the validated periodic plain HIPPO coefficients.

Run with Python 3 and a C++11 compiler (CXX, default c++).  The default fixture
was generated from the frozen validated header; its SHA-256 and compiler flags
are recorded with the data.  --reference-header compiles that header separately
and requires exact numerical equivalence with the production helpers instead.
Regenerate the fixture only from the recorded frozen header:
  python3 tools/esp/test_hippo_plain_coefficients.py --reference-header HEADER \
      --write-reference tools/esp/hippo_plain_coefficients_reference.json
No OpenMM installation or GPU is needed.  One compiler process runs at a time;
all temporary probe sources and executables are removed on success or failure.
"""

import argparse
import hashlib
import json
import math
import os
from pathlib import Path
import shlex
import subprocess
import tempfile


ROOT = Path(__file__).resolve().parents[2]
HEADER = Path("plugins/amoeba/platforms/common/src/HippoEspPswf.h")
FIXTURE = Path(__file__).with_name("hippo_plain_coefficients_reference.json")
FLAGS = ["-O2", "-std=c++11", "-ffp-contract=off", "-fno-fast-math"]
SCALARS = ["c_s", "c_w", "c0", "psi0", "lambda", "lambda_w", "plasma_energy_factor",
           "dipole_far_field_A0", "quadrupole_far_field_B0", "self_energy_factor",
           "dipole_self_field_scale", "dipole_self_energy_scale", "quadrupole_self_energy_scale"]
ASSIGNMENT = ["spread_coeffs", "spread_der_coeffs", "spread_der2_coeffs", "spread_der3_coeffs"]

PROBE = r"""
#include "HippoEspPswf.h"
#include <iomanip>
#include <iostream>
#include <vector>
template<class T> void array(const std::vector<T>& values) {
    std::cout << '[';
    for (size_t i = 0; i < values.size(); i++) std::cout << (i ? "," : "") << values[i];
    std::cout << ']';
}
int main() {
    std::cout << std::setprecision(17) << '[';
    bool first = true;
    for (int channel = 0; channel < 2; channel++) for (int p : {5, 6, 7}) {
#ifdef REFERENCE_BUILD
        const auto e = (channel == 0 ? hippopswf::build_esp_coefficients(1e-5, p, 0, 1.0) :
                                      hippopswf::build_esp_coefficients_with_P(1e-5, p));
#else
        const auto e = (channel == 0 ? hippopswf::build_periodic_hippo_esp_coefficients(1e-5, p) :
                                      hippopswf::build_periodic_hippo_dispersion_coefficients(1e-5, p));
#endif
        std::cout << (first ? "" : ",") << "{\"channel\":\"" << (channel ? "dispersion" : "electrostatic")
            << "\",\"P\":" << e.P << ",\"window_taper\":" << e.window_taper << ",\"orders\":["
            << e.spread_poly_order << ',' << e.spread_der_poly_order << ',' << e.spread_der2_poly_order << ','
            << e.spread_der3_poly_order << ',' << e.split_fourier_cheb_order << "],\"scalars\":["
            << e.c_s << ',' << e.c_w << ',' << e.c0 << ',' << e.psi0 << ',' << e.lambda << ',' << e.lambda_w << ','
            << e.plasma_energy_factor << ',' << e.dipole_far_field_A0 << ',' << e.quadrupole_far_field_B0 << ','
            << e.self_energy_factor() << ',' << e.dipole_self_field_scale() << ',' << e.dipole_self_energy_scale()
            << ',' << e.quadrupole_self_energy_scale() << "],\"assignment\":[";
        array(e.spread_coeffs); std::cout << ','; array(e.spread_der_coeffs); std::cout << ',';
        array(e.spread_der2_coeffs); std::cout << ','; array(e.spread_der3_coeffs);
        std::cout << "],\"split_cheb\":"; array(e.split_fourier_cheb_coeffs);
        if (channel) {
            std::cout << ",\"dispersion_scalars\":[" << e.c << ',' << e.c0_w << ',' << e.psi0_w
                << "],\"dispersion_orders\":[" << e.split_fourier_poly_order << ',' << e.split_fourier_der_poly_order
                << "],\"split_fourier\":"; array(e.split_fourier_coeffs);
            std::cout << ",\"split_fourier_der\":"; array(e.split_fourier_der_coeffs);
        }
        std::cout << '}';
        first = false;
    }
    std::cout << "]\n";
}
"""


def probe(header, reference=False):
    header = header.resolve()
    compiler = shlex.split(os.environ.get("CXX", "c++"))
    with tempfile.TemporaryDirectory(prefix="hippo_plain_coefficients_") as temporary:
        directory = Path(temporary)
        cpp, executable = directory/"probe.cpp", directory/"probe"
        cpp.write_text(PROBE)
        defines = ["-DREFERENCE_BUILD=1"] if reference else []
        built = subprocess.run(compiler+FLAGS+defines+["-I"+str(header.parent), str(cpp), "-o", str(executable)],
                               capture_output=True, text=True, timeout=120)
        if built.returncode:
            raise RuntimeError("Coefficient probe compilation failed:\n"+built.stderr)
        result = subprocess.run([str(executable)], capture_output=True, text=True, timeout=30)
        if result.returncode:
            raise RuntimeError("Coefficient probe failed:\n"+result.stderr)
    return json.loads(result.stdout)


def compare(actual, expected, exact):
    """Check every coefficient; fixture tolerances permit compiler/libm rounding."""
    if isinstance(expected, dict):
        if actual.keys() != expected.keys():
            raise AssertionError("Coefficient record fields differ")
        for name in expected:
            try:
                compare(actual[name], expected[name], exact)
            except AssertionError as error:
                raise AssertionError(name+": "+str(error)) from error
    elif isinstance(expected, list):
        if len(actual) != len(expected):
            raise AssertionError("length {} != {}".format(len(actual), len(expected)))
        for index, (value, reference) in enumerate(zip(actual, expected)):
            try:
                compare(value, reference, exact)
            except AssertionError as error:
                raise AssertionError("[{}]: {}".format(index, error)) from error
    elif isinstance(expected, float):
        # Tight tolerances for double scalars/splits, float-coefficient tolerance
        # below is applied separately to assignment/monomial arrays.
        if not math.isfinite(actual) or not math.isclose(actual, expected,
                rel_tol=0.0 if exact else 2e-12, abs_tol=0.0 if exact else 1e-14):
            raise AssertionError("{} != {}".format(actual, expected))
    elif actual != expected:
        raise AssertionError("{} != {}".format(actual, expected))


def check_records(actual, expected, exact):
    if len(actual) != 6 or len(expected) != 6:
        raise AssertionError("Expected both channels at P=5,6,7")
    for result, reference in zip(actual, expected):
        label = "{channel}/P{P}".format(**reference)
        for name in ("assignment", "split_fourier", "split_fourier_der"):
            if name not in reference:
                continue
            # The fixture stores full float arrays, including tiny trailing
            # coefficients.  Match legacy table-test portability tolerances.
            def float_arrays(left, right):
                if len(left) != len(right):
                    raise AssertionError(label+"/"+name+": coefficient count differs")
                for a, b in zip(left, right):
                    if isinstance(b, list):
                        float_arrays(a, b)
                    elif not math.isfinite(a) or not math.isclose(a, b,
                            rel_tol=0.0 if exact else 1e-6, abs_tol=0.0 if exact else 1e-12):
                        raise AssertionError(label+"/"+name+": {} != {}".format(a, b))
            float_arrays(result[name], reference[name])
        omitted = {"assignment", "split_fourier", "split_fourier_der"}
        compare({key: value for key, value in result.items() if key not in omitted},
                {key: value for key, value in reference.items() if key not in omitted}, exact)
        if result["window_taper"] != 0 or result["scalars"][:2] != [14.471, 14.471]:
            raise AssertionError(label+": expected plain taper and c_s=c_w=14.471")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source-dir", type=Path, default=ROOT)
    parser.add_argument("--reference-header", type=Path)
    parser.add_argument("--write-reference", type=Path)
    args = parser.parse_args()
    if args.write_reference and not args.reference_header:
        parser.error("--write-reference requires --reference-header")
    if args.reference_header:
        expected = probe(args.reference_header, reference=True)
    else:
        fixture = json.loads(FIXTURE.read_text())
        expected = fixture["records"]
    if args.write_reference:
        compiler = shlex.split(os.environ.get("CXX", "c++"))
        version = subprocess.run(compiler+["--version"], capture_output=True, text=True, timeout=10)
        fixture = {"schema_version": 1, "tolerance": 1e-5, "orders": [5, 6, 7],
                   "reference_header_sha256": hashlib.sha256(args.reference_header.read_bytes()).hexdigest(),
                   "compiler": version.stdout.splitlines()[0], "compiler_flags": FLAGS,
                   "scalar_names": SCALARS, "assignment_names": ASSIGNMENT, "records": expected}
        args.write_reference.write_text(json.dumps(fixture, separators=(",", ":"), allow_nan=False)+"\n")
        print("Wrote validated coefficient fixture:", args.write_reference)
        return
    actual = probe(args.source_dir/HEADER)
    check_records(actual, expected, exact=args.reference_header is not None)
    coefficients = sum(len(array) for record in actual for array in record["assignment"])
    print("PASS: six configurations, {} assignment coefficients, split/self scalars and orders{}".format(
          coefficients, " (exact reference comparison)" if args.reference_header else ""))


if __name__ == "__main__":
    main()
