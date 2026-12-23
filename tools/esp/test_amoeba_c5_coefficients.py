"""Check the coefficients of AmoebaMultipoleForce::ESPC5Kernel on the CPU.

They must be the ones of the published profile.  The checks also cover what the method relies on: the direct space interaction
goes smoothly to zero at the cutoff, the grid contains exactly the rest of the interaction, and the window is smooth.
"""
import json
import math
import os
from pathlib import Path
import shlex
import struct
import subprocess
import tempfile

ROOT = Path(__file__).resolve().parents[2]
COMMON = ROOT/"plugins/amoeba/platforms/common/src"
PROFILE = ROOT/"esp-pol-c5/reproducibility/source_data/c5/profiles/A21_C5_C5_P5_N60.profile"
POINTS, CELLS, TERMS = 5, 16, 8
BARE = (1, 1, 3, 15, 105, 945)  # factors of 1/r, 1/r^3, ..., 1/r^11
SAMPLES = 200  # intervals into which the cutoff distance is divided
SOURCE = r"""
#include "AmoebaC5Coefficients.h"
#include <cstdio>
template <class T>
void print(const char* name, const T& values, const char* end = ",\n") {
    printf("\"%s\": [", name);
    for (size_t i = 0; i < values.size(); i++)
        printf("%s%.17g", i == 0 ? "" : ", ", (double) values[i]);
    printf("]%s", end);
}
int main() {
    const pswf::EspCoefficients c = amoebaC5::createCoefficients();
    printf("{\n");
    print("window0", c.spread_coeffs);
    print("window1", c.spread_der_coeffs);
    print("window2", c.spread_der2_coeffs);
    print("window3", c.spread_der3_coeffs);
    print("split", c.split_fourier_cheb_coeffs);
    print("orders", std::vector<int> {c.P, c.spread_poly_order, c.spread_der_poly_order, c.spread_der2_poly_order,
            c.spread_der3_poly_order, c.split_fourier_cheb_order});
    print("center", std::vector<double> {c.psi0/c.c0, c.dipole_far_field_A0, c.quadrupole_far_field_B0, c.plasma_energy_factor});
    print("band", std::vector<double> {c.c_s});
    std::vector<double> direct;
    for (int i = 0; i <= SAMPLES; i++)
        for (double scale : amoebaC5::evaluateDirectScales(i/(double) SAMPLES))
            direct.push_back(scale);
    print("direct", direct);
    print("moduli60", amoebaC5::computeInverseModuli(60, c));
    print("moduli63", amoebaC5::computeInverseModuli(63, c), "\n}\n");
}
"""


def chebyshev(coefficients, t):
    b1 = b2 = 0.0
    for a in reversed(coefficients[1:]):
        b1, b2 = 2*t*b1-b2+a, b1
    return coefficients[0]+t*b1-b2


def derivative(polynomial, order, x):
    """A derivative of a polynomial given from the highest to the lowest power."""
    value, degree = 0.0, len(polynomial)-1
    for i, a in enumerate(polynomial):
        if degree-i >= order:
            value += a*math.perm(degree-i, order)*x**(degree-i-order)
    return value


def simpson(values, width):
    return width/(3*(len(values)-1))*(values[0]+values[-1]+4*sum(values[1::2])+2*sum(values[2:-1:2]))


def main():
    with tempfile.TemporaryDirectory(prefix="amoeba-c5-coefficients-") as tmp:
        helper, exe = Path(tmp)/"coefficients.cpp", Path(tmp)/"coefficients"
        helper.write_text(SOURCE)
        compiler = shlex.split(os.environ.get("CXX", "c++"))
        subprocess.run([*compiler, "-std=c++17", "-O1", f"-DSAMPLES={SAMPLES}", "-I"+str(COMMON), str(helper), "-o", str(exe)],
                       check=True, timeout=90)
        result = json.loads(subprocess.run([str(exe)], check=True, capture_output=True, text=True, timeout=12).stdout)
    profile = {}
    for line in PROFILE.read_text().splitlines():
        fields = line.split()
        if len(fields) > 1:
            profile[fields[0]] = fields[1:]

    # The published values.

    assert result["orders"][:5] == [POINTS, TERMS, TERMS-1, TERMS-2, TERMS-3]
    assert result["orders"][5] == len(result["split"])
    for name, key, terms in (("window0", "spread", 8), ("window1", "d1", 7), ("window2", "d2", 6), ("window3", "d3", 5)):
        reference = [struct.unpack("f", struct.pack("f", float(x)))[0] for x in profile[key][1:]]
        assert len(reference) == len(result[name]) == POINTS*CELLS*terms
        for cell in range(POINTS*CELLS):
            assert result[name][cell*terms:(cell+1)*terms] == [reference[(terms-1-k)*POINTS*CELLS+cell] for k in range(terms)]
    for value, key in zip(result["center"], ("psi0", "dipole_far_field_A0", "quadrupole_far_field_B0", "plasma_energy_factor")):
        assert abs(value/float(profile[key][0])-1) < 1e-12
    split = [float(x) for x in profile["split_cheb"][1:]]
    for i in range(101):
        u = i/100
        assert abs(chebyshev(result["split"], 2*u-1)-chebyshev(split, 2*u*u-1)) < 1e-9

    # The direct space interaction.  It is the same as in the profile, which uses nm and a cutoff of 0.7 nm.  It vanishes at the
    # cutoff with all functions that follow from it.

    direct = [result["direct"][i:i+6] for i in range(0, 6*(SAMPLES+1), 6)]
    for m, bare in enumerate(BARE):
        grid = [float(x) for x in profile[f"far_r{m}_cheb"][1:]]
        for i, row in enumerate(direct):
            x = i/SAMPLES
            assert abs(row[m]-(bare-(0.7*x)**(2*m+1)*chebyshev(grid, 2*x*x-1))) < 1e-11*bare
        assert direct[0][m] == bare and abs(direct[-1][m]) < 1e-11*bare

    # The grid must add what direct space leaves out of 1/r.  In reciprocal space, that is 1-k*integral(x*V(x)*sin(k*x)) times
    # the Fourier transform of 1/r, where V is the potential in direct space.

    band = result["band"][0]
    for i in range(1, 19):
        k = band*i/18
        rest = 1-k*simpson([row[0]*math.sin(k*j/SAMPLES) for j, row in enumerate(direct)], 1.0)
        assert abs(rest-0.5*chebyshev(result["split"], 2*k/band-1)) < 1e-6

    # The window and its first five derivatives, for the position in units of the length of a cell.  Neighboring polynomials
    # must agree at the point where they meet, and the outermost ones must go to zero.

    cells = [result["window0"][i:i+TERMS] for i in range(0, POINTS*CELLS*TERMS, TERMS)]
    window = [[0.0]*TERMS]+[cells[point*CELLS+cell] for point in reversed(range(POINTS)) for cell in range(CELLS)]+[[0.0]*TERMS]
    jump = [max(abs(derivative(a, order, 0.5)-derivative(b, order, -0.5)) for a, b in zip(window, window[1:])) for order in range(7)]
    assert max(jump[:6]) < 5e-7 and jump[6] > 1e-5

    # The correction of the window in reciprocal space.

    for size in (60, 63):
        moduli = result[f"moduli{size}"]
        assert len(moduli) == size and abs(moduli[0]-1) < 1e-6
        for m in range(size):
            response = 0.0
            for i, cell in enumerate(window[1:-1]):
                values = [derivative(cell, 0, -0.5+j/8)*math.cos(2*math.pi*min(m, size-m)/size*((i+j/8)/CELLS-0.5*POINTS)) for j in range(9)]
                response += simpson(values, 1.0/CELLS)
            assert abs(moduli[m]*response*response-1) < 1e-6
    print("Published coefficients, cutoff, split, self energies, window smoothness and Fourier response checked")


if __name__ == "__main__":
    main()
