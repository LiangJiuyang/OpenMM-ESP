"""Check the functions of HippoNonbondedForce::ESPC5Kernel on the CPU.

They must be the ones of the published profiles.  The checks also cover what the method relies on: the direct space interactions
go smoothly to zero at the cutoff, the grids contain exactly the rest of the interactions, and the windows are smooth.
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
PROFILES = ROOT/"esp-pol-c5/reproducibility/source_data/c5/profiles"
POINTS = 5
CUTOFF = 0.7  # nm, the cutoff of the profiles
BARE = (1, 1, 3, 15, 105, 945)  # factors of 1/r, 1/r^3, ..., 1/r^11
BOXES = {6.083926681734184: (90, 42), 12.172306678834053: (180, 84), 24.344613357668106: (360, 168)}  # published meshes of the water boxes
SOURCE = r"""
#include "HippoC5Coefficients.h"
#include <cstdio>
template <class T>
void print(const std::string& name, const T& values, const char* end = ",\n") {
    printf("\"%s\": [", name.c_str());
    for (size_t i = 0; i < values.size(); i++)
        printf("%s%.17g", i == 0 ? "" : ", ", (double) values[i]);
    printf("]%s", end);
}
int main() {
    printf("{\n");
    for (double cutoff : {0.7, 0.9}) {
        const std::string suffix = (cutoff == 0.7 ? "" : "_0.9");
        auto c = hippoC5::createCoulomb(cutoff);
        auto d = hippoC5::createDispersion(cutoff);
        hippoC3::Mesh mesh, dispersionMesh;
        mesh.fft = {{90, 96, 81}};
        dispersionMesh.fft = {{42, 45, 40}};
        hippoC3::setMesh(*c, mesh);
        hippoD6C3::setMesh(*d, dispersionMesh, mesh);
        for (int i = 0; i < 4; i++)
            print("window"+std::to_string(i)+suffix, c->spread[i]);
        print("dispersion_window0"+suffix, d->spread);
        print("dispersion_window1"+suffix, d->d1);
        for (int i = 0; i < 6; i++)
            print("far"+std::to_string(i)+suffix, c->far[i]);
        print("split"+suffix, c->split);
        print("self"+suffix, std::vector<double> {c->psi0/c->c0, c->dipole, c->quadrupole, c->plasma, d->self, d->zero});
        print("band"+suffix, std::vector<double> {c->reciprocalCut, d->qmax, (double) d->nodes});
        print("moduli"+suffix, c->inv.at(90));
        print("moduli_odd"+suffix, c->inv.at(81));
        print("dispersion_moduli"+suffix, d->axisInv.at(42));
        print("fourier"+suffix, d->fourier);
        std::vector<double> scalar;
        for (int i = 0; i <= 3000; i++) {
            scalar.push_back(hippoD6C3::hermiteAt(*d, i/3000.0).first);
            scalar.push_back(hippoD6C3::hermiteAt(*d, i/3000.0).second);
        }
        print("dispersion_scalar"+suffix, scalar);
        hippoD6C3::extendFourier(*d, 60.0);
        print("extended"+suffix, d->fourier);
    }
    std::vector<double> targets;
    for (double length : {LENGTHS}) {
        targets.push_back(hippoC5::meshTargets({{length, length, length}}, 0.7, hippoC5::PointsPerCutoff, {{0, 0, 0}})[0]);
        targets.push_back(hippoC5::meshTargets({{length, length, length}}, 0.7, hippoC5::DispersionPointsPerCutoff, {{0, 0, 0}})[1]);
    }
    print("targets", targets);
    print("other_targets", hippoC5::meshTargets({{3, 4, 5}}, 0.9, hippoC5::PointsPerCutoff, {{0, 0, 0}}));
    print("requested", hippoC5::meshTargets({{3, 4, 5}}, 0.7, hippoC5::PointsPerCutoff, {{30, 40, 50}}), "\n}\n");
}
"""


def chebyshev(coefficients, t):
    b1 = b2 = 0.0
    for a in reversed(coefficients[1:]):
        b1, b2 = 2*t*b1-b2+a, b1
    return coefficients[0]+t*b1-b2


def chebyshev_derivative(coefficients):
    """The derivative with respect to z, where the polynomials are those of 2*z-1."""
    result = [0.0]*(len(coefficients)+1)
    for i in range(len(coefficients)-1, 0, -1):
        result[i-1] = result[i+1]+4*i*coefficients[i]
    result[0] *= 0.5
    return result[:len(coefficients)-1]


def derivative(polynomial, order, x):
    """A derivative of a polynomial given from the highest to the lowest power."""
    value, degree = 0.0, len(polynomial)-1
    for i, a in enumerate(polynomial):
        if degree-i >= order:
            value += a*math.perm(degree-i, order)*x**(degree-i-order)
    return value


def simpson(values, width):
    return width/(3*(len(values)-1))*(values[0]+values[-1]+4*sum(values[1::2])+2*sum(values[2:-1:2]))


def single(value):
    return struct.unpack("f", struct.pack("f", float(value)))[0]


def next_fft_size(target):
    n = math.ceil(target-1e-9)
    while True:
        m = n
        for prime in (2, 3, 5, 7):
            while m%prime == 0:
                m //= prime
        if m == 1:
            return n
        n += 1


def load(name):
    profile = {}
    for line in (PROFILES/name).read_text().splitlines():
        fields = line.split()
        if len(fields) > 1:
            profile[fields[0]] = fields[1:]
    return profile


def check_window(polynomials, moduli, jump_limit):
    """The first five derivatives of the window must be continuous, and the moduli must be the inverse of its squared transform."""
    terms = len(polynomials)//POINTS
    pieces = [polynomials[i*terms:(i+1)*terms] for i in reversed(range(POINTS))]
    window = [[0.0]*terms]+pieces+[[0.0]*terms]
    scale = [max(abs(derivative(p, order, x/10-0.5)) for p in pieces for x in range(11)) for order in range(7)]
    jump = [max(abs(derivative(a, order, 0.5)-derivative(b, order, -0.5)) for a, b in zip(window, window[1:]))/scale[order]
            for order in range(7)]
    assert max(jump[:6]) < jump_limit < 1e-2 < jump[6], jump
    for size, values in moduli:
        assert len(values) == size and abs(values[0]-1) < 1e-6
        for m in range(size):
            k = 2*math.pi*min(m, size-m)/size
            response = sum(simpson([derivative(p, 0, -0.5+j/32)*math.cos(k*(i+j/32-0.5*POINTS)) for j in range(33)], 1.0)
                           for i, p in enumerate(pieces))
            assert abs(values[m]*response*response-1) < 1e-5


def main():
    with tempfile.TemporaryDirectory(prefix="hippo-c5-coefficients-") as tmp:
        helper, exe = Path(tmp)/"coefficients.cpp", Path(tmp)/"coefficients"
        helper.write_text(SOURCE)
        compiler = shlex.split(os.environ.get("CXX", "c++"))
        lengths = ",".join(map(str, BOXES))
        subprocess.run([*compiler, "-std=c++17", "-O1", f"-DLENGTHS={lengths}", "-I"+str(COMMON), str(helper), "-o", str(exe)],
                       check=True, timeout=90)
        result = json.loads(subprocess.run([str(exe)], check=True, capture_output=True, text=True, timeout=12).stdout)
    coulomb = load("H21-C5-N90-C12.024-Q32-W14.profile")
    dispersion = load("H21-C5-D6-N42-cs11.5-B96.profile")
    numbers = lambda profile, key: [float(x) for x in profile[key][1:]]

    # The published values.

    for name, profile, key, terms in (("window0", coulomb, "spread", 15), ("window1", coulomb, "d1", 14), ("window2", coulomb, "d2", 13),
            ("window3", coulomb, "d3", 12), ("dispersion_window0", dispersion, "spread", 11), ("dispersion_window1", dispersion, "d1", 10)):
        reference = [single(x) for x in profile[key][1:]]
        assert len(reference) == len(result[name]) == POINTS*terms
        for point in range(POINTS):
            assert result[name][point*terms:(point+1)*terms] == [reference[(terms-1-k)*POINTS+point] for k in range(terms)]
    assert result["split"] == numbers(coulomb, "split_cheb")
    for m in range(6):
        reference = numbers(coulomb, f"far_r{m}_cheb")
        for i in range(101):
            assert abs(chebyshev(result[f"far{m}"], i/50-1)-chebyshev(reference, i/50-1))*CUTOFF**(2*m+1) < 1e-9
    keys = [(coulomb, "psi0"), (coulomb, "dipole_far_field_A0"), (coulomb, "quadrupole_far_field_B0"), (coulomb, "plasma_energy_factor"),
            (dispersion, "self_value"), (dispersion, "fourier_zero")]
    for value, (profile, key) in zip(result["self"], keys):
        assert abs(value/float(profile[key][0])-1) < 1e-12
    assert result["band"] == [float(coulomb["reciprocal_q_cut"][0]), float(dispersion["fourier_qmax"][0]), float(dispersion["fourier_nodes"][0])]
    for name, profile, key in (("moduli", coulomb, "inv_moduli90"), ("dispersion_moduli", dispersion, "inv_moduli42")):
        reference = numbers(profile, key)
        assert len(reference) == len(result[name]) and all(abs(a/b-1) < 2e-7 for a, b in zip(result[name], reference))
    reference = numbers(dispersion, "fourier_values")
    assert len(reference) == len(result["fourier"]) and all(abs(a-b) < 1e-13*reference[0] for a, b in zip(result["fourier"], reference))

    # For another cutoff, only the unit of length changes.

    ratio = CUTOFF/0.9
    assert result["self"][:4] == result["self_0.9"][:4] and result["band"] == result["band_0.9"]
    assert all(abs(target-10.2*length/0.9) < 1e-12 for target, length in zip(result["other_targets"], (3, 4, 5)))
    for i in range(4):
        assert result[f"window{i}"] == result[f"window{i}_0.9"]
    for m in range(6):
        assert all(abs(a*ratio**(2*m+1)-b) <= 1e-13*abs(b) for a, b in zip(result[f"far{m}"], result[f"far{m}_0.9"]))
    assert abs(result["self"][4]*ratio**6/result["self_0.9"][4]-1) < 1e-14
    assert all(abs(a*ratio**3-b) < 1e-13*reference[0] for a, b in zip(result["fourier"], result["fourier_0.9"]))

    # The direct space interactions vanish at the cutoff with all functions that follow from them.  The polynomials that the kernels
    # use for the dispersion agree with the complete function.

    for m, bare in enumerate(BARE):
        assert abs(bare-CUTOFF**(2*m+1)*chebyshev(result[f"far{m}"], 1)) < 1e-11*bare
    h6 = numbers(dispersion, "h6_cheb")
    jet, functions = 1.0, [h6]
    for j in range(6):
        assert abs(chebyshev(functions[-1], 1)-jet) < 1e-7
        jet *= -(j+3)
        functions.append(chebyshev_derivative(functions[-1]))
    for i in range(3001):
        for j in range(2):
            assert abs(result["dispersion_scalar"][2*i+j]-chebyshev(functions[j], i/1500-1)) < 1e-11

    # The grid must add what direct space leaves out of 1/r.  In reciprocal space, that is 1-k*integral(x*V(x)*sin(k*x)) times
    # the Fourier transform of 1/r, where V is the potential in direct space.

    samples = 600
    band = result["band"][0]
    direct = [1-CUTOFF*i/samples*chebyshev(result["far0"], 2*(i/samples)**2-1) for i in range(samples+1)]
    for i in range(1, 33):
        k = band*i/32
        rest = 1-k*simpson([v*math.sin(k*j/samples) for j, v in enumerate(direct)], 1.0)
        assert abs(rest-0.5*chebyshev(result["split"], 2*(k/band)**2-1)) < 1e-6

    # The same for 1/r^6.  Its grid part is H6 inside the cutoff and 1/r^6 outside.  For the integral over the outside, 1/x^5 is
    # written as an integral of t^4*exp(-t*x)/24.  The extended table is used for very fine meshes.

    dq = result["band"][1]/result["band"][2]
    inside = [(i/samples, (i/samples)*chebyshev(h6, 2*(i/samples)**2-1)) for i in range(samples+1)]
    times = [60*i/samples for i in range(samples+1)]
    for name, wave_numbers in (("fourier", (0.5, 2.0, 7.0, 16.0, 32.0)), ("extended", (2.0, 32.0, 40.0, 60.0))):
        for q in wave_numbers:
            value = simpson([v*math.sin(q*x) for x, v in inside], 1.0)
            value += simpson([t**4*math.exp(-t)*(t*math.sin(q)+q*math.cos(q))/(24*(t*t+q*q)) for t in times], 60.0)
            assert abs(result[name][round(q/dq)]-4*math.pi*value/(q*CUTOFF**3)) < 1e-8*reference[0]

    # The windows and their correction in reciprocal space.

    check_window(result["window0"], [(90, result["moduli"]), (81, result["moduli_odd"])], 1e-4)
    check_window(result["dispersion_window0"], [(42, result["dispersion_moduli"])], 1e-4)

    # The automatic meshes for the water boxes of the profiles are the published ones.

    targets = iter(result["targets"])
    for length, meshes in BOXES.items():
        assert tuple(next_fft_size(next(targets)) for _ in range(2)) == meshes
    assert result["requested"] == [30, 40, 50]
    print("Published functions, cutoff, transforms, self energies, window smoothness and automatic meshes checked")


if __name__ == "__main__":
    main()
