#ifndef OPENMM_AMOEBA_C5_COEFFICIENTS_H_
#define OPENMM_AMOEBA_C5_COEFFICIENTS_H_

/* -------------------------------------------------------------------------- *
 *                                   OpenMM                                   *
 * -------------------------------------------------------------------------- *
 * This is part of the OpenMM molecular simulation toolkit.                   *
 * See https://openmm.org/development.                                        *
 *                                                                            *
 * This program is free software: you can redistribute it and/or modify       *
 * it under the terms of the GNU Lesser General Public License as published   *
 * by the Free Software Foundation, either version 3 of the License, or       *
 * (at your option) any later version.                                        *
 *                                                                            *
 * This program is distributed in the hope that it will be useful,            *
 * but WITHOUT ANY WARRANTY; without even the implied warranty of             *
 * MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE.  See the              *
 * GNU Lesser General Public License for more details.                        *
 *                                                                            *
 * You should have received a copy of the GNU Lesser General Public License   *
 * along with this program.  If not, see <http://www.gnu.org/licenses/>.      *
 * -------------------------------------------------------------------------- */

#include "AmoebaEspPswf.h"
#include "HippoC3Mesh.h"
#include <array>
#include <cmath>
#include <iterator>
#include <vector>

/**
 * This is the version of ESP that AmoebaMultipoleForce::ESPC5Kernel selects.  The function that splits the interaction is a
 * combination of prolate spheroidal wave functions with c = 14.471.  The window function is a cubic B-spline convolved with a
 * fitted function that covers one grid spacing.  Their first five derivatives are continuous at the cutoff and at the ends of
 * the window.
 *
 * All values are dimensionless, so they apply to every cutoff.  They come from
 * esp-pol-c5/reproducibility/source_data/c5/profiles/A21_C5_C5_P5_N60.profile.  The c_w = 12.432 in that file is a label kept
 * from an earlier window.  The script tools/esp/test_amoeba_c5_coefficients.py compares the values to that file, and checks
 * the properties described here.
 */
namespace amoebaC5 {

/** The number of grid points covered by the window function along each axis. */
const int Order = 5;
/** The number of parts into which the space between two grid points is divided, each with its own polynomials. */
const int Subcells = 16;
/** The number of coefficients of each polynomial. */
const int WindowTerms = 8;
/** The grid part of the interaction is omitted for wave numbers larger than this divided by the cutoff. */
const double BandLimit = 18;
/** The smallest number of grid points per cutoff distance for which these functions are meant to be used. */
const double PointsPerCutoff = 9;

/**
 * The window function.  Element i*Subcells+j contains the coefficients for grid point i if the atom is in part j of the space
 * between two grid points, from the highest to the lowest power.  The variable goes from -0.5 to 0.5 within every part.  The
 * elements for the other half of the points follow from the symmetry of the window.
 */
const float window[(Order*Subcells)/2][WindowTerms] = {
    {-7.77044065e-08f, -4.87118346e-09f, 3.93334574e-07f, 6.61646595e-07f, -4.01923462e-05f, 0.000915726763f, -0.00958312768f, 0.0375414975f},
    {3.02401872e-08f, -1.2432892e-08f, -2.25286769e-07f, 9.02466581e-07f, -3.57969548e-05f, 0.00080156757f, -0.00786816981f, 0.0288348813f},
    {-1.2190263e-08f, 3.17918669e-08f, 5.55500357e-08f, 3.91250353e-07f, -3.37704005e-05f, 0.000697741576f, -0.00636981335f, 0.021733176f},
    {5.27538846e-10f, -2.19837428e-08f, 1.82059559e-08f, 7.26274436e-07f, -3.14452918e-05f, 0.000599550433f, -0.00507369405f, 0.0160278007f},
    {4.13880263e-09f, 7.52859819e-09f, -4.4118611e-08f, 5.71236797e-07f, -2.87384937e-05f, 0.000509450329f, -0.00396605814f, 0.0115229348f},
    {-3.73372178e-09f, 5.4866196e-09f, 3.6257795e-08f, 5.6101436e-07f, -2.66251736e-05f, 0.000426412531f, -0.00303123612f, 0.00803812686f},
    {3.90452254e-10f, -1.05612372e-08f, -6.17972062e-10f, 6.95666586e-07f, -2.40413301e-05f, 0.000350268179f, -0.00225585466f, 0.00540727749f},
    {2.60524158e-09f, 5.04196862e-09f, -2.88034236e-08f, 5.76707237e-07f, -2.14447628e-05f, 0.000282168068f, -0.00162472227f, 0.00347833452f},
    {-2.60524158e-09f, 5.04196862e-09f, 2.88034236e-08f, 5.76707237e-07f, -1.92453426e-05f, 0.000221132897f, -0.00112250971f, 0.00211489107f},
    {-3.90452254e-10f, -1.05612372e-08f, 6.17972062e-10f, 6.95666586e-07f, -1.66487735e-05f, 0.000167162725f, -0.000735517766f, 0.00119487697f},
    {3.73372178e-09f, 5.4866196e-09f, -3.6257795e-08f, 5.6101436e-07f, -1.40649308e-05f, 0.000121236742f, -0.000448417733f, 0.000610558549f},
    {-4.13880263e-09f, 7.52859819e-09f, 4.4118611e-08f, 5.71236797e-07f, -1.19516098e-05f, 8.22042421e-05f, -0.000246017415f, 0.000269846612f},
    {-5.27538846e-10f, -2.19837428e-08f, -1.82059559e-08f, 7.26274436e-07f, -9.24481355e-06f, 5.02340481e-05f, -0.000114944094f, 9.47003864e-05f},
    {1.2190263e-08f, 3.17918669e-08f, -5.55500357e-08f, 3.91250353e-07f, -6.91970399e-06f, 2.63548518e-05f, -3.95281422e-05f, 2.14313877e-05f},
    {-3.02401872e-08f, -1.2432892e-08f, 2.25286769e-07f, 9.02466581e-07f, -4.89314789e-06f, 8.11053542e-06f, -6.0153061e-06f, 1.71803856e-06f},
    {7.77044065e-08f, -4.87118346e-09f, -3.93334574e-07f, 6.61646595e-07f, -4.97757185e-07f, 1.99407324e-07f, -4.15812487e-08f, 3.56628171e-09f},
    {3.10817626e-07f, 1.94847338e-08f, -1.5733383e-06f, -2.64658638e-06f, 0.000120079283f, -0.000794254651f, -0.031797532f, 0.441747874f},
    {-1.20960749e-07f, 4.97315682e-08f, 9.01147075e-07f, -3.60986633e-06f, 0.000102497717f, -0.00045968825f, -0.0330421329f, 0.409272254f},
    {4.87610521e-08f, -1.27167468e-07f, -2.22200143e-07f, -1.56500141e-06f, 9.43915002e-05f, -0.000166454556f, -0.033664465f, 0.375870168f},
    {-2.11015538e-09f, 8.79349713e-08f, -7.28238234e-08f, -2.90509774e-06f, 8.50910583e-05f, 0.000104239589f, -0.0337219872f, 0.342131764f},
    {-1.65552105e-08f, -3.01143928e-08f, 1.76474444e-07f, -2.28494719e-06f, 7.42638731e-05f, 0.000342569751f, -0.0332697183f, 0.308596224f},
    {1.49348871e-08f, -2.19464784e-08f, -1.4503118e-07f, -2.24405744e-06f, 6.58105928e-05f, 0.000552650657f, -0.0323703364f, 0.27574119f},
    {-1.56180902e-09f, 4.22449489e-08f, 2.47188825e-09f, -2.78266634e-06f, 5.5475215e-05f, 0.000735157693f, -0.0310773291f, 0.24398692f},
    {-1.04209663e-08f, -2.01678745e-08f, 1.15213695e-07f, -2.30682895e-06f, 4.5088942e-05f, 0.000885487942f, -0.0294514671f, 0.213697478f},
    {1.04209663e-08f, -2.01678745e-08f, -1.15213695e-07f, -2.30682895e-06f, 3.62912651e-05f, 0.0010075582f, -0.0275540687f, 0.185174376f},
    {1.56180902e-09f, 4.22449489e-08f, -2.47188825e-09f, -2.78266634e-06f, 2.59049921e-05f, 0.00110136869f, -0.0254399274f, 0.158661723f},
    {-1.49348871e-08f, -2.19464784e-08f, 1.4503118e-07f, -2.24405744e-06f, 1.55696198e-05f, 0.00116300222f, -0.0231703576f, 0.134346321f},
    {1.65552105e-08f, -3.01143928e-08f, -1.76474444e-07f, -2.28494719e-06f, 7.11633675e-06f, 0.00119706197f, -0.0208061319f, 0.112352401f},
    {2.11015538e-09f, 8.79349713e-08f, 7.28238234e-08f, -2.90509774e-06f, -3.71084866e-06f, 0.00120287237f, -0.0184007362f, 0.0927479789f},
    {-4.87610521e-08f, -1.27167468e-07f, 2.22200143e-07f, -1.56500141e-06f, -1.30112885e-05f, 0.00117631885f, -0.016016854f, 0.0755436569f},
    {1.20960749e-07f, 4.97315682e-08f, -9.01147075e-07f, -3.60986633e-06f, -2.1117512e-05f, 0.00112722581f, -0.0137094986f, 0.0606885925f},
    {-3.10817626e-07f, 1.94847338e-08f, 1.5733383e-06f, -2.64658638e-06f, -3.8699076e-05f, 0.00103679998f, -0.0115361279f, 0.048080869f},
    {-4.66226425e-07f, -2.92271007e-08f, 2.36000756e-06f, 3.9698798e-06f, -0.000119083772f, -0.00115847157f, 0.0298444908f, 0.472629756f},
    {1.81441123e-07f, -7.45973523e-08f, -1.35172058e-06f, 5.41479949e-06f, -9.27114233e-05f, -0.00147721567f, 0.0271947868f, 0.501202524f},
    {-7.31415781e-08f, 1.90751209e-07f, 3.33300193e-07f, 2.347502e-06f, -8.05520904e-05f, -0.0017339607f, 0.0239778943f, 0.526831567f},
    {3.16523319e-09f, -1.31902453e-07f, 1.09235728e-07f, 4.3576465e-06f, -6.66014312e-05f, -0.00195689639f, 0.0202799998f, 0.54899776f},
    {2.48328167e-08f, 4.51715891e-08f, -2.64711673e-07f, 3.42742055e-06f, -5.03606498e-05f, -0.00213128631f, 0.0161836278f, 0.567258596f},
    {-2.24023289e-08f, 3.29197185e-08f, 2.1754677e-07f, 3.36608628e-06f, -3.76807293e-05f, -0.00226330222f, 0.0117827952f, 0.581263781f},
    {2.34271358e-09f, -6.33674233e-08f, -3.70783226e-09f, 4.17399951e-06f, -2.21776681e-05f, -0.00235395716f, 0.00715773879f, 0.590749204f},
    {1.56314499e-08f, 3.02518117e-08f, -1.72820549e-07f, 3.46024353e-06f, -6.59825901e-06f, -0.00239634723f, 0.00239961245f, 0.595534921f}
};

/**
 * The part of the potential that is calculated on the grid is H(z)/cutoff for a unit charge, where z = (r/cutoff)^2.  These are
 * the coefficients of H in Chebyshev polynomials of 2*z-1.
 */
const double gridPotential[] = {
    1.6687981502054035, -0.8802442490631898, 0.26610737349162367, -0.0627960419272434,
    0.007096216134939754, 0.0022200089679111266, -0.0016374458946242095, 0.000576427236954008,
    -0.00014492204041045284, 2.84062585823055e-05, -4.389088327434041e-06, 4.99719830727158e-07,
    -3.407680061663113e-08, -2.919802951380621e-10, 4.261996758967032e-10, -6.478683793978987e-11,
    6.3711272635369345e-12, -4.784780291013107e-13, 2.5483491135061455e-14
};

/**
 * The Fourier transform of the same part, divided by half the one of 1/r.  These are the coefficients in Chebyshev polynomials
 * of 2*u^2-1, where u is the wave number divided by its largest value.
 */
const double split[] = {
    0.3250467040863224, -0.6097331207469947, 0.4893446005325961, -0.3191755254095508,
    0.1637557170325002, -0.06564892700794918, 0.020749633725369226, -0.005250237614890393,
    0.0010813873299281406, -0.00018423279683191116, 2.6343030348194957e-05, -3.202740944817891e-06,
    3.349105942884835e-07, -3.042980289674098e-08, 2.4240304892553826e-09, -1.7065304476939437e-10,
    1.0693100202264937e-11
};

/**
 * Evaluate a sum of Chebyshev polynomials.
 */
inline double evaluateChebyshev(const double* coefficients, int numTerms, double t) {
    double b1 = 0, b2 = 0;
    for (int i = numTerms-1; i > 0; i--) {
        const double b = 2*t*b1-b2+coefficients[i];
        b2 = b1;
        b1 = b;
    }
    return coefficients[0]+t*b1-b2;
}

/**
 * Evaluate the part of the potential that is calculated on the grid, and the functions that follow from it by applying
 * -(1/r)*d/dr one to five times.  The distance and the results are in units for which the cutoff is 1.
 */
inline std::array<double, 6> evaluateGridPotential(double r) {
    std::vector<double> coefficients(std::begin(gridPotential), std::end(gridPotential));
    std::array<double, 6> result;
    for (int i = 0; i < 6; i++) {
        const int numTerms = coefficients.size();
        result[i] = evaluateChebyshev(coefficients.data(), numTerms, 2*r*r-1);

        // -(1/r)*d/dr is the same as -4*d/dt for a function of t = 2*r^2-1.

        std::vector<double> derivative(numTerms+1, 0.0);
        for (int j = numTerms-1; j > 0; j--)
            derivative[j-1] = derivative[j+1]-8*j*coefficients[j];
        derivative[0] *= 0.5;
        derivative.resize(numTerms-1);
        coefficients = derivative;
    }
    return result;
}

/**
 * Evaluate the functions that replace the factors 1, 1, 3, 15, 105 and 945 of 1/r, 1/r^3, ..., 1/r^11 in direct space.
 *
 * @param x     the distance divided by the cutoff
 */
inline std::array<double, 6> evaluateDirectScales(double x) {
    std::array<double, 6> scales = evaluateGridPotential(x);
    double factor = 1, power = x;
    for (int i = 0; i < 6; i++) {
        scales[i] = factor-power*scales[i];
        factor *= 2*i+1;
        power *= x*x;
    }
    return scales;
}

/**
 * Get the coefficients in the form used by the solver.  There are Subcells polynomials for each grid point, and c_s is the band
 * limit.  The members that describe prolate spheroidal wave functions are 0.
 */
inline pswf::EspCoefficients createCoefficients() {
    pswf::EspCoefficients result = {};
    result.P = Order;
    result.c = result.c_s = BandLimit;

    // The window function and its derivatives with respect to the position in units of the grid spacing.

    result.spread_poly_order = WindowTerms;
    result.spread_coeffs.resize(Order*Subcells*WindowTerms);
    const int last = Order*Subcells-1;
    for (int i = 0; i < Order*Subcells/2; i++)
        for (int j = 0; j < WindowTerms; j++) {
            const int power = WindowTerms-1-j;
            result.spread_coeffs[i*WindowTerms+j] = window[i][j];
            result.spread_coeffs[(last-i)*WindowTerms+j] = (power%2 == 0 ? window[i][j] : -window[i][j]);
        }
    auto differentiate = [](const std::vector<float>& polynomials, int numTerms) {
        std::vector<float> derivatives;
        for (int i = 0; i < Order*Subcells; i++)
            for (int j = 0; j < numTerms-1; j++)
                derivatives.push_back((float) (Subcells*(numTerms-1-j)*(double) polynomials[i*numTerms+j]));
        return derivatives;
    };
    result.spread_der_poly_order = WindowTerms-1;
    result.spread_der2_poly_order = WindowTerms-2;
    result.spread_der3_poly_order = WindowTerms-3;
    result.spread_der_coeffs = differentiate(result.spread_coeffs, WindowTerms);
    result.spread_der2_coeffs = differentiate(result.spread_der_coeffs, WindowTerms-1);
    result.spread_der3_coeffs = differentiate(result.spread_der2_coeffs, WindowTerms-2);

    // The solver uses Chebyshev polynomials of 2*u-1 for the split.  It is a polynomial of u, so this changes nothing but the
    // last digits.

    const int splitTerms = sizeof(split)/sizeof(split[0]);
    const int numTerms = 2*splitTerms-1;
    for (int i = 0; i < numTerms; i++) {
        double sum = 0;
        for (int j = 0; j < numTerms; j++) {
            const double angle = M_PI*(j+0.5)/numTerms;
            const double u = 0.5+0.5*cos(angle);
            sum += evaluateChebyshev(split, splitTerms, 2*u*u-1)*cos(i*angle);
        }
        result.split_fourier_cheb_coeffs.push_back((i == 0 ? 1.0 : 2.0)*sum/numTerms);
    }
    while (fabs(result.split_fourier_cheb_coeffs.back()) < 1e-10)
        result.split_fourier_cheb_coeffs.pop_back();
    result.split_fourier_cheb_order = result.split_fourier_cheb_coeffs.size();

    // The self energies depend on the potential and its derivatives at the center.

    const std::array<double, 6> center = evaluateGridPotential(0);
    result.c0 = 1;
    result.psi0 = center[0];
    result.dipole_far_field_A0 = -center[1];
    result.quadrupole_far_field_B0 = center[2];

    // The energy of the neutralizing background is proportional to the volume integral of the potential in direct space.  This
    // many points are sufficient to integrate the polynomial exactly.

    double nodes[24], weights[24];
    pswf::legerts(24, nodes, weights);
    for (int i = 0; i < 24; i++) {
        const double x = 0.5+0.5*nodes[i];
        result.plasma_energy_factor += 0.25*weights[i]*x*evaluateDirectScales(x)[0];
    }
    return result;
}

/**
 * Compute the reciprocal of the squared Fourier transform of the window function for all wave numbers along one axis.
 *
 * @param gridSize    the number of grid points along the axis
 */
inline std::vector<float> computeInverseModuli(int gridSize, const pswf::EspCoefficients& coefficients) {
    return hippoC3::fittedInverseModuli(gridSize, Order, Subcells, WindowTerms, coefficients.spread_coeffs);
}

} // namespace amoebaC5

#endif /*OPENMM_AMOEBA_C5_COEFFICIENTS_H_*/
