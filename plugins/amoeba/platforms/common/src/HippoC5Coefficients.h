#ifndef OPENMM_HIPPO_C5_COEFFICIENTS_H_
#define OPENMM_HIPPO_C5_COEFFICIENTS_H_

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

#include "EspDispersionSplit.h"
#include "HippoC3Coefficients.h"
#include "HippoD6C3Coefficients.h"
#include <array>
#include <cmath>
#include <iterator>
#include <memory>
#include <mutex>
#include <vector>

/**
 * This is the version of ESP that HippoNonbondedForce::ESPC5Kernel selects.  It has separate functions for the multipoles and
 * for the 1/r^6 dispersion.  Each splitting function is a polynomial of the squared distance whose first five derivatives are
 * continuous at the cutoff.  Each window function is a cubic B-spline convolved with a fitted function that covers one grid
 * spacing.  It covers five grid points and its first five derivatives are continuous.
 *
 * All values are dimensionless, so they apply to every cutoff and every mesh.  They come from the profiles
 * H21-C5-N90-C12.024-Q32-W14 and H21-C5-D6-N42-cs11.5-B96 in esp-pol-c5/reproducibility/source_data/c5/profiles.  The script
 * tools/esp/test_hippo_c5_coefficients.py compares the values to these files, and checks the properties described here.
 */
namespace hippoC5 {

/** The number of grid points covered by each window function along each axis. */
const int Order = 5;
/** The number of coefficients of each polynomial of the two window functions. */
const int WindowTerms = 15, DispersionWindowTerms = 11;
/**
 * The smallest number of grid points per cutoff distance of the automatic meshes.  With these densities, the meshes for the
 * water boxes of the profiles are the published ones.
 */
const double PointsPerCutoff = 10.2, DispersionPointsPerCutoff = 4.8;
/** The grid part of the multipole interactions is omitted for wave numbers larger than this divided by the cutoff. */
const double BandLimit = 32;

/**
 * The window function for the multipoles.  Element i contains the coefficients for grid point i, from the highest to the lowest
 * power.  The variable goes from -0.5 to 0.5 between two grid points.  The elements for the last two points follow from the
 * symmetry of the window.
 */
const float window[(Order+1)/2][WindowTerms] = {
    {
        5.2214518f, -0.004354131f, -6.743415f, -0.002964269f, 3.433893f, 0.005024512f, -0.8649748f, -0.0018432637f,
        0.11107227f, 0.0012835287f, 0.03392851f, -0.08422142f, 0.06342822f, -0.020801403f, 0.0025347888f
    },
    {
        -20.289207f, 0.008509568f, 26.202068f, 0.005827762f, -13.342183f, -0.009851243f, 3.3607097f, 0.0036126073f,
        -0.4315109f, -0.0025343003f, -0.1365631f, 0.16842312f, 0.24633725f, -0.45839375f, 0.19843626f
    },
    {
        30.13551f, 0, -38.917313f, 0, 19.816587f, 0, -4.991472f, 0, 0.6408771f, 0, 0.20526913f, 0, -0.61953074f, 0,
        0.59805757f
    }
};

/** The window function for the dispersion, in the same form. */
const float dispersionWindow[(Order+1)/2][DispersionWindowTerms] = {
    {
        0.1553398f, 0, -0.23179612f, 0, 0.13309062f, 0, 0.005309466f, -0.083333336f, 0.06636833f, -0.020024272f,
        0.0021790934f
    },
    {
        -0.6213592f, 0, 0.92718446f, 0, -0.53236246f, 0, -0.021237863f, 0.16666667f, 0.2345267f, -0.45995146f, 0.19799884f
    },
    {
        0.93203884f, 0, -1.3907768f, 0, 0.7985437f, 0, 0.031856798f, 0, -0.6017901f, 0, 0.5996441f
    }
};

/**
 * The part of the potential that is calculated on the grid is H(z)/cutoff for a unit charge, where z = (r/cutoff)^2.  These are
 * the coefficients of H in Chebyshev polynomials of 2*z-1.
 */
const double gridPotential[] = {
    1.638078114262864, -0.8291341141505548, 0.23788487574295403, -0.054734431207223745, 0.008623152832877576,
    -0.000738639182155048, 2.8074770630272465e-05, -1.1168439296551e-05, 7.689288094034889e-06, -6.1415231207238595e-06,
    3.5914096569636104e-06, -1.2174774335253448e-06, 2.428198388186442e-07, -3.197191733079819e-08, 3.0325610209617436e-09,
    -2.1990631225991993e-10, 1.271307480065733e-11, -6.039042202441099e-13, 2.2004924340511795e-14
};

/**
 * The Fourier transform of the same part, divided by half the one of 1/r.  These are the coefficients in Chebyshev polynomials
 * of 2*u^2-1, where u is the wave number divided by its largest value.
 */
const double split[] = {
    0.17398617338117706, -0.34075371491234935, 0.3198289133014581, -0.287308022908065, 0.24633861656732797,
    -0.2007513296839211, 0.15457831776088582, -0.11156497818872442, 0.07464361527164767, -0.04557829913920712,
    0.02493531128031055, -0.01202480880926345, 0.005058454070222471, -0.0018487478556308689, 0.0005875269059045077,
    -0.00016298931087427467, 3.968736531975111e-05, -8.534288956873726e-06, 1.6308192868548057e-06, -2.786014495223106e-07,
    4.279258275227102e-08, -5.94098943812444e-09, 7.491642016810944e-10, -8.619416036062249e-11, 9.085610754017782e-12
};

/**
 * The part of 1/r^6 that is calculated on the grid is H6(z)/cutoff^6, with z as above.  These are the coefficients of H6 in
 * Chebyshev polynomials of 2*z-1.
 */
const double dispersionGridPotential[] = {
    28.728148837737063, -44.5633881315537, 24.17110523340891, -9.70137562626998, 2.9352921518852084, -0.6730710151943049,
    0.11760061269207432, -0.01586021693229106, 0.0016818147573428757, -0.00014306306025671563, 9.951426223199782e-06,
    -5.759130936428044e-07, 2.8153482194261033e-08, -1.1779424136919792e-09, 4.250011461727632e-11, -1.2292125633165836e-12
};

/**
 * Expand the half of a symmetric window function that is stored above.
 */
template <int NumTerms>
inline std::vector<float> expandWindow(const float (&half)[(Order+1)/2][NumTerms]) {
    std::vector<float> result(Order*NumTerms);
    for (int i = 0; i < (Order+1)/2; i++)
        for (int j = 0; j < NumTerms; j++) {
            const int power = NumTerms-1-j;
            result[(Order-1-i)*NumTerms+j] = (power%2 == 0 ? half[i][j] : -half[i][j]);
            result[i*NumTerms+j] = half[i][j];
        }
    return result;
}

/**
 * Differentiate the polynomials of a window function.  Each of them has numTerms coefficients.
 */
inline std::vector<float> differentiateWindow(const std::vector<float>& polynomials, int numTerms) {
    std::vector<float> result;
    for (int i = 0; i < Order; i++)
        for (int j = 0; j < numTerms-1; j++)
            result.push_back((float) ((numTerms-1-j)*(double) polynomials[i*numTerms+j]));
    return result;
}

/**
 * Get the functions for the multipoles.
 *
 * @param cutoff   the cutoff distance in nm
 */
inline std::shared_ptr<hippoC3::Coefficients> createCoulomb(double cutoff) {
    std::shared_ptr<hippoC3::Coefficients> c(new hippoC3::Coefficients());
    c->id = "HIPPO-C5-Coulomb";
    c->path = c->fingerprint = "built-in";
    c->nearMode = "table";
    c->smoothness = 5;
    c->automatic = true;
    c->P = Order;
    c->grid = 0;
    c->cs = 12.024;
    c->cw = 0;  // The window function is not a prolate spheroidal wave function.
    c->cutoff = cutoff;
    c->reciprocalCut = BandLimit;
    c->spread[0] = expandWindow(window);
    c->order[0] = WindowTerms;
    for (int i = 1; i < 4; i++) {
        c->spread[i] = differentiateWindow(c->spread[i-1], c->order[i-1]);
        c->order[i] = c->order[i-1]-1;
    }
    c->split.assign(std::begin(split), std::end(split));

    // Find the grid part of the potential, and the functions that follow from it by applying -(1/r)*d/dr one to five times.

    c->h.assign(std::begin(gridPotential), std::end(gridPotential));
    std::vector<double> function = c->h;
    double center[3], scale = 1/cutoff;
    for (int i = 0; i < 6; i++) {
        if (i < 3)
            center[i] = hippoC3::evaluate(function, -1.0);
        c->far[i] = function;
        for (double& value : c->far[i])
            value *= scale;
        scale /= cutoff*cutoff;

        // With the cutoff as the unit of length, -(1/r)*d/dr is the same as -2*d/dz.

        function = hippoD6C3::derivativeCheb(function);
        for (double& value : function)
            value *= -2;
    }

    // The self energies depend on the values at the center.

    c->c0 = 1;
    c->psi0 = center[0];
    c->dipole = -center[1];
    c->quadrupole = center[2];

    // The energy of the neutralizing background is proportional to the volume integral of the potential in direct space.  This
    // many points are sufficient to integrate the polynomial exactly.

    double nodes[24], weights[24];
    hippopswf::legerts(24, nodes, weights);
    c->plasma = 0;
    for (int i = 0; i < 24; i++) {
        const double x = 0.5+0.5*nodes[i];
        c->plasma += 0.25*weights[i]*x*(1-x*hippoC3::evaluate(c->h, 2*x*x-1));
    }
    return c;
}

/**
 * Get the functions for the dispersion.
 *
 * @param cutoff   the cutoff distance in nm
 */
inline std::shared_ptr<hippoD6C3::Coefficients> createDispersion(double cutoff) {
    std::shared_ptr<hippoD6C3::Coefficients> c(new hippoD6C3::Coefficients());
    c->id = "HIPPO-C5-Dispersion";
    c->path = c->fingerprint = "built-in";
    c->evaluator = "hermite";
    c->smoothness = 5;
    c->automatic = true;
    c->P = Order;
    c->grid = c->coulombGrid = 0;
    c->cs = 11.5;
    c->cw = 0;
    c->cutoff = cutoff;
    c->spreadOrder = DispersionWindowTerms;
    c->d1Order = DispersionWindowTerms-1;
    c->spread = expandWindow(dispersionWindow);
    c->d1 = differentiateWindow(c->spread, DispersionWindowTerms);
    c->h.assign(std::begin(dispersionGridPotential), std::end(dispersionGridPotential));
    c->degree = c->h.size()-1;
    c->self = hippoD6C3::globalAt(c->h, 0).first/std::pow(cutoff, 6);

    // In direct space, the kernels divide the range of z into intervals and use a polynomial of degree 7 in each of them.  The
    // terms of higher order in the Taylor series are smaller than the rounding error.

    c->intervals = 4096;
    c->hermite.resize(8*c->intervals);
    std::vector<double> derivative = c->h;
    double scale = 1;
    for (int j = 0; j < 8; j++) {
        for (int i = 0; i < c->intervals; i++)
            c->hermite[8*i+j] = scale*hippoD6C3::globalAt(derivative, i/(double) c->intervals).first;
        derivative = hippoD6C3::derivativeCheb(derivative);
        scale /= (j+1)*c->intervals;
    }

    // Tabulate the Fourier transform.  It is the integral over the sphere inside the cutoff, where the grid part is H6, and over
    // the rest of space, where it is 1/r^6.

    c->nodes = 4096;
    c->qmax = 32;
    c->fourier.resize(c->nodes+4);
    const int numPoints = 32, numPanels = 2;
    double nodes[numPoints], weights[numPoints];
    hippopswf::legerts(numPoints, nodes, weights);
    std::vector<double> x, mass;
    for (int panel = 0; panel < numPanels; panel++)
        for (int i = 0; i < numPoints; i++) {
            x.push_back((panel+0.5+0.5*nodes[i])/numPanels);
            mass.push_back(0.5*weights[i]/numPanels*x.back()*x.back()*hippoD6C3::globalAt(c->h, x.back()*x.back()).first);
        }
    for (int j = 0; j < (int) c->fourier.size(); j++) {
        const double q = j*c->qmax/c->nodes;
        double inside = 0;
        for (int i = 0; i < (int) x.size(); i++)
            inside += mass[i]*(j == 0 ? 1.0 : std::sin(q*x[i])/(q*x[i]));
        c->fourier[j] = 4*M_PI/(cutoff*cutoff*cutoff)*(inside+OpenMM::EspDispersion::detail::inverseQuarticSincTail(q));
    }
    c->zero = c->fourier[0];
    return c;
}

/**
 * Get the number of grid points along each axis before it is rounded to a size that the FFT supports.
 *
 * @param lengths           the lengths of the box vectors in nm
 * @param cutoff            the cutoff distance in nm
 * @param pointsPerCutoff   the smallest number of grid points per cutoff distance of an automatic mesh
 * @param requested         the mesh dimensions selected by the user, or 0 for an automatic mesh
 */
inline std::array<double, 3> meshTargets(const std::array<double, 3>& lengths, double cutoff, double pointsPerCutoff,
        const std::array<int, 3>& requested) {
    std::array<double, 3> targets;
    for (int i = 0; i < 3; i++)
        targets[i] = (requested[i] == 0 ? lengths[i]*pointsPerCutoff/cutoff : requested[i]);
    return targets;
}

/**
 * Create the functions for a force, and store them where the solver looks for them.
 *
 * @param key      the kernel that computes the force
 * @param cutoff   the cutoff distance in nm
 */
inline void configure(const void* key, double cutoff) {
    const auto coulomb = createCoulomb(cutoff);
    const auto dispersion = createDispersion(cutoff);
    {
        std::lock_guard<std::mutex> lock(hippoC3::registryMutex());
        hippoC3::registry()[key] = coulomb;
    }
    std::lock_guard<std::mutex> lock(hippoD6C3::registryMutex());
    hippoD6C3::registry()[key] = dispersion;
}

} // namespace hippoC5

#endif /*OPENMM_HIPPO_C5_COEFFICIENTS_H_*/
