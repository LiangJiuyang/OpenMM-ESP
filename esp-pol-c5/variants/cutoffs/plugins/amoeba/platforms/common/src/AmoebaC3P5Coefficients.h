#ifndef OPENMM_AMOEBA_C3_P5_COEFFICIENTS_H_
#define OPENMM_AMOEBA_C3_P5_COEFFICIENTS_H_

#include "AmoebaEspPswf.h"
#include "HippoC3Coefficients.h"
#include <array>
#include <cmath>
#include <limits>
#include <memory>
#include <stdexcept>
#include <string>
#include <vector>

namespace amoebaC3P5 {

struct Parameters {
    std::shared_ptr<hippoC3::Coefficients> source;
    int grid;
    double cutoff;
};

inline Parameters load(const std::string& path, int grid, double cutoff, bool analytic=false) {
    if (analytic && (grid<16 || grid>512 || !std::isfinite(cutoff) ||
            (std::abs(cutoff-0.6)>1e-12 && std::abs(cutoff-0.7)>1e-12 && std::abs(cutoff-0.8)>1e-12 && std::abs(cutoff-0.9)>1e-12 && std::abs(cutoff-1.0)>1e-12 && std::abs(cutoff-1.1)>1e-12 && std::abs(cutoff-1.2)>1e-12)))
        throw std::runtime_error("AMOEBA analytic Coulomb diagnostic requires 60^3 and 0.9 nm");
    auto source = hippoC3::load(path, analytic);
    if (analytic && source->scalarSmoothness==3 && source->id!="P5CsCwScan_cs14.471_cw12.432_N90_degree4")
        throw std::runtime_error("AMOEBA analytic C3 control requires the production P5 profile");
    if (source->P != 5 || (source->windowSmoothness==5 ? source->subcells!=16 : source->subcells!=256))
        throw std::runtime_error("AMOEBA C3/P5 requires a quartic P5 profile with 256 subcells per lane");
    if (grid < source->P || !std::isfinite(cutoff) || cutoff <= 0)
        throw std::runtime_error("AMOEBA C3/P5 requires a valid mesh and a positive finite cutoff");
    return {source, grid, cutoff};
}

inline std::string analyticNearSource(const Parameters& parameters) {
    auto physical = *parameters.source;
    const double ratio = physical.cutoff/parameters.cutoff;
    physical.cutoff = parameters.cutoff;
    for (int m = 0; m < 6; ++m)
        for (double& coefficient : physical.far[m])
            coefficient *= std::pow(ratio, 2*m+1);
    return hippoC3::nearHelper(physical);
}

inline void apply(const Parameters& parameters, pswf::EspCoefficients& coefficients) {
    const auto& source = *parameters.source;
    coefficients = pswf::EspCoefficients{};
    coefficients.P = source.P;
    coefficients.c = coefficients.c_s = source.cs;
    coefficients.c_w = source.cw;
    // The host already applies the target cutoff powers to these dimensionless constants.
    coefficients.psi0 = source.psi0;
    coefficients.c0 = source.c0;
    coefficients.dipole_far_field_A0 = source.dipole;
    coefficients.quadrupole_far_field_B0 = source.quadrupole;
    coefficients.plasma_energy_factor = source.plasma;
    coefficients.spread_poly_order = source.order[0];
    coefficients.spread_der_poly_order = source.order[1];
    coefficients.spread_der2_poly_order = source.order[2];
    coefficients.spread_der3_poly_order = source.order[3];
    coefficients.spread_coeffs = source.spread[0];
    coefficients.spread_der_coeffs = source.spread[1];
    coefficients.spread_der2_coeffs = source.spread[2];
    coefficients.spread_der3_coeffs = source.spread[3];
    coefficients.split_fourier_cheb_order = static_cast<int>(source.split.size());
    coefficients.split_fourier_cheb_coeffs = source.split;
}

inline std::vector<float> inverseModuli(const Parameters& parameters, int n) {
    const auto& source = *parameters.source;
    if (n < source.P)
        throw std::runtime_error("AMOEBA C3/P5 mesh must accommodate the full stencil");
    // Integrate the actual stored window in mesh units. The profile stores
    // lanes in reverse spatial order and bins within each lane in ascending order.
    constexpr int quadratureOrder = 12;
    double nodes[quadratureOrder], weights[quadratureOrder];
    pswf::legerts(quadratureOrder, nodes, weights);
    const int order = source.order[0];
    const double halfBin = 0.5/source.subcells;
    const int samples = source.P*source.subcells*quadratureOrder;
    std::vector<double> x(samples), weightedValue(samples);
    int sample = 0;
    for (int lane = source.P-1; lane >= 0; --lane) {
        for (int bin = 0; bin < source.subcells; ++bin) {
            const double center = (source.P-2)*0.5-lane+(bin+0.5)/source.subcells;
            const float* polynomial = &source.spread[0][(lane*source.subcells+bin)*order];
            for (int j = 0; j < quadratureOrder; ++j) {
                const double t = 0.5*nodes[j];
                double value = polynomial[0];
                for (int d = 1; d < order; ++d)
                    value = value*t+polynomial[d];
                x[sample] = center+t/source.subcells;
                weightedValue[sample] = value*weights[j]*halfBin;
                ++sample;
            }
        }
    }

    std::vector<float> inverse(n);
    const double frequencyStep = 2*std::acos(-1.0)/n;
    for (int k = 0; k <= n/2; ++k) {
        const double frequency = k*frequencyStep;
        double response = 0;
        for (int j = 0; j < samples; ++j)
            response += weightedValue[j]*std::cos(frequency*x[j]);
        if (!std::isfinite(response) || response <= 1e-3)
            throw std::runtime_error("AMOEBA C3/P5 fitted window has an invalid Fourier response");
        inverse[k] = static_cast<float>(1/(response*response));
        if (k != 0)
            inverse[n-k] = inverse[k];
    }
    return inverse;
}

inline void tables(const Parameters& parameters, int points,
        std::array<std::vector<float>, 6>& direct, std::array<std::vector<float>, 6>& correction) {
    if (points <= 0 || points > std::numeric_limits<int>::max()-4)
        throw std::runtime_error("AMOEBA C3/P5 requires a positive radial table size");
    const auto& source = *parameters.source;
    const double bare[6] = {1, 1, 3, 15, 105, 945};
    for (int m = 0; m < 6; ++m) {
        direct[m].assign(points+4, 0.0f);
        correction[m].assign(points+4, static_cast<float>(-bare[m]));
        direct[m][0] = static_cast<float>(bare[m]);
        correction[m][0] = 0.0f;
    }
    // Each table stores the radial coefficient times r^(2m+1). The
    // source-to-target conversion of r cancels that of the radial coefficient,
    // so the stored values can be formed in source units at the same r/cutoff.
    // Retain the inner limit at cutoff for m=4 and m=5.
    for (int i = 1; i <= points; ++i) {
        const double x = static_cast<double>(i)/points;
        const double r = x*source.cutoff;
        const double r2 = r*r;
        const double t = 2*x*x-1;
        double power = r;
        for (int m = 0; m < 6; ++m) {
            const double value = -power*hippoC3::evaluate(source.far[m], t);
            correction[m][i] = static_cast<float>(value);
            direct[m][i] = static_cast<float>(bare[m]+value);
            if (!std::isfinite(correction[m][i]) || !std::isfinite(direct[m][i]))
                throw std::runtime_error("AMOEBA C3/P5 radial coefficient exceeds table precision");
            power *= r2;
        }
    }
}

} // namespace amoebaC3P5

#endif // OPENMM_AMOEBA_C3_P5_COEFFICIENTS_H_
