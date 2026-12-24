#ifndef OPENMM_HIPPO_C3_MESH_H_
#define OPENMM_HIPPO_C3_MESH_H_

#include "HippoEspPswf.h"
#include <algorithm>
#include <array>
#include <cmath>
#include <limits>
#include <locale>
#include <sstream>
#include <stdexcept>
#include <vector>

namespace hippoC3 {

struct Mesh {
    std::array<double, 3> target{};
    std::array<int, 3> fft{};
};

// Scale the continuous fifth-order PME grid estimate relative to the calibration
// tolerance. The two fitted splits have independent sampling densities (planes
// per cutoff). The lower bounds retain the charge spectrum and dispersion window.
inline std::array<double, 3> meshTargets(const std::array<double, 3>& lengths, double cutoff, double tolerance,
        bool high, bool dispersion, const std::array<int, 3>& requested, double reciprocalCut=16) {
    const double relative = std::pow(1e-5/tolerance, 0.2)*std::sqrt(std::log(2*tolerance)/std::log(2e-5));
    const double density = dispersion ? (high ? 4.8 : 3.4) : (high ? 10.2 : 5.4);
    const double minimum = high ? density : (dispersion ? 2.9 : reciprocalCut/std::acos(-1.0));
    std::array<double, 3> targets;
    for (int i = 0; i < 3; i++)
        targets[i] = requested[i] ? requested[i] : lengths[i]*std::max(minimum, density*relative)/cutoff;
    return targets;
}

template<class RoundFFT>
inline Mesh fftMesh(const std::array<double, 3>& targets, bool explicitSize, RoundFFT roundFFT) {
    const int maxVolume = std::numeric_limits<int>::max()/2;
    Mesh mesh;
    mesh.target = targets;
    for (int i = 0; i < 3; i++) {
        const double points = std::max(explicitSize ? 10.0 : 16.0, std::ceil(targets[i]));
        if (!std::isfinite(mesh.target[i]) || mesh.target[i] <= 0 || points > maxVolume/100)
            throw std::invalid_argument("HIPPO C3 mesh dimension is out of range");
        mesh.fft[i] = roundFFT(static_cast<int>(points));
    }
    if (static_cast<long long>(mesh.fft[0])*mesh.fft[1] > maxVolume/mesh.fft[2])
        throw std::invalid_argument("HIPPO C3 mesh volume is out of range");
    return mesh;
}

template<class T> inline std::string axes(const std::array<T, 3>& values) {
    std::ostringstream out;
    out.imbue(std::locale::classic());
    out.precision(17);
    out << '[' << values[0] << ',' << values[1] << ',' << values[2] << ']';
    return out.str();
}

// Cosine transform of the actual centered, piecewise FP32 assignment polynomial.
// Each lane is stored in descending powers for Horner. Subcells advance in
// particle-coordinate order inside a lane, while stencil lanes run backwards.
inline std::vector<float> fittedInverseModuli(int n, int support, int cells, int order,
        const std::vector<float>& spread) {
    const int quadrature = 16;
    double nodes[quadrature], weights[quadrature];
    hippopswf::legerts(quadrature, nodes, weights);
    std::vector<double> position, mass;
    for (int lane = 0; lane < support; lane++) {
        for (int cell = 0; cell < cells; cell++) {
            const float* a = &spread[(lane*cells+cell)*order];
            for (int k = 0; k < quadrature; k++) {
                const double u = 0.5*nodes[k];
                double value = a[0];
                for (int j = 1; j < order; j++)
                    value = value*u+a[j];
                position.push_back(0.5*support-1-lane+(cell+0.5+u)/cells);
                mass.push_back(value*weights[k]/(2*cells));
            }
        }
    }
    std::vector<float> inverse(n);
    for (int m = 0; m <= n/2; m++) {
        const double q = 2*std::acos(-1.0)*m/n;
        double response = 0;
        for (size_t i = 0; i < mass.size(); i++)
            response += mass[i]*std::cos(q*position[i]);
        if (!std::isfinite(response) || response <= 0)
            throw std::runtime_error("HIPPO C3 fitted window has an invalid Fourier response");
        inverse[m] = inverse[(n-m)%n] = static_cast<float>(1/(response*response));
    }
    return inverse;
}

} // namespace hippoC3
#endif
