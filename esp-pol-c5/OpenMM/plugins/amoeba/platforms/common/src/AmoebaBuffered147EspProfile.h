#ifndef OPENMM_AMOEBA_BUFFERED147_ESP_PROFILE_H_
#define OPENMM_AMOEBA_BUFFERED147_ESP_PROFILE_H_

#include <array>
#include <cmath>
#include <cstdint>
#include <fstream>
#include <iomanip>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>

namespace OpenMM {

/** Immutable radial coefficients and r2c multipliers for a fixed cubic cell. */
struct Buffered147EspProfile {
    int version, grid, atoms;
    double box, cutoff;
    // Each row is R, epsilon, and coefficients c0 through c5 in kJ/mol.
    // Version 1 stores four coefficients, with c4 and c5 implicitly zero.
    std::array<std::array<double, 8>, 3> pairs{};
    std::array<std::vector<float>, 3> influence;
    std::string fingerprint;
    enum Window { BSpline = 0, HippoQuartic = 1, C5P5 = 2 };
    Window window = BSpline;
    int subcells = 0, windowDegree = 0;
    // Increasing distance cell, then increasing powers of the centered local coordinate.
    std::vector<float> windowCoefficients;

    int scalarSmoothness() const {
        return version == 1 ? 3 : 5;
    }

    const char* windowName() const {
        switch (window) {
            case BSpline:
                return "bspline";
            case HippoQuartic:
                return "hippo_quartic";
            case C5P5:
                return "c5_p5";
        }
        throw std::logic_error("invalid buffered 14-7 runtime window");
    }

    static Buffered147EspProfile load(const std::string& path) {
        const std::uint16_t endianness = 1;
        if (*reinterpret_cast<const unsigned char*>(&endianness) != 1)
            throw std::runtime_error("buffered 14-7 ESP profile requires a little-endian host");
        std::ifstream in(path, std::ios::binary);
        if (!in)
            throw std::runtime_error("cannot open buffered 14-7 ESP profile " + path);
        std::uint64_t hash = 14695981039346656037ULL;
        const auto readBlock = [&in, &hash](void* value, std::size_t size) {
            char* bytes = static_cast<char*>(value);
            if (!in.read(bytes, static_cast<std::streamsize>(size)))
                throw std::runtime_error("incomplete buffered 14-7 ESP profile");
            for (std::size_t i = 0; i < size; i++) {
                hash ^= static_cast<unsigned char>(bytes[i]);
                hash *= 1099511628211ULL;
            }
        };
        char magic[8];
        std::uint32_t version, mesh, particles;
        readBlock(magic, sizeof(magic));
        readBlock(&version, sizeof(version));
        readBlock(&mesh, sizeof(mesh));
        readBlock(&particles, sizeof(particles));
        if (std::string(magic, sizeof(magic)) != "AMVDW147" || (version != 1 && version != 2) ||
                mesh < 8 || mesh > 128 || particles == 0 || particles > 1000000000)
            throw std::runtime_error("invalid buffered 14-7 ESP profile header");
        Buffered147EspProfile profile;
        profile.version = static_cast<int>(version);
        profile.grid = static_cast<int>(mesh);
        profile.atoms = static_cast<int>(particles);
        readBlock(&profile.box, sizeof(profile.box));
        readBlock(&profile.cutoff, sizeof(profile.cutoff));
        if (!std::isfinite(profile.box) || !std::isfinite(profile.cutoff) ||
                profile.cutoff <= 0 || profile.box <= 2*profile.cutoff)
            throw std::runtime_error("invalid buffered 14-7 periodic cell or split radius");
        if (version == 2) {
            std::uint32_t window, subcells, degree;
            readBlock(&window, sizeof(window));
            readBlock(&subcells, sizeof(subcells));
            readBlock(&degree, sizeof(degree));
            const bool spline = window == BSpline && subcells == 0 && degree == 0;
            const bool quartic = window == HippoQuartic && subcells > 0 && subcells <= 256 && degree == 4;
            const bool c5 = window == C5P5 && subcells == 1 && degree == 8;
            if (!spline && !quartic && !c5)
                throw std::runtime_error("invalid buffered 14-7 window metadata");
            profile.window = static_cast<Window>(window);
            profile.subcells = static_cast<int>(subcells);
            profile.windowDegree = static_cast<int>(degree);
        }
        for (auto& pair : profile.pairs) {
            readBlock(pair.data(), (2+1+profile.scalarSmoothness())*sizeof(double));
            for (double value : pair)
                if (!std::isfinite(value))
                    throw std::runtime_error("nonfinite buffered 14-7 radial coefficient");
            if (pair[0] <= 0 || pair[1] < 0)
                throw std::runtime_error("invalid buffered 14-7 pair parameters");
        }
        const std::size_t elements = mesh*mesh*(mesh/2+1);
        for (auto& matrix : profile.influence) {
            matrix.resize(elements);
            readBlock(matrix.data(), elements*sizeof(float));
            for (float value : matrix)
                if (!std::isfinite(value))
                    throw std::runtime_error("nonfinite buffered 14-7 FFT multiplier");
        }
        if (profile.subcells != 0) {
            auto& coefficients = profile.windowCoefficients;
            coefficients.resize(5*profile.subcells*(profile.windowDegree+1));
            readBlock(coefficients.data(), coefficients.size()*sizeof(float));
            for (float value : coefficients)
                if (!std::isfinite(value))
                    throw std::runtime_error("nonfinite buffered 14-7 window coefficient");
        }
        if (in.peek() != std::char_traits<char>::eof())
            throw std::runtime_error("trailing data in buffered 14-7 ESP profile");
        std::ostringstream name;
        name << "fnv1a64:" << std::hex << std::setw(16) << std::setfill('0') << hash;
        profile.fingerprint = name.str();
        return profile;
    }
};

} // namespace OpenMM

#endif // OPENMM_AMOEBA_BUFFERED147_ESP_PROFILE_H_
