#include "HippoD6C3Coefficients.h"
#include <cassert>
#include <iomanip>
#include <iostream>

// Whether a fixed mesh is accepted for a cubic box.
static bool accepts(int order, double reciprocalCut, int grid, int dispersionGrid, double length, bool high) {
    hippoC3::Coefficients c;
    c.P = order;
    c.grid = grid;
    c.cutoff = 0.7;
    c.reciprocalCut = reciprocalCut;
    try {
        hippoC3::validateFixedMeshes(c, dispersionGrid, {{0.9*length, length, 0.9*length}}, 1e-5, high);
        return true;
    }
    catch (const std::runtime_error&) {
        return false;
    }
}

// The named presets must work in the box they were made for and in a slightly larger one, but not in a much larger one.
static void testFixedMeshes() {
    struct Preset {
        int order;
        double reciprocalCut;
        int grid, dispersionGrid;
        double length;
        bool high;
    };
    for (const Preset& p : {Preset{5, 16, 48, 30, 6.08393, false}, Preset{5, 16, 96, 60, 12.17231, false}, Preset{5, 18, 90, 42, 6.08393, true},
            Preset{5, 18, 180, 84, 12.17231, true}, Preset{5, 18, 360, 168, 24.34462, true}, Preset{6, 14.471, 42, 42, 6.08393, true},
            Preset{6, 14.471, 81, 80, 12.17231, true}}) {
        assert(accepts(p.order, p.reciprocalCut, p.grid, p.dispersionGrid, p.length, p.high));
        assert(accepts(p.order, p.reciprocalCut, p.grid, p.dispersionGrid, 1.05*p.length, p.high));
        assert(!accepts(p.order, p.reciprocalCut, p.grid, p.dispersionGrid, 1.15*p.length, p.high));
        if (p.order == 5)
            assert(!accepts(p.order, p.reciprocalCut, p.grid, p.dispersionGrid*4/5, p.length, p.high));
    }
}

int main(int argc, char** argv) {
    if (argc != 3 && argc != 4)
        return 1;
    testFixedMeshes();

    // Both axes land on the same FFT plateau. The selector must still retain
    // their different continuous targets and pass only their ceilings to FFT.
    const std::array<double, 3> lengths{{6.02, 6.08, 8.03}};
    std::vector<int> rounded;
    auto roundFFT = [&](int n) {
        rounded.push_back(n);
        return 4*((n+3)/4);
    };
    const auto chargeTargets = hippoC3::meshTargets(lengths, 0.7, 1e-5, false, false, {0, 0, 0});
    const auto dispersionTargets = hippoC3::meshTargets(lengths, 0.7, 1e-5, false, true, {0, 0, 0});
    auto mesh = hippoC3::fftMesh(chargeTargets, false, roundFFT);
    assert((rounded == std::vector<int>{47, 47, 62}));
    assert(mesh.target[0] < mesh.target[1] && mesh.fft[0] == 48 && mesh.fft[1] == 48);
    // Calibrate on the physical density, independently of the result of rounding
    // the Coulomb grid: scaling 48 would give a different dispersion ceiling.
    const auto disp = hippoC3::fftMesh(dispersionTargets, false, roundFFT);
    assert(disp.target[0] == lengths[0]*3.4/0.7 && rounded[3] == 30);
    assert(std::ceil(mesh.fft[0]*3.4/5.4) == 31);
    const auto requested = hippoC3::meshTargets(lengths, 0.82, 1e-4, false, true, {21, 35, 49});
    const auto explicitMesh = hippoC3::fftMesh(requested, true, roundFFT);
    assert((explicitMesh.fft == std::array<int, 3>{{24, 36, 52}}));
    if (argc == 4) {
        int key;
        for (double tolerance : {1e-5, 5e-7}) {
            const auto c = hippoC3::configure(&key, 5, 0.82, true, true, true, true, tolerance);
            const auto d = hippoD6C3::configure(&key, c);
            assert(c->automatic && d->automatic && c->cutoff == 0.82 && d->cutoff == 0.82);
            assert(c->tighterSplit == (tolerance < 1e-5));
            assert(c->reciprocalCut == (tolerance < 1e-5 ? 18 : 16));
            const auto baseC = hippoC3::load(c->path);
            const auto baseD = hippoD6C3::load(d->path);
            const double ratio = baseC->cutoff/c->cutoff;
            for (int m = 0; m <= 5; m++) {
                const double expected = hippoC3::farAt(*baseC, m, 0.4*baseC->cutoff)*std::pow(ratio, 2*m+1);
                assert(std::abs(hippoC3::farAt(*c, m, 0.4*c->cutoff)-expected) < 1e-10*std::abs(expected));
            }
            assert(std::abs(d->self-baseD->self*std::pow(ratio, 6)) < 1e-11*std::abs(d->self));
            assert(std::abs(d->zero-baseD->zero*std::pow(ratio, 3)) < 1e-11*std::abs(d->zero));
        }
        hippoD6C3::release(&key);
        hippoC3::release(&key);
    }
    auto c = hippoC3::load(argv[1]);
    auto d = hippoD6C3::load(argv[2]);
    std::cout << std::setprecision(17);
    for (int n : {30, 48, 49, 60, 63, 96}) {
        auto charge = hippoC3::fittedInverseModuli(n, 5, c->subcells, c->order[0], c->spread[0]);
        auto dispersion = hippoC3::fittedInverseModuli(n, 5, 1, d->spreadOrder, d->spread);
        for (int i = 0; i < n; i++)
            std::cout << "window " << n << ' ' << i << ' ' << charge[i] << ' ' << dispersion[i] << '\n';
    }
    const int original = d->fourier.size();
    const auto originalValues = d->fourier;
    hippoD6C3::extendFourier(*d, 70);
    assert(std::equal(originalValues.begin(), originalValues.end(), d->fourier.begin()));
    for (int i = original; i < d->nodes; i += 109)
        std::cout << "tail " << i*d->qmax/d->nodes << ' ' << d->fourier[i] << '\n';
}
