#ifndef OPENMM_AMOEBA_BUFFERED147_ESP_RECIPROCAL_H_
#define OPENMM_AMOEBA_BUFFERED147_ESP_RECIPROCAL_H_

#include "AmoebaBuffered147EspProfile.h"
#include "CommonAmoebaKernelSources.h"
#include "openmm/OpenMMException.h"
#include "openmm/Platform.h"
#include "openmm/common/ComputeArray.h"
#include "openmm/common/ComputeContext.h"
#include <array>
#include <cmath>
#include <limits>
#include <map>
#include <string>
#include <vector>

namespace OpenMM {

/**
 * Native CUDA reciprocal term for two-species periodic AMOEBA buffered 14-7.
 * Execute after updating posq with the reduced vdW sites, before redistributing
 * their forces. atomType uses the device order of the existing vdW kernel.
 */
class Buffered147EspReciprocal {
public:
    Buffered147EspReciprocal(ComputeContext& cc, ComputeArray& atomType, int type0, int type1,
            const Buffered147EspProfile& profile, const std::array<int, 2>& speciesCounts,
            const std::vector<mm_int2>& exclusions) : cc(cc) {
        const int grid = profile.grid;
        const double boxLength = profile.box, cutoff = profile.cutoff;
        const bool fittedWindow = !profile.windowCoefficients.empty();
        if (!cc.getUseMixedPrecision() || cc.getNumContexts() != 1 ||
                cc.getContextImpl()->getPlatform().getName() != "CUDA")
            throw OpenMMException("Buffered 14-7 ESP reciprocity requires one CUDA device in mixed precision");
        if (grid < 5 || 1LL*grid*grid > std::numeric_limits<int>::max()/grid ||
                !std::isfinite(boxLength) || boxLength <= 0 || !std::isfinite(cutoff) || cutoff <= 0 || type0 == type1)
            throw OpenMMException("Invalid buffered 14-7 ESP reciprocal parameters");
        const int meshCount = grid*grid*grid;
        spectrumCount = grid*grid*(grid/2+1);
        exclusionCount = static_cast<int>(exclusions.size());

        // cuFFT uses dense real storage and z-fast half-complex storage.
        // Each inverse is unnormalized, so influence already contains the
        // physical 1/V factor, with no additional transform normalization.
        grid0.initialize<float>(cc, meshCount, "buffered147Grid0");
        grid1.initialize<float>(cc, meshCount, "buffered147Grid1");
        spectrum0.initialize<mm_float2>(cc, spectrumCount, "buffered147Spectrum0");
        spectrum1.initialize<mm_float2>(cc, spectrumCount, "buffered147Spectrum1");
        const double n0 = speciesCounts[0], n1 = speciesCounts[1];
        const std::array<double, 3> zeroModeWeights{{0.5*n0*n0, n0*n1, 0.5*n1*n1}};
        const char* influenceNames[] = {"buffered147Influence00", "buffered147Influence01", "buffered147Influence11"};
        for (int i = 0; i < 3; i++) {
            if (profile.influence[i].size() != size_t(spectrumCount))
                throw OpenMMException("Invalid buffered 14-7 ESP reciprocal influence size");
            influenceArrays[i].initialize<float>(cc, spectrumCount, influenceNames[i]);
            if (fittedWindow) {
                // The fitted FP32 window can have a small partition-of-unity defect.
                // Use the exact species counts to evaluate its constant mode.
                auto influence = profile.influence[i];
                zeroModeEnergy += zeroModeWeights[i]*influence[0];
                influence[0] = 0;
                influenceArrays[i].upload(influence);
            }
            else
                influenceArrays[i].upload(profile.influence[i]);
        }
        fft = cc.createFFT(grid, grid, grid, true);

        std::map<std::string, std::string> defines;
        defines["BUFFERED147_NUM_ATOMS"] = cc.intToString(cc.getNumAtoms());
        defines["BUFFERED147_PADDED_ATOMS"] = cc.intToString(cc.getPaddedNumAtoms());
        defines["BUFFERED147_GRID"] = cc.intToString(grid);
        defines["BUFFERED147_BOX"] = cc.doubleToString(boxLength, true);
        defines["BUFFERED147_INV_BOX"] = cc.doubleToString(1/boxLength, true);
        defines["BUFFERED147_GRID_SCALE"] = cc.doubleToString(grid/boxLength, true);
        defines["BUFFERED147_INV_CUTOFF"] = cc.doubleToString(1/cutoff, true);
        defines["BUFFERED147_TYPE0"] = cc.intToString(type0);
        defines["BUFFERED147_TYPE1"] = cc.intToString(type1);
        defines["BUFFERED147_RADIAL_DEGREE"] = cc.intToString(profile.scalarSmoothness());
        if (fittedWindow) {
            defines["BUFFERED147_WINDOW_SUBCELLS"] = cc.intToString(profile.subcells);
            defines["BUFFERED147_WINDOW_DEGREE"] = cc.intToString(profile.windowDegree);
            windowArray.initialize<float>(cc, profile.windowCoefficients.size(), "buffered147WindowCoefficients");
            windowArray.upload(profile.windowCoefficients);
        }
        program = cc.compileProgram(CommonAmoebaKernelSources::buffered147Esp, defines);
        spread = program->createKernel("buffered147Spread");
        spread->addArg(cc.getPosq());
        spread->addArg(atomType);
        spread->addArg(grid0);
        spread->addArg(grid1);
        if (fittedWindow)
            spread->addArg(windowArray);
        convolve = program->createKernel("buffered147Convolve");
        convolve->addArg(spectrum0);
        convolve->addArg(spectrum1);
        for (auto& array : influenceArrays)
            convolve->addArg(array);
        convolve->addArg(spectrumCount);
        gather = program->createKernel("buffered147Gather");
        gather->addArg(cc.getPosq());
        gather->addArg(atomType);
        gather->addArg(grid0);
        gather->addArg(grid1);
        gather->addArg(cc.getLongForceBuffer());
        gather->addArg(cc.getEnergyBuffer());
        gather->addArg(); // Include forces.
        gather->addArg(); // Include energy.
        if (fittedWindow)
            gather->addArg(windowArray);

        if (exclusionCount != 0) {
            std::vector<double> coefficients;
            const int stride = profile.scalarSmoothness()+3;
            for (const auto& pair : profile.pairs)
                coefficients.insert(coefficients.end(), pair.begin(), pair.begin()+stride);
            pairParameters.initialize<double>(cc, coefficients.size(), "buffered147PairParameters");
            pairParameters.upload(coefficients);
            excludedPairs.initialize<mm_int2>(cc, exclusionCount, "buffered147ExcludedPairs");
            excludedPairs.upload(exclusions);
            originalToDevice.initialize<int>(cc, cc.getNumAtoms(), "buffered147OriginalToDevice");

            invertAtomIndex = program->createKernel("buffered147InvertAtomIndex");
            invertAtomIndex->addArg(cc.getAtomIndexArray());
            invertAtomIndex->addArg(originalToDevice);
            subtractExclusions = program->createKernel("buffered147SubtractExclusions");
            subtractExclusions->addArg(cc.getPosq());
            subtractExclusions->addArg(atomType);
            subtractExclusions->addArg(excludedPairs);
            subtractExclusions->addArg(originalToDevice);
            subtractExclusions->addArg(pairParameters);
            subtractExclusions->addArg(exclusionCount);
            subtractExclusions->addArg(cc.getLongForceBuffer());
            subtractExclusions->addArg(cc.getEnergyBuffer());
            subtractExclusions->addArg(); // Include forces.
            subtractExclusions->addArg(); // Include energy.
        }
    }

    double getZeroModeEnergy() const {
        return zeroModeEnergy;
    }

    void execute(bool includeForces, bool includeEnergy) {
        if ((!includeForces && !includeEnergy) || cc.getNumAtoms() == 0)
            return;
        cc.clearBuffer(grid0);
        cc.clearBuffer(grid1);
        spread->execute(cc.getNumAtoms());
        fft->execFFT(grid0, spectrum0, true);
        fft->execFFT(grid1, spectrum1, true);
        convolve->execute(spectrumCount);
        fft->execFFT(spectrum0, grid0, false);
        fft->execFFT(spectrum1, grid1, false);
        gather->setArg(6, static_cast<int>(includeForces));
        gather->setArg(7, static_cast<int>(includeEnergy));
        gather->execute(cc.getNumAtoms());
        if (exclusionCount != 0) {
            invertAtomIndex->execute(cc.getNumAtoms());
            subtractExclusions->setArg(8, static_cast<int>(includeForces));
            subtractExclusions->setArg(9, static_cast<int>(includeEnergy));
            subtractExclusions->execute(exclusionCount);
        }
    }

private:
    ComputeContext& cc;
    int spectrumCount, exclusionCount;
    ComputeArray grid0, grid1, spectrum0, spectrum1;
    std::array<ComputeArray, 3> influenceArrays;
    ComputeArray pairParameters, excludedPairs, originalToDevice, windowArray;
    double zeroModeEnergy = 0;
    FFT3D fft;
    ComputeProgram program;
    ComputeKernel spread, convolve, gather, invertAtomIndex, subtractExclusions;
};

} // namespace OpenMM

#endif // OPENMM_AMOEBA_BUFFERED147_ESP_RECIPROCAL_H_
