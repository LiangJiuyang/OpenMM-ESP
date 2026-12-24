#ifndef OPENMM_STOREDPAIRS_H_
#define OPENMM_STOREDPAIRS_H_

#include "openmm/common/ComputeArray.h"
#include "openmm/common/ComputeContext.h"
#include "openmm/common/ComputeProgram.h"
#include "openmm/common/NonbondedUtilities.h"
#include <algorithm>
#include <cmath>

namespace OpenMM {

/**
 * The direct space field of the induced dipoles is computed several times in every force evaluation, each time for the same
 * positions.  The kernel that computes the field of the permanent multipoles therefore stores the pairs of atoms that are
 * inside the cutoff, and the two coefficients that describe the interaction between their induced dipoles.  This class
 * manages the memory for them.
 *
 * If there is not enough memory for all tiles, the kernels compute the coefficients of the remaining ones again every time.
 * That is slower but gives the same results, so it is sufficient to check the size from time to time.
 */
class StoredPairs {
public:
    StoredPairs() : numEvaluations(0), storeCoefficients(false) {
    }
    void initialize(ComputeContext& cc, double cutoff) {
        // Begin with enough space for a system with the density of water.  It is adjusted after the first evaluation.

        const double pairsPerAtom = 0.5*4.19*cutoff*cutoff*cutoff*110;
        const size_t size = (size_t) std::min((double) MaxPairs, cc.getNumAtoms()*std::min(pairsPerAtom, 0.5*cc.getNumAtoms())+1024);
        tiles.initialize<mm_int2>(cc, 1, "storedTiles");
        pairs.initialize<unsigned short>(cc, size, "storedPairs");
        storeCoefficients = (size*sizeof(mm_float2) < MaxCoefficientMemory);
        coefficients.initialize<mm_float2>(cc, storeCoefficients ? size : 1, "storedPairCoefficients");
    }
    /**
     * Get whether the coefficients are stored.  If not, only the list of pairs is.
     */
    bool getStoreCoefficients() const {
        return storeCoefficients;
    }
    /**
     * Add the arguments for accessing the pairs to a kernel.
     */
    void addArgs(ComputeKernel& kernel) {
        kernel->addArg(tiles);
        kernel->addArg(pairs);
        kernel->addArg(coefficients);
    }
    /**
     * This must be called before the pairs are stored.
     *
     * @return the maximum number of pairs that can be stored
     */
    int prepare(ComputeContext& cc) {
        NonbondedUtilities& nb = cc.getNonbondedUtilities();
        const size_t numTiles = nb.getExclusionTiles().getSize()+nb.getInteractingTiles().getSize();
        if (tiles.getSize() < numTiles) {
            // The last evaluation had to be repeated with a larger neighbor list, so the number of pairs is not known yet.

            tiles.resize(numTiles);
            numEvaluations = 0;
        }
        return (int) pairs.getSize();
    }
    /**
     * This should be called once per evaluation.  It returns whether updateSize() should be called.
     */
    bool shouldUpdateSize() {
        return (numEvaluations++%500 == 0);
    }
    /**
     * Adjust the amount of memory to the number of pairs that were found.
     */
    void updateSize(size_t numPairs) {
        const size_t size = std::min((size_t) MaxPairs, (size_t) (1.2*numPairs)+1024);
        if ((numPairs > pairs.getSize() || 2*numPairs < pairs.getSize()) && size != pairs.getSize()) {
            pairs.resize(size);
            if (storeCoefficients)
                coefficients.resize(size);
        }
    }
private:
    /**
     * If there are even more pairs, the remaining ones are found again whenever they are needed.
     */
    static const size_t MaxPairs = 1000000000;
    /**
     * If the coefficients would need more memory than this, computing them again is faster than loading them.  This is
     * approximately when they no longer fit into the cache of the GPU, together with the other data that is used.
     */
    static const size_t MaxCoefficientMemory = 24*1024*1024;
    ComputeArray tiles, pairs, coefficients;
    int numEvaluations;
    bool storeCoefficients;
};

} // namespace OpenMM

#endif /*OPENMM_STOREDPAIRS_H_*/
