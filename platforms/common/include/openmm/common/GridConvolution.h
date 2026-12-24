#ifndef OPENMM_GRIDCONVOLUTION_H_
#define OPENMM_GRIDCONVOLUTION_H_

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

#include "openmm/Vec3.h"
#include "openmm/common/ComputeArray.h"
#include "openmm/common/ComputeContext.h"
#include "openmm/common/ComputeEvent.h"
#include "openmm/common/ComputeKernel.h"
#include "openmm/common/GridBricks.h"
#include "openmm/common/windowsExportCommon.h"
#include <functional>
#include <map>
#include <string>

namespace OpenMM {

/**
 * This class computes the potential on the reciprocal space grid from the density that has been spread onto the bricks of a
 * GridBricks.  It does the same as adding up the bricks, performing a forward FFT, multiplying by a real function of the
 * wave vector, and performing an inverse FFT, but is much faster because it skips everything that is known to be zero.
 * See gridConvolution.cu for a description of the algorithm.
 */
class OPENMM_EXPORT_COMMON GridConvolution {
public:
    /**
     * Create a GridConvolution.
     *
     * @param cc         the context for which to create it
     * @param bricks     the bricks that contain the density
     * @param source     the source code of the kernels, which is gridBricks.cu followed by gridConvolution.cu
     * @param isReal     whether the density and potential are real or complex
     * @param bandLimit  the largest magnitude, in units of 1/nm, of the wave vectors for which the function is not zero.
     *                   A wave vector is a linear combination of the reciprocal box vectors, with no factor of 2*pi.  This
     *                   may be infinite.
     */
    GridConvolution(ComputeContext& cc, GridBricks& bricks, const std::string& source, bool isReal, double bandLimit);
    /**
     * Make this object able to compute the energy, which is half the sum over all grid points of the density times the potential.
     * This is only supported for real grids.  It must be called before updateMultiplier().
     *
     * @param energyBuffer  the array the energy is added to.  It must have at least numThreadBlocks*ThreadBlockSize elements.
     */
    void setEnergyBuffer(ArrayInterface& energyBuffer);
    /**
     * Get the number of grid points to use along one axis if it can be chosen freely.  This is a legal size for an FFT.  A size
     * for which this class cannot be used, or is not faster than for a slightly larger one, is skipped if there is a better one that
     * is at most 5% larger.  This only applies to sizes up to 400.
     *
     * @param cc        the context in which the grid will be used
     * @param minimum   the minimum size
     */
    static int findFastSize(ComputeContext& cc, int minimum);
    /**
     * Get whether a transform with this length along one axis is supported.
     */
    static bool supportsSize(int size);
    /**
     * Get whether the transforms for the grid of a GridBricks are supported.
     */
    static bool supportsGrid(const GridBricks& bricks);
    /**
     * Update the function by which the density is multiplied.  This must be called before execute() or spreadAndExecute()
     * on every step.  It does nothing if the box vectors are the same as in the previous call.
     *
     * @param boxVectors  the periodic box vectors
     * @param grid        an array for temporary data that is large enough to hold the grid in reciprocal space
     * @param multiply    this is called to multiply the elements of grid by the function.  The grid has the same layout as
     *                    the result of a FFT3D: X*Y*Z complex elements, or X*Y*(Z/2+1) of them if isReal is true.
     */
    void updateMultiplier(const Vec3* boxVectors, ArrayInterface& grid, const std::function<void()>& multiply);
    /**
     * Compute the potential.  This is only possible if the grid is not divided into slabs.
     *
     * @param potential      the potential is written to this array
     * @param isRealDensity  if this is true for a complex grid, the bricks contain a real density
     * @param includeEnergy  whether to compute the energy.  This requires that setEnergyBuffer() has been called.
     */
    void execute(ArrayInterface& potential, bool isRealDensity=false, bool includeEnergy=false);
    /**
     * Spread atoms, and compute the potential of the resulting density.  This is equivalent to GridBricks::executeSpread()
     * followed by execute(), but it also works if the grid is divided into slabs.
     *
     * @param spreadKernel   the kernel that spreads the atoms.  See GridBricks::executeSpread().
     */
    void spreadAndExecute(ComputeKernel& spreadKernel, ArrayInterface& potential, bool isRealDensity=false, bool includeEnergy=false);
private:
    /**
     * Add up the bricks and do the forward transform along z, for some of the grid points along x.
     */
    void executeForwardZ(bool isRealDensity, int firstPlane, int numPlanes);
    /**
     * Do everything that follows after the forward transform along z.
     */
    void executeRemaining(ArrayInterface& potential, bool includeEnergy);
    /**
     * Divide a transform into two shorter ones that are supported by the kernels.
     */
    static bool findRadices(int size, int& radix1, int& radix2);
    /**
     * Get the largest wave number along each axis for which the function is not zero.
     */
    void findMaxWaveNumbers(const Vec3* boxVectors, double margin, int* result) const;
    void createKernels(const Vec3* boxVectors);
    void findColumns(const Vec3* boxVectors);
    ComputeContext& cc;
    GridBricks& bricks;
    std::string source;
    bool isReal, usePlanes, hasMultiplier;
    ArrayInterface* energyBuffer;
    double bandLimit;
    int gridSize[3], maxWaveNumber[3], numWaveNumbers[3];
    int batchThreads[3], numBatches[3], batchLines[3], linesPerPlane, forwardThreadsZ, planeThreads, numColumns;
    Vec3 lastBoxVectors[3];
    ComputeArray work1, work2, columnIndex, columnWeight, multiplier;
    ComputeEvent uploadEvent;
    ComputeKernel forwardKernelZ[2], forwardKernelY, convolveKernel, inverseKernelY, inverseKernelZ, initMultiplierKernel, storeMultiplierKernel;
};

} // namespace OpenMM

#endif /*OPENMM_GRIDCONVOLUTION_H_*/
