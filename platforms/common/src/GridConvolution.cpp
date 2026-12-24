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

#ifdef WIN32
  #define _USE_MATH_DEFINES // Needed to get M_PI
#endif
#include "openmm/common/GridConvolution.h"
#include "openmm/OpenMMException.h"
#include <algorithm>
#include <cmath>
#include <cstdlib>
#include <iomanip>
#include <limits>
#include <set>
#include <sstream>
#include <vector>

using namespace OpenMM;
using namespace std;

GridConvolution::GridConvolution(ComputeContext& cc, GridBricks& bricks, const string& source, bool isReal, double bandLimit) : cc(cc),
        bricks(bricks), source(source), isReal(isReal), hasMultiplier(false), energyBuffer(NULL),
        bandLimit(bandLimit), numColumns(0) {
    if (!supportsGrid(bricks))
        throw OpenMMException("GridConvolution: unsupported grid size");
    for (int i = 0; i < 3; i++)
        gridSize[i] = bricks.getGridSize(i);
    uploadEvent = cc.createEvent();
}

void GridConvolution::setEnergyBuffer(ArrayInterface& energyBuffer) {
    if (!isReal || hasMultiplier)
        throw OpenMMException("GridConvolution: cannot compute the energy");
    this->energyBuffer = &energyBuffer;
}

bool GridConvolution::findRadices(int size, int& radix1, int& radix2) {
    // These are the lengths for which gridConvolution.cu contains a transform.  Two similar ones are the best choice.

    const vector<int> supported = {1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 18, 20, 21, 25};
    radix1 = 0;
    for (int radix : supported)
        if (size%radix == 0 && radix*radix <= size && find(supported.begin(), supported.end(), size/radix) != supported.end())
            radix1 = radix;
    if (radix1 == 0)
        return false;
    radix2 = size/radix1;
    return true;
}

int GridConvolution::findFastSize(ComputeContext& cc, int minimum) {
    // With most of these sizes a force evaluation takes longer than with a slightly larger one.  With the others the times agree to
    // within about 1%.  This was measured on an H100, an L40S and an RTX PRO 6000 Blackwell.  Sizes above 256 were only measured on
    // the last two, and sizes above 400 were not measured.

    static const set<int> slowSizes = {63, 98, 105, 125, 126, 140, 147, 162, 175, 189, 196, 210, 250, 252, 294, 315};
    const int legalSize = cc.findLegalFFTDimension(minimum);
    for (int size = legalSize; size <= min(400.0, 1.05*legalSize); size = cc.findLegalFFTDimension(size+1))
        if (supportsSize(size) && slowSizes.find(size) == slowSizes.end())
            return size;
    return legalSize;
}

bool GridConvolution::supportsSize(int size) {
    int radix1, radix2;
    return findRadices(size, radix1, radix2);
}

bool GridConvolution::supportsGrid(const GridBricks& bricks) {
    return (supportsSize(bricks.getGridSize(0)) && supportsSize(bricks.getGridSize(1)) && supportsSize(bricks.getGridSize(2)));
}

void GridConvolution::findMaxWaveNumbers(const Vec3* boxVectors, double margin, int* result) const {
    // The wave vector is k = sum(n[i]*b[i]), where the reciprocal vectors b satisfy b[i]*a[j] = delta(i, j).  Therefore
    // n[i] = k*a[i], which cannot be larger than |k|*|a[i]|.

    for (int i = 0; i < 3; i++) {
        const double limit = margin*bandLimit*sqrt(boxVectors[i].dot(boxVectors[i]));
        result[i] = (limit < gridSize[i]/2 ? (int) floor(limit) : gridSize[i]/2);
    }
}

void GridConvolution::createKernels(const Vec3* boxVectors) {
    // Leave some room for the box to become larger.

    findMaxWaveNumbers(boxVectors, 1.03, maxWaveNumber);
    for (int i = 0; i < 3; i++)
        numWaveNumbers[i] = min(gridSize[i], 2*maxWaveNumber[i]+1);
    if (isReal)
        numWaveNumbers[2] = maxWaveNumber[2]+1;
    map<string, string> defines = bricks.getDefines();
    const string axis[] = {"X", "Y", "Z"};
    int radix[3][2], threadsPerLine[3];
    for (int i = 0; i < 3; i++) {
        findRadices(gridSize[i], radix[i][0], radix[i][1]);
        threadsPerLine[i] = max(radix[i][0], radix[i][1]);
        defines["RADIX1_"+axis[i]] = cc.intToString(radix[i][0]);
        defines["RADIX2_"+axis[i]] = cc.intToString(radix[i][1]);
        defines["MAX_K_"+axis[i]] = cc.intToString(maxWaveNumber[i]);
        defines["NUM_K_"+axis[i]] = cc.intToString(numWaveNumbers[i]);
        stringstream twiddle;
        twiddle << setprecision(10) << scientific;
        for (int j = 0; j < gridSize[i]; j++)
            twiddle << "{" << cos(2*M_PI*j/gridSize[i]) << "f," << sin(2*M_PI*j/gridSize[i]) << "f},";
        defines["TWIDDLE_"+axis[i]] = twiddle.str();
    }
    if (isReal)
        defines["REAL_GRID"] = "1";
    if (energyBuffer != NULL) {
        defines["COMPUTE_ENERGY"] = "1";
        defines["ENERGY_ELEMENTS_PER_GROUP"] = cc.intToString(ComputeContext::ThreadBlockSize);
    }

    // Every thread block processes a batch of lines.  In the first kernel each thread adds up the bricks for one of the
    // bricks a line passes through.  To be sure there are enough registers, do not use more than 256 threads for that.

    const int yPerLine = (isReal ? 2 : 1);
    linesPerPlane = (gridSize[1]+yPerLine-1)/yPerLine;
    const int paddedSizeY = linesPerPlane*yPerLine;
    const int brickThreads = yPerLine*bricks.getNumBricks(2);
    batchLines[0] = batchLines[1] = 8;
    batchLines[2] = max(1, min(8, 256/brickThreads));
    for (int i = 0; i < 3; i++) {
        batchThreads[i] = batchLines[i]*threadsPerLine[i];
        defines["BATCH_"+axis[i]] = cc.intToString(batchLines[i]);
    }
    numBatches[1] = (numWaveNumbers[2]*gridSize[0]+batchLines[1]-1)/batchLines[1];
    numBatches[2] = (gridSize[0]*linesPerPlane+batchLines[2]-1)/batchLines[2];

    // Combine the inverse transforms along y and z if a whole plane fits into shared memory together with the lines that
    // are being processed.

    const int availableMemory = 47*1024;
    const int planeSize = numWaveNumbers[2]*(paddedSizeY+(paddedSizeY+1)%2)*8;
    const int lineSize = max(gridSize[1]+(gridSize[1]+1)%2, gridSize[2]+(gridSize[2]+1)%2)*8;
    planeThreads = linesPerPlane*threadsPerLine[2];
    usePlanes = (planeThreads <= 400 && planeSize+linesPerPlane*lineSize <= availableMemory);
    if (usePlanes) {
        const int maxLinesY = min(planeThreads/threadsPerLine[1], (availableMemory-planeSize)/lineSize);
        const int numPasses = (numWaveNumbers[2]+maxLinesY-1)/maxLinesY;
        defines["INVERSE_PLANES"] = "1";
        defines["PLANE_BATCH_Y"] = cc.intToString((numWaveNumbers[2]+numPasses-1)/numPasses);
        defines["PLANE_BATCH_Z"] = cc.intToString(linesPerPlane);
    }

    // Create the arrays.

    const int maxColumns = numWaveNumbers[1]*numWaveNumbers[2];
    if (work1.isInitialized()) {
        work1.resize((size_t) gridSize[0]*numWaveNumbers[2]*paddedSizeY);
        work2.resize((size_t) gridSize[0]*maxColumns);
        columnIndex.resize(maxColumns);
        columnWeight.resize(maxColumns);
        multiplier.resize((size_t) numWaveNumbers[0]*maxColumns);
    }
    else {
        work1.initialize<mm_float2>(cc, (size_t) gridSize[0]*numWaveNumbers[2]*paddedSizeY, "convolutionWork1");
        work2.initialize<mm_float2>(cc, (size_t) gridSize[0]*maxColumns, "convolutionWork2");
        columnIndex.initialize<int>(cc, maxColumns, "convolutionColumnIndex");
        columnWeight.initialize<float>(cc, maxColumns, "convolutionColumnWeight");
        multiplier.initialize<float>(cc, (size_t) numWaveNumbers[0]*maxColumns, "convolutionMultiplier");
    }

    // Create the kernels.

    ComputeProgram program = cc.compileProgram(source, defines);
    for (int i = 0; i < 2; i++) {
        forwardKernelZ[i] = program->createKernel(i == 0 ? "forwardTransformZ" : "forwardTransformRealPartZ");
        forwardKernelZ[i]->addArg(bricks.getBrickGrid());
        forwardKernelZ[i]->addArg(work1);
        forwardKernelZ[i]->addArg();
        forwardKernelZ[i]->addArg();
    }
    forwardThreadsZ = max(batchThreads[2], batchLines[2]*brickThreads);
    forwardKernelY = program->createKernel("forwardTransformY");
    forwardKernelY->addArg(work1);
    forwardKernelY->addArg(work2);
    forwardKernelY->addArg(columnIndex);
    convolveKernel = program->createKernel("convolveX");
    convolveKernel->addArg(work2);
    convolveKernel->addArg(multiplier);
    convolveKernel->addArg();
    if (energyBuffer != NULL) {
        convolveKernel->addArg(columnWeight);
        convolveKernel->addArg(*energyBuffer);
        convolveKernel->addArg(0);
    }
    inverseKernelY = program->createKernel(usePlanes ? "inverseTransform" : "inverseTransformY");
    inverseKernelY->addArg(work2);
    inverseKernelY->addArg(columnIndex);
    if (usePlanes)
        inverseKernelY->addArg();
    else {
        inverseKernelY->addArg(work1);
        inverseKernelZ = program->createKernel("inverseTransformZ");
        inverseKernelZ->addArg(work1);
        inverseKernelZ->addArg();
    }
    initMultiplierKernel = program->createKernel("initMultiplierGrid");
    initMultiplierKernel->addArg();
    initMultiplierKernel->addArg();
    storeMultiplierKernel = program->createKernel("storeMultiplier");
    storeMultiplierKernel->addArg();
    storeMultiplierKernel->addArg(multiplier);
    storeMultiplierKernel->addArg(columnIndex);
}

void GridConvolution::findColumns(const Vec3* boxVectors) {
    // For each pair of wave numbers along y and z, find the smallest magnitude the wave vector can have for any (not
    // necessarily integer) wave number along x.  The tolerance makes sure that no wave vector is skipped because of
    // roundoff error in the kernel that computes the function.  A wave number of half the grid size is equivalent to its
    // negative, and the kernel can use either of them.  In a triclinic box, their wave vectors have different magnitudes.

    const double volume = boxVectors[0].dot(boxVectors[1].cross(boxVectors[2]));
    const Vec3 recipX = boxVectors[1].cross(boxVectors[2])/volume;
    const Vec3 recipY = boxVectors[2].cross(boxVectors[0])/volume;
    const Vec3 recipZ = boxVectors[0].cross(boxVectors[1])/volume;
    const double maxNorm2 = bandLimit*bandLimit*(1+1e-5);
    vector<int> column(numWaveNumbers[1]*numWaveNumbers[2]);
    vector<float> weight(column.size(), 0);
    numColumns = 0;
    for (int i = 0; i < numWaveNumbers[2]; i++)
        for (int j = 0; j < numWaveNumbers[1]; j++) {
            const int kz = (i <= maxWaveNumber[2] ? i : i-numWaveNumbers[2]);
            const int ky = (j <= maxWaveNumber[1] ? j : j-numWaveNumbers[1]);
            double norm2 = numeric_limits<double>::infinity();
            for (int signZ = (2*abs(kz) == gridSize[2] ? -1 : 1); signZ <= 1; signZ += 2)
                for (int signY = (2*abs(ky) == gridSize[1] ? -1 : 1); signY <= 1; signY += 2) {
                    const Vec3 k = recipY*(signY*ky)+recipZ*(signZ*kz);
                    const double projection = k.dot(recipX);
                    norm2 = min(norm2, k.dot(k)-projection*projection/recipX.dot(recipX));
                }
            column[i*numWaveNumbers[1]+j] = -1;
            if (norm2 <= maxNorm2) {
                weight[numColumns] = (kz == 0 || 2*kz == gridSize[2] ? 0.5f : 1.0f);
                column[i*numWaveNumbers[1]+j] = numColumns++;
            }
        }
    columnIndex.upload(column);
    columnWeight.upload(weight);
}

void GridConvolution::updateMultiplier(const Vec3* boxVectors, ArrayInterface& grid, const function<void()>& multiply) {
    if (hasMultiplier && boxVectors[0] == lastBoxVectors[0] && boxVectors[1] == lastBoxVectors[1] && boxVectors[2] == lastBoxVectors[2])
        return;
    int required[3];
    findMaxWaveNumbers(boxVectors, 1.0, required);
    const bool needsKernels = (!hasMultiplier || required[0] > maxWaveNumber[0] || required[1] > maxWaveNumber[1] || required[2] > maxWaveNumber[2]);
    hasMultiplier = false; // If compiling the kernels fails, the next call must try it again.
    if (needsKernels)
        createKernels(boxVectors);
    findColumns(boxVectors);

    // An upload can return before the data has arrived on the device, and only the default queue waits for it.  If the kernels
    // are launched on a different queue, it must wait for the default one.

    ComputeQueue queue = cc.getCurrentQueue();
    cc.restoreDefaultQueue();
    uploadEvent->enqueue();
    cc.setCurrentQueue(queue);
    uploadEvent->queueWait(queue);
    convolveKernel->setArg(2, numColumns);
    numBatches[0] = (numColumns+batchLines[0]-1)/batchLines[0];

    // Fill the grid with 1 and let the force multiply it.  That gives the values of the function.

    const int elements = gridSize[0]*gridSize[1]*(isReal ? gridSize[2]/2+1 : gridSize[2]);
    initMultiplierKernel->setArg(0, grid);
    initMultiplierKernel->setArg(1, elements);
    initMultiplierKernel->execute(elements);
    multiply();
    storeMultiplierKernel->setArg(0, grid);
    storeMultiplierKernel->execute(elements);
    for (int i = 0; i < 3; i++)
        lastBoxVectors[i] = boxVectors[i];
    hasMultiplier = true;
}

void GridConvolution::execute(ArrayInterface& potential, bool isRealDensity, bool includeEnergy) {
    if (bricks.getNumSlabs() > 1)
        throw OpenMMException("GridConvolution: the bricks are not all stored at the same time");
    executeForwardZ(isRealDensity, 0, gridSize[0]);
    executeRemaining(potential, includeEnergy);
}

void GridConvolution::spreadAndExecute(ComputeKernel& spreadKernel, ArrayInterface& potential, bool isRealDensity, bool includeEnergy) {
    for (int slab = 0; slab < bricks.getNumSlabs(); slab++) {
        int firstPlane, numPlanes;
        bricks.getCompletedPlanes(slab, firstPlane, numPlanes);
        bricks.executeSpread(spreadKernel, slab);
        executeForwardZ(isRealDensity, firstPlane, numPlanes);
    }
    executeRemaining(potential, includeEnergy);
}

void GridConvolution::executeForwardZ(bool isRealDensity, int firstPlane, int numPlanes) {
    ComputeKernel& kernel = forwardKernelZ[isRealDensity && !isReal ? 1 : 0];
    kernel->setArg(2, firstPlane);
    kernel->setArg(3, numPlanes);
    kernel->execute(((numPlanes*linesPerPlane+batchLines[2]-1)/batchLines[2])*forwardThreadsZ, forwardThreadsZ);
}

void GridConvolution::executeRemaining(ArrayInterface& potential, bool includeEnergy) {
    if (energyBuffer != NULL)
        convolveKernel->setArg(5, (int) includeEnergy);
    forwardKernelY->execute(numBatches[1]*batchThreads[1], batchThreads[1]);
    convolveKernel->execute(numBatches[0]*batchThreads[0], batchThreads[0]);
    if (usePlanes) {
        inverseKernelY->setArg(2, potential);
        inverseKernelY->execute(gridSize[0]*planeThreads, planeThreads);
    }
    else {
        inverseKernelY->execute(numBatches[1]*batchThreads[1], batchThreads[1]);
        inverseKernelZ->setArg(1, potential);
        inverseKernelZ->execute(numBatches[2]*batchThreads[2], batchThreads[2]);
    }
}
