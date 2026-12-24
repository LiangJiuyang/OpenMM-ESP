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
#include "openmm/common/GridBricks.h"
#include "openmm/OpenMMException.h"
#include <algorithm>
#include <climits>
#include <cmath>
#include <sstream>

using namespace OpenMM;
using namespace std;

GridBricks::GridBricks(ComputeContext& cc, int numAtoms, int gridSizeX, int gridSizeY, int gridSizeZ, const Window& window,
        const vector<Density>& densities, double slabMemory) : cc(cc), numAtoms(numAtoms), order(window.order), numSlabs(1), storeWindow(false), window(window) {
    if (window.coefficients.size() != 2 && window.coefficients.size() != 4)
        throw OpenMMException("GridBricks: illegal number of window function derivatives");
    gridSize[0] = gridSizeX;
    gridSize[1] = gridSizeY;
    gridSize[2] = gridSizeZ;

    // Larger bricks mean less overlap between them.  Smaller ones allow more to be processed in parallel.  About 400 of them
    // keep all multiprocessors of a current GPU busy.

    int maxChannels = 1;
    for (const Density& density : densities)
        maxChannels = max(maxChannels, density.channels);
    if (!supportsGrid(order, maxChannels, gridSizeX, gridSizeY, gridSizeZ))
        throw OpenMMException("GridBricks: the grid or the window function is not supported");
    const double targetAtoms = max(25.0, min(150.0, numAtoms/400.0));
    const double pointsPerAtom = (double) gridSizeX*gridSizeY*gridSizeZ/numAtoms;
    const double targetSize = max(4.0, min(getMaxBrickSize(order, maxChannels), cbrt(targetAtoms*pointsPerAtom)));
    for (int i = 0; i < 3; i++) {
        numBricks[i] = max(1, (int) floor(gridSize[i]/targetSize+0.5));

        // Bricks of equal size overlap less, so use them if there is a suitable size.

        double smallestDifference = 1;
        for (int size = 4; size <= 8; size++)
            if (gridSize[i]%size == 0 && fabs(size-targetSize) <= smallestDifference) {
                smallestDifference = fabs(size-targetSize);
                numBricks[i] = gridSize[i]/size;
            }
        if (gridSize[i] > 8*numBricks[i])
            numBricks[i]++;
        brickSize[i] = (gridSize[i]+numBricks[i]-1)/numBricks[i];

        // Count the padded bricks along this axis that can contain the same point.

        overlap[i] = 1+(order-2)/(gridSize[i]/numBricks[i])+(order > 1 ? 1 : 0);
    }
    selectRows();
    offsetThreads = (getNumBricks() > 4096 ? 1024 : 256);
    const int paddedBrickSize = (brickSize[0]+order-1)*stride[0]*stride[1];

    ringLayers = numBricks[0];
    if (slabMemory > 0)
        selectSlabs(4.0*maxChannels*numBricks[1]*numBricks[2]*paddedBrickSize, slabMemory);

    // When spreading, two warps share the atoms of a brick if there is enough shared memory for each of them to have its own
    // copy of the brick.  Whatever remains is used for storing atoms.  These sizes correspond to the data structures in
    // gridBricks.cu.

    const int availableMemory = 47*1024;
    for (spreadWarps = 2; spreadWarps > 0; spreadWarps--) {
        spreadAtoms = 64;
        for (const Density& density : densities) {
            const int terms = ((density.rank+1)*(density.rank+2))/2;
            const int atomSize = getVectorSize(order*(density.rank+1)+1)+order*(getVectorSize(density.rank+1)+getVectorSize(density.channels*terms));
            spreadAtoms = min(spreadAtoms, (availableMemory-spreadWarps*density.channels*paddedBrickSize*4)/atomSize);
        }
        if (spreadAtoms >= 24)
            break;
    }
    if (spreadWarps == 0)
        throw OpenMMException("GridBricks: the window function is too wide");

    // When interpolating, the potential in the brick and sums over the planes of some atoms' stencils must fit.

    gatherMemory = min(16*1024, availableMemory-maxChannels*paddedBrickSize*4);

    brickCount.initialize<int>(cc, getNumBricks(), "brickCount");
    brickOffset.initialize<int>(cc, getNumBricks()+1, "brickOffset");
    atomBrick.initialize<mm_int2>(cc, numAtoms, "atomBrick");
    atomOffset.initialize<mm_float4>(cc, numAtoms, "atomOffset");
    brickAtoms.initialize<int>(cc, numAtoms, "brickAtoms");
    atomStencil.initialize<mm_float4>(cc, numAtoms, "atomStencil");

    // Usually the kernels evaluate the window function whenever they need it.  If it consists of many short pieces, so that no
    // polynomial of low degree is accurate enough, it is evaluated once per step and stored.

    vector<vector<double> > polynomials;
    for (int i = 0; i < window.coefficients.size(); i++)
        if (fitWindow(window, i, polynomials) > 1e-7)
            storeWindow = true;
    gridTheta.initialize<mm_float2>(cc, storeWindow ? 3*order*numAtoms : 1, "gridTheta");
    gridThetaHigh.initialize<mm_float2>(cc, storeWindow && window.coefficients.size() > 2 ? 3*order*numAtoms : 1, "gridThetaHigh");
    if (storeWindow) {
        windowCoefficients.resize(window.coefficients.size());
        for (int i = 0; i < window.coefficients.size(); i++) {
            windowCoefficients[i].initialize<float>(cc, window.coefficients[i].size(), "windowCoefficients");
            windowCoefficients[i].upload(window.coefficients[i]);
        }
    }
    else
        windowSource = createWindowSource();

    // GridConvolution always loads a full row of a brick, which may go past the end of the last one.

    const int storedLayers = (numSlabs > 1 ? overlap[0]-1+ringLayers : numBricks[0]);
    const size_t brickGridSize = maxChannels*((size_t) storedLayers*numBricks[1]*numBricks[2]*paddedBrickSize+brickSize[2]);
    if (brickGridSize > INT_MAX)
        throw OpenMMException("GridBricks: the grid is too large");
    brickGrid.initialize<float>(cc, brickGridSize, "brickGrid");
    cc.clearBuffer(brickCount);
}

bool GridBricks::supportsGrid(int order, int channels, int gridSizeX, int gridSizeY, int gridSizeZ) {
    if (order > 11)
        return false;

    // Bricks overlap, so storing them takes several times as much memory as the grid.  Limit it to about 2 GB.  This also makes
    // sure that an int is sufficient for the index of an element.

    const int gridSize[] = {gridSizeX, gridSizeY, gridSizeZ};
    double elements = channels;
    for (int i = 0; i < 3; i++)
        elements *= gridSize[i]*(1+(order-1)/getMaxBrickSize(order, channels));
    return (elements < 5e8);
}

double GridBricks::getMaxBrickSize(int order, int channels) {
    // A copy of a brick should not take more than about 14 KB, so there is enough shared memory for several of them on every
    // multiprocessor.

    return max(4.0, min(8.0, cbrt(14.5*1024/(4*channels))-(order-1)));
}

int GridBricks::getVectorSize(int length) {
    return (length == 1 ? 4 : length == 2 ? 8 : 16*((length+3)/4));
}

void GridBricks::selectSlabs(double layerMemory, double slabMemory) {
    // The first layers are needed again at the end, because the grid is periodic.  They are stored separately.  The others share
    // memory for the largest slab and the layers before it that overlap with it.

    const int previousLayers = overlap[0]-1;
    if (numBricks[0]*layerMemory <= slabMemory)
        return;
    const int maxLayers = max(previousLayers+1, (int) (slabMemory/layerMemory)-2*previousLayers);
    const int slabs = min(numBricks[0]/(previousLayers+1), (numBricks[0]+maxLayers-1)/maxLayers);
    if (slabs < 2)
        return;
    const int layers = (numBricks[0]+slabs-1)/slabs+previousLayers;
    if (previousLayers+layers < numBricks[0]) {
        numSlabs = slabs;
        ringLayers = layers;
    }
}

void GridBricks::getCompletedPlanes(int slab, int& firstPlane, int& numPlanes) const {
    if (numSlabs == 1) {
        firstPlane = 0;
        numPlanes = gridSize[0];
        return;
    }

    // The first layers also contain density from the last ones, so they are completed by the last slab.

    const int previousLayers = overlap[0]-1;
    firstPlane = getLayerStart(slab == 0 ? previousLayers : getSlabStart(slab));
    const int end = (slab == numSlabs-1 ? gridSize[0]+getLayerStart(previousLayers) : getLayerStart(getSlabStart(slab+1)));
    numPlanes = end-firstPlane;
}

void GridBricks::selectRows() {
    // When spreading, the order^2 rows of an atom's stencil are divided into sets of up to 32, and each thread of a warp
    // handles one row of every set.  Rows whose first points are in the same one of the 32 banks of shared memory cannot
    // be accessed at the same time.  Find the smallest strides for which the rows can be divided into sets without
    // conflicts, or with as few as possible.

    const int numBanks = 32;
    const int numRows = order*order;
    const int numSets = (numRows+numBanks-1)/numBanks;
    int bestConflicts = numRows+1, bestSize = 0;
    for (int strideZ = brickSize[2]+order-1; strideZ < brickSize[2]+order+7; strideZ++)
        for (int strideY = brickSize[1]+order-1; strideY < brickSize[1]+order+7; strideY++) {
            vector<int> rowsInBank(numBanks, 0);
            for (int row = 0; row < numRows; row++)
                rowsInBank[((row/order)*strideY+row%order)*strideZ%numBanks]++;
            const int conflicts = max(numSets, *max_element(rowsInBank.begin(), rowsInBank.end()));
            if (conflicts < bestConflicts || (conflicts == bestConflicts && strideY*strideZ < bestSize)) {
                bestConflicts = conflicts;
                bestSize = strideY*strideZ;
                stride[0] = strideY;
                stride[1] = strideZ;
            }
        }

    // Assign the rows to the sets.

    rowSets.assign(numSets, vector<int>());
    vector<vector<bool> > used(numSets, vector<bool>(numBanks, false));
    vector<int> remaining;
    for (int row = 0; row < numRows; row++) {
        const int bank = ((row/order)*stride[0]+row%order)*stride[1]%numBanks;
        int set = 0;
        while (set < numSets && used[set][bank])
            set++;
        if (set == numSets)
            remaining.push_back(row);
        else {
            used[set][bank] = true;
            rowSets[set].push_back(row);
        }
    }
    for (int row : remaining) {
        int set = 0;
        while (rowSets[set].size() == numBanks)
            set++;
        rowSets[set].push_back(row);
    }
}

map<string, string> GridBricks::getDefines() const {
    map<string, string> defines;
    const string axis[] = {"X", "Y", "Z"};
    for (int i = 0; i < 3; i++) {
        defines["GRID_SIZE_"+axis[i]] = cc.intToString(gridSize[i]);
        defines["BRICKS_"+axis[i]] = cc.intToString(numBricks[i]);
        defines["BRICK_SIZE_"+axis[i]] = cc.intToString(brickSize[i]);
        defines["OVERLAP_"+axis[i]] = cc.intToString(overlap[i]);
    }
    if (numSlabs > 1)
        defines["RING_LAYERS"] = cc.intToString(ringLayers);
    defines["PME_ORDER"] = cc.intToString(order);
    defines["NUM_ATOMS"] = cc.intToString(numAtoms);
    defines["PADDED_NUM_ATOMS"] = cc.intToString(cc.getPaddedNumAtoms());
    if (storeWindow) {
        defines["STORED_WINDOW"] = "1";
        defines["NUM_WINDOW_DERIVATIVES"] = cc.intToString(window.coefficients.size()-1);
        for (int i = 0; i < (int) window.coefficients.size(); i++)
            defines["WINDOW_POLY_ORDER_"+cc.intToString(i)] = cc.intToString(window.coefficients[i].size()/(order*window.subcells));
        defines["WINDOW_SUBCELLS"] = cc.intToString(window.subcells);
    }
    defines["OFFSET_THREADS"] = cc.intToString(offsetThreads);
    defines["SPREAD_WARPS"] = cc.intToString(spreadWarps);
    defines["SPREAD_ATOMS"] = cc.intToString(spreadAtoms);
    defines["GATHER_COMBINE_THREADS"] = cc.intToString(GatherCombineThreads);
    defines["GATHER_MEMORY"] = cc.intToString(gatherMemory);
    defines["BRICK_STRIDE_Y"] = cc.intToString(stride[0]);
    defines["BRICK_STRIDE_Z"] = cc.intToString(stride[1]);
    defines["NUM_ROW_SETS"] = cc.intToString(rowSets.size());
    string rows;
    for (const vector<int>& rowSet : rowSets)
        for (int lane = 0; lane < 32; lane++)
            rows += (lane < rowSet.size() ? cc.intToString(rowSet[lane]) : "NO_ROW")+",";
    defines["SPREAD_ROWS"] = rows;
    return defines;
}

double GridBricks::fitWindow(const Window& window, int derivative, vector<vector<double> >& polynomials) {
    const vector<float>& coefficients = window.coefficients[derivative];
    const int order = window.order;
    const int numCoefficients = coefficients.size()/(order*window.subcells);

    // This evaluates the original polynomials.

    auto evaluate = [&](int point, double x) {
        double w = x+0.5;
        int index = point;
        if (window.subcells > 1) {
            const int subcell = min(window.subcells-1, (int) (w*window.subcells));
            index = point*window.subcells+subcell;
            w = w*window.subcells-subcell-0.5;
        }
        else if (window.centered)
            w = x;
        double value = 0;
        for (int i = 0; i < numCoefficients; i++)
            value = value*w+coefficients[index*numCoefficients+i];
        return value;
    };

    // Expand them in Chebyshev polynomials.  Point i at position x is equivalent to point order-1-i at position -x.  Use the
    // average of both.

    const int numSamples = 200, maxDegree = 15;
    const int numPolynomials = (order+1)/2;
    const double sign = (derivative%2 == 0 ? 1 : -1);
    vector<vector<double> > samples(numPolynomials, vector<double>(numSamples)), expansion(numPolynomials, vector<double>(maxDegree+1, 0.0));
    double largest = 0;
    for (int point = 0; point < numPolynomials; point++)
        for (int i = 0; i < numSamples; i++) {
            const double angle = M_PI*(i+0.5)/numSamples;
            const double x = 0.5*cos(angle);
            samples[point][i] = 0.5*(evaluate(point, x)+sign*evaluate(order-1-point, -x));
            largest = max(largest, fabs(samples[point][i]));
            for (int k = 0; k <= maxDegree; k++)
                expansion[point][k] += (k == 0 ? 1.0 : 2.0)/numSamples*samples[point][i]*cos(k*angle);
        }

    // Find the lowest degree that is sufficient for single precision.

    vector<double> error(maxDegree+1, 0.0);
    for (int point = 0; point < numPolynomials; point++)
        for (int i = 0; i < numSamples; i++) {
            double value = 0;
            for (int k = 0; k <= maxDegree; k++) {
                value += expansion[point][k]*cos(k*M_PI*(i+0.5)/numSamples);
                error[k] = max(error[k], fabs(value-samples[point][i])/largest);
            }
        }
    const double tolerance = max(3e-8, 1.2*(*min_element(error.begin(), error.end())));
    int degree = 0;
    while (error[degree] > tolerance)
        degree++;

    // Convert the expansion to powers of x.  The argument of the Chebyshev polynomials is 2*x.

    polynomials.assign(numPolynomials, vector<double>(degree+1, 0.0));
    vector<double> previous(degree+2, 0.0), current(degree+2, 0.0);
    current[0] = 1;
    for (int k = 0; k <= degree; k++) {
        for (int point = 0; point < numPolynomials; point++)
            for (int i = 0; i <= k; i++)
                polynomials[point][i] += expansion[point][k]*current[i];
        vector<double> next(degree+2, 0.0);
        for (int i = 0; i <= degree; i++) {
            next[i+1] += (k == 0 ? 2 : 4)*current[i];
            next[i] -= (k == 0 ? 0 : previous[i]);
        }
        previous = current;
        current = next;
    }
    return error[degree];
}

string GridBricks::createWindowSource() const {
    // The sums of the even and odd terms of a polynomial are also used for the grid point on the opposite side of the stencil.

    stringstream source;
    source << "/**\n"
           << " * Compute the window function (derivative=0) or one of its derivatives at all points of a stencil along one axis.  x is the\n"
           << " * position of the atom relative to the middle between two grid points, in units of their distance.\n"
           << " */\n"
           << "__device__ __forceinline__ void computeWindow(int derivative, real x, real (&theta)[PME_ORDER]) {\n"
           << "    const real x2 = x*x;\n"
           << "    real even, odd;\n";
    for (int derivative = 0; derivative < window.coefficients.size(); derivative++) {
        vector<vector<double> > polynomials;
        fitWindow(window, derivative, polynomials);
        source << "    if (derivative == " << derivative << ") {\n";
        for (int point = 0; point < polynomials.size(); point++) {
            const vector<double>& p = polynomials[point];
            const int opposite = window.order-1-point;
            string sum[2] = {"0", "0"};
            for (int i = (int) p.size()-1; i >= 0; i--) {
                string& s = sum[i%2];
                const string c = "(real) "+cc.doubleToString(p[i]);
                s = (s == "0" ? c : "("+s+")*x2+"+c);
            }
            if (point == opposite)
                source << "        theta[" << point << "] = " << (derivative%2 == 0 ? sum[0] : "x*("+sum[1]+")") << ";\n";
            else {
                source << "        even = " << sum[0] << ";\n";
                source << "        odd = " << sum[1] << ";\n";
                source << "        theta[" << point << "] = even+x*odd;\n";
                source << "        theta[" << opposite << "] = " << (derivative%2 == 0 ? "even-x*odd" : "x*odd-even") << ";\n";
            }
        }
        source << "    }\n";
    }
    source << "}\n\n";
    return source.str();
}

void GridBricks::createKernels(ComputeProgram program, ArrayInterface& posq) {
    assignKernel = program->createKernel("assignAtomsToBricks");
    assignKernel->addArg(posq);
    assignKernel->addArg(brickCount);
    assignKernel->addArg(atomBrick);
    assignKernel->addArg(atomOffset);
    for (int i = 0; i < 6; i++)
        assignKernel->addArg();
    offsetKernel = program->createKernel("computeBrickOffsets");
    offsetKernel->addArg(brickCount);
    offsetKernel->addArg(brickOffset);
    sortKernel = program->createKernel("sortAtomsIntoBricks");
    sortKernel->addArg(atomBrick);
    sortKernel->addArg(atomOffset);
    sortKernel->addArg(brickOffset);
    sortKernel->addArg(brickAtoms);
    sortKernel->addArg(atomStencil);
    if (storeWindow) {
        sortKernel->addArg(gridTheta);
        sortKernel->addArg(windowCoefficients[0]);
        sortKernel->addArg(windowCoefficients[1]);
        if (windowCoefficients.size() > 2) {
            sortKernel->addArg(gridThetaHigh);
            sortKernel->addArg(windowCoefficients[2]);
            sortKernel->addArg(windowCoefficients[3]);
        }
    }
    const string names[] = {"sumBricksToRealGrid", "sumBricksToRealPart", "sumBricksToComplexGrid"};
    for (int i = 0; i < 3; i++) {
        sumKernel[i] = program->createKernel(names[i]);
        sumKernel[i]->addArg(brickGrid);
        sumKernel[i]->addArg();
    }
}

void GridBricks::addAtomArgs(ComputeKernel& kernel) {
    kernel->addArg(brickOffset);
    kernel->addArg(brickAtoms);
    kernel->addArg(atomStencil);
    kernel->addArg(gridTheta);
    kernel->addArg(gridThetaHigh);
}

void GridBricks::sortAtoms(const mm_float4* periodicBoxVectors, const mm_float4* recipBoxVectors) {
    for (int i = 0; i < 3; i++) {
        assignKernel->setArg(4+i, periodicBoxVectors[i]);
        assignKernel->setArg(7+i, recipBoxVectors[i]);
    }
    assignKernel->execute(numAtoms);
    offsetKernel->execute(offsetThreads, offsetThreads);
    sortKernel->execute(numAtoms);
}

void GridBricks::executeSpread(ComputeKernel& kernel) {
    if (numSlabs > 1)
        throw OpenMMException("GridBricks: the slabs must be processed one at a time");
    executeSpread(kernel, 0);
}

void GridBricks::executeSpread(ComputeKernel& kernel, int slab) {
    const int layerBricks = numBricks[1]*numBricks[2];
    const mm_int2 range(getSlabStart(slab)*layerBricks, getSlabStart(slab+1)*layerBricks);
    kernel->setArg(0, range);
    kernel->execute((range.y-range.x)*32*spreadWarps, 32*spreadWarps);
}

void GridBricks::executeGather(ComputeKernel& kernel) {
    kernel->execute(getNumBricks()*GatherThreads, GatherThreads);
}

void GridBricks::sumBricks(ArrayInterface& grid, GridType type) {
    if (numSlabs > 1)
        throw OpenMMException("GridBricks: the bricks are not all stored at the same time");
    sumKernel[type]->setArg(1, grid);
    sumKernel[type]->execute(getNumBricks()*SumThreads, SumThreads);
}
