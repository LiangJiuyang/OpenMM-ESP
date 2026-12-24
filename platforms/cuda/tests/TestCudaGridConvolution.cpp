/* -------------------------------------------------------------------------- *
 *                                   OpenMM                                   *
 * -------------------------------------------------------------------------- *
 * This is part of the OpenMM molecular simulation toolkit.                   *
 * See https://openmm.org/development.                                        *
 *                                                                            *
 * Portions copyright (c) 2026 Stanford University and the Authors.           *
 * Contributors:                                                              *
 *                                                                            *
 * Permission is hereby granted, free of charge, to any person obtaining a    *
 * copy of this software and associated documentation files (the "Software"), *
 * to deal in the Software without restriction, including without limitation  *
 * the rights to use, copy, modify, merge, publish, distribute, sublicense,   *
 * and/or sell copies of the Software, and to permit persons to whom the      *
 * Software is furnished to do so, subject to the following conditions:       *
 *                                                                            *
 * The above copyright notice and this permission notice shall be included in *
 * all copies or substantial portions of the Software.                        *
 *                                                                            *
 * THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR *
 * IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,   *
 * FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL    *
 * THE AUTHORS, CONTRIBUTORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM,    *
 * DAMAGES OR OTHER LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR      *
 * OTHERWISE, ARISING FROM, OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE  *
 * USE OR OTHER DEALINGS IN THE SOFTWARE.                                     *
 * -------------------------------------------------------------------------- */

/**
 * This tests the classes that do the reciprocal space calculation for ESP: GridBricks, which spreads atoms onto a grid and
 * interpolates from it, and GridConvolution, which computes the potential from the density.  The results are compared with
 * ones that are computed on the host in double precision.
 */

#include "openmm/common/GridBricks.h"
#include "openmm/common/GridConvolution.h"
#include "openmm/internal/AssertionUtilities.h"
#include "openmm/System.h"
#include "CudaArray.h"
#include "CudaContext.h"
#include "CudaKernelSources.h"
#include "sfmt/SFMT.h"
#include <cmath>
#include <complex>
#include <iostream>
#include <limits>
#include <map>
#include <set>
#include <string>
#include <vector>
#ifdef _MSC_VER
  #define POCKETFFT_NO_VECTORS
#endif
#include "pocketfft_hdronly.h"

using namespace OpenMM;
using namespace std;

static CudaPlatform platform;
static OpenMM_SFMT::SFMT sfmt;
const double infinity = numeric_limits<double>::infinity();

/**
 * Fill shared memory with NaN, so a kernel that reads any of it without having written it produces a wrong result.
 */
void invalidateSharedMemory(CudaContext& context) {
    const string source =
        "KERNEL void fillSharedMemory() {\n"
        "    LOCAL volatile int data[12*1024];\n"
        "    for (int i = LOCAL_ID; i < 12*1024; i += LOCAL_SIZE)\n"
        "        data[i] = 0x7FC00000;\n"
        "    const long long start = clock64();\n" // Let every multiprocessor have a few of the thread blocks.
        "    while (clock64()-start < 20000);\n"
        "}\n";
    ComputeKernel kernel = context.compileProgram(source)->createKernel("fillSharedMemory");
    kernel->execute(256*context.getNumThreadBlocks(), 256);
}

/**
 * Create the window function f(d) = (1-(2*d/order)^2)^2, where d is the distance from a grid point.
 */
GridBricks::Window createWindow(int order) {
    GridBricks::Window window;
    window.order = order;
    window.centered = true;
    window.coefficients.resize(2);
    const double a = 4.0/(order*order);
    for (int i = 0; i < order; i++) {
        // The distance from point i is c-x, where x is the position relative to the middle between two points.

        const double c = i-0.5*(order-1);
        const double p[] = {a*a, -4*a*a*c, 6*a*a*c*c-2*a, 4*a*c-4*a*a*c*c*c, (1-a*c*c)*(1-a*c*c)};
        for (int j = 0; j < 5; j++)
            window.coefficients[0].push_back((float) p[j]);
        for (int j = 0; j < 4; j++)
            window.coefficients[1].push_back((float) ((4-j)*p[j]));
    }
    return window;
}

double evaluateWindow(int order, int point, double x, bool derivative) {
    const double a = 4.0/(order*order), d = point-0.5*(order-1)-x;
    return (derivative ? 4*a*d*(1-a*d*d) : (1-a*d*d)*(1-a*d*d));
}

/**
 * This describes how the grid is divided into bricks.
 */
struct Geometry {
    int gridSize[3], numBricks[3], brickSize[3], strideY, strideZ;
    Geometry(const GridBricks& bricks) {
        map<string, string> defines = bricks.getDefines();
        const string axis[] = {"X", "Y", "Z"};
        for (int i = 0; i < 3; i++) {
            gridSize[i] = bricks.getGridSize(i);
            numBricks[i] = bricks.getNumBricks(i);
            brickSize[i] = stoi(defines["BRICK_SIZE_"+axis[i]]);
        }
        strideY = stoi(defines["BRICK_STRIDE_Y"]);
        strideZ = stoi(defines["BRICK_STRIDE_Z"]);
    }
    int getBrickStart(int axis, int brick) const {
        return (brick*gridSize[axis]+numBricks[axis]-1)/numBricks[axis];
    }
};

void transform(const int* size, vector<complex<double> >& grid, bool forward) {
    const ptrdiff_t element = sizeof(complex<double>);
    vector<size_t> shape = {(size_t) size[0], (size_t) size[1], (size_t) size[2]};
    vector<ptrdiff_t> stride = {size[1]*size[2]*element, size[2]*element, element};
    pocketfft::c2c(shape, stride, stride, {0, 1, 2}, forward, grid.data(), grid.data(), 1.0);
}

/**
 * Multiply a grid by the function used in the tests.  It is zero for wave vectors longer than bandLimit.  If the grid is real,
 * the function is only used for the first half of the wave numbers along z.  The others are their complex conjugates.
 */
template <class T>
void multiplyGrid(vector<T>& grid, const int* size, int storedSizeZ, bool isReal, const Vec3* box, double bandLimit, function<void(T&, double)> multiply) {
    const double volume = box[0].dot(box[1].cross(box[2]));
    const Vec3 recip[] = {box[1].cross(box[2])/volume, box[2].cross(box[0])/volume, box[0].cross(box[1])/volume};
    for (int x = 0; x < size[0]; x++)
        for (int y = 0; y < size[1]; y++)
            for (int z = 0; z < storedSizeZ; z++) {
                const bool isConjugate = (isReal && 2*z > size[2]);
                const int index[] = {isConjugate ? (size[0]-x)%size[0] : x, isConjugate ? (size[1]-y)%size[1] : y, isConjugate ? size[2]-z : z};
                const int kx = (2*index[0] < size[0] ? index[0] : index[0]-size[0]);
                const int ky = (2*index[1] < size[1] ? index[1] : index[1]-size[1]);
                const int kz = (2*index[2] < size[2] ? index[2] : index[2]-size[2]);
                const Vec3 k = recip[0]*kx+recip[1]*ky+recip[2]*kz;
                const double k2 = k.dot(k);
                multiply(grid[(x*size[1]+y)*storedSizeZ+z], k2 > bandLimit*bandLimit ? 0.0 : 0.1+exp(-0.15*k2));
            }
}

/**
 * Compute the potential for a random density.
 *
 * @param isReal      whether the grid is real or complex
 */
void testConvolution(CudaContext& context, int sizeX, int sizeY, int sizeZ, int order, bool isReal, double bandLimit, bool isTriclinic) {
    const int size[] = {sizeX, sizeY, sizeZ};
    const int numAtoms = 2000;
    GridBricks bricks(context, numAtoms, sizeX, sizeY, sizeZ, createWindow(order), {{0, isReal ? 1 : 2}});
    const Geometry geometry(bricks);
    const int* gridSize = geometry.gridSize;
    ASSERT(GridConvolution::supportsGrid(bricks));

    // Fill the bricks with random numbers.  Parts of the array that do not belong to the padded version of a brick are never used.
    // A brick that is smaller than the largest one has some additional elements, which are always zero.

    const int channels = (isReal ? 1 : 2);
    vector<float> brickGrid(bricks.getBrickGrid().getSize(), nanf(""));
    vector<complex<double> > density((size_t) sizeX*sizeY*sizeZ, 0.0), realPart(density);
    for (int brick = 0; brick < bricks.getNumBricks(); brick++) {
        const int index[] = {brick/(geometry.numBricks[1]*geometry.numBricks[2]), (brick/geometry.numBricks[2])%geometry.numBricks[1], brick%geometry.numBricks[2]};
        int start[3], padded[3], used[3];
        for (int i = 0; i < 3; i++) {
            start[i] = geometry.getBrickStart(i, index[i]);
            used[i] = geometry.getBrickStart(i, index[i]+1)-start[i]+order-1;
            padded[i] = geometry.brickSize[i]+order-1;
        }
        for (int x = 0; x < padded[0]; x++)
            for (int y = 0; y < padded[1]; y++)
                for (int z = 0; z < padded[2]; z++) {
                    const bool isUsed = (x < used[0] && y < used[1] && z < used[2]);
                    float value[2] = {0, 0};
                    for (int i = 0; i < channels; i++) {
                        value[i] = (isUsed ? (float) genrand_real2(sfmt)-0.45f : 0.0f);
                        brickGrid[channels*(((brick*padded[0]+x)*geometry.strideY+y)*geometry.strideZ+z)+i] = value[i];
                    }
                    const int gridX = (start[0]+x)%gridSize[0], gridY = (start[1]+y)%gridSize[1], gridZ = (start[2]+z)%gridSize[2];
                    density[(gridX*(size_t) sizeY+gridY)*sizeZ+gridZ] += complex<double>(value[0], value[1]);
                }
    }
    bricks.getBrickGrid().upload(brickGrid);

    // Check the function that only adds up the bricks.

    const size_t gridElements = (size_t) gridSize[0]*gridSize[1]*gridSize[2];
    const int storedSizeZ = (isReal ? sizeZ/2+1 : sizeZ);
    CudaArray grid1(context, max(gridElements, (size_t) sizeX*sizeY*storedSizeZ), sizeof(mm_float2), "grid1");
    CudaArray grid2(context, (size_t) sizeX*sizeY*storedSizeZ, sizeof(mm_float2), "grid2");
    vector<mm_float2> result(grid1.getSize());
    auto getValue = [&](int x, int y, int z) {
        const size_t index = ((size_t) x*gridSize[1]+y)*gridSize[2]+z;
        return (isReal ? complex<double>(((float*) result.data())[index], 0) : complex<double>(result[index].x, result[index].y));
    };
    ComputeProgram program = context.compileProgram(bricks.getWindowSource()+CudaKernelSources::gridBricks, bricks.getDefines());
    bricks.createKernels(program, context.getPosq());
    bricks.sumBricks(grid1, isReal ? GridBricks::RealGrid : GridBricks::ComplexGrid);
    grid1.download(result);
    for (int x = 0; x < sizeX; x++)
        for (int y = 0; y < sizeY; y++)
            for (int z = 0; z < sizeZ; z++)
                ASSERT(abs(getValue(x, y, z)-density[(x*(size_t) sizeY+y)*sizeZ+z]) < 1e-5);

    // Compute the potential, and repeat it for a larger box.  This requires a larger number of wave vectors.

    const bool useMixed = context.getUseMixedPrecision();
    CudaArray energyBuffer(context, context.getNumThreadBlocks()*ComputeContext::ThreadBlockSize, useMixed ? sizeof(double) : sizeof(float), "energyBuffer");
    GridConvolution convolution(context, bricks, CudaKernelSources::gridBricks+CudaKernelSources::gridConvolution, isReal, bandLimit);
    if (isReal)
        convolution.setEnergyBuffer(energyBuffer);
    for (double scale : {1.0, 1.15}) {
        Vec3 box[] = {Vec3(0.1*sizeX, 0, 0), Vec3(0, 0.11*sizeY, 0), Vec3(0, 0, 0.09*sizeZ)};
        if (isTriclinic) {
            box[1][0] = 0.3*box[0][0];
            box[2][0] = -0.2*box[0][0];
            box[2][1] = 0.4*box[1][1];
        }
        for (Vec3& vector : box)
            vector *= scale;
        vector<complex<double> > reference = density;
        transform(size, reference, true);
        multiplyGrid<complex<double> >(reference, size, sizeZ, isReal, box, bandLimit, [](complex<double>& value, double f) { value *= f; });
        transform(size, reference, false);
        if (isReal)
            for (complex<double>& value : reference)
                value = value.real();
        convolution.updateMultiplier(box, grid2, [&]() {
            vector<mm_float2> values;
            grid2.download(values);
            multiplyGrid<mm_float2>(values, size, storedSizeZ, isReal, box, bandLimit, [](mm_float2& value, double f) { value.x *= (float) f; value.y *= (float) f; });
            grid2.upload(values);
        });
        for (bool includeEnergy : {false, true}) {
            if (includeEnergy && !isReal)
                continue;
            context.clearBuffer(energyBuffer);
            invalidateSharedMemory(context);
            convolution.execute(grid1, false, includeEnergy);
            grid1.download(result);
            double maxError = 0, maxValue = 0, energy = 0, expectedEnergy = 0;
            for (int x = 0; x < gridSize[0]; x++)
                for (int y = 0; y < gridSize[1]; y++)
                    for (int z = 0; z < gridSize[2]; z++) {
                        const size_t index = (x*(size_t) sizeY+y)*sizeZ+z;
                        const double error = abs(getValue(x, y, z)-reference[index]);
                        ASSERT(isfinite(error));
                        maxError = max(maxError, error);
                        maxValue = max(maxValue, abs(reference[index]));
                        expectedEnergy += 0.5*density[index].real()*reference[index].real();
                    }
            ASSERT(maxError < 1e-6*maxValue);
            if (useMixed) {
                vector<double> values;
                energyBuffer.download(values);
                for (double value : values)
                    energy += value;
            }
            else {
                vector<float> values;
                energyBuffer.download(values);
                for (float value : values)
                    energy += value;
            }
            ASSERT_EQUAL_TOL(includeEnergy ? expectedEnergy : 0.0, energy, 1e-5);
        }
    }

    // In a complex grid, the density can be real.

    if (!isReal) {
        GridBricks realBricks(context, numAtoms, sizeX, sizeY, sizeZ, createWindow(order), {{0, 1}, {0, 2}});
        ASSERT_EQUAL(bricks.getNumBricks(), realBricks.getNumBricks());
        vector<float> values(realBricks.getBrickGrid().getSize(), nanf(""));
        for (size_t i = 0; 2*i < brickGrid.size(); i++)
            values[i] = brickGrid[2*i];
        realBricks.getBrickGrid().upload(values);
        GridConvolution realConvolution(context, realBricks, CudaKernelSources::gridBricks+CudaKernelSources::gridConvolution, false, bandLimit);
        Vec3 box[] = {Vec3(0.1*sizeX, 0, 0), Vec3(0, 0.11*sizeY, 0), Vec3(0, 0, 0.09*sizeZ)};
        for (size_t i = 0; i < density.size(); i++)
            realPart[i] = density[i].real();
        transform(size, realPart, true);
        multiplyGrid<complex<double> >(realPart, size, sizeZ, false, box, bandLimit, [](complex<double>& value, double f) { value *= f; });
        transform(size, realPart, false);
        realConvolution.updateMultiplier(box, grid2, [&]() {
            vector<mm_float2> values;
            grid2.download(values);
            multiplyGrid<mm_float2>(values, size, storedSizeZ, isReal, box, bandLimit, [](mm_float2& value, double f) { value.x *= (float) f; value.y *= (float) f; });
            grid2.upload(values);
        });
        invalidateSharedMemory(context);
        realConvolution.execute(grid1, true);
        grid1.download(result);
        double maxError = 0, maxValue = 0;
        for (int x = 0; x < sizeX; x++)
            for (int y = 0; y < sizeY; y++)
                for (int z = 0; z < sizeZ; z++) {
                    const size_t index = (x*(size_t) sizeY+y)*sizeZ+z;
                    const double error = abs(getValue(x, y, z)-realPart[index]);
                    ASSERT(isfinite(error));
                    maxError = max(maxError, error);
                    maxValue = max(maxValue, abs(realPart[index]));
                }
        ASSERT(maxError < 1e-6*maxValue);
    }
}

/**
 * Spread charges onto the grid, and compute the forces in a random potential.
 */
void testSpreadAndGather(CudaContext& context, int sizeX, int sizeY, int sizeZ, int order) {
    const int size[] = {sizeX, sizeY, sizeZ};
    const int numAtoms = context.getNumAtoms();
    const Vec3 box[] = {Vec3(0.1*sizeX, 0, 0), Vec3(0.02*sizeX, 0.11*sizeY, 0), Vec3(-0.03*sizeX, 0.03*sizeY, 0.09*sizeZ)};
    const double volume = box[0].dot(box[1].cross(box[2]));
    const Vec3 recip[] = {box[1].cross(box[2])/volume, box[2].cross(box[0])/volume, box[0].cross(box[1])/volume};

    // Atoms can be outside of the box.  Let some regions of the grid contain many of them, and others none.

    vector<mm_float4> posq(context.getPaddedNumAtoms(), mm_float4(0, 0, 0, 0));
    for (int i = 0; i < numAtoms; i++) {
        double f[3];
        for (int j = 0; j < 3; j++)
            f[j] = (i%3 == 0 ? 0.2*genrand_real2(sfmt) : 1.0*genrand_real2(sfmt))*(j == 1 ? 0.8 : 1.0)+(i%5-2);
        const Vec3 pos = box[0]*f[0]+box[1]*f[1]+box[2]*f[2];
        posq[i] = mm_float4((float) pos[0], (float) pos[1], (float) pos[2], (float) (genrand_real2(sfmt)-0.5));
    }
    context.getPosq().upload(posq);
    GridBricks bricks(context, numAtoms, sizeX, sizeY, sizeZ, createWindow(order), {{0, 1}});
    map<string, string> defines = bricks.getDefines();
    defines["WEIGHT_TYPE"] = "real4";
    defines["WEIGHT(atom)"] = "weight[atom].w";
    defines["FORCE_SCALE"] = "(-1)";
    ComputeProgram program = context.compileProgram(bricks.getWindowSource()+CudaKernelSources::gridBricks+CudaKernelSources::scalarBricks, defines);
    bricks.createKernels(program, context.getPosq());
    CudaArray grid(context, (size_t) sizeX*sizeY*sizeZ, sizeof(float), "grid");
    ComputeKernel spread = program->createKernel("spreadScalar");
    spread->addArg();
    spread->addArg(context.getPosq());
    spread->addArg(bricks.getBrickGrid());
    bricks.addAtomArgs(spread);
    ComputeKernel gather = program->createKernel("gatherScalar");
    gather->addArg(grid);
    gather->addArg(context.getPosq());
    gather->addArg(context.getLongForceBuffer());
    bricks.addAtomArgs(gather);
    mm_float4 boxFloat[3], recipFloat[3];
    for (int i = 0; i < 3; i++) {
        boxFloat[i] = mm_float4((float) box[i][0], (float) box[i][1], (float) box[i][2], 0);
        recipFloat[i] = mm_float4((float) (i == 0 ? 1/box[0][0] : i == 1 ? recip[0][1] : recip[0][2]),
                (float) (i == 0 ? 0 : i == 1 ? 1/box[1][1] : recip[1][2]), (float) (i == 2 ? 1/box[2][2] : 0), 0);
        gather->addArg(recipFloat[i]);
    }

    // Compute the density.

    invalidateSharedMemory(context);
    bricks.sortAtoms(boxFloat, recipFloat);
    invalidateSharedMemory(context);
    bricks.executeSpread(spread);
    bricks.sumBricks(grid, GridBricks::RealGrid);
    vector<float> density;
    grid.download(density);
    vector<double> expected(density.size(), 0.0);
    vector<int> start(3*numAtoms);
    vector<double> offset(3*numAtoms);
    for (int i = 0; i < numAtoms; i++) {
        const Vec3 pos(posq[i].x, posq[i].y, posq[i].z);
        for (int j = 0; j < 3; j++) {
            const double f = pos.dot(recip[j]), scaled = (f-floor(f))*size[j];
            start[3*i+j] = (int) floor(scaled);
            offset[3*i+j] = scaled-floor(scaled)-0.5;
        }
        for (int x = 0; x < order; x++)
            for (int y = 0; y < order; y++)
                for (int z = 0; z < order; z++)
                    expected[(((start[3*i]+x)%sizeX)*(size_t) sizeY+(start[3*i+1]+y)%sizeY)*sizeZ+(start[3*i+2]+z)%sizeZ] +=
                            posq[i].w*evaluateWindow(order, x, offset[3*i], false)*evaluateWindow(order, y, offset[3*i+1], false)*
                            evaluateWindow(order, z, offset[3*i+2], false);
    }
    double maxError = 0, maxValue = 0;
    for (size_t i = 0; i < density.size(); i++) {
        ASSERT(isfinite(density[i]));
        maxError = max(maxError, fabs(density[i]-expected[i]));
        maxValue = max(maxValue, fabs(expected[i]));
    }
    ASSERT(maxError < 2e-5*maxValue); // The positions are in single precision.

    // Compute the forces.

    vector<float> potential(density.size());
    for (float& value : potential)
        value = (float) genrand_real2(sfmt);
    grid.upload(potential);
    context.clearBuffer(context.getLongForceBuffer());
    invalidateSharedMemory(context);
    bricks.executeGather(gather);
    vector<long long> force;
    context.getLongForceBuffer().download(force);
    double error2 = 0, norm2 = 0;
    for (int i = 0; i < numAtoms; i++) {
        Vec3 expectedForce;
        for (int x = 0; x < order; x++)
            for (int y = 0; y < order; y++)
                for (int z = 0; z < order; z++) {
                    const double value = potential[(((start[3*i]+x)%sizeX)*(size_t) sizeY+(start[3*i+1]+y)%sizeY)*sizeZ+(start[3*i+2]+z)%sizeZ];
                    const int point[] = {x, y, z};
                    for (int j = 0; j < 3; j++) {
                        double term = -posq[i].w*value*size[j];
                        for (int k = 0; k < 3; k++)
                            term *= evaluateWindow(order, point[k], offset[3*i+k], j == k);
                        expectedForce += recip[j]*term;
                    }
                }
        const double scale = 1.0/0x100000000LL;
        const int stride = context.getPaddedNumAtoms();
        const Vec3 delta = Vec3(scale*force[i], scale*force[i+stride], scale*force[i+2*stride])-expectedForce;
        error2 += delta.dot(delta);
        norm2 += expectedForce.dot(expectedForce);
    }
    ASSERT(sqrt(error2/norm2) < 2e-5);
}

/**
 * Compute the potential of charges.  The result must be the same if the grid is divided into slabs.
 */
void testSlabs(CudaContext& context, int sizeX, int sizeY, int sizeZ, int order, bool isReal) {
    const int numAtoms = context.getNumAtoms();
    vector<mm_float4> posq(context.getPaddedNumAtoms(), mm_float4(0, 0, 0, 0));
    for (int i = 0; i < numAtoms; i++)
        posq[i] = mm_float4((float) (0.1*sizeX*genrand_real2(sfmt)), (float) (0.1*sizeY*genrand_real2(sfmt)), (float) (0.1*sizeZ*genrand_real2(sfmt)),
                (float) (genrand_real2(sfmt)-0.4));
    context.getPosq().upload(posq);
    const Vec3 box[] = {Vec3(0.1*sizeX, 0, 0), Vec3(0, 0.1*sizeY, 0), Vec3(0, 0, 0.1*sizeZ)};
    const mm_float4 boxFloat[] = {mm_float4(0.1f*sizeX, 0, 0, 0), mm_float4(0, 0.1f*sizeY, 0, 0), mm_float4(0, 0, 0.1f*sizeZ, 0)};
    const mm_float4 recipFloat[] = {mm_float4(10.0f/sizeX, 0, 0, 0), mm_float4(0, 10.0f/sizeY, 0, 0), mm_float4(0, 0, 10.0f/sizeZ, 0)};
    const int size[] = {sizeX, sizeY, sizeZ};
    const int storedSizeZ = (isReal ? sizeZ/2+1 : sizeZ);
    const int channels = (isReal ? 1 : 2);
    CudaArray grid1(context, (size_t) sizeX*sizeY*sizeZ, sizeof(mm_float2), "grid1");
    CudaArray grid2(context, (size_t) sizeX*sizeY*storedSizeZ, sizeof(mm_float2), "grid2");
    vector<float> expected, result(grid1.getSize()*2);
    double totalMemory = 0;
    set<int> numSlabs;
    for (double fraction : {0.0, 0.7, 0.5, 0.3, 0.1}) {
        GridBricks bricks(context, numAtoms, sizeX, sizeY, sizeZ, createWindow(order), {{0, 1}}, fraction*totalMemory);
        if (fraction == 0) {
            ASSERT_EQUAL(1, bricks.getNumSlabs());
            totalMemory = 4.0*bricks.getBrickGrid().getSize();
        }
        else if (bricks.getNumSlabs() > 1)
            ASSERT(4.0*bricks.getBrickGrid().getSize() < totalMemory);
        numSlabs.insert(bricks.getNumSlabs());
        map<string, string> defines = bricks.getDefines();
        defines["WEIGHT_TYPE"] = "real4";
        defines["WEIGHT(atom)"] = "weight[atom].w";
        defines["FORCE_SCALE"] = "(-1)";
        ComputeProgram program = context.compileProgram(bricks.getWindowSource()+CudaKernelSources::gridBricks+CudaKernelSources::scalarBricks, defines);
        bricks.createKernels(program, context.getPosq());
        ComputeKernel spread = program->createKernel("spreadScalar");
        spread->addArg();
        spread->addArg(context.getPosq());
        spread->addArg(bricks.getBrickGrid());
        bricks.addAtomArgs(spread);
        bricks.sortAtoms(boxFloat, recipFloat);
        GridConvolution convolution(context, bricks, CudaKernelSources::gridBricks+CudaKernelSources::gridConvolution, isReal, infinity);
        convolution.updateMultiplier(box, grid2, [&]() {
            vector<mm_float2> values;
            grid2.download(values);
            multiplyGrid<mm_float2>(values, size, storedSizeZ, isReal, box, infinity, [](mm_float2& value, double f) { value.x *= (float) f; value.y *= (float) f; });
            grid2.upload(values);
        });

        // Every point must have been written before it is read.

        bricks.getBrickGrid().upload(vector<float>(bricks.getBrickGrid().getSize(), nanf("")));
        for (int repeat = 0; repeat < 2; repeat++) {
            convolution.spreadAndExecute(spread, grid1, true);
            grid1.download(result.data());
            if (expected.size() == 0)
                expected = result;
            double maxError = 0, maxValue = 0;
            for (size_t i = 0; i < (size_t) channels*sizeX*sizeY*sizeZ; i++) {
                ASSERT(isfinite(result[i]));
                maxError = max(maxError, (double) fabs(result[i]-expected[i]));
                maxValue = max(maxValue, (double) fabs(expected[i]));
            }
            ASSERT(maxError < 2e-6*maxValue);
        }
        if (bricks.getNumSlabs() > 1) {
            bool threwException = false;
            try {
                bricks.executeSpread(spread);
            }
            catch (const exception& e) {
                threwException = true;
            }
            ASSERT(threwException);
        }
    }
    ASSERT(numSlabs.size() > 2);
}

/**
 * Check the sizes that are selected for a grid.
 */
void testFastSizes(CudaContext& context) {
    for (int minimum = 1; minimum < 700; minimum++) {
        const int size = GridConvolution::findFastSize(context, minimum);
        ASSERT(size >= minimum);
        ASSERT_EQUAL(size, context.findLegalFFTDimension(size));
        ASSERT_EQUAL(size, context.findFastGridDimension(minimum));
        ASSERT_EQUAL(size, GridConvolution::findFastSize(context, size));
        ASSERT(size <= 1.05*context.findLegalFFTDimension(minimum));
    }

    // These are the automatic grids for the boxes in the benchmarks.

    for (int size : {30, 42, 48, 60, 80, 84, 90, 96, 160, 168, 180, 360})
        ASSERT_EQUAL(size, GridConvolution::findFastSize(context, size));
    ASSERT_EQUAL(192, GridConvolution::findFastSize(context, 189));
    ASSERT_EQUAL(320, GridConvolution::findFastSize(context, 309));

    // GridConvolution does not support 384.  Sizes above 400 are never skipped.

    ASSERT_EQUAL(400, GridConvolution::findFastSize(context, 384));
    ASSERT_EQUAL(405, GridConvolution::findFastSize(context, 401));
    ASSERT_EQUAL(512, GridConvolution::findFastSize(context, 512));
}

int main(int argc, char* argv[]) {
    try {
        if (argc > 1)
            platform.setPropertyDefaultValue("Precision", string(argv[1]));
        if (platform.getPropertyDefaultValue("Precision") == "double") {
            // These classes are not used in double precision.

            cout << "Done" << endl;
            return 0;
        }
        init_gen_rand(0, sfmt);
        System system;
        for (int i = 0; i < 5000; i++)
            system.addParticle(0.0);
        CudaPlatform::PlatformData platformData(NULL, system, "", "true", platform.getPropertyDefaultValue("Precision"), "false",
                platform.getPropertyDefaultValue(CudaPlatform::CudaTempDirectory()),
                platform.getPropertyDefaultValue(CudaPlatform::CudaDisablePmeStream()), "false", 1, NULL);
        CudaContext& context = *platformData.contexts[0];
        context.initialize();
        context.setAsCurrent();

        // The lengths along each axis include every radix for which there is a transform.

        const vector<vector<int> > sizes = {{25, 27, 13}, {22, 28, 45}, {26, 33, 48}, {39, 42, 50}, {63, 75, 16}, {80, 84, 27}, {90, 98, 25},
                {96, 121, 20}, {125, 28, 128}, {144, 25, 162}, {30, 189, 200}, {169, 225, 24}};
        for (const vector<int>& size : sizes)
            for (int i = 0; i < 3; i++)
                testConvolution(context, size[i], size[(i+1)%3], size[(i+2)%3], 5, true, infinity, false);
        testConvolution(context, 45, 63, 49, 7, true, 2.5, true);
        testConvolution(context, 48, 50, 54, 4, true, 3.5, true);
        testConvolution(context, 36, 32, 30, 5, true, 5.0, true);
        testConvolution(context, 32, 30, 36, 6, false, 5.0, true);
        testConvolution(context, 48, 45, 50, 7, false, infinity, false);
        testConvolution(context, 63, 48, 45, 6, false, 3.0, false);
        testConvolution(context, 90, 105, 96, 9, true, 3.0, false);
        testConvolution(context, 75, 63, 81, 8, true, infinity, false);
        testSpreadAndGather(context, 45, 50, 48, 5);
        testSpreadAndGather(context, 27, 25, 28, 7);
        testSpreadAndGather(context, 63, 60, 72, 4);
        testSpreadAndGather(context, 80, 77, 90, 9);
        testFastSizes(context);
        testSlabs(context, 96, 45, 50, 5, true);
        testSlabs(context, 90, 48, 63, 5, true);
        testSlabs(context, 125, 40, 36, 4, true);
        testSlabs(context, 100, 54, 48, 7, true);
        testSlabs(context, 84, 45, 48, 5, false);
        testSlabs(context, 90, 40, 42, 9, false);
    }
    catch(const exception& e) {
        cout << "exception: " << e.what() << endl;
        return 1;
    }
    cout << "Done" << endl;
    return 0;
}
