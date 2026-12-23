/* -------------------------------------------------------------------------- *
 *                               OpenMMAmoeba                                 *
 * -------------------------------------------------------------------------- *
 * This is part of the OpenMM molecular simulation toolkit.                   *
 * See https://openmm.org/development.                                        *
 *                                                                            *
 * Portions copyright (c) 2008-2025 Stanford University and the Authors.      *
 * Authors: Peter Eastman, Mark Friedrichs                                    *
 * Contributors:                                                              *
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
#include "AmoebaCommonKernels.h"
#include "CommonAmoebaKernelSources.h"
#include "openmm/common/ContextSelector.h"
#include "openmm/internal/ContextImpl.h"
#include "openmm/internal/AmoebaGeneralizedKirkwoodForceImpl.h"
#include "openmm/internal/AmoebaMultipoleForceImpl.h"
#include "openmm/internal/AmoebaWcaDispersionForceImpl.h"
#include "openmm/internal/AmoebaTorsionTorsionForceImpl.h"
#include "openmm/internal/AmoebaVdwForceImpl.h"
#include "openmm/internal/NonbondedForceImpl.h"
#include "CommonKernelSources.h"
#include "SimTKOpenMMRealType.h"
#include "jama_lu.h"
#include <cctype>
#include "AmoebaEspPswf.h"
#include "AmoebaC3P5Coefficients.h"
#include "AmoebaC5Spline8.h"
#include "ChargeTable.h"
#include "P4Window.h"
#include "AmoebaBuffered147EspProfile.h"
#include "AmoebaBuffered147EspReciprocal.h"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <complex>
#include <condition_variable>
#include <cstring>
#include <cstdlib>
#include <fstream>
#include <functional>
#include <iomanip>
#include <iostream>
#include <limits>
#include <memory>
#include <map>
#include <mutex>
#include <set>
#ifdef _MSC_VER
#include <windows.h>
#endif

using namespace OpenMM;
using namespace std;

namespace {

static const int DefaultAmoebaEspGromacsCachedAtomsPerBlock = 32;
// Field recovery runs PME_ORDER threads per atom.  8 atoms per block gave 40- or 56-thread blocks, which with the
// platform limit on resident blocks per multiprocessor left most of each multiprocessor idle.
static const int DefaultAmoebaEspGromacsCachedFieldAtomsPerBlock = 32;
static const int DefaultAmoebaEspFixedSpreadBlockSize = 0;
static const int DefaultAmoebaEspInducedRecoverBlockSize = 0;

static int getAmoebaEspBinnedIterSpreadBinVolume(int pmeOrder);
static int getAmoebaEspBinnedIterSpreadBlockSize(int pmeOrder);

struct AmoebaEspGromacsCachedLaunchInfo {
    int threadsPerAtom;
    int blockSize;
    int launchedAtomsTotal;
    int totalThreads;
};

static AmoebaEspGromacsCachedLaunchInfo getAmoebaEspGromacsCachedLaunchInfo(int atomCount, int pmeOrder) {
    if (pmeOrder <= 0)
        throw OpenMMException("AMOEBA ESP GROMACS cached spread requires a positive PME order");
    // Order-5 ESP uses one warp per atom so the y/z stencil lanes stay warp-aligned.
    const int threadsPerAtom = (pmeOrder == 5 ? 32 : pmeOrder);
    const int maxAtomsPerBlock = max(1, 1024/threadsPerAtom);
    const int atomsPerBlock = min(DefaultAmoebaEspGromacsCachedAtomsPerBlock, maxAtomsPerBlock);
    if (atomsPerBlock <= 0)
        throw OpenMMException("AMOEBA ESP cached spread atoms-per-block must be positive");
    const int atomBatches = (max(0, atomCount)+atomsPerBlock-1)/atomsPerBlock;
    AmoebaEspGromacsCachedLaunchInfo info;
    info.threadsPerAtom = threadsPerAtom;
    info.blockSize = info.threadsPerAtom*atomsPerBlock;
    if (info.blockSize > 1024)
        throw OpenMMException("AMOEBA ESP cached spread produces a CUDA block larger than 1024 threads");
    info.launchedAtomsTotal = atomBatches*atomsPerBlock;
    info.totalThreads = atomBatches*info.blockSize;
    return info;
}

static AmoebaEspGromacsCachedLaunchInfo getAmoebaEspGromacsCachedFieldLaunchInfo(int atomCount, int pmeOrder) {
    if (pmeOrder <= 0)
        throw OpenMMException("AMOEBA ESP GROMACS cached field recovery requires a positive PME order");
    const int atomsPerBlock = DefaultAmoebaEspGromacsCachedFieldAtomsPerBlock;
    if (atomsPerBlock <= 0)
        throw OpenMMException("AMOEBA ESP cached field recovery atoms-per-block must be positive");
    const int atomBatches = (max(0, atomCount)+atomsPerBlock-1)/atomsPerBlock;
    AmoebaEspGromacsCachedLaunchInfo info;
    info.threadsPerAtom = pmeOrder;
    info.blockSize = info.threadsPerAtom*atomsPerBlock;
    if (info.blockSize > 1024)
        throw OpenMMException("AMOEBA ESP cached field recovery produces a CUDA block larger than 1024 threads");
    info.launchedAtomsTotal = atomBatches*atomsPerBlock;
    info.totalThreads = atomBatches*info.blockSize;
    return info;
}

static int getAmoebaEspBinnedIterSpreadBinVolume(int pmeOrder) {
    if (pmeOrder <= 0)
        throw OpenMMException("AMOEBA ESP binned iterative spread requires a positive PME order");
    const int binEdge = pmeOrder+1;
    return binEdge*binEdge*binEdge;
}

static int getAmoebaEspBinnedIterSpreadBlockSize(int pmeOrder) {
    const int binVolume = getAmoebaEspBinnedIterSpreadBinVolume(pmeOrder);
    if (pmeOrder > 8)
        return 0;
    int defaultBlockSize;
    if (pmeOrder == 5)
        defaultBlockSize = 224; // Order-5 bin volume is 216; 224 avoids idle lanes and pairs with launch_bounds(256, 3).
    else
        defaultBlockSize = min(1024, ((binVolume+31)/32)*32);
    const int blockSize = defaultBlockSize;
    if (blockSize == 0)
        return 0;
    if (blockSize%32 != 0)
        throw OpenMMException("AMOEBA ESP binned iterative spread block size must be a multiple of 32");
    if (blockSize < binVolume)
        throw OpenMMException("AMOEBA ESP binned iterative spread block size must cover the full spread cell volume");
    return blockSize;
}

static void executeAmoebaEspFixedSpreadKernel(ComputeKernel& kernel, int numAtoms) {
    const int blockSize = DefaultAmoebaEspFixedSpreadBlockSize;
    if (blockSize > 0) {
        if (blockSize > kernel->getMaxBlockSize())
            throw OpenMMException("AMOEBA ESP fixed spread block size exceeds the kernel maximum block size");
        kernel->execute(numAtoms, blockSize);
    }
    else
        kernel->execute(numAtoms);
}

static void executeAmoebaEspInducedRecoverKernel(ComputeKernel& kernel, int numAtoms) {
    const int blockSize = DefaultAmoebaEspInducedRecoverBlockSize;
    if (blockSize > 0) {
        if (blockSize > kernel->getMaxBlockSize())
            throw OpenMMException("AMOEBA ESP induced recovery block size exceeds the kernel maximum block size");
        kernel->execute(numAtoms, blockSize);
    }
    else
        kernel->execute(numAtoms);
}

struct AmoebaMultiGpuState {
    int numContexts = 0;
    std::vector<CommonCalcAmoebaMultipoleForceKernel*> kernels;
    std::vector<int> recipAtomStart;
    std::vector<int> recipAtomCount;
    mutable std::mutex mutex;
    mutable std::condition_variable cv;
    mutable int arrived = 0;
    mutable int generation = 0;
    mutable bool iterationConverged = false;
    mutable int fixedReduceGeneration = 0;
    mutable std::vector<int> fixedReduceArmedGeneration;
    mutable int iterativeReduceGeneration = 0;
    mutable std::vector<int> iterativeReduceArmedGeneration;
    mutable int iterativeBroadcastGeneration = 0;
    mutable std::vector<int> iterativeBroadcastArmedGeneration;
    mutable int initialBroadcastGeneration = 0;
    mutable std::vector<int> initialBroadcastArmedGeneration;
};

std::mutex amoebaMultiGpuRegistryMutex;
std::map<ContextImpl*, std::shared_ptr<AmoebaMultiGpuState> > amoebaMultiGpuRegistry;

pair<int, int> computeAtomRange(int numAtoms, int numContexts, int contextIndex) {
    const int start = (int) (((long long) numAtoms*contextIndex)/numContexts);
    const int end = (int) (((long long) numAtoms*(contextIndex+1))/numContexts);
    return make_pair(start, end-start);
}

bool shouldProfileAmoebaPme() {
    return std::getenv("JOINT_PROFILE")!=nullptr;
}

bool shouldDebugAmoebaPmeStageSync() {
    return false;
}

bool useCudaAmoebaMultiGpuDeviceCopy(ComputeContext& cc) {
    ContextImpl* context = cc.getContextImpl();
    return (context != NULL && context->getPlatform().getName() == "CUDA");
}

void ensureScratchLike(ComputeContext& cc, ComputeArray& scratch, const ComputeArray& src, const std::string& name) {
    if (!scratch.isInitialized())
        scratch.initialize(cc, src.getSize(), src.getElementSize(), name);
    else if (scratch.getSize() != src.getSize())
        scratch.resize(src.getSize());
    if (scratch.getElementSize() != src.getElementSize())
        throw OpenMMException("AMOEBA multi-GPU scratch array "+scratch.getName()+" has incompatible element size for "+src.getName());
}

void enqueueCrossContextCopyWait(ComputeContext& source, ComputeContext& target, std::vector<ComputeEvent>& pendingEvents) {
    ComputeEvent event = source.createEvent();
    event->enqueue();
    {
        ContextSelector selector(target);
        event->queueWait(target.getCurrentQueue());
    }
    pendingEvents.push_back(event);
}

bool shouldDebugAmoebaEspPhi() {
    return false;
}

bool shouldDebugAmoebaEspInducedGrid() {
    return false;
}

bool shouldDebugAmoebaEnergyBuffer() {
    return false;
}

bool shouldDebugAmoebaEspGrid() {
    return false;
}

bool shouldUseHippoPolarizationEnergyTotalDipole() {
    return false;
}

bool shouldDebugAmoebaPmeStages() {
    return false;
}

bool shouldDebugAmoebaMultiGpuPhase1() {
    return false;
}

bool shouldSkipAmoebaMultiGpuIterativeRecipBarrier() {
    return false;
}

bool shouldUseNegativeAmoebaEspFourierTargetOdd() {
    return false;
}

bool shouldUseAmoebaEspStencilShift() {
    return false;
}

bool shouldSkipAmoebaEspSelfTerms() {
    return false;
}

bool shouldUseAmoebaEspUnitcellDerivs() {
    return false;
}

bool shouldUseAmoebaEspGridTargetDerivs() {
    return false;
}

bool shouldUseAmoebaEspGridSourceDerivs() {
    return false;
}

bool shouldUseAmoebaEspGridContractionDerivs() {
    return false;
}

bool shouldUseAmoebaEspGridForceMultipoles() {
    return false;
}

bool shouldUseAmoebaEspQuadForceDerivAlt() {
    return false;
}

bool shouldUseAmoebaEspGatherReverseY() {
    return false;
}

bool shouldUseAmoebaEspGatherFlipY() {
    return false;
}

bool shouldUseAmoebaEspUnitcellThetaSource() {
    return false;
}

bool shouldUseAmoebaEspUnitcellThetaTarget() {
    return false;
}

bool shouldUseAmoebaEspUnitcellThetaTargetRelative() {
    return false;
}

bool shouldUseAmoebaEspUnitcellThetaTargetD2() {
    return false;
}

bool shouldUseAmoebaEspUnitcellThetaTargetD3() {
    return false;
}

bool shouldUseAmoebaEspInducedGeometryCache() {
    return true;
}

bool shouldUseAmoebaEspUnitcellPhiD2() {
    return false;
}

bool shouldUseAmoebaEspSourceQuadPi2() {
    return false;
}

bool shouldUseAmoebaEspSourceQuadGrid() {
    return false;
}

bool shouldUseAmoebaEspBsplineBasis() {
    return false;
}

bool shouldUseAmoebaEspIndependentDerivativeFits() {
    return false;
}

pswf::SpreadDerivativeFitMode getAmoebaEspSpreadDerivativeFitMode() {
    return pswf::DifferentiateSpreadPolynomial;
}



bool shouldUseAmoebaEspBinnedIterSpread() {
    return true;
}

bool shouldUseAmoebaEspGromacsCachedFieldRecover() {
    return true;
}


static void addAmoebaDirectDebugDefines(map<string, string>& defines) {
}

int getAmoebaEspMaxPolyOrder() {
    return 16;
}

int getAmoebaEspMaxSpreadPolyOrder() {
    return -1;
}

int getAmoebaEspMaxSpreadDerPolyOrder() {
    return -1;
}

int getAmoebaEspMinSpreadPolyOrder() {
    return -1;
}

int getAmoebaEspMinSpreadDerPolyOrder() {
    return -1;
}

int getAmoebaEspMinSplitFourierChebOrder() {
    return -1;
}

bool shouldUseAmoebaEspDirectPolyBn123() {
    return false;
}

bool shouldUseAmoebaEspFusedIterativeField() {
    return true;
}

bool shouldUseAmoebaEspPackedBn123Table() {
    return true;
}

bool shouldUseAmoebaEspDirectPolyPackedBn123() {
    return false;
}

bool shouldUseAmoebaEspDirectPolyChebyshev() {
    return false;
}

std::string getAmoebaEspDirectPolyPreset() {
    return std::string();
}

int getAmoebaEspDirectPolyNumSegments() {
    return 2;
}

int getAmoebaEspDirectPolyOrder() {
    return 8;
}

double getAmoebaEspDirectPolyTolFactor() {
    return 1.0;
}

bool shouldUseAmoebaEspAliasedModuli() {
    return false;
}

int getAmoebaEspDiagnosticModuliDerivativeOrder() {
    return 0;
}

bool shouldDebugAmoebaEspCoeffOrders() {
    return false;
}

bool shouldLogAmoebaEspParams() {
    return false;
}

bool shouldUseAmoebaEspEwaldSplit() {
    return false;
}

bool shouldUseAmoebaEspDipoleCartesianContraction() {
    return false;
}

bool shouldUseAmoebaEspQuadrupoleCartesianContraction() {
    return false;
}

bool shouldDebugKeepAmoebaEspQuadDiagOnly() {
    return false;
}

bool shouldDebugKeepAmoebaEspQuadMixedOnly() {
    return false;
}

double getAmoebaEspSelfDipoleFieldMultiplier() {
    return 1.0;
}

double getAmoebaEspSelfChargeMultiplier() {
    return 1.0;
}

double getAmoebaEspSelfDipoleEnergyMultiplier() {
    return 1.0;
}

double getAmoebaEspQuadrupoleCartesianForceMultiplier() {
    return 1.0;
}

double getAmoebaEspSelfQuadrupoleFieldMultiplier() {
    return 1.0;
}

double getAmoebaEspSelfQuadrupoleEnergyMultiplier() {
    return 1.0;
}

double getAmoebaEspQuadrupoleSourceDiagonalMultiplier() {
    return 1.0;
}

double getAmoebaEspQuadrupoleSourceMixedMultiplier() {
    return 1.0;
}


double getAmoebaEspQuadrupoleDiagonalForceMultiplier() {
    return 1.0;
}

double getAmoebaEspQuadrupoleMixedForceMultiplier() {
    return 1.0;
}


double getAmoebaEspQuadrupoleDiagonalEnergyMultiplier() {
    return 1.0;
}

double getAmoebaEspQuadrupoleMixedEnergyMultiplier() {
    return 1.0;
}


double getAmoebaEspSelfQuadrupoleDiagonalFieldMultiplier() {
    return getAmoebaEspSelfQuadrupoleFieldMultiplier();
}

double getAmoebaEspSelfQuadrupoleMixedFieldMultiplier() {
    return getAmoebaEspSelfQuadrupoleFieldMultiplier();
}

double getAmoebaEspSelfQuadrupoleDiagonalEnergyMultiplier() {
    return getAmoebaEspSelfQuadrupoleEnergyMultiplier();
}

double getAmoebaEspSelfQuadrupoleMixedEnergyMultiplier() {
    return getAmoebaEspSelfQuadrupoleEnergyMultiplier();
}


double timeAndSync(ComputeContext& cc, const std::function<void()>& fn) {
    auto start = std::chrono::high_resolution_clock::now();
    fn();
    ComputeEvent syncEvent = cc.createEvent();
    syncEvent->enqueue();
    syncEvent->wait();
    auto end = std::chrono::high_resolution_clock::now();
    return std::chrono::duration<double>(end-start).count();
}

template <class T>
vector<float> toFloatVector(const vector<T>& input) {
    vector<float> output(input.size());
    for (int i = 0; i < (int) input.size(); i++)
        output[i] = (float) input[i];
    return output;
}

template <class T>
vector<double> toDoubleVector(const vector<T>& input) {
    vector<double> output(input.size());
    for (int i = 0; i < (int) input.size(); i++)
        output[i] = (double) input[i];
    return output;
}

double espHornerHost(const vector<float>& coeffs, int offset, int order, double x) {
    double value = coeffs[offset];
    for (int i = 1; i < order; i++)
        value = value*x + coeffs[offset+i];
    return value;
}

double espEvaluateChebyshevHost(const vector<float>& coeffs, double x) {
    const double t = 2*x - 1;
    double b1 = 0;
    double b2 = 0;
    for (int i = (int) coeffs.size()-1; i >= 1; --i) {
        double tmp = 2*t*b1 - b2 + coeffs[i];
        b2 = b1;
        b1 = tmp;
    }
    return coeffs[0] + t*b1 - b2;
}

void computeEspValuesHost(vector<double>& theta, double w, const vector<float>& coeffs, int pmeOrder, int polyOrder) {
    theta.resize(pmeOrder);
    for (int i = 0; i < pmeOrder; i++)
        theta[i] = espHornerHost(coeffs, i*polyOrder, polyOrder, w);
}

struct HostSplinePoint {
    vector<double> value;
    vector<double> deriv1;
    vector<double> deriv2;
    vector<double> deriv3;
};

void computeBsplinePointHost(HostSplinePoint& theta, double w, int pmeOrder);

void computeEspPointHost(HostSplinePoint& theta, double w, const vector<float>& coeffs,
        const vector<float>& derCoeffs, const vector<float>& der2Coeffs, const vector<float>& der3Coeffs,
        int pmeOrder, int polyOrder, int derPolyOrder, int der2PolyOrder, int der3PolyOrder) {
    theta.value.resize(pmeOrder);
    theta.deriv1.resize(pmeOrder);
    theta.deriv2.resize(pmeOrder);
    theta.deriv3.resize(pmeOrder);
    for (int i = 0; i < pmeOrder; i++) {
        theta.value[i] = espHornerHost(coeffs, i*polyOrder, polyOrder, w);
        theta.deriv1[i] = espHornerHost(derCoeffs, i*derPolyOrder, derPolyOrder, w);
        theta.deriv2[i] = espHornerHost(der2Coeffs, i*der2PolyOrder, der2PolyOrder, w);
        theta.deriv3[i] = espHornerHost(der3Coeffs, i*der3PolyOrder, der3PolyOrder, w);
    }
}

void computeEspValuesHost(HostSplinePoint& theta, double w, const vector<float>& coeffs, int pmeOrder, int polyOrder) {
    theta.value.resize(pmeOrder);
    theta.deriv1.clear();
    theta.deriv2.clear();
    theta.deriv3.clear();
    for (int i = 0; i < pmeOrder; i++)
        theta.value[i] = espHornerHost(coeffs, i*polyOrder, polyOrder, w);
}

template <class PosType>
Vec3 getWrappedPosition(const PosType& pos, const Vec3& a, const Vec3& b, const Vec3& c, const mm_double4 recipBoxVectors[3]) {
    Vec3 wrapped(pos.x, pos.y, pos.z);
    wrapped -= c*floor(wrapped[2]*recipBoxVectors[2].z+0.5);
    wrapped -= b*floor(wrapped[1]*recipBoxVectors[1].z+0.5);
    wrapped -= a*floor(wrapped[0]*recipBoxVectors[0].z+0.5);
    return wrapped;
}

double getEspAxisPhaseX(const Vec3& pos, const mm_double4 recipBoxVectors[3], int gridSize) {
    const double w = pos[0]*recipBoxVectors[0].x + pos[1]*recipBoxVectors[1].x + pos[2]*recipBoxVectors[2].x;
    const double fr = (w-floor(w))*gridSize;
    const int ifr = ((int) fr) % gridSize;
    return fr - ifr;
}

double getEspAxisPhaseY(const Vec3& pos, const mm_double4 recipBoxVectors[3], int gridSize) {
    const double w = pos[1]*recipBoxVectors[1].y + pos[2]*recipBoxVectors[2].y;
    const double fr = (w-floor(w))*gridSize;
    const int ifr = ((int) fr) % gridSize;
    return fr - ifr;
}

double getEspAxisPhaseZ(const Vec3& pos, const mm_double4 recipBoxVectors[3], int gridSize) {
    const double w = pos[2]*recipBoxVectors[2].z;
    const double fr = (w-floor(w))*gridSize;
    const int ifr = ((int) fr) % gridSize;
    return fr - ifr;
}

double getPmeAxisPhaseX(const Vec3& pos, const mm_double4 recipBoxVectors[3], int gridSize) {
    const double w = pos[0]*recipBoxVectors[0].x + pos[1]*recipBoxVectors[1].x + pos[2]*recipBoxVectors[2].x;
    const double fr = remainder(gridSize*(w-(int) (w+0.5)+0.5), (double) gridSize);
    const int ifr = (int) floor(fr);
    return fr - ifr;
}

double getPmeAxisPhaseY(const Vec3& pos, const mm_double4 recipBoxVectors[3], int gridSize) {
    const double w = pos[1]*recipBoxVectors[1].y + pos[2]*recipBoxVectors[2].y;
    const double fr = remainder(gridSize*(w-(int) (w+0.5)+0.5), (double) gridSize);
    const int ifr = (int) floor(fr);
    return fr - ifr;
}

double getPmeAxisPhaseZ(const Vec3& pos, const mm_double4 recipBoxVectors[3], int gridSize) {
    const double w = pos[2]*recipBoxVectors[2].z;
    const double fr = remainder(gridSize*(w-(int) (w+0.5)+0.5), (double) gridSize);
    const int ifr = (int) floor(fr);
    return fr - ifr;
}

vector<complex<double> > computeEspStencilSpectrum(const vector<double>& theta, int gridSize, int stencilShift) {
    vector<complex<double> > spectrum(gridSize, complex<double>(0, 0));
    for (int k = 0; k < gridSize; k++) {
        const double factor = 2*M_PI*k/(double) gridSize;
        complex<double> sum(0, 0);
        for (int i = 0; i < (int) theta.size(); i++) {
            const double angle = factor*(i-stencilShift);
            sum += theta[i]*complex<double>(cos(angle), sin(angle));
        }
        spectrum[k] = sum;
    }
    return spectrum;
}

vector<double> computeBsplineValuesHost(double w, int pmeOrder) {
    vector<vector<double> > data(pmeOrder+1, vector<double>(pmeOrder+1, 0.0));
    data[2][2] = w;
    data[2][1] = 1.0-w;
    data[3][3] = 0.5*w*data[2][2];
    data[3][2] = 0.5*((1.0+w)*data[2][1] + (2.0-w)*data[2][2]);
    data[3][1] = 0.5*(1.0-w)*data[2][1];
    for (int i = 4; i <= pmeOrder; i++) {
        const int k = i-1;
        const double denom = 1.0/k;
        data[i][i] = denom*w*data[k][k];
        for (int j = 1; j <= i-2; j++)
            data[i][i-j] = denom*((w+j)*data[k][i-j-1] + (i-j-w)*data[k][i-j]);
        data[i][1] = denom*(1.0-w)*data[k][1];
    }
    vector<double> theta(pmeOrder);
    for (int i = 1; i <= pmeOrder; i++)
        theta[i-1] = data[pmeOrder][i];
    return theta;
}

vector<double> computeBsplineModuliHost(int ndata, int pmeOrder) {
    vector<double> data(max(pmeOrder, 2), 0.0);
    double x = 0.0;
    data[0] = 1.0-x;
    data[1] = x;
    for (int i = 2; i < pmeOrder; i++) {
        const double denom = 1.0/i;
        data[i] = x*data[i-1]*denom;
        for (int j = 1; j < i; j++)
            data[i-j] = ((x+j)*data[i-j-1] + ((i-j+1)-x)*data[i-j])*denom;
        data[0] = (1.0-x)*data[0]*denom;
    }
    vector<double> bsplinesData(ndata+1, 0.0);
    for (int i = 2; i <= pmeOrder+1; i++)
        bsplinesData[i] = data[i-2];
    vector<double> moduli(ndata);
    double factor = 2.0*M_PI/ndata;
    for (int i = 0; i < ndata; i++) {
        double sc = 0.0;
        double ss = 0.0;
        for (int j = 1; j <= ndata; j++) {
            const double arg = factor*i*(j-1);
            sc += bsplinesData[j]*cos(arg);
            ss += bsplinesData[j]*sin(arg);
        }
        moduli[i] = sc*sc+ss*ss;
    }
    const double eps = 1.0e-7;
    if (moduli[0] < eps)
        moduli[0] = 0.9*moduli[1];
    for (int i = 1; i < ndata-1; i++)
        if (moduli[i] < eps)
            moduli[i] = 0.9*(moduli[i-1]+moduli[i+1]);
    if (moduli[ndata-1] < eps)
        moduli[ndata-1] = 0.9*moduli[ndata-2];
    const int jcut = 50;
    for (int i = 1; i <= ndata; i++) {
        int k = i-1;
        if (i > ndata/2)
            k -= ndata;
        double zeta;
        if (k == 0)
            zeta = 1.0;
        else {
            double sum1 = 1.0;
            double sum2 = 1.0;
            const double f = M_PI*k/ndata;
            for (int j = 1; j <= jcut; j++) {
                double arg = f/(f+M_PI*j);
                sum1 += pow(arg, pmeOrder);
                sum2 += pow(arg, 2*pmeOrder);
            }
            for (int j = 1; j <= jcut; j++) {
                double arg = f/(f-M_PI*j);
                sum1 += pow(arg, pmeOrder);
                sum2 += pow(arg, 2*pmeOrder);
            }
            zeta = sum2/sum1;
        }
        moduli[i-1] *= zeta*zeta;
    }
    return moduli;
}

void computeBsplinePointHost(HostSplinePoint& theta, double w, int pmeOrder) {
    vector<vector<double> > data(pmeOrder+1, vector<double>(pmeOrder+1, 0.0));
    data[2][2] = w;
    data[2][1] = 1.0-w;
    data[3][3] = 0.5*w*data[2][2];
    data[3][2] = 0.5*((1.0+w)*data[2][1] + (2.0-w)*data[2][2]);
    data[3][1] = 0.5*(1.0-w)*data[2][1];
    for (int i = 4; i <= pmeOrder; i++) {
        const int k = i-1;
        const double denom = 1.0/k;
        data[i][i] = denom*w*data[k][k];
        for (int j = 1; j <= i-2; j++)
            data[i][i-j] = denom*((w+j)*data[k][i-j-1] + (i-j-w)*data[k][i-j]);
        data[i][1] = denom*(1.0-w)*data[k][1];
    }
    int k = pmeOrder-1;
    data[k][pmeOrder] = data[k][pmeOrder-1];
    for (int i = pmeOrder-1; i >= 2; i--)
        data[k][i] = data[k][i-1] - data[k][i];
    data[k][1] = -data[k][1];

    k = pmeOrder-2;
    data[k][pmeOrder-1] = data[k][pmeOrder-2];
    for (int i = pmeOrder-2; i >= 2; i--)
        data[k][i] = data[k][i-1] - data[k][i];
    data[k][1] = -data[k][1];
    data[k][pmeOrder] = data[k][pmeOrder-1];
    for (int i = pmeOrder-1; i >= 2; i--)
        data[k][i] = data[k][i-1] - data[k][i];
    data[k][1] = -data[k][1];

    k = pmeOrder-3;
    data[k][pmeOrder-2] = data[k][pmeOrder-3];
    for (int i = pmeOrder-3; i >= 2; i--)
        data[k][i] = data[k][i-1] - data[k][i];
    data[k][1] = -data[k][1];
    data[k][pmeOrder-1] = data[k][pmeOrder-2];
    for (int i = pmeOrder-2; i >= 2; i--)
        data[k][i] = data[k][i-1] - data[k][i];
    data[k][1] = -data[k][1];
    data[k][pmeOrder] = data[k][pmeOrder-1];
    for (int i = pmeOrder-1; i >= 2; i--)
        data[k][i] = data[k][i-1] - data[k][i];
    data[k][1] = -data[k][1];

    theta.value.resize(pmeOrder);
    theta.deriv1.resize(pmeOrder);
    theta.deriv2.resize(pmeOrder);
    theta.deriv3.resize(pmeOrder);
    for (int i = 1; i <= pmeOrder; i++) {
        theta.value[i-1] = data[pmeOrder][i];
        theta.deriv1[i-1] = data[pmeOrder-1][i];
        theta.deriv2[i-1] = data[pmeOrder-2][i];
        theta.deriv3[i-1] = data[pmeOrder-3][i];
    }
}

struct EspQuadrupoleDiagSelfMatrix {
    double value[3][3];
    EspQuadrupoleDiagSelfMatrix() {
        memset(value, 0, sizeof(value));
    }
};

struct CartesianQuadrupoleSelfResult {
    double meshEnergy;
    double cphi[6];
    double dEdPhase[3];
    CartesianQuadrupoleSelfResult() : meshEnergy(0.0) {
        memset(cphi, 0, sizeof(cphi));
        memset(dEdPhase, 0, sizeof(dEdPhase));
    }
};

static inline void accumulateCartesianQuadrupoleSelfResult(const complex<double> d[6], const complex<double> dpx[6],
        const complex<double> dpy[6], const complex<double> dpz[6], const double q[6], double energyScaleWithEps,
        double cphiScaleNoEps, CartesianQuadrupoleSelfResult& result) {
    complex<double> source(0.0, 0.0);
    complex<double> dSourceX(0.0, 0.0);
    complex<double> dSourceY(0.0, 0.0);
    complex<double> dSourceZ(0.0, 0.0);
    for (int i = 0; i < 6; i++) {
        source += q[i]*d[i];
        dSourceX += q[i]*dpx[i];
        dSourceY += q[i]*dpy[i];
        dSourceZ += q[i]*dpz[i];
    }
    result.meshEnergy += energyScaleWithEps*norm(source);
    for (int i = 0; i < 6; i++)
        result.cphi[i] += cphiScaleNoEps*real(d[i]*conj(source));
    result.dEdPhase[0] += 2.0*energyScaleWithEps*real(dSourceX*conj(source));
    result.dEdPhase[1] += 2.0*energyScaleWithEps*real(dSourceY*conj(source));
    result.dEdPhase[2] += 2.0*energyScaleWithEps*real(dSourceZ*conj(source));
}

struct QuadrupoleSelfCorrectionResult {
    double meshEnergy;
    double dEdPhase[3];
    double dEdLab[5];
    double cphi[6];
    QuadrupoleSelfCorrectionResult() : meshEnergy(0.0) {
        memset(dEdPhase, 0, sizeof(dEdPhase));
        memset(dEdLab, 0, sizeof(dEdLab));
        memset(cphi, 0, sizeof(cphi));
    }
};

struct FractionalQuadrupoleSelfFieldResult {
    double fracPhi[3];
    FractionalQuadrupoleSelfFieldResult() {
        memset(fracPhi, 0, sizeof(fracPhi));
    }
};

static inline void buildQuadrupoleCphiFromLabDerivatives(const double dEdLab[5], double cphi[6]) {
    const double invEps = 1.0/ONE_4PI_EPS0;
    const double dQxx = 2.0*dEdLab[0]*invEps;
    const double dQyy = 2.0*dEdLab[3]*invEps;
    const double cphiZZ = -(dQxx+dQyy)/3.0;
    cphi[0] = dQxx + cphiZZ;
    cphi[1] = dQyy + cphiZZ;
    cphi[2] = cphiZZ;
    cphi[3] = dEdLab[1]*invEps;
    cphi[4] = dEdLab[2]*invEps;
    cphi[5] = dEdLab[4]*invEps;
}

static inline void accumulateQuadrupoleSelfCorrectionResult(const complex<double>& source, const complex<double>& dSourceX,
        const complex<double>& dSourceY, const complex<double>& dSourceZ, const complex<double> dLab[5],
        double energyScaleWithEps, QuadrupoleSelfCorrectionResult& result) {
    result.meshEnergy += energyScaleWithEps*norm(source);
    result.dEdPhase[0] += 2.0*energyScaleWithEps*real(dSourceX*conj(source));
    result.dEdPhase[1] += 2.0*energyScaleWithEps*real(dSourceY*conj(source));
    result.dEdPhase[2] += 2.0*energyScaleWithEps*real(dSourceZ*conj(source));
    for (int i = 0; i < 5; i++)
        result.dEdLab[i] += 2.0*energyScaleWithEps*real(dLab[i]*conj(source));
}

static inline void accumulateFractionalQuadrupoleSelfFieldResult(const complex<double>& source, const complex<double> targetFrac[3],
        double fieldScaleNoEps, FractionalQuadrupoleSelfFieldResult& result) {
    for (int i = 0; i < 3; i++)
        result.fracPhi[i] += fieldScaleNoEps*real(targetFrac[i]*conj(source));
}

bool shouldDebugAmoebaEspQuadrupoleSelfEnergy() {
    return false;
}

double computeEspCartesianQuadrupoleSelfEnergyHost(double phaseX, double phaseY, double phaseZ,
        int gridSizeX, int gridSizeY, int gridSizeZ, int pmeOrder, int polyOrder, int derPolyOrder,
        int der2PolyOrder, int der3PolyOrder, int stencilShift,
        const vector<float>& spreadCoeffs, const vector<float>& invModuliX, const vector<float>& invModuliY,
        const vector<float>& invModuliZ, const vector<float>& splitChebCoeffs, double argScale,
        const mm_double4 recipBoxVectors[3], double volume,
        double qxx, double qyy, double qxy, double qxz, double qyz) {
    HostSplinePoint thetaX, thetaY, thetaZ;
    computeEspValuesHost(thetaX, phaseX, spreadCoeffs, pmeOrder, polyOrder);
    computeEspValuesHost(thetaY, phaseY, spreadCoeffs, pmeOrder, polyOrder);
    computeEspValuesHost(thetaZ, phaseZ, spreadCoeffs, pmeOrder, polyOrder);
    vector<complex<double> > bx0 = computeEspStencilSpectrum(thetaX.value, gridSizeX, stencilShift);
    vector<complex<double> > by0 = computeEspStencilSpectrum(thetaY.value, gridSizeY, stencilShift);
    vector<complex<double> > bz0 = computeEspStencilSpectrum(thetaZ.value, gridSizeZ, stencilShift);
    const double qzz = -(qxx+qyy);
    const double scaleFactor = 0.25*ONE_4PI_EPS0/(M_PI*volume);
    double energy = 0.0;
    for (int kx = 0; kx < gridSizeX; kx++) {
        const int mx = (kx < (gridSizeX+1)/2 ? kx : kx-gridSizeX);
        for (int ky = 0; ky < gridSizeY; ky++) {
            const int my = (ky < (gridSizeY+1)/2 ? ky : ky-gridSizeY);
            for (int kz = 0; kz < gridSizeZ; kz++) {
                if (kx == 0 && ky == 0 && kz == 0)
                    continue;
                const int mz = (kz < (gridSizeZ+1)/2 ? kz : kz-gridSizeZ);
                const double mhx = mx*recipBoxVectors[0].x;
                const double mhy = mx*recipBoxVectors[1].x + my*recipBoxVectors[1].y;
                const double mhz = mx*recipBoxVectors[2].x + my*recipBoxVectors[2].y + mz*recipBoxVectors[2].z;
                const double m2 = mhx*mhx + mhy*mhy + mhz*mhz;
                if (m2 == 0.0)
                    continue;
                const double arg = sqrt(m2)*argScale;
                if (arg > 1.0)
                    continue;
                const double splitVal = espEvaluateChebyshevHost(splitChebCoeffs, arg);
                const double invMod = invModuliX[kx]*invModuliY[ky]*invModuliZ[kz];
                if (invMod == 0.0)
                    continue;
                const double kcx = 2.0*M_PI*mhx;
                const double kcy = 2.0*M_PI*mhy;
                const double kcz = 2.0*M_PI*mhz;
                const complex<double> base = bx0[kx]*by0[ky]*bz0[kz];
                const complex<double> symbol = base*(qxx*(-kcx*kcx) + qyy*(-kcy*kcy) + qzz*(-kcz*kcz)
                        + 2.0*qxy*(-kcx*kcy) + 2.0*qxz*(-kcx*kcz) + 2.0*qyz*(-kcy*kcz));
                energy += scaleFactor*splitVal*invMod/m2*norm(symbol);
            }
        }
    }
    return energy;
}

double computePmeCartesianQuadrupoleSelfEnergyHost(double phaseX, double phaseY, double phaseZ,
        int gridSizeX, int gridSizeY, int gridSizeZ, int pmeOrder, int stencilShift,
        const vector<double>& bsplineModuliX, const vector<double>& bsplineModuliY, const vector<double>& bsplineModuliZ,
        double alpha, const mm_double4 recipBoxVectors[3], double volume,
        double qxx, double qyy, double qxy, double qxz, double qyz) {
    vector<double> thetaX = computeBsplineValuesHost(phaseX, pmeOrder);
    vector<double> thetaY = computeBsplineValuesHost(phaseY, pmeOrder);
    vector<double> thetaZ = computeBsplineValuesHost(phaseZ, pmeOrder);
    vector<complex<double> > bx0 = computeEspStencilSpectrum(thetaX, gridSizeX, stencilShift);
    vector<complex<double> > by0 = computeEspStencilSpectrum(thetaY, gridSizeY, stencilShift);
    vector<complex<double> > bz0 = computeEspStencilSpectrum(thetaZ, gridSizeZ, stencilShift);
    const double qzz = -(qxx+qyy);
    const double scaleFactor = 0.5*ONE_4PI_EPS0/(M_PI*volume);
    const double expFactor = M_PI*M_PI/(alpha*alpha);
    double energy = 0.0;
    for (int kx = 0; kx < gridSizeX; kx++) {
        const int mx = (kx < (gridSizeX+1)/2 ? kx : kx-gridSizeX);
        for (int ky = 0; ky < gridSizeY; ky++) {
            const int my = (ky < (gridSizeY+1)/2 ? ky : ky-gridSizeY);
            for (int kz = 0; kz < gridSizeZ; kz++) {
                if (kx == 0 && ky == 0 && kz == 0)
                    continue;
                const int mz = (kz < (gridSizeZ+1)/2 ? kz : kz-gridSizeZ);
                const double mhx = mx*recipBoxVectors[0].x;
                const double mhy = mx*recipBoxVectors[1].x + my*recipBoxVectors[1].y;
                const double mhz = mx*recipBoxVectors[2].x + my*recipBoxVectors[2].y + mz*recipBoxVectors[2].z;
                const double m2 = mhx*mhx + mhy*mhy + mhz*mhz;
                if (m2 == 0.0)
                    continue;
                const double denom = m2*bsplineModuliX[kx]*bsplineModuliY[ky]*bsplineModuliZ[kz];
                if (denom == 0.0)
                    continue;
                const double kcx = 2.0*M_PI*mhx;
                const double kcy = 2.0*M_PI*mhy;
                const double kcz = 2.0*M_PI*mhz;
                const complex<double> base = bx0[kx]*by0[ky]*bz0[kz];
                const complex<double> symbol = base*(qxx*(-kcx*kcx) + qyy*(-kcy*kcy) + qzz*(-kcz*kcz)
                        + 2.0*qxy*(-kcx*kcy) + 2.0*qxz*(-kcx*kcz) + 2.0*qyz*(-kcy*kcz));
                energy += scaleFactor*exp(-expFactor*m2)/denom*norm(symbol);
            }
        }
    }
    return energy;
}

QuadrupoleSelfCorrectionResult computePmeCartesianQuadrupoleSelfCorrectionResultHost(double phaseX, double phaseY, double phaseZ,
        int gridSizeX, int gridSizeY, int gridSizeZ, int pmeOrder, int stencilShift,
        const vector<double>& bsplineModuliX, const vector<double>& bsplineModuliY, const vector<double>& bsplineModuliZ,
        double alpha, const mm_double4 recipBoxVectors[3], double volume,
        double qxx, double qyy, double qxy, double qxz, double qyz) {
    HostSplinePoint thetaX, thetaY, thetaZ;
    computeBsplinePointHost(thetaX, phaseX, pmeOrder);
    computeBsplinePointHost(thetaY, phaseY, pmeOrder);
    computeBsplinePointHost(thetaZ, phaseZ, pmeOrder);
    vector<complex<double> > bx0 = computeEspStencilSpectrum(thetaX.value, gridSizeX, stencilShift);
    vector<complex<double> > by0 = computeEspStencilSpectrum(thetaY.value, gridSizeY, stencilShift);
    vector<complex<double> > bz0 = computeEspStencilSpectrum(thetaZ.value, gridSizeZ, stencilShift);
    vector<complex<double> > bx1 = computeEspStencilSpectrum(thetaX.deriv1, gridSizeX, stencilShift);
    vector<complex<double> > by1 = computeEspStencilSpectrum(thetaY.deriv1, gridSizeY, stencilShift);
    vector<complex<double> > bz1 = computeEspStencilSpectrum(thetaZ.deriv1, gridSizeZ, stencilShift);
    const double lab[5] = {qxx, qxy, qxz, qyy, qyz};
    const double scaleFactor = 0.5*ONE_4PI_EPS0/(M_PI*volume);
    const double expFactor = M_PI*M_PI/(alpha*alpha);
    QuadrupoleSelfCorrectionResult result;
    for (int kx = 0; kx < gridSizeX; kx++) {
        const int mx = (kx < (gridSizeX+1)/2 ? kx : kx-gridSizeX);
        for (int ky = 0; ky < gridSizeY; ky++) {
            const int my = (ky < (gridSizeY+1)/2 ? ky : ky-gridSizeY);
            for (int kz = 0; kz < gridSizeZ; kz++) {
                if (kx == 0 && ky == 0 && kz == 0)
                    continue;
                const int mz = (kz < (gridSizeZ+1)/2 ? kz : kz-gridSizeZ);
                const double mhx = mx*recipBoxVectors[0].x;
                const double mhy = mx*recipBoxVectors[1].x + my*recipBoxVectors[1].y;
                const double mhz = mx*recipBoxVectors[2].x + my*recipBoxVectors[2].y + mz*recipBoxVectors[2].z;
                const double m2 = mhx*mhx + mhy*mhy + mhz*mhz;
                if (m2 == 0.0)
                    continue;
                const double denom = m2*bsplineModuliX[kx]*bsplineModuliY[ky]*bsplineModuliZ[kz];
                if (denom == 0.0)
                    continue;
                const double kcx = 2.0*M_PI*mhx;
                const double kcy = 2.0*M_PI*mhy;
                const double kcz = 2.0*M_PI*mhz;
                const complex<double> base = bx0[kx]*by0[ky]*bz0[kz];
                const complex<double> dBaseX = bx1[kx]*by0[ky]*bz0[kz];
                const complex<double> dBaseY = bx0[kx]*by1[ky]*bz0[kz];
                const complex<double> dBaseZ = bx0[kx]*by0[ky]*bz1[kz];
                const double factor[5] = {
                    -kcx*kcx + kcz*kcz,
                    -2.0*kcx*kcy,
                    -2.0*kcx*kcz,
                    -kcy*kcy + kcz*kcz,
                    -2.0*kcy*kcz
                };
                complex<double> source(0.0, 0.0), dSourceX(0.0, 0.0), dSourceY(0.0, 0.0), dSourceZ(0.0, 0.0);
                complex<double> dLab[5];
                for (int i = 0; i < 5; i++) {
                    dLab[i] = base*factor[i];
                    source += lab[i]*dLab[i];
                    dSourceX += lab[i]*(dBaseX*factor[i]);
                    dSourceY += lab[i]*(dBaseY*factor[i]);
                    dSourceZ += lab[i]*(dBaseZ*factor[i]);
                }
                const double scalarMesh = exp(-expFactor*m2)/denom;
                accumulateQuadrupoleSelfCorrectionResult(source, dSourceX, dSourceY, dSourceZ, dLab,
                        scaleFactor*scalarMesh, result);
            }
        }
    }
    buildQuadrupoleCphiFromLabDerivatives(result.dEdLab, result.cphi);
    return result;
}

double computePmeBasisQuadrupoleSelfEnergyHost(double phaseX, double phaseY, double phaseZ,
        int gridSizeX, int gridSizeY, int gridSizeZ, int pmeOrder, int stencilShift,
        const vector<double>& bsplineModuliX, const vector<double>& bsplineModuliY, const vector<double>& bsplineModuliZ,
        double alpha, const mm_double4 recipBoxVectors[3], double volume,
        double qxx, double qyy, double qxy, double qxz, double qyz) {
    HostSplinePoint thetaX, thetaY, thetaZ;
    computeBsplinePointHost(thetaX, phaseX, pmeOrder);
    computeBsplinePointHost(thetaY, phaseY, pmeOrder);
    computeBsplinePointHost(thetaZ, phaseZ, pmeOrder);
    vector<complex<double> > bx0 = computeEspStencilSpectrum(thetaX.value, gridSizeX, stencilShift);
    vector<complex<double> > by0 = computeEspStencilSpectrum(thetaY.value, gridSizeY, stencilShift);
    vector<complex<double> > bz0 = computeEspStencilSpectrum(thetaZ.value, gridSizeZ, stencilShift);
    vector<complex<double> > bx1 = computeEspStencilSpectrum(thetaX.deriv1, gridSizeX, stencilShift);
    vector<complex<double> > by1 = computeEspStencilSpectrum(thetaY.deriv1, gridSizeY, stencilShift);
    vector<complex<double> > bz1 = computeEspStencilSpectrum(thetaZ.deriv1, gridSizeZ, stencilShift);
    vector<complex<double> > bx2 = computeEspStencilSpectrum(thetaX.deriv2, gridSizeX, stencilShift);
    vector<complex<double> > by2 = computeEspStencilSpectrum(thetaY.deriv2, gridSizeY, stencilShift);
    vector<complex<double> > bz2 = computeEspStencilSpectrum(thetaZ.deriv2, gridSizeZ, stencilShift);
    const double qzz = -(qxx+qyy);
    const double scaleFactor = 0.5*ONE_4PI_EPS0/(M_PI*volume);
    const double expFactor = M_PI*M_PI/(alpha*alpha);
    double energy = 0.0;
    for (int kx = 0; kx < gridSizeX; kx++) {
        const int mx = (kx < (gridSizeX+1)/2 ? kx : kx-gridSizeX);
        for (int ky = 0; ky < gridSizeY; ky++) {
            const int my = (ky < (gridSizeY+1)/2 ? ky : ky-gridSizeY);
            for (int kz = 0; kz < gridSizeZ; kz++) {
                if (kx == 0 && ky == 0 && kz == 0)
                    continue;
                const int mz = (kz < (gridSizeZ+1)/2 ? kz : kz-gridSizeZ);
                const double mhx = mx*recipBoxVectors[0].x;
                const double mhy = mx*recipBoxVectors[1].x + my*recipBoxVectors[1].y;
                const double mhz = mx*recipBoxVectors[2].x + my*recipBoxVectors[2].y + mz*recipBoxVectors[2].z;
                const double m2 = mhx*mhx + mhy*mhy + mhz*mhz;
                if (m2 == 0.0)
                    continue;
                const double denom = m2*bsplineModuliX[kx]*bsplineModuliY[ky]*bsplineModuliZ[kz];
                if (denom == 0.0)
                    continue;
                const complex<double> dxx = bx2[kx]*by0[ky]*bz0[kz];
                const complex<double> dyy = bx0[kx]*by2[ky]*bz0[kz];
                const complex<double> dzz = bx0[kx]*by0[ky]*bz2[kz];
                const complex<double> dxy = bx1[kx]*by1[ky]*bz0[kz];
                const complex<double> dxz = bx1[kx]*by0[ky]*bz1[kz];
                const complex<double> dyz = bx0[kx]*by1[ky]*bz1[kz];
                const complex<double> symbol = qxx*dxx + qyy*dyy + qzz*dzz
                        + 2.0*qxy*dxy + 2.0*qxz*dxz + 2.0*qyz*dyz;
                energy += scaleFactor*exp(-expFactor*m2)/denom*norm(symbol);
            }
        }
    }
    return energy;
}

double computeQuadrupoleRawEnergyFromCphiHost(const double cphi[10], double qxx, double qyy, double qxy, double qxz, double qyz) {
    const double qzz = -(qxx+qyy);
    return 0.5*ONE_4PI_EPS0*(qxx*cphi[4] + qyy*cphi[5] + qzz*cphi[6] +
            2.0*qxy*cphi[7] + 2.0*qxz*cphi[8] + 2.0*qyz*cphi[9]);
}

double computePmeQuadrupoleContinuumSelfEnergyHost(double alpha, double qxx, double qyy, double qxy, double qxz, double qyz) {
    const double qzz = -(qxx+qyy);
    const double qii = qxx*qxx + qyy*qyy + qzz*qzz + 2.0*(qxy*qxy + qxz*qxz + qyz*qyz);
    const double term = 2.0*alpha*alpha;
    const double fterm = -ONE_4PI_EPS0*alpha/std::sqrt(M_PI);
    return fterm*term*(2.0*term*qii/5.0);
}

double computeEspQuadrupoleContinuumSelfEnergyHost(double diagScale, double mixedScale, double qxx, double qyy, double qxy, double qxz, double qyz) {
    const double qzz = -(qxx+qyy);
    const double qiiDiag = qxx*qxx + qyy*qyy + qzz*qzz;
    const double qiiMixed = 2.0*(qxy*qxy + qxz*qxz + qyz*qyz);
    return ONE_4PI_EPS0*(diagScale*qiiDiag + mixedScale*qiiMixed);
}

void computeFractionalDiagQuadrupoleHost(double qxx, double qyy, int gridSizeX, int gridSizeY, int gridSizeZ,
        const mm_double4 recipBoxVectors[3], double out[3]) {
    const double qzz = -(qxx+qyy);
    const double a[3][3] = {
        {gridSizeX*recipBoxVectors[0].x, gridSizeX*recipBoxVectors[1].x, gridSizeX*recipBoxVectors[2].x},
        {gridSizeY*recipBoxVectors[0].y, gridSizeY*recipBoxVectors[1].y, gridSizeY*recipBoxVectors[2].y},
        {gridSizeZ*recipBoxVectors[0].z, gridSizeZ*recipBoxVectors[1].z, gridSizeZ*recipBoxVectors[2].z}
    };
    const int index1[] = {0, 0, 0, 1, 1, 2};
    const int index2[] = {0, 1, 2, 1, 2, 2};
    double b[6][6];
    for (int i = 0; i < 6; i++) {
        for (int j = 0; j < 6; j++) {
            b[i][j] = a[index1[i]][index1[j]]*a[index2[i]][index2[j]];
            if (index1[i] != index2[i])
                b[i][j] += a[index1[i]][index2[j]]*a[index2[i]][index1[j]];
        }
    }
    const double labDiag[3] = {qxx, qyy, qzz};
    const int diagSourceIndex[] = {0, 3, 5};
    const int diagTargetIndex[] = {0, 3, 5};
    for (int t = 0; t < 3; t++) {
        double value = 0.0;
        for (int s = 0; s < 3; s++)
            value += b[diagTargetIndex[t]][diagSourceIndex[s]]*labDiag[s];
        out[t] = value;
    }
}

void computeFractionalQuadrupoleHost(double qxx, double qyy, double qxy, double qxz, double qyz,
        int gridSizeX, int gridSizeY, int gridSizeZ, const mm_double4 recipBoxVectors[3], double out[6]) {
    const double a[3][3] = {
        {gridSizeX*recipBoxVectors[0].x, gridSizeX*recipBoxVectors[1].x, gridSizeX*recipBoxVectors[2].x},
        {gridSizeY*recipBoxVectors[0].y, gridSizeY*recipBoxVectors[1].y, gridSizeY*recipBoxVectors[2].y},
        {gridSizeZ*recipBoxVectors[0].z, gridSizeZ*recipBoxVectors[1].z, gridSizeZ*recipBoxVectors[2].z}
    };
    const int index1[] = {0, 0, 0, 1, 1, 2};
    const int index2[] = {0, 1, 2, 1, 2, 2};
    double b[6][6];
    for (int i = 0; i < 6; i++) {
        for (int j = 0; j < 6; j++) {
            b[i][j] = a[index1[i]][index1[j]]*a[index2[i]][index2[j]];
            if (index1[i] != index2[i])
                b[i][j] += a[index1[i]][index2[j]]*a[index2[i]][index1[j]];
        }
    }
    const double lab[5] = {qxx, qxy, qxz, qyy, qyz};
    const double quadScale[] = {1.0, 2.0, 2.0, 1.0, 2.0, 1.0};
    for (int j = 0; j < 6; j++) {
        double quadrupole = 0.0;
        for (int k = 0; k < 5; k++)
            quadrupole += quadScale[k]*b[j][k]*lab[k];
        quadrupole -= quadScale[5]*b[j][5]*(qxx+qyy);
        out[j] = quadrupole;
    }
}

void computeFractionalQuadrupoleTransformHost(int gridSizeX, int gridSizeY, int gridSizeZ,
        const mm_double4 recipBoxVectors[3], double transform[6][5]) {
    const double a[3][3] = {
        {gridSizeX*recipBoxVectors[0].x, gridSizeX*recipBoxVectors[1].x, gridSizeX*recipBoxVectors[2].x},
        {gridSizeY*recipBoxVectors[0].y, gridSizeY*recipBoxVectors[1].y, gridSizeY*recipBoxVectors[2].y},
        {gridSizeZ*recipBoxVectors[0].z, gridSizeZ*recipBoxVectors[1].z, gridSizeZ*recipBoxVectors[2].z}
    };
    const int index1[] = {0, 0, 0, 1, 1, 2};
    const int index2[] = {0, 1, 2, 1, 2, 2};
    double b[6][6];
    for (int i = 0; i < 6; i++) {
        for (int j = 0; j < 6; j++) {
            b[i][j] = a[index1[i]][index1[j]]*a[index2[i]][index2[j]];
            if (index1[i] != index2[i])
                b[i][j] += a[index1[i]][index2[j]]*a[index2[i]][index1[j]];
        }
    }
    for (int j = 0; j < 6; j++) {
        transform[j][0] = b[j][0]-b[j][5];
        transform[j][1] = 2.0*b[j][1];
        transform[j][2] = 2.0*b[j][2];
        transform[j][3] = b[j][3]-b[j][5];
        transform[j][4] = 2.0*b[j][4];
    }
}

double computePmeFractionalQuadrupoleSelfEnergyHost(double phaseX, double phaseY, double phaseZ,
        int gridSizeX, int gridSizeY, int gridSizeZ, int pmeOrder, int stencilShift,
        const vector<double>& bsplineModuliX, const vector<double>& bsplineModuliY, const vector<double>& bsplineModuliZ,
        double alpha, const mm_double4 recipBoxVectors[3], double volume,
        double qxx, double qyy, double qxy, double qxz, double qyz) {
    HostSplinePoint thetaX, thetaY, thetaZ;
    computeBsplinePointHost(thetaX, phaseX, pmeOrder);
    computeBsplinePointHost(thetaY, phaseY, pmeOrder);
    computeBsplinePointHost(thetaZ, phaseZ, pmeOrder);
    vector<complex<double> > bx0 = computeEspStencilSpectrum(thetaX.value, gridSizeX, stencilShift);
    vector<complex<double> > by0 = computeEspStencilSpectrum(thetaY.value, gridSizeY, stencilShift);
    vector<complex<double> > bz0 = computeEspStencilSpectrum(thetaZ.value, gridSizeZ, stencilShift);
    vector<complex<double> > bx1 = computeEspStencilSpectrum(thetaX.deriv1, gridSizeX, stencilShift);
    vector<complex<double> > by1 = computeEspStencilSpectrum(thetaY.deriv1, gridSizeY, stencilShift);
    vector<complex<double> > bz1 = computeEspStencilSpectrum(thetaZ.deriv1, gridSizeZ, stencilShift);
    vector<complex<double> > bx2 = computeEspStencilSpectrum(thetaX.deriv2, gridSizeX, stencilShift);
    vector<complex<double> > by2 = computeEspStencilSpectrum(thetaY.deriv2, gridSizeY, stencilShift);
    vector<complex<double> > bz2 = computeEspStencilSpectrum(thetaZ.deriv2, gridSizeZ, stencilShift);
    double fracQ[6];
    computeFractionalQuadrupoleHost(qxx, qyy, qxy, qxz, qyz, gridSizeX, gridSizeY, gridSizeZ, recipBoxVectors, fracQ);
    const double scaleFactor = 0.5*ONE_4PI_EPS0/(M_PI*volume);
    const double expFactor = M_PI*M_PI/(alpha*alpha);
    double energy = 0.0;
    for (int kx = 0; kx < gridSizeX; kx++) {
        const int mx = (kx < (gridSizeX+1)/2 ? kx : kx-gridSizeX);
        for (int ky = 0; ky < gridSizeY; ky++) {
            const int my = (ky < (gridSizeY+1)/2 ? ky : ky-gridSizeY);
            for (int kz = 0; kz < gridSizeZ; kz++) {
                if (kx == 0 && ky == 0 && kz == 0)
                    continue;
                const int mz = (kz < (gridSizeZ+1)/2 ? kz : kz-gridSizeZ);
                const double mhx = mx*recipBoxVectors[0].x;
                const double mhy = mx*recipBoxVectors[1].x + my*recipBoxVectors[1].y;
                const double mhz = mx*recipBoxVectors[2].x + my*recipBoxVectors[2].y + mz*recipBoxVectors[2].z;
                const double m2 = mhx*mhx + mhy*mhy + mhz*mhz;
                if (m2 == 0.0)
                    continue;
                const double denom = m2*bsplineModuliX[kx]*bsplineModuliY[ky]*bsplineModuliZ[kz];
                if (denom == 0.0)
                    continue;
                const complex<double> dxx = bx2[kx]*by0[ky]*bz0[kz];
                const complex<double> dxy = bx1[kx]*by1[ky]*bz0[kz];
                const complex<double> dxz = bx1[kx]*by0[ky]*bz1[kz];
                const complex<double> dyy = bx0[kx]*by2[ky]*bz0[kz];
                const complex<double> dyz = bx0[kx]*by1[ky]*bz1[kz];
                const complex<double> dzz = bx0[kx]*by0[ky]*bz2[kz];
                const complex<double> symbol = fracQ[0]*dxx + fracQ[1]*dxy + fracQ[2]*dxz
                        + fracQ[3]*dyy + fracQ[4]*dyz + fracQ[5]*dzz;
                energy += scaleFactor*exp(-expFactor*m2)/denom*norm(symbol);
            }
        }
    }
    return energy;
}

QuadrupoleSelfCorrectionResult computePmeFractionalQuadrupoleSelfCorrectionResultHost(double phaseX, double phaseY, double phaseZ,
        int gridSizeX, int gridSizeY, int gridSizeZ, int pmeOrder, int stencilShift,
        const vector<double>& bsplineModuliX, const vector<double>& bsplineModuliY, const vector<double>& bsplineModuliZ,
        double alpha, const mm_double4 recipBoxVectors[3], double volume,
        double qxx, double qyy, double qxy, double qxz, double qyz) {
    HostSplinePoint thetaX, thetaY, thetaZ;
    computeBsplinePointHost(thetaX, phaseX, pmeOrder);
    computeBsplinePointHost(thetaY, phaseY, pmeOrder);
    computeBsplinePointHost(thetaZ, phaseZ, pmeOrder);
    vector<complex<double> > bx0 = computeEspStencilSpectrum(thetaX.value, gridSizeX, stencilShift);
    vector<complex<double> > by0 = computeEspStencilSpectrum(thetaY.value, gridSizeY, stencilShift);
    vector<complex<double> > bz0 = computeEspStencilSpectrum(thetaZ.value, gridSizeZ, stencilShift);
    vector<complex<double> > bx1 = computeEspStencilSpectrum(thetaX.deriv1, gridSizeX, stencilShift);
    vector<complex<double> > by1 = computeEspStencilSpectrum(thetaY.deriv1, gridSizeY, stencilShift);
    vector<complex<double> > bz1 = computeEspStencilSpectrum(thetaZ.deriv1, gridSizeZ, stencilShift);
    vector<complex<double> > bx2 = computeEspStencilSpectrum(thetaX.deriv2, gridSizeX, stencilShift);
    vector<complex<double> > by2 = computeEspStencilSpectrum(thetaY.deriv2, gridSizeY, stencilShift);
    vector<complex<double> > bz2 = computeEspStencilSpectrum(thetaZ.deriv2, gridSizeZ, stencilShift);
    vector<complex<double> > bx3 = computeEspStencilSpectrum(thetaX.deriv3, gridSizeX, stencilShift);
    vector<complex<double> > by3 = computeEspStencilSpectrum(thetaY.deriv3, gridSizeY, stencilShift);
    vector<complex<double> > bz3 = computeEspStencilSpectrum(thetaZ.deriv3, gridSizeZ, stencilShift);
    double fracQ[6];
    double transform[6][5];
    computeFractionalQuadrupoleHost(qxx, qyy, qxy, qxz, qyz, gridSizeX, gridSizeY, gridSizeZ, recipBoxVectors, fracQ);
    computeFractionalQuadrupoleTransformHost(gridSizeX, gridSizeY, gridSizeZ, recipBoxVectors, transform);
    const double scaleFactor = 0.5*ONE_4PI_EPS0/(M_PI*volume);
    const double expFactor = M_PI*M_PI/(alpha*alpha);
    QuadrupoleSelfCorrectionResult result;
    for (int kx = 0; kx < gridSizeX; kx++) {
        const int mx = (kx < (gridSizeX+1)/2 ? kx : kx-gridSizeX);
        for (int ky = 0; ky < gridSizeY; ky++) {
            const int my = (ky < (gridSizeY+1)/2 ? ky : ky-gridSizeY);
            for (int kz = 0; kz < gridSizeZ; kz++) {
                if (kx == 0 && ky == 0 && kz == 0)
                    continue;
                const int mz = (kz < (gridSizeZ+1)/2 ? kz : kz-gridSizeZ);
                const double mhx = mx*recipBoxVectors[0].x;
                const double mhy = mx*recipBoxVectors[1].x + my*recipBoxVectors[1].y;
                const double mhz = mx*recipBoxVectors[2].x + my*recipBoxVectors[2].y + mz*recipBoxVectors[2].z;
                const double m2 = mhx*mhx + mhy*mhy + mhz*mhz;
                if (m2 == 0.0)
                    continue;
                const double denom = m2*bsplineModuliX[kx]*bsplineModuliY[ky]*bsplineModuliZ[kz];
                if (denom == 0.0)
                    continue;
                const complex<double> d[6] = {
                    bx2[kx]*by0[ky]*bz0[kz],
                    bx1[kx]*by1[ky]*bz0[kz],
                    bx1[kx]*by0[ky]*bz1[kz],
                    bx0[kx]*by2[ky]*bz0[kz],
                    bx0[kx]*by1[ky]*bz1[kz],
                    bx0[kx]*by0[ky]*bz2[kz]
                };
                const complex<double> dpx[6] = {
                    bx3[kx]*by0[ky]*bz0[kz],
                    bx2[kx]*by1[ky]*bz0[kz],
                    bx2[kx]*by0[ky]*bz1[kz],
                    bx1[kx]*by2[ky]*bz0[kz],
                    bx1[kx]*by1[ky]*bz1[kz],
                    bx1[kx]*by0[ky]*bz2[kz]
                };
                const complex<double> dpy[6] = {
                    bx2[kx]*by1[ky]*bz0[kz],
                    bx1[kx]*by2[ky]*bz0[kz],
                    bx1[kx]*by1[ky]*bz1[kz],
                    bx0[kx]*by3[ky]*bz0[kz],
                    bx0[kx]*by2[ky]*bz1[kz],
                    bx0[kx]*by1[ky]*bz2[kz]
                };
                const complex<double> dpz[6] = {
                    bx2[kx]*by0[ky]*bz1[kz],
                    bx1[kx]*by1[ky]*bz1[kz],
                    bx1[kx]*by0[ky]*bz2[kz],
                    bx0[kx]*by2[ky]*bz1[kz],
                    bx0[kx]*by1[ky]*bz2[kz],
                    bx0[kx]*by0[ky]*bz3[kz]
                };
                complex<double> source(0.0, 0.0), dSourceX(0.0, 0.0), dSourceY(0.0, 0.0), dSourceZ(0.0, 0.0);
                complex<double> dLab[5] = {complex<double>(0.0, 0.0), complex<double>(0.0, 0.0), complex<double>(0.0, 0.0),
                                           complex<double>(0.0, 0.0), complex<double>(0.0, 0.0)};
                for (int i = 0; i < 6; i++) {
                    source += fracQ[i]*d[i];
                    dSourceX += fracQ[i]*dpx[i];
                    dSourceY += fracQ[i]*dpy[i];
                    dSourceZ += fracQ[i]*dpz[i];
                    for (int j = 0; j < 5; j++)
                        dLab[j] += transform[i][j]*d[i];
                }
                const double scalarMesh = exp(-expFactor*m2)/denom;
                accumulateQuadrupoleSelfCorrectionResult(source, dSourceX, dSourceY, dSourceZ, dLab,
                        scaleFactor*scalarMesh, result);
            }
        }
    }
    buildQuadrupoleCphiFromLabDerivatives(result.dEdLab, result.cphi);
    return result;
}

FractionalQuadrupoleSelfFieldResult computePmeFractionalQuadrupoleSelfFieldHost(double phaseX, double phaseY, double phaseZ,
        int gridSizeX, int gridSizeY, int gridSizeZ, int pmeOrder, int stencilShift,
        const vector<double>& bsplineModuliX, const vector<double>& bsplineModuliY, const vector<double>& bsplineModuliZ,
        double alpha, const mm_double4 recipBoxVectors[3], double volume, const double fracQ[6]) {
    HostSplinePoint thetaX, thetaY, thetaZ;
    computeBsplinePointHost(thetaX, phaseX, pmeOrder);
    computeBsplinePointHost(thetaY, phaseY, pmeOrder);
    computeBsplinePointHost(thetaZ, phaseZ, pmeOrder);
    vector<complex<double> > bx0 = computeEspStencilSpectrum(thetaX.value, gridSizeX, stencilShift);
    vector<complex<double> > by0 = computeEspStencilSpectrum(thetaY.value, gridSizeY, stencilShift);
    vector<complex<double> > bz0 = computeEspStencilSpectrum(thetaZ.value, gridSizeZ, stencilShift);
    vector<complex<double> > bx1 = computeEspStencilSpectrum(thetaX.deriv1, gridSizeX, stencilShift);
    vector<complex<double> > by1 = computeEspStencilSpectrum(thetaY.deriv1, gridSizeY, stencilShift);
    vector<complex<double> > bz1 = computeEspStencilSpectrum(thetaZ.deriv1, gridSizeZ, stencilShift);
    vector<complex<double> > bx2 = computeEspStencilSpectrum(thetaX.deriv2, gridSizeX, stencilShift);
    vector<complex<double> > by2 = computeEspStencilSpectrum(thetaY.deriv2, gridSizeY, stencilShift);
    vector<complex<double> > bz2 = computeEspStencilSpectrum(thetaZ.deriv2, gridSizeZ, stencilShift);
    const double fieldScaleBase = 1.0/(M_PI*volume);
    const double expFactor = M_PI*M_PI/(alpha*alpha);
    FractionalQuadrupoleSelfFieldResult result;
    for (int kx = 0; kx < gridSizeX; kx++) {
        const int mx = (kx < (gridSizeX+1)/2 ? kx : kx-gridSizeX);
        for (int ky = 0; ky < gridSizeY; ky++) {
            const int my = (ky < (gridSizeY+1)/2 ? ky : ky-gridSizeY);
            for (int kz = 0; kz < gridSizeZ; kz++) {
                if (kx == 0 && ky == 0 && kz == 0)
                    continue;
                const int mz = (kz < (gridSizeZ+1)/2 ? kz : kz-gridSizeZ);
                const double mhx = mx*recipBoxVectors[0].x;
                const double mhy = mx*recipBoxVectors[1].x + my*recipBoxVectors[1].y;
                const double mhz = mx*recipBoxVectors[2].x + my*recipBoxVectors[2].y + mz*recipBoxVectors[2].z;
                const double m2 = mhx*mhx + mhy*mhy + mhz*mhz;
                if (m2 == 0.0)
                    continue;
                const double denom = m2*bsplineModuliX[kx]*bsplineModuliY[ky]*bsplineModuliZ[kz];
                if (denom == 0.0)
                    continue;
                const complex<double> sourceBasis[6] = {
                    bx2[kx]*by0[ky]*bz0[kz],
                    bx1[kx]*by1[ky]*bz0[kz],
                    bx1[kx]*by0[ky]*bz1[kz],
                    bx0[kx]*by2[ky]*bz0[kz],
                    bx0[kx]*by1[ky]*bz1[kz],
                    bx0[kx]*by0[ky]*bz2[kz]
                };
                const complex<double> targetFrac[3] = {
                    bx1[kx]*by0[ky]*bz0[kz],
                    bx0[kx]*by1[ky]*bz0[kz],
                    bx0[kx]*by0[ky]*bz1[kz]
                };
                complex<double> source(0.0, 0.0);
                for (int i = 0; i < 6; i++)
                    source += fracQ[i]*sourceBasis[i];
                const double scalarMesh = exp(-expFactor*m2)/denom;
                accumulateFractionalQuadrupoleSelfFieldResult(source, targetFrac, fieldScaleBase*scalarMesh, result);
            }
        }
    }
    return result;
}

FractionalQuadrupoleSelfFieldResult computeEspFractionalQuadrupoleSelfFieldHost(double phaseX, double phaseY, double phaseZ,
        int gridSizeX, int gridSizeY, int gridSizeZ, int pmeOrder, int polyOrder, int derPolyOrder,
        int der2PolyOrder, int der3PolyOrder, int stencilShift, const vector<float>& spreadCoeffs,
        const vector<float>& invModuliX, const vector<float>& invModuliY, const vector<float>& invModuliZ,
        const vector<float>& spreadDerCoeffs, const vector<float>& spreadDer2Coeffs, const vector<float>& spreadDer3Coeffs,
        const vector<float>& splitChebCoeffs, double argScale, const mm_double4 recipBoxVectors[3], double volume,
        const double fracQ[6]) {
    HostSplinePoint thetaX, thetaY, thetaZ;
    computeEspPointHost(thetaX, phaseX, spreadCoeffs, spreadDerCoeffs, spreadDer2Coeffs, spreadDer3Coeffs,
            pmeOrder, polyOrder, derPolyOrder, der2PolyOrder, der3PolyOrder);
    computeEspPointHost(thetaY, phaseY, spreadCoeffs, spreadDerCoeffs, spreadDer2Coeffs, spreadDer3Coeffs,
            pmeOrder, polyOrder, derPolyOrder, der2PolyOrder, der3PolyOrder);
    computeEspPointHost(thetaZ, phaseZ, spreadCoeffs, spreadDerCoeffs, spreadDer2Coeffs, spreadDer3Coeffs,
            pmeOrder, polyOrder, derPolyOrder, der2PolyOrder, der3PolyOrder);
    vector<complex<double> > bx0 = computeEspStencilSpectrum(thetaX.value, gridSizeX, stencilShift);
    vector<complex<double> > by0 = computeEspStencilSpectrum(thetaY.value, gridSizeY, stencilShift);
    vector<complex<double> > bz0 = computeEspStencilSpectrum(thetaZ.value, gridSizeZ, stencilShift);
    vector<complex<double> > bx1 = computeEspStencilSpectrum(thetaX.deriv1, gridSizeX, stencilShift);
    vector<complex<double> > by1 = computeEspStencilSpectrum(thetaY.deriv1, gridSizeY, stencilShift);
    vector<complex<double> > bz1 = computeEspStencilSpectrum(thetaZ.deriv1, gridSizeZ, stencilShift);
    vector<complex<double> > bx2 = computeEspStencilSpectrum(thetaX.deriv2, gridSizeX, stencilShift);
    vector<complex<double> > by2 = computeEspStencilSpectrum(thetaY.deriv2, gridSizeY, stencilShift);
    vector<complex<double> > bz2 = computeEspStencilSpectrum(thetaZ.deriv2, gridSizeZ, stencilShift);
    const double fieldScaleBase = 0.5/(M_PI*volume);
    FractionalQuadrupoleSelfFieldResult result;
    for (int kx = 0; kx < gridSizeX; kx++) {
        const int mx = (kx < (gridSizeX+1)/2 ? kx : kx-gridSizeX);
        for (int ky = 0; ky < gridSizeY; ky++) {
            const int my = (ky < (gridSizeY+1)/2 ? ky : ky-gridSizeY);
            for (int kz = 0; kz < gridSizeZ; kz++) {
                if (kx == 0 && ky == 0 && kz == 0)
                    continue;
                const int mz = (kz < (gridSizeZ+1)/2 ? kz : kz-gridSizeZ);
                const double mhx = mx*recipBoxVectors[0].x;
                const double mhy = mx*recipBoxVectors[1].x + my*recipBoxVectors[1].y;
                const double mhz = mx*recipBoxVectors[2].x + my*recipBoxVectors[2].y + mz*recipBoxVectors[2].z;
                const double m2 = mhx*mhx + mhy*mhy + mhz*mhz;
                if (m2 == 0.0)
                    continue;
                const double arg = sqrt(m2)*argScale;
                if (arg > 1.0)
                    continue;
                const double invMod = invModuliX[kx]*invModuliY[ky]*invModuliZ[kz];
                if (invMod == 0.0)
                    continue;
                const double splitVal = espEvaluateChebyshevHost(splitChebCoeffs, arg);
                const complex<double> sourceBasis[6] = {
                    bx2[kx]*by0[ky]*bz0[kz],
                    bx1[kx]*by1[ky]*bz0[kz],
                    bx1[kx]*by0[ky]*bz1[kz],
                    bx0[kx]*by2[ky]*bz0[kz],
                    bx0[kx]*by1[ky]*bz1[kz],
                    bx0[kx]*by0[ky]*bz2[kz]
                };
                const complex<double> targetFrac[3] = {
                    bx1[kx]*by0[ky]*bz0[kz],
                    bx0[kx]*by1[ky]*bz0[kz],
                    bx0[kx]*by0[ky]*bz1[kz]
                };
                complex<double> source(0.0, 0.0);
                for (int i = 0; i < 6; i++)
                    source += fracQ[i]*sourceBasis[i];
                const double scalarMesh = splitVal*invMod/m2;
                accumulateFractionalQuadrupoleSelfFieldResult(source, targetFrac, fieldScaleBase*scalarMesh, result);
            }
        }
    }
    return result;
}

QuadrupoleSelfCorrectionResult computeEspCartesianQuadrupoleSelfCorrectionResultHost(double phaseX, double phaseY, double phaseZ,
        int gridSizeX, int gridSizeY, int gridSizeZ, int pmeOrder, int polyOrder, int derPolyOrder,
        int der2PolyOrder, int der3PolyOrder, int stencilShift, const vector<float>& spreadCoeffs,
        const vector<float>& invModuliX, const vector<float>& invModuliY, const vector<float>& invModuliZ,
        const vector<float>& spreadDerCoeffs, const vector<float>& spreadDer2Coeffs, const vector<float>& spreadDer3Coeffs,
        const vector<float>& splitChebCoeffs, double argScale, const mm_double4 recipBoxVectors[3], double volume,
        double qxx, double qyy, double qxy, double qxz, double qyz) {
    HostSplinePoint thetaX, thetaY, thetaZ;
    computeEspPointHost(thetaX, phaseX, spreadCoeffs, spreadDerCoeffs, spreadDer2Coeffs, spreadDer3Coeffs,
            pmeOrder, polyOrder, derPolyOrder, der2PolyOrder, der3PolyOrder);
    computeEspPointHost(thetaY, phaseY, spreadCoeffs, spreadDerCoeffs, spreadDer2Coeffs, spreadDer3Coeffs,
            pmeOrder, polyOrder, derPolyOrder, der2PolyOrder, der3PolyOrder);
    computeEspPointHost(thetaZ, phaseZ, spreadCoeffs, spreadDerCoeffs, spreadDer2Coeffs, spreadDer3Coeffs,
            pmeOrder, polyOrder, derPolyOrder, der2PolyOrder, der3PolyOrder);
    vector<complex<double> > bx0 = computeEspStencilSpectrum(thetaX.value, gridSizeX, stencilShift);
    vector<complex<double> > by0 = computeEspStencilSpectrum(thetaY.value, gridSizeY, stencilShift);
    vector<complex<double> > bz0 = computeEspStencilSpectrum(thetaZ.value, gridSizeZ, stencilShift);
    vector<complex<double> > bx1 = computeEspStencilSpectrum(thetaX.deriv1, gridSizeX, stencilShift);
    vector<complex<double> > by1 = computeEspStencilSpectrum(thetaY.deriv1, gridSizeY, stencilShift);
    vector<complex<double> > bz1 = computeEspStencilSpectrum(thetaZ.deriv1, gridSizeZ, stencilShift);
    const double lab[5] = {qxx, qxy, qxz, qyy, qyz};
    const double energyScale = 0.25*ONE_4PI_EPS0/(M_PI*volume);
    QuadrupoleSelfCorrectionResult result;
    for (int kx = 0; kx < gridSizeX; kx++) {
        const int mx = (kx < (gridSizeX+1)/2 ? kx : kx-gridSizeX);
        for (int ky = 0; ky < gridSizeY; ky++) {
            const int my = (ky < (gridSizeY+1)/2 ? ky : ky-gridSizeY);
            for (int kz = 0; kz < gridSizeZ; kz++) {
                if (kx == 0 && ky == 0 && kz == 0)
                    continue;
                const int mz = (kz < (gridSizeZ+1)/2 ? kz : kz-gridSizeZ);
                const double mhx = mx*recipBoxVectors[0].x;
                const double mhy = mx*recipBoxVectors[1].x + my*recipBoxVectors[1].y;
                const double mhz = mx*recipBoxVectors[2].x + my*recipBoxVectors[2].y + mz*recipBoxVectors[2].z;
                const double m2 = mhx*mhx + mhy*mhy + mhz*mhz;
                if (m2 == 0.0)
                    continue;
                const double arg = sqrt(m2)*argScale;
                if (arg > 1.0)
                    continue;
                const double splitVal = espEvaluateChebyshevHost(splitChebCoeffs, arg);
                const double invMod = invModuliX[kx]*invModuliY[ky]*invModuliZ[kz];
                if (invMod == 0.0)
                    continue;
                const double kcx = 2.0*M_PI*mhx;
                const double kcy = 2.0*M_PI*mhy;
                const double kcz = 2.0*M_PI*mhz;
                const complex<double> base = bx0[kx]*by0[ky]*bz0[kz];
                const complex<double> dBaseX = bx1[kx]*by0[ky]*bz0[kz];
                const complex<double> dBaseY = bx0[kx]*by1[ky]*bz0[kz];
                const complex<double> dBaseZ = bx0[kx]*by0[ky]*bz1[kz];
                const double factor[5] = {
                    -kcx*kcx + kcz*kcz,
                    -2.0*kcx*kcy,
                    -2.0*kcx*kcz,
                    -kcy*kcy + kcz*kcz,
                    -2.0*kcy*kcz
                };
                complex<double> source(0.0, 0.0), dSourceX(0.0, 0.0), dSourceY(0.0, 0.0), dSourceZ(0.0, 0.0);
                complex<double> dLab[5];
                for (int i = 0; i < 5; i++) {
                    dLab[i] = base*factor[i];
                    source += lab[i]*dLab[i];
                    dSourceX += lab[i]*(dBaseX*factor[i]);
                    dSourceY += lab[i]*(dBaseY*factor[i]);
                    dSourceZ += lab[i]*(dBaseZ*factor[i]);
                }
                const double scalarMesh = splitVal*invMod/m2;
                accumulateQuadrupoleSelfCorrectionResult(source, dSourceX, dSourceY, dSourceZ, dLab,
                        energyScale*scalarMesh, result);
            }
        }
    }
    buildQuadrupoleCphiFromLabDerivatives(result.dEdLab, result.cphi);
    return result;
}

void transformFractionalDiagPhiToCartesianHost(const double phiDiag[3], int gridSizeX, int gridSizeY, int gridSizeZ,
        const mm_double4 recipBoxVectors[3], double out[6]) {
    const double a[3][3] = {
        {gridSizeX*recipBoxVectors[0].x, gridSizeY*recipBoxVectors[0].y, gridSizeZ*recipBoxVectors[0].z},
        {gridSizeX*recipBoxVectors[1].x, gridSizeY*recipBoxVectors[1].y, gridSizeZ*recipBoxVectors[1].z},
        {gridSizeX*recipBoxVectors[2].x, gridSizeY*recipBoxVectors[2].y, gridSizeZ*recipBoxVectors[2].z}
    };
    const int index1[] = {0, 1, 2, 0, 0, 1};
    const int index2[] = {0, 1, 2, 1, 2, 2};
    double b[6][6];
    for (int i = 0; i < 6; i++) {
        for (int j = 0; j < 6; j++) {
            b[i][j] = a[index1[i]][index1[j]]*a[index2[i]][index2[j]];
            if (index1[j] != index2[j])
                b[i][j] += (i < 3 ? b[i][j] : a[index1[i]][index2[j]]*a[index2[i]][index1[j]]);
        }
    }
    const int diagIndex[] = {0, 1, 2};
    for (int i = 0; i < 6; i++) {
        out[i] = 0.0;
        for (int j = 0; j < 3; j++)
            out[i] += b[i][diagIndex[j]]*phiDiag[j];
    }
}

EspQuadrupoleDiagSelfMatrix computeEspQuadrupoleDiagSelfMatrix(double phaseX, double phaseY, double phaseZ,
        int gridSizeX, int gridSizeY, int gridSizeZ, int pmeOrder, int polyOrder, int derPolyOrder,
        int der2PolyOrder, int der3PolyOrder, int stencilShift,
        const vector<float>& spreadCoeffs, const vector<float>& invModuliX, const vector<float>& invModuliY,
        const vector<float>& invModuliZ, const vector<float>& spreadDerCoeffs, const vector<float>& spreadDer2Coeffs,
        const vector<float>& spreadDer3Coeffs, const vector<float>& splitChebCoeffs, double argScale,
        const mm_double4 recipBoxVectors[3], double volume) {
    HostSplinePoint thetaX, thetaY, thetaZ;
    computeEspPointHost(thetaX, phaseX, spreadCoeffs, spreadDerCoeffs, spreadDer2Coeffs, spreadDer3Coeffs,
            pmeOrder, polyOrder, derPolyOrder, der2PolyOrder, der3PolyOrder);
    computeEspPointHost(thetaY, phaseY, spreadCoeffs, spreadDerCoeffs, spreadDer2Coeffs, spreadDer3Coeffs,
            pmeOrder, polyOrder, derPolyOrder, der2PolyOrder, der3PolyOrder);
    computeEspPointHost(thetaZ, phaseZ, spreadCoeffs, spreadDerCoeffs, spreadDer2Coeffs, spreadDer3Coeffs,
            pmeOrder, polyOrder, derPolyOrder, der2PolyOrder, der3PolyOrder);
    vector<complex<double> > bx0 = computeEspStencilSpectrum(thetaX.value, gridSizeX, stencilShift);
    vector<complex<double> > by0 = computeEspStencilSpectrum(thetaY.value, gridSizeY, stencilShift);
    vector<complex<double> > bz0 = computeEspStencilSpectrum(thetaZ.value, gridSizeZ, stencilShift);
    vector<complex<double> > bx2 = computeEspStencilSpectrum(thetaX.deriv2, gridSizeX, stencilShift);
    vector<complex<double> > by2 = computeEspStencilSpectrum(thetaY.deriv2, gridSizeY, stencilShift);
    vector<complex<double> > bz2 = computeEspStencilSpectrum(thetaZ.deriv2, gridSizeZ, stencilShift);
    EspQuadrupoleDiagSelfMatrix matrix;
    const double scaleFactor = 0.5/(M_PI*volume);
    for (int kx = 0; kx < gridSizeX; kx++) {
        const int mx = (kx < (gridSizeX+1)/2 ? kx : kx-gridSizeX);
        for (int ky = 0; ky < gridSizeY; ky++) {
            const int my = (ky < (gridSizeY+1)/2 ? ky : ky-gridSizeY);
            for (int kz = 0; kz < gridSizeZ; kz++) {
                if (kx == 0 && ky == 0 && kz == 0)
                    continue;
                const int mz = (kz < (gridSizeZ+1)/2 ? kz : kz-gridSizeZ);
                const double mhx = mx*recipBoxVectors[0].x;
                const double mhy = mx*recipBoxVectors[1].x + my*recipBoxVectors[1].y;
                const double mhz = mx*recipBoxVectors[2].x + my*recipBoxVectors[2].y + mz*recipBoxVectors[2].z;
                const double m2 = mhx*mhx + mhy*mhy + mhz*mhz;
                if (m2 == 0)
                    continue;
                const double arg = sqrt(m2)*argScale;
                if (arg > 1.0)
                    continue;
                const double splitVal = espEvaluateChebyshevHost(splitChebCoeffs, arg);
                const double invMod = invModuliX[kx]*invModuliY[ky]*invModuliZ[kz];
                if (invMod == 0.0)
                    continue;
                const complex<double> d[3] = {
                    bx2[kx]*by0[ky]*bz0[kz],
                    bx0[kx]*by2[ky]*bz0[kz],
                    bx0[kx]*by0[ky]*bz2[kz]
                };
                if (abs(d[0]) == 0.0 && abs(d[1]) == 0.0 && abs(d[2]) == 0.0)
                    continue;
                const double scalar = scaleFactor*splitVal*invMod/m2;
                for (int target = 0; target < 3; target++)
                    for (int source = 0; source < 3; source++)
                        matrix.value[target][source] += scalar*real(d[target]*conj(d[source]));
            }
        }
    }
    return matrix;
}

EspQuadrupoleDiagSelfMatrix computePmeQuadrupoleDiagSelfMatrix(double phaseX, double phaseY, double phaseZ,
        int gridSizeX, int gridSizeY, int gridSizeZ, int pmeOrder, int stencilShift,
        const vector<double>& bsplineModuliX, const vector<double>& bsplineModuliY, const vector<double>& bsplineModuliZ,
        double alpha, const mm_double4 recipBoxVectors[3], double volume) {
    HostSplinePoint thetaX, thetaY, thetaZ;
    computeBsplinePointHost(thetaX, phaseX, pmeOrder);
    computeBsplinePointHost(thetaY, phaseY, pmeOrder);
    computeBsplinePointHost(thetaZ, phaseZ, pmeOrder);
    vector<complex<double> > bx0 = computeEspStencilSpectrum(thetaX.value, gridSizeX, stencilShift);
    vector<complex<double> > by0 = computeEspStencilSpectrum(thetaY.value, gridSizeY, stencilShift);
    vector<complex<double> > bz0 = computeEspStencilSpectrum(thetaZ.value, gridSizeZ, stencilShift);
    vector<complex<double> > bx2 = computeEspStencilSpectrum(thetaX.deriv2, gridSizeX, stencilShift);
    vector<complex<double> > by2 = computeEspStencilSpectrum(thetaY.deriv2, gridSizeY, stencilShift);
    vector<complex<double> > bz2 = computeEspStencilSpectrum(thetaZ.deriv2, gridSizeZ, stencilShift);
    EspQuadrupoleDiagSelfMatrix matrix;
    const double scaleFactor = 1.0/(M_PI*volume);
    const double expFactor = M_PI*M_PI/(alpha*alpha);
    for (int kx = 0; kx < gridSizeX; kx++) {
        const int mx = (kx < (gridSizeX+1)/2 ? kx : kx-gridSizeX);
        for (int ky = 0; ky < gridSizeY; ky++) {
            const int my = (ky < (gridSizeY+1)/2 ? ky : ky-gridSizeY);
            for (int kz = 0; kz < gridSizeZ; kz++) {
                if (kx == 0 && ky == 0 && kz == 0)
                    continue;
                const int mz = (kz < (gridSizeZ+1)/2 ? kz : kz-gridSizeZ);
                const double mhx = mx*recipBoxVectors[0].x;
                const double mhy = mx*recipBoxVectors[1].x + my*recipBoxVectors[1].y;
                const double mhz = mx*recipBoxVectors[2].x + my*recipBoxVectors[2].y + mz*recipBoxVectors[2].z;
                const double m2 = mhx*mhx + mhy*mhy + mhz*mhz;
                if (m2 == 0.0)
                    continue;
                const double denom = m2*bsplineModuliX[kx]*bsplineModuliY[ky]*bsplineModuliZ[kz];
                if (denom == 0.0)
                    continue;
                const complex<double> d[3] = {
                    bx2[kx]*by0[ky]*bz0[kz],
                    bx0[kx]*by2[ky]*bz0[kz],
                    bx0[kx]*by0[ky]*bz2[kz]
                };
                if (abs(d[0]) == 0.0 && abs(d[1]) == 0.0 && abs(d[2]) == 0.0)
                    continue;
                const double scalar = scaleFactor*exp(-expFactor*m2)/denom;
                for (int target = 0; target < 3; target++)
                    for (int source = 0; source < 3; source++)
                        matrix.value[target][source] += scalar*real(d[target]*conj(d[source]));
            }
        }
    }
    return matrix;
}

CartesianQuadrupoleSelfResult computeEspCartesianQuadrupoleSelfResultHost(double phaseX, double phaseY, double phaseZ,
        int gridSizeX, int gridSizeY, int gridSizeZ, int pmeOrder, int polyOrder, int derPolyOrder,
        int der2PolyOrder, int der3PolyOrder, int stencilShift, const vector<float>& spreadCoeffs,
        const vector<float>& invModuliX, const vector<float>& invModuliY, const vector<float>& invModuliZ,
        const vector<float>& spreadDerCoeffs, const vector<float>& spreadDer2Coeffs, const vector<float>& spreadDer3Coeffs,
        const vector<float>& splitChebCoeffs, double argScale, const mm_double4 recipBoxVectors[3], double volume,
        double qxx, double qyy, double qxy, double qxz, double qyz) {
    HostSplinePoint thetaX, thetaY, thetaZ;
    computeEspPointHost(thetaX, phaseX, spreadCoeffs, spreadDerCoeffs, spreadDer2Coeffs, spreadDer3Coeffs,
            pmeOrder, polyOrder, derPolyOrder, der2PolyOrder, der3PolyOrder);
    computeEspPointHost(thetaY, phaseY, spreadCoeffs, spreadDerCoeffs, spreadDer2Coeffs, spreadDer3Coeffs,
            pmeOrder, polyOrder, derPolyOrder, der2PolyOrder, der3PolyOrder);
    computeEspPointHost(thetaZ, phaseZ, spreadCoeffs, spreadDerCoeffs, spreadDer2Coeffs, spreadDer3Coeffs,
            pmeOrder, polyOrder, derPolyOrder, der2PolyOrder, der3PolyOrder);
    vector<complex<double> > bx0 = computeEspStencilSpectrum(thetaX.value, gridSizeX, stencilShift);
    vector<complex<double> > by0 = computeEspStencilSpectrum(thetaY.value, gridSizeY, stencilShift);
    vector<complex<double> > bz0 = computeEspStencilSpectrum(thetaZ.value, gridSizeZ, stencilShift);
    vector<complex<double> > bx1 = computeEspStencilSpectrum(thetaX.deriv1, gridSizeX, stencilShift);
    vector<complex<double> > by1 = computeEspStencilSpectrum(thetaY.deriv1, gridSizeY, stencilShift);
    vector<complex<double> > bz1 = computeEspStencilSpectrum(thetaZ.deriv1, gridSizeZ, stencilShift);
    vector<complex<double> > bx2 = computeEspStencilSpectrum(thetaX.deriv2, gridSizeX, stencilShift);
    vector<complex<double> > by2 = computeEspStencilSpectrum(thetaY.deriv2, gridSizeY, stencilShift);
    vector<complex<double> > bz2 = computeEspStencilSpectrum(thetaZ.deriv2, gridSizeZ, stencilShift);
    vector<complex<double> > bx3 = computeEspStencilSpectrum(thetaX.deriv3, gridSizeX, stencilShift);
    vector<complex<double> > by3 = computeEspStencilSpectrum(thetaY.deriv3, gridSizeY, stencilShift);
    vector<complex<double> > bz3 = computeEspStencilSpectrum(thetaZ.deriv3, gridSizeZ, stencilShift);
    CartesianQuadrupoleSelfResult result;
    const double qzz = -(qxx+qyy);
    const double q[6] = {qxx, qyy, qzz, 2.0*qxy, 2.0*qxz, 2.0*qyz};
    const double energyScale = 0.25*ONE_4PI_EPS0/(M_PI*volume);
    const double cphiScaleBase = 0.5/(M_PI*volume);
    for (int kx = 0; kx < gridSizeX; kx++) {
        const int mx = (kx < (gridSizeX+1)/2 ? kx : kx-gridSizeX);
        for (int ky = 0; ky < gridSizeY; ky++) {
            const int my = (ky < (gridSizeY+1)/2 ? ky : ky-gridSizeY);
            for (int kz = 0; kz < gridSizeZ; kz++) {
                if (kx == 0 && ky == 0 && kz == 0)
                    continue;
                const int mz = (kz < (gridSizeZ+1)/2 ? kz : kz-gridSizeZ);
                const double mhx = mx*recipBoxVectors[0].x;
                const double mhy = mx*recipBoxVectors[1].x + my*recipBoxVectors[1].y;
                const double mhz = mx*recipBoxVectors[2].x + my*recipBoxVectors[2].y + mz*recipBoxVectors[2].z;
                const double m2 = mhx*mhx + mhy*mhy + mhz*mhz;
                if (m2 == 0.0)
                    continue;
                const double arg = sqrt(m2)*argScale;
                if (arg > 1.0)
                    continue;
                const double splitVal = espEvaluateChebyshevHost(splitChebCoeffs, arg);
                const double invMod = invModuliX[kx]*invModuliY[ky]*invModuliZ[kz];
                if (invMod == 0.0)
                    continue;
                const complex<double> d[6] = {
                    bx2[kx]*by0[ky]*bz0[kz],
                    bx0[kx]*by2[ky]*bz0[kz],
                    bx0[kx]*by0[ky]*bz2[kz],
                    bx1[kx]*by1[ky]*bz0[kz],
                    bx1[kx]*by0[ky]*bz1[kz],
                    bx0[kx]*by1[ky]*bz1[kz]
                };
                const complex<double> dpx[6] = {
                    bx3[kx]*by0[ky]*bz0[kz],
                    bx1[kx]*by2[ky]*bz0[kz],
                    bx1[kx]*by0[ky]*bz2[kz],
                    bx2[kx]*by1[ky]*bz0[kz],
                    bx2[kx]*by0[ky]*bz1[kz],
                    bx1[kx]*by1[ky]*bz1[kz]
                };
                const complex<double> dpy[6] = {
                    bx2[kx]*by1[ky]*bz0[kz],
                    bx0[kx]*by3[ky]*bz0[kz],
                    bx0[kx]*by1[ky]*bz2[kz],
                    bx1[kx]*by2[ky]*bz0[kz],
                    bx1[kx]*by1[ky]*bz1[kz],
                    bx0[kx]*by2[ky]*bz1[kz]
                };
                const complex<double> dpz[6] = {
                    bx2[kx]*by0[ky]*bz1[kz],
                    bx0[kx]*by2[ky]*bz1[kz],
                    bx0[kx]*by0[ky]*bz3[kz],
                    bx1[kx]*by1[ky]*bz1[kz],
                    bx1[kx]*by0[ky]*bz2[kz],
                    bx0[kx]*by1[ky]*bz2[kz]
                };
                const double scalarMesh = splitVal*invMod/m2;
                accumulateCartesianQuadrupoleSelfResult(d, dpx, dpy, dpz, q, energyScale*scalarMesh, cphiScaleBase*scalarMesh, result);
            }
        }
    }
    return result;
}

CartesianQuadrupoleSelfResult computePmeCartesianQuadrupoleSelfResultHost(double phaseX, double phaseY, double phaseZ,
        int gridSizeX, int gridSizeY, int gridSizeZ, int pmeOrder, int stencilShift,
        const vector<double>& bsplineModuliX, const vector<double>& bsplineModuliY, const vector<double>& bsplineModuliZ,
        double alpha, const mm_double4 recipBoxVectors[3], double volume,
        double qxx, double qyy, double qxy, double qxz, double qyz) {
    HostSplinePoint thetaX, thetaY, thetaZ;
    computeBsplinePointHost(thetaX, phaseX, pmeOrder);
    computeBsplinePointHost(thetaY, phaseY, pmeOrder);
    computeBsplinePointHost(thetaZ, phaseZ, pmeOrder);
    vector<complex<double> > bx0 = computeEspStencilSpectrum(thetaX.value, gridSizeX, stencilShift);
    vector<complex<double> > by0 = computeEspStencilSpectrum(thetaY.value, gridSizeY, stencilShift);
    vector<complex<double> > bz0 = computeEspStencilSpectrum(thetaZ.value, gridSizeZ, stencilShift);
    vector<complex<double> > bx1 = computeEspStencilSpectrum(thetaX.deriv1, gridSizeX, stencilShift);
    vector<complex<double> > by1 = computeEspStencilSpectrum(thetaY.deriv1, gridSizeY, stencilShift);
    vector<complex<double> > bz1 = computeEspStencilSpectrum(thetaZ.deriv1, gridSizeZ, stencilShift);
    vector<complex<double> > bx2 = computeEspStencilSpectrum(thetaX.deriv2, gridSizeX, stencilShift);
    vector<complex<double> > by2 = computeEspStencilSpectrum(thetaY.deriv2, gridSizeY, stencilShift);
    vector<complex<double> > bz2 = computeEspStencilSpectrum(thetaZ.deriv2, gridSizeZ, stencilShift);
    vector<complex<double> > bx3 = computeEspStencilSpectrum(thetaX.deriv3, gridSizeX, stencilShift);
    vector<complex<double> > by3 = computeEspStencilSpectrum(thetaY.deriv3, gridSizeY, stencilShift);
    vector<complex<double> > bz3 = computeEspStencilSpectrum(thetaZ.deriv3, gridSizeZ, stencilShift);
    CartesianQuadrupoleSelfResult result;
    const double qzz = -(qxx+qyy);
    const double q[6] = {qxx, qyy, qzz, 2.0*qxy, 2.0*qxz, 2.0*qyz};
    const double expFactor = M_PI*M_PI/(alpha*alpha);
    const double energyScale = 0.5*ONE_4PI_EPS0/(M_PI*volume);
    const double cphiScaleBase = 1.0/(M_PI*volume);
    for (int kx = 0; kx < gridSizeX; kx++) {
        const int mx = (kx < (gridSizeX+1)/2 ? kx : kx-gridSizeX);
        for (int ky = 0; ky < gridSizeY; ky++) {
            const int my = (ky < (gridSizeY+1)/2 ? ky : ky-gridSizeY);
            for (int kz = 0; kz < gridSizeZ; kz++) {
                if (kx == 0 && ky == 0 && kz == 0)
                    continue;
                const int mz = (kz < (gridSizeZ+1)/2 ? kz : kz-gridSizeZ);
                const double mhx = mx*recipBoxVectors[0].x;
                const double mhy = mx*recipBoxVectors[1].x + my*recipBoxVectors[1].y;
                const double mhz = mx*recipBoxVectors[2].x + my*recipBoxVectors[2].y + mz*recipBoxVectors[2].z;
                const double m2 = mhx*mhx + mhy*mhy + mhz*mhz;
                if (m2 == 0.0)
                    continue;
                const double denom = m2*bsplineModuliX[kx]*bsplineModuliY[ky]*bsplineModuliZ[kz];
                if (denom == 0.0)
                    continue;
                const complex<double> d[6] = {
                    bx2[kx]*by0[ky]*bz0[kz],
                    bx0[kx]*by2[ky]*bz0[kz],
                    bx0[kx]*by0[ky]*bz2[kz],
                    bx1[kx]*by1[ky]*bz0[kz],
                    bx1[kx]*by0[ky]*bz1[kz],
                    bx0[kx]*by1[ky]*bz1[kz]
                };
                const complex<double> dpx[6] = {
                    bx3[kx]*by0[ky]*bz0[kz],
                    bx1[kx]*by2[ky]*bz0[kz],
                    bx1[kx]*by0[ky]*bz2[kz],
                    bx2[kx]*by1[ky]*bz0[kz],
                    bx2[kx]*by0[ky]*bz1[kz],
                    bx1[kx]*by1[ky]*bz1[kz]
                };
                const complex<double> dpy[6] = {
                    bx2[kx]*by1[ky]*bz0[kz],
                    bx0[kx]*by3[ky]*bz0[kz],
                    bx0[kx]*by1[ky]*bz2[kz],
                    bx1[kx]*by2[ky]*bz0[kz],
                    bx1[kx]*by1[ky]*bz1[kz],
                    bx0[kx]*by2[ky]*bz1[kz]
                };
                const complex<double> dpz[6] = {
                    bx2[kx]*by0[ky]*bz1[kz],
                    bx0[kx]*by2[ky]*bz1[kz],
                    bx0[kx]*by0[ky]*bz3[kz],
                    bx1[kx]*by1[ky]*bz1[kz],
                    bx1[kx]*by0[ky]*bz2[kz],
                    bx0[kx]*by1[ky]*bz2[kz]
                };
                const double scalarMesh = exp(-expFactor*m2)/denom;
                accumulateCartesianQuadrupoleSelfResult(d, dpx, dpy, dpz, q, energyScale*scalarMesh, cphiScaleBase*scalarMesh, result);
            }
        }
    }
    return result;
}

void convertPhaseGradientToCartesianHost(const double dEdPhase[3], int gridSizeX, int gridSizeY, int gridSizeZ,
        const mm_double4 recipBoxVectors[3], double out[3]) {
    out[0] = dEdPhase[0]*(gridSizeX*recipBoxVectors[0].x);
    out[1] = dEdPhase[0]*(gridSizeX*recipBoxVectors[1].x) + dEdPhase[1]*(gridSizeY*recipBoxVectors[1].y);
    out[2] = dEdPhase[0]*(gridSizeX*recipBoxVectors[2].x) + dEdPhase[1]*(gridSizeY*recipBoxVectors[2].y) + dEdPhase[2]*(gridSizeZ*recipBoxVectors[2].z);
}

void computeQuadrupoleTorqueFromCphiHost(double qxx, double qyy, double qxy, double qxz, double qyz, const double cphi[6], double out[3]) {
    const double qzz = -(qxx+qyy);
    const double qxy2 = 2.0*qxy;
    const double qxz2 = 2.0*qxz;
    const double qyz2 = 2.0*qyz;
    out[0] = ONE_4PI_EPS0*(2.0*(qzz-qyy)*cphi[5] + qxz2*cphi[3] + qyz2*cphi[1] - qxy2*cphi[4] - qyz2*cphi[2]);
    out[1] = ONE_4PI_EPS0*(2.0*(qxx-qzz)*cphi[4] + qxy2*cphi[5] + qxz2*cphi[2] - qxz2*cphi[0] - qyz2*cphi[3]);
    out[2] = ONE_4PI_EPS0*(2.0*(qyy-qxx)*cphi[3] + qxy2*cphi[0] + qyz2*cphi[4] - qxy2*cphi[1] - qxz2*cphi[5]);
}

EspQuadrupoleDiagSelfMatrix averageEspQuadrupoleDiagSelfMatrix(int samples, int gridSizeX, int gridSizeY, int gridSizeZ,
        int pmeOrder, int polyOrder, int derPolyOrder, int der2PolyOrder, int der3PolyOrder, int stencilShift,
        const vector<float>& spreadCoeffs, const vector<float>& spreadDerCoeffs, const vector<float>& spreadDer2Coeffs,
        const vector<float>& spreadDer3Coeffs, const vector<float>& invModuliX, const vector<float>& invModuliY,
        const vector<float>& invModuliZ, const vector<float>& splitChebCoeffs, double argScale,
        const mm_double4 recipBoxVectors[3], double volume) {
    EspQuadrupoleDiagSelfMatrix average;
    const double invCount = 1.0/(samples*samples*samples);
    for (int ix = 0; ix < samples; ix++) {
        const double phaseX = (ix+0.5)/(double) samples;
        for (int iy = 0; iy < samples; iy++) {
                const double phaseY = (iy+0.5)/(double) samples;
            for (int iz = 0; iz < samples; iz++) {
                const double phaseZ = (iz+0.5)/(double) samples;
                EspQuadrupoleDiagSelfMatrix m = computeEspQuadrupoleDiagSelfMatrix(phaseX, phaseY, phaseZ,
                        gridSizeX, gridSizeY, gridSizeZ, pmeOrder, polyOrder, derPolyOrder, der2PolyOrder, der3PolyOrder,
                        stencilShift, spreadCoeffs, invModuliX, invModuliY, invModuliZ, spreadDerCoeffs,
                        spreadDer2Coeffs, spreadDer3Coeffs, splitChebCoeffs, argScale, recipBoxVectors, volume);
                for (int target = 0; target < 3; target++)
                    for (int source = 0; source < 3; source++)
                        average.value[target][source] += invCount*m.value[target][source];
            }
        }
    }
    return average;
}

double espDerivativeStep(double x) {
    const double margin = std::min(x, 1.0-x);
    return std::max(1.0e-7, std::min(1.0e-5, 0.25*margin));
}

double espFivePointDerivativeStep(double x) {
    const double margin = std::min(x, 1.0-x);
    return std::max(1.0e-7, std::min(1.0e-5, 0.125*margin));
}

struct EspDirectScales {
    double f0, f1, f2, f3, f4, f5;
};

EspDirectScales computeEspDirectScalesUpTo5(const pswf::Prolate0Fun& pfun, double c0, double x) {
    const double intPsi = pfun.int_eval(x)/c0;
    const double psi = pfun.eval_val(x);
    const double dpsi = pfun.eval_derivative(x);
    const double ddpsi = pfun.eval_second_derivative(x);
    const double d3psi = pfun.eval_third_derivative(x);
    const double d4psi = pfun.eval_fourth_derivative(x);

    // f0(x)=1-\int_0^x psi(t)dt/C0.  Each subsequent fn is defined by
    // fn+1=(2n+1)fn-x fn', which gives the derivative recurrence
    // fn+1^(m)=(2n+1-m)fn^(m)-x fn^(m+1).
    double derivs[6] = {
        1.0-intPsi,
        -psi/c0,
        -dpsi/c0,
        -ddpsi/c0,
        -d3psi/c0,
        -d4psi/c0
    };
    double values[6];
    values[0] = derivs[0];
    for (int n = 0; n < 5; n++) {
        const double coeff = 2.0*n+1.0;
        double next[6] = {0.0, 0.0, 0.0, 0.0, 0.0, 0.0};
        for (int m = 0; m <= 4-n; m++)
            next[m] = (coeff-m)*derivs[m] - x*derivs[m+1];
        for (int m = 0; m < 6; m++)
            derivs[m] = next[m];
        values[n+1] = derivs[0];
    }

    EspDirectScales scales;
    scales.f0 = values[0];
    scales.f1 = values[1];
    scales.f2 = values[2];
    scales.f3 = values[3];
    scales.f4 = values[4];
    scales.f5 = values[5];
    return scales;
}

// Inverse window moduli of one mesh axis.  pswf::compute_pswf_inv_moduli_with_options() starts its loop over negative
// wavenumbers at -(n+1)/2.  On an odd mesh that overwrites entry (n-1)/2, the modulus of wavenumber +(n-1)/2, with
// the modulus of the wavenumber (n+1)/2 beyond the Nyquist limit, which is up to 24 times too large.  The modulus is
// even in the wavenumber and entry (n+1)/2 holds wavenumber -(n-1)/2, so the entry is restored from it.  (The header
// is one of the math headers that the release manifest pins, so the repair is made here.)
static vector<float> computeEspInverseModuli(int n, int order, const pswf::Prolate0Data& pdata, double c, double lambda,
        int derivativeOrder, bool useAliasedSum) {
    vector<float> moduli = pswf::compute_pswf_inv_moduli_with_options(n, order, pdata, c, lambda, derivativeOrder, useAliasedSum);
    if (n%2 == 1 && n > 1)
        moduli[(n-1)/2] = moduli[(n+1)/2];
    return moduli;
}

void buildEspAmoebaDirectTables(const pswf::EspCoefficients& espCoeffs, double cutoff, int numTablePoints,
        vector<float>& bn0EnergyTable, vector<float>& bn1ScaleTable, vector<float>& bn2ScaleTable, vector<float>& bn3ScaleTable,
        vector<float>* bn4ScaleTable, vector<float>* bn5ScaleTable) {
    pswf::Prolate0Fun pfun(espCoeffs.c_s);
    const double c0 = espCoeffs.c0;
    const double dx = cutoff/numTablePoints;
    bn0EnergyTable.resize(numTablePoints+4);
    bn1ScaleTable.resize(numTablePoints+4);
    bn2ScaleTable.resize(numTablePoints+4);
    bn3ScaleTable.resize(numTablePoints+4);
    if (bn4ScaleTable != nullptr)
        bn4ScaleTable->resize(numTablePoints+4);
    if (bn5ScaleTable != nullptr)
        bn5ScaleTable->resize(numTablePoints+4);
    for (int i = 0; i < numTablePoints+4; i++) {
        const double r = i*dx;
        const double x = r/cutoff;
        if (x >= 1.0 || r >= cutoff) {
            bn0EnergyTable[i] = 0.0f;
            bn1ScaleTable[i] = 0.0f;
            bn2ScaleTable[i] = 0.0f;
            bn3ScaleTable[i] = 0.0f;
            if (bn4ScaleTable != nullptr)
                (*bn4ScaleTable)[i] = 0.0f;
            if (bn5ScaleTable != nullptr)
                (*bn5ScaleTable)[i] = 0.0f;
            continue;
        }
        const EspDirectScales scales = computeEspDirectScalesUpTo5(pfun, c0, x);
        bn0EnergyTable[i] = (float) scales.f0;
        bn1ScaleTable[i] = (float) scales.f1;
        bn2ScaleTable[i] = (float) scales.f2;
        bn3ScaleTable[i] = (float) scales.f3;
        if (bn4ScaleTable != nullptr)
            (*bn4ScaleTable)[i] = (float) scales.f4;
        if (bn5ScaleTable != nullptr)
            (*bn5ScaleTable)[i] = (float) scales.f5;
    }
    bn0EnergyTable[0] = 1.0f;
    bn1ScaleTable[0] = 1.0f;
    bn2ScaleTable[0] = 3.0f;
    bn3ScaleTable[0] = 15.0f;
    if (bn4ScaleTable != nullptr)
        (*bn4ScaleTable)[0] = 105.0f;
    if (bn5ScaleTable != nullptr)
        (*bn5ScaleTable)[0] = 945.0f;
}

void buildEspAmoebaDirectCorrectionTables(const pswf::EspCoefficients& espCoeffs, double cutoff, int numTablePoints,
        vector<float>& bn0CorrTable, vector<float>& bn1CorrTable, vector<float>& bn2CorrTable, vector<float>& bn3CorrTable,
        vector<float>* bn4CorrTable, vector<float>* bn5CorrTable) {
    pswf::Prolate0Fun pfun(espCoeffs.c_s);
    const double c0 = espCoeffs.c0;
    const double dx = cutoff/numTablePoints;
    bn0CorrTable.resize(numTablePoints+4);
    bn1CorrTable.resize(numTablePoints+4);
    bn2CorrTable.resize(numTablePoints+4);
    bn3CorrTable.resize(numTablePoints+4);
    if (bn4CorrTable != nullptr)
        bn4CorrTable->resize(numTablePoints+4);
    if (bn5CorrTable != nullptr)
        bn5CorrTable->resize(numTablePoints+4);
    for (int i = 0; i < numTablePoints+4; i++) {
        const double r = i*dx;
        const double x = r/cutoff;
        if (x >= 1.0 || r >= cutoff) {
            bn0CorrTable[i] = -1.0f;
            bn1CorrTable[i] = -1.0f;
            bn2CorrTable[i] = -3.0f;
            bn3CorrTable[i] = -15.0f;
            if (bn4CorrTable != nullptr)
                (*bn4CorrTable)[i] = -105.0f;
            if (bn5CorrTable != nullptr)
                (*bn5CorrTable)[i] = -945.0f;
            continue;
        }
        const EspDirectScales scales = computeEspDirectScalesUpTo5(pfun, c0, x);
        bn0CorrTable[i] = (float) (scales.f0-1.0);
        bn1CorrTable[i] = (float) (scales.f1-1.0);
        bn2CorrTable[i] = (float) (scales.f2-3.0);
        bn3CorrTable[i] = (float) (scales.f3-15.0);
        if (bn4CorrTable != nullptr)
            (*bn4CorrTable)[i] = (float) (scales.f4-105.0);
        if (bn5CorrTable != nullptr)
            (*bn5CorrTable)[i] = (float) (scales.f5-945.0);
    }
    bn0CorrTable[0] = 0.0f;
    bn1CorrTable[0] = 0.0f;
    bn2CorrTable[0] = 0.0f;
    bn3CorrTable[0] = 0.0f;
    if (bn4CorrTable != nullptr)
        (*bn4CorrTable)[0] = 0.0f;
    if (bn5CorrTable != nullptr)
        (*bn5CorrTable)[0] = 0.0f;
}

template <class T>
void printVectorSlice(const std::string& label, const std::vector<T>& values, int count) {
    std::cerr << label;
    for (int i = 0; i < count && i < (int) values.size(); i++)
        std::cerr << (i == 0 ? "" : " ") << std::setprecision(10) << std::fixed << (double) values[i];
    std::cerr << std::endl;
}

template <class T>
double computeComplexGridL2(const std::vector<T>& values) {
    double sum = 0.0;
    for (int i = 0; i+1 < (int) values.size(); i += 2)
        sum += (double) values[i]*(double) values[i] + (double) values[i+1]*(double) values[i+1];
    return std::sqrt(sum);
}

template <class T>
double computeVectorL2(const std::vector<T>& values) {
    double sum = 0.0;
    for (int i = 0; i < (int) values.size(); i++)
        sum += (double) values[i]*(double) values[i];
    return std::sqrt(sum);
}

}

static void setPeriodicBoxArgs(ComputeContext& cc, ComputeKernel kernel, int index) {
    Vec3 a, b, c;
    cc.getPeriodicBoxVectors(a, b, c);
    if (cc.getUseDoublePrecision()) {
        kernel->setArg(index++, mm_double4(a[0], b[1], c[2], 0.0));
        kernel->setArg(index++, mm_double4(1.0/a[0], 1.0/b[1], 1.0/c[2], 0.0));
        kernel->setArg(index++, mm_double4(a[0], a[1], a[2], 0.0));
        kernel->setArg(index++, mm_double4(b[0], b[1], b[2], 0.0));
        kernel->setArg(index, mm_double4(c[0], c[1], c[2], 0.0));
    }
    else {
        kernel->setArg(index++, mm_float4((float) a[0], (float) b[1], (float) c[2], 0.0f));
        kernel->setArg(index++, mm_float4(1.0f/(float) a[0], 1.0f/(float) b[1], 1.0f/(float) c[2], 0.0f));
        kernel->setArg(index++, mm_float4((float) a[0], (float) a[1], (float) a[2], 0.0f));
        kernel->setArg(index++, mm_float4((float) b[0], (float) b[1], (float) b[2], 0.0f));
        kernel->setArg(index, mm_float4((float) c[0], (float) c[1], (float) c[2], 0.0f));
    }
}

/* -------------------------------------------------------------------------- *
 *                           AmoebaTorsionTorsion                             *
 * -------------------------------------------------------------------------- */

class CommonCalcAmoebaTorsionTorsionForceKernel::ForceInfo : public ComputeForceInfo {
public:
    ForceInfo(const AmoebaTorsionTorsionForce& force) : force(force) {
    }
    int getNumParticleGroups() {
        return force.getNumTorsionTorsions();
    }
    void getParticlesInGroup(int index, std::vector<int>& particles) {
        int particle1, particle2, particle3, particle4, particle5, chiralCheckAtomIndex, gridIndex;
        force.getTorsionTorsionParameters(index, particle1, particle2, particle3, particle4, particle5, chiralCheckAtomIndex, gridIndex);
        particles.resize(5);
        particles[0] = particle1;
        particles[1] = particle2;
        particles[2] = particle3;
        particles[3] = particle4;
        particles[4] = particle5;
    }
    bool areGroupsIdentical(int group1, int group2) {
        int particle1, particle2, particle3, particle4, particle5;
        int chiral1, chiral2, grid1, grid2;
        force.getTorsionTorsionParameters(group1, particle1, particle2, particle3, particle4, particle5, chiral1, grid1);
        force.getTorsionTorsionParameters(group2, particle1, particle2, particle3, particle4, particle5, chiral2, grid2);
        return (grid1 == grid2);
    }
private:
    const AmoebaTorsionTorsionForce& force;
};

CommonCalcAmoebaTorsionTorsionForceKernel::CommonCalcAmoebaTorsionTorsionForceKernel(const std::string& name, const Platform& platform, ComputeContext& cc, const System& system) :
                CalcAmoebaTorsionTorsionForceKernel(name, platform), cc(cc), system(system) {
}

void CommonCalcAmoebaTorsionTorsionForceKernel::initialize(const System& system, const AmoebaTorsionTorsionForce& force) {
    ContextSelector selector(cc);
    int numContexts = cc.getNumContexts();
    int startIndex = cc.getContextIndex()*force.getNumTorsionTorsions()/numContexts;
    int endIndex = (cc.getContextIndex()+1)*force.getNumTorsionTorsions()/numContexts;
    numTorsionTorsions = endIndex-startIndex;
    if (numTorsionTorsions == 0)
        return;

    // Record torsion parameters.

    vector<vector<int> > atoms(numTorsionTorsions, vector<int>(5));
    vector<mm_int2> torsionParamsVec(numTorsionTorsions);
    torsionParams.initialize<mm_int2>(cc, numTorsionTorsions, "torsionTorsionParams");
    for (int i = 0; i < numTorsionTorsions; i++)
        force.getTorsionTorsionParameters(startIndex+i, atoms[i][0], atoms[i][1], atoms[i][2], atoms[i][3], atoms[i][4], torsionParamsVec[i].x, torsionParamsVec[i].y);
    torsionParams.upload(torsionParamsVec);

    // Record the grids.

    vector<mm_float4> gridValuesVec;
    vector<mm_float4> gridParamsVec;
    for (int i = 0; i < force.getNumTorsionTorsionGrids(); i++) {
        const TorsionTorsionGrid& initialGrid = force.getTorsionTorsionGrid(i);

        // check if grid needs to be reordered: x-angle should be 'slow' index

        bool reordered = false;
        TorsionTorsionGrid reorderedGrid;
        if (initialGrid[0][0][0] != initialGrid[0][1][0]) {
            AmoebaTorsionTorsionForceImpl::reorderGrid(initialGrid, reorderedGrid);
            reordered = true;
        }
        const TorsionTorsionGrid& grid = (reordered ? reorderedGrid : initialGrid);
        float range = grid[0][grid[0].size()-1][1] - grid[0][0][1];
        gridParamsVec.push_back(mm_float4(gridValuesVec.size(), grid[0][0][0], range/(grid.size()-1), grid.size()));
        for (int j = 0; j < grid.size(); j++)
            for (int k = 0; k < grid[j].size(); k++)
                gridValuesVec.push_back(mm_float4((float) grid[j][k][2], (float) grid[j][k][3], (float) grid[j][k][4], (float) grid[j][k][5]));
    }
    gridValues.initialize<mm_float4>(cc, gridValuesVec.size(), "torsionTorsionGridValues");
    gridParams.initialize<mm_float4>(cc, gridParamsVec.size(), "torsionTorsionGridParams");
    gridValues.upload(gridValuesVec);
    gridParams.upload(gridParamsVec);
    map<string, string> replacements;
    replacements["APPLY_PERIODIC"] = (force.usesPeriodicBoundaryConditions() ? "1" : "0");
    replacements["GRID_VALUES"] = cc.getBondedUtilities().addArgument(gridValues, "float4");
    replacements["GRID_PARAMS"] = cc.getBondedUtilities().addArgument(gridParams, "float4");
    replacements["TORSION_PARAMS"] = cc.getBondedUtilities().addArgument(torsionParams, "int2");
    replacements["RAD_TO_DEG"] = cc.doubleToString(180/M_PI);
    cc.getBondedUtilities().addInteraction(atoms, cc.replaceStrings(CommonAmoebaKernelSources::amoebaTorsionTorsionForce, replacements), force.getForceGroup());
    cc.getBondedUtilities().addPrefixCode(CommonAmoebaKernelSources::bicubic);
    cc.addForce(new ForceInfo(force));
}

double CommonCalcAmoebaTorsionTorsionForceKernel::execute(ContextImpl& context, bool includeForces, bool includeEnergy) {
    return 0.0;
}

/* -------------------------------------------------------------------------- *
 *                             AmoebaMultipole                                *
 * -------------------------------------------------------------------------- */

class CommonCalcAmoebaMultipoleForceKernel::ForceInfo : public ComputeForceInfo {
public:
    ForceInfo(const AmoebaMultipoleForce& force) : force(force) {
    }
    bool areParticlesIdentical(int particle1, int particle2) {
        double charge1, charge2, thole1, thole2, damping1, damping2, polarity1, polarity2;
        int axis1, axis2, multipole11, multipole12, multipole21, multipole22, multipole31, multipole32;
        vector<double> dipole1, dipole2, quadrupole1, quadrupole2;
        force.getMultipoleParameters(particle1, charge1, dipole1, quadrupole1, axis1, multipole11, multipole21, multipole31, thole1, damping1, polarity1);
        force.getMultipoleParameters(particle2, charge2, dipole2, quadrupole2, axis2, multipole12, multipole22, multipole32, thole2, damping2, polarity2);
        if (charge1 != charge2 || thole1 != thole2 || damping1 != damping2 || polarity1 != polarity2 || axis1 != axis2) {
            return false;
        }
        for (int i = 0; i < (int) dipole1.size(); ++i) {
            if (dipole1[i] != dipole2[i]) {
                return false;
            }
        }
        for (int i = 0; i < (int) quadrupole1.size(); ++i) {
            if (quadrupole1[i] != quadrupole2[i]) {
                return false;
            }
        }
        return true;
    }
    int getNumParticleGroups() {
        return 7*force.getNumMultipoles();
    }
    void getParticlesInGroup(int index, vector<int>& particles) {
        int particle = index/7;
        int type = index-7*particle;
        force.getCovalentMap(particle, AmoebaMultipoleForce::CovalentType(type), particles);
    }
    bool areGroupsIdentical(int group1, int group2) {
        return ((group1%7) == (group2%7));
    }
private:
    const AmoebaMultipoleForce& force;
};

CommonCalcAmoebaMultipoleForceKernel::CommonCalcAmoebaMultipoleForceKernel(const std::string& name, const Platform& platform, ComputeContext& cc, const System& system) :
        CalcAmoebaMultipoleForceKernel(name, platform), cc(cc), system(system), espOrder(0), espSpreadPolyOrder(0), espSpreadDerPolyOrder(0),
        espSpreadDer2PolyOrder(0), espSpreadDer3PolyOrder(0), espSplitChebOrder(0), espDirectPolyNumSegments(0), espDirectPolyOrder(0),
        electrostaticsDebugDirectDecompArgIndex(-1),
        electrostaticsDebugDirectForceDecompArgIndex(-1),
        espSelfDipoleEnergyScale(0.0), espSelfDipoleFieldScale(0.0),
        espSelfQuadDiagEnergyScale(0.0), espSelfQuadMixedEnergyScale(0.0),
        espSelfQuadDiagFieldScale(0.0), espSelfQuadMixedFieldScale(0.0),
        useEspBinnedIterSpread(false), useEspPackedBn123ScaleTable(false), useEspDirectPolyBn123(false), useEspDirectPolyPackedBn123(false), useEspDirectPolyChebyshev(false), hasDipoles(false), hasInitializedScaleFactors(false), multipolesAreValid(false), hasCreatedEvent(false),
        gkKernel(NULL), profilePmeEnabled(false), pmeProfilePrinted(false), profilePmeActive(false),
        profileFixedReciprocal(0.0), profileFixedDirect(0.0), profileInitialInducedReciprocal(0.0),
        profileIterativeDirect(0.0), profileIterativeDirectClear(0.0), profileIterativeDirectClearField(0.0), profileIterativeDirectClearFieldPolar(0.0), profileIterativeDirectClearOther(0.0), profileIterativeDirectKernel(0.0), profileIterativeReciprocal(0.0), profileIterativeDiis(0.0),
        profileIterativeDiisRecord(0.0), profileIterativeDiisBuild(0.0), profileIterativeDiisSolve(0.0),
        profileIterativeDiisConvergence(0.0), profileIterativeDiisUpdate(0.0), profileIterativeDiisGpuSync(0.0),
        profileIterativeRecipClear(0.0), profileIterativeRecipSpreadKernel(0.0), profileIterativeRecipFinish(0.0),
        profileIterativeRecipFFT(0.0), profileIterativeRecipConvolution(0.0), profileIterativeRecipTargetIfft(0.0),
        profileIterativeRecipTargetRecover(0.0), profileIterativeRecipRecord(0.0),
        profileFinalDirect(0.0), profileFinalReciprocal(0.0), profileMapTorque(0.0),
        profileFixedRecipSource(0.0), profileFixedRecipConvolution(0.0), profileFixedRecipTarget(0.0),
        profileFixedRecipTargetPrep(0.0), profileFixedRecipTargetIfft(0.0), profileFixedRecipTargetRecover(0.0),
        profileFixedRecipTargetPotentialRecover(0.0), profileFixedRecipTargetTransformRecover(0.0),
        profileInitialInducedSource(0.0), profileInitialInducedConvolution(0.0), profileInitialInducedTarget(0.0),
        profileInitialInducedSpread(0.0), profileInitialInducedFFT(0.0),
        profileInitialInducedClear(0.0), profileInitialInducedSpreadKernel(0.0), profileInitialInducedFinish(0.0),
        profileInitialInducedTargetIfft(0.0), profileInitialInducedTargetRecover(0.0),
        profileFinalRecipTransform(0.0), profileFinalRecipForce(0.0), profileFinalRecipEspSelfHost(0.0),
        profileIterativeRecipBinBuild(0.0),
        profileMultiGpuBarrier(0.0), profileMultiGpuFixedRecipBarrier(0.0), profileMultiGpuFixedDirectBarrier(0.0),
        profileMultiGpuIterativeRecipBarrier(0.0), profileMultiGpuFixedReduce(0.0), profileMultiGpuInitialBroadcast(0.0),
        profileMultiGpuFixedReducePeerCopy(0.0), profileMultiGpuFixedReduceSum(0.0),
        profileMultiGpuInitialBroadcastPeerCopy(0.0), profileMultiGpuIterativeReduce(0.0), profileMultiGpuIterativeBroadcast(0.0),
        profileMultiGpuIterativeReducePeerCopy(0.0), profileMultiGpuIterativeReduceSum(0.0),
        profileMultiGpuIterativeBroadcastPeerCopy(0.0),
        profileMultiGpuReciprocalGridReduce(0.0), profileMultiGpuReciprocalGridReducePeerCopy(0.0), profileMultiGpuReciprocalGridReduceSum(0.0),
        profileMultiGpuReciprocalGridBroadcast(0.0), profileMultiGpuReciprocalGridBroadcastPeerCopy(0.0),
        profileMultiGpuPotentialGather(0.0), profileMultiGpuPotentialGatherPeerCopy(0.0), profileIterativeCalls(0),
        recipAtomStart(0), recipAtomCount(0),
        useEspInducedGeometryCache(false),
        useEspGromacsCachedSpread(false),
        useEspGromacsCachedFieldRecover(false),
        espIterSpreadBinsValid(false),
        debugDirectDecompEnabled(false),
        debugDirectForceDecompEnabled(false),
        debugReciprocalQQDecompEnabled(false) {
}

bool CommonCalcAmoebaMultipoleForceKernel::usePrimaryContextMultiGpuPolarization() const {
    return (cc.getNumContexts() > 1 &&
            pmeGrid1.isInitialized() &&
            (polarizationType == AmoebaMultipoleForce::Direct || polarizationType == AmoebaMultipoleForce::Mutual));
}

void CommonCalcAmoebaMultipoleForceKernel::registerMultiGpuKernel() {
    if (cc.getNumContexts() <= 1)
        return;
    std::lock_guard<std::mutex> lock(amoebaMultiGpuRegistryMutex);
    std::shared_ptr<AmoebaMultiGpuState>& state = amoebaMultiGpuRegistry[cc.getContextImpl()];
    if (!state)
        state = std::shared_ptr<AmoebaMultiGpuState>(new AmoebaMultiGpuState());
    state->numContexts = cc.getNumContexts();
    if ((int) state->kernels.size() < state->numContexts)
        state->kernels.resize(state->numContexts, NULL);
    if ((int) state->recipAtomStart.size() < state->numContexts)
        state->recipAtomStart.resize(state->numContexts, 0);
    if ((int) state->recipAtomCount.size() < state->numContexts)
        state->recipAtomCount.resize(state->numContexts, 0);
    if ((int) state->fixedReduceArmedGeneration.size() < state->numContexts)
        state->fixedReduceArmedGeneration.resize(state->numContexts, -1);
    if ((int) state->iterativeReduceArmedGeneration.size() < state->numContexts)
        state->iterativeReduceArmedGeneration.resize(state->numContexts, -1);
    if ((int) state->iterativeBroadcastArmedGeneration.size() < state->numContexts)
        state->iterativeBroadcastArmedGeneration.resize(state->numContexts, -1);
    if ((int) state->initialBroadcastArmedGeneration.size() < state->numContexts)
        state->initialBroadcastArmedGeneration.resize(state->numContexts, -1);
    pair<int, int> range = computeAtomRange(cc.getNumAtoms(), state->numContexts, cc.getContextIndex());
    state->recipAtomStart[cc.getContextIndex()] = range.first;
    state->recipAtomCount[cc.getContextIndex()] = range.second;
    recipAtomStart = range.first;
    recipAtomCount = range.second;
    state->kernels[cc.getContextIndex()] = this;
    if (shouldDebugAmoebaMultiGpuPhase1())
        cerr << "AMOEBA_MULTIGPU register context=" << cc.getContextIndex() << " numContexts=" << state->numContexts << endl;
}

void CommonCalcAmoebaMultipoleForceKernel::multiGpuPhaseBarrier() const {
    if (cc.getNumContexts() <= 1)
        return;
    std::shared_ptr<AmoebaMultiGpuState> state;
    {
        std::lock_guard<std::mutex> lock(amoebaMultiGpuRegistryMutex);
        auto iter = amoebaMultiGpuRegistry.find(cc.getContextImpl());
        if (iter == amoebaMultiGpuRegistry.end())
            throw OpenMMException("AMOEBA multi-GPU phase barrier called before kernel registration");
        state = iter->second;
    }
    std::unique_lock<std::mutex> lock(state->mutex);
    int generation = state->generation;
    if (shouldDebugAmoebaMultiGpuPhase1())
        cerr << "AMOEBA_MULTIGPU barrier_enter context=" << cc.getContextIndex() << " generation=" << generation << " arrived=" << state->arrived << endl;
    state->arrived++;
    if (state->arrived == state->numContexts) {
        state->arrived = 0;
        state->generation++;
        if (shouldDebugAmoebaMultiGpuPhase1())
            cerr << "AMOEBA_MULTIGPU barrier_release context=" << cc.getContextIndex() << " next_generation=" << state->generation << endl;
        lock.unlock();
        state->cv.notify_all();
    }
    else
        state->cv.wait(lock, [&] { return state->generation != generation; });
    if (shouldDebugAmoebaMultiGpuPhase1())
        cerr << "AMOEBA_MULTIGPU barrier_exit context=" << cc.getContextIndex() << " generation=" << state->generation << endl;
}

void CommonCalcAmoebaMultipoleForceKernel::syncCurrentContext() const {
    ComputeEvent syncEvent = cc.createEvent();
    syncEvent->enqueue();
    syncEvent->wait();
}

CommonCalcAmoebaMultipoleForceKernel* CommonCalcAmoebaMultipoleForceKernel::getRegisteredMultiGpuKernel(int index) const {
    std::lock_guard<std::mutex> lock(amoebaMultiGpuRegistryMutex);
    auto iter = amoebaMultiGpuRegistry.find(cc.getContextImpl());
    if (iter == amoebaMultiGpuRegistry.end())
        throw OpenMMException("AMOEBA multi-GPU kernel lookup called before kernel registration");
    const std::shared_ptr<AmoebaMultiGpuState>& state = iter->second;
    if (index < 0 || index >= state->numContexts)
        throw OpenMMException("AMOEBA multi-GPU kernel lookup received an invalid context index");
    CommonCalcAmoebaMultipoleForceKernel* kernel = state->kernels[index];
    if (kernel == NULL)
        throw OpenMMException("AMOEBA multi-GPU kernel lookup found a missing context kernel");
    return kernel;
}

void CommonCalcAmoebaMultipoleForceKernel::armFixedReducePhase() const {
    if (cc.getNumContexts() <= 1)
        return;
    std::shared_ptr<AmoebaMultiGpuState> state;
    {
        std::lock_guard<std::mutex> lock(amoebaMultiGpuRegistryMutex);
        auto iter = amoebaMultiGpuRegistry.find(cc.getContextImpl());
        if (iter == amoebaMultiGpuRegistry.end())
            throw OpenMMException("AMOEBA fixed-reduce arming called before kernel registration");
        state = iter->second;
    }
    std::lock_guard<std::mutex> lock(state->mutex);
    if ((int) state->fixedReduceArmedGeneration.size() < state->numContexts)
        state->fixedReduceArmedGeneration.resize(state->numContexts, -1);
    state->fixedReduceArmedGeneration[cc.getContextIndex()] = state->fixedReduceGeneration;
    if (shouldDebugAmoebaMultiGpuPhase1())
        cerr << "AMOEBA_MULTIGPU fixed_arm context=" << cc.getContextIndex()
             << " generation=" << state->fixedReduceGeneration << endl;
    state->cv.notify_all();
}

void CommonCalcAmoebaMultipoleForceKernel::waitForFixedReducePhaseArmOnPrimary() const {
    if (cc.getNumContexts() <= 1)
        return;
    std::shared_ptr<AmoebaMultiGpuState> state;
    {
        std::lock_guard<std::mutex> lock(amoebaMultiGpuRegistryMutex);
        auto iter = amoebaMultiGpuRegistry.find(cc.getContextImpl());
        if (iter == amoebaMultiGpuRegistry.end())
            throw OpenMMException("AMOEBA fixed-reduce wait called before kernel registration");
        state = iter->second;
    }
    if (cc.getContextIndex() != 0)
        return;
    std::unique_lock<std::mutex> lock(state->mutex);
    const int generation = state->fixedReduceGeneration;
    state->cv.wait(lock, [&] {
        if ((int) state->fixedReduceArmedGeneration.size() < state->numContexts)
            return false;
        for (int i = 0; i < state->numContexts; i++)
            if (state->fixedReduceArmedGeneration[i] != generation)
                return false;
        return true;
    });
    if (shouldDebugAmoebaMultiGpuPhase1())
        cerr << "AMOEBA_MULTIGPU fixed_armed_all generation=" << generation << endl;
}

void CommonCalcAmoebaMultipoleForceKernel::advanceFixedReducePhaseGeneration() const {
    if (cc.getNumContexts() <= 1)
        return;
    std::shared_ptr<AmoebaMultiGpuState> state;
    {
        std::lock_guard<std::mutex> lock(amoebaMultiGpuRegistryMutex);
        auto iter = amoebaMultiGpuRegistry.find(cc.getContextImpl());
        if (iter == amoebaMultiGpuRegistry.end())
            throw OpenMMException("AMOEBA fixed-reduce generation advance called before kernel registration");
        state = iter->second;
    }
    if (cc.getContextIndex() != 0)
        return;
    std::lock_guard<std::mutex> lock(state->mutex);
    state->fixedReduceGeneration++;
    if (shouldDebugAmoebaMultiGpuPhase1())
        cerr << "AMOEBA_MULTIGPU fixed_generation_advance generation=" << state->fixedReduceGeneration << endl;
    state->cv.notify_all();
}

void CommonCalcAmoebaMultipoleForceKernel::armIterativeReducePhase() const {
    if (cc.getNumContexts() <= 1)
        return;
    std::shared_ptr<AmoebaMultiGpuState> state;
    {
        std::lock_guard<std::mutex> lock(amoebaMultiGpuRegistryMutex);
        auto iter = amoebaMultiGpuRegistry.find(cc.getContextImpl());
        if (iter == amoebaMultiGpuRegistry.end())
            throw OpenMMException("AMOEBA iterative-reduce arming called before kernel registration");
        state = iter->second;
    }
    std::lock_guard<std::mutex> lock(state->mutex);
    if ((int) state->iterativeReduceArmedGeneration.size() < state->numContexts)
        state->iterativeReduceArmedGeneration.resize(state->numContexts, -1);
    state->iterativeReduceArmedGeneration[cc.getContextIndex()] = state->iterativeReduceGeneration;
    if (shouldDebugAmoebaMultiGpuPhase1())
        cerr << "AMOEBA_MULTIGPU iterative_arm context=" << cc.getContextIndex()
             << " generation=" << state->iterativeReduceGeneration << endl;
    state->cv.notify_all();
}

void CommonCalcAmoebaMultipoleForceKernel::waitForIterativeReducePhaseArmOnPrimary() const {
    if (cc.getNumContexts() <= 1)
        return;
    std::shared_ptr<AmoebaMultiGpuState> state;
    {
        std::lock_guard<std::mutex> lock(amoebaMultiGpuRegistryMutex);
        auto iter = amoebaMultiGpuRegistry.find(cc.getContextImpl());
        if (iter == amoebaMultiGpuRegistry.end())
            throw OpenMMException("AMOEBA iterative-reduce wait called before kernel registration");
        state = iter->second;
    }
    if (cc.getContextIndex() != 0)
        return;
    std::unique_lock<std::mutex> lock(state->mutex);
    const int generation = state->iterativeReduceGeneration;
    state->cv.wait(lock, [&] {
        if ((int) state->iterativeReduceArmedGeneration.size() < state->numContexts)
            return false;
        for (int i = 0; i < state->numContexts; i++)
            if (state->iterativeReduceArmedGeneration[i] != generation)
                return false;
        return true;
    });
    if (shouldDebugAmoebaMultiGpuPhase1())
        cerr << "AMOEBA_MULTIGPU iterative_armed_all generation=" << generation << endl;
}

void CommonCalcAmoebaMultipoleForceKernel::advanceIterativeReducePhaseGeneration() const {
    if (cc.getNumContexts() <= 1)
        return;
    std::shared_ptr<AmoebaMultiGpuState> state;
    {
        std::lock_guard<std::mutex> lock(amoebaMultiGpuRegistryMutex);
        auto iter = amoebaMultiGpuRegistry.find(cc.getContextImpl());
        if (iter == amoebaMultiGpuRegistry.end())
            throw OpenMMException("AMOEBA iterative-reduce generation advance called before kernel registration");
        state = iter->second;
    }
    if (cc.getContextIndex() != 0)
        return;
    std::lock_guard<std::mutex> lock(state->mutex);
    state->iterativeReduceGeneration++;
    if (shouldDebugAmoebaMultiGpuPhase1())
        cerr << "AMOEBA_MULTIGPU iterative_generation_advance generation=" << state->iterativeReduceGeneration << endl;
    state->cv.notify_all();
}

void CommonCalcAmoebaMultipoleForceKernel::armIterativeBroadcastPhase() const {
    if (cc.getNumContexts() <= 1)
        return;
    std::shared_ptr<AmoebaMultiGpuState> state;
    {
        std::lock_guard<std::mutex> lock(amoebaMultiGpuRegistryMutex);
        auto iter = amoebaMultiGpuRegistry.find(cc.getContextImpl());
        if (iter == amoebaMultiGpuRegistry.end())
            throw OpenMMException("AMOEBA iterative-broadcast arming called before kernel registration");
        state = iter->second;
    }
    std::lock_guard<std::mutex> lock(state->mutex);
    if ((int) state->iterativeBroadcastArmedGeneration.size() < state->numContexts)
        state->iterativeBroadcastArmedGeneration.resize(state->numContexts, -1);
    state->iterativeBroadcastArmedGeneration[cc.getContextIndex()] = state->iterativeBroadcastGeneration;
    if (shouldDebugAmoebaMultiGpuPhase1())
        cerr << "AMOEBA_MULTIGPU iterative_broadcast_arm context=" << cc.getContextIndex()
             << " generation=" << state->iterativeBroadcastGeneration << endl;
    state->cv.notify_all();
}

void CommonCalcAmoebaMultipoleForceKernel::waitForIterativeBroadcastPhaseArmOnPrimary() const {
    if (cc.getNumContexts() <= 1)
        return;
    std::shared_ptr<AmoebaMultiGpuState> state;
    {
        std::lock_guard<std::mutex> lock(amoebaMultiGpuRegistryMutex);
        auto iter = amoebaMultiGpuRegistry.find(cc.getContextImpl());
        if (iter == amoebaMultiGpuRegistry.end())
            throw OpenMMException("AMOEBA iterative-broadcast wait called before kernel registration");
        state = iter->second;
    }
    if (cc.getContextIndex() != 0)
        return;
    std::unique_lock<std::mutex> lock(state->mutex);
    const int generation = state->iterativeBroadcastGeneration;
    state->cv.wait(lock, [&] {
        if ((int) state->iterativeBroadcastArmedGeneration.size() < state->numContexts)
            return false;
        for (int i = 0; i < state->numContexts; i++)
            if (state->iterativeBroadcastArmedGeneration[i] != generation)
                return false;
        return true;
    });
    if (shouldDebugAmoebaMultiGpuPhase1())
        cerr << "AMOEBA_MULTIGPU iterative_broadcast_armed_all generation=" << generation << endl;
}

void CommonCalcAmoebaMultipoleForceKernel::advanceIterativeBroadcastPhaseGeneration() const {
    if (cc.getNumContexts() <= 1)
        return;
    std::shared_ptr<AmoebaMultiGpuState> state;
    {
        std::lock_guard<std::mutex> lock(amoebaMultiGpuRegistryMutex);
        auto iter = amoebaMultiGpuRegistry.find(cc.getContextImpl());
        if (iter == amoebaMultiGpuRegistry.end())
            throw OpenMMException("AMOEBA iterative-broadcast generation advance called before kernel registration");
        state = iter->second;
    }
    if (cc.getContextIndex() != 0)
        return;
    std::lock_guard<std::mutex> lock(state->mutex);
    state->iterativeBroadcastGeneration++;
    if (shouldDebugAmoebaMultiGpuPhase1())
        cerr << "AMOEBA_MULTIGPU iterative_broadcast_generation_advance generation=" << state->iterativeBroadcastGeneration << endl;
    state->cv.notify_all();
}

void CommonCalcAmoebaMultipoleForceKernel::armInitialBroadcastPhase() const {
    if (cc.getNumContexts() <= 1)
        return;
    std::shared_ptr<AmoebaMultiGpuState> state;
    {
        std::lock_guard<std::mutex> lock(amoebaMultiGpuRegistryMutex);
        auto iter = amoebaMultiGpuRegistry.find(cc.getContextImpl());
        if (iter == amoebaMultiGpuRegistry.end())
            throw OpenMMException("AMOEBA initial-broadcast arming called before kernel registration");
        state = iter->second;
    }
    std::lock_guard<std::mutex> lock(state->mutex);
    if ((int) state->initialBroadcastArmedGeneration.size() < state->numContexts)
        state->initialBroadcastArmedGeneration.resize(state->numContexts, -1);
    state->initialBroadcastArmedGeneration[cc.getContextIndex()] = state->initialBroadcastGeneration;
    if (shouldDebugAmoebaMultiGpuPhase1())
        cerr << "AMOEBA_MULTIGPU initial_broadcast_arm context=" << cc.getContextIndex()
             << " generation=" << state->initialBroadcastGeneration << endl;
    state->cv.notify_all();
}

void CommonCalcAmoebaMultipoleForceKernel::waitForInitialBroadcastPhaseArmOnPrimary() const {
    if (cc.getNumContexts() <= 1)
        return;
    std::shared_ptr<AmoebaMultiGpuState> state;
    {
        std::lock_guard<std::mutex> lock(amoebaMultiGpuRegistryMutex);
        auto iter = amoebaMultiGpuRegistry.find(cc.getContextImpl());
        if (iter == amoebaMultiGpuRegistry.end())
            throw OpenMMException("AMOEBA initial-broadcast wait called before kernel registration");
        state = iter->second;
    }
    if (cc.getContextIndex() != 0)
        return;
    std::unique_lock<std::mutex> lock(state->mutex);
    const int generation = state->initialBroadcastGeneration;
    state->cv.wait(lock, [&] {
        if ((int) state->initialBroadcastArmedGeneration.size() < state->numContexts)
            return false;
        for (int i = 0; i < state->numContexts; i++)
            if (state->initialBroadcastArmedGeneration[i] != generation)
                return false;
        return true;
    });
    if (shouldDebugAmoebaMultiGpuPhase1())
        cerr << "AMOEBA_MULTIGPU initial_broadcast_armed_all generation=" << generation << endl;
}

void CommonCalcAmoebaMultipoleForceKernel::advanceInitialBroadcastPhaseGeneration() const {
    if (cc.getNumContexts() <= 1)
        return;
    std::shared_ptr<AmoebaMultiGpuState> state;
    {
        std::lock_guard<std::mutex> lock(amoebaMultiGpuRegistryMutex);
        auto iter = amoebaMultiGpuRegistry.find(cc.getContextImpl());
        if (iter == amoebaMultiGpuRegistry.end())
            throw OpenMMException("AMOEBA initial-broadcast generation advance called before kernel registration");
        state = iter->second;
    }
    if (cc.getContextIndex() != 0)
        return;
    std::lock_guard<std::mutex> lock(state->mutex);
    state->initialBroadcastGeneration++;
    if (shouldDebugAmoebaMultiGpuPhase1())
        cerr << "AMOEBA_MULTIGPU initial_broadcast_generation_advance generation=" << state->initialBroadcastGeneration << endl;
    state->cv.notify_all();
}

void CommonCalcAmoebaMultipoleForceKernel::prepareFixedFieldsForReduction() {
    if (shouldDebugAmoebaMultiGpuPhase1())
        cerr << "AMOEBA_MULTIGPU fixed_prepare context=" << cc.getContextIndex() << endl;
    syncCurrentContext();
    armFixedReducePhase();
}

void CommonCalcAmoebaMultipoleForceKernel::prepareInducedFieldsForReduction() {
    if (shouldDebugAmoebaMultiGpuPhase1())
        cerr << "AMOEBA_MULTIGPU iterative_prepare context=" << cc.getContextIndex() << endl;
    syncCurrentContext();
    armIterativeReducePhase();
}

void CommonCalcAmoebaMultipoleForceKernel::prepareDipolesForBroadcast() {
    if (shouldDebugAmoebaMultiGpuPhase1())
        cerr << "AMOEBA_MULTIGPU iterative_broadcast_prepare context=" << cc.getContextIndex() << endl;
    syncCurrentContext();
    armIterativeBroadcastPhase();
}

void CommonCalcAmoebaMultipoleForceKernel::prepareInitialDipolesForBroadcast() {
    if (shouldDebugAmoebaMultiGpuPhase1())
        cerr << "AMOEBA_MULTIGPU initial_prepare context=" << cc.getContextIndex() << endl;
    syncCurrentContext();
    armInitialBroadcastPhase();
}

void CommonCalcAmoebaMultipoleForceKernel::launchInitialDipoleBroadcastFromPrimary() {
    if (shouldDebugAmoebaMultiGpuPhase1())
        cerr << "AMOEBA_MULTIGPU initial_launch context=" << cc.getContextIndex() << endl;
    if (cc.getContextIndex() == 0) {
        waitForInitialBroadcastPhaseArmOnPrimary();
        CommonCalcAmoebaMultipoleForceKernel::broadcastDirectDipolesFromPrimary();
    }
}

void CommonCalcAmoebaMultipoleForceKernel::waitForInitialDipoleBroadcastOnPrimary() {
    if (shouldDebugAmoebaMultiGpuPhase1())
        cerr << "AMOEBA_MULTIGPU initial_wait_primary context=" << cc.getContextIndex() << endl;
    advanceInitialBroadcastPhaseGeneration();
}

void CommonCalcAmoebaMultipoleForceKernel::waitForInitialDipoleBroadcastOnSecondary() {
    if (shouldDebugAmoebaMultiGpuPhase1())
        cerr << "AMOEBA_MULTIGPU initial_wait_secondary context=" << cc.getContextIndex() << endl;
    if (cc.getNumContexts() <= 1 || cc.getContextIndex() == 0)
        return;
    armInitialBroadcastPhase();
    std::shared_ptr<AmoebaMultiGpuState> state;
    {
        std::lock_guard<std::mutex> lock(amoebaMultiGpuRegistryMutex);
        auto iter = amoebaMultiGpuRegistry.find(cc.getContextImpl());
        if (iter == amoebaMultiGpuRegistry.end())
            throw OpenMMException("AMOEBA initial-broadcast secondary wait called before kernel registration");
        state = iter->second;
    }
    std::unique_lock<std::mutex> lock(state->mutex);
    int generation = -1;
    if ((int) state->initialBroadcastArmedGeneration.size() > cc.getContextIndex())
        generation = state->initialBroadcastArmedGeneration[cc.getContextIndex()];
    if (generation < 0)
        generation = state->initialBroadcastGeneration;
    state->cv.wait(lock, [&] { return state->initialBroadcastGeneration != generation; });
    if (shouldDebugAmoebaMultiGpuPhase1())
        cerr << "AMOEBA_MULTIGPU initial_broadcast_secondary_release context=" << cc.getContextIndex()
             << " generation=" << state->initialBroadcastGeneration << endl;
}

void CommonCalcAmoebaMultipoleForceKernel::launchIterativeReduceToPrimary() {
    if (cc.getContextIndex() == 0)
        CommonCalcAmoebaMultipoleForceKernel::reduceInducedFieldsToPrimary();
}

void CommonCalcAmoebaMultipoleForceKernel::waitForIterativeReduceOnPrimary() {
}

void CommonCalcAmoebaMultipoleForceKernel::waitForIterativeReduceOnSecondary() {
    if (cc.getNumContexts() <= 1)
        return;
    std::shared_ptr<AmoebaMultiGpuState> state;
    {
        std::lock_guard<std::mutex> lock(amoebaMultiGpuRegistryMutex);
        auto iter = amoebaMultiGpuRegistry.find(cc.getContextImpl());
        if (iter == amoebaMultiGpuRegistry.end())
            throw OpenMMException("AMOEBA iterative-reduce secondary wait called before kernel registration");
        state = iter->second;
    }
    if (cc.getContextIndex() == 0)
        return;
    std::unique_lock<std::mutex> lock(state->mutex);
    int generation = -1;
    if ((int) state->iterativeReduceArmedGeneration.size() > cc.getContextIndex())
        generation = state->iterativeReduceArmedGeneration[cc.getContextIndex()];
    if (generation < 0)
        generation = state->iterativeReduceGeneration;
    state->cv.wait(lock, [&] { return state->iterativeReduceGeneration != generation; });
    if (shouldDebugAmoebaMultiGpuPhase1())
        cerr << "AMOEBA_MULTIGPU iterative_secondary_release context=" << cc.getContextIndex()
             << " generation=" << state->iterativeReduceGeneration << endl;
}

void CommonCalcAmoebaMultipoleForceKernel::broadcastReducedInducedFieldsFromPrimary() {
    std::shared_ptr<AmoebaMultiGpuState> state;
    {
        std::lock_guard<std::mutex> lock(amoebaMultiGpuRegistryMutex);
        auto iter = amoebaMultiGpuRegistry.find(cc.getContextImpl());
        if (iter == amoebaMultiGpuRegistry.end())
            throw OpenMMException("AMOEBA multi-GPU reduced-field broadcast called before kernel registration");
        state = iter->second;
    }
    if (cc.getContextIndex() != 0)
        return;
    const size_t bytes = inducedField.getSize()*inducedField.getElementSize();
    if (useESP && useCudaAmoebaMultiGpuDeviceCopy(cc)) {
        std::vector<ComputeEvent> copyEvents;
        {
            ContextSelector selector(cc);
            for (int i = 1; i < state->numContexts; i++) {
                CommonCalcAmoebaMultipoleForceKernel* kernel = state->kernels[i];
                if (kernel == NULL)
                    throw OpenMMException("AMOEBA multi-GPU reduced-field broadcast found a missing context kernel");
                inducedField.copyTo(kernel->inducedField);
                inducedFieldPolar.copyTo(kernel->inducedFieldPolar);
            }
            ComputeEvent event = cc.createEvent();
            event->enqueue();
            copyEvents.push_back(event);
            for (int i = 1; i < state->numContexts; i++) {
                CommonCalcAmoebaMultipoleForceKernel* kernel = state->kernels[i];
                if (kernel == NULL)
                    throw OpenMMException("AMOEBA multi-GPU reduced-field broadcast found a missing context kernel");
                ContextSelector targetSelector(kernel->cc);
                event->queueWait(kernel->cc.getCurrentQueue());
            }
        }
        return;
    }
    std::vector<char> inducedHost(bytes);
    std::vector<char> inducedPolarHost(bytes);
    {
        ContextSelector selector(cc);
        inducedField.download(inducedHost.data());
        inducedFieldPolar.download(inducedPolarHost.data());
    }
    for (int i = 1; i < state->numContexts; i++) {
        CommonCalcAmoebaMultipoleForceKernel* kernel = state->kernels[i];
        if (kernel == NULL)
            throw OpenMMException("AMOEBA multi-GPU reduced-field broadcast found a missing context kernel");
        ContextSelector selector(kernel->cc);
        kernel->inducedField.upload(inducedHost.data());
        kernel->inducedFieldPolar.upload(inducedPolarHost.data());
        kernel->syncCurrentContext();
    }
}

void CommonCalcAmoebaMultipoleForceKernel::waitForReducedInducedFieldsOnSecondary() {
}

void CommonCalcAmoebaMultipoleForceKernel::launchDipoleBroadcastFromPrimary() {
    if (cc.getContextIndex() == 0)
        CommonCalcAmoebaMultipoleForceKernel::broadcastDirectDipolesFromPrimary();
}

void CommonCalcAmoebaMultipoleForceKernel::waitForDipoleBroadcastOnPrimary() {
}

void CommonCalcAmoebaMultipoleForceKernel::waitForDipoleBroadcastOnSecondary() {
    if (cc.getNumContexts() <= 1)
        return;
    std::shared_ptr<AmoebaMultiGpuState> state;
    {
        std::lock_guard<std::mutex> lock(amoebaMultiGpuRegistryMutex);
        auto iter = amoebaMultiGpuRegistry.find(cc.getContextImpl());
        if (iter == amoebaMultiGpuRegistry.end())
            throw OpenMMException("AMOEBA iterative-broadcast secondary wait called before kernel registration");
        state = iter->second;
    }
    if (cc.getContextIndex() == 0)
        return;
    std::unique_lock<std::mutex> lock(state->mutex);
    int generation = -1;
    if ((int) state->iterativeBroadcastArmedGeneration.size() > cc.getContextIndex())
        generation = state->iterativeBroadcastArmedGeneration[cc.getContextIndex()];
    if (generation < 0)
        generation = state->iterativeBroadcastGeneration;
    state->cv.wait(lock, [&] { return state->iterativeBroadcastGeneration != generation; });
    if (shouldDebugAmoebaMultiGpuPhase1())
        cerr << "AMOEBA_MULTIGPU iterative_broadcast_secondary_release context=" << cc.getContextIndex()
             << " generation=" << state->iterativeBroadcastGeneration << endl;
}


void CommonCalcAmoebaMultipoleForceKernel::reduceFixedFieldsToPrimary() {
    std::shared_ptr<AmoebaMultiGpuState> state;
    {
        std::lock_guard<std::mutex> lock(amoebaMultiGpuRegistryMutex);
        auto iter = amoebaMultiGpuRegistry.find(cc.getContextImpl());
        if (iter == amoebaMultiGpuRegistry.end())
            throw OpenMMException("AMOEBA multi-GPU fixed-field reduction called before kernel registration");
        state = iter->second;
    }
    if (cc.getContextIndex() != 0)
        return;
    if (shouldDebugAmoebaMultiGpuPhase1())
        cerr << "AMOEBA_MULTIGPU reduce_fixed_begin" << endl;
    const int numElements = field.getSize();
    if (useESP && useCudaAmoebaMultiGpuDeviceCopy(cc)) {
        {
            ContextSelector selector(cc);
            ensureScratchLike(cc, amoebaMultiGpuLongScratch1, field, "amoebaMultiGpuFieldScratch");
            ensureScratchLike(cc, amoebaMultiGpuLongScratch2, fieldPolar, "amoebaMultiGpuFieldPolarScratch");
        }
        std::vector<ComputeEvent> copyEvents;
        for (int i = 1; i < state->numContexts; i++) {
            CommonCalcAmoebaMultipoleForceKernel* kernel = state->kernels[i];
            if (kernel == NULL)
                throw OpenMMException("AMOEBA multi-GPU fixed-field reduction found a missing context kernel");
            {
                ContextSelector selector(kernel->cc);
                kernel->field.copyTo(amoebaMultiGpuLongScratch1);
                kernel->fieldPolar.copyTo(amoebaMultiGpuLongScratch2);
                enqueueCrossContextCopyWait(kernel->cc, cc, copyEvents);
            }
            {
                ContextSelector selector(cc);
                amoebaMultiGpuAddLongKernel->setArg(0, amoebaMultiGpuLongScratch1);
                amoebaMultiGpuAddLongKernel->setArg(1, field);
                amoebaMultiGpuAddLongKernel->setArg(2, numElements);
                amoebaMultiGpuAddLongKernel->execute(numElements);
                amoebaMultiGpuAddLongKernel->setArg(0, amoebaMultiGpuLongScratch2);
                amoebaMultiGpuAddLongKernel->setArg(1, fieldPolar);
                amoebaMultiGpuAddLongKernel->setArg(2, numElements);
                amoebaMultiGpuAddLongKernel->execute(numElements);
            }
        }
        if (shouldDebugAmoebaMultiGpuPhase1())
            cerr << "AMOEBA_MULTIGPU reduce_fixed_end" << endl;
        return;
    }
    std::vector<long long> fieldSum(numElements, 0);
    std::vector<long long> fieldPolarSum(numElements, 0);
    std::vector<long long> temp(numElements);
    for (int i = 0; i < state->numContexts; i++) {
        CommonCalcAmoebaMultipoleForceKernel* kernel = state->kernels[i];
        if (kernel == NULL)
            throw OpenMMException("AMOEBA multi-GPU fixed-field reduction found a missing context kernel");
        ContextSelector selector(kernel->cc);
        kernel->field.download(temp);
        for (int j = 0; j < numElements; j++)
            fieldSum[j] += temp[j];
        kernel->fieldPolar.download(temp);
        for (int j = 0; j < numElements; j++)
            fieldPolarSum[j] += temp[j];
    }
    ContextSelector selector(cc);
    field.upload(fieldSum);
    fieldPolar.upload(fieldPolarSum);
    syncCurrentContext();
    if (shouldDebugAmoebaMultiGpuPhase1())
        cerr << "AMOEBA_MULTIGPU reduce_fixed_end" << endl;
}


void CommonCalcAmoebaMultipoleForceKernel::reduceReciprocalGridToPrimary() {
    std::shared_ptr<AmoebaMultiGpuState> state;
    {
        std::lock_guard<std::mutex> lock(amoebaMultiGpuRegistryMutex);
        auto iter = amoebaMultiGpuRegistry.find(cc.getContextImpl());
        if (iter == amoebaMultiGpuRegistry.end())
            throw OpenMMException("AMOEBA multi-GPU reciprocal-grid reduction called before kernel registration");
        state = iter->second;
    }
    if (cc.getContextIndex() != 0)
        return;
    if (useESP && useCudaAmoebaMultiGpuDeviceCopy(cc)) {
        std::vector<ComputeEvent> copyEvents;
        if (useFixedPointChargeSpreading()) {
            const int numElements = pmeGridLong.getSize();
            {
                ContextSelector selector(cc);
                ensureScratchLike(cc, amoebaMultiGpuLongScratch1, pmeGridLong, "amoebaMultiGpuGridLongScratch");
            }
            for (int i = 1; i < state->numContexts; i++) {
                CommonCalcAmoebaMultipoleForceKernel* kernel = state->kernels[i];
                if (kernel == NULL)
                    throw OpenMMException("AMOEBA multi-GPU reciprocal-grid reduction found a missing context kernel");
                {
                    ContextSelector selector(kernel->cc);
                    kernel->pmeGridLong.copyTo(amoebaMultiGpuLongScratch1);
                    enqueueCrossContextCopyWait(kernel->cc, cc, copyEvents);
                }
                {
                    ContextSelector selector(cc);
                    amoebaMultiGpuAddLongKernel->setArg(0, amoebaMultiGpuLongScratch1);
                    amoebaMultiGpuAddLongKernel->setArg(1, pmeGridLong);
                    amoebaMultiGpuAddLongKernel->setArg(2, numElements);
                    amoebaMultiGpuAddLongKernel->execute(numElements);
                }
            }
        }
        else {
            {
                ContextSelector selector(cc);
                ensureScratchLike(cc, amoebaMultiGpuGridScratch, pmeGrid1, "amoebaMultiGpuGridScratch");
            }
            for (int i = 1; i < state->numContexts; i++) {
                CommonCalcAmoebaMultipoleForceKernel* kernel = state->kernels[i];
                if (kernel == NULL)
                    throw OpenMMException("AMOEBA multi-GPU reciprocal-grid reduction found a missing context kernel");
                {
                    ContextSelector selector(kernel->cc);
                    kernel->pmeGrid1.copyTo(amoebaMultiGpuGridScratch);
                    enqueueCrossContextCopyWait(kernel->cc, cc, copyEvents);
                }
                {
                    ContextSelector selector(cc);
                    espAddGridKernel->setArg(0, amoebaMultiGpuGridScratch);
                    espAddGridKernel->setArg(1, pmeGrid1);
                    espAddGridKernel->execute(pmeGrid1.getSize(), 256);
                }
            }
        }
        return;
    }
    if (useFixedPointChargeSpreading()) {
        const int numElements = pmeGridLong.getSize();
        std::vector<long long> gridSum(numElements, 0);
        std::vector<long long> temp(numElements);
        for (int i = 0; i < state->numContexts; i++) {
            CommonCalcAmoebaMultipoleForceKernel* kernel = state->kernels[i];
            if (kernel == NULL)
                throw OpenMMException("AMOEBA multi-GPU reciprocal-grid reduction found a missing context kernel");
            ContextSelector selector(kernel->cc);
            kernel->pmeGridLong.download(temp);
            for (int j = 0; j < numElements; j++)
                gridSum[j] += temp[j];
        }
        ContextSelector selector(cc);
        pmeGridLong.upload(gridSum);
    }
    else if (cc.getUseDoublePrecision()) {
        const int numValues = pmeGrid1.getSize()*pmeGrid1.getElementSize()/sizeof(double);
        std::vector<double> gridSum(numValues, 0.0);
        std::vector<double> temp(numValues);
        for (int i = 0; i < state->numContexts; i++) {
            CommonCalcAmoebaMultipoleForceKernel* kernel = state->kernels[i];
            if (kernel == NULL)
                throw OpenMMException("AMOEBA multi-GPU reciprocal-grid reduction found a missing context kernel");
            ContextSelector selector(kernel->cc);
            kernel->pmeGrid1.download(temp.data());
            for (int j = 0; j < numValues; j++)
                gridSum[j] += temp[j];
        }
        ContextSelector selector(cc);
        pmeGrid1.upload(gridSum.data());
    }
    else {
        const int numValues = pmeGrid1.getSize()*pmeGrid1.getElementSize()/sizeof(float);
        std::vector<float> gridSum(numValues, 0.0f);
        std::vector<float> temp(numValues);
        for (int i = 0; i < state->numContexts; i++) {
            CommonCalcAmoebaMultipoleForceKernel* kernel = state->kernels[i];
            if (kernel == NULL)
                throw OpenMMException("AMOEBA multi-GPU reciprocal-grid reduction found a missing context kernel");
            ContextSelector selector(kernel->cc);
            kernel->pmeGrid1.download(temp.data());
            for (int j = 0; j < numValues; j++)
                gridSum[j] += temp[j];
        }
        ContextSelector selector(cc);
        pmeGrid1.upload(gridSum.data());
    }
    syncCurrentContext();
}

void CommonCalcAmoebaMultipoleForceKernel::broadcastDirectDipolesFromPrimary() {
    std::shared_ptr<AmoebaMultiGpuState> state;
    {
        std::lock_guard<std::mutex> lock(amoebaMultiGpuRegistryMutex);
        auto iter = amoebaMultiGpuRegistry.find(cc.getContextImpl());
        if (iter == amoebaMultiGpuRegistry.end())
            throw OpenMMException("AMOEBA multi-GPU dipole broadcast called before kernel registration");
        state = iter->second;
    }
    if (cc.getContextIndex() != 0)
        return;
    if (shouldDebugAmoebaMultiGpuPhase1())
        cerr << "AMOEBA_MULTIGPU broadcast_dipoles_begin" << endl;
    if (useCudaAmoebaMultiGpuDeviceCopy(cc)) {
        std::vector<ComputeEvent> copyEvents;
        {
            ContextSelector selector(cc);
            for (int i = 1; i < state->numContexts; i++) {
                CommonCalcAmoebaMultipoleForceKernel* kernel = state->kernels[i];
                if (kernel == NULL)
                    throw OpenMMException("AMOEBA multi-GPU dipole broadcast found a missing context kernel");
                inducedDipole.copyTo(kernel->inducedDipole);
                inducedDipolePolar.copyTo(kernel->inducedDipolePolar);
            }
            ComputeEvent event = cc.createEvent();
            event->enqueue();
            copyEvents.push_back(event);
            for (int i = 1; i < state->numContexts; i++) {
                CommonCalcAmoebaMultipoleForceKernel* kernel = state->kernels[i];
                if (kernel == NULL)
                    throw OpenMMException("AMOEBA multi-GPU dipole broadcast found a missing context kernel");
                ContextSelector targetSelector(kernel->cc);
                event->queueWait(kernel->cc.getCurrentQueue());
            }
        }
        if (shouldDebugAmoebaMultiGpuPhase1())
            cerr << "AMOEBA_MULTIGPU broadcast_dipoles_end" << endl;
        return;
    }
    const size_t bytes = inducedDipole.getSize()*inducedDipole.getElementSize();
    std::vector<char> inducedHost(bytes);
    std::vector<char> inducedPolarHost(bytes);
    {
        ContextSelector selector(cc);
        inducedDipole.download(inducedHost.data());
        inducedDipolePolar.download(inducedPolarHost.data());
    }
    for (int i = 1; i < state->numContexts; i++) {
        CommonCalcAmoebaMultipoleForceKernel* kernel = state->kernels[i];
        if (kernel == NULL)
            throw OpenMMException("AMOEBA multi-GPU dipole broadcast found a missing context kernel");
        ContextSelector selector(kernel->cc);
        kernel->inducedDipole.upload(inducedHost.data());
        kernel->inducedDipolePolar.upload(inducedPolarHost.data());
        kernel->syncCurrentContext();
    }
    if (shouldDebugAmoebaMultiGpuPhase1())
        cerr << "AMOEBA_MULTIGPU broadcast_dipoles_end" << endl;
}

void CommonCalcAmoebaMultipoleForceKernel::broadcastReciprocalGridFromPrimary() {
    std::shared_ptr<AmoebaMultiGpuState> state;
    {
        std::lock_guard<std::mutex> lock(amoebaMultiGpuRegistryMutex);
        auto iter = amoebaMultiGpuRegistry.find(cc.getContextImpl());
        if (iter == amoebaMultiGpuRegistry.end())
            throw OpenMMException("AMOEBA multi-GPU reciprocal-grid broadcast called before kernel registration");
        state = iter->second;
    }
    if (cc.getContextIndex() != 0)
        return;
    if (useCudaAmoebaMultiGpuDeviceCopy(cc)) {
        std::vector<ComputeEvent> copyEvents;
        {
            ContextSelector selector(cc);
            for (int i = 1; i < state->numContexts; i++) {
                CommonCalcAmoebaMultipoleForceKernel* kernel = state->kernels[i];
                if (kernel == NULL)
                    throw OpenMMException("AMOEBA multi-GPU reciprocal-grid broadcast found a missing context kernel");
                pmeGrid1.copyTo(kernel->pmeGrid1);
            }
            ComputeEvent event = cc.createEvent();
            event->enqueue();
            copyEvents.push_back(event);
            for (int i = 1; i < state->numContexts; i++) {
                CommonCalcAmoebaMultipoleForceKernel* kernel = state->kernels[i];
                if (kernel == NULL)
                    throw OpenMMException("AMOEBA multi-GPU reciprocal-grid broadcast found a missing context kernel");
                ContextSelector targetSelector(kernel->cc);
                event->queueWait(kernel->cc.getCurrentQueue());
            }
        }
        return;
    }
    const size_t bytes = pmeGrid1.getSize()*pmeGrid1.getElementSize();
    std::vector<char> gridHost(bytes);
    {
        ContextSelector selector(cc);
        pmeGrid1.download(gridHost.data());
    }
    for (int i = 1; i < state->numContexts; i++) {
        CommonCalcAmoebaMultipoleForceKernel* kernel = state->kernels[i];
        if (kernel == NULL)
            throw OpenMMException("AMOEBA multi-GPU reciprocal-grid broadcast found a missing context kernel");
        ContextSelector selector(kernel->cc);
        kernel->pmeGrid1.upload(gridHost.data());
        kernel->syncCurrentContext();
    }
}


void CommonCalcAmoebaMultipoleForceKernel::reduceInducedFieldsToPrimary() {
    std::shared_ptr<AmoebaMultiGpuState> state;
    {
        std::lock_guard<std::mutex> lock(amoebaMultiGpuRegistryMutex);
        auto iter = amoebaMultiGpuRegistry.find(cc.getContextImpl());
        if (iter == amoebaMultiGpuRegistry.end())
            throw OpenMMException("AMOEBA multi-GPU induced-field reduction called before kernel registration");
        state = iter->second;
    }
    if (cc.getContextIndex() != 0)
        return;
    const int numElements = inducedField.getSize();
    if (useESP && useCudaAmoebaMultiGpuDeviceCopy(cc)) {
        {
            ContextSelector selector(cc);
            ensureScratchLike(cc, amoebaMultiGpuLongScratch1, inducedField, "amoebaMultiGpuInducedFieldScratch");
            ensureScratchLike(cc, amoebaMultiGpuLongScratch2, inducedFieldPolar, "amoebaMultiGpuInducedFieldPolarScratch");
        }
        std::vector<ComputeEvent> copyEvents;
        for (int i = 1; i < state->numContexts; i++) {
            CommonCalcAmoebaMultipoleForceKernel* kernel = state->kernels[i];
            if (kernel == NULL)
                throw OpenMMException("AMOEBA multi-GPU induced-field reduction found a missing context kernel");
            {
                ContextSelector selector(kernel->cc);
                kernel->inducedField.copyTo(amoebaMultiGpuLongScratch1);
                kernel->inducedFieldPolar.copyTo(amoebaMultiGpuLongScratch2);
                enqueueCrossContextCopyWait(kernel->cc, cc, copyEvents);
            }
            {
                ContextSelector selector(cc);
                amoebaMultiGpuAddLongKernel->setArg(0, amoebaMultiGpuLongScratch1);
                amoebaMultiGpuAddLongKernel->setArg(1, inducedField);
                amoebaMultiGpuAddLongKernel->setArg(2, numElements);
                amoebaMultiGpuAddLongKernel->execute(numElements);
                amoebaMultiGpuAddLongKernel->setArg(0, amoebaMultiGpuLongScratch2);
                amoebaMultiGpuAddLongKernel->setArg(1, inducedFieldPolar);
                amoebaMultiGpuAddLongKernel->setArg(2, numElements);
                amoebaMultiGpuAddLongKernel->execute(numElements);
            }
        }
        return;
    }
    std::vector<long long> inducedFieldSum(numElements, 0);
    std::vector<long long> inducedFieldPolarSum(numElements, 0);
    std::vector<long long> temp(numElements);
    for (int i = 0; i < state->numContexts; i++) {
        CommonCalcAmoebaMultipoleForceKernel* kernel = state->kernels[i];
        if (kernel == NULL)
            throw OpenMMException("AMOEBA multi-GPU induced-field reduction found a missing context kernel");
        ContextSelector selector(kernel->cc);
        kernel->inducedField.download(temp);
        for (int j = 0; j < numElements; j++)
            inducedFieldSum[j] += temp[j];
        kernel->inducedFieldPolar.download(temp);
        for (int j = 0; j < numElements; j++)
            inducedFieldPolarSum[j] += temp[j];
    }
    ContextSelector selector(cc);
    inducedField.upload(inducedFieldSum);
    inducedFieldPolar.upload(inducedFieldPolarSum);
    syncCurrentContext();
}


void CommonCalcAmoebaMultipoleForceKernel::gatherInducedPotentialsToPrimary() {
    std::shared_ptr<AmoebaMultiGpuState> state;
    {
        std::lock_guard<std::mutex> lock(amoebaMultiGpuRegistryMutex);
        auto iter = amoebaMultiGpuRegistry.find(cc.getContextImpl());
        if (iter == amoebaMultiGpuRegistry.end())
            throw OpenMMException("AMOEBA multi-GPU induced-potential gather called before kernel registration");
        state = iter->second;
    }
    if (cc.getContextIndex() != 0)
        return;
    const int numAtoms = cc.getNumAtoms();
    if (useESP && useCudaAmoebaMultiGpuDeviceCopy(cc)) {
        std::vector<ComputeEvent> copyEvents;
        auto gatherDeviceArray = [&](ComputeArray& primaryArray, int numComponents) {
            {
                ContextSelector selector(cc);
                ensureScratchLike(cc, amoebaMultiGpuPotentialScratch, primaryArray, "amoebaMultiGpuPotentialScratch");
            }
            for (int i = 1; i < state->numContexts; i++) {
                CommonCalcAmoebaMultipoleForceKernel* kernel = state->kernels[i];
                if (kernel == NULL)
                    throw OpenMMException("AMOEBA multi-GPU induced-potential gather found a missing context kernel");
                const int atomStart = state->recipAtomStart[i];
                const int atomCount = state->recipAtomCount[i];
                if (atomCount == 0)
                    continue;
                {
                    ContextSelector selector(kernel->cc);
                    if (&primaryArray == &pmePhid)
                        kernel->pmePhid.copyTo(amoebaMultiGpuPotentialScratch);
                    else if (&primaryArray == &pmePhip)
                        kernel->pmePhip.copyTo(amoebaMultiGpuPotentialScratch);
                    else if (&primaryArray == &pmePhidp)
                        kernel->pmePhidp.copyTo(amoebaMultiGpuPotentialScratch);
                    else
                        throw OpenMMException("AMOEBA multi-GPU induced-potential gather encountered an unsupported array");
                    enqueueCrossContextCopyWait(kernel->cc, cc, copyEvents);
                }
                {
                    ContextSelector selector(cc);
                    amoebaMultiGpuGatherRealComponentsKernel->setArg(0, amoebaMultiGpuPotentialScratch);
                    amoebaMultiGpuGatherRealComponentsKernel->setArg(1, primaryArray);
                    amoebaMultiGpuGatherRealComponentsKernel->setArg(2, atomStart);
                    amoebaMultiGpuGatherRealComponentsKernel->setArg(3, atomCount);
                    amoebaMultiGpuGatherRealComponentsKernel->setArg(4, numAtoms);
                    amoebaMultiGpuGatherRealComponentsKernel->setArg(5, numComponents);
                    amoebaMultiGpuGatherRealComponentsKernel->execute(atomCount*numComponents);
                }
            }
        };
        gatherDeviceArray(pmePhid, 10);
        gatherDeviceArray(pmePhip, 10);
        gatherDeviceArray(pmePhidp, 20);
        return;
    }
    auto gatherComponentMajorArray = [&](ComputeArray& primaryArray, int numComponents) {
        const int bytesPerValue = primaryArray.getElementSize();
        const size_t totalBytes = primaryArray.getSize()*bytesPerValue;
        std::vector<char> host(totalBytes);
        std::vector<char> temp(totalBytes);
        {
            ContextSelector selector(cc);
            primaryArray.download(host.data());
        }
        for (int i = 1; i < state->numContexts; i++) {
            CommonCalcAmoebaMultipoleForceKernel* kernel = state->kernels[i];
            if (kernel == NULL)
                throw OpenMMException("AMOEBA multi-GPU induced-potential gather found a missing context kernel");
            const int atomStart = state->recipAtomStart[i];
            const int atomCount = state->recipAtomCount[i];
            if (atomCount == 0)
                continue;
            ContextSelector selector(kernel->cc);
            if (&primaryArray == &pmePhid)
                kernel->pmePhid.download(temp.data());
            else if (&primaryArray == &pmePhip)
                kernel->pmePhip.download(temp.data());
            else if (&primaryArray == &pmePhidp)
                kernel->pmePhidp.download(temp.data());
            else
                throw OpenMMException("AMOEBA multi-GPU induced-potential gather encountered an unsupported array");
            for (int component = 0; component < numComponents; component++) {
                const size_t offset = (size_t) (component*numAtoms + atomStart)*bytesPerValue;
                const size_t copyBytes = (size_t) atomCount*bytesPerValue;
                memcpy(host.data()+offset, temp.data()+offset, copyBytes);
            }
        }
        ContextSelector selector(cc);
        primaryArray.upload(host.data());
        syncCurrentContext();
    };
    gatherComponentMajorArray(pmePhid, 10);
    gatherComponentMajorArray(pmePhip, 10);
    gatherComponentMajorArray(pmePhidp, 20);
}

void CommonCalcAmoebaMultipoleForceKernel::setInducedReciprocalAtomRange(int atomStart, int atomCount) {
    recipAtomStart = atomStart;
    recipAtomCount = atomCount;
    if (!pmeGrid1.isInitialized())
        return;
    const int spreadArgIndex = useESP ? 12 : 10;
    pmeSpreadInducedDipolesKernel->setArg(spreadArgIndex, atomStart);
    pmeSpreadInducedDipolesKernel->setArg(spreadArgIndex+1, atomCount);
    if (useEspInducedGeometryCache) {
        pmeSpreadInducedDipolesCachedKernel->setArg(10, atomStart);
        pmeSpreadInducedDipolesCachedKernel->setArg(11, atomCount);
        if (useEspGromacsCachedSpread) {
            pmeSpreadInducedDipolesCachedGromacsKernel->setArg(10, atomStart);
            pmeSpreadInducedDipolesCachedGromacsKernel->setArg(11, atomCount);
        }
    }
    const int potentialArgIndex = useESP ? 15 : 11;
    pmeInducedPotentialKernel->setArg(potentialArgIndex, atomStart);
    pmeInducedPotentialKernel->setArg(potentialArgIndex+1, atomCount);
    if (useEspInducedGeometryCache) {
        pmeInducedPotentialCachedKernel->setArg(8, atomStart);
        pmeInducedPotentialCachedKernel->setArg(9, atomCount);
        if (pmeInducedFieldCachedKernel != NULL) {
            pmeInducedFieldCachedKernel->setArg(12, atomStart);
            pmeInducedFieldCachedKernel->setArg(13, atomCount);
        }
        if (useEspGromacsCachedFieldRecover) {
            pmeInducedFieldCachedGromacsKernel->setArg(12, atomStart);
            pmeInducedFieldCachedGromacsKernel->setArg(13, atomCount);
        }
    }
    if (polarizationType != AmoebaMultipoleForce::Direct) {
        const int recordArgIndex = (polarizationType == AmoebaMultipoleForce::Extrapolated ? 11 : 9);
        pmeRecordInducedFieldDipolesKernel->setArg(recordArgIndex, atomStart);
        pmeRecordInducedFieldDipolesKernel->setArg(recordArgIndex+1, atomCount);
    }
}

void CommonCalcAmoebaMultipoleForceKernel::setMultiGpuIterationConverged(bool converged) const {
    std::lock_guard<std::mutex> lock(amoebaMultiGpuRegistryMutex);
    auto iter = amoebaMultiGpuRegistry.find(cc.getContextImpl());
    if (iter == amoebaMultiGpuRegistry.end())
        throw OpenMMException("AMOEBA multi-GPU convergence state set before kernel registration");
    iter->second->iterationConverged = converged;
}

bool CommonCalcAmoebaMultipoleForceKernel::getMultiGpuIterationConverged() const {
    std::lock_guard<std::mutex> lock(amoebaMultiGpuRegistryMutex);
    auto iter = amoebaMultiGpuRegistry.find(cc.getContextImpl());
    if (iter == amoebaMultiGpuRegistry.end())
        throw OpenMMException("AMOEBA multi-GPU convergence state read before kernel registration");
    return iter->second->iterationConverged;
}

void CommonCalcAmoebaMultipoleForceKernel::initialize(const System& system, const AmoebaMultipoleForce& force) {
    ContextSelector selector(cc);
    // The kernel factory creates this kernel on the first device only, while the nonbonded utilities assign that
    // device only its share of the tiles, so a multi-device Context would silently omit interactions.
    if (cc.getNumContexts() > 1)
        throw OpenMMException("AmoebaMultipoleForce does not support using multiple devices");
    debugDirectDecompEnabled = false;
    debugDirectForceDecompEnabled = false;
    debugReciprocalQQDecompEnabled = false;

    // Initialize multipole parameters.

    numMultipoles = force.getNumMultipoles();
    recipAtomStart = 0;
    recipAtomCount = cc.getNumAtoms();
    ArrayInterface& posq = cc.getPosq();
    vector<mm_double4> temp(posq.getSize());
    mm_float4* posqf = (mm_float4*) &temp[0];
    mm_double4* posqd = (mm_double4*) &temp[0];
    vector<mm_float2> dampingAndTholeVec;
    vector<float> polarizabilityVec;
    vector<float> localDipolesVec;
    vector<float> localQuadrupolesVec;
    vector<mm_int4> multipoleParticlesVec;
    totalCharge = 0.0;
    for (int i = 0; i < numMultipoles; i++) {
        double charge, thole, damping, polarity;
        int axisType, atomX, atomY, atomZ;
        vector<double> dipole, quadrupole;
        force.getMultipoleParameters(i, charge, dipole, quadrupole, axisType, atomZ, atomX, atomY, thole, damping, polarity);
        totalCharge += charge;
        if (cc.getUseDoublePrecision())
            posqd[i] = mm_double4(0, 0, 0, charge);
        else
            posqf[i] = mm_float4(0, 0, 0, (float) charge);
        dampingAndTholeVec.push_back(mm_float2((float) damping, (float) thole));
        polarizabilityVec.push_back((float) polarity);
        multipoleParticlesVec.push_back(mm_int4(atomX, atomY, atomZ, axisType));
        for (int j = 0; j < 3; j++)
            localDipolesVec.push_back((float) dipole[j]);
        localQuadrupolesVec.push_back((float) quadrupole[0]);
        localQuadrupolesVec.push_back((float) quadrupole[1]);
        localQuadrupolesVec.push_back((float) quadrupole[2]);
        localQuadrupolesVec.push_back((float) quadrupole[4]);
        localQuadrupolesVec.push_back((float) quadrupole[5]);
    }
    hasDipoles = false;
    for (auto d : localDipolesVec)
        if (d != 0.0f)
            hasDipoles = true;
    hasQuadrupoles = false;
    for (auto q : localQuadrupolesVec)
        if (q != 0.0)
            hasQuadrupoles = true;
    int paddedNumAtoms = cc.getPaddedNumAtoms();
    for (int i = numMultipoles; i < paddedNumAtoms; i++) {
        dampingAndTholeVec.push_back(mm_float2(0, 0));
        polarizabilityVec.push_back(0);
        multipoleParticlesVec.push_back(mm_int4(0, 0, 0, 0));
        for (int j = 0; j < 3; j++)
            localDipolesVec.push_back(0);
        for (int j = 0; j < 5; j++)
            localQuadrupolesVec.push_back(0);
        if (cc.getUseDoublePrecision())
            posqd[i] = mm_double4(0, 0, 0, 0);
        else
            posqf[i] = mm_float4(0, 0, 0, 0);
    }
    dampingAndThole.initialize<mm_float2>(cc, paddedNumAtoms, "dampingAndThole");
    polarizability.initialize<float>(cc, paddedNumAtoms, "polarizability");
    multipoleParticles.initialize<mm_int4>(cc, paddedNumAtoms, "multipoleParticles");
    localDipoles.initialize<float>(cc, 3*paddedNumAtoms, "localDipoles");
    localQuadrupoles.initialize<float>(cc, 5*paddedNumAtoms, "localQuadrupoles");
    lastPositions.initialize(cc, cc.getPosq().getSize(), cc.getPosq().getElementSize(), "lastPositions");
    dampingAndThole.upload(dampingAndTholeVec);
    polarizability.upload(polarizabilityVec);
    multipoleParticles.upload(multipoleParticlesVec);
    localDipoles.upload(localDipolesVec);
    localQuadrupoles.upload(localQuadrupolesVec);
    posq.upload(&temp[0]);
    
    // Create workspace arrays.
    
    polarizationType = force.getPolarizationType();
    int elementSize = (cc.getUseDoublePrecision() ? sizeof(double) : sizeof(float));
    labDipoles.initialize(cc, 3*paddedNumAtoms, elementSize, "labDipoles");
    labQuadrupoles.initialize(cc, 5*paddedNumAtoms, elementSize, "labQuadrupoles");
    sphericalDipoles.initialize(cc, 3*paddedNumAtoms, elementSize, "sphericalDipoles");
    sphericalQuadrupoles.initialize(cc, 5*paddedNumAtoms, elementSize, "sphericalQuadrupoles");
    fracDipoles.initialize(cc, 3*paddedNumAtoms, elementSize, "fracDipoles");
    fracQuadrupoles.initialize(cc, 6*paddedNumAtoms, elementSize, "fracQuadrupoles");
    field.initialize(cc, 3*paddedNumAtoms, sizeof(long long), "field");
    fieldPolar.initialize(cc, 3*paddedNumAtoms, sizeof(long long), "fieldPolar");
    torque.initialize(cc, 3*paddedNumAtoms, sizeof(long long), "torque");
    inducedDipole.initialize(cc, 3*paddedNumAtoms, elementSize, "inducedDipole");
    inducedDipolePolar.initialize(cc, 3*paddedNumAtoms, elementSize, "inducedDipolePolar");
    if (polarizationType == AmoebaMultipoleForce::Mutual) {
        inducedDipoleErrors.initialize(cc, cc.getNumThreadBlocks(), sizeof(mm_float2), "inducedDipoleErrors");
        prevDipoles.initialize(cc, 3*numMultipoles*MaxPrevDIISDipoles, elementSize, "prevDipoles");
        prevDipolesPolar.initialize(cc, 3*numMultipoles*MaxPrevDIISDipoles, elementSize, "prevDipolesPolar");
        prevErrors.initialize(cc, 3*numMultipoles*MaxPrevDIISDipoles, elementSize, "prevErrors");
        diisMatrix.initialize(cc, MaxPrevDIISDipoles*MaxPrevDIISDipoles, elementSize, "diisMatrix");
        diisMatrixPartials.initialize(cc, MaxPrevDIISDipoles*MaxDiisBuildBlocksPerElement, elementSize, "diisMatrixPartials");
        diisCoefficients.initialize(cc, MaxPrevDIISDipoles+1, sizeof(float), "diisCoefficients");
        syncEvent = cc.createEvent();
        hasCreatedEvent = true;
    }
    else if (polarizationType == AmoebaMultipoleForce::Extrapolated) {
        int numOrders = force.getExtrapolationCoefficients().size();
        extrapolatedDipole.initialize(cc, 3*numMultipoles*numOrders, elementSize, "extrapolatedDipole");
        extrapolatedDipolePolar.initialize(cc, 3*numMultipoles*numOrders, elementSize, "extrapolatedDipolePolar");
        inducedDipoleFieldGradient.initialize(cc, 6*paddedNumAtoms, sizeof(long long), "inducedDipoleFieldGradient");
        inducedDipoleFieldGradientPolar.initialize(cc, 6*paddedNumAtoms, sizeof(long long), "inducedDipoleFieldGradientPolar");
        extrapolatedDipoleFieldGradient.initialize(cc, 6*paddedNumAtoms*(numOrders-1), elementSize, "extrapolatedDipoleFieldGradient");
        extrapolatedDipoleFieldGradientPolar.initialize(cc, 6*paddedNumAtoms*(numOrders-1), elementSize, "extrapolatedDipoleFieldGradientPolar");
    }
    // The next two arrays will get resized once we know the number of exclusions.
    covalentFlags.initialize<mm_int2>(cc, 1, "covalentFlags");
    polarizationGroupFlags.initialize<unsigned int>(cc, 1, "polarizationGroupFlags");
    cc.addAutoclearBuffer(field);
    cc.addAutoclearBuffer(fieldPolar);
    cc.addAutoclearBuffer(torque);
    
    // Record which atoms should be flagged as exclusions based on covalent groups, and determine
    // the values for the covalent group flags.
    
    vector<vector<int> > exclusions(numMultipoles);
    for (int i = 0; i < numMultipoles; i++) {
        vector<int> atoms;
        set<int> allAtoms;
        allAtoms.insert(i);
        force.getCovalentMap(i, AmoebaMultipoleForce::Covalent12, atoms);
        allAtoms.insert(atoms.begin(), atoms.end());
        force.getCovalentMap(i, AmoebaMultipoleForce::Covalent13, atoms);
        allAtoms.insert(atoms.begin(), atoms.end());
        for (int atom : allAtoms)
            covalentFlagValues.push_back(mm_int4(i, atom, 0, 0));
        force.getCovalentMap(i, AmoebaMultipoleForce::Covalent14, atoms);
        allAtoms.insert(atoms.begin(), atoms.end());
        for (int atom : atoms)
            covalentFlagValues.push_back(mm_int4(i, atom, 1, 0));
        force.getCovalentMap(i, AmoebaMultipoleForce::Covalent15, atoms);
        for (int atom : atoms)
            covalentFlagValues.push_back(mm_int4(i, atom, 2, 0));
        allAtoms.insert(atoms.begin(), atoms.end());
        force.getCovalentMap(i, AmoebaMultipoleForce::PolarizationCovalent11, atoms);
        allAtoms.insert(atoms.begin(), atoms.end());
        exclusions[i].insert(exclusions[i].end(), allAtoms.begin(), allAtoms.end());

        // Workaround for bug in TINKER: if an atom is listed in both the PolarizationCovalent11
        // and PolarizationCovalent12 maps, the latter takes precedence.

        vector<int> atoms12;
        force.getCovalentMap(i, AmoebaMultipoleForce::PolarizationCovalent12, atoms12);
        for (int atom : atoms)
            if (find(atoms12.begin(), atoms12.end(), atom) == atoms12.end())
                polarizationFlagValues.push_back(mm_int2(i, atom));
    }
    set<pair<int, int> > tilesWithExclusions;
    for (int atom1 = 0; atom1 < (int) exclusions.size(); ++atom1) {
        int x = atom1/ComputeContext::TileSize;
        for (int atom2 : exclusions[atom1]) {
            int y = atom2/ComputeContext::TileSize;
            tilesWithExclusions.insert(make_pair(max(x, y), min(x, y)));
        }
    }
    
    // Record other options.
    
    if (polarizationType == AmoebaMultipoleForce::Mutual) {
        maxInducedIterations = force.getMutualInducedMaxIterations();
        inducedEpsilon = force.getMutualInducedTargetEpsilon();
    }
    else
        maxInducedIterations = 0;
    cutoffDistance = force.getCutoffDistance();
    espArgScale = 0.0;
    if (polarizationType != AmoebaMultipoleForce::Direct) {
        inducedField.initialize(cc, 3*paddedNumAtoms, sizeof(long long), "inducedField");
        inducedFieldPolar.initialize(cc, 3*paddedNumAtoms, sizeof(long long), "inducedFieldPolar");
    }
    usePME = (force.getNonbondedMethod() == AmoebaMultipoleForce::PME);
    useESP = (usePME && force.getReciprocalSpaceKernelType() == AmoebaMultipoleForce::ESPKernel);
    pswf::EspCoefficients espCoeffs;
    std::unique_ptr<amoebaC3P5::Parameters> c3;
    bool analyticCoulomb = false;
    bool splineCoulomb = false;
    bool chargeFit = false;
    mixed4 = (useESP && std::getenv("OPENMM_AMOEBA_ESP_MIX4") != nullptr);
    test4 = mixed4 && std::getenv("JOINT_TEST4") != nullptr;
    bool haveEspCoeffs = false;
    const bool useDoubleDirectPolyCoeffs = cc.getUseDoublePrecision();
    if (useESP) {
        if (!supportsEsp())
            throw OpenMMException("AmoebaMultipoleForce: the ESP reciprocal-space kernel is only supported on the CUDA platform");
        if (cc.getUseDoublePrecision())
            throw OpenMMException("AMOEBA ESP reciprocal-space backend currently supports CUDA single and mixed precision, not double precision.");
        const double espTolerance = force.getEwaldErrorTolerance();
        if (!isfinite(espTolerance) || espTolerance < 5e-7 || espTolerance > 0.1)
            throw OpenMMException("AmoebaMultipoleForce: ESP requires an Ewald error tolerance between 5e-7 and 0.1");
        const char* profile = std::getenv("OPENMM_AMOEBA_ESP_C3_COEFFICIENTS");
        const char* profileGrid = std::getenv("OPENMM_AMOEBA_ESP_C3_GRID");
        const char* analyticNear = std::getenv("OPENMM_AMOEBA_ESP_COULOMB_ANALYTIC");
        if (analyticNear && std::string(analyticNear) != "1")
            throw OpenMMException("AMOEBA analytic Coulomb diagnostic requires opt-in value 1");
        analyticCoulomb = (analyticNear != nullptr);
        const char* splineNear = std::getenv("OPENMM_AMOEBA_ESP_COULOMB_SPLINE8");
        if (splineNear && (!analyticCoulomb || std::string(splineNear) != "1"))
            throw OpenMMException("AMOEBA C5 spline requires both explicit Coulomb opt-ins");
        splineCoulomb = (splineNear != nullptr);
        if (profile || profileGrid || analyticCoulomb) {
            if (!profile || !*profile || !profileGrid || !*profileGrid)
                throw OpenMMException("AMOEBA C3: coefficients and grid must be specified together");
            const std::string mesh(profileGrid);
            if (mesh.find_first_not_of("0123456789") != std::string::npos || mesh.size() > 3 ||
                    std::stoi(mesh) < 16 || std::stoi(mesh) > 512)
                throw OpenMMException("AMOEBA C5 general: grid must be an integer from 16 to 512");
            if (!cc.getUseMixedPrecision() || cc.getNumContexts() != 1 ||
                    polarizationType != AmoebaMultipoleForce::Mutual ||
                    (std::abs(cutoffDistance-0.55)>1e-12 && std::abs(cutoffDistance-0.60)>1e-12 && std::abs(cutoffDistance-0.70)>1e-12 && std::abs(cutoffDistance-0.80)>1e-12 && std::abs(cutoffDistance-0.90)>1e-12 && std::abs(cutoffDistance-1.20)>1e-12) ||
                    std::abs(espTolerance-1e-5) > 1e-15)
                throw OpenMMException("AMOEBA C3: requires single-device CUDA mixed Mutual ESP, 0.9 nm and tolerance 1e-5");
            c3.reset(new amoebaC3P5::Parameters(amoebaC3P5::load(profile, std::stoi(mesh), cutoffDistance, analyticCoulomb)));
            if (splineCoulomb && (c3->source->scalarSmoothness != 5 ||
                    (c3->source->windowSmoothness != 5 &&
                     c3->source->fingerprint != hippoC5NearData::profileFingerprint)))
                throw OpenMMException("AMOEBA C5 spline coefficients require the exact A-21k profile");
            chargeFit = c3->source->fingerprint==chargeNearData::profileFingerprint;
            if (chargeFit && !splineCoulomb) throw OpenMMException("charge fit needs matching spline");
            amoebaC3P5::apply(*c3, espCoeffs);
        }
        else {
            const int espP = pswf::select_amoeba_esp_order_from_tolerance(force.getEwaldErrorTolerance());
            espCoeffs = pswf::build_esp_coefficients_with_P(force.getEwaldErrorTolerance(), espP,
                                                            getAmoebaEspMaxPolyOrder(),
                                                            getAmoebaEspMinSpreadPolyOrder(),
                                                            getAmoebaEspMinSpreadDerPolyOrder(),
                                                            getAmoebaEspMinSplitFourierChebOrder(),
                                                            getAmoebaEspSpreadDerivativeFitMode(),
                                                            getAmoebaEspMaxSpreadPolyOrder(),
                                                            getAmoebaEspMaxSpreadDerPolyOrder());
        }
        if (shouldDebugAmoebaEspCoeffOrders()) {
            std::cerr << std::setprecision(10)
                      << "AMOEBA_ESP_COEFFS tol=" << force.getEwaldErrorTolerance()
                      << " P=" << espCoeffs.P
                      << " spread_poly_order=" << espCoeffs.spread_poly_order
                      << " spread_der_poly_order=" << espCoeffs.spread_der_poly_order
                      << " spread_der2_poly_order=" << espCoeffs.spread_der2_poly_order
                      << " spread_der3_poly_order=" << espCoeffs.spread_der3_poly_order
                      << " split_fourier_poly_order=" << espCoeffs.split_fourier_poly_order
                      << " split_fourier_cheb_order=" << espCoeffs.split_fourier_cheb_order
                      << std::endl;
        }
        haveEspCoeffs = true;
        espPlasmaEnergyFactor = espCoeffs.plasma_energy_factor;
        useEspPackedBn123ScaleTable = !splineCoulomb && shouldUseAmoebaEspPackedBn123Table();
        espOrder = espCoeffs.P;
        espSpreadPolyOrder = espCoeffs.spread_poly_order;
        espSpreadDerPolyOrder = espCoeffs.spread_der_poly_order;
        espSpreadDer2PolyOrder = espCoeffs.spread_der2_poly_order;
        espSpreadDer3PolyOrder = espCoeffs.spread_der3_poly_order;
        espSplitChebOrder = espCoeffs.split_fourier_cheb_order;
        const std::string espDirectPolyPreset = getAmoebaEspDirectPolyPreset();
        if (c3) {
            useEspDirectPolyBn123 = false;
            useEspDirectPolyPackedBn123 = false;
            useEspDirectPolyChebyshev = false;
            espDirectPolyNumSegments = 0;
            espDirectPolyOrder = 0;
        }
        else if (!espDirectPolyPreset.empty()) {
            std::string normalizedPreset = espDirectPolyPreset;
            for (char& c : normalizedPreset)
                c = (char) std::tolower((unsigned char) c);
            if (normalizedPreset == "auto") {
                const pswf::EspDirectPolyAutoSelection selection =
                    pswf::select_esp_direct_poly_auto_config(
                        espCoeffs, force.getEwaldErrorTolerance(), getAmoebaEspDirectPolyTolFactor(), useDoubleDirectPolyCoeffs);
                if (selection.use_polynomial) {
                    useEspDirectPolyBn123 = true;
                    useEspDirectPolyPackedBn123 = selection.config.packed_bn123;
                    useEspDirectPolyChebyshev = (selection.config.basis == pswf::EspDirectPolyBasis::Chebyshev);
                    espDirectPolyNumSegments = selection.config.num_segments;
                    espDirectPolyOrder = selection.config.poly_order;
                }
                else {
                    useEspDirectPolyBn123 = false;
                    useEspDirectPolyPackedBn123 = false;
                    useEspDirectPolyChebyshev = false;
                    espDirectPolyNumSegments = 0;
                    espDirectPolyOrder = 0;
                }
                if (shouldProfileAmoebaPme()) {
                    std::cerr << std::setprecision(10)
                              << "AMOEBA_ESP_DIRECT_POLY_AUTO"
                              << " preset=auto"
                              << " order=" << espDirectPolyOrder
                              << " target_error=" << selection.target_error
                              << " measured_error=" << selection.measured_error
                              << " coeff_precision=" << (useDoubleDirectPolyCoeffs ? "double" : "float")
                              << " fallback=" << (selection.use_polynomial ? 0 : 1)
                              << std::endl;
                }
            }
            else {
                const pswf::EspDirectPolyConfig config = pswf::select_esp_direct_poly_config(espDirectPolyPreset);
                useEspDirectPolyBn123 = true;
                useEspDirectPolyPackedBn123 = config.packed_bn123;
                useEspDirectPolyChebyshev = (config.basis == pswf::EspDirectPolyBasis::Chebyshev);
                espDirectPolyNumSegments = config.num_segments;
                espDirectPolyOrder = config.poly_order;
            }
        }
        else {
            useEspDirectPolyBn123 = shouldUseAmoebaEspDirectPolyBn123();
            useEspDirectPolyPackedBn123 = (useEspDirectPolyBn123 && shouldUseAmoebaEspDirectPolyPackedBn123());
            useEspDirectPolyChebyshev = (useEspDirectPolyBn123 && shouldUseAmoebaEspDirectPolyChebyshev());
            espDirectPolyNumSegments = (useEspDirectPolyBn123 ? getAmoebaEspDirectPolyNumSegments() : 0);
            espDirectPolyOrder = (useEspDirectPolyBn123 ? getAmoebaEspDirectPolyOrder() : 0);
        }
        espBn123DirectPolyPackedCoeffsHost.clear();
        espBn123DirectPolyPackedCoeffsHostDouble.clear();
        if (useEspDirectPolyBn123 && useEspDirectPolyPackedBn123) {
            const pswf::EspDirectPolyBasis basis = (useEspDirectPolyChebyshev ? pswf::EspDirectPolyBasis::Chebyshev : pswf::EspDirectPolyBasis::Monomial);
            if (useDoubleDirectPolyCoeffs) {
                pswf::EspDirectPackedPiecewisePolyApproxDouble packed = pswf::build_esp_direct_packed_piecewise_poly_approx_double(espCoeffs, espDirectPolyNumSegments, espDirectPolyOrder, basis);
                espBn123DirectPolyPackedCoeffsHostDouble = packed.bn123_coeffs;
            }
            else {
                pswf::EspDirectPackedPiecewisePolyApprox packed = pswf::build_esp_direct_packed_piecewise_poly_approx(espCoeffs, espDirectPolyNumSegments, espDirectPolyOrder, basis);
                espBn123DirectPolyPackedCoeffsHost = packed.bn123_coeffs;
            }
        }
        const double reciprocalCutoff = c3 ? c3->source->reciprocalCut : espCoeffs.c_s;
        espArgScale = 2.0*M_PI*cutoffDistance/reciprocalCutoff;
        espBn0EnergyTable.initialize(cc, EspRealNumTablePoints+4, sizeof(float), "espBn0EnergyTable");
        if (splineCoulomb)
            espBn1ScaleTable.initialize(cc, hippoC5NearData::intervals*10, sizeof(double), "amoebaC5Spline8");
        else
            espBn1ScaleTable.initialize(cc, EspRealNumTablePoints+4, sizeof(float), "espBn1ScaleTable");
        espBn2ScaleTable.initialize(cc, EspRealNumTablePoints+4, sizeof(float), "espBn2ScaleTable");
        espBn3ScaleTable.initialize(cc, EspRealNumTablePoints+4, sizeof(float), "espBn3ScaleTable");
        if (useEspPackedBn123ScaleTable)
            espBn123ScaleTable.initialize<mm_float4>(cc, EspRealNumTablePoints+4, "espBn123ScaleTable");
        espBn4ScaleTable.initialize(cc, EspRealNumTablePoints+4, sizeof(float), "espBn4ScaleTable");
        espBn5ScaleTable.initialize(cc, EspRealNumTablePoints+4, sizeof(float), "espBn5ScaleTable");
        if (useEspDirectPolyBn123) {
            const int coeffCount = espDirectPolyNumSegments*espDirectPolyOrder;
            const int directPolyCoeffElementSize = useDoubleDirectPolyCoeffs ? sizeof(double) : sizeof(float);
            if (useEspDirectPolyPackedBn123)
                espBn123DirectPolyPackedCoeffs.initialize(cc, 3*coeffCount, directPolyCoeffElementSize, "espBn123DirectPolyPackedCoeffs");
            else {
                espBn1DirectPolyCoeffs.initialize(cc, coeffCount, directPolyCoeffElementSize, "espBn1DirectPolyCoeffs");
                espBn2DirectPolyCoeffs.initialize(cc, coeffCount, directPolyCoeffElementSize, "espBn2DirectPolyCoeffs");
                espBn3DirectPolyCoeffs.initialize(cc, coeffCount, directPolyCoeffElementSize, "espBn3DirectPolyCoeffs");
            }
        }
    }
    if (const char* variant=std::getenv("C5_CTRL")) {
        if (string(variant).size()!=1 || variant[0]<'A' || variant[0]>'G')
            throw OpenMMException("unknown C5 control");
        ctrlSetting=variant[0];
        ctrlSpline=ctrlSetting=='B' || ctrlSetting=='G';
        ctrl32=ctrlSetting=='E';
        ctrlOmit=ctrlSetting=='F' || ctrlSetting=='G';
        ctrlRecord=std::getenv("C5_RECORD")!=nullptr;
        if (!usePME || useESP!=(ctrlSetting!='A' && !ctrlSpline) ||
            (useESP && !chargeFit) || mixed4!=(ctrlSetting=='D' || ctrl32) ||
            cc.getNumContexts()!=1 || !cc.getUseMixedPrecision() || numMultipoles!=21480 ||
            polarizationType!=AmoebaMultipoleForce::Mutual || maxInducedIterations<1)
            throw OpenMMException("unexpected C5 control path");
        if(ctrlSpline) espOrder=PmeOrder;
    }
    useEspInducedGeometryCache = ctrlSpline || (useESP && shouldUseAmoebaEspInducedGeometryCache());
    const bool espBinnedIterSpreadRequested = shouldUseAmoebaEspBinnedIterSpread();
    useEspBinnedIterSpread = (useESP && getAmoebaEspBinnedIterSpreadBlockSize(espOrder) > 0 &&
            useEspInducedGeometryCache && cc.getNumContexts() == 1 &&
            !cc.getUseDoublePrecision() && polarizationType != AmoebaMultipoleForce::Direct &&
            espBinnedIterSpreadRequested);
    profileIterativeRecipBinBuild = 0.0;
    profilePmeEnabled = shouldProfileAmoebaPme();
    pmeProfilePrinted = false;
    profilePmeActive = false;
    
    // See whether there's an AmoebaGeneralizedKirkwoodForce in the System.

    const AmoebaGeneralizedKirkwoodForce* gk = NULL;
    for (int i = 0; i < system.getNumForces() && gk == NULL; i++)
        gk = dynamic_cast<const AmoebaGeneralizedKirkwoodForce*>(&system.getForce(i));
    double innerDielectric = (gk == NULL ? 1.0 : gk->getSoluteDielectric());
    
    // Create the kernels.

    bool useShuffle = false;//(cc.getComputeCapability() >= 3.0 && !cc.getUseDoublePrecision());
    double fixedThreadMemory = 19*elementSize+2*sizeof(float)+3*sizeof(int)/(double) cc.TileSize;
    double inducedThreadMemory = 15*elementSize+2*sizeof(float);
    if (polarizationType == AmoebaMultipoleForce::Extrapolated)
        inducedThreadMemory += 12*elementSize;
    double electrostaticsThreadMemory = 0;
    if (!useShuffle)
        fixedThreadMemory += 3*elementSize;
    map<string, string> defines;
    defines["NUM_ATOMS"] = cc.intToString(numMultipoles);
    defines["PADDED_NUM_ATOMS"] = cc.intToString(cc.getPaddedNumAtoms());
    defines["NUM_BLOCKS"] = cc.intToString(cc.getNumAtomBlocks());
    defines["ENERGY_SCALE_FACTOR"] = cc.doubleToString(ONE_4PI_EPS0/innerDielectric);
    const std::string analyticCoulombSource = splineCoulomb ? c5NearHelper(cutoffDistance) :
            (analyticCoulomb ? amoebaC3P5::analyticNearSource(*c3) : "");
    if (useESP) {
        defines["USE_ESP"] = "";
        if (analyticCoulomb)
            defines["AMOEBA_ESP_ANALYTIC_COULOMB"] = "1";
        if (splineCoulomb)
            defines["AMOEBA_ESP_COULOMB_SPLINE8"] = "1";
        defines["ESP_REAL_NUM_TABLE_POINTS"] = cc.intToString(EspRealNumTablePoints);
        defines["ESP_REAL_INV_DX"] = cc.doubleToString((double) EspRealNumTablePoints/force.getCutoffDistance());
        defines["ESP_SELF_CHARGE_SCALE"] = cc.doubleToString(espCoeffs.psi0/(2.0*espCoeffs.c0*force.getCutoffDistance()));
        if (useEspDirectPolyBn123) {
            defines["AMOEBA_ESP_DIRECT_POLY_BN123"] = "";
            if (useEspDirectPolyPackedBn123)
                defines["AMOEBA_ESP_DIRECT_POLY_BN123_PACKED"] = "";
            if (useEspDirectPolyChebyshev)
                defines["AMOEBA_ESP_DIRECT_POLY_CHEBYSHEV"] = "";
            defines["ESP_DIRECT_POLY_NUM_SEGMENTS"] = cc.intToString(espDirectPolyNumSegments);
            defines["ESP_DIRECT_POLY_ORDER"] = cc.intToString(espDirectPolyOrder);
            defines["ESP_DIRECT_POLY_INV_CUTOFF"] = cc.doubleToString(1.0/force.getCutoffDistance());
            const bool haveInlineDirectPolyCoeffs = useDoubleDirectPolyCoeffs ? !espBn123DirectPolyPackedCoeffsHostDouble.empty() : !espBn123DirectPolyPackedCoeffsHost.empty();
            if (useEspDirectPolyPackedBn123 && espDirectPolyNumSegments == 1 && haveInlineDirectPolyCoeffs) {
                defines["AMOEBA_ESP_DIRECT_POLY_INLINE_PACKED_BN123"] = "";
                stringstream coeffs;
                if (useDoubleDirectPolyCoeffs) {
                    coeffs << scientific << setprecision(numeric_limits<double>::max_digits10);
                    for (int i = 0; i < (int) espBn123DirectPolyPackedCoeffsHostDouble.size(); i++) {
                        if (i > 0)
                            coeffs << ",";
                        coeffs << espBn123DirectPolyPackedCoeffsHostDouble[i];
                    }
                }
                else {
                    coeffs << scientific << setprecision(numeric_limits<float>::max_digits10);
                    for (int i = 0; i < (int) espBn123DirectPolyPackedCoeffsHost.size(); i++) {
                        if (i > 0)
                            coeffs << ",";
                        coeffs << espBn123DirectPolyPackedCoeffsHost[i] << "f";
                    }
                }
                defines["ESP_DIRECT_POLY_INLINE_PACKED_BN123_VALUES"] = coeffs.str();
            }
        }
    }
    if (polarizationType == AmoebaMultipoleForce::Direct)
        defines["DIRECT_POLARIZATION"] = "";
    else if (polarizationType == AmoebaMultipoleForce::Mutual)
        defines["MUTUAL_POLARIZATION"] = "";
    else if (polarizationType == AmoebaMultipoleForce::Extrapolated)
        defines["EXTRAPOLATED_POLARIZATION"] = "";
    if (useShuffle)
        defines["USE_SHUFFLE"] = "";
    if (hasQuadrupoles)
        defines["INCLUDE_QUADRUPOLES"] = "";
    addAmoebaDirectDebugDefines(defines);
    defines["TILE_SIZE"] = cc.intToString(ComputeContext::TileSize);
    int numExclusionTiles = tilesWithExclusions.size();
    defines["NUM_TILES_WITH_EXCLUSIONS"] = cc.intToString(numExclusionTiles);
    int numContexts = cc.getNumContexts();
    int startExclusionIndex = cc.getContextIndex()*numExclusionTiles/numContexts;
    int endExclusionIndex = (cc.getContextIndex()+1)*numExclusionTiles/numContexts;
    defines["FIRST_EXCLUSION_TILE"] = cc.intToString(startExclusionIndex);
    defines["LAST_EXCLUSION_TILE"] = cc.intToString(endExclusionIndex);
    maxExtrapolationOrder = force.getExtrapolationCoefficients().size();
    defines["MAX_EXTRAPOLATION_ORDER"] = cc.intToString(maxExtrapolationOrder);
    stringstream coefficients;
    for (int i = 0; i < maxExtrapolationOrder; i++) {
        if (i > 0)
            coefficients << ",";
        double sum = 0;
        for (int j = i; j < maxExtrapolationOrder; j++)
            sum += force.getExtrapolationCoefficients()[j];
        coefficients << cc.doubleToString(sum);
    }
    defines["EXTRAPOLATION_COEFFICIENTS_SUM"] = coefficients.str();
    if (usePME) {
        int nx, ny, nz;
        force.getPMEParameters(pmeAlpha, nx, ny, nz);
        if (useESP && (pmeAlpha != 0 || nx != 0 || ny != 0 || nz != 0))
            throw OpenMMException("AmoebaMultipoleForce: explicit PME parameters cannot be used with the ESP reciprocal-space kernel");
        if (nx == 0 || pmeAlpha == 0) {
            NonbondedForce nb;
            nb.setEwaldErrorTolerance(force.getEwaldErrorTolerance());
            nb.setCutoffDistance(force.getCutoffDistance());
            int tmpGridX, tmpGridY, tmpGridZ;
            NonbondedForceImpl::calcPMEParameters(system, nb, pmeAlpha, tmpGridX, tmpGridY, tmpGridZ, false);
            companionPmeGridX = cc.findLegalFFTDimension(tmpGridX);
            companionPmeGridY = cc.findLegalFFTDimension(tmpGridY);
            companionPmeGridZ = cc.findLegalFFTDimension(tmpGridZ);
            if (c3) {
                const int grid = c3->grid;
                if (cc.findLegalFFTDimension(grid) != grid)
                    throw OpenMMException("AMOEBA C3: requested grid is not a legal FFT dimension");
                Vec3 a, b, c;
                system.getDefaultPeriodicBoxVectors(a, b, c);
                const double rayleighGrid = c3->source->reciprocalCut/(M_PI*cutoffDistance);
                if (rayleighGrid*sqrt(a.dot(a)) > grid || rayleighGrid*sqrt(b.dot(b)) > grid ||
                        rayleighGrid*sqrt(c.dot(c)) > grid)
                    throw OpenMMException("AMOEBA C3: grid does not cover the retained Fourier modes");
                gridSizeX = gridSizeY = gridSizeZ = grid;
            }
            else if (useESP) {
                const double c = pswf::get_prolate_c(force.getEwaldErrorTolerance());
                const double spacing = M_PI*force.getCutoffDistance()/c;
                const int minGrid = 2*pswf::select_amoeba_esp_order_from_tolerance(force.getEwaldErrorTolerance());
                Vec3 a, b, cvec;
                system.getDefaultPeriodicBoxVectors(a, b, cvec);
                // A plane wave of wavenumber k has k.v/(2 pi) cycles along the cell vector v, so resolving the band |k| <= c/rc
                // needs N >= |v|/spacing along each vector; the diagonal component under-resolves tilted (triclinic) cells.
                gridSizeX = cc.findLegalFFTDimension(max((int) ceil(sqrt(a.dot(a))/spacing), minGrid));
                gridSizeY = cc.findLegalFFTDimension(max((int) ceil(sqrt(b.dot(b))/spacing), minGrid));
                gridSizeZ = cc.findLegalFFTDimension(max((int) ceil(sqrt(cvec.dot(cvec))/spacing), minGrid));
            }
            else {
                gridSizeX = companionPmeGridX;
                gridSizeY = companionPmeGridY;
                gridSizeZ = companionPmeGridZ;
            }
        }
        else {
            companionPmeGridX = cc.findLegalFFTDimension(nx);
            companionPmeGridY = cc.findLegalFFTDimension(ny);
            companionPmeGridZ = cc.findLegalFFTDimension(nz);
            gridSizeX = companionPmeGridX;
            gridSizeY = companionPmeGridY;
            gridSizeZ = companionPmeGridZ;
        }
        if (useESP && shouldLogAmoebaEspParams()) {
            const double tol = force.getEwaldErrorTolerance();
            const double cutoff = force.getCutoffDistance();
            const double c = pswf::get_prolate_c(tol);
            const double spacing = M_PI*cutoff/c;
            std::cerr << "[AMOEBA_ESP_PARAMS]"
                      << " tol=" << tol
                      << " cutoff_nm=" << cutoff
                      << " P=" << espOrder
                      << " c=" << c
                      << " spacing_nm=" << spacing
                      << " grid=" << gridSizeX << "x" << gridSizeY << "x" << gridSizeZ
                      << " pme_companion_grid=" << companionPmeGridX << "x" << companionPmeGridY << "x" << companionPmeGridZ
                      << " pme_alpha=" << pmeAlpha
                      << " spread_poly_order=" << espSpreadPolyOrder
                      << " spread_der_poly_order=" << espSpreadDerPolyOrder
                      << " split_cheb_order=" << espSplitChebOrder
                      << std::endl;
        }
        defines["EWALD_ALPHA"] = cc.doubleToString(pmeAlpha);
        defines["SQRT_PI"] = cc.doubleToString(sqrt(M_PI));
        defines["USE_EWALD"] = "";
        defines["USE_CUTOFF"] = "";
        defines["USE_PERIODIC"] = "";
        defines["CUTOFF_SQUARED"] = cc.doubleToString(force.getCutoffDistance()*force.getCutoffDistance());
    }
    if (gk != NULL) {
        defines["USE_GK"] = "";
        defines["GK_C"] = cc.doubleToString(2.455);
        double solventDielectric = gk->getSolventDielectric();
        defines["GK_FC"] = cc.doubleToString(1*(1-solventDielectric)/(0+1*solventDielectric));
        defines["GK_FD"] = cc.doubleToString(2*(1-solventDielectric)/(1+2*solventDielectric));
        defines["GK_FQ"] = cc.doubleToString(3*(1-solventDielectric)/(2+3*solventDielectric));
        fixedThreadMemory += 4*elementSize;
        inducedThreadMemory += 13*elementSize;
        if (polarizationType == AmoebaMultipoleForce::Mutual) {
            prevDipolesGk.initialize(cc, 3*numMultipoles*MaxPrevDIISDipoles, elementSize, "prevDipolesGk");
            prevDipolesGkPolar.initialize(cc, 3*numMultipoles*MaxPrevDIISDipoles, elementSize, "prevDipolesGkPolar");
        }
        else if (polarizationType == AmoebaMultipoleForce::Extrapolated) {
            inducedThreadMemory += 12*elementSize;
            int numOrders = force.getExtrapolationCoefficients().size();
            extrapolatedDipoleGk.initialize(cc, 3*numMultipoles*numOrders, elementSize, "extrapolatedDipoleGk");
            extrapolatedDipoleGkPolar.initialize(cc, 3*numMultipoles*numOrders, elementSize, "extrapolatedDipoleGkPolar");
            inducedDipoleFieldGradientGk.initialize(cc, 6*paddedNumAtoms, sizeof(long long), "inducedDipoleFieldGradientGk");
            inducedDipoleFieldGradientGkPolar.initialize(cc, 6*paddedNumAtoms, sizeof(long long), "inducedDipoleFieldGradientGkPolar");
            extrapolatedDipoleFieldGradientGk.initialize(cc, 6*paddedNumAtoms*(numOrders-1), elementSize, "extrapolatedDipoleFieldGradientGk");
            extrapolatedDipoleFieldGradientGkPolar.initialize(cc, 6*paddedNumAtoms*(numOrders-1), elementSize, "extrapolatedDipoleFieldGradientGkPolar");
        }
    }
    const size_t espIterSpreadBinCount = (((size_t) gridSizeX+1)/2)*(((size_t) gridSizeY+1)/2)*(((size_t) gridSizeZ+1)/2);
    // The one-bin-per-block binned spread cannot rely on the normal capped
    // launch unless the cap covers every bin. Larger grids use the cached
    // spread path.
    if (mixed4 || (useEspBinnedIterSpread && espIterSpreadBinCount > (size_t) cc.getNumThreadBlocks()))
        useEspBinnedIterSpread = false;
    if (useEspBinnedIterSpread) {
        const size_t iterSpreadBinBlockCount = (espIterSpreadBinCount+255)/256;
        espIterSpreadBinCounts.initialize(cc, espIterSpreadBinCount, sizeof(int), "espIterSpreadBinCounts");
        espIterSpreadBinOffsets.initialize(cc, espIterSpreadBinCount+1, sizeof(int), "espIterSpreadBinOffsets");
        espIterSpreadBinBlockOffsets.initialize(cc, iterSpreadBinBlockCount, sizeof(int), "espIterSpreadBinBlockOffsets");
        espIterSpreadBinAtoms.initialize(cc, (size_t) cc.getNumAtoms(), sizeof(int), "espIterSpreadBinAtoms");
        espIterSpreadActiveBinCount.initialize(cc, 1, sizeof(int), "espIterSpreadActiveBinCount");
        espIterSpreadActiveBins.initialize(cc, espIterSpreadBinCount, sizeof(int), "espIterSpreadActiveBins");
    }
    NonbondedUtilities& nb = cc.getNonbondedUtilities();
    int maxThreads = max(32, nb.getForceThreadBlockSize());
    fixedFieldThreads = min(maxThreads, cc.computeThreadBlockSize(fixedThreadMemory));
    inducedFieldThreads = min(maxThreads, cc.computeThreadBlockSize(inducedThreadMemory));
    ComputeProgram program = cc.compileProgram(CommonAmoebaKernelSources::multipoles, defines);
    computeMomentsKernel = program->createKernel("computeLabFrameMoments");
    computeMomentsKernel->addArg(cc.getPosq());
    computeMomentsKernel->addArg(multipoleParticles);
    computeMomentsKernel->addArg(localDipoles);
    computeMomentsKernel->addArg(localQuadrupoles);
    computeMomentsKernel->addArg(labDipoles);
    computeMomentsKernel->addArg(labQuadrupoles);
    computeMomentsKernel->addArg(sphericalDipoles);
    computeMomentsKernel->addArg(sphericalQuadrupoles);
    recordInducedDipolesKernel = program->createKernel("recordInducedDipoles");
    recordInducedDipolesKernel->addArg(field);
    recordInducedDipolesKernel->addArg(fieldPolar);
    if (gk != NULL)
        for (int i = 0; i < 3; i++)
            recordInducedDipolesKernel->addArg();
    recordInducedDipolesKernel->addArg(inducedDipole);
    recordInducedDipolesKernel->addArg(inducedDipolePolar);
    recordInducedDipolesKernel->addArg(polarizability);
    mapTorqueKernel = program->createKernel("mapTorqueToForce");
    mapTorqueKernel->addArg(cc.getLongForceBuffer());
    mapTorqueKernel->addArg(torque);
    mapTorqueKernel->addArg(cc.getPosq());
    mapTorqueKernel->addArg(multipoleParticles);
    computePotentialKernel = program->createKernel("computePotentialAtPoints");
    computePotentialKernel->addArg(cc.getPosq());
    computePotentialKernel->addArg(labDipoles);
    computePotentialKernel->addArg(labQuadrupoles);
    computePotentialKernel->addArg(inducedDipole);
    for (int i = 0; i < 8; i++)
        computePotentialKernel->addArg();
    defines["THREAD_BLOCK_SIZE"] = cc.intToString(fixedFieldThreads);
    program = cc.compileProgram(analyticCoulombSource+CommonAmoebaKernelSources::multipoleFixedField, defines);
    computeFixedFieldKernel = program->createKernel("computeFixedField");
    computeFixedFieldKernel->addArg(field);
    computeFixedFieldKernel->addArg(fieldPolar);
    computeFixedFieldKernel->addArg(cc.getPosq());
    computeFixedFieldKernel->addArg(covalentFlags);
    computeFixedFieldKernel->addArg(polarizationGroupFlags);
    computeFixedFieldKernel->addArg(nb.getExclusionTiles());
    computeFixedFieldKernel->addArg();
    computeFixedFieldKernel->addArg();
    if (gk != NULL) {
        computeFixedFieldKernel->addArg();
        computeFixedFieldKernel->addArg();
    }
    else if (usePME) {
        computeFixedFieldKernel->addArg(nb.getInteractingTiles());
        computeFixedFieldKernel->addArg(nb.getInteractionCount());
        for (int i = 0; i < 6; i++)
            computeFixedFieldKernel->addArg();
        computeFixedFieldKernel->addArg(nb.getBlockCenters());
        computeFixedFieldKernel->addArg(nb.getInteractingAtoms());
    }
    computeFixedFieldKernel->addArg(labDipoles);
    computeFixedFieldKernel->addArg(labQuadrupoles);
    computeFixedFieldKernel->addArg(dampingAndThole);
    if (useESP) {
        computeFixedFieldKernel->addArg(espBn1ScaleTable);
        computeFixedFieldKernel->addArg(espBn2ScaleTable);
        computeFixedFieldKernel->addArg(espBn3ScaleTable);
        if (useEspDirectPolyBn123) {
            if (useEspDirectPolyPackedBn123)
                computeFixedFieldKernel->addArg(espBn123DirectPolyPackedCoeffs);
            else {
                computeFixedFieldKernel->addArg(espBn1DirectPolyCoeffs);
                computeFixedFieldKernel->addArg(espBn2DirectPolyCoeffs);
                computeFixedFieldKernel->addArg(espBn3DirectPolyCoeffs);
            }
        }
    }
    if (polarizationType != AmoebaMultipoleForce::Direct) {
        defines["THREAD_BLOCK_SIZE"] = cc.intToString(inducedFieldThreads);
        defines["MAX_PREV_DIIS_DIPOLES"] = cc.intToString(MaxPrevDIISDipoles);
        defines["MAX_DIIS_BUILD_BLOCKS_PER_ELEMENT"] = cc.intToString(MaxDiisBuildBlocksPerElement);
        if (useEspPackedBn123ScaleTable)
            defines["AMOEBA_ESP_PACKED_BN123_TABLE"] = "1";
        else
            defines.erase("AMOEBA_ESP_PACKED_BN123_TABLE");
        program = cc.compileProgram(analyticCoulombSource+CommonAmoebaKernelSources::multipoleInducedField, defines);
        computeInducedFieldKernel = program->createKernel("computeInducedField");
        computeInducedFieldKernel->addArg(inducedField);
        computeInducedFieldKernel->addArg(inducedFieldPolar);
        computeInducedFieldKernel->addArg(cc.getPosq());
        computeInducedFieldKernel->addArg(nb.getExclusionTiles());
        computeInducedFieldKernel->addArg(inducedDipole);
        computeInducedFieldKernel->addArg(inducedDipolePolar);
        computeInducedFieldKernel->addArg();
        computeInducedFieldKernel->addArg();
        if (usePME) {
            computeInducedFieldKernel->addArg(nb.getInteractingTiles());
            computeInducedFieldKernel->addArg(nb.getInteractionCount());
            for (int i = 0; i < 6; i++)
                computeInducedFieldKernel->addArg();
            computeInducedFieldKernel->addArg(nb.getBlockCenters());
            computeInducedFieldKernel->addArg(nb.getInteractingAtoms());
        }
        if (gk != NULL) {
            for (int i = 0; i < 5; i++)
                computeInducedFieldKernel->addArg();
        }
        if (polarizationType == AmoebaMultipoleForce::Extrapolated) {
            computeInducedFieldKernel->addArg(inducedDipoleFieldGradient);
            computeInducedFieldKernel->addArg(inducedDipoleFieldGradientPolar);
            if (gk != NULL) {
                computeInducedFieldKernel->addArg(inducedDipoleFieldGradientGk);
                computeInducedFieldKernel->addArg(inducedDipoleFieldGradientGkPolar);
            }
        }
        computeInducedFieldKernel->addArg(dampingAndThole);
        if (useESP) {
            if (useEspPackedBn123ScaleTable)
                computeInducedFieldKernel->addArg(espBn123ScaleTable);
            else {
                computeInducedFieldKernel->addArg(espBn1ScaleTable);
                computeInducedFieldKernel->addArg(espBn2ScaleTable);
                computeInducedFieldKernel->addArg(espBn3ScaleTable);
            }
            if (useEspDirectPolyBn123) {
                if (useEspDirectPolyPackedBn123)
                    computeInducedFieldKernel->addArg(espBn123DirectPolyPackedCoeffs);
                else {
                    computeInducedFieldKernel->addArg(espBn1DirectPolyCoeffs);
                    computeInducedFieldKernel->addArg(espBn2DirectPolyCoeffs);
                    computeInducedFieldKernel->addArg(espBn3DirectPolyCoeffs);
                }
            }
        }
        if (polarizationType == AmoebaMultipoleForce::Mutual) {
            updateInducedFieldKernel = program->createKernel("updateInducedFieldByDIIS");
            for (int i = 0; i < 4; i++)
                updateInducedFieldKernel->addArg();
            updateInducedFieldKernel->addArg(diisCoefficients);
            updateInducedFieldKernel->addArg();
            recordDIISDipolesKernel = program->createKernel("recordInducedDipolesForDIIS");
            recordDIISDipolesKernel->addArg(field);
            recordDIISDipolesKernel->addArg(fieldPolar);
            recordDIISDipolesKernel->addArg(polarizability);
            recordDIISDipolesKernel->addArg(inducedDipoleErrors);
            recordDIISDipolesKernel->addArg(prevErrors);
            recordDIISDipolesKernel->addArg(diisMatrix);
            for (int i = 0; i < 9; i++)
                recordDIISDipolesKernel->addArg();
            buildMatrixKernel = program->createKernel("computeDIISMatrixPartials");
            buildMatrixKernel->addArg(prevErrors);
            buildMatrixKernel->addArg();
            buildMatrixKernel->addArg();
            buildMatrixKernel->addArg(diisMatrixPartials);
            reduceMatrixKernel = program->createKernel("reduceDIISMatrixPartials");
            reduceMatrixKernel->addArg(diisMatrixPartials);
            reduceMatrixKernel->addArg();
            reduceMatrixKernel->addArg();
            reduceMatrixKernel->addArg(diisMatrix);
            solveMatrixKernel = program->createKernel("solveDIISMatrix");
            solveMatrixKernel->addArg();
            solveMatrixKernel->addArg(diisMatrix);
            solveMatrixKernel->addArg(diisCoefficients);
        }
        if (polarizationType == AmoebaMultipoleForce::Extrapolated) {
            initExtrapolatedKernel = program->createKernel("initExtrapolatedDipoles");
            initExtrapolatedKernel->addArg(inducedDipole);
            initExtrapolatedKernel->addArg(extrapolatedDipole);
            initExtrapolatedKernel->addArg(inducedDipolePolar);
            initExtrapolatedKernel->addArg(extrapolatedDipolePolar);
            initExtrapolatedKernel->addArg(inducedDipoleFieldGradient);
            initExtrapolatedKernel->addArg(inducedDipoleFieldGradientPolar);
            if (gk != NULL) {
                initExtrapolatedKernel->addArg();
                initExtrapolatedKernel->addArg();
                initExtrapolatedKernel->addArg(extrapolatedDipoleGk);
                initExtrapolatedKernel->addArg(extrapolatedDipoleGkPolar);
                initExtrapolatedKernel->addArg(inducedDipoleFieldGradientGk);
                initExtrapolatedKernel->addArg(inducedDipoleFieldGradientGkPolar);
            }
            iterateExtrapolatedKernel = program->createKernel("iterateExtrapolatedDipoles");
            iterateExtrapolatedKernel->addArg();
            iterateExtrapolatedKernel->addArg(inducedDipole);
            iterateExtrapolatedKernel->addArg(extrapolatedDipole);
            iterateExtrapolatedKernel->addArg(inducedField);
            iterateExtrapolatedKernel->addArg(inducedDipolePolar);
            iterateExtrapolatedKernel->addArg(extrapolatedDipolePolar);
            iterateExtrapolatedKernel->addArg(inducedFieldPolar);
            iterateExtrapolatedKernel->addArg(inducedDipoleFieldGradient);
            iterateExtrapolatedKernel->addArg(inducedDipoleFieldGradientPolar);
            iterateExtrapolatedKernel->addArg(extrapolatedDipoleFieldGradient);
            iterateExtrapolatedKernel->addArg(extrapolatedDipoleFieldGradientPolar);
            if (gk != NULL) {
                iterateExtrapolatedKernel->addArg();
                iterateExtrapolatedKernel->addArg();
                iterateExtrapolatedKernel->addArg(extrapolatedDipoleGk);
                iterateExtrapolatedKernel->addArg(extrapolatedDipoleGkPolar);
                iterateExtrapolatedKernel->addArg(inducedDipoleFieldGradientGk);
                iterateExtrapolatedKernel->addArg(inducedDipoleFieldGradientGkPolar);
                iterateExtrapolatedKernel->addArg();
                iterateExtrapolatedKernel->addArg();
                iterateExtrapolatedKernel->addArg(extrapolatedDipoleFieldGradientGk);
                iterateExtrapolatedKernel->addArg(extrapolatedDipoleFieldGradientGkPolar);
            }
            iterateExtrapolatedKernel->addArg(polarizability);
            computeExtrapolatedKernel = program->createKernel("computeExtrapolatedDipoles");
            computeExtrapolatedKernel->addArg(inducedDipole);
            computeExtrapolatedKernel->addArg(extrapolatedDipole);
            computeExtrapolatedKernel->addArg(inducedDipolePolar);
            computeExtrapolatedKernel->addArg(extrapolatedDipolePolar);
            if (gk != NULL) {
                computeExtrapolatedKernel->addArg();
                computeExtrapolatedKernel->addArg();
                computeExtrapolatedKernel->addArg(extrapolatedDipoleGk);
                computeExtrapolatedKernel->addArg(extrapolatedDipoleGkPolar);
            }
            addExtrapolatedGradientKernel = program->createKernel("addExtrapolatedFieldGradientToForce");
            addExtrapolatedGradientKernel->addArg(cc.getLongForceBuffer());
            addExtrapolatedGradientKernel->addArg(extrapolatedDipole);
            addExtrapolatedGradientKernel->addArg(extrapolatedDipolePolar);
            addExtrapolatedGradientKernel->addArg(extrapolatedDipoleFieldGradient);
            addExtrapolatedGradientKernel->addArg(extrapolatedDipoleFieldGradientPolar);
            if (gk != NULL) {
                addExtrapolatedGradientKernel->addArg(extrapolatedDipoleGk);
                addExtrapolatedGradientKernel->addArg(extrapolatedDipoleGkPolar);
                addExtrapolatedGradientKernel->addArg(extrapolatedDipoleFieldGradientGk);
                addExtrapolatedGradientKernel->addArg(extrapolatedDipoleFieldGradientGkPolar);
            }
        }
    }
    stringstream electrostaticsSource;
    electrostaticsSource << analyticCoulombSource << CommonAmoebaKernelSources::sphericalMultipoles;
    if (usePME)
        electrostaticsSource << CommonAmoebaKernelSources::pmeMultipoleElectrostatics;
    else
        electrostaticsSource << CommonAmoebaKernelSources::multipoleElectrostatics;
    electrostaticsThreadMemory = 24*elementSize+3*sizeof(float)+3*sizeof(int)/(double) cc.TileSize;
    electrostaticsThreads = min(maxThreads, cc.computeThreadBlockSize(electrostaticsThreadMemory));
    defines["THREAD_BLOCK_SIZE"] = cc.intToString(electrostaticsThreads);
    program = cc.compileProgram(electrostaticsSource.str(), defines);
    electrostaticsKernel = program->createKernel("computeElectrostatics");
    electrostaticsKernel->addArg(cc.getLongForceBuffer());
    electrostaticsKernel->addArg(torque);
    electrostaticsKernel->addArg(cc.getEnergyBuffer());
    electrostaticsKernel->addArg(cc.getPosq());
    electrostaticsKernel->addArg(covalentFlags);
    electrostaticsKernel->addArg(polarizationGroupFlags);
    electrostaticsKernel->addArg(nb.getExclusionTiles());
    electrostaticsKernel->addArg();
    electrostaticsKernel->addArg();
    if (usePME) {
        electrostaticsKernel->addArg(nb.getInteractingTiles());
        electrostaticsKernel->addArg(nb.getInteractionCount());
        for (int i = 0; i < 6; i++)
            electrostaticsKernel->addArg();
        electrostaticsKernel->addArg(nb.getBlockCenters());
        electrostaticsKernel->addArg(nb.getInteractingAtoms());
    }
    electrostaticsKernel->addArg(sphericalDipoles);
    electrostaticsKernel->addArg(sphericalQuadrupoles);
    electrostaticsKernel->addArg(inducedDipole);
    electrostaticsKernel->addArg(inducedDipolePolar);
    electrostaticsKernel->addArg(dampingAndThole);
    if (useESP) {
        electrostaticsKernel->addArg(espBn0EnergyTable);
        electrostaticsKernel->addArg(espBn1ScaleTable);
        electrostaticsKernel->addArg(espBn2ScaleTable);
        electrostaticsKernel->addArg(espBn3ScaleTable);
        electrostaticsKernel->addArg(espBn4ScaleTable);
        electrostaticsKernel->addArg(espBn5ScaleTable);
        if (useEspDirectPolyBn123) {
            if (useEspDirectPolyPackedBn123)
                electrostaticsKernel->addArg(espBn123DirectPolyPackedCoeffs);
            else {
                electrostaticsKernel->addArg(espBn1DirectPolyCoeffs);
                electrostaticsKernel->addArg(espBn2DirectPolyCoeffs);
                electrostaticsKernel->addArg(espBn3DirectPolyCoeffs);
            }
        }
    }
    const int electrostaticsBaseDebugArgIndex = (usePME ? 24 : 14) + (useESP ? 6 + (useEspDirectPolyBn123 ? (useEspDirectPolyPackedBn123 ? 1 : 3) : 0) : 0);
    if (debugDirectDecompEnabled) {
        const int debugDirectElementSize = ((cc.getUseDoublePrecision() || cc.getUseMixedPrecision()) ? (int) sizeof(double) : (int) sizeof(float));
        electrostaticsDebugDirectDecompArgIndex = electrostaticsBaseDebugArgIndex;
        debugDirectEnergyDecomp.initialize(cc, NumDirectDecompChannels,
                debugDirectElementSize, "debugDirectEnergyDecomp");
        electrostaticsKernel->addArg(debugDirectEnergyDecomp);
    }
    if (debugDirectForceDecompEnabled) {
        electrostaticsDebugDirectForceDecompArgIndex = electrostaticsBaseDebugArgIndex + (debugDirectDecompEnabled ? 1 : 0);
        debugDirectForceDecomp.initialize(cc, 3*NumDirectDecompChannels*cc.getPaddedNumAtoms(),
                sizeof(unsigned long long), "debugDirectForceDecomp");
        electrostaticsKernel->addArg(debugDirectForceDecomp);
    }
    if (debugReciprocalQQDecompEnabled) {
        const int debugReciprocalQQElementSize = ((cc.getUseDoublePrecision() || cc.getUseMixedPrecision()) ? (int) sizeof(double) : (int) sizeof(float));
        debugReciprocalQQEnergy.initialize(cc, 2*cc.getPaddedNumAtoms(), debugReciprocalQQElementSize, "debugReciprocalQQEnergy");
    }

    // Set up PME.
    
    if (usePME) {
        // Create required data structures.

        int elementSize = (cc.getUseDoublePrecision() ? sizeof(double) : sizeof(float));
        useEspGromacsCachedSpread =
                ((useESP || ctrlSpline) && useEspInducedGeometryCache);
        useEspGromacsCachedFieldRecover = ((useESP || ctrlSpline) && useEspInducedGeometryCache &&
                polarizationType == AmoebaMultipoleForce::Mutual && !cc.getUseDoublePrecision() &&
                shouldUseAmoebaEspGromacsCachedFieldRecover());
        pmeGrid1.initialize(cc, gridSizeX*gridSizeY*gridSizeZ, 2*elementSize, "pmeGrid1");
        pmeGrid2.initialize(cc, gridSizeX*gridSizeY*gridSizeZ, 2*elementSize, "pmeGrid2");
        if (useESP)
            pmeGrid3.initialize(cc, gridSizeX*gridSizeY*gridSizeZ, 2*elementSize, "pmeGrid3");
        if (useFixedPointChargeSpreading()) {
            pmeGridLong.initialize(cc, 2*gridSizeX*gridSizeY*gridSizeZ, sizeof(long long), "pmeGridLong");
            cc.addAutoclearBuffer(pmeGridLong);
        }
        else
            cc.addAutoclearBuffer(pmeGrid1);
        pmeBsplineModuliX.initialize(cc, gridSizeX, elementSize, "pmeBsplineModuliX");
        pmeBsplineModuliY.initialize(cc, gridSizeY, elementSize, "pmeBsplineModuliY");
        pmeBsplineModuliZ.initialize(cc, gridSizeZ, elementSize, "pmeBsplineModuliZ");
        if (useESP) {
            espInvModuliX.initialize(cc, gridSizeX, sizeof(float), "espInvModuliX");
            espInvModuliY.initialize(cc, gridSizeY, sizeof(float), "espInvModuliY");
            espInvModuliZ.initialize(cc, gridSizeZ, sizeof(float), "espInvModuliZ");
            const int spreadLanes = espOrder*(c3 ? c3->source->subcells : 1);
            espSpreadCoeffs.initialize(cc, spreadLanes*espSpreadPolyOrder, sizeof(float), "espSpreadCoeffs");
            espSpreadDerCoeffs.initialize(cc, spreadLanes*espSpreadDerPolyOrder, sizeof(float), "espSpreadDerCoeffs");
            espSpreadDer2Coeffs.initialize(cc, spreadLanes*espSpreadDer2PolyOrder, sizeof(float), "espSpreadDer2Coeffs");
            espSpreadDer3Coeffs.initialize(cc, spreadLanes*espSpreadDer3PolyOrder, sizeof(float), "espSpreadDer3Coeffs");
            espSplitChebCoeffs.initialize(cc, espSplitChebOrder, sizeof(float), "espSplitChebCoeffs");
        }
            if (useEspInducedGeometryCache) {
                inducedGridIndexCache.initialize<mm_int4>(cc, numMultipoles, "inducedGridIndexCache");
                inducedThetaCache1.initialize(cc, numMultipoles*espOrder, 4*elementSize, "inducedThetaCache1");
                inducedThetaCache2.initialize(cc, numMultipoles*espOrder, 4*elementSize, "inducedThetaCache2");
                inducedThetaCache3.initialize(cc, numMultipoles*espOrder, 4*elementSize, "inducedThetaCache3");
            }
        pmePhi.initialize(cc, 20*numMultipoles, elementSize, "pmePhi");
        pmePhid.initialize(cc, 10*numMultipoles, elementSize, "pmePhid");
        pmePhip.initialize(cc, 10*numMultipoles, elementSize, "pmePhip");
        pmePhidp.initialize(cc, 20*numMultipoles, elementSize, "pmePhidp");
        pmeCphi.initialize(cc, 10*numMultipoles, elementSize, "pmeCphi");
        fft = cc.createFFT(gridSizeX, gridSizeY, gridSizeZ, false);

        // Create the PME kernels.

        map<string, string> pmeDefines;
        pmeDefines["EWALD_ALPHA"] = cc.doubleToString(pmeAlpha);
        if (useESP) {
            if (!haveEspCoeffs)
                throw OpenMMException("Internal error: ESP coefficients were not initialized for Amoeba ESP backend.");
            double espSelfQuadDiagEnergyScale = getAmoebaEspSelfQuadrupoleDiagonalEnergyMultiplier()*(-espCoeffs.quadrupole_far_field_B0)/pow(force.getCutoffDistance(), 5);
            double espSelfQuadDiagFieldScale = getAmoebaEspSelfQuadrupoleDiagonalFieldMultiplier()*(-2.0*espCoeffs.quadrupole_far_field_B0)/pow(force.getCutoffDistance(), 5);
            double espSelfQuadMixedEnergyScale = getAmoebaEspSelfQuadrupoleMixedEnergyMultiplier()*(-espCoeffs.quadrupole_far_field_B0)/pow(force.getCutoffDistance(), 5);
            double espSelfQuadMixedFieldScale = getAmoebaEspSelfQuadrupoleMixedFieldMultiplier()*(-2.0*espCoeffs.quadrupole_far_field_B0)/pow(force.getCutoffDistance(), 5);
            const double espSelfDipoleEnergyScale = getAmoebaEspSelfDipoleEnergyMultiplier()*(0.5*espCoeffs.dipole_far_field_A0)/pow(force.getCutoffDistance(), 3);
            const double espSelfDipoleFieldScale = getAmoebaEspSelfDipoleFieldMultiplier()*(-espCoeffs.dipole_far_field_A0)/pow(force.getCutoffDistance(), 3);
            this->espSelfDipoleEnergyScale = espSelfDipoleEnergyScale;
            this->espSelfDipoleFieldScale = espSelfDipoleFieldScale;
            this->espSelfQuadDiagEnergyScale = espSelfQuadDiagEnergyScale;
            this->espSelfQuadMixedEnergyScale = espSelfQuadMixedEnergyScale;
            this->espSelfQuadDiagFieldScale = espSelfQuadDiagFieldScale;
            this->espSelfQuadMixedFieldScale = espSelfQuadMixedFieldScale;
            pmeDefines["USE_ESP"] = "1";
            pmeDefines["ESP_POLY_ORDER"] = cc.intToString(espSpreadPolyOrder);
            pmeDefines["ESP_DER_POLY_ORDER"] = cc.intToString(espSpreadDerPolyOrder);
            pmeDefines["ESP_DER2_POLY_ORDER"] = cc.intToString(espSpreadDer2PolyOrder);
            pmeDefines["ESP_DER3_POLY_ORDER"] = cc.intToString(espSpreadDer3PolyOrder);
            pmeDefines["ESP_CHEB_ORDER"] = cc.intToString(espSplitChebOrder);
            pmeDefines["ESP_ARG_SCALE"] = cc.doubleToString(espArgScale);
            if (c3)
                pmeDefines["AMOEBA_ESP_C3_SUBCELLS"] = cc.intToString(c3->source->subcells);
            pmeDefines["ESP_SELF_CHARGE_SCALE"] = cc.doubleToString(getAmoebaEspSelfChargeMultiplier()*espCoeffs.psi0/(2.0*espCoeffs.c0*force.getCutoffDistance()));
            pmeDefines["ESP_SELF_DIPOLE_FIELD_SCALE"] = cc.doubleToString(espSelfDipoleFieldScale);
            pmeDefines["ESP_SELF_DIPOLE_ENERGY_SCALE"] = cc.doubleToString(espSelfDipoleEnergyScale);
            pmeDefines["ESP_SELF_QUAD_ENERGY_SCALE"] = cc.doubleToString(getAmoebaEspSelfQuadrupoleEnergyMultiplier()*(-espCoeffs.quadrupole_far_field_B0)/pow(force.getCutoffDistance(), 5));
            pmeDefines["ESP_SELF_QUAD_FIELD_SCALE"] = cc.doubleToString(getAmoebaEspSelfQuadrupoleFieldMultiplier()*(-2.0*espCoeffs.quadrupole_far_field_B0)/pow(force.getCutoffDistance(), 5));
            pmeDefines["ESP_SELF_QUAD_DIAG_ENERGY_SCALE"] = cc.doubleToString(espSelfQuadDiagEnergyScale);
            pmeDefines["ESP_SELF_QUAD_MIXED_ENERGY_SCALE"] = cc.doubleToString(espSelfQuadMixedEnergyScale);
            pmeDefines["ESP_SELF_QUAD_DIAG_FIELD_SCALE"] = cc.doubleToString(espSelfQuadDiagFieldScale);
            pmeDefines["ESP_SELF_QUAD_MIXED_FIELD_SCALE"] = cc.doubleToString(espSelfQuadMixedFieldScale);
            if (shouldSkipAmoebaEspSelfTerms())
                pmeDefines["AMOEBA_ESP_SKIP_SELF"] = "";
            if (shouldUseAmoebaEspUnitcellDerivs())
                pmeDefines["AMOEBA_ESP_UNITCELL_DERIVS"] = "";
            if (shouldUseAmoebaEspGridTargetDerivs())
                pmeDefines["AMOEBA_ESP_GRID_TARGET_DERIVS"] = "";
            if (shouldUseAmoebaEspGridSourceDerivs())
                pmeDefines["AMOEBA_ESP_GRID_SOURCE_DERIVS"] = "";
            if (shouldUseAmoebaEspGridContractionDerivs())
                pmeDefines["AMOEBA_ESP_GRID_CONTRACTION_DERIVS"] = "";
            if (shouldUseAmoebaEspGridForceMultipoles())
                pmeDefines["AMOEBA_ESP_GRID_FORCE_MULTIPOLES"] = "";
            if (shouldUseAmoebaEspQuadForceDerivAlt())
                pmeDefines["AMOEBA_ESP_QUAD_FORCE_DERIV_ALT"] = "";
            if (shouldUseAmoebaEspGatherReverseY())
                pmeDefines["AMOEBA_ESP_GATHER_REVERSE_Y"] = "";
            if (shouldUseAmoebaEspGatherFlipY())
                pmeDefines["AMOEBA_ESP_GATHER_FLIP_Y"] = "";
            if (shouldUseAmoebaEspUnitcellThetaSource())
                pmeDefines["AMOEBA_ESP_UNITCELL_THETA_SOURCE"] = "";
            if (shouldUseAmoebaEspUnitcellThetaTarget())
                pmeDefines["AMOEBA_ESP_UNITCELL_THETA_TARGET"] = "";
            if (shouldUseAmoebaEspUnitcellThetaTargetRelative())
                pmeDefines["AMOEBA_ESP_UNITCELL_THETA_TARGET_RELATIVE"] = "";
            if (shouldUseAmoebaEspUnitcellThetaTargetD2())
                pmeDefines["AMOEBA_ESP_UNITCELL_THETA_TARGET_D2"] = "";
            if (shouldUseAmoebaEspUnitcellThetaTargetD3())
                pmeDefines["AMOEBA_ESP_UNITCELL_THETA_TARGET_D3"] = "";
            if (shouldUseAmoebaEspSourceQuadPi2())
                pmeDefines["AMOEBA_ESP_SOURCE_QUAD_PI2"] = "";
            if (shouldUseAmoebaEspSourceQuadGrid())
                pmeDefines["AMOEBA_ESP_SOURCE_QUAD_GRID"] = "";
            if (shouldUseAmoebaEspBsplineBasis())
                pmeDefines["AMOEBA_ESP_BSPLINE_BASIS"] = "";
            if (shouldDebugKeepAmoebaEspQuadDiagOnly() && !shouldDebugKeepAmoebaEspQuadMixedOnly())
                pmeDefines["AMOEBA_ESP_DEBUG_KEEP_QUAD_DIAG_ONLY"] = "";
            if (shouldDebugKeepAmoebaEspQuadMixedOnly() && !shouldDebugKeepAmoebaEspQuadDiagOnly())
                pmeDefines["AMOEBA_ESP_DEBUG_KEEP_QUAD_MIXED_ONLY"] = "";
            if (shouldUseAmoebaEspQuadrupoleCartesianContraction())
                pmeDefines["AMOEBA_ESP_QUAD_CART_CONTRACTION"] = "";
        }
        const int gromacsCachedAtomsPerBlock = DefaultAmoebaEspGromacsCachedAtomsPerBlock;
        if (gromacsCachedAtomsPerBlock <= 0)
            throw OpenMMException("AMOEBA ESP cached spread atoms-per-block must be positive");
        const int gromacsCachedThreadsPerAtom = ((useESP || ctrlSpline) && espOrder == 5 ? 32 : (useESP ? espOrder : PmeOrder));
        if (gromacsCachedAtomsPerBlock*gromacsCachedThreadsPerAtom > 1024)
            throw OpenMMException("AMOEBA ESP cached spread produces a CUDA block larger than 1024 threads");
        const int gromacsCachedFieldAtomsPerBlock = DefaultAmoebaEspGromacsCachedFieldAtomsPerBlock;
        if (gromacsCachedFieldAtomsPerBlock <= 0)
            throw OpenMMException("AMOEBA ESP cached field recovery atoms-per-block must be positive");
        if (gromacsCachedFieldAtomsPerBlock*(useESP ? espOrder : PmeOrder) > 1024)
            throw OpenMMException("AMOEBA ESP cached field recovery produces a CUDA block larger than 1024 threads");
        pmeDefines["PME_ORDER"] = cc.intToString(useESP ? espOrder : PmeOrder);
        if (useESP) {
            const int binnedIterSpreadBlockSize = getAmoebaEspBinnedIterSpreadBlockSize(espOrder);
            if (binnedIterSpreadBlockSize > 0)
                pmeDefines["ESP_ITER_SPREAD_BIN_BLOCK_SIZE"] = cc.intToString(binnedIterSpreadBlockSize);
        }
        pmeDefines["AMOEBA_ESP_GROMACS_CACHED_ATOMS_PER_BLOCK"] = cc.intToString(gromacsCachedAtomsPerBlock);
        pmeDefines["AMOEBA_ESP_GROMACS_CACHED_FIELD_ATOMS_PER_BLOCK"] = cc.intToString(gromacsCachedFieldAtomsPerBlock);
        pmeDefines["NUM_ATOMS"] = cc.intToString(numMultipoles);
        pmeDefines["PADDED_NUM_ATOMS"] = cc.intToString(cc.getPaddedNumAtoms());
        pmeDefines["NUM_INDICES"] = "0";
        pmeDefines["EPSILON_FACTOR"] = cc.doubleToString(ONE_4PI_EPS0);
        pmeDefines["GRID_SIZE_X"] = cc.intToString(gridSizeX);
        pmeDefines["GRID_SIZE_Y"] = cc.intToString(gridSizeY);
        pmeDefines["GRID_SIZE_Z"] = cc.intToString(gridSizeZ);
        pmeDefines["M_PI"] = cc.doubleToString(M_PI);
        pmeDefines["SQRT_PI"] = cc.doubleToString(sqrt(M_PI));
        if (debugReciprocalQQDecompEnabled)
            pmeDefines["AMOEBA_DEBUG_PME_RECP_QQ_DECOMP"] = "";
        if (polarizationType == AmoebaMultipoleForce::Direct)
            pmeDefines["DIRECT_POLARIZATION"] = "";
        else if (polarizationType == AmoebaMultipoleForce::Mutual)
            pmeDefines["MUTUAL_POLARIZATION"] = "";
        else if (polarizationType == AmoebaMultipoleForce::Extrapolated)
            pmeDefines["EXTRAPOLATED_POLARIZATION"] = "";
        if (useFixedPointChargeSpreading())
            pmeDefines["USE_FIXED_POINT_CHARGE_SPREADING"] = "";
        if(ctrlSetting!='Z'){
            const int p=mixed4 ? 4 : 5;
            const bool c=useEspInducedGeometryCache;
            if(useEspBinnedIterSpread || (c && (!useEspGromacsCachedSpread ||
                !useEspGromacsCachedFieldRecover || !shouldUseAmoebaEspFusedIterativeField())) ||
                ctrlOmit && (!c || mixed4) || gridSizeX!=gridSizeY || gridSizeX!=gridSizeZ ||
                gridSizeX!=(useESP ? 90:84) || recipAtomStart || recipAtomCount!=numMultipoles)
                throw OpenMMException("C5 control requires single-device Mutual with expected thread layout");
            int lanes=c ? getAmoebaEspGromacsCachedLaunchInfo(recipAtomCount,ctrl32?5:p).threadsPerAtom:1;
            int recover=c ? getAmoebaEspGromacsCachedFieldLaunchInfo(recipAtomCount,p).threadsPerAtom:1;
            cerr << "C5_LAYOUT " << ctrlSetting << " " << p << " " << (int)c << " " << lanes << " " << recover << " " << (int)ctrlOmit << " " << (int)useEspBinnedIterSpread << endl;
        }
        if (ctrlSpline) {
            string code=CommonAmoebaKernelSources::multipolePme;
            code+=R"cached(
KERNEL void updateInducedReciprocalGeometryCache(GLOBAL const real4* RESTRICT posq,
        GLOBAL int4* RESTRICT gridIndexCache, GLOBAL real4* RESTRICT theta1Cache,
        GLOBAL real4* RESTRICT theta2Cache, GLOBAL real4* RESTRICT theta3Cache,
        real4 periodicBoxVecX, real4 periodicBoxVecY, real4 periodicBoxVecZ,
        real4 recipBoxVecX, real4 recipBoxVecY, real4 recipBoxVecZ) {
    real array[PME_ORDER*PME_ORDER];
    real4 theta1[PME_ORDER];
    real4 theta2[PME_ORDER];
    real4 theta3[PME_ORDER];
    for (int m = GLOBAL_ID; m < NUM_ATOMS; m += GLOBAL_SIZE) {
        real4 pos = posq[m];
        pos -= periodicBoxVecZ*floor(pos.z*recipBoxVecZ.z+0.5f);
        pos -= periodicBoxVecY*floor(pos.y*recipBoxVecY.z+0.5f);
        pos -= periodicBoxVecX*floor(pos.x*recipBoxVecX.z+0.5f);

        real w = pos.x*recipBoxVecX.x+pos.y*recipBoxVecY.x+pos.z*recipBoxVecZ.x;
        real fr = remainder(GRID_SIZE_X*(w-(int)(w+0.5f)+0.5f), GRID_SIZE_X);
        int ifr = (int) floor(fr);
        w = fr - ifr;
        int igrid1 = ifr-PME_ORDER+1;
        computeBSplinePoint(theta1, w, array);
        w = pos.y*recipBoxVecY.y+pos.z*recipBoxVecZ.y;
        fr = remainder(GRID_SIZE_Y*(w-(int)(w+0.5f)+0.5f), GRID_SIZE_Y);
        ifr = (int) floor(fr);
        w = fr - ifr;
        int igrid2 = ifr-PME_ORDER+1;
        computeBSplinePoint(theta2, w, array);
        w = pos.z*recipBoxVecZ.z;
        fr = remainder(GRID_SIZE_Z*(w-(int)(w+0.5f)+0.5f), GRID_SIZE_Z);
        ifr = (int) floor(fr);
        w = fr - ifr;
        int igrid3 = ifr-PME_ORDER+1;
        computeBSplinePoint(theta3, w, array);
        igrid1 += (igrid1 < 0 ? GRID_SIZE_X : 0);
        igrid2 += (igrid2 < 0 ? GRID_SIZE_Y : 0);
        igrid3 += (igrid3 < 0 ? GRID_SIZE_Z : 0);
        gridIndexCache[m] = make_int4(igrid1, igrid2, igrid3, 0);
        const int base = m*PME_ORDER;
        for (int i = 0; i < PME_ORDER; i++) {
            theta1Cache[base+i] = theta1[i];
            theta2Cache[base+i] = theta2[i];
            theta3Cache[base+i] = theta3[i];
        }
    }
}

#ifndef AMOEBA_ESP_GROMACS_CACHED_ATOMS_PER_BLOCK
#define AMOEBA_ESP_GROMACS_CACHED_ATOMS_PER_BLOCK 32
#endif
#ifndef AMOEBA_ESP_GROMACS_CACHED_FIELD_ATOMS_PER_BLOCK
#define AMOEBA_ESP_GROMACS_CACHED_FIELD_ATOMS_PER_BLOCK 8
#endif
KERNEL void gridSpreadInducedDipolesCached(GLOBAL const real* RESTRICT inducedDipole,
        GLOBAL const real* RESTRICT inducedDipolePolar, GLOBAL const int4* RESTRICT gridIndexCache,
        GLOBAL const real4* RESTRICT theta1Cache, GLOBAL const real4* RESTRICT theta2Cache,
        GLOBAL const real4* RESTRICT theta3Cache,
#ifdef USE_FIXED_POINT_CHARGE_SPREADING
        GLOBAL mm_ulong* RESTRICT pmeGrid,
#else
        GLOBAL real2* RESTRICT pmeGrid,
#endif
        real4 recipBoxVecX, real4 recipBoxVecY, real4 recipBoxVecZ, int atomStart, int atomCount) {
    LOCAL real cartToFrac[3][3];
    if (LOCAL_ID == 0) {
        cartToFrac[0][0] = GRID_SIZE_X*recipBoxVecX.x;
        cartToFrac[0][1] = GRID_SIZE_X*recipBoxVecY.x;
        cartToFrac[0][2] = GRID_SIZE_X*recipBoxVecZ.x;
        cartToFrac[1][0] = GRID_SIZE_Y*recipBoxVecX.y;
        cartToFrac[1][1] = GRID_SIZE_Y*recipBoxVecY.y;
        cartToFrac[1][2] = GRID_SIZE_Y*recipBoxVecZ.y;
        cartToFrac[2][0] = GRID_SIZE_Z*recipBoxVecX.z;
        cartToFrac[2][1] = GRID_SIZE_Z*recipBoxVecY.z;
        cartToFrac[2][2] = GRID_SIZE_Z*recipBoxVecZ.z;
    }
    SYNC_THREADS;

    const int atomEnd = atomStart+atomCount;
    for (int m = atomStart+GLOBAL_ID; m < atomEnd; m += GLOBAL_SIZE) {
        real3 cinducedDipole = make_real3(inducedDipole[3*m], inducedDipole[3*m+1], inducedDipole[3*m+2]);
        real3 finducedDipole = make_real3(cinducedDipole.x*cartToFrac[0][0] + cinducedDipole.y*cartToFrac[0][1] + cinducedDipole.z*cartToFrac[0][2],
                                          cinducedDipole.x*cartToFrac[1][0] + cinducedDipole.y*cartToFrac[1][1] + cinducedDipole.z*cartToFrac[1][2],
                                          cinducedDipole.x*cartToFrac[2][0] + cinducedDipole.y*cartToFrac[2][1] + cinducedDipole.z*cartToFrac[2][2]);
        real3 cinducedDipolePolar = make_real3(inducedDipolePolar[3*m], inducedDipolePolar[3*m+1], inducedDipolePolar[3*m+2]);
        real3 finducedDipolePolar = make_real3(cinducedDipolePolar.x*cartToFrac[0][0] + cinducedDipolePolar.y*cartToFrac[0][1] + cinducedDipolePolar.z*cartToFrac[0][2],
                                               cinducedDipolePolar.x*cartToFrac[1][0] + cinducedDipolePolar.y*cartToFrac[1][1] + cinducedDipolePolar.z*cartToFrac[1][2],
                                               cinducedDipolePolar.x*cartToFrac[2][0] + cinducedDipolePolar.y*cartToFrac[2][1] + cinducedDipolePolar.z*cartToFrac[2][2]);
        int4 grid = gridIndexCache[m];
        const int igrid1 = grid.x;
        const int igrid2 = grid.y;
        const int igrid3 = grid.z;
        const int base = m*PME_ORDER;
        for (int ix = 0; ix < PME_ORDER; ix++) {
            int xbase = igrid1+ix;
            xbase -= (xbase >= GRID_SIZE_X ? GRID_SIZE_X : 0);
            xbase = xbase*GRID_SIZE_Y*GRID_SIZE_Z;
            real4 thetaX = theta1Cache[base+
#ifdef AMOEBA_ESP_SPREAD_REVERSE_X
                PME_ORDER-1-ix
#else
                ix
#endif
            ];
            real2 t = make_real2(thetaX.x, thetaX.y);
#ifdef AMOEBA_ESP_SPREAD_FLIP_X
            t.y = -t.y;
#endif
            for (int iy = 0; iy < PME_ORDER; iy++) {
                int ybase = igrid2+iy;
                ybase -= (ybase >= GRID_SIZE_Y ? GRID_SIZE_Y : 0);
                ybase = xbase + ybase*GRID_SIZE_Z;
                real4 thetaY = theta2Cache[base+iy];
                real2 u = make_real2(thetaY.x, thetaY.y);
                real term01 = finducedDipole.y*t.x*u.y + finducedDipole.x*t.y*u.x;
                real term11 = finducedDipole.z*t.x*u.x;
                real term02 = finducedDipolePolar.y*t.x*u.y + finducedDipolePolar.x*t.y*u.x;
                real term12 = finducedDipolePolar.z*t.x*u.x;
                for (int iz = 0; iz < PME_ORDER; iz++) {
                    int zindex = igrid3+iz;
                    zindex -= (zindex >= GRID_SIZE_Z ? GRID_SIZE_Z : 0);
                    int index = ybase + zindex;
                    real4 thetaZ = theta3Cache[base+
#ifdef AMOEBA_ESP_SPREAD_REVERSE_Z
                        PME_ORDER-1-iz
#else
                        iz
#endif
                    ];
                    real2 v = make_real2(thetaZ.x, thetaZ.y);
#ifdef AMOEBA_ESP_SPREAD_FLIP_Z
                    v.y = -v.y;
#endif
                    real add1 = term01*v.x + term11*v.y;
                    real add2 = term02*v.x + term12*v.y;
#ifdef USE_FIXED_POINT_CHARGE_SPREADING
                    ATOMIC_ADD(&pmeGrid[2*index], (mm_ulong) realToFixedPoint(add1));
                    ATOMIC_ADD(&pmeGrid[2*index+1], (mm_ulong) realToFixedPoint(add2));
#else
                    ATOMIC_ADD(&pmeGrid[index].x, add1);
                    ATOMIC_ADD(&pmeGrid[index].y, add2);
#endif
                }
            }
        }
    }
}

// atomicAdd(float2*, float2) updates both packed grid channels with one atomic.  The overload exists only for sm_90
// and later, and only in the CUDA 12.1 and later compilers: NVRTC 11.8 and 12.0 also target sm_90 but reject the
// call, so the architecture alone does not decide.  NVRTC predefines __CUDACC_VER_MAJOR__ and __CUDACC_VER_MINOR__.
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900 && defined(__CUDACC_VER_MAJOR__) && defined(__CUDACC_VER_MINOR__)
#if __CUDACC_VER_MAJOR__ > 12 || (__CUDACC_VER_MAJOR__ == 12 && __CUDACC_VER_MINOR__ >= 1)
#define ESP_VECTOR_ATOMIC_ADD
#endif
#endif

// (E) Investigation note: this kernel is L2-bound (70.7% L2 throughput,
// WarpCyc/Iss = 86) due to atomicAdd contention on the global pmeGrid. A
// vkspread M3 style SMEM accumulator (each block owns a tile of grid cells,
// atomicAdds go to SMEM, flush to global once per block) would reduce L2
// pressure but requires:
//   1. block-to-tile assignment based on spatial binning of atoms
//   2. SMEM grid buffer sized to PME_ORDER^3 * blockTileVolume (PME_ORDER=5
//      ESP -> 125 cells per atom, blockTile ~10^3 atoms -> ~125 KB SMEM)
//   3. global flush kernel after spread
// Deferred: 1-2 day implementation; expected ~3-4% wall-clock win at 100k
// atoms (this kernel is 1.7-8% of GPU time depending on phase). See
// Reference: FINUFFT spreading methods research notes.
// section on M3 pattern for reference implementation.
KERNEL void gridSpreadInducedDipolesCachedGromacs(GLOBAL const real* RESTRICT inducedDipole,
        GLOBAL const real* RESTRICT inducedDipolePolar, GLOBAL const int4* RESTRICT gridIndexCache,
        GLOBAL const real4* RESTRICT theta1Cache, GLOBAL const real4* RESTRICT theta2Cache,
        GLOBAL const real4* RESTRICT theta3Cache,
#ifdef USE_FIXED_POINT_CHARGE_SPREADING
        GLOBAL mm_ulong* RESTRICT pmeGrid,
#else
        GLOBAL real2* RESTRICT pmeGrid,
#endif
        real4 recipBoxVecX, real4 recipBoxVecY, real4 recipBoxVecZ, int atomStart, int atomCount) {
    LOCAL real cartToFrac[3][3];
    LOCAL int sm_gridline[AMOEBA_ESP_GROMACS_CACHED_ATOMS_PER_BLOCK][3];
    LOCAL real2 sm_thetaX[AMOEBA_ESP_GROMACS_CACHED_ATOMS_PER_BLOCK][PME_ORDER];
    LOCAL real2 sm_thetaY[AMOEBA_ESP_GROMACS_CACHED_ATOMS_PER_BLOCK][PME_ORDER];
    LOCAL real2 sm_thetaZ[AMOEBA_ESP_GROMACS_CACHED_ATOMS_PER_BLOCK][PME_ORDER];
    LOCAL real3 sm_finduced[AMOEBA_ESP_GROMACS_CACHED_ATOMS_PER_BLOCK];
    LOCAL real3 sm_finducedPolar[AMOEBA_ESP_GROMACS_CACHED_ATOMS_PER_BLOCK];
#if PME_ORDER == 5
    const int threadsPerAtom = 32;
#else
    const int threadsPerAtom = PME_ORDER;
#endif
    const int atomsPerBlock = AMOEBA_ESP_GROMACS_CACHED_ATOMS_PER_BLOCK;
    const int atomSlot = LOCAL_ID/threadsPerAtom;
#if PME_ORDER == 5
    const int atomThread = LOCAL_ID & 31;
    const int iy = atomThread/PME_ORDER;
    const int iz = atomThread-iy*PME_ORDER;
#else
    const int iz = LOCAL_ID-atomSlot*threadsPerAtom;
#endif
    if (LOCAL_ID == 0) {
        cartToFrac[0][0] = GRID_SIZE_X*recipBoxVecX.x;
        cartToFrac[0][1] = GRID_SIZE_X*recipBoxVecY.x;
        cartToFrac[0][2] = GRID_SIZE_X*recipBoxVecZ.x;
        cartToFrac[1][0] = GRID_SIZE_Y*recipBoxVecX.y;
        cartToFrac[1][1] = GRID_SIZE_Y*recipBoxVecY.y;
        cartToFrac[1][2] = GRID_SIZE_Y*recipBoxVecZ.y;
        cartToFrac[2][0] = GRID_SIZE_Z*recipBoxVecX.z;
        cartToFrac[2][1] = GRID_SIZE_Z*recipBoxVecY.z;
        cartToFrac[2][2] = GRID_SIZE_Z*recipBoxVecZ.z;
    }
    SYNC_THREADS;

    const int atomEnd = atomStart+atomCount;
    const int numAtomBatches = (atomCount+atomsPerBlock-1)/atomsPerBlock;
    for (int atomBatch = GROUP_ID; atomBatch < numAtomBatches; atomBatch += NUM_GROUPS) {
        const int m = atomStart+atomBatch*atomsPerBlock+atomSlot;
        const bool hasAtom = (m < atomEnd);
        if (hasAtom) {
#if PME_ORDER == 5
            if (atomThread == 0) {
#else
            if (iz == 0) {
#endif
                real3 cinducedDipole = make_real3(inducedDipole[3*m], inducedDipole[3*m+1], inducedDipole[3*m+2]);
                sm_finduced[atomSlot] = make_real3(cinducedDipole.x*cartToFrac[0][0] + cinducedDipole.y*cartToFrac[0][1] + cinducedDipole.z*cartToFrac[0][2],
                                                   cinducedDipole.x*cartToFrac[1][0] + cinducedDipole.y*cartToFrac[1][1] + cinducedDipole.z*cartToFrac[1][2],
                                                   cinducedDipole.x*cartToFrac[2][0] + cinducedDipole.y*cartToFrac[2][1] + cinducedDipole.z*cartToFrac[2][2]);
                real3 cinducedDipolePolar = make_real3(inducedDipolePolar[3*m], inducedDipolePolar[3*m+1], inducedDipolePolar[3*m+2]);
                sm_finducedPolar[atomSlot] = make_real3(cinducedDipolePolar.x*cartToFrac[0][0] + cinducedDipolePolar.y*cartToFrac[0][1] + cinducedDipolePolar.z*cartToFrac[0][2],
                                                        cinducedDipolePolar.x*cartToFrac[1][0] + cinducedDipolePolar.y*cartToFrac[1][1] + cinducedDipolePolar.z*cartToFrac[1][2],
                                                        cinducedDipolePolar.x*cartToFrac[2][0] + cinducedDipolePolar.y*cartToFrac[2][1] + cinducedDipolePolar.z*cartToFrac[2][2]);
                int4 grid = gridIndexCache[m];
                sm_gridline[atomSlot][0] = grid.x;
                sm_gridline[atomSlot][1] = grid.y;
                sm_gridline[atomSlot][2] = grid.z;
            }
#if PME_ORDER == 5
            if (atomThread < PME_ORDER) {
#endif
                const int base = m*PME_ORDER;
                real4 thetaX = theta1Cache[base+
#ifdef AMOEBA_ESP_SPREAD_REVERSE_X
                    PME_ORDER-1-iz
#else
                    iz
#endif
                ];
                real2 t = make_real2(thetaX.x, thetaX.y);
#ifdef AMOEBA_ESP_SPREAD_FLIP_X
                t.y = -t.y;
#endif
                sm_thetaX[atomSlot][iz] = t;

                real4 thetaY = theta2Cache[base+iz];
                sm_thetaY[atomSlot][iz] = make_real2(thetaY.x, thetaY.y);

                real4 thetaZ = theta3Cache[base+
#ifdef AMOEBA_ESP_SPREAD_REVERSE_Z
                    PME_ORDER-1-iz
#else
                    iz
#endif
                ];
                real2 v = make_real2(thetaZ.x, thetaZ.y);
#ifdef AMOEBA_ESP_SPREAD_FLIP_Z
                v.y = -v.y;
#endif
                sm_thetaZ[atomSlot][iz] = v;
#if PME_ORDER == 5
            }
#endif
        }
        SYNC_THREADS;

#if PME_ORDER == 5
        if (hasAtom && atomThread < PME_ORDER*PME_ORDER) {
#else
        if (hasAtom) {
#endif
            const int igrid1 = sm_gridline[atomSlot][0];
            const int igrid2 = sm_gridline[atomSlot][1];
            const int igrid3 = sm_gridline[atomSlot][2];
            const real3 finducedDipole = sm_finduced[atomSlot];
            const real3 finducedDipolePolar = sm_finducedPolar[atomSlot];
            int zindex = igrid3+iz;
            zindex -= (zindex >= GRID_SIZE_Z ? GRID_SIZE_Z : 0);
            real2 v = sm_thetaZ[atomSlot][iz];
            for (int ix = 0; ix < PME_ORDER; ix++) {
                int xbase = igrid1+ix;
                xbase -= (xbase >= GRID_SIZE_X ? GRID_SIZE_X : 0);
                xbase = xbase*GRID_SIZE_Y*GRID_SIZE_Z;
                real2 t = sm_thetaX[atomSlot][ix];
#if PME_ORDER == 5
                int ybase = igrid2+iy;
                ybase -= (ybase >= GRID_SIZE_Y ? GRID_SIZE_Y : 0);
                ybase = xbase + ybase*GRID_SIZE_Z;
                real2 u = sm_thetaY[atomSlot][iy];
                real term01 = finducedDipole.y*t.x*u.y + finducedDipole.x*t.y*u.x;
                real term11 = finducedDipole.z*t.x*u.x;
                real term02 = finducedDipolePolar.y*t.x*u.y + finducedDipolePolar.x*t.y*u.x;
                real term12 = finducedDipolePolar.z*t.x*u.x;
                int index = ybase + zindex;
                real add1 = term01*v.x + term11*v.y;
                real add2 = term02*v.x + term12*v.y;
#ifdef USE_FIXED_POINT_CHARGE_SPREADING
                ATOMIC_ADD(&pmeGrid[2*index], (mm_ulong) realToFixedPoint(add1));
                ATOMIC_ADD(&pmeGrid[2*index+1], (mm_ulong) realToFixedPoint(add2));
#elif defined(ESP_VECTOR_ATOMIC_ADD)
                // One vector atomic for both packed channels halves the atomic traffic.
                atomicAdd(&pmeGrid[index], make_real2(add1, add2));
#else
                ATOMIC_ADD(&pmeGrid[index].x, add1);
                ATOMIC_ADD(&pmeGrid[index].y, add2);
#endif
#else
                for (int iy = 0; iy < PME_ORDER; iy++) {
                    int ybase = igrid2+iy;
                    ybase -= (ybase >= GRID_SIZE_Y ? GRID_SIZE_Y : 0);
                    ybase = xbase + ybase*GRID_SIZE_Z;
                    real2 u = sm_thetaY[atomSlot][iy];
                    real term01 = finducedDipole.y*t.x*u.y + finducedDipole.x*t.y*u.x;
                    real term11 = finducedDipole.z*t.x*u.x;
                    real term02 = finducedDipolePolar.y*t.x*u.y + finducedDipolePolar.x*t.y*u.x;
                    real term12 = finducedDipolePolar.z*t.x*u.x;
                    int index = ybase + zindex;
                    real add1 = term01*v.x + term11*v.y;
                    real add2 = term02*v.x + term12*v.y;
#ifdef USE_FIXED_POINT_CHARGE_SPREADING
                    ATOMIC_ADD(&pmeGrid[2*index], (mm_ulong) realToFixedPoint(add1));
                    ATOMIC_ADD(&pmeGrid[2*index+1], (mm_ulong) realToFixedPoint(add2));
#elif defined(ESP_VECTOR_ATOMIC_ADD)
                    atomicAdd(&pmeGrid[index], make_real2(add1, add2));
#else
                    ATOMIC_ADD(&pmeGrid[index].x, add1);
                    ATOMIC_ADD(&pmeGrid[index].y, add2);
#endif
                }
#endif
            }
        }
        SYNC_THREADS;
    }
}
KERNEL void computeInducedPotentialFromGridCached(GLOBAL const real2* RESTRICT pmeGrid, GLOBAL real* RESTRICT phid,
        GLOBAL real* RESTRICT phip, GLOBAL real* RESTRICT phidp, GLOBAL const int4* RESTRICT gridIndexCache,
        GLOBAL const real4* RESTRICT theta1Cache, GLOBAL const real4* RESTRICT theta2Cache,
        GLOBAL const real4* RESTRICT theta3Cache, int atomStart, int atomCount) {
    const int atomEnd = atomStart+atomCount;
    for (int m = atomStart+GLOBAL_ID; m < atomEnd; m += GLOBAL_SIZE) {
        int4 grid = gridIndexCache[m];
        const int igrid1 = grid.x;
        const int igrid2 = grid.y;
        const int igrid3 = grid.z;
        const int base = m*PME_ORDER;
        real tuv100_1 = 0;
        real tuv010_1 = 0;
        real tuv001_1 = 0;
        real tuv200_1 = 0;
        real tuv020_1 = 0;
        real tuv002_1 = 0;
        real tuv110_1 = 0;
        real tuv101_1 = 0;
        real tuv011_1 = 0;
        real tuv100_2 = 0;
        real tuv010_2 = 0;
        real tuv001_2 = 0;
        real tuv200_2 = 0;
        real tuv020_2 = 0;
        real tuv002_2 = 0;
        real tuv110_2 = 0;
        real tuv101_2 = 0;
        real tuv011_2 = 0;
        real tuv000 = 0;
        real tuv001 = 0;
        real tuv010 = 0;
        real tuv100 = 0;
        real tuv200 = 0;
        real tuv020 = 0;
        real tuv002 = 0;
        real tuv110 = 0;
        real tuv101 = 0;
        real tuv011 = 0;
        real tuv300 = 0;
        real tuv030 = 0;
        real tuv003 = 0;
        real tuv210 = 0;
        real tuv201 = 0;
        real tuv120 = 0;
        real tuv021 = 0;
        real tuv102 = 0;
        real tuv012 = 0;
        real tuv111 = 0;
        for (int ix = 0; ix < PME_ORDER; ix++) {
            int i = igrid1+ix-(igrid1+ix >= GRID_SIZE_X ? GRID_SIZE_X : 0);
            real4 v = theta1Cache[base+
#ifdef AMOEBA_ESP_GATHER_REVERSE_X
                PME_ORDER-1-ix
#else
                ix
#endif
            ];
#ifdef AMOEBA_ESP_GATHER_FLIP_X
            v.y = -v.y;
            v.w = -v.w;
#endif
            real tu00_1 = 0;
            real tu01_1 = 0;
            real tu10_1 = 0;
            real tu20_1 = 0;
            real tu11_1 = 0;
            real tu02_1 = 0;
            real tu00_2 = 0;
            real tu01_2 = 0;
            real tu10_2 = 0;
            real tu20_2 = 0;
            real tu11_2 = 0;
            real tu02_2 = 0;
            real tu00 = 0;
            real tu10 = 0;
            real tu01 = 0;
            real tu20 = 0;
            real tu11 = 0;
            real tu02 = 0;
            real tu30 = 0;
            real tu21 = 0;
            real tu12 = 0;
            real tu03 = 0;
            for (int iy = 0; iy < PME_ORDER; iy++) {
                int j = igrid2+iy-(igrid2+iy >= GRID_SIZE_Y ? GRID_SIZE_Y : 0);
                real4 u = theta2Cache[base+iy];
                real t0_1 = 0;
                real t1_1 = 0;
                real t2_1 = 0;
                real t0_2 = 0;
                real t1_2 = 0;
                real t2_2 = 0;
                real t3 = 0;
                for (int iz = 0; iz < PME_ORDER; iz++) {
                    int k = igrid3+iz-(igrid3+iz >= GRID_SIZE_Z ? GRID_SIZE_Z : 0);
                    int gridIndex = i*GRID_SIZE_Y*GRID_SIZE_Z + j*GRID_SIZE_Z + k;
                    real4 tadd = theta3Cache[base+
#ifdef AMOEBA_ESP_GATHER_REVERSE_Z
                        PME_ORDER-1-iz
#else
                        iz
#endif
                    ];
#ifdef AMOEBA_ESP_GATHER_FLIP_Z
                    tadd.y = -tadd.y;
                    tadd.w = -tadd.w;
#endif
                    real2 tq = pmeGrid[gridIndex];
                    t0_1 += tq.x*tadd.x;
                    t1_1 += tq.x*tadd.y;
                    t2_1 += tq.x*tadd.z;
                    t0_2 += tq.y*tadd.x;
                    t1_2 += tq.y*tadd.y;
                    t2_2 += tq.y*tadd.z;
                    t3 += (tq.x+tq.y)*tadd.w;
                }
                tu00_1 += u.x*t0_1;
                tu10_1 += u.y*t0_1;
                tu01_1 += u.x*t1_1;
                tu20_1 += u.z*t0_1;
                tu11_1 += u.y*t1_1;
                tu02_1 += u.x*t2_1;
                tu00_2 += u.x*t0_2;
                tu10_2 += u.y*t0_2;
                tu01_2 += u.x*t1_2;
                tu20_2 += u.z*t0_2;
                tu11_2 += u.y*t1_2;
                tu02_2 += u.x*t2_2;
                real t0 = t0_1 + t0_2;
                real t1 = t1_1 + t1_2;
                real t2 = t2_1 + t2_2;
                tu00 += u.x*t0;
                tu10 += u.y*t0;
                tu01 += u.x*t1;
                tu20 += u.z*t0;
                tu11 += u.y*t1;
                tu02 += u.x*t2;
                tu30 += u.w*t0;
                tu21 += u.z*t1;
                tu12 += u.y*t2;
                tu03 += u.x*t3;
            }
            tuv100_1 += v.y*tu00_1;
            tuv010_1 += v.x*tu10_1;
            tuv001_1 += v.x*tu01_1;
            tuv200_1 += v.z*tu00_1;
            tuv020_1 += v.x*tu20_1;
            tuv002_1 += v.x*tu02_1;
            tuv110_1 += v.y*tu10_1;
            tuv101_1 += v.y*tu01_1;
            tuv011_1 += v.x*tu11_1;
            tuv100_2 += v.y*tu00_2;
            tuv010_2 += v.x*tu10_2;
            tuv001_2 += v.x*tu01_2;
            tuv200_2 += v.z*tu00_2;
            tuv020_2 += v.x*tu20_2;
            tuv002_2 += v.x*tu02_2;
            tuv110_2 += v.y*tu10_2;
            tuv101_2 += v.y*tu01_2;
            tuv011_2 += v.x*tu11_2;
            tuv000 += v.x*tu00;
            tuv100 += v.y*tu00;
            tuv010 += v.x*tu10;
            tuv001 += v.x*tu01;
            tuv200 += v.z*tu00;
            tuv020 += v.x*tu20;
            tuv002 += v.x*tu02;
            tuv110 += v.y*tu10;
            tuv101 += v.y*tu01;
            tuv011 += v.x*tu11;
            tuv300 += v.w*tu00;
            tuv030 += v.x*tu30;
            tuv003 += v.x*tu03;
            tuv210 += v.z*tu10;
            tuv201 += v.z*tu01;
            tuv120 += v.y*tu20;
            tuv021 += v.x*tu21;
            tuv102 += v.y*tu02;
            tuv012 += v.x*tu12;
            tuv111 += v.y*tu11;
        }
        phid[m] = 0;
        phid[m+NUM_ATOMS] = tuv100_1;
        phid[m+NUM_ATOMS*2] = tuv010_1;
        phid[m+NUM_ATOMS*3] = tuv001_1;
        phid[m+NUM_ATOMS*4] = tuv200_1;
        phid[m+NUM_ATOMS*5] = tuv020_1;
        phid[m+NUM_ATOMS*6] = tuv002_1;
        phid[m+NUM_ATOMS*7] = tuv110_1;
        phid[m+NUM_ATOMS*8] = tuv101_1;
        phid[m+NUM_ATOMS*9] = tuv011_1;

        phip[m] = 0;
        phip[m+NUM_ATOMS] = tuv100_2;
        phip[m+NUM_ATOMS*2] = tuv010_2;
        phip[m+NUM_ATOMS*3] = tuv001_2;
        phip[m+NUM_ATOMS*4] = tuv200_2;
        phip[m+NUM_ATOMS*5] = tuv020_2;
        phip[m+NUM_ATOMS*6] = tuv002_2;
        phip[m+NUM_ATOMS*7] = tuv110_2;
        phip[m+NUM_ATOMS*8] = tuv101_2;
        phip[m+NUM_ATOMS*9] = tuv011_2;

        phidp[m] = tuv000;
        phidp[m+NUM_ATOMS*1] = tuv100;
        phidp[m+NUM_ATOMS*2] = tuv010;
        phidp[m+NUM_ATOMS*3] = tuv001;
        phidp[m+NUM_ATOMS*4] = tuv200;
        phidp[m+NUM_ATOMS*5] = tuv020;
        phidp[m+NUM_ATOMS*6] = tuv002;
        phidp[m+NUM_ATOMS*7] = tuv110;
        phidp[m+NUM_ATOMS*8] = tuv101;
        phidp[m+NUM_ATOMS*9] = tuv011;
        phidp[m+NUM_ATOMS*10] = tuv300;
        phidp[m+NUM_ATOMS*11] = tuv030;
        phidp[m+NUM_ATOMS*12] = tuv003;
        phidp[m+NUM_ATOMS*13] = tuv210;
        phidp[m+NUM_ATOMS*14] = tuv201;
        phidp[m+NUM_ATOMS*15] = tuv120;
        phidp[m+NUM_ATOMS*16] = tuv021;
        phidp[m+NUM_ATOMS*17] = tuv102;
        phidp[m+NUM_ATOMS*18] = tuv012;
        phidp[m+NUM_ATOMS*19] = tuv111;
    }
}

KERNEL void computeInducedFieldFromGridCached(GLOBAL const real2* RESTRICT pmeGrid,
        GLOBAL mm_long* RESTRICT inducedField, GLOBAL mm_long* RESTRICT inducedFieldPolar,
        GLOBAL const real* RESTRICT inducedDipole, GLOBAL const real* RESTRICT inducedDipolePolar,
        GLOBAL const int4* RESTRICT gridIndexCache, GLOBAL const real4* RESTRICT theta1Cache,
        GLOBAL const real4* RESTRICT theta2Cache, GLOBAL const real4* RESTRICT theta3Cache,
        real4 recipBoxVecX, real4 recipBoxVecY, real4 recipBoxVecZ, int atomStart, int atomCount) {
    LOCAL real fracToCart[3][3];
    if (LOCAL_ID == 0) {
        fracToCart[0][0] = GRID_SIZE_X*recipBoxVecX.x;
        fracToCart[1][0] = GRID_SIZE_X*recipBoxVecY.x;
        fracToCart[2][0] = GRID_SIZE_X*recipBoxVecZ.x;
        fracToCart[0][1] = GRID_SIZE_Y*recipBoxVecX.y;
        fracToCart[1][1] = GRID_SIZE_Y*recipBoxVecY.y;
        fracToCart[2][1] = GRID_SIZE_Y*recipBoxVecZ.y;
        fracToCart[0][2] = GRID_SIZE_Z*recipBoxVecX.z;
        fracToCart[1][2] = GRID_SIZE_Z*recipBoxVecY.z;
        fracToCart[2][2] = GRID_SIZE_Z*recipBoxVecZ.z;
    }
    SYNC_THREADS;
    const real selfDipoleScale =
#ifdef AMOEBA_ESP_SKIP_SELF
            (real) 0;
#else
            (4/(real) 3)*(EWALD_ALPHA*EWALD_ALPHA*EWALD_ALPHA)/SQRT_PI;
#endif
    const int atomEnd = atomStart+atomCount;
    for (int m = atomStart+GLOBAL_ID; m < atomEnd; m += GLOBAL_SIZE) {
        int4 grid = gridIndexCache[m];
        const int igrid1 = grid.x;
        const int igrid2 = grid.y;
        const int igrid3 = grid.z;
        const int base = m*PME_ORDER;
        real tuv100_1 = 0;
        real tuv010_1 = 0;
        real tuv001_1 = 0;
        real tuv100_2 = 0;
        real tuv010_2 = 0;
        real tuv001_2 = 0;
        for (int ix = 0; ix < PME_ORDER; ix++) {
            int i = igrid1+ix-(igrid1+ix >= GRID_SIZE_X ? GRID_SIZE_X : 0);
            real4 v = theta1Cache[base+
#ifdef AMOEBA_ESP_GATHER_REVERSE_X
                PME_ORDER-1-ix
#else
                ix
#endif
            ];
#ifdef AMOEBA_ESP_GATHER_FLIP_X
            v.y = -v.y;
            v.w = -v.w;
#endif
            real tu00_1 = 0;
            real tu10_1 = 0;
            real tu01_1 = 0;
            real tu00_2 = 0;
            real tu10_2 = 0;
            real tu01_2 = 0;
            for (int iy = 0; iy < PME_ORDER; iy++) {
                int j = igrid2+iy-(igrid2+iy >= GRID_SIZE_Y ? GRID_SIZE_Y : 0);
                real4 u = theta2Cache[base+iy];
                real t0_1 = 0;
                real t1_1 = 0;
                real t0_2 = 0;
                real t1_2 = 0;
                for (int iz = 0; iz < PME_ORDER; iz++) {
                    int k = igrid3+iz-(igrid3+iz >= GRID_SIZE_Z ? GRID_SIZE_Z : 0);
                    int gridIndex = i*GRID_SIZE_Y*GRID_SIZE_Z + j*GRID_SIZE_Z + k;
                    real4 tadd = theta3Cache[base+
#ifdef AMOEBA_ESP_GATHER_REVERSE_Z
                        PME_ORDER-1-iz
#else
                        iz
#endif
                    ];
#ifdef AMOEBA_ESP_GATHER_FLIP_Z
                    tadd.y = -tadd.y;
                    tadd.w = -tadd.w;
#endif
                    real2 tq = pmeGrid[gridIndex];
                    t0_1 += tq.x*tadd.x;
                    t1_1 += tq.x*tadd.y;
                    t0_2 += tq.y*tadd.x;
                    t1_2 += tq.y*tadd.y;
                }
                tu00_1 += u.x*t0_1;
                tu10_1 += u.y*t0_1;
                tu01_1 += u.x*t1_1;
                tu00_2 += u.x*t0_2;
                tu10_2 += u.y*t0_2;
                tu01_2 += u.x*t1_2;
            }
            tuv100_1 += v.y*tu00_1;
            tuv010_1 += v.x*tu10_1;
            tuv001_1 += v.x*tu01_1;
            tuv100_2 += v.y*tu00_2;
            tuv010_2 += v.x*tu10_2;
            tuv001_2 += v.x*tu01_2;
        }
        inducedField[m] -= realToFixedPoint(tuv100_1*fracToCart[0][0] + tuv010_1*fracToCart[0][1] + tuv001_1*fracToCart[0][2] - selfDipoleScale*inducedDipole[3*m]);
        inducedField[m+PADDED_NUM_ATOMS] -= realToFixedPoint(tuv100_1*fracToCart[1][0] + tuv010_1*fracToCart[1][1] + tuv001_1*fracToCart[1][2] - selfDipoleScale*inducedDipole[3*m+1]);
        inducedField[m+PADDED_NUM_ATOMS*2] -= realToFixedPoint(tuv100_1*fracToCart[2][0] + tuv010_1*fracToCart[2][1] + tuv001_1*fracToCart[2][2] - selfDipoleScale*inducedDipole[3*m+2]);
        inducedFieldPolar[m] -= realToFixedPoint(tuv100_2*fracToCart[0][0] + tuv010_2*fracToCart[0][1] + tuv001_2*fracToCart[0][2] - selfDipoleScale*inducedDipolePolar[3*m]);
        inducedFieldPolar[m+PADDED_NUM_ATOMS] -= realToFixedPoint(tuv100_2*fracToCart[1][0] + tuv010_2*fracToCart[1][1] + tuv001_2*fracToCart[1][2] - selfDipoleScale*inducedDipolePolar[3*m+1]);
        inducedFieldPolar[m+PADDED_NUM_ATOMS*2] -= realToFixedPoint(tuv100_2*fracToCart[2][0] + tuv010_2*fracToCart[2][1] + tuv001_2*fracToCart[2][2] - selfDipoleScale*inducedDipolePolar[3*m+2]);
    }
}

KERNEL void computeInducedFieldFromGridCachedGromacs(GLOBAL const real2* RESTRICT pmeGrid,
        GLOBAL mm_long* RESTRICT inducedField, GLOBAL mm_long* RESTRICT inducedFieldPolar,
        GLOBAL const real* RESTRICT inducedDipole, GLOBAL const real* RESTRICT inducedDipolePolar,
        GLOBAL const int4* RESTRICT gridIndexCache, GLOBAL const real4* RESTRICT theta1Cache,
        GLOBAL const real4* RESTRICT theta2Cache, GLOBAL const real4* RESTRICT theta3Cache,
        real4 recipBoxVecX, real4 recipBoxVecY, real4 recipBoxVecZ, int atomStart, int atomCount) {
    LOCAL real fracToCart[3][3];
    LOCAL real partial[AMOEBA_ESP_GROMACS_CACHED_FIELD_ATOMS_PER_BLOCK][PME_ORDER][6];
    if (LOCAL_ID == 0) {
        fracToCart[0][0] = GRID_SIZE_X*recipBoxVecX.x;
        fracToCart[1][0] = GRID_SIZE_X*recipBoxVecY.x;
        fracToCart[2][0] = GRID_SIZE_X*recipBoxVecZ.x;
        fracToCart[0][1] = GRID_SIZE_Y*recipBoxVecX.y;
        fracToCart[1][1] = GRID_SIZE_Y*recipBoxVecY.y;
        fracToCart[2][1] = GRID_SIZE_Y*recipBoxVecZ.y;
        fracToCart[0][2] = GRID_SIZE_Z*recipBoxVecX.z;
        fracToCart[1][2] = GRID_SIZE_Z*recipBoxVecY.z;
        fracToCart[2][2] = GRID_SIZE_Z*recipBoxVecZ.z;
    }

    const int atomSlot = LOCAL_ID/PME_ORDER;
    const int zlane = LOCAL_ID - atomSlot*PME_ORDER;
    const int atomEnd = atomStart+atomCount;
    SYNC_THREADS;

    // The launch is capped at the context's thread block count, so each block loops over atom batches.
    const int numAtomBatches = (atomCount+AMOEBA_ESP_GROMACS_CACHED_FIELD_ATOMS_PER_BLOCK-1)/AMOEBA_ESP_GROMACS_CACHED_FIELD_ATOMS_PER_BLOCK;
    for (int atomBatch = GROUP_ID; atomBatch < numAtomBatches; atomBatch += NUM_GROUPS) {
        const int m = atomStart + atomBatch*AMOEBA_ESP_GROMACS_CACHED_FIELD_ATOMS_PER_BLOCK + atomSlot;
        real p100_1 = 0;
        real p010_1 = 0;
        real p001_1 = 0;
        real p100_2 = 0;
        real p010_2 = 0;
        real p001_2 = 0;

        if (m < atomEnd) {
            int4 grid = gridIndexCache[m];
            const int igrid1 = grid.x;
            const int igrid2 = grid.y;
            const int igrid3 = grid.z;
            const int base = m*PME_ORDER;
            int k = igrid3+zlane;
            k -= (k >= GRID_SIZE_Z ? GRID_SIZE_Z : 0);
            real4 tadd = theta3Cache[base+
    #ifdef AMOEBA_ESP_GATHER_REVERSE_Z
                PME_ORDER-1-zlane
    #else
                zlane
    #endif
            ];
    #ifdef AMOEBA_ESP_GATHER_FLIP_Z
            tadd.y = -tadd.y;
            tadd.w = -tadd.w;
    #endif
            for (int ix = 0; ix < PME_ORDER; ix++) {
                int i = igrid1+ix;
                i -= (i >= GRID_SIZE_X ? GRID_SIZE_X : 0);
                real4 v = theta1Cache[base+
    #ifdef AMOEBA_ESP_GATHER_REVERSE_X
                    PME_ORDER-1-ix
    #else
                    ix
    #endif
                ];
    #ifdef AMOEBA_ESP_GATHER_FLIP_X
                v.y = -v.y;
                v.w = -v.w;
    #endif
                for (int iy = 0; iy < PME_ORDER; iy++) {
                    int j = igrid2+iy;
                    j -= (j >= GRID_SIZE_Y ? GRID_SIZE_Y : 0);
                    const int gridIndex = i*GRID_SIZE_Y*GRID_SIZE_Z + j*GRID_SIZE_Z + k;
                    real4 u = theta2Cache[base+iy];
                    real2 tq = pmeGrid[gridIndex];
                    const real ux_tz0 = u.x*tadd.x;
                    const real uy_tz0 = u.y*tadd.x;
                    const real ux_tz1 = u.x*tadd.y;
                    p100_1 += v.y*ux_tz0*tq.x;
                    p010_1 += v.x*uy_tz0*tq.x;
                    p001_1 += v.x*ux_tz1*tq.x;
                    p100_2 += v.y*ux_tz0*tq.y;
                    p010_2 += v.x*uy_tz0*tq.y;
                    p001_2 += v.x*ux_tz1*tq.y;
                }
            }
        }
        partial[atomSlot][zlane][0] = p100_1;
        partial[atomSlot][zlane][1] = p010_1;
        partial[atomSlot][zlane][2] = p001_1;
        partial[atomSlot][zlane][3] = p100_2;
        partial[atomSlot][zlane][4] = p010_2;
        partial[atomSlot][zlane][5] = p001_2;
        SYNC_THREADS;

        if (zlane == 0 && m < atomEnd) {
            real tuv100_1 = 0;
            real tuv010_1 = 0;
            real tuv001_1 = 0;
            real tuv100_2 = 0;
            real tuv010_2 = 0;
            real tuv001_2 = 0;
            for (int iz = 0; iz < PME_ORDER; iz++) {
                tuv100_1 += partial[atomSlot][iz][0];
                tuv010_1 += partial[atomSlot][iz][1];
                tuv001_1 += partial[atomSlot][iz][2];
                tuv100_2 += partial[atomSlot][iz][3];
                tuv010_2 += partial[atomSlot][iz][4];
                tuv001_2 += partial[atomSlot][iz][5];
            }
            const real selfDipoleScale =
    #ifdef AMOEBA_ESP_SKIP_SELF
                    (real) 0;
    #else
                    (4/(real) 3)*(EWALD_ALPHA*EWALD_ALPHA*EWALD_ALPHA)/SQRT_PI;
    #endif
            inducedField[m] -= realToFixedPoint(tuv100_1*fracToCart[0][0] + tuv010_1*fracToCart[0][1] + tuv001_1*fracToCart[0][2] - selfDipoleScale*inducedDipole[3*m]);
            inducedField[m+PADDED_NUM_ATOMS] -= realToFixedPoint(tuv100_1*fracToCart[1][0] + tuv010_1*fracToCart[1][1] + tuv001_1*fracToCart[1][2] - selfDipoleScale*inducedDipole[3*m+1]);
            inducedField[m+PADDED_NUM_ATOMS*2] -= realToFixedPoint(tuv100_1*fracToCart[2][0] + tuv010_1*fracToCart[2][1] + tuv001_1*fracToCart[2][2] - selfDipoleScale*inducedDipole[3*m+2]);
            inducedFieldPolar[m] -= realToFixedPoint(tuv100_2*fracToCart[0][0] + tuv010_2*fracToCart[0][1] + tuv001_2*fracToCart[0][2] - selfDipoleScale*inducedDipolePolar[3*m]);
            inducedFieldPolar[m+PADDED_NUM_ATOMS] -= realToFixedPoint(tuv100_2*fracToCart[1][0] + tuv010_2*fracToCart[1][1] + tuv001_2*fracToCart[1][2] - selfDipoleScale*inducedDipolePolar[3*m+1]);
            inducedFieldPolar[m+PADDED_NUM_ATOMS*2] -= realToFixedPoint(tuv100_2*fracToCart[2][0] + tuv010_2*fracToCart[2][1] + tuv001_2*fracToCart[2][2] - selfDipoleScale*inducedDipolePolar[3*m+2]);
        }
        SYNC_THREADS;
    }
}
)cached";
            program=cc.compileProgram(code,pmeDefines);
        } else {
        program = cc.compileProgram(CommonAmoebaKernelSources::multipolePme, pmeDefines);
        }
        ComputeProgram jProg;
        if (mixed4) {
            if (!c3 || !splineCoulomb || !cc.getUseMixedPrecision() || cc.getNumContexts()!=1 ||
                  !useEspGromacsCachedSpread || !useEspGromacsCachedFieldRecover ||
                  !shouldUseAmoebaEspFusedIterativeField() || espOrder!=5 ||
                  gridSizeX!=gridSizeY || gridSizeX!=gridSizeZ || recipAtomStart || recipAtomCount!=numMultipoles)
                throw OpenMMException("mixed C5 needs mixed single-GPU cubic AMOEBA Mutual and cached kernels");
            jG.initialize<mm_int4>(cc,numMultipoles,"jG");
            jX.initialize(cc,4*numMultipoles,4*elementSize,"jX");
            jY.initialize(cc,4*numMultipoles,4*elementSize,"jY");
            jZ.initialize(cc,4*numMultipoles,4*elementSize,"jZ");
            jD.initialize(cc,10*numMultipoles,elementSize,"jD");
            jP.initialize(cc,10*numMultipoles,elementSize,"jP");
            auto check4 = [&](ComputeArray& a, const vector<float>& table, string name) {
                a.initialize(cc,table.size(),sizeof(float),name);
                a.upload(table);
                vector<float> v;
                a.download(v);
                if (v!=table) throw OpenMMException("P4 readback failed "+name);
            };
            check4(jInv,P4Window::inverse(gridSizeX),"jInv");
            check4(jW0,vector<float>(P4Window::W0,P4Window::W0+4*64*11),"jW0");
            check4(jW1,vector<float>(P4Window::W1,P4Window::W1+4*64*11),"jW1");
            check4(jW2,vector<float>(P4Window::W2,P4Window::W2+4*64*11),"jW2");
            check4(jW3,vector<float>(P4Window::W3,P4Window::W3+4*64*11),"jW3");

            auto def4 = pmeDefines;
            def4["PME_ORDER"]="4";
            def4["AMOEBA_ESP_C3_SUBCELLS"]="64";
            def4["ESP_POLY_ORDER"]=def4["ESP_DER_POLY_ORDER"]=def4["ESP_DER2_POLY_ORDER"]=def4["ESP_DER3_POLY_ORDER"]="11";
            def4["ESP_ITER_SPREAD_BIN_BLOCK_SIZE"]=cc.intToString(getAmoebaEspBinnedIterSpreadBlockSize(4));
            if (ctrl32) {
                string code=CommonAmoebaKernelSources::multipolePme;
                code+=R"layout(
KERNEL void ctrlSpread32(GLOBAL const real* RESTRICT inducedDipole,
        GLOBAL const real* RESTRICT inducedDipolePolar, GLOBAL const int4* RESTRICT gridIndexCache,
        GLOBAL const real4* RESTRICT theta1Cache, GLOBAL const real4* RESTRICT theta2Cache,
        GLOBAL const real4* RESTRICT theta3Cache,
#ifdef USE_FIXED_POINT_CHARGE_SPREADING
        GLOBAL mm_ulong* RESTRICT pmeGrid,
#else
        GLOBAL real2* RESTRICT pmeGrid,
#endif
        real4 recipBoxVecX, real4 recipBoxVecY, real4 recipBoxVecZ, int atomStart, int atomCount) {
    LOCAL real cartToFrac[3][3];
    LOCAL int sm_gridline[AMOEBA_ESP_GROMACS_CACHED_ATOMS_PER_BLOCK][3];
    LOCAL real2 sm_thetaX[AMOEBA_ESP_GROMACS_CACHED_ATOMS_PER_BLOCK][PME_ORDER];
    LOCAL real2 sm_thetaY[AMOEBA_ESP_GROMACS_CACHED_ATOMS_PER_BLOCK][PME_ORDER];
    LOCAL real2 sm_thetaZ[AMOEBA_ESP_GROMACS_CACHED_ATOMS_PER_BLOCK][PME_ORDER];
    LOCAL real3 sm_finduced[AMOEBA_ESP_GROMACS_CACHED_ATOMS_PER_BLOCK];
    LOCAL real3 sm_finducedPolar[AMOEBA_ESP_GROMACS_CACHED_ATOMS_PER_BLOCK];
#if 1
    const int threadsPerAtom = 32;
#else
    const int threadsPerAtom = PME_ORDER;
#endif
    const int atomsPerBlock = AMOEBA_ESP_GROMACS_CACHED_ATOMS_PER_BLOCK;
    const int atomSlot = LOCAL_ID/threadsPerAtom;
#if 1
    const int atomThread = LOCAL_ID & 31;
    const int iy = atomThread/PME_ORDER;
    const int iz = atomThread-iy*PME_ORDER;
#else
    const int iz = LOCAL_ID-atomSlot*threadsPerAtom;
#endif
    if (LOCAL_ID == 0) {
        cartToFrac[0][0] = GRID_SIZE_X*recipBoxVecX.x;
        cartToFrac[0][1] = GRID_SIZE_X*recipBoxVecY.x;
        cartToFrac[0][2] = GRID_SIZE_X*recipBoxVecZ.x;
        cartToFrac[1][0] = GRID_SIZE_Y*recipBoxVecX.y;
        cartToFrac[1][1] = GRID_SIZE_Y*recipBoxVecY.y;
        cartToFrac[1][2] = GRID_SIZE_Y*recipBoxVecZ.y;
        cartToFrac[2][0] = GRID_SIZE_Z*recipBoxVecX.z;
        cartToFrac[2][1] = GRID_SIZE_Z*recipBoxVecY.z;
        cartToFrac[2][2] = GRID_SIZE_Z*recipBoxVecZ.z;
    }
    SYNC_THREADS;

    const int atomEnd = atomStart+atomCount;
    const int numAtomBatches = (atomCount+atomsPerBlock-1)/atomsPerBlock;
    for (int atomBatch = GROUP_ID; atomBatch < numAtomBatches; atomBatch += NUM_GROUPS) {
        const int m = atomStart+atomBatch*atomsPerBlock+atomSlot;
        const bool hasAtom = (m < atomEnd);
        if (hasAtom) {
#if 1
            if (atomThread == 0) {
#else
            if (iz == 0) {
#endif
                real3 cinducedDipole = make_real3(inducedDipole[3*m], inducedDipole[3*m+1], inducedDipole[3*m+2]);
                sm_finduced[atomSlot] = make_real3(cinducedDipole.x*cartToFrac[0][0] + cinducedDipole.y*cartToFrac[0][1] + cinducedDipole.z*cartToFrac[0][2],
                                                   cinducedDipole.x*cartToFrac[1][0] + cinducedDipole.y*cartToFrac[1][1] + cinducedDipole.z*cartToFrac[1][2],
                                                   cinducedDipole.x*cartToFrac[2][0] + cinducedDipole.y*cartToFrac[2][1] + cinducedDipole.z*cartToFrac[2][2]);
                real3 cinducedDipolePolar = make_real3(inducedDipolePolar[3*m], inducedDipolePolar[3*m+1], inducedDipolePolar[3*m+2]);
                sm_finducedPolar[atomSlot] = make_real3(cinducedDipolePolar.x*cartToFrac[0][0] + cinducedDipolePolar.y*cartToFrac[0][1] + cinducedDipolePolar.z*cartToFrac[0][2],
                                                        cinducedDipolePolar.x*cartToFrac[1][0] + cinducedDipolePolar.y*cartToFrac[1][1] + cinducedDipolePolar.z*cartToFrac[1][2],
                                                        cinducedDipolePolar.x*cartToFrac[2][0] + cinducedDipolePolar.y*cartToFrac[2][1] + cinducedDipolePolar.z*cartToFrac[2][2]);
                int4 grid = gridIndexCache[m];
                sm_gridline[atomSlot][0] = grid.x;
                sm_gridline[atomSlot][1] = grid.y;
                sm_gridline[atomSlot][2] = grid.z;
            }
#if 1
            if (atomThread < PME_ORDER) {
#endif
                const int base = m*PME_ORDER;
                real4 thetaX = theta1Cache[base+
#ifdef AMOEBA_ESP_SPREAD_REVERSE_X
                    PME_ORDER-1-iz
#else
                    iz
#endif
                ];
                real2 t = make_real2(thetaX.x, thetaX.y);
#ifdef AMOEBA_ESP_SPREAD_FLIP_X
                t.y = -t.y;
#endif
                sm_thetaX[atomSlot][iz] = t;

                real4 thetaY = theta2Cache[base+iz];
                sm_thetaY[atomSlot][iz] = make_real2(thetaY.x, thetaY.y);

                real4 thetaZ = theta3Cache[base+
#ifdef AMOEBA_ESP_SPREAD_REVERSE_Z
                    PME_ORDER-1-iz
#else
                    iz
#endif
                ];
                real2 v = make_real2(thetaZ.x, thetaZ.y);
#ifdef AMOEBA_ESP_SPREAD_FLIP_Z
                v.y = -v.y;
#endif
                sm_thetaZ[atomSlot][iz] = v;
#if 1
            }
#endif
        }
        SYNC_THREADS;

#if 1
        if (hasAtom && atomThread < PME_ORDER*PME_ORDER) {
#else
        if (hasAtom) {
#endif
            const int igrid1 = sm_gridline[atomSlot][0];
            const int igrid2 = sm_gridline[atomSlot][1];
            const int igrid3 = sm_gridline[atomSlot][2];
            const real3 finducedDipole = sm_finduced[atomSlot];
            const real3 finducedDipolePolar = sm_finducedPolar[atomSlot];
            int zindex = igrid3+iz;
            zindex -= (zindex >= GRID_SIZE_Z ? GRID_SIZE_Z : 0);
            real2 v = sm_thetaZ[atomSlot][iz];
            for (int ix = 0; ix < PME_ORDER; ix++) {
                int xbase = igrid1+ix;
                xbase -= (xbase >= GRID_SIZE_X ? GRID_SIZE_X : 0);
                xbase = xbase*GRID_SIZE_Y*GRID_SIZE_Z;
                real2 t = sm_thetaX[atomSlot][ix];
#if 1
                int ybase = igrid2+iy;
                ybase -= (ybase >= GRID_SIZE_Y ? GRID_SIZE_Y : 0);
                ybase = xbase + ybase*GRID_SIZE_Z;
                real2 u = sm_thetaY[atomSlot][iy];
                real term01 = finducedDipole.y*t.x*u.y + finducedDipole.x*t.y*u.x;
                real term11 = finducedDipole.z*t.x*u.x;
                real term02 = finducedDipolePolar.y*t.x*u.y + finducedDipolePolar.x*t.y*u.x;
                real term12 = finducedDipolePolar.z*t.x*u.x;
                int index = ybase + zindex;
                real add1 = term01*v.x + term11*v.y;
                real add2 = term02*v.x + term12*v.y;
#ifdef USE_FIXED_POINT_CHARGE_SPREADING
                ATOMIC_ADD(&pmeGrid[2*index], (mm_ulong) realToFixedPoint(add1));
                ATOMIC_ADD(&pmeGrid[2*index+1], (mm_ulong) realToFixedPoint(add2));
#elif defined(ESP_VECTOR_ATOMIC_ADD)
                // One vector atomic for both packed channels halves the atomic traffic.
                atomicAdd(&pmeGrid[index], make_real2(add1, add2));
#else
                ATOMIC_ADD(&pmeGrid[index].x, add1);
                ATOMIC_ADD(&pmeGrid[index].y, add2);
#endif
#else
                for (int iy = 0; iy < PME_ORDER; iy++) {
                    int ybase = igrid2+iy;
                    ybase -= (ybase >= GRID_SIZE_Y ? GRID_SIZE_Y : 0);
                    ybase = xbase + ybase*GRID_SIZE_Z;
                    real2 u = sm_thetaY[atomSlot][iy];
                    real term01 = finducedDipole.y*t.x*u.y + finducedDipole.x*t.y*u.x;
                    real term11 = finducedDipole.z*t.x*u.x;
                    real term02 = finducedDipolePolar.y*t.x*u.y + finducedDipolePolar.x*t.y*u.x;
                    real term12 = finducedDipolePolar.z*t.x*u.x;
                    int index = ybase + zindex;
                    real add1 = term01*v.x + term11*v.y;
                    real add2 = term02*v.x + term12*v.y;
#ifdef USE_FIXED_POINT_CHARGE_SPREADING
                    ATOMIC_ADD(&pmeGrid[2*index], (mm_ulong) realToFixedPoint(add1));
                    ATOMIC_ADD(&pmeGrid[2*index+1], (mm_ulong) realToFixedPoint(add2));
#elif defined(ESP_VECTOR_ATOMIC_ADD)
                    atomicAdd(&pmeGrid[index], make_real2(add1, add2));
#else
                    ATOMIC_ADD(&pmeGrid[index].x, add1);
                    ATOMIC_ADD(&pmeGrid[index].y, add2);
#endif
                }
#endif
            }
        }
        SYNC_THREADS;
    }
}
)layout";
                jProg=cc.compileProgram(code,def4);
            } else {
            jProg=cc.compileProgram(CommonAmoebaKernelSources::multipolePme,def4);
            }
            jCache = jProg->createKernel("updateInducedReciprocalGeometryCache");
            jCache->addArg(cc.getPosq());
            jCache->addArg(jG);
            jCache->addArg(jX);
            jCache->addArg(jY);
            jCache->addArg(jZ);
            for (int i = 0; i < 6; i++)
                jCache->addArg();
            jCache->addArg(jW0);
            jCache->addArg(jW1);
            jCache->addArg(jW2);
            jCache->addArg(jW3);

                jSpread = jProg->createKernel(ctrl32 ? "ctrlSpread32":"gridSpreadInducedDipolesCachedGromacs");
                jSpread->addArg(inducedDipole);
                jSpread->addArg(inducedDipolePolar);
                jSpread->addArg(jG);
                jSpread->addArg(jX);
                jSpread->addArg(jY);
                jSpread->addArg(jZ);
                if (useFixedPointChargeSpreading())
                    jSpread->addArg(pmeGridLong);
                else
                    jSpread->addArg(pmeGrid1);
                for (int i = 0; i < 3; i++)
                    jSpread->addArg();
                jSpread->addArg(recipAtomStart);
                jSpread->addArg(recipAtomCount);
        jConv = jProg->createKernel("reciprocalConvolution");
        jConv->addArg(pmeGrid2);
        jConv->addArg(pmeBsplineModuliX);
        jConv->addArg(pmeBsplineModuliY);
        jConv->addArg(pmeBsplineModuliZ);
        for (int i = 0; i < 4; i++)
            jConv->addArg();
        if (useESP) {
            jConv->addArg(jInv);
            jConv->addArg(jInv);
            jConv->addArg(jInv);
            jConv->addArg(espSplitChebCoeffs);
        }
            jRecover = jProg->createKernel("computeInducedPotentialFromGridCached");
            jRecover->addArg(pmeGrid1);
            jRecover->addArg(jD);
            jRecover->addArg(jP);
            jRecover->addArg(pmePhidp);
            jRecover->addArg(jG);
            jRecover->addArg(jX);
            jRecover->addArg(jY);
            jRecover->addArg(jZ);
            jRecover->addArg(recipAtomStart);
            jRecover->addArg(recipAtomCount);

                    jField = jProg->createKernel("computeInducedFieldFromGridCachedGromacs");
                    jField->addArg(pmeGrid1);
                    jField->addArg(inducedField);
                    jField->addArg(inducedFieldPolar);
                    jField->addArg(inducedDipole);
                    jField->addArg(inducedDipolePolar);
                    jField->addArg(jG);
                    jField->addArg(jX);
                    jField->addArg(jY);
                    jField->addArg(jZ);
                    jField->addArg();
                    jField->addArg();
                    jField->addArg();
                    jField->addArg(recipAtomStart);
                    jField->addArg(recipAtomCount);
        }

        pmeTransformMultipolesKernel = program->createKernel("transformMultipolesToFractionalCoordinates");
        pmeTransformMultipolesKernel->addArg(labDipoles);
        pmeTransformMultipolesKernel->addArg(labQuadrupoles);
        pmeTransformMultipolesKernel->addArg(fracDipoles);
        pmeTransformMultipolesKernel->addArg(fracQuadrupoles);
        for (int i = 0; i < 3; i++)
            pmeTransformMultipolesKernel->addArg();
        pmeTransformPotentialKernel = program->createKernel("transformPotentialToCartesianCoordinates");
        pmeTransformPotentialKernel->addArg();
        pmeTransformPotentialKernel->addArg(pmeCphi);
        for (int i = 0; i < 3; i++)
            pmeTransformPotentialKernel->addArg();
        pmeTransformThirdPotentialKernel = program->createKernel("transformPotentialThirdDerivativesToCartesian");
        pmeTransformThirdPotentialKernel->addArg(pmePhi);
        for (int i = 0; i < 3; i++)
            pmeTransformThirdPotentialKernel->addArg();
        if (useESP) {
            espClearGridKernel = program->createKernel("clearComplexGrid");
            espClearGridKernel->addArg();
            espAddGridKernel = program->createKernel("addComplexGrid");
            espAddGridKernel->addArg();
            espAddGridKernel->addArg();
            espAddImagGridKernel = program->createKernel("addComplexGridAsImag");
            espAddImagGridKernel->addArg();
            espAddImagGridKernel->addArg();
            amoebaMultiGpuAddLongKernel = program->createKernel("addLongBuffer");
            amoebaMultiGpuAddLongKernel->addArg();
            amoebaMultiGpuAddLongKernel->addArg();
            amoebaMultiGpuAddLongKernel->addArg();
            amoebaMultiGpuGatherRealComponentsKernel = program->createKernel("gatherComponentMajorReal");
            amoebaMultiGpuGatherRealComponentsKernel->addArg();
            amoebaMultiGpuGatherRealComponentsKernel->addArg();
            amoebaMultiGpuGatherRealComponentsKernel->addArg();
            amoebaMultiGpuGatherRealComponentsKernel->addArg();
            amoebaMultiGpuGatherRealComponentsKernel->addArg();
            amoebaMultiGpuGatherRealComponentsKernel->addArg();
            espSpreadFixedComponentKernel = program->createKernel("gridSpreadFixedMultipoleComponent");
            espSpreadFixedComponentKernel->addArg(cc.getPosq());
            espSpreadFixedComponentKernel->addArg(fracDipoles);
            espSpreadFixedComponentKernel->addArg(fracQuadrupoles);
            espSpreadFixedComponentKernel->addArg(pmeGrid1);
            espSpreadFixedComponentKernel->addArg();
            for (int i = 0; i < 6; i++)
                espSpreadFixedComponentKernel->addArg();
            espSpreadFixedComponentKernel->addArg(espSpreadCoeffs);
            espSpreadLabDipoleComponentKernel = program->createKernel("gridSpreadLabDipoleComponent");
            espSpreadLabDipoleComponentKernel->addArg(cc.getPosq());
            espSpreadLabDipoleComponentKernel->addArg(labDipoles);
            espSpreadLabDipoleComponentKernel->addArg(pmeGrid1);
            espSpreadLabDipoleComponentKernel->addArg();
            for (int i = 0; i < 6; i++)
                espSpreadLabDipoleComponentKernel->addArg();
            espSpreadLabDipoleComponentKernel->addArg(espSpreadCoeffs);
            espSpreadInducedComponentKernel = program->createKernel("gridSpreadInducedDipoleComponent");
            espSpreadInducedComponentKernel->addArg(cc.getPosq());
            espSpreadInducedComponentKernel->addArg(inducedDipole);
            espSpreadInducedComponentKernel->addArg(pmeGrid1);
            espSpreadInducedComponentKernel->addArg();
            for (int i = 0; i < 6; i++)
                espSpreadInducedComponentKernel->addArg();
            espSpreadInducedComponentKernel->addArg(espSpreadCoeffs);
            espSpreadLabQuadrupoleComponentKernel = program->createKernel("gridSpreadLabQuadrupoleComponent");
            espSpreadLabQuadrupoleComponentKernel->addArg(cc.getPosq());
            espSpreadLabQuadrupoleComponentKernel->addArg(labQuadrupoles);
            espSpreadLabQuadrupoleComponentKernel->addArg(pmeGrid1);
            espSpreadLabQuadrupoleComponentKernel->addArg();
            for (int i = 0; i < 6; i++)
                espSpreadLabQuadrupoleComponentKernel->addArg();
            espSpreadLabQuadrupoleComponentKernel->addArg(espSpreadCoeffs);
            espSpreadFractionalQuadrupolesKernel = program->createKernel("gridSpreadFractionalQuadrupolesOnly");
            espSpreadFractionalQuadrupolesKernel->addArg(cc.getPosq());
            espSpreadFractionalQuadrupolesKernel->addArg(fracQuadrupoles);
            espSpreadFractionalQuadrupolesKernel->addArg(pmeGrid1);
            for (int i = 0; i < 6; i++)
                espSpreadFractionalQuadrupolesKernel->addArg();
            espSpreadFractionalQuadrupolesKernel->addArg(espSpreadCoeffs);
            espSpreadFractionalQuadrupolesKernel->addArg(espSpreadDerCoeffs);
            espSpreadFractionalQuadrupolesKernel->addArg(espSpreadDer2Coeffs);
            espSpreadFractionalQuadrupolesKernel->addArg(espSpreadDer3Coeffs);
            espCopyGridKernel = program->createKernel("copyComplexGrid");
            espCopyGridKernel->addArg();
            espCopyGridKernel->addArg();
            espApplyDerivativeKernel = program->createKernel("applyFractionalDerivativeToGrid");
            espApplyDerivativeKernel->addArg();
            espApplyDerivativeKernel->addArg();
            espApplyDerivativeKernel->addArg();
            espApplyDerivativeKernel->addArg();
            espApplyDerivativeKernel->addArg();
            espApplyDerivativeKernel->addArg();
            espApplyCartesianDerivativeKernel = program->createKernel("applyCartesianDerivativeToGrid");
            espApplyCartesianDerivativeKernel->addArg();
            espApplyCartesianDerivativeKernel->addArg();
            espApplyCartesianDerivativeKernel->addArg();
            espApplyCartesianDerivativeKernel->addArg();
            espApplyCartesianDerivativeKernel->addArg();
            espApplyCartesianDerivativeKernel->addArg();
            for (int i = 0; i < 3; i++)
                espApplyCartesianDerivativeKernel->addArg();
            espInterpolatePhiComponentKernel = program->createKernel("interpolateGridToPhiComponent");
            espInterpolatePhiComponentKernel->addArg();
            espInterpolatePhiComponentKernel->addArg(pmePhi);
            espInterpolatePhiComponentKernel->addArg();
            espInterpolatePhiComponentKernel->addArg(cc.getPosq());
            for (int i = 0; i < 3; i++)
                espInterpolatePhiComponentKernel->addArg();
            for (int i = 0; i < 3; i++)
                espInterpolatePhiComponentKernel->addArg();
            espInterpolatePhiComponentKernel->addArg(espSpreadCoeffs);
            espInterpolateCphiComponentKernel = program->createKernel("interpolateGridToCphiComponent");
            espInterpolateCphiComponentKernel->addArg();
            espInterpolateCphiComponentKernel->addArg(pmeCphi);
            espInterpolateCphiComponentKernel->addArg();
            espInterpolateCphiComponentKernel->addArg(cc.getPosq());
            for (int i = 0; i < 3; i++)
                espInterpolateCphiComponentKernel->addArg();
            for (int i = 0; i < 3; i++)
                espInterpolateCphiComponentKernel->addArg();
            espInterpolateCphiComponentKernel->addArg(espSpreadCoeffs);
            espComputeFixedFieldKernel = program->createKernel("computeFixedFieldFromPhiFourier");
            espComputeFixedFieldKernel->addArg(pmePhi);
            espComputeFixedFieldKernel->addArg(field);
            espComputeFixedFieldKernel->addArg(fieldPolar);
            espComputeFixedFieldKernel->addArg(labDipoles);
            for (int i = 0; i < 3; i++)
                espComputeFixedFieldKernel->addArg();
        }
        pmeSpreadFixedMultipolesKernel = program->createKernel("gridSpreadFixedMultipoles");
        pmeSpreadFixedMultipolesKernel->addArg(cc.getPosq());
        pmeSpreadFixedMultipolesKernel->addArg(fracDipoles);
        pmeSpreadFixedMultipolesKernel->addArg(fracQuadrupoles);
        if (useFixedPointChargeSpreading())
            pmeSpreadFixedMultipolesKernel->addArg(pmeGridLong);
        else
            pmeSpreadFixedMultipolesKernel->addArg(pmeGrid1);
        for (int i = 0; i < 6; i++)
            pmeSpreadFixedMultipolesKernel->addArg();
        if (useESP) {
            pmeSpreadFixedMultipolesKernel->addArg(espSpreadCoeffs);
            pmeSpreadFixedMultipolesKernel->addArg(espSpreadDerCoeffs);
            pmeSpreadFixedMultipolesKernel->addArg(espSpreadDer2Coeffs);
            pmeSpreadFixedMultipolesKernel->addArg(espSpreadDer3Coeffs);
        }
        pmeSpreadFixedMultipolesKernel->addArg(recipAtomStart);
        pmeSpreadFixedMultipolesKernel->addArg(recipAtomCount);
        pmeSpreadInducedDipolesKernel = program->createKernel("gridSpreadInducedDipoles");
        pmeSpreadInducedDipolesKernel->addArg(cc.getPosq());
        pmeSpreadInducedDipolesKernel->addArg(inducedDipole);
        pmeSpreadInducedDipolesKernel->addArg(inducedDipolePolar);
        if (useFixedPointChargeSpreading())
            pmeSpreadInducedDipolesKernel->addArg(pmeGridLong);
        else
            pmeSpreadInducedDipolesKernel->addArg(pmeGrid1);
        for (int i = 0; i < 6; i++)
            pmeSpreadInducedDipolesKernel->addArg();
        if (useESP) {
            pmeSpreadInducedDipolesKernel->addArg(espSpreadCoeffs);
            pmeSpreadInducedDipolesKernel->addArg(espSpreadDerCoeffs);
        }
        pmeSpreadInducedDipolesKernel->addArg(recipAtomStart);
        pmeSpreadInducedDipolesKernel->addArg(recipAtomCount);
        if (useEspBinnedIterSpread) {
            ComputeKernel binnedKernel = program->createKernel("gridSpreadInducedDipolesBinned");
            binnedKernel->addArg(cc.getPosq());
            binnedKernel->addArg(inducedDipole);
            binnedKernel->addArg(inducedDipolePolar);
            if (useFixedPointChargeSpreading())
                binnedKernel->addArg(pmeGridLong);
            else
                binnedKernel->addArg(pmeGrid1);
            binnedKernel->addArg(espIterSpreadBinOffsets);
            binnedKernel->addArg(espIterSpreadBinAtoms);
            binnedKernel->addArg(espIterSpreadActiveBinCount);
            binnedKernel->addArg(espIterSpreadActiveBins);
            for (int i = 0; i < 6; i++)
                binnedKernel->addArg();
            binnedKernel->addArg(espSpreadCoeffs);
            binnedKernel->addArg(espSpreadDerCoeffs);
            binnedIterSpreadKernel = binnedKernel;
            clearEspIterSpreadBinsKernel = program->createKernel("clearEspIterSpreadBins");
            clearEspIterSpreadBinsKernel->addArg(espIterSpreadBinCounts);
            countEspIterSpreadBinsKernel = program->createKernel("countEspIterSpreadBins");
            countEspIterSpreadBinsKernel->addArg(inducedGridIndexCache);
            countEspIterSpreadBinsKernel->addArg(espIterSpreadBinCounts);
            prefixEspIterSpreadBinsKernel = program->createKernel("prefixEspIterSpreadBins");
            prefixEspIterSpreadBinsKernel->addArg(espIterSpreadBinCounts);
            prefixEspIterSpreadBinsKernel->addArg(espIterSpreadBinOffsets);
            scanEspIterSpreadBinsKernel = program->createKernel("scanEspIterSpreadBins");
            scanEspIterSpreadBinsKernel->addArg(espIterSpreadBinCounts);
            scanEspIterSpreadBinsKernel->addArg(espIterSpreadBinOffsets);
            scanEspIterSpreadBinsKernel->addArg(espIterSpreadBinBlockOffsets);
            prefixEspIterSpreadBinBlocksKernel = program->createKernel("prefixEspIterSpreadBinBlocks");
            prefixEspIterSpreadBinBlocksKernel->addArg(espIterSpreadBinBlockOffsets);
            addEspIterSpreadBinBlockOffsetsKernel = program->createKernel("addEspIterSpreadBinBlockOffsets");
            addEspIterSpreadBinBlockOffsetsKernel->addArg(espIterSpreadBinOffsets);
            addEspIterSpreadBinBlockOffsetsKernel->addArg(espIterSpreadBinBlockOffsets);
            scatterEspIterSpreadBinsKernel = program->createKernel("scatterEspIterSpreadBins");
            scatterEspIterSpreadBinsKernel->addArg(inducedGridIndexCache);
            scatterEspIterSpreadBinsKernel->addArg(espIterSpreadBinOffsets);
            scatterEspIterSpreadBinsKernel->addArg(espIterSpreadBinCounts);
            scatterEspIterSpreadBinsKernel->addArg(espIterSpreadBinAtoms);
            collectEspIterSpreadActiveBinsKernel = program->createKernel("collectEspIterSpreadActiveBins");
            collectEspIterSpreadActiveBinsKernel->addArg(espIterSpreadBinOffsets);
            collectEspIterSpreadActiveBinsKernel->addArg(espIterSpreadActiveBinCount);
            collectEspIterSpreadActiveBinsKernel->addArg(espIterSpreadActiveBins);
        }
        if (useEspInducedGeometryCache) {
            updateInducedReciprocalGeometryCacheKernel = program->createKernel("updateInducedReciprocalGeometryCache");
            updateInducedReciprocalGeometryCacheKernel->addArg(cc.getPosq());
            updateInducedReciprocalGeometryCacheKernel->addArg(inducedGridIndexCache);
            updateInducedReciprocalGeometryCacheKernel->addArg(inducedThetaCache1);
            updateInducedReciprocalGeometryCacheKernel->addArg(inducedThetaCache2);
            updateInducedReciprocalGeometryCacheKernel->addArg(inducedThetaCache3);
            for (int i = 0; i < 6; i++)
                updateInducedReciprocalGeometryCacheKernel->addArg();
            if (useESP) {
            updateInducedReciprocalGeometryCacheKernel->addArg(espSpreadCoeffs);
            updateInducedReciprocalGeometryCacheKernel->addArg(espSpreadDerCoeffs);
            updateInducedReciprocalGeometryCacheKernel->addArg(espSpreadDer2Coeffs);
            updateInducedReciprocalGeometryCacheKernel->addArg(espSpreadDer3Coeffs);

            }
            pmeSpreadInducedDipolesCachedKernel = program->createKernel("gridSpreadInducedDipolesCached");
            pmeSpreadInducedDipolesCachedKernel->addArg(inducedDipole);
            pmeSpreadInducedDipolesCachedKernel->addArg(inducedDipolePolar);
            pmeSpreadInducedDipolesCachedKernel->addArg(inducedGridIndexCache);
            pmeSpreadInducedDipolesCachedKernel->addArg(inducedThetaCache1);
            pmeSpreadInducedDipolesCachedKernel->addArg(inducedThetaCache2);
            pmeSpreadInducedDipolesCachedKernel->addArg(inducedThetaCache3);
            if (useFixedPointChargeSpreading())
                pmeSpreadInducedDipolesCachedKernel->addArg(pmeGridLong);
            else
                pmeSpreadInducedDipolesCachedKernel->addArg(pmeGrid1);
            for (int i = 0; i < 3; i++)
                pmeSpreadInducedDipolesCachedKernel->addArg();
            pmeSpreadInducedDipolesCachedKernel->addArg(recipAtomStart);
            pmeSpreadInducedDipolesCachedKernel->addArg(recipAtomCount);
            if (useEspGromacsCachedSpread) {
                pmeSpreadInducedDipolesCachedGromacsKernel = program->createKernel("gridSpreadInducedDipolesCachedGromacs");
                pmeSpreadInducedDipolesCachedGromacsKernel->addArg(inducedDipole);
                pmeSpreadInducedDipolesCachedGromacsKernel->addArg(inducedDipolePolar);
                pmeSpreadInducedDipolesCachedGromacsKernel->addArg(inducedGridIndexCache);
                pmeSpreadInducedDipolesCachedGromacsKernel->addArg(inducedThetaCache1);
                pmeSpreadInducedDipolesCachedGromacsKernel->addArg(inducedThetaCache2);
                pmeSpreadInducedDipolesCachedGromacsKernel->addArg(inducedThetaCache3);
                if (useFixedPointChargeSpreading())
                    pmeSpreadInducedDipolesCachedGromacsKernel->addArg(pmeGridLong);
                else
                    pmeSpreadInducedDipolesCachedGromacsKernel->addArg(pmeGrid1);
                for (int i = 0; i < 3; i++)
                    pmeSpreadInducedDipolesCachedGromacsKernel->addArg();
                pmeSpreadInducedDipolesCachedGromacsKernel->addArg(recipAtomStart);
                pmeSpreadInducedDipolesCachedGromacsKernel->addArg(recipAtomCount);
            }
        }
        if (useFixedPointChargeSpreading()) {
            pmeFinishSpreadChargeKernel = program->createKernel("finishSpreadCharge");
            pmeFinishSpreadChargeKernel->addArg(pmeGridLong);
            pmeFinishSpreadChargeKernel->addArg(pmeGrid1);
        }
        pmeConvolutionKernel = program->createKernel("reciprocalConvolution");
        pmeConvolutionKernel->addArg(pmeGrid2);
        pmeConvolutionKernel->addArg(pmeBsplineModuliX);
        pmeConvolutionKernel->addArg(pmeBsplineModuliY);
        pmeConvolutionKernel->addArg(pmeBsplineModuliZ);
        for (int i = 0; i < 4; i++)
            pmeConvolutionKernel->addArg();
        if (useESP) {
            pmeConvolutionKernel->addArg(espInvModuliX);
            pmeConvolutionKernel->addArg(espInvModuliY);
            pmeConvolutionKernel->addArg(espInvModuliZ);
            pmeConvolutionKernel->addArg(espSplitChebCoeffs);
        }
        pmeFixedPotentialKernel = program->createKernel("computeFixedPotentialFromGrid");
        pmeFixedPotentialKernel->addArg(pmeGrid1);
        pmeFixedPotentialKernel->addArg(pmePhi);
        pmeFixedPotentialKernel->addArg(field);
        pmeFixedPotentialKernel->addArg(fieldPolar);
        pmeFixedPotentialKernel->addArg(cc.getPosq());
        pmeFixedPotentialKernel->addArg(labDipoles);
        for (int i = 0; i < 6; i++)
            pmeFixedPotentialKernel->addArg();
        if (useESP) {
            pmeFixedPotentialKernel->addArg(espSpreadCoeffs);
            pmeFixedPotentialKernel->addArg(espSpreadDerCoeffs);
            pmeFixedPotentialKernel->addArg(espSpreadDer2Coeffs);
            pmeFixedPotentialKernel->addArg(espSpreadDer3Coeffs);
        }
        pmeInducedPotentialKernel = program->createKernel("computeInducedPotentialFromGrid");
        pmeInducedPotentialKernel->addArg(pmeGrid1);
        pmeInducedPotentialKernel->addArg(pmePhid);
        pmeInducedPotentialKernel->addArg(pmePhip);
        pmeInducedPotentialKernel->addArg(pmePhidp);
        pmeInducedPotentialKernel->addArg(cc.getPosq());
        for (int i = 0; i < 6; i++)
            pmeInducedPotentialKernel->addArg();
        if (useESP) {
            pmeInducedPotentialKernel->addArg(espSpreadCoeffs);
            pmeInducedPotentialKernel->addArg(espSpreadDerCoeffs);
            pmeInducedPotentialKernel->addArg(espSpreadDer2Coeffs);
            pmeInducedPotentialKernel->addArg(espSpreadDer3Coeffs);
        }
        pmeInducedPotentialKernel->addArg(recipAtomStart);
        pmeInducedPotentialKernel->addArg(recipAtomCount);
        if (useEspInducedGeometryCache) {
            pmeInducedPotentialCachedKernel = program->createKernel("computeInducedPotentialFromGridCached");
            pmeInducedPotentialCachedKernel->addArg(pmeGrid1);
            pmeInducedPotentialCachedKernel->addArg(pmePhid);
            pmeInducedPotentialCachedKernel->addArg(pmePhip);
            pmeInducedPotentialCachedKernel->addArg(pmePhidp);
            pmeInducedPotentialCachedKernel->addArg(inducedGridIndexCache);
            pmeInducedPotentialCachedKernel->addArg(inducedThetaCache1);
            pmeInducedPotentialCachedKernel->addArg(inducedThetaCache2);
            pmeInducedPotentialCachedKernel->addArg(inducedThetaCache3);
            pmeInducedPotentialCachedKernel->addArg(recipAtomStart);
            pmeInducedPotentialCachedKernel->addArg(recipAtomCount);

            if (polarizationType == AmoebaMultipoleForce::Mutual) {
                pmeInducedFieldCachedKernel = program->createKernel("computeInducedFieldFromGridCached");
                pmeInducedFieldCachedKernel->addArg(pmeGrid1);
                pmeInducedFieldCachedKernel->addArg(inducedField);
                pmeInducedFieldCachedKernel->addArg(inducedFieldPolar);
                pmeInducedFieldCachedKernel->addArg(inducedDipole);
                pmeInducedFieldCachedKernel->addArg(inducedDipolePolar);
                pmeInducedFieldCachedKernel->addArg(inducedGridIndexCache);
                pmeInducedFieldCachedKernel->addArg(inducedThetaCache1);
                pmeInducedFieldCachedKernel->addArg(inducedThetaCache2);
                pmeInducedFieldCachedKernel->addArg(inducedThetaCache3);
                pmeInducedFieldCachedKernel->addArg();
                pmeInducedFieldCachedKernel->addArg();
                pmeInducedFieldCachedKernel->addArg();
                pmeInducedFieldCachedKernel->addArg(recipAtomStart);
                pmeInducedFieldCachedKernel->addArg(recipAtomCount);
                if (useEspGromacsCachedFieldRecover) {
                    pmeInducedFieldCachedGromacsKernel = program->createKernel("computeInducedFieldFromGridCachedGromacs");
                    pmeInducedFieldCachedGromacsKernel->addArg(pmeGrid1);
                    pmeInducedFieldCachedGromacsKernel->addArg(inducedField);
                    pmeInducedFieldCachedGromacsKernel->addArg(inducedFieldPolar);
                    pmeInducedFieldCachedGromacsKernel->addArg(inducedDipole);
                    pmeInducedFieldCachedGromacsKernel->addArg(inducedDipolePolar);
                    pmeInducedFieldCachedGromacsKernel->addArg(inducedGridIndexCache);
                    pmeInducedFieldCachedGromacsKernel->addArg(inducedThetaCache1);
                    pmeInducedFieldCachedGromacsKernel->addArg(inducedThetaCache2);
                    pmeInducedFieldCachedGromacsKernel->addArg(inducedThetaCache3);
                    pmeInducedFieldCachedGromacsKernel->addArg();
                    pmeInducedFieldCachedGromacsKernel->addArg();
                    pmeInducedFieldCachedGromacsKernel->addArg();
                    pmeInducedFieldCachedGromacsKernel->addArg(recipAtomStart);
                    pmeInducedFieldCachedGromacsKernel->addArg(recipAtomCount);
                }
            }
        }
        pmeFixedForceKernel = program->createKernel("computeFixedMultipoleForceAndEnergy");
        pmeFixedForceKernel->addArg(cc.getPosq());
        pmeFixedForceKernel->addArg(cc.getLongForceBuffer());
        pmeFixedForceKernel->addArg(torque);
        pmeFixedForceKernel->addArg(cc.getEnergyBuffer());
        pmeFixedForceKernel->addArg(labDipoles);
        pmeFixedForceKernel->addArg(labQuadrupoles);
        pmeFixedForceKernel->addArg(fracDipoles);
        pmeFixedForceKernel->addArg(fracQuadrupoles);
        pmeFixedForceKernel->addArg(pmePhi);
        pmeFixedForceKernel->addArg(pmeCphi);
        for (int i = 0; i < 3; i++)
            pmeFixedForceKernel->addArg();
        if (debugReciprocalQQDecompEnabled)
            pmeFixedForceKernel->addArg(debugReciprocalQQEnergy);
        pmeInducedForceKernel = program->createKernel("computeInducedDipoleForceAndEnergy");
        pmeInducedForceKernel->addArg(cc.getPosq());
        pmeInducedForceKernel->addArg(cc.getLongForceBuffer());
        pmeInducedForceKernel->addArg(torque);
        pmeInducedForceKernel->addArg(cc.getEnergyBuffer());
        pmeInducedForceKernel->addArg(labDipoles);
        pmeInducedForceKernel->addArg(labQuadrupoles);
        pmeInducedForceKernel->addArg(fracDipoles);
        pmeInducedForceKernel->addArg(fracQuadrupoles);
        pmeInducedForceKernel->addArg(inducedDipole);
        pmeInducedForceKernel->addArg(inducedDipolePolar);
        pmeInducedForceKernel->addArg(pmePhi);
        pmeInducedForceKernel->addArg(mixed4 ? jD : pmePhid);
        pmeInducedForceKernel->addArg(mixed4 ? jP : pmePhip);
        pmeInducedForceKernel->addArg(pmePhidp);
        pmeInducedForceKernel->addArg(pmeCphi);
        for (int i = 0; i < 3; i++)
            pmeInducedForceKernel->addArg();
        if (debugReciprocalQQDecompEnabled)
            pmeInducedForceKernel->addArg(debugReciprocalQQEnergy);
        if (polarizationType != AmoebaMultipoleForce::Direct) {
            pmeRecordInducedFieldDipolesKernel = program->createKernel("recordInducedFieldDipoles");
            pmeRecordInducedFieldDipolesKernel->addArg(pmePhid);
            pmeRecordInducedFieldDipolesKernel->addArg(pmePhip);
            pmeRecordInducedFieldDipolesKernel->addArg(inducedField);
            pmeRecordInducedFieldDipolesKernel->addArg(inducedFieldPolar);
            pmeRecordInducedFieldDipolesKernel->addArg(inducedDipole);
            pmeRecordInducedFieldDipolesKernel->addArg(inducedDipolePolar);
            for (int i = 0; i < 3; i++)
                pmeRecordInducedFieldDipolesKernel->addArg();
            if (polarizationType == AmoebaMultipoleForce::Extrapolated) {
                pmeRecordInducedFieldDipolesKernel->addArg(inducedDipoleFieldGradient);
                pmeRecordInducedFieldDipolesKernel->addArg(inducedDipoleFieldGradientPolar);
            }
            pmeRecordInducedFieldDipolesKernel->addArg(recipAtomStart);
            pmeRecordInducedFieldDipolesKernel->addArg(recipAtomCount);
        }
        if (useESP) {
            applyAmoebaEspSelfKernel = program->createKernel("applyAmoebaEspSelfEnergyAndTorque");
            applyAmoebaEspSelfKernel->addArg(numMultipoles);
            applyAmoebaEspSelfKernel->addArg(labDipoles);
            applyAmoebaEspSelfKernel->addArg(inducedDipole);
            applyAmoebaEspSelfKernel->addArg(inducedDipolePolar);
            applyAmoebaEspSelfKernel->addArg(labQuadrupoles);
            applyAmoebaEspSelfKernel->addArg(torque);
            applyAmoebaEspSelfKernel->addArg(cc.getEnergyBuffer());
            for (int i = 0; i < 4; i++)
                applyAmoebaEspSelfKernel->addArg();
        }

        // Initialize the B-spline moduli.

        double data[PmeOrder];
        double x = 0.0;
        data[0] = 1.0 - x;
        data[1] = x;
        for (int i = 2; i < PmeOrder; i++) {
            double denom = 1.0/i;
            data[i] = x*data[i-1]*denom;
            for (int j = 1; j < i; j++)
                data[i-j] = ((x+j)*data[i-j-1] + ((i-j+1)-x)*data[i-j])*denom;
            data[0] = (1.0-x)*data[0]*denom;
        }
        int maxSize = max(max(gridSizeX, gridSizeY), gridSizeZ);
        vector<double> bsplines_data(maxSize+1, 0.0);
        for (int i = 2; i <= PmeOrder+1; i++)
            bsplines_data[i] = data[i-2];
        for (int dim = 0; dim < 3; dim++) {
            int ndata = (dim == 0 ? gridSizeX : dim == 1 ? gridSizeY : gridSizeZ);
            vector<double> moduli(ndata);

            // get the modulus of the discrete Fourier transform

            double factor = 2.0*M_PI/ndata;
            for (int i = 0; i < ndata; i++) {
                double sc = 0.0;
                double ss = 0.0;
                for (int j = 1; j <= ndata; j++) {
                    double arg = factor*i*(j-1);
                    sc += bsplines_data[j]*cos(arg);
                    ss += bsplines_data[j]*sin(arg);
                }
                moduli[i] = sc*sc+ss*ss;
            }

            // Fix for exponential Euler spline interpolation failure.

            double eps = 1.0e-7;
            if (moduli[0] < eps)
                moduli[0] = 0.9*moduli[1];
            for (int i = 1; i < ndata-1; i++)
                if (moduli[i] < eps)
                    moduli[i] = 0.9*(moduli[i-1]+moduli[i+1]);
            if (moduli[ndata-1] < eps)
                moduli[ndata-1] = 0.9*moduli[ndata-2];

            // Compute and apply the optimal zeta coefficient.

            int jcut = 50;
            for (int i = 1; i <= ndata; i++) {
                int k = i - 1;
                if (i > ndata/2)
                    k = k - ndata;
                double zeta;
                if (k == 0)
                    zeta = 1.0;
                else {
                    double sum1 = 1.0;
                    double sum2 = 1.0;
                    factor = M_PI*k/ndata;
                    for (int j = 1; j <= jcut; j++) {
                        double arg = factor/(factor+M_PI*j);
                        sum1 += pow(arg, PmeOrder);
                        sum2 += pow(arg, 2*PmeOrder);
                    }
                    for (int j = 1; j <= jcut; j++) {
                        double arg = factor/(factor-M_PI*j);
                        sum1 += pow(arg, PmeOrder);
                        sum2 += pow(arg, 2*PmeOrder);
                    }
                    zeta = sum2/sum1;
                }
                moduli[i-1] = moduli[i-1]*zeta*zeta;
            }
            if (cc.getUseDoublePrecision()) {
                if (dim == 0)
                    pmeBsplineModuliX.upload(moduli);
                else if (dim == 1)
                    pmeBsplineModuliY.upload(moduli);
                else
                    pmeBsplineModuliZ.upload(moduli);
            }
            else {
                vector<float> modulif(ndata);
                for (int i = 0; i < ndata; i++)
                    modulif[i] = (float) moduli[i];
                if (dim == 0)
                    pmeBsplineModuliX.upload(modulif);
                else if (dim == 1)
                    pmeBsplineModuliY.upload(modulif);
                else
                    pmeBsplineModuliZ.upload(modulif);
            }
        }
        if (useESP) {
            if (!haveEspCoeffs)
                throw OpenMMException("Internal error: ESP coefficients were not initialized for Amoeba ESP upload path.");
            espSpreadCoeffs.upload(espCoeffs.spread_coeffs);
            espSpreadDerCoeffs.upload(espCoeffs.spread_der_coeffs);
            espSpreadDer2Coeffs.upload(espCoeffs.spread_der2_coeffs);
            espSpreadDer3Coeffs.upload(espCoeffs.spread_der3_coeffs);
            espSplitChebCoeffs.upload(toFloatVector(espCoeffs.split_fourier_cheb_coeffs));
            vector<float> bn0EnergyTable, bn1ScaleTable, bn2ScaleTable, bn3ScaleTable, bn4ScaleTable, bn5ScaleTable;
            vector<float> c3Moduli;
            if (c3) {
                c3Moduli = amoebaC3P5::inverseModuli(*c3, gridSizeX);
                espInvModuliX.upload(c3Moduli);
                espInvModuliY.upload(c3Moduli);
                espInvModuliZ.upload(c3Moduli);
                std::array<std::vector<float>, 6> direct, correction;
                amoebaC3P5::tables(*c3, EspRealNumTablePoints, direct, correction);
                bn0EnergyTable.swap(direct[0]);
                bn1ScaleTable.swap(direct[1]);
                bn2ScaleTable.swap(direct[2]);
                bn3ScaleTable.swap(direct[3]);
                bn4ScaleTable.swap(direct[4]);
                bn5ScaleTable.swap(direct[5]);
            }
            else {
                pswf::Prolate0Data pdataW = pswf::prolate0_prepare(espCoeffs.c_w);
                const bool useAliasedModuli = shouldUseAmoebaEspAliasedModuli();
                const int moduliDerivativeOrder = getAmoebaEspDiagnosticModuliDerivativeOrder();
                espInvModuliX.upload(computeEspInverseModuli(gridSizeX, espOrder, pdataW, espCoeffs.c_w, espCoeffs.lambda_w, moduliDerivativeOrder, useAliasedModuli));
                espInvModuliY.upload(computeEspInverseModuli(gridSizeY, espOrder, pdataW, espCoeffs.c_w, espCoeffs.lambda_w, moduliDerivativeOrder, useAliasedModuli));
                espInvModuliZ.upload(computeEspInverseModuli(gridSizeZ, espOrder, pdataW, espCoeffs.c_w, espCoeffs.lambda_w, moduliDerivativeOrder, useAliasedModuli));
                buildEspAmoebaDirectTables(espCoeffs, force.getCutoffDistance(), EspRealNumTablePoints, bn0EnergyTable, bn1ScaleTable, bn2ScaleTable, bn3ScaleTable, &bn4ScaleTable, &bn5ScaleTable);
            }
            espBn0EnergyTable.upload(bn0EnergyTable);
            if (splineCoulomb) {
                const double* values = chargeFit ? chargeNearData::values : hippoC5NearData::values;
                const vector<double> expected(values, values+hippoC5NearData::intervals*10);
                espBn1ScaleTable.upload(expected);
                vector<double> actual;
                espBn1ScaleTable.download(actual);
                if (actual != expected)
                    throw OpenMMException("AMOEBA C5 spline CUDA coefficient readback differs");
            }
            else
                espBn1ScaleTable.upload(bn1ScaleTable);
            espBn2ScaleTable.upload(bn2ScaleTable);
            espBn3ScaleTable.upload(bn3ScaleTable);
            if (useEspPackedBn123ScaleTable) {
                vector<mm_float4> bn123ScaleTable(bn1ScaleTable.size());
                for (int i = 0; i < (int) bn123ScaleTable.size(); i++)
                    bn123ScaleTable[i] = mm_float4(bn1ScaleTable[i], bn2ScaleTable[i], bn3ScaleTable[i], 0.0f);
                espBn123ScaleTable.upload(bn123ScaleTable);
                if (c3) {
                    vector<mm_float4> downloaded;
                    espBn123ScaleTable.download(downloaded);
                    for (int i = 0; i < (int) bn123ScaleTable.size(); i++) {
                        const mm_float4& actual = downloaded[i];
                        const mm_float4& expected = bn123ScaleTable[i];
                        if (actual.x != expected.x || actual.y != expected.y ||
                            actual.z != expected.z || actual.w != expected.w)
                            throw OpenMMException("AMOEBA C3: packed near-field table readback differs");
                    }
                }
            }
            espBn4ScaleTable.upload(bn4ScaleTable);
            espBn5ScaleTable.upload(bn5ScaleTable);
            if (c3) {
                vector<float> downloaded;
                const auto check = [&downloaded](ComputeArray& buffer, const vector<float>& expected) {
                    buffer.download(downloaded);
                    if (downloaded != expected)
                        throw OpenMMException("AMOEBA C3: GPU coefficient readback differs");
                };
                check(espInvModuliX, c3Moduli);
                check(espInvModuliY, c3Moduli);
                check(espInvModuliZ, c3Moduli);
                check(espSpreadCoeffs, espCoeffs.spread_coeffs);
                check(espSpreadDerCoeffs, espCoeffs.spread_der_coeffs);
                check(espSpreadDer2Coeffs, espCoeffs.spread_der2_coeffs);
                check(espSpreadDer3Coeffs, espCoeffs.spread_der3_coeffs);
                check(espSplitChebCoeffs, toFloatVector(espCoeffs.split_fourier_cheb_coeffs));
                check(espBn0EnergyTable, bn0EnergyTable);
                if (!splineCoulomb)
                    check(espBn1ScaleTable, bn1ScaleTable);
                check(espBn2ScaleTable, bn2ScaleTable);
                check(espBn3ScaleTable, bn3ScaleTable);
                check(espBn4ScaleTable, bn4ScaleTable);
                check(espBn5ScaleTable, bn5ScaleTable);
                std::ostringstream config;
                config.imbue(std::locale::classic());
                config << std::setprecision(16)
                       << "{\"P_charge\":5,\"scalar_smoothness\":" << c3->source->scalarSmoothness
                       << ",\"window_endpoint_order\":" << c3->source->windowSmoothness
                       << ",\"P_induced_pair\":" << (mixed4 ? 4 : 5)
                       << ",\"P_cross\":5,\"P4_readback\":" << (mixed4 ? "true" : "false")
                       << ",\"window_degree\":" << c3->source->order[0]-1 << ",\"subcells\":" << c3->source->subcells
                       << ",\"electrostatic_grid\":[" << gridSizeX << "," << gridSizeY << "," << gridSizeZ << "]"
                       << ",\"cutoff_nm\":" << cutoffDistance << ",\"q_cut\":" << c3->source->reciprocalCut
                       << ",\"c_s\":" << c3->source->cs << ",\"c_w\":" << c3->source->cw
                       << ",\"near_mode\":\"" << (splineCoulomb ? "spline8" : (analyticCoulomb ? "analytic" : "table"))
                       << "\",\"table_points\":" << (splineCoulomb ? hippoC5NearData::intervals : (analyticCoulomb ? 0 : EspRealNumTablePoints))
                       << ",\"spline_fingerprint\":" << hippoC3::quote(splineCoulomb ?
                            (chargeFit ? chargeNearData::tableFingerprint : hippoC5NearData::tableFingerprint) : "unused")
                       << ",\"readback_exact\":true,\"loaded_file_fingerprint\":" << hippoC3::quote(c3->source->fingerprint)
                       << ",\"coefficient_path\":" << hippoC3::quote(c3->source->path)
                       << ",\"coefficient_id\":" << hippoC3::quote(c3->source->id)
                       << "}";
                std::cerr << "AMOEBA_ESP_C3_CONFIG " << config.str() << std::endl;
            }
            if (useEspDirectPolyBn123) {
                const pswf::EspDirectPolyBasis basis = (useEspDirectPolyChebyshev ? pswf::EspDirectPolyBasis::Chebyshev : pswf::EspDirectPolyBasis::Monomial);
                if (useEspDirectPolyPackedBn123) {
                    if (useDoubleDirectPolyCoeffs) {
                        if (espBn123DirectPolyPackedCoeffsHostDouble.empty()) {
                            pswf::EspDirectPackedPiecewisePolyApproxDouble packed = pswf::build_esp_direct_packed_piecewise_poly_approx_double(espCoeffs, espDirectPolyNumSegments, espDirectPolyOrder, basis);
                            espBn123DirectPolyPackedCoeffsHostDouble = packed.bn123_coeffs;
                        }
                        espBn123DirectPolyPackedCoeffs.upload(espBn123DirectPolyPackedCoeffsHostDouble);
                    }
                    else {
                        if (espBn123DirectPolyPackedCoeffsHost.empty()) {
                            pswf::EspDirectPackedPiecewisePolyApprox packed = pswf::build_esp_direct_packed_piecewise_poly_approx(espCoeffs, espDirectPolyNumSegments, espDirectPolyOrder, basis);
                            espBn123DirectPolyPackedCoeffsHost = packed.bn123_coeffs;
                        }
                        espBn123DirectPolyPackedCoeffs.upload(espBn123DirectPolyPackedCoeffsHost);
                    }
                }
                else if (useDoubleDirectPolyCoeffs) {
                    pswf::EspDirectPiecewisePolyApproxDouble approx = pswf::build_esp_direct_piecewise_poly_approx_double(espCoeffs, espDirectPolyNumSegments, espDirectPolyOrder, basis);
                    espBn1DirectPolyCoeffs.upload(approx.bn1_coeffs);
                    espBn2DirectPolyCoeffs.upload(approx.bn2_coeffs);
                    espBn3DirectPolyCoeffs.upload(approx.bn3_coeffs);
                }
                else {
                    pswf::EspDirectPiecewisePolyApprox approx = pswf::build_esp_direct_piecewise_poly_approx(espCoeffs, espDirectPolyNumSegments, espDirectPolyOrder, basis);
                    espBn1DirectPolyCoeffs.upload(approx.bn1_coeffs);
                    espBn2DirectPolyCoeffs.upload(approx.bn2_coeffs);
                    espBn3DirectPolyCoeffs.upload(approx.bn3_coeffs);
                }
            }
        }
    }

    // Add an interaction to the default nonbonded kernel.  This doesn't actually do any calculations.  It's
    // just so that NonbondedUtilities will build the exclusion flags and maintain the neighbor list.
    
    cc.getNonbondedUtilities().addInteraction(usePME, usePME, true, force.getCutoffDistance(), exclusions, "", force.getForceGroup());
    cc.getNonbondedUtilities().setUsePadding(false);
    cc.addForce(new ForceInfo(force));
    registerMultiGpuKernel();
}

void CommonCalcAmoebaMultipoleForceKernel::initializeScaleFactors() {
    hasInitializedScaleFactors = true;
    NonbondedUtilities& nb = cc.getNonbondedUtilities();
    
    // Figure out the covalent flag values to use for each atom pair.

    vector<mm_int2> exclusionTiles;
    nb.getExclusionTiles().download(exclusionTiles);
    map<pair<int, int>, int> exclusionTileMap;
    for (int i = 0; i < (int) exclusionTiles.size(); i++) {
        mm_int2 tile = exclusionTiles[i];
        exclusionTileMap[make_pair(tile.x, tile.y)] = i;
    }
    covalentFlags.resize(nb.getExclusions().getSize());
    vector<mm_int2> covalentFlagsVec(nb.getExclusions().getSize(), mm_int2(0, 0));
    for (mm_int4 values : covalentFlagValues) {
        int atom1 = values.x;
        int atom2 = values.y;
        int value = values.z;
        int x = atom1/ComputeContext::TileSize;
        int offset1 = atom1-x*ComputeContext::TileSize;
        int y = atom2/ComputeContext::TileSize;
        int offset2 = atom2-y*ComputeContext::TileSize;
        int f1 = (value == 0 || value == 1 ? 1 : 0);
        int f2 = (value == 0 || value == 2 ? 1 : 0);
        if (x == y) {
            int index = exclusionTileMap[make_pair(x, y)]*ComputeContext::TileSize;
            covalentFlagsVec[index+offset1].x |= f1<<offset2;
            covalentFlagsVec[index+offset1].y |= f2<<offset2;
            covalentFlagsVec[index+offset2].x |= f1<<offset1;
            covalentFlagsVec[index+offset2].y |= f2<<offset1;
        }
        else if (x > y) {
            int index = exclusionTileMap[make_pair(x, y)]*ComputeContext::TileSize;
            covalentFlagsVec[index+offset1].x |= f1<<offset2;
            covalentFlagsVec[index+offset1].y |= f2<<offset2;
        }
        else {
            int index = exclusionTileMap[make_pair(y, x)]*ComputeContext::TileSize;
            covalentFlagsVec[index+offset2].x |= f1<<offset1;
            covalentFlagsVec[index+offset2].y |= f2<<offset1;
        }
    }
    covalentFlags.upload(covalentFlagsVec);
    
    // Do the same for the polarization flags.
    
    polarizationGroupFlags.resize(nb.getExclusions().getSize());
    vector<unsigned int> polarizationGroupFlagsVec(nb.getExclusions().getSize(), 0);
    for (mm_int2 values : polarizationFlagValues) {
        int atom1 = values.x;
        int atom2 = values.y;
        int x = atom1/ComputeContext::TileSize;
        int offset1 = atom1-x*ComputeContext::TileSize;
        int y = atom2/ComputeContext::TileSize;
        int offset2 = atom2-y*ComputeContext::TileSize;
        if (x == y) {
            int index = exclusionTileMap[make_pair(x, y)]*ComputeContext::TileSize;
            polarizationGroupFlagsVec[index+offset1] |= 1<<offset2;
            polarizationGroupFlagsVec[index+offset2] |= 1<<offset1;
        }
        else if (x > y) {
            int index = exclusionTileMap[make_pair(x, y)]*ComputeContext::TileSize;
            polarizationGroupFlagsVec[index+offset1] |= 1<<offset2;
        }
        else {
            int index = exclusionTileMap[make_pair(y, x)]*ComputeContext::TileSize;
            polarizationGroupFlagsVec[index+offset2] |= 1<<offset1;
        }
    }
    polarizationGroupFlags.upload(polarizationGroupFlagsVec);
}

double CommonCalcAmoebaMultipoleForceKernel::execute(ContextImpl& context, bool includeForces, bool includeEnergy) {
    ContextSelector selector(cc);
    const bool debugStages = shouldDebugAmoebaPmeStages();
    const bool debugStageSync = shouldDebugAmoebaPmeStageSync();
    const bool debugEnergyBuffer = shouldDebugAmoebaEnergyBuffer();
    double fixedFft=0, fixedSpread=0, cacheTime=0;
    const bool doPmeProfile = usePME && profilePmeEnabled && (++jointProfileStep>100) && (jointProfileStep<=132);
    espIterSpreadBinsValid = false;
    if (doPmeProfile) {
        profilePmeActive = true;
        profileFixedReciprocal = 0.0;
        profileFixedDirect = 0.0;
        profileInitialInducedReciprocal = 0.0;
        profileIterativeDirect = 0.0;
        profileIterativeDirectClear = 0.0;
        profileIterativeDirectClearField = 0.0;
        profileIterativeDirectClearFieldPolar = 0.0;
        profileIterativeDirectClearOther = 0.0;
        profileIterativeDirectKernel = 0.0;
        profileIterativeReciprocal = 0.0;
        profileIterativeDiis = 0.0;
        profileIterativeDiisRecord = 0.0;
        profileIterativeDiisBuild = 0.0;
        profileIterativeDiisSolve = 0.0;
        profileIterativeDiisConvergence = 0.0;
        profileIterativeDiisUpdate = 0.0;
        profileIterativeDiisGpuSync = 0.0;
        profileIterativeRecipClear = 0.0;
        profileIterativeRecipSpreadKernel = 0.0;
        profileIterativeRecipFinish = 0.0;
        profileIterativeRecipFFT = 0.0;
        profileIterativeRecipConvolution = 0.0;
        profileIterativeRecipTargetIfft = 0.0;
        profileIterativeRecipTargetRecover = 0.0;
        profileIterativeRecipRecord = 0.0;
        profileIterativeRecipBinBuild = 0.0;
        profileFinalDirect = 0.0;
        profileFinalReciprocal = 0.0;
        profileMapTorque = 0.0;
        profileFixedRecipSource = 0.0;
        profileFixedRecipConvolution = 0.0;
        profileFixedRecipTarget = 0.0;
        profileFixedRecipTargetPrep = 0.0;
        profileFixedRecipTargetIfft = 0.0;
        profileFixedRecipTargetRecover = 0.0;
        profileFixedRecipTargetPotentialRecover = 0.0;
        profileFixedRecipTargetTransformRecover = 0.0;
        profileInitialInducedSource = 0.0;
        profileInitialInducedConvolution = 0.0;
        profileInitialInducedTarget = 0.0;
        profileInitialInducedSpread = 0.0;
        profileInitialInducedFFT = 0.0;
        profileInitialInducedClear = 0.0;
        profileInitialInducedSpreadKernel = 0.0;
        profileInitialInducedFinish = 0.0;
        profileInitialInducedTargetIfft = 0.0;
        profileInitialInducedTargetRecover = 0.0;
        profileFinalRecipTransform = 0.0;
        profileFinalRecipForce = 0.0;
        profileFinalRecipEspSelfHost = 0.0;
        profileMultiGpuBarrier = 0.0;
        profileMultiGpuFixedRecipBarrier = 0.0;
        profileMultiGpuFixedDirectBarrier = 0.0;
        profileMultiGpuIterativeRecipBarrier = 0.0;
        profileMultiGpuFixedReduce = 0.0;
        profileMultiGpuInitialBroadcast = 0.0;
        profileMultiGpuFixedReducePeerCopy = 0.0;
        profileMultiGpuFixedReduceSum = 0.0;
        profileMultiGpuInitialBroadcastPeerCopy = 0.0;
        profileMultiGpuIterativeReduce = 0.0;
        profileMultiGpuIterativeBroadcast = 0.0;
        profileMultiGpuIterativeReducePeerCopy = 0.0;
        profileMultiGpuIterativeReduceSum = 0.0;
        profileMultiGpuIterativeBroadcastPeerCopy = 0.0;
        profileMultiGpuReciprocalGridReduce = 0.0;
        profileMultiGpuReciprocalGridReducePeerCopy = 0.0;
        profileMultiGpuReciprocalGridReduceSum = 0.0;
        profileMultiGpuReciprocalGridBroadcast = 0.0;
        profileMultiGpuReciprocalGridBroadcastPeerCopy = 0.0;
        profileMultiGpuPotentialGather = 0.0;
        profileMultiGpuPotentialGatherPeerCopy = 0.0;
        profileIterativeCalls = 0;
    }
    auto profiledBarrier = [&](double* siteProfile) {
        if (doPmeProfile) {
            auto start = std::chrono::high_resolution_clock::now();
            multiGpuPhaseBarrier();
            auto end = std::chrono::high_resolution_clock::now();
            double elapsed = std::chrono::duration<double>(end-start).count();
            profileMultiGpuBarrier += elapsed;
            if (siteProfile != NULL)
                *siteProfile += elapsed;
        }
        else
            multiGpuPhaseBarrier();
    };
    if (!hasInitializedScaleFactors) {
        initializeScaleFactors();
        for (auto impl : context.getForceImpls()) {
            AmoebaGeneralizedKirkwoodForceImpl* gkImpl = dynamic_cast<AmoebaGeneralizedKirkwoodForceImpl*>(impl);
            if (gkImpl != NULL) {
                gkKernel = dynamic_cast<CommonCalcAmoebaGeneralizedKirkwoodForceKernel*>(&gkImpl->getKernel().getImpl());
                recordInducedDipolesKernel->setArg(2, gkKernel->getField());
                recordInducedDipolesKernel->setArg(3, gkKernel->getInducedDipoles());
                recordInducedDipolesKernel->setArg(4, gkKernel->getInducedDipolesPolar());
                computeFixedFieldKernel->setArg(8, gkKernel->getBornRadii());
                computeFixedFieldKernel->setArg(9, gkKernel->getField());
                if (polarizationType != AmoebaMultipoleForce::Direct) {
                    computeInducedFieldKernel->setArg(8, gkKernel->getInducedField());
                    computeInducedFieldKernel->setArg(9,  gkKernel->getInducedFieldPolar());
                    computeInducedFieldKernel->setArg(10, gkKernel->getInducedDipoles());
                    computeInducedFieldKernel->setArg(11, gkKernel->getInducedDipolesPolar());
                    computeInducedFieldKernel->setArg(12, gkKernel->getBornRadii());
                }
                if (polarizationType == AmoebaMultipoleForce::Extrapolated) {
                    initExtrapolatedKernel->setArg(6, gkKernel->getInducedDipoles());
                    initExtrapolatedKernel->setArg(7, gkKernel->getInducedDipolesPolar());
                    iterateExtrapolatedKernel->setArg(11, gkKernel->getInducedDipoles());
                    iterateExtrapolatedKernel->setArg(12, gkKernel->getInducedDipolesPolar());
                    iterateExtrapolatedKernel->setArg(17, gkKernel->getInducedField());
                    iterateExtrapolatedKernel->setArg(18, gkKernel->getInducedFieldPolar());
                    computeExtrapolatedKernel->setArg(4, gkKernel->getInducedDipoles());
                    computeExtrapolatedKernel->setArg(5, gkKernel->getInducedDipolesPolar());
                }
                break;
            }
        }
    }
    NonbondedUtilities& nb = cc.getNonbondedUtilities();
    const bool debugEnergySyncOnly = false;
    const string debugEnergySyncStage;
    auto debugPrintAmoebaEnergyBuffer = [&](const string& stage) {
        const bool doStageSync = debugEnergySyncOnly && (debugEnergySyncStage.empty() || debugEnergySyncStage == stage);
        if (!debugEnergyBuffer && !doStageSync)
            return;
        ComputeEvent syncEvent = cc.createEvent();
        syncEvent->enqueue();
        syncEvent->wait();
        if (doStageSync && !debugEnergyBuffer)
            return;
        double sum = 0.0;
        bool finite = true;
        if (cc.getEnergyBuffer().getElementSize() == (int) sizeof(double)) {
            vector<double> energyHost(cc.getEnergyBuffer().getSize());
            cc.getEnergyBuffer().download(energyHost.data());
            for (double value : energyHost) {
                sum += value;
                finite = finite && std::isfinite(value);
            }
        }
        else {
            vector<float> energyHost(cc.getEnergyBuffer().getSize());
            cc.getEnergyBuffer().download(energyHost.data());
            for (float value : energyHost) {
                sum += value;
                finite = finite && std::isfinite(value);
            }
        }
        cerr << "AMOEBA_ENERGY_BUFFER stage=" << stage << " sum=" << setprecision(16) << sum
             << " finite=" << (finite ? 1 : 0) << " useESP=" << (useESP ? 1 : 0) << endl;
    };
    auto debugPrintAmoebaDirectDecomp = [&](const string& stage) {
        if (!debugDirectDecompEnabled)
            return;
        static const char* channelNames[NumDirectDecompChannels] = {"CC", "CD", "DD", "CQ", "DQ", "QQ", "SELF"};
        ComputeEvent syncEvent = cc.createEvent();
        syncEvent->enqueue();
        syncEvent->wait();
        cerr << "AMOEBA_DIRECT_DECOMP stage=" << stage << " useESP=" << (useESP ? 1 : 0);
        if (debugDirectEnergyDecomp.getElementSize() == (int) sizeof(double)) {
            vector<double> host(debugDirectEnergyDecomp.getSize());
            debugDirectEnergyDecomp.download(host.data());
            double total = 0.0;
            for (int channel = 0; channel < NumDirectDecompChannels; channel++) {
                double sum = host[channel];
                total += sum;
                cerr << " " << channelNames[channel] << "=" << setprecision(16) << sum;
            }
            cerr << " total=" << setprecision(16) << total;
        }
        else {
            vector<float> host(debugDirectEnergyDecomp.getSize());
            debugDirectEnergyDecomp.download(host.data());
            double total = 0.0;
            for (int channel = 0; channel < NumDirectDecompChannels; channel++) {
                double sum = host[channel];
                total += sum;
                cerr << " " << channelNames[channel] << "=" << setprecision(16) << sum;
            }
            cerr << " total=" << setprecision(16) << total;
        }
        cerr << endl;
    };
    auto debugPrintAmoebaDirectForceDecomp = [&](const string& stage) {
        if (!debugDirectForceDecompEnabled)
            return;
        static const char* channelNames[NumDirectDecompChannels] = {"CC", "CD", "DD", "CQ", "DQ", "QQ", "SELF"};
        ComputeEvent syncEvent = cc.createEvent();
        syncEvent->enqueue();
        syncEvent->wait();
        vector<unsigned long long> host(debugDirectForceDecomp.getSize());
        debugDirectForceDecomp.download(host.data());
        const double scale = 1.0/(double) 0x100000000;
        const int padded = cc.getPaddedNumAtoms();
        const int atoms = numMultipoles;
        cerr << "AMOEBA_DIRECT_FORCE_DECOMP stage=" << stage << " useESP=" << (useESP ? 1 : 0);
        for (int channel = 0; channel < NumDirectDecompChannels; channel++) {
            double l2 = 0.0;
            double maxAbs = 0.0;
            int base = channel*3*padded;
            for (int atom = 0; atom < atoms; atom++) {
                double fx = scale*(long long) host[base+atom];
                double fy = scale*(long long) host[base+padded+atom];
                double fz = scale*(long long) host[base+2*padded+atom];
                double norm2 = fx*fx + fy*fy + fz*fz;
                l2 += norm2;
                maxAbs = max(maxAbs, sqrt(norm2));
            }
            cerr << " " << channelNames[channel] << "_l2=" << setprecision(16) << sqrt(l2)
                 << " " << channelNames[channel] << "_max=" << setprecision(16) << maxAbs;
        }
        cerr << endl;
    };
    auto debugPrintAmoebaFinalDipoles = [&](const string& stage) {
        (void) stage;
    };
    auto debugPrintAmoebaReciprocalQQDecomp = [&](const string& stage) {
        if (!debugReciprocalQQDecompEnabled)
            return;
        ComputeEvent syncEvent = cc.createEvent();
        syncEvent->enqueue();
        syncEvent->wait();
        cerr << "AMOEBA_RECP_QQ_DECOMP stage=" << stage << " useESP=" << (useESP ? 1 : 0);
        if (debugReciprocalQQEnergy.getElementSize() == (int) sizeof(double)) {
            vector<double> host(debugReciprocalQQEnergy.getSize());
            debugReciprocalQQEnergy.download(host.data());
            const int padded = cc.getPaddedNumAtoms();
            const int atoms = numMultipoles;
            double labSum = 0.0;
            double fracSum = 0.0;
            for (int atom = 0; atom < padded; atom++) {
                const double lab = host[2*atom];
                const double frac = host[2*atom+1];
                if (atom < atoms) {
                    labSum += lab;
                    fracSum += frac;
                }
            }
            cerr << " lab=" << setprecision(16) << labSum << " frac=" << setprecision(16) << fracSum;
        }
        else {
            vector<float> host(debugReciprocalQQEnergy.getSize());
            debugReciprocalQQEnergy.download(host.data());
            const int padded = cc.getPaddedNumAtoms();
            const int atoms = numMultipoles;
            double labSum = 0.0;
            double fracSum = 0.0;
            for (int atom = 0; atom < padded; atom++) {
                const double lab = host[2*atom];
                const double frac = host[2*atom+1];
                if (atom < atoms) {
                    labSum += lab;
                    fracSum += frac;
                }
            }
            cerr << " lab=" << setprecision(16) << labSum << " frac=" << setprecision(16) << fracSum;
        }
        cerr << endl;
    };
    
    // Compute the lab frame moments.

    computeMomentsKernel->execute(cc.getNumAtoms());
    int startTileIndex = nb.getStartTileIndex();
    int numTileIndices = nb.getNumTiles();
    int numForceThreadBlocks = nb.getNumForceThreadBlocks();
    electrostaticsKernel->setArg(7, startTileIndex);
    electrostaticsKernel->setArg(8, numTileIndices);
    computeFixedFieldKernel->setArg(6, startTileIndex);
    computeFixedFieldKernel->setArg(7, numTileIndices);
    if (!pmeGrid1.isInitialized()) {
        // Compute induced dipoles.
        
        if (gkKernel != NULL)
            gkKernel->computeBornRadii(torque, labDipoles, labQuadrupoles, inducedDipole, inducedDipolePolar, dampingAndThole, covalentFlags, polarizationGroupFlags);
        computeFixedFieldKernel->execute(numForceThreadBlocks*fixedFieldThreads, fixedFieldThreads);
        recordInducedDipolesKernel->execute(cc.getNumAtoms());
        
        // Iterate until the dipoles converge.
        
        if (polarizationType == AmoebaMultipoleForce::Extrapolated)
            computeExtrapolatedDipoles();
        for (int i = 0; i < maxInducedIterations; i++) {
            computeInducedField();
            bool converged = iterateDipolesByDIIS(i);
            if (converged)
                break;
        }
        
        // Compute electrostatic force.
        
        electrostaticsKernel->execute(numForceThreadBlocks*electrostaticsThreads, electrostaticsThreads);
        if (gkKernel != NULL)
            gkKernel->finishComputation();
    }
    else {
        // Compute reciprocal box vectors.
        
        Vec3 a, b, c;
        cc.getPeriodicBoxVectors(a, b, c);
        mm_double4 recipBoxVectors[3];
        cc.computeReciprocalBoxVectors(recipBoxVectors);
        if (cc.getUseDoublePrecision()) {
            mm_double4 boxVectors[] = {mm_double4(a[0], a[1], a[2], 0), mm_double4(b[0], b[1], b[2], 0), mm_double4(c[0], c[1], c[2], 0)};
            pmeConvolutionKernel->setArg(4, mm_double4(a[0], b[1], c[2], 0));
            for (int i = 0; i < 3; i++) {
                pmeTransformMultipolesKernel->setArg(4+i, recipBoxVectors[i]);
                pmeTransformPotentialKernel->setArg(2+i, recipBoxVectors[i]);
                pmeTransformThirdPotentialKernel->setArg(1+i, recipBoxVectors[i]);
                pmeSpreadFixedMultipolesKernel->setArg(4+i, boxVectors[i]);
                pmeSpreadFixedMultipolesKernel->setArg(7+i, recipBoxVectors[i]);
                pmeSpreadInducedDipolesKernel->setArg(4+i, boxVectors[i]);
                pmeSpreadInducedDipolesKernel->setArg(7+i, recipBoxVectors[i]);
                if (useEspBinnedIterSpread) {
                    ComputeKernel binnedKernel = binnedIterSpreadKernel;
                    if (binnedKernel != NULL) {
                        binnedKernel->setArg(8+i, boxVectors[i]);
                        binnedKernel->setArg(11+i, recipBoxVectors[i]);
                    }
                }
                if (useEspInducedGeometryCache)
                    pmeSpreadInducedDipolesCachedKernel->setArg(7+i, recipBoxVectors[i]);
                if (useEspGromacsCachedSpread)
                    pmeSpreadInducedDipolesCachedGromacsKernel->setArg(7+i, recipBoxVectors[i]);
                if (useEspInducedGeometryCache && pmeInducedFieldCachedKernel != NULL)
                    pmeInducedFieldCachedKernel->setArg(9+i, recipBoxVectors[i]);
                if (useEspGromacsCachedFieldRecover)
                    pmeInducedFieldCachedGromacsKernel->setArg(9+i, recipBoxVectors[i]);
                if (useEspInducedGeometryCache) {
                    updateInducedReciprocalGeometryCacheKernel->setArg(5+i, boxVectors[i]);
                    updateInducedReciprocalGeometryCacheKernel->setArg(8+i, recipBoxVectors[i]);
                }
                pmeConvolutionKernel->setArg(5+i, recipBoxVectors[i]);
                pmeFixedPotentialKernel->setArg(6+i, boxVectors[i]);
                pmeFixedPotentialKernel->setArg(9+i, recipBoxVectors[i]);
                pmeInducedPotentialKernel->setArg(5+i, boxVectors[i]);
                pmeInducedPotentialKernel->setArg(8+i, recipBoxVectors[i]);
                if (useESP) {
                    espSpreadFixedComponentKernel->setArg(5+i, boxVectors[i]);
                    espSpreadFixedComponentKernel->setArg(8+i, recipBoxVectors[i]);
                    espSpreadLabDipoleComponentKernel->setArg(4+i, boxVectors[i]);
                    espSpreadLabDipoleComponentKernel->setArg(7+i, recipBoxVectors[i]);
                    espSpreadInducedComponentKernel->setArg(4+i, boxVectors[i]);
                    espSpreadInducedComponentKernel->setArg(7+i, recipBoxVectors[i]);
                    espSpreadLabQuadrupoleComponentKernel->setArg(4+i, boxVectors[i]);
                    espSpreadLabQuadrupoleComponentKernel->setArg(7+i, recipBoxVectors[i]);
                    espSpreadFractionalQuadrupolesKernel->setArg(3+i, boxVectors[i]);
                    espSpreadFractionalQuadrupolesKernel->setArg(6+i, recipBoxVectors[i]);
                    espApplyCartesianDerivativeKernel->setArg(6+i, recipBoxVectors[i]);
                    espInterpolatePhiComponentKernel->setArg(4+i, boxVectors[i]);
                    espInterpolatePhiComponentKernel->setArg(7+i, recipBoxVectors[i]);
                    espInterpolateCphiComponentKernel->setArg(4+i, boxVectors[i]);
                    espInterpolateCphiComponentKernel->setArg(7+i, recipBoxVectors[i]);
                    espComputeFixedFieldKernel->setArg(4+i, recipBoxVectors[i]);
                }
                pmeFixedForceKernel->setArg(10+i, recipBoxVectors[i]);
                pmeInducedForceKernel->setArg(15+i, recipBoxVectors[i]);
                if (polarizationType != AmoebaMultipoleForce::Direct)
                    pmeRecordInducedFieldDipolesKernel->setArg(6+i, recipBoxVectors[i]);
            }
            if (debugReciprocalQQDecompEnabled) {
                pmeFixedForceKernel->setArg(13, debugReciprocalQQEnergy);
                pmeInducedForceKernel->setArg(18, debugReciprocalQQEnergy);
            }
        }
        else {
            mm_float4 recipBoxVectorsFloat[3];
            recipBoxVectorsFloat[0] = mm_float4((float) recipBoxVectors[0].x, 0, 0, 0);
            recipBoxVectorsFloat[1] = mm_float4((float) recipBoxVectors[1].x, (float) recipBoxVectors[1].y, 0, 0);
            recipBoxVectorsFloat[2] = mm_float4((float) recipBoxVectors[2].x, (float) recipBoxVectors[2].y, (float) recipBoxVectors[2].z, 0);
            mm_float4 boxVectors[] = {mm_float4(a[0], a[1], a[2], 0), mm_float4(b[0], b[1], b[2], 0), mm_float4(c[0], c[1], c[2], 0)};
            pmeConvolutionKernel->setArg(4, mm_float4(a[0], b[1], c[2], 0));
        if (mixed4) jConv->setArg(4, mm_float4(a[0], b[1], c[2], 0));
            for (int i = 0; i < 3; i++) {
                pmeTransformMultipolesKernel->setArg(4+i, recipBoxVectorsFloat[i]);
                pmeTransformPotentialKernel->setArg(2+i, recipBoxVectorsFloat[i]);
                pmeTransformThirdPotentialKernel->setArg(1+i, recipBoxVectorsFloat[i]);
                pmeSpreadFixedMultipolesKernel->setArg(4+i, boxVectors[i]);
                pmeSpreadFixedMultipolesKernel->setArg(7+i, recipBoxVectorsFloat[i]);
                pmeSpreadInducedDipolesKernel->setArg(4+i, boxVectors[i]);
                pmeSpreadInducedDipolesKernel->setArg(7+i, recipBoxVectorsFloat[i]);
                if (useEspBinnedIterSpread) {
                    ComputeKernel binnedKernel = binnedIterSpreadKernel;
                    if (binnedKernel != NULL) {
                        binnedKernel->setArg(8+i, boxVectors[i]);
                        binnedKernel->setArg(11+i, recipBoxVectorsFloat[i]);
                    }
                }
                if (useEspInducedGeometryCache)
                    pmeSpreadInducedDipolesCachedKernel->setArg(7+i, recipBoxVectorsFloat[i]);
                if (useEspGromacsCachedSpread)
                    pmeSpreadInducedDipolesCachedGromacsKernel->setArg(7+i, recipBoxVectorsFloat[i]);
                if (useEspInducedGeometryCache && pmeInducedFieldCachedKernel != NULL)
                    pmeInducedFieldCachedKernel->setArg(9+i, recipBoxVectorsFloat[i]);
                if (useEspGromacsCachedFieldRecover)
                    pmeInducedFieldCachedGromacsKernel->setArg(9+i, recipBoxVectorsFloat[i]);
                if (useEspInducedGeometryCache) {
                    updateInducedReciprocalGeometryCacheKernel->setArg(5+i, boxVectors[i]);
                    updateInducedReciprocalGeometryCacheKernel->setArg(8+i, recipBoxVectorsFloat[i]);
                }
                pmeConvolutionKernel->setArg(5+i, recipBoxVectorsFloat[i]);
        if (mixed4) {
                    jConv->setArg(5+i,recipBoxVectorsFloat[i]);
                    jField->setArg(9+i,recipBoxVectorsFloat[i]);
                    jSpread->setArg(7+i,recipBoxVectorsFloat[i]);
                    jCache->setArg(5+i,boxVectors[i]);
                    jCache->setArg(8+i,recipBoxVectorsFloat[i]);
                }
                pmeFixedPotentialKernel->setArg(6+i, boxVectors[i]);
                pmeFixedPotentialKernel->setArg(9+i, recipBoxVectorsFloat[i]);
                pmeInducedPotentialKernel->setArg(5+i, boxVectors[i]);
                pmeInducedPotentialKernel->setArg(8+i, recipBoxVectorsFloat[i]);
                if (useESP) {
                    espSpreadFixedComponentKernel->setArg(5+i, boxVectors[i]);
                    espSpreadFixedComponentKernel->setArg(8+i, recipBoxVectorsFloat[i]);
                    espSpreadLabDipoleComponentKernel->setArg(4+i, boxVectors[i]);
                    espSpreadLabDipoleComponentKernel->setArg(7+i, recipBoxVectorsFloat[i]);
                    espSpreadInducedComponentKernel->setArg(4+i, boxVectors[i]);
                    espSpreadInducedComponentKernel->setArg(7+i, recipBoxVectorsFloat[i]);
                    espSpreadLabQuadrupoleComponentKernel->setArg(4+i, boxVectors[i]);
                    espSpreadLabQuadrupoleComponentKernel->setArg(7+i, recipBoxVectorsFloat[i]);
                    espSpreadFractionalQuadrupolesKernel->setArg(3+i, boxVectors[i]);
                    espSpreadFractionalQuadrupolesKernel->setArg(6+i, recipBoxVectorsFloat[i]);
                    espApplyCartesianDerivativeKernel->setArg(6+i, recipBoxVectorsFloat[i]);
                    espInterpolatePhiComponentKernel->setArg(4+i, boxVectors[i]);
                    espInterpolatePhiComponentKernel->setArg(7+i, recipBoxVectorsFloat[i]);
                    espInterpolateCphiComponentKernel->setArg(4+i, boxVectors[i]);
                    espInterpolateCphiComponentKernel->setArg(7+i, recipBoxVectorsFloat[i]);
                    espComputeFixedFieldKernel->setArg(4+i, recipBoxVectorsFloat[i]);
                }
                pmeFixedForceKernel->setArg(10+i, recipBoxVectorsFloat[i]);
                pmeInducedForceKernel->setArg(15+i, recipBoxVectorsFloat[i]);
                if (polarizationType != AmoebaMultipoleForce::Direct)
                    pmeRecordInducedFieldDipolesKernel->setArg(6+i, recipBoxVectorsFloat[i]);
            }
            if (debugReciprocalQQDecompEnabled) {
                pmeFixedForceKernel->setArg(13, debugReciprocalQQEnergy);
                pmeInducedForceKernel->setArg(18, debugReciprocalQQEnergy);
            }
        }
        auto updateCaches=[&](){
        if (useEspInducedGeometryCache)
            updateInducedReciprocalGeometryCacheKernel->execute(cc.getNumAtoms());
        if (mixed4) jCache->execute(cc.getNumAtoms());
        };
        if(profilePmeActive) cacheTime=timeAndSync(cc,updateCaches); else updateCaches();

        // Reciprocal space calculation.
        
        unsigned int maxTiles = nb.getInteractingTiles().getSize();
        const bool multiGpuPrimaryOwnedDipoles = usePrimaryContextMultiGpuPolarization();
        const bool isPrimaryContext = (cc.getContextIndex() == 0);
        auto runFixedReciprocal = [&]() {
            static bool printedGridPme = false;
            static bool printedGridEsp = false;
            static bool printedConvPme = false;
            static bool printedConvEsp = false;
            const bool useCartesianQuadrupoleRecip = useESP;
            static const int cphiDerivativeOrder[10][3] = {
                {0, 0, 0},
                {1, 0, 0}, {0, 1, 0}, {0, 0, 1},
                {2, 0, 0}, {0, 2, 0}, {0, 0, 2},
                {1, 1, 0}, {1, 0, 1}, {0, 1, 1}
            };
            static const int cartQuadrupoleDerivativeOrder[6][3] = {
                {2, 0, 0}, {0, 2, 0}, {0, 0, 2},
                {1, 1, 0}, {1, 0, 1}, {0, 1, 1}
            };
            auto runFixedRecipSource = [&]() {
                pmeTransformMultipolesKernel->execute(cc.getNumAtoms());
                if (useCartesianQuadrupoleRecip) {
                    if(profilePmeActive) fixedSpread+=timeAndSync(cc,[&](){executeAmoebaEspFixedSpreadKernel(pmeSpreadFixedMultipolesKernel, cc.getNumAtoms());}); else executeAmoebaEspFixedSpreadKernel(pmeSpreadFixedMultipolesKernel, cc.getNumAtoms());
                    if (useFixedPointChargeSpreading())
                        pmeFinishSpreadChargeKernel->execute(pmeGrid1.getSize());
                    if(profilePmeActive) fixedFft+=timeAndSync(cc,[&](){fft->execFFT(pmeGrid1, pmeGrid2, true);}); else fft->execFFT(pmeGrid1, pmeGrid2, true);
                }
                else {
                    if(profilePmeActive) fixedSpread+=timeAndSync(cc,[&](){executeAmoebaEspFixedSpreadKernel(pmeSpreadFixedMultipolesKernel, cc.getNumAtoms());}); else executeAmoebaEspFixedSpreadKernel(pmeSpreadFixedMultipolesKernel, cc.getNumAtoms());
                    if (useFixedPointChargeSpreading())
                        pmeFinishSpreadChargeKernel->execute(pmeGrid1.getSize());
                    if(profilePmeActive) fixedFft+=timeAndSync(cc,[&](){fft->execFFT(pmeGrid1, pmeGrid2, true);}); else fft->execFFT(pmeGrid1, pmeGrid2, true);
                }
            };
            if (profilePmeActive)
                profileFixedRecipSource += timeAndSync(cc, runFixedRecipSource);
            else
                runFixedRecipSource();
            if (shouldDebugAmoebaEspGrid()) {
                bool& printedGrid = (useESP ? printedGridEsp : printedGridPme);
                if (!printedGrid && !useFixedPointChargeSpreading()) {
                    printedGrid = true;
                    ComputeEvent syncEvent = cc.createEvent();
                    syncEvent->enqueue();
                    syncEvent->wait();
                    const int gridElements = gridSizeX*gridSizeY*gridSizeZ;
                    cerr << "AMOEBA_ESP_GRID stage=spread useESP=" << (useESP ? 1 : 0) << " gridElements=" << gridElements << endl;
                    if (cc.getUseDoublePrecision()) {
                        vector<double> spreadHost(2*gridElements);
                        pmeGrid1.download(spreadHost.data());
                        cerr << "spread_grid_l2=" << setprecision(10) << fixed << computeComplexGridL2(spreadHost) << endl;
                        printVectorSlice("spread_grid_head[0:8]=", spreadHost, 8);
                    }
                    else {
                        vector<float> spreadHost(2*gridElements);
                        pmeGrid1.download(spreadHost.data());
                        cerr << "spread_grid_l2=" << setprecision(10) << fixed << computeComplexGridL2(spreadHost) << endl;
                        printVectorSlice("spread_grid_head[0:8]=", spreadHost, 8);
                    }
                }
            }
            auto runFixedRecipConvolution = [&]() {
                pmeConvolutionKernel->execute(gridSizeX*gridSizeY*gridSizeZ, 256);
            };
            if (profilePmeActive)
                profileFixedRecipConvolution += timeAndSync(cc, runFixedRecipConvolution);
            else
                runFixedRecipConvolution();
            if (shouldDebugAmoebaEspGrid()) {
                bool& printedConv = (useESP ? printedConvEsp : printedConvPme);
                if (!printedConv && !useFixedPointChargeSpreading()) {
                    printedConv = true;
                    ComputeEvent syncEvent = cc.createEvent();
                    syncEvent->enqueue();
                    syncEvent->wait();
                    const int gridElements = gridSizeX*gridSizeY*gridSizeZ;
                    cerr << "AMOEBA_ESP_GRID stage=convolution useESP=" << (useESP ? 1 : 0) << " gridElements=" << gridElements << endl;
                    if (cc.getUseDoublePrecision()) {
                        vector<double> convHost(2*gridElements);
                        pmeGrid2.download(convHost.data());
                        cerr << "conv_grid_l2=" << setprecision(10) << fixed << computeComplexGridL2(convHost) << endl;
                        printVectorSlice("conv_grid_head[0:8]=", convHost, 8);
                    }
                    else {
                        vector<float> convHost(2*gridElements);
                        pmeGrid2.download(convHost.data());
                        cerr << "conv_grid_l2=" << setprecision(10) << fixed << computeComplexGridL2(convHost) << endl;
                        printVectorSlice("conv_grid_head[0:8]=", convHost, 8);
                    }
                }
            }
            auto runFixedRecipTarget = [&]() {
                if (useCartesianQuadrupoleRecip) {
                    auto runIfft = [&]() {
                        fft->execFFT(pmeGrid2, pmeGrid1, false);
                    };
                    if (profilePmeActive)
                        profileFixedRecipTargetIfft += timeAndSync(cc, runIfft);
                    else
                        runIfft();
                    auto runRecover = [&]() {
                        pmeFixedPotentialKernel->execute(cc.getNumAtoms());
                    };
                    if (profilePmeActive)
                        profileFixedRecipTargetPotentialRecover += timeAndSync(cc, runRecover);
                    else
                        runRecover();
                    auto runTransform = [&]() {
                        pmeTransformPotentialKernel->setArg(0, pmePhi);
                        pmeTransformPotentialKernel->execute(cc.getNumAtoms());
                    };
                    if (profilePmeActive)
                        profileFixedRecipTargetTransformRecover += timeAndSync(cc, runTransform);
                    else
                        runTransform();
                    // NOTE: Do NOT run pmeTransformThirdPotentialKernel here.
                    // The quadrupole force in the QUAD_CART_CONTRACTION path now uses the
                    // standard fractional quadrupole × fractional phi[10..19] × fracToCart
                    // approach. Transforming phi[10..19] to Cartesian would double-count the
                    // coordinate transform (since fracQ already includes A² and fracToCart adds A).
                }
                else {
                    auto runIfft = [&]() {
                        fft->execFFT(pmeGrid2, pmeGrid1, false);
                    };
                    if (profilePmeActive)
                        profileFixedRecipTargetIfft += timeAndSync(cc, runIfft);
                    else
                        runIfft();
                    auto runRecover = [&]() {
                        pmeFixedPotentialKernel->execute(cc.getNumAtoms());
                    };
                    if (profilePmeActive)
                        profileFixedRecipTargetPotentialRecover += timeAndSync(cc, runRecover);
                    else
                        runRecover();
                }
                if (!useCartesianQuadrupoleRecip) {
                    auto runTransform = [&]() {
                        pmeTransformPotentialKernel->setArg(0, pmePhi);
                        pmeTransformPotentialKernel->execute(cc.getNumAtoms());
                    };
                    if (profilePmeActive)
                        profileFixedRecipTargetTransformRecover += timeAndSync(cc, runTransform);
                    else
                        runTransform();
                }
                profileFixedRecipTargetRecover = profileFixedRecipTargetPotentialRecover + profileFixedRecipTargetTransformRecover;
            };
            if (profilePmeActive)
                profileFixedRecipTarget += timeAndSync(cc, runFixedRecipTarget);
            else
                runFixedRecipTarget();
            if (shouldDebugAmoebaEspPhi()) {
                static bool printedPme = false;
                static bool printedEsp = false;
                bool& printed = (useESP ? printedEsp : printedPme);
                if (!printed) {
                    printed = true;
                    ComputeEvent syncEvent = cc.createEvent();
                    syncEvent->enqueue();
                    syncEvent->wait();
                    vector<float> phiHost(20*numMultipoles);
                    vector<float> cphiHost(10*numMultipoles);
                    vector<float> fracDipHost(3*numMultipoles);
                    vector<float> fracQuadHost(6*numMultipoles);
                    vector<float> labQuadHost(5*numMultipoles);
                    vector<double> chargeHost(numMultipoles);
                    pmePhi.download(phiHost);
                    pmeCphi.download(cphiHost);
                    fracDipoles.download(fracDipHost);
                    fracQuadrupoles.download(fracQuadHost);
                    labQuadrupoles.download(labQuadHost);
                    if (cc.getUseDoublePrecision()) {
                        vector<mm_double4> posqHost;
                        cc.getPosq().download(posqHost);
                        for (int atom = 0; atom < numMultipoles; atom++)
                            chargeHost[atom] = posqHost[atom].w;
                    }
                    else {
                        vector<mm_float4> posqHost;
                        cc.getPosq().download(posqHost);
                        for (int atom = 0; atom < numMultipoles; atom++)
                            chargeHost[atom] = posqHost[atom].w;
                    }
                    cerr << "AMOEBA_ESP_DEBUG useESP=" << (useESP ? 1 : 0)
                         << " numMultipoles=" << numMultipoles << endl;
                    cerr << "phi_l2=" << setprecision(10) << fixed << computeVectorL2(phiHost) << endl;
                    cerr << "cphi_l2=" << setprecision(10) << fixed << computeVectorL2(cphiHost) << endl;
                    cerr << "fracDip_l2=" << setprecision(10) << fixed << computeVectorL2(fracDipHost) << endl;
                    cerr << "fracQuad_l2=" << setprecision(10) << fixed << computeVectorL2(fracQuadHost) << endl;
                    double totalChargeEnergy = 0.0;
                    double totalDipoleEnergy = 0.0;
                    double totalQuadrupoleEnergy = 0.0;
                    for (int atom = 0; atom < numMultipoles; atom++) {
                        totalChargeEnergy += 0.5*ONE_4PI_EPS0*chargeHost[atom]*phiHost[atom];
                        totalDipoleEnergy += 0.5*ONE_4PI_EPS0*(fracDipHost[3*atom]*phiHost[numMultipoles+atom]
                                + fracDipHost[3*atom+1]*phiHost[2*numMultipoles+atom]
                                + fracDipHost[3*atom+2]*phiHost[3*numMultipoles+atom]);
                        if (useESP) {
                            const double qxx = labQuadHost[5*atom];
                            const double qyy = labQuadHost[5*atom+3];
                            const double qxy = labQuadHost[5*atom+1];
                            const double qxz = labQuadHost[5*atom+2];
                            const double qyz = labQuadHost[5*atom+4];
                            double cphiAtomArray[10];
                            for (int comp = 0; comp < 10; comp++)
                                cphiAtomArray[comp] = cphiHost[10*atom+comp];
                            totalQuadrupoleEnergy += computeQuadrupoleRawEnergyFromCphiHost(cphiAtomArray, qxx, qyy, qxy, qxz, qyz)
                                    + computeEspQuadrupoleContinuumSelfEnergyHost(espSelfQuadDiagEnergyScale, espSelfQuadMixedEnergyScale,
                                            qxx, qyy, qxy, qxz, qyz);
                        }
                        else {
                            totalQuadrupoleEnergy += 0.5*ONE_4PI_EPS0*(fracQuadHost[6*atom]*phiHost[4*numMultipoles+atom]
                                    + fracQuadHost[6*atom+3]*phiHost[5*numMultipoles+atom]
                                    + fracQuadHost[6*atom+5]*phiHost[6*numMultipoles+atom]
                                    + fracQuadHost[6*atom+1]*phiHost[7*numMultipoles+atom]
                                    + fracQuadHost[6*atom+2]*phiHost[8*numMultipoles+atom]
                                    + fracQuadHost[6*atom+4]*phiHost[9*numMultipoles+atom]);
                        }
                    }
                    cerr << "AMOEBA_FIXED_RECIP_ENERGY useESP=" << (useESP ? 1 : 0)
                         << " charge_total=" << setprecision(16) << totalChargeEnergy
                         << " dipole_total=" << totalDipoleEnergy
                         << " quadrupole_total=" << totalQuadrupoleEnergy
                         << " total=" << (totalChargeEnergy+totalDipoleEnergy+totalQuadrupoleEnergy)
                         << endl;
                    printVectorSlice("phi[0:20]=", phiHost, 20);
                    printVectorSlice("cphi[0:10]=", cphiHost, 10);
                    printVectorSlice("fracDip[0:3]=", fracDipHost, 3);
                    printVectorSlice("fracQuad[0:6]=", fracQuadHost, 6);
                    int atomsToPrint = std::min(2, numMultipoles);
                    for (int atom = 0; atom < atomsToPrint; atom++) {
                        vector<float> phiAtom(20), cphiAtom(10), fracDipAtom(3), fracQuadAtom(6);
                        for (int comp = 0; comp < 20; comp++)
                            phiAtom[comp] = phiHost[comp*numMultipoles + atom];
                        for (int comp = 0; comp < 10; comp++)
                            cphiAtom[comp] = cphiHost[10*atom + comp];
                        for (int comp = 0; comp < 3; comp++)
                            fracDipAtom[comp] = fracDipHost[3*atom + comp];
                        for (int comp = 0; comp < 6; comp++)
                            fracQuadAtom[comp] = fracQuadHost[6*atom + comp];
                        std::ostringstream label;
                        label << "phiAtom" << atom << "[0:20]=";
                        printVectorSlice(label.str(), phiAtom, 20);
                        label.str("");
                        label << "cphiAtom" << atom << "[0:10]=";
                        printVectorSlice(label.str(), cphiAtom, 10);
                        label.str("");
                        label << "fracDipAtom" << atom << "[0:3]=";
                        printVectorSlice(label.str(), fracDipAtom, 3);
                        label.str("");
                        label << "fracQuadAtom" << atom << "[0:6]=";
                        printVectorSlice(label.str(), fracQuadAtom, 6);

                        double dipEnergy = 0.0;
                        for (int comp = 0; comp < 3; comp++)
                            dipEnergy += fracDipAtom[comp]*phiAtom[1+comp];
                        const double quadDiag = fracQuadAtom[0]*phiAtom[4] + fracQuadAtom[3]*phiAtom[5] + fracQuadAtom[5]*phiAtom[6];
                        const double quadMixed = fracQuadAtom[1]*phiAtom[7] + fracQuadAtom[2]*phiAtom[8] + fracQuadAtom[4]*phiAtom[9];
                        const double qxx = labQuadHost[5*atom];
                        const double qyy = labQuadHost[5*atom+3];
                        const double qxy = labQuadHost[5*atom+1];
                        const double qxz = labQuadHost[5*atom+2];
                        const double qyz = labQuadHost[5*atom+4];
                        double cphiAtomArray[10];
                        for (int comp = 0; comp < 10; comp++)
                            cphiAtomArray[comp] = cphiAtom[comp];
                        const double rawQuadEnergy = computeQuadrupoleRawEnergyFromCphiHost(cphiAtomArray, qxx, qyy, qxy, qxz, qyz);
                        const double analyticQuadSelf = (useESP ?
                                computeEspQuadrupoleContinuumSelfEnergyHost(espSelfQuadDiagEnergyScale, espSelfQuadMixedEnergyScale,
                                        qxx, qyy, qxy, qxz, qyz) :
                                computePmeQuadrupoleContinuumSelfEnergyHost(pmeAlpha, qxx, qyy, qxy, qxz, qyz));
                        cerr << "atom" << atom
                             << "_dip_energy=" << setprecision(10) << fixed << dipEnergy
                             << " atom" << atom << "_quad_diag_energy=" << quadDiag
                             << " atom" << atom << "_quad_mixed_energy=" << quadMixed
                             << " atom" << atom << "_quad_raw_from_cphi=" << rawQuadEnergy
                             << " atom" << atom << "_quad_analytic_self=" << analyticQuadSelf
                             << " atom" << atom << "_quad_total_pred=" << (rawQuadEnergy+analyticQuadSelf)
                             << endl;
                    }
                }
            }
        if (debugReciprocalQQDecompEnabled)
            cc.clearBuffer(debugReciprocalQQEnergy);
        pmeFixedForceKernel->execute(cc.getNumAtoms());
        };
        if (!multiGpuPrimaryOwnedDipoles || isPrimaryContext) {
            if (doPmeProfile)
                profileFixedReciprocal += timeAndSync(cc, runFixedReciprocal);
            else
                runFixedReciprocal();
        }
        if (multiGpuPrimaryOwnedDipoles)
            profiledBarrier(&profileMultiGpuFixedRecipBarrier);
        debugPrintAmoebaEnergyBuffer("after_fixed_recip");
        debugPrintAmoebaReciprocalQQDecomp("after_fixed_recip");
        if (debugStageSync) {
            ComputeEvent syncEvent = cc.createEvent();
            syncEvent->enqueue();
            syncEvent->wait();
        }
        if (debugStages) cerr << "AMOEBA_PME_STAGE after_fixed_recip" << endl;

        // Direct space calculation.

        auto runFixedDirectField = [&]() {
            setPeriodicBoxArgs(cc, computeFixedFieldKernel, 10);
            computeFixedFieldKernel->setArg(15, maxTiles);
            computeFixedFieldKernel->execute(numForceThreadBlocks*fixedFieldThreads, fixedFieldThreads);
            if (debugStages) cerr << "AMOEBA_PME_STAGE inside_fixed_direct_after_compute_fixed_field" << endl;
        };
        auto runRecordInducedDipoles = [&]() {
            recordInducedDipolesKernel->execute(cc.getNumAtoms());
            if (debugStages) cerr << "AMOEBA_PME_STAGE inside_fixed_direct_after_record_induced" << endl;
        };
        if (multiGpuPrimaryOwnedDipoles) {
            if (doPmeProfile)
                profileFixedDirect += timeAndSync(cc, runFixedDirectField);
            else
                runFixedDirectField();
            prepareFixedFieldsForReduction();
            if (isPrimaryContext) {
                if (debugStages) cerr << "AMOEBA_PME_STAGE before_fixed_reduce_wait_arm" << endl;
                waitForFixedReducePhaseArmOnPrimary();
                if (debugStages) cerr << "AMOEBA_PME_STAGE after_fixed_reduce_wait_arm" << endl;
                if (doPmeProfile)
                    profileMultiGpuFixedReduce += timeAndSync(cc, [&]() { reduceFixedFieldsToPrimary(); });
                else
                    reduceFixedFieldsToPrimary();
                if (debugStages) cerr << "AMOEBA_PME_STAGE after_fixed_reduce" << endl;
                advanceFixedReducePhaseGeneration();
                runRecordInducedDipoles();
            }
            profiledBarrier(&profileMultiGpuFixedDirectBarrier);
        }
        else {
            auto runFixedDirect = [&]() {
                runFixedDirectField();
                runRecordInducedDipoles();
            };
            if (doPmeProfile)
                profileFixedDirect += timeAndSync(cc, runFixedDirect);
            else
                runFixedDirect();
        }
        debugPrintAmoebaEnergyBuffer("after_fixed_direct");
        if (debugStageSync) {
            ComputeEvent syncEvent = cc.createEvent();
            syncEvent->enqueue();
            syncEvent->wait();
        }
        if (debugStages) cerr << "AMOEBA_PME_STAGE after_fixed_direct" << endl;

        // Reciprocal space calculation for the induced dipoles.

        auto runInitialInducedReciprocal = [&]() {
            const int savedRecipAtomStart = recipAtomStart;
            const int savedRecipAtomCount = recipAtomCount;
            // This phase is evaluated only by the primary context.  The iterative
            // reciprocal phase below may distribute atom ranges across GPUs, but
            // the initial reciprocal field must include the full system before the
            // initial induced dipoles are broadcast to secondary contexts.
            setInducedReciprocalAtomRange(0, cc.getNumAtoms());
            auto runInitialInducedClear = [&]() {
                if (useFixedPointChargeSpreading())
                    cc.clearBuffer(pmeGridLong);
                else
                    cc.clearBuffer(pmeGrid1);
            };
            auto runInitialInducedSpreadKernel = [&]() {
                if (useEspInducedGeometryCache) {
                    if (useEspGromacsCachedSpread) {
                        AmoebaEspGromacsCachedLaunchInfo launch = getAmoebaEspGromacsCachedLaunchInfo(recipAtomCount, espOrder);
                        if (launch.totalThreads > 0)
                            pmeSpreadInducedDipolesCachedGromacsKernel->execute(launch.totalThreads, launch.blockSize);
                    }
                    else
                        pmeSpreadInducedDipolesCachedKernel->execute(cc.getNumAtoms());
                }
                else
                    pmeSpreadInducedDipolesKernel->execute(cc.getNumAtoms());
            };
            auto runInitialInducedFinish = [&]() {
                if (useFixedPointChargeSpreading())
                    pmeFinishSpreadChargeKernel->execute(pmeGrid1.getSize());
            };
            auto runInitialInducedFFT = [&]() {
                fft->execFFT(pmeGrid1, pmeGrid2, true);
            };
            if (profilePmeActive) {
                double clearTime = timeAndSync(cc, runInitialInducedClear);
                double spreadKernelTime = timeAndSync(cc, runInitialInducedSpreadKernel);
                double finishTime = timeAndSync(cc, runInitialInducedFinish);
                double fftTime = timeAndSync(cc, runInitialInducedFFT);
                profileInitialInducedClear += clearTime;
                profileInitialInducedSpreadKernel += spreadKernelTime;
                profileInitialInducedFinish += finishTime;
                profileInitialInducedSpread += clearTime + spreadKernelTime + finishTime;
                profileInitialInducedFFT += fftTime;
                profileInitialInducedSource += clearTime + spreadKernelTime + finishTime + fftTime;
            }
            else {
                runInitialInducedClear();
                runInitialInducedSpreadKernel();
                runInitialInducedFinish();
                runInitialInducedFFT();
            }
            auto runInitialInducedConvolution = [&]() {
                pmeConvolutionKernel->execute(gridSizeX*gridSizeY*gridSizeZ, 256);
            };
            if (profilePmeActive)
                profileInitialInducedConvolution += timeAndSync(cc, runInitialInducedConvolution);
            else
                runInitialInducedConvolution();
            auto runInitialInducedTargetIfft = [&]() {
                fft->execFFT(pmeGrid2, pmeGrid1, false);
            };
            auto runInitialInducedTargetRecover = [&]() {
                if (useEspInducedGeometryCache)
                    executeAmoebaEspInducedRecoverKernel(pmeInducedPotentialCachedKernel, cc.getNumAtoms());
                else
                    pmeInducedPotentialKernel->execute(cc.getNumAtoms());
            };
            if (profilePmeActive) {
                double targetIfftTime = timeAndSync(cc, runInitialInducedTargetIfft);
                double targetRecoverTime = timeAndSync(cc, runInitialInducedTargetRecover);
                profileInitialInducedTargetIfft += targetIfftTime;
                profileInitialInducedTargetRecover += targetRecoverTime;
                profileInitialInducedTarget += targetIfftTime + targetRecoverTime;
            }
            else {
                runInitialInducedTargetIfft();
                runInitialInducedTargetRecover();
            }
            setInducedReciprocalAtomRange(savedRecipAtomStart, savedRecipAtomCount);
        };
        if (!multiGpuPrimaryOwnedDipoles || isPrimaryContext) {
            if (!mixed4 && !ctrlOmit) {
            if (doPmeProfile)
                profileInitialInducedReciprocal += timeAndSync(cc, runInitialInducedReciprocal);
            else
                runInitialInducedReciprocal();
            }
            if (multiGpuPrimaryOwnedDipoles && isPrimaryContext)
                prepareInitialDipolesForBroadcast();
        }
        if (multiGpuPrimaryOwnedDipoles) {
            if (isPrimaryContext) {
                auto runInitialBroadcastPrimary = [&]() {
                    launchInitialDipoleBroadcastFromPrimary();
                    if (debugStages) cerr << "AMOEBA_PME_STAGE after_initial_broadcast_launch" << endl;
                    waitForInitialDipoleBroadcastOnPrimary();
                    if (debugStages) cerr << "AMOEBA_PME_STAGE after_initial_broadcast_wait_primary" << endl;
                };
                if (debugStages) cerr << "AMOEBA_PME_STAGE before_initial_broadcast_launch" << endl;
                if (doPmeProfile)
                    profileMultiGpuInitialBroadcast += timeAndSync(cc, runInitialBroadcastPrimary);
                else
                    runInitialBroadcastPrimary();
            }
            else {
                if (debugStages) cerr << "AMOEBA_PME_STAGE before_initial_broadcast_wait_secondary" << endl;
                waitForInitialDipoleBroadcastOnSecondary();
                if (debugStages) cerr << "AMOEBA_PME_STAGE after_initial_broadcast_wait_secondary" << endl;
            }
        }
        if (multiGpuPrimaryOwnedDipoles) {
            profiledBarrier(NULL);
            syncCurrentContext();
        }
        debugPrintAmoebaEnergyBuffer("after_initial_induced_recip");
        if (debugStages) cerr << "AMOEBA_PME_STAGE after_initial_induced_recip" << endl;
        
        // Iterate until the dipoles converge.
        
        if (polarizationType == AmoebaMultipoleForce::Extrapolated)
            computeExtrapolatedDipoles();
        for (int i = 0; i < maxInducedIterations; i++) {
            if (debugStages) cerr << "AMOEBA_PME_STAGE before_compute_induced_field iter=" << i << endl;
            computeInducedField();
            if (debugStages) cerr << "AMOEBA_PME_STAGE after_compute_induced_field iter=" << i << endl;
            bool converged;
            if (multiGpuPrimaryOwnedDipoles && polarizationType == AmoebaMultipoleForce::Mutual) {
                if (isPrimaryContext) {
                    converged = iterateDipolesByDIIS(i);
                    setMultiGpuIterationConverged(converged);
                }
                prepareDipolesForBroadcast();
                if (isPrimaryContext) {
                    waitForIterativeBroadcastPhaseArmOnPrimary();
                    auto runIterativeBroadcastPrimary = [&]() {
                        launchDipoleBroadcastFromPrimary();
                        waitForDipoleBroadcastOnPrimary();
                    };
                    if (doPmeProfile)
                        profileMultiGpuIterativeBroadcast += timeAndSync(cc, runIterativeBroadcastPrimary);
                    else
                        runIterativeBroadcastPrimary();
                    advanceIterativeBroadcastPhaseGeneration();
                }
                else
                    waitForDipoleBroadcastOnSecondary();
                converged = getMultiGpuIterationConverged();
                profiledBarrier(NULL);
                syncCurrentContext();
                {
                    std::ostringstream stage;
                    stage << "after_iterative_broadcast_iter" << i;
                    debugPrintAmoebaFinalDipoles(stage.str());
                }
            }
            else
                converged = iterateDipolesByDIIS(i);
            if (debugStages) cerr << "AMOEBA_PME_STAGE after_iterate_diis iter=" << i << " converged=" << (converged ? 1 : 0) << endl;
            if (ctrlRecord && (converged || i+1==maxInducedIterations))
                cerr << "C5_ITER " << i+1 << " " << (int)converged << endl;
            if (converged)
                break;
        }
        if ((useESP || ctrlSpline) && useEspInducedGeometryCache && polarizationType == AmoebaMultipoleForce::Mutual &&
                shouldUseAmoebaEspFusedIterativeField()) {
            // The fused iterative kernel writes only the reciprocal field needed
            // by DIIS.  The final reciprocal force still consumes the full
            // potential derivative arrays, so recover them once from the last
            // inverse-FFT grid before evaluating forces.
            auto runFinalInducedPotentialRecover = [&]() {
                if (mixed4) {
                    executeAmoebaEspInducedRecoverKernel(jRecover,cc.getNumAtoms());
                    return;
                }
                executeAmoebaEspInducedRecoverKernel(pmeInducedPotentialCachedKernel, cc.getNumAtoms());
            };
            if (profilePmeActive)
                profileIterativeRecipTargetRecover += timeAndSync(cc, runFinalInducedPotentialRecover);
            else
                runFinalInducedPotentialRecover();
            if (mixed4) {
            if (doPmeProfile)
                profileInitialInducedReciprocal += timeAndSync(cc, runInitialInducedReciprocal);
            else
                runInitialInducedReciprocal();
            }
        }
        const bool distributedMutualReciprocal = (multiGpuPrimaryOwnedDipoles &&
                polarizationType == AmoebaMultipoleForce::Mutual && pmeGrid1.isInitialized());
        if (distributedMutualReciprocal && isPrimaryContext) {
            // The final reciprocal force kernel still runs only on the primary context, so gather
            // the owned induced-potential slices from secondary contexts before evaluating it.
            gatherInducedPotentialsToPrimary();
        }
        debugPrintAmoebaFinalDipoles("before_final_direct");
        
        // Compute electrostatic force.
        
        auto runFinalDirect = [&]() {
            if (debugDirectDecompEnabled) {
                cc.clearBuffer(debugDirectEnergyDecomp);
                electrostaticsKernel->setArg(electrostaticsDebugDirectDecompArgIndex, debugDirectEnergyDecomp);
            }
            if (debugDirectForceDecompEnabled) {
                cc.clearBuffer(debugDirectForceDecomp);
                electrostaticsKernel->setArg(electrostaticsDebugDirectForceDecompArgIndex, debugDirectForceDecomp);
            }
            setPeriodicBoxArgs(cc, electrostaticsKernel, 11);
            electrostaticsKernel->setArg(16, maxTiles);
            electrostaticsKernel->execute(numForceThreadBlocks*electrostaticsThreads, electrostaticsThreads);
        };
        if (doPmeProfile)
            profileFinalDirect += timeAndSync(cc, runFinalDirect);
        else
            runFinalDirect();
        if (multiGpuPrimaryOwnedDipoles) {
            profiledBarrier(NULL);
            syncCurrentContext();
        }
        debugPrintAmoebaEnergyBuffer("after_final_direct");
        debugPrintAmoebaDirectDecomp("after_final_direct");
        debugPrintAmoebaDirectForceDecomp("after_final_direct");
        if (debugStages) cerr << "AMOEBA_PME_STAGE after_final_direct" << endl;
        auto applyAmoebaEspMultipoleSelfEnergyAndTorqueHost = [&]() {
            if (!(useESP && usePME) || shouldSkipAmoebaEspSelfTerms())
                return;
            if (!hasDipoles && !hasQuadrupoles)
                return;
            const double dipoleFieldScale = ONE_4PI_EPS0*espSelfDipoleFieldScale;
            const double dipoleEnergyScale = ONE_4PI_EPS0*espSelfDipoleEnergyScale;
            const double quadDiagEnergyScale = ONE_4PI_EPS0*espSelfQuadDiagEnergyScale;
            const double quadMixedEnergyScale = ONE_4PI_EPS0*espSelfQuadMixedEnergyScale;
            const double fpScale = (double) 0x100000000LL;
            vector<long long> torqueHost(torque.getSize());
            torque.download(torqueHost.data());
            auto applyToEnergyBuffer = [&](double totalEnergy) {
                if (cc.getEnergyBuffer().getElementSize() == (int) sizeof(double)) {
                    vector<double> energyHost(cc.getEnergyBuffer().getSize());
                    cc.getEnergyBuffer().download(energyHost.data());
                    energyHost[0] += totalEnergy;
                    cc.getEnergyBuffer().upload(energyHost);
                }
                else {
                    vector<float> energyHost(cc.getEnergyBuffer().getSize());
                    cc.getEnergyBuffer().download(energyHost.data());
                    energyHost[0] += (float) totalEnergy;
                    cc.getEnergyBuffer().upload(energyHost);
                }
            };
            if (cc.getUseDoublePrecision()) {
                const int paddedNumAtoms = cc.getPaddedNumAtoms();
                vector<double> dipHost(3*paddedNumAtoms), inducedHost(3*paddedNumAtoms), inducedPolarHost(3*paddedNumAtoms);
                vector<double> quadHost(5*paddedNumAtoms);
                labDipoles.download(dipHost);
                inducedDipole.download(inducedHost);
                inducedDipolePolar.download(inducedPolarHost);
                labQuadrupoles.download(quadHost);
                double totalEnergy = 0.0;
                for (int atom = 0; atom < numMultipoles; atom++) {
                    const double dx = dipHost[3*atom];
                    const double dy = dipHost[3*atom+1];
                    const double dz = dipHost[3*atom+2];
                    const double ux = inducedHost[3*atom];
                    const double uy = inducedHost[3*atom+1];
                    const double uz = inducedHost[3*atom+2];
                    const double upx = inducedPolarHost[3*atom];
                    const double upy = inducedPolarHost[3*atom+1];
                    const double upz = inducedPolarHost[3*atom+2];
                    const double qxx = quadHost[5*atom];
                    const double qxy = quadHost[5*atom+1];
                    const double qxz = quadHost[5*atom+2];
                    const double qyy = quadHost[5*atom+3];
                    const double qyz = quadHost[5*atom+4];
                    const double qzz = -qxx-qyy;
                    const double uix = ux+upx;
                    const double uiy = uy+upy;
                    const double uiz = uz+upz;
                    const double dii = dx*(dx+0.5*uix) + dy*(dy+0.5*uiy) + dz*(dz+0.5*uiz);
                    const double qiiDiag = qxx*qxx + qyy*qyy + qzz*qzz;
                    const double qiiMixed = 2.0*(qxy*qxy + qxz*qxz + qyz*qyz);
                    const double tx = 0.5*dipoleFieldScale*(dy*uiz-dz*uiy);
                    const double ty = 0.5*dipoleFieldScale*(dz*uix-dx*uiz);
                    const double tz = 0.5*dipoleFieldScale*(dx*uiy-dy*uix);
                    torqueHost[atom] += (long long) llround(tx*fpScale);
                    torqueHost[atom+cc.getPaddedNumAtoms()] += (long long) llround(ty*fpScale);
                    torqueHost[atom+2*cc.getPaddedNumAtoms()] += (long long) llround(tz*fpScale);
                    totalEnergy += dipoleEnergyScale*dii + quadDiagEnergyScale*qiiDiag + quadMixedEnergyScale*qiiMixed;
                }
                torque.upload(torqueHost.data());
                applyToEnergyBuffer(totalEnergy);
            }
            else {
                const int paddedNumAtoms = cc.getPaddedNumAtoms();
                vector<float> dipHost(3*paddedNumAtoms), inducedHost(3*paddedNumAtoms), inducedPolarHost(3*paddedNumAtoms);
                vector<float> quadHost(5*paddedNumAtoms);
                labDipoles.download(dipHost);
                inducedDipole.download(inducedHost);
                inducedDipolePolar.download(inducedPolarHost);
                labQuadrupoles.download(quadHost);
                double totalEnergy = 0.0;
                for (int atom = 0; atom < numMultipoles; atom++) {
                    const double dx = dipHost[3*atom];
                    const double dy = dipHost[3*atom+1];
                    const double dz = dipHost[3*atom+2];
                    const double ux = inducedHost[3*atom];
                    const double uy = inducedHost[3*atom+1];
                    const double uz = inducedHost[3*atom+2];
                    const double upx = inducedPolarHost[3*atom];
                    const double upy = inducedPolarHost[3*atom+1];
                    const double upz = inducedPolarHost[3*atom+2];
                    const double qxx = quadHost[5*atom];
                    const double qxy = quadHost[5*atom+1];
                    const double qxz = quadHost[5*atom+2];
                    const double qyy = quadHost[5*atom+3];
                    const double qyz = quadHost[5*atom+4];
                    const double qzz = -qxx-qyy;
                    const double uix = ux+upx;
                    const double uiy = uy+upy;
                    const double uiz = uz+upz;
                    const double dii = dx*(dx+0.5*uix) + dy*(dy+0.5*uiy) + dz*(dz+0.5*uiz);
                    const double qiiDiag = qxx*qxx + qyy*qyy + qzz*qzz;
                    const double qiiMixed = 2.0*(qxy*qxy + qxz*qxz + qyz*qyz);
                    const double tx = 0.5*dipoleFieldScale*(dy*uiz-dz*uiy);
                    const double ty = 0.5*dipoleFieldScale*(dz*uix-dx*uiz);
                    const double tz = 0.5*dipoleFieldScale*(dx*uiy-dy*uix);
                    torqueHost[atom] += (long long) llround(tx*fpScale);
                    torqueHost[atom+cc.getPaddedNumAtoms()] += (long long) llround(ty*fpScale);
                    torqueHost[atom+2*cc.getPaddedNumAtoms()] += (long long) llround(tz*fpScale);
                    totalEnergy += dipoleEnergyScale*dii + quadDiagEnergyScale*qiiDiag + quadMixedEnergyScale*qiiMixed;
                }
                torque.upload(torqueHost.data());
                applyToEnergyBuffer(totalEnergy);
            }
        };
        auto runFinalReciprocal = [&]() {
            auto runFinalRecipTransform = [&]() {
                pmeTransformPotentialKernel->setArg(0, pmePhidp);
                pmeTransformPotentialKernel->execute(cc.getNumAtoms());
            };
            if (profilePmeActive)
                profileFinalRecipTransform += timeAndSync(cc, runFinalRecipTransform);
            else
                runFinalRecipTransform();
            auto runFinalRecipForce = [&]() {
                if (debugReciprocalQQDecompEnabled)
                    cc.clearBuffer(debugReciprocalQQEnergy);
                pmeInducedForceKernel->execute(cc.getNumAtoms());
            };
            if (profilePmeActive)
                profileFinalRecipForce += timeAndSync(cc, runFinalRecipForce);
            else
                runFinalRecipForce();
            auto applyAmoebaEspMultipoleSelfEnergyAndTorqueDevice = [&]() {
                if (!(useESP && usePME) || shouldSkipAmoebaEspSelfTerms())
                    return;
                if (!hasDipoles && !hasQuadrupoles)
                    return;
                const double dipoleFieldScale = ONE_4PI_EPS0*espSelfDipoleFieldScale;
                const double dipoleEnergyScale = ONE_4PI_EPS0*espSelfDipoleEnergyScale;
                const double quadDiagEnergyScale = ONE_4PI_EPS0*espSelfQuadDiagEnergyScale;
                const double quadMixedEnergyScale = ONE_4PI_EPS0*espSelfQuadMixedEnergyScale;
                if (cc.getUseDoublePrecision()) {
                    applyAmoebaEspSelfKernel->setArg(7, dipoleFieldScale);
                    applyAmoebaEspSelfKernel->setArg(8, dipoleEnergyScale);
                    applyAmoebaEspSelfKernel->setArg(9, quadDiagEnergyScale);
                    applyAmoebaEspSelfKernel->setArg(10, quadMixedEnergyScale);
                }
                else {
                    applyAmoebaEspSelfKernel->setArg(7, (float) dipoleFieldScale);
                    applyAmoebaEspSelfKernel->setArg(8, (float) dipoleEnergyScale);
                    applyAmoebaEspSelfKernel->setArg(9, (float) quadDiagEnergyScale);
                    applyAmoebaEspSelfKernel->setArg(10, (float) quadMixedEnergyScale);
                }
                applyAmoebaEspSelfKernel->execute(numMultipoles);
            };
            const bool forceHostEspSelf = false;
            if (forceHostEspSelf) {
                if (profilePmeActive)
                    profileFinalRecipEspSelfHost += timeAndSync(cc, applyAmoebaEspMultipoleSelfEnergyAndTorqueHost);
                else
                    applyAmoebaEspMultipoleSelfEnergyAndTorqueHost();
            }
            else {
                if (profilePmeActive)
                    profileFinalRecipEspSelfHost += timeAndSync(cc, applyAmoebaEspMultipoleSelfEnergyAndTorqueDevice);
                else
                    applyAmoebaEspMultipoleSelfEnergyAndTorqueDevice();
            }
        };
        if (!multiGpuPrimaryOwnedDipoles || isPrimaryContext) {
            if (doPmeProfile)
                profileFinalReciprocal += timeAndSync(cc, runFinalReciprocal);
            else
                runFinalReciprocal();
        }
        if (multiGpuPrimaryOwnedDipoles) {
            profiledBarrier(NULL);
            syncCurrentContext();
        }
        debugPrintAmoebaEnergyBuffer("after_final_recip");
        debugPrintAmoebaReciprocalQQDecomp("after_final_recip");
        if (debugStages) cerr << "AMOEBA_PME_STAGE after_final_recip" << endl;
    }
    
    // If using extrapolated polarization, add in force contributions from µ(m) T µ(n).
    
    if (polarizationType == AmoebaMultipoleForce::Extrapolated)
        addExtrapolatedGradientKernel->execute(numMultipoles);

    // Map torques to force.

    if (doPmeProfile)
        profileMapTorque += timeAndSync(cc, [&]() { mapTorqueKernel->execute(cc.getNumAtoms()); });
    else
        mapTorqueKernel->execute(cc.getNumAtoms());
    if (debugStages) cerr << "AMOEBA_PME_STAGE after_map_torque" << endl;
    
    // Record the current atom positions so we can tell later if they have changed.
    
    cc.getPosq().copyTo(lastPositions);
    multipolesAreValid = true;
    if (cc.getNumContexts() > 1) {
        // The OpenMM multi-context scheduler may collect force/energy results as soon as
        // an individual context returns.  Keep the primary from returning before the
        // secondary contexts have completed their final direct/torque work, then flush
        // the local queue that recorded lastPositions.
        profiledBarrier(NULL);
        syncCurrentContext();
    }

    if (doPmeProfile) {
        profilePmeActive = false;
        pmeProfilePrinted = true;
        const double totalDirect = profileFixedDirect + profileIterativeDirect + profileFinalDirect;
        const double totalReciprocal = profileFixedReciprocal + profileInitialInducedReciprocal + profileIterativeReciprocal + profileFinalReciprocal;
        const bool distributedReciprocalActive = (usePrimaryContextMultiGpuPolarization() &&
                polarizationType == AmoebaMultipoleForce::Mutual && pmeGrid1.isInitialized());
        const double totalMeasured = totalDirect + totalReciprocal + profileIterativeDiis + profileMapTorque;
        NonbondedUtilities& nb = cc.getNonbondedUtilities();
        const long long totalTiles = cc.getNumAtomBlocks()*((long long) cc.getNumAtomBlocks()+1)/2;
        const long long directStartTile = nb.getStartTileIndex();
        const long long directTileCount = nb.getNumTiles();
        const double directTileFractionStart = (totalTiles > 0 ? directStartTile/(double) totalTiles : 0.0);
        const double directTileFractionEnd = (totalTiles > 0 ? (directStartTile+directTileCount)/(double) totalTiles : 0.0);
        double directPrimaryFractionOverride = -1.0;
        const double recipAtomFractionStart = (cc.getNumAtoms() > 0 ? recipAtomStart/(double) cc.getNumAtoms() : 0.0);
        const double recipAtomFractionEnd = (cc.getNumAtoms() > 0 ? (recipAtomStart+recipAtomCount)/(double) cc.getNumAtoms() : 0.0);
        AmoebaEspGromacsCachedLaunchInfo gromacsCachedLaunch = {0, 0, 0, 0};
        if (useEspGromacsCachedSpread)
            gromacsCachedLaunch = getAmoebaEspGromacsCachedLaunchInfo(recipAtomCount, espOrder);
        std::ostringstream profile;
        profile << std::fixed << std::setprecision(8)
                << "amoeba_pme_profile_context_index=" << cc.getContextIndex() << "\n"
                << "amoeba_pme_profile_num_contexts=" << cc.getNumContexts() << "\n"
                << "amoeba_pme_profile_particles=" << cc.getNumAtoms() << "\n"
                << "amoeba_pme_profile_backend=" << (useESP ? "ESP" : "PME") << "\n"
                << "amoeba_pme_profile_distributed_reciprocal=" << (distributedReciprocalActive ? 1 : 0) << "\n"
                << "amoeba_pme_profile_grid_x=" << gridSizeX << "\n"
                << "amoeba_pme_profile_grid_y=" << gridSizeY << "\n"
                << "amoeba_pme_profile_grid_z=" << gridSizeZ << "\n"
                << "amoeba_pme_profile_direct_start_tile=" << directStartTile << "\n"
                << "amoeba_pme_profile_direct_num_tiles=" << directTileCount << "\n"
                << "amoeba_pme_profile_direct_total_tiles=" << totalTiles << "\n"
                << "amoeba_pme_profile_direct_tile_fraction_start=" << directTileFractionStart << "\n"
                << "amoeba_pme_profile_direct_tile_fraction_end=" << directTileFractionEnd << "\n"
                << "amoeba_pme_profile_direct_primary_fraction_override=" << directPrimaryFractionOverride << "\n"
                << "amoeba_pme_profile_recip_atom_start=" << recipAtomStart << "\n"
                << "amoeba_pme_profile_recip_atom_count=" << recipAtomCount << "\n"
                << "amoeba_pme_profile_recip_atom_fraction_start=" << recipAtomFractionStart << "\n"
                << "amoeba_pme_profile_recip_atom_fraction_end=" << recipAtomFractionEnd << "\n"
                << "amoeba_pme_profile_stagedAtomsTotal=" << gromacsCachedLaunch.launchedAtomsTotal << "\n"
                << "amoeba_pme_profile_threadsPerAtomMode=" << gromacsCachedLaunch.threadsPerAtom << "\n"
                << "amoeba_pme_profile_fixed_reciprocal_ms=" << 1000.0*profileFixedReciprocal << "\n"
                << "amoeba_pme_profile_fixed_recip_source_ms=" << 1000.0*profileFixedRecipSource << "\n"
                << "amoeba_pme_profile_fixed_recip_convolution_ms=" << 1000.0*profileFixedRecipConvolution << "\n"
                << "amoeba_pme_profile_fixed_recip_target_ms=" << 1000.0*profileFixedRecipTarget << "\n"
                << "amoeba_pme_profile_fixed_recip_target_prep_ms=" << 1000.0*profileFixedRecipTargetPrep << "\n"
                << "amoeba_pme_profile_fixed_recip_target_ifft_ms=" << 1000.0*profileFixedRecipTargetIfft << "\n"
                << "amoeba_pme_profile_fixed_recip_target_recover_ms=" << 1000.0*profileFixedRecipTargetRecover << "\n"
                << "amoeba_pme_profile_fixed_recip_target_potential_recover_ms=" << 1000.0*profileFixedRecipTargetPotentialRecover << "\n"
                << "amoeba_pme_profile_fixed_recip_target_transform_recover_ms=" << 1000.0*profileFixedRecipTargetTransformRecover << "\n"
                << "amoeba_pme_profile_fixed_fft_ms=" << 1000.0*fixedFft << "\n"
                << "amoeba_pme_profile_fixed_spread_ms=" << 1000.0*fixedSpread << "\n"
                << "amoeba_pme_profile_cache_ms=" << 1000.0*cacheTime << "\n"
                << "amoeba_pme_profile_fixed_direct_ms=" << 1000.0*profileFixedDirect << "\n"
                << "amoeba_pme_profile_initial_induced_reciprocal_ms=" << 1000.0*profileInitialInducedReciprocal << "\n"
                << "amoeba_pme_profile_initial_induced_source_ms=" << 1000.0*profileInitialInducedSource << "\n"
                << "amoeba_pme_profile_initial_induced_clear_ms=" << 1000.0*profileInitialInducedClear << "\n"
                << "amoeba_pme_profile_initial_induced_spread_kernel_ms=" << 1000.0*profileInitialInducedSpreadKernel << "\n"
                << "amoeba_pme_profile_initial_induced_finish_ms=" << 1000.0*profileInitialInducedFinish << "\n"
                << "amoeba_pme_profile_initial_induced_spread_ms=" << 1000.0*profileInitialInducedSpread << "\n"
                << "amoeba_pme_profile_initial_induced_fft_ms=" << 1000.0*profileInitialInducedFFT << "\n"
                << "amoeba_pme_profile_initial_induced_convolution_ms=" << 1000.0*profileInitialInducedConvolution << "\n"
                << "amoeba_pme_profile_initial_induced_target_ms=" << 1000.0*profileInitialInducedTarget << "\n"
                << "amoeba_pme_profile_initial_induced_target_ifft_ms=" << 1000.0*profileInitialInducedTargetIfft << "\n"
                << "amoeba_pme_profile_initial_induced_target_recover_ms=" << 1000.0*profileInitialInducedTargetRecover << "\n"
                << "amoeba_pme_profile_iterative_direct_ms=" << 1000.0*profileIterativeDirect << "\n"
                << "amoeba_pme_profile_iterative_direct_clear_ms=" << 1000.0*profileIterativeDirectClear << "\n"
                << "amoeba_pme_profile_iterative_direct_clear_field_ms=" << 1000.0*profileIterativeDirectClearField << "\n"
                << "amoeba_pme_profile_iterative_direct_clear_field_polar_ms=" << 1000.0*profileIterativeDirectClearFieldPolar << "\n"
                << "amoeba_pme_profile_iterative_direct_clear_other_ms=" << 1000.0*profileIterativeDirectClearOther << "\n"
                << "amoeba_pme_profile_iterative_direct_kernel_ms=" << 1000.0*profileIterativeDirectKernel << "\n"
                << "amoeba_pme_profile_iterative_reciprocal_ms=" << 1000.0*profileIterativeReciprocal << "\n"
                << "amoeba_pme_profile_iterative_recip_clear_ms=" << 1000.0*profileIterativeRecipClear << "\n"
                << "amoeba_pme_profile_iterative_recip_bin_build_ms=" << 1000.0*profileIterativeRecipBinBuild << "\n"
                << "amoeba_pme_profile_iterative_recip_spread_kernel_ms=" << 1000.0*profileIterativeRecipSpreadKernel << "\n"
                << "amoeba_pme_profile_iterative_recip_finish_ms=" << 1000.0*profileIterativeRecipFinish << "\n"
                << "amoeba_pme_profile_iterative_recip_fft_ms=" << 1000.0*profileIterativeRecipFFT << "\n"
                << "amoeba_pme_profile_iterative_recip_convolution_ms=" << 1000.0*profileIterativeRecipConvolution << "\n"
                << "amoeba_pme_profile_iterative_recip_target_ifft_ms=" << 1000.0*profileIterativeRecipTargetIfft << "\n"
                << "amoeba_pme_profile_iterative_recip_target_recover_ms=" << 1000.0*profileIterativeRecipTargetRecover << "\n"
                << "amoeba_pme_profile_iterative_recip_record_ms=" << 1000.0*profileIterativeRecipRecord << "\n"
                << "amoeba_pme_profile_iterative_diis_ms=" << 1000.0*profileIterativeDiis << "\n"
                << "amoeba_pme_profile_iterative_diis_record_ms=" << 1000.0*profileIterativeDiisRecord << "\n"
                << "amoeba_pme_profile_iterative_diis_build_ms=" << 1000.0*profileIterativeDiisBuild << "\n"
                << "amoeba_pme_profile_iterative_diis_solve_ms=" << 1000.0*profileIterativeDiisSolve << "\n"
                << "amoeba_pme_profile_iterative_diis_convergence_ms=" << 1000.0*profileIterativeDiisConvergence << "\n"
                << "amoeba_pme_profile_iterative_diis_update_ms=" << 1000.0*profileIterativeDiisUpdate << "\n"
                << "amoeba_pme_profile_iterative_diis_gpu_sync_ms=" << 1000.0*profileIterativeDiisGpuSync << "\n"
                << "amoeba_pme_profile_multigpu_barrier_ms=" << 1000.0*profileMultiGpuBarrier << "\n"
                << "amoeba_pme_profile_multigpu_fixed_recip_barrier_ms=" << 1000.0*profileMultiGpuFixedRecipBarrier << "\n"
                << "amoeba_pme_profile_multigpu_fixed_direct_barrier_ms=" << 1000.0*profileMultiGpuFixedDirectBarrier << "\n"
                << "amoeba_pme_profile_multigpu_iterative_recip_barrier_ms=" << 1000.0*profileMultiGpuIterativeRecipBarrier << "\n"
                << "amoeba_pme_profile_multigpu_fixed_reduce_ms=" << 1000.0*profileMultiGpuFixedReduce << "\n"
                << "amoeba_pme_profile_multigpu_fixed_reduce_peer_copy_ms=" << 1000.0*profileMultiGpuFixedReducePeerCopy << "\n"
                << "amoeba_pme_profile_multigpu_fixed_reduce_sum_ms=" << 1000.0*profileMultiGpuFixedReduceSum << "\n"
                << "amoeba_pme_profile_multigpu_initial_broadcast_ms=" << 1000.0*profileMultiGpuInitialBroadcast << "\n"
                << "amoeba_pme_profile_multigpu_initial_broadcast_peer_copy_ms=" << 1000.0*profileMultiGpuInitialBroadcastPeerCopy << "\n"
                << "amoeba_pme_profile_multigpu_iterative_reduce_ms=" << 1000.0*profileMultiGpuIterativeReduce << "\n"
                << "amoeba_pme_profile_multigpu_iterative_reduce_peer_copy_ms=" << 1000.0*profileMultiGpuIterativeReducePeerCopy << "\n"
                << "amoeba_pme_profile_multigpu_iterative_reduce_sum_ms=" << 1000.0*profileMultiGpuIterativeReduceSum << "\n"
                << "amoeba_pme_profile_multigpu_iterative_broadcast_ms=" << 1000.0*profileMultiGpuIterativeBroadcast << "\n"
                << "amoeba_pme_profile_multigpu_iterative_broadcast_peer_copy_ms=" << 1000.0*profileMultiGpuIterativeBroadcastPeerCopy << "\n"
                << "amoeba_pme_profile_multigpu_reciprocal_grid_reduce_ms=" << 1000.0*profileMultiGpuReciprocalGridReduce << "\n"
                << "amoeba_pme_profile_multigpu_reciprocal_grid_reduce_peer_copy_ms=" << 1000.0*profileMultiGpuReciprocalGridReducePeerCopy << "\n"
                << "amoeba_pme_profile_multigpu_reciprocal_grid_reduce_sum_ms=" << 1000.0*profileMultiGpuReciprocalGridReduceSum << "\n"
                << "amoeba_pme_profile_multigpu_reciprocal_grid_broadcast_ms=" << 1000.0*profileMultiGpuReciprocalGridBroadcast << "\n"
                << "amoeba_pme_profile_multigpu_reciprocal_grid_broadcast_peer_copy_ms=" << 1000.0*profileMultiGpuReciprocalGridBroadcastPeerCopy << "\n"
                << "amoeba_pme_profile_multigpu_potential_gather_ms=" << 1000.0*profileMultiGpuPotentialGather << "\n"
                << "amoeba_pme_profile_multigpu_potential_gather_peer_copy_ms=" << 1000.0*profileMultiGpuPotentialGatherPeerCopy << "\n"
                << "amoeba_pme_profile_final_direct_ms=" << 1000.0*profileFinalDirect << "\n"
                << "amoeba_pme_profile_final_reciprocal_ms=" << 1000.0*profileFinalReciprocal << "\n"
                << "amoeba_pme_profile_final_recip_transform_ms=" << 1000.0*profileFinalRecipTransform << "\n"
                << "amoeba_pme_profile_final_recip_force_ms=" << 1000.0*profileFinalRecipForce << "\n"
                << "amoeba_pme_profile_final_recip_esp_self_host_ms=" << 1000.0*profileFinalRecipEspSelfHost << "\n"
                << "amoeba_pme_profile_map_torque_ms=" << 1000.0*profileMapTorque << "\n"
                << "amoeba_pme_profile_total_direct_ms=" << 1000.0*totalDirect << "\n"
                << "amoeba_pme_profile_total_reciprocal_ms=" << 1000.0*totalReciprocal << "\n"
                << "amoeba_pme_profile_total_measured_ms=" << 1000.0*totalMeasured << "\n"
                << "amoeba_pme_profile_iterative_calls=" << profileIterativeCalls << "\n";
        std::cout << profile.str() << std::flush;
    }

    // Correction for the neutralizing plasma.

    if (usePME) {
        Vec3 a, b, c;
        cc.getPeriodicBoxVectors(a, b, c);
        double volume = a[0] * b[1] * c[2];
        // The zero Fourier mode of the PSWF residual supplies the ESP background energy.
        if (useESP)
            return -totalCharge*totalCharge*cutoffDistance*cutoffDistance*espPlasmaEnergyFactor/(EPSILON0*volume);
        return -totalCharge*totalCharge/(8*EPSILON0*volume*pmeAlpha*pmeAlpha);
    }
    else
        return 0.0;
}

void CommonCalcAmoebaMultipoleForceKernel::computeInducedField() {
    NonbondedUtilities& nb = cc.getNonbondedUtilities();
    const bool multiGpuPrimaryOwnedDipoles = usePrimaryContextMultiGpuPolarization();
    const bool isPrimaryContext = (cc.getContextIndex() == 0);
    const bool distributedReciprocal = (multiGpuPrimaryOwnedDipoles &&
            polarizationType == AmoebaMultipoleForce::Mutual && pmeGrid1.isInitialized());
    int startTileIndex = nb.getStartTileIndex();
    int numTileIndices = nb.getNumTiles();
    int numForceThreadBlocks = nb.getNumForceThreadBlocks();
    static int amoebaInducedRecipCallCountEsp = 0;
    static int amoebaInducedRecipCallCountPme = 0;
    const bool debugAmoebaInduced = shouldDebugAmoebaEspInducedGrid();
    static std::mutex amoebaInducedDebugMutex;
    static std::set<int> printedAmoebaInducedPmeContexts;
    static std::set<int> printedAmoebaInducedEspContexts;
    std::set<int>& printedContexts = useESP ? printedAmoebaInducedEspContexts : printedAmoebaInducedPmeContexts;
    bool dumpInducedDebug = false;
    const bool allowContextInducedDebug = (cc.getNumContexts() == 1 || isPrimaryContext);
    if (debugAmoebaInduced && allowContextInducedDebug) {
        std::lock_guard<std::mutex> lock(amoebaInducedDebugMutex);
        dumpInducedDebug = printedContexts.insert(cc.getContextIndex()).second;
    }
    const int callIndex = debugAmoebaInduced ? (useESP ? amoebaInducedRecipCallCountEsp++ : amoebaInducedRecipCallCountPme++) : 0;
    const bool captureFirstInducedUpdate = dumpInducedDebug;
    auto runDebugReducedFieldSnapshot = [&]() {
        if (!dumpInducedDebug || !isPrimaryContext)
            return;
        ComputeEvent syncEvent = cc.createEvent();
        syncEvent->enqueue();
        syncEvent->wait();
        vector<long long> inducedFieldHost(inducedField.getSize());
        vector<long long> inducedFieldPolarHost(inducedFieldPolar.getSize());
        inducedField.download(inducedFieldHost.data());
        inducedFieldPolar.download(inducedFieldPolarHost.data());
        cerr << "AMOEBA_ESP_INDUCED_FIELD_REDUCED useESP=" << (useESP ? 1 : 0)
             << " context=" << cc.getContextIndex()
             << " call=" << callIndex
             << " inducedField_l2=" << setprecision(10) << fixed << computeVectorL2(inducedFieldHost)
             << " inducedFieldPolar_l2=" << setprecision(10) << fixed << computeVectorL2(inducedFieldPolarHost)
             << endl;
    };
    auto profiledBarrier = [&](double* siteProfile) {
        if (profilePmeActive) {
            auto start = std::chrono::high_resolution_clock::now();
            multiGpuPhaseBarrier();
            auto end = std::chrono::high_resolution_clock::now();
            double elapsed = std::chrono::duration<double>(end-start).count();
            profileMultiGpuBarrier += elapsed;
            if (siteProfile != NULL)
                *siteProfile += elapsed;
        }
        else
            multiGpuPhaseBarrier();
    };
    computeInducedFieldKernel->setArg(6, startTileIndex);
    computeInducedFieldKernel->setArg(7, numTileIndices);
    if (usePME) {
        setPeriodicBoxArgs(cc, computeInducedFieldKernel, 10);
        computeInducedFieldKernel->setArg(15, (int) nb.getInteractingTiles().getSize());
    }
    auto runDirectField = [&]() {
        const bool skipInducedFieldClear = false;
        const bool skipInducedFieldPolarClear = false;
        const bool useFusedDirectClear = true;
        auto runDirectFieldClearField = [&]() {
            if (!useFusedDirectClear && !skipInducedFieldClear)
                cc.clearBuffer(inducedField);
        };
        auto runDirectFieldClearFieldPolar = [&]() {
            if (!useFusedDirectClear && !skipInducedFieldPolarClear)
                cc.clearBuffer(inducedFieldPolar);
        };
        auto runDirectFieldClearFused = [&]() {
            if (!skipInducedFieldClear)
                cc.clearBuffer(inducedField);
            if (!skipInducedFieldPolarClear)
                cc.clearBuffer(inducedFieldPolar);
        };
        auto runDirectFieldClearOther = [&]() {
            if (polarizationType == AmoebaMultipoleForce::Extrapolated) {
                cc.clearBuffer(inducedDipoleFieldGradient);
                cc.clearBuffer(inducedDipoleFieldGradientPolar);
            }
            if (gkKernel != NULL) {
                cc.clearBuffer(gkKernel->getInducedField());
                cc.clearBuffer(gkKernel->getInducedFieldPolar());
                if (polarizationType == AmoebaMultipoleForce::Extrapolated) {
                    cc.clearBuffer(inducedDipoleFieldGradientGk);
                    cc.clearBuffer(inducedDipoleFieldGradientGkPolar);
                }
            }
        };
        auto runDirectFieldKernel = [&]() {
            computeInducedFieldKernel->execute(numForceThreadBlocks*inducedFieldThreads, inducedFieldThreads);
        };
        if (profilePmeActive) {
            const double clearFieldTime = useFusedDirectClear ? timeAndSync(cc, runDirectFieldClearFused) : timeAndSync(cc, runDirectFieldClearField);
            const double clearFieldPolarTime = useFusedDirectClear ? 0.0 : timeAndSync(cc, runDirectFieldClearFieldPolar);
            const double clearOtherTime = timeAndSync(cc, runDirectFieldClearOther);
            const double kernelTime = timeAndSync(cc, runDirectFieldKernel);
            profileIterativeDirectClearField += clearFieldTime;
            profileIterativeDirectClearFieldPolar += clearFieldPolarTime;
            profileIterativeDirectClearOther += clearOtherTime;
            profileIterativeDirectClear += clearFieldTime + clearFieldPolarTime + clearOtherTime;
            profileIterativeDirectKernel += kernelTime;
            profileIterativeDirect += clearFieldTime + clearFieldPolarTime + clearOtherTime + kernelTime;
        }
        else {
            if (useFusedDirectClear)
                runDirectFieldClearFused();
            else {
                runDirectFieldClearField();
                runDirectFieldClearFieldPolar();
            }
            runDirectFieldClearOther();
            runDirectFieldKernel();
        }
    };
    runDirectField();
    if (multiGpuPrimaryOwnedDipoles && polarizationType == AmoebaMultipoleForce::Mutual && !distributedReciprocal) {
        prepareInducedFieldsForReduction();
        if (isPrimaryContext) {
            waitForIterativeReducePhaseArmOnPrimary();
            auto runIterativeReducePrimary = [&]() {
                launchIterativeReduceToPrimary();
                waitForIterativeReduceOnPrimary();
            };
            if (profilePmeActive)
                profileMultiGpuIterativeReduce += timeAndSync(cc, runIterativeReducePrimary);
            else
                runIterativeReducePrimary();
            advanceIterativeReducePhaseGeneration();
        }
        else
            waitForIterativeReduceOnSecondary();
    }
    if (pmeGrid1.isInitialized()) {
        setInducedReciprocalAtomRange(distributedReciprocal ? recipAtomStart : 0,
                                      distributedReciprocal ? recipAtomCount : cc.getNumAtoms());
        const bool captureInducedUpdate = captureFirstInducedUpdate;
        vector<long long> inducedFieldBeforeHost;
        vector<double> inducedDipoleBeforeHost;
        if (captureInducedUpdate) {
            inducedFieldBeforeHost.resize(inducedField.getSize());
            inducedDipoleBeforeHost.resize(inducedDipole.getSize());
            inducedField.download(inducedFieldBeforeHost.data());
            inducedDipole.download(inducedDipoleBeforeHost.data());
        }
        auto runReciprocalField = [&]() {
            const int gridElements = gridSizeX*gridSizeY*gridSizeZ;
            auto runClear = [&]() {
                if (useFixedPointChargeSpreading())
                    cc.clearBuffer(pmeGridLong);
                else
                    cc.clearBuffer(pmeGrid1);
            };
            auto runBuildIterativeSpreadBins = [&]() {
                if (!useEspBinnedIterSpread)
                    return;
                if (espIterSpreadBinsValid)
                    return;
                clearEspIterSpreadBinsKernel->execute((int) espIterSpreadBinCounts.getSize());
                countEspIterSpreadBinsKernel->execute(cc.getNumAtoms());
                if (espIterSpreadBinBlockOffsets.getSize() <= 1024) {
                    // These kernels map GROUP_ID directly to a bin/scan-block, so
                    // capping the grid would silently skip bins.
                    scanEspIterSpreadBinsKernel->execute((int) espIterSpreadBinBlockOffsets.getSize()*256, 256);
                    prefixEspIterSpreadBinBlocksKernel->execute(1024, 1024);
                    addEspIterSpreadBinBlockOffsetsKernel->execute((int) espIterSpreadBinCounts.getSize());
                }
                else
                    prefixEspIterSpreadBinsKernel->execute(256, 256);
                cc.clearBuffer(espIterSpreadActiveBinCount);
                collectEspIterSpreadActiveBinsKernel->execute((int) espIterSpreadBinCounts.getSize());
                scatterEspIterSpreadBinsKernel->execute(cc.getNumAtoms());
                espIterSpreadBinsValid = true;
            };
            auto runSpreadKernel = [&]() {
                if (mixed4) {
                    auto launch=getAmoebaEspGromacsCachedLaunchInfo(recipAtomCount,ctrl32 ? 5 : 4);
                    jSpread->execute(launch.totalThreads,launch.blockSize);
                    return;
                }
                if (useEspBinnedIterSpread && useESP) {
                    ComputeKernel binnedKernel = binnedIterSpreadKernel;
                    if (binnedKernel != NULL) {
                        const int blockSize = getAmoebaEspBinnedIterSpreadBlockSize(espOrder);
                        if (blockSize <= binnedKernel->getMaxBlockSize()) {
                            // Each block strides over the compacted non-empty bin
                            // list.  Capped execute() is safe here and avoids
                            // launching one block per empty spatial bin.
                            binnedKernel->execute(cc.getNumThreadBlocks()*blockSize, blockSize);
                            return;
                        }
                    }
                }
                if (useEspInducedGeometryCache) {
                    if (useEspGromacsCachedSpread) {
                        AmoebaEspGromacsCachedLaunchInfo launch = getAmoebaEspGromacsCachedLaunchInfo(recipAtomCount, espOrder);
                        if (launch.totalThreads > 0)
                            pmeSpreadInducedDipolesCachedGromacsKernel->execute(launch.totalThreads, launch.blockSize);
                    }
                    else
                        pmeSpreadInducedDipolesCachedKernel->execute(cc.getNumAtoms());
                }
                else
                    pmeSpreadInducedDipolesKernel->execute(cc.getNumAtoms());
            };
            auto runFinish = [&]() {
                if (useFixedPointChargeSpreading())
                    pmeFinishSpreadChargeKernel->execute(pmeGrid1.getSize());
            };
            auto runDebugSpreadSnapshot = [&]() {
                if (!dumpInducedDebug)
                    return;
                ComputeEvent syncEvent = cc.createEvent();
                syncEvent->enqueue();
                syncEvent->wait();
                const int printCount = 8;
                if (useFixedPointChargeSpreading()) {
                    vector<unsigned long long> spreadLongHost(pmeGridLong.getSize());
                    pmeGridLong.download(spreadLongHost);
                    vector<double> spreadLongAsDouble(min((int) spreadLongHost.size(), printCount));
                    for (int i = 0; i < (int) spreadLongAsDouble.size(); i++)
                        spreadLongAsDouble[i] = (double) ((long long) spreadLongHost[i]);
                    long double spreadLongL2 = 0;
                    for (auto v : spreadLongHost) {
                        long double x = (long double) ((long long) v);
                        spreadLongL2 += x*x;
                    }
                    cerr << "AMOEBA_ESP_INDUCED_GRID_SPREAD useESP=" << (useESP ? 1 : 0)
                         << " context=" << cc.getContextIndex()
                         << " atom_start=" << recipAtomStart
                         << " atom_count=" << recipAtomCount
                         << " call=" << callIndex << " fixed_point=1 l2=" << setprecision(10) << fixed << sqrt((double) spreadLongL2) << endl;
                    printVectorSlice("am_esp_induced_spread_long[0:8]=", spreadLongAsDouble, 8);
                }
                else {
                    vector<double> spreadHost(2*pmeGrid1.getSize());
                    pmeGrid1.download(spreadHost.data());
                    cerr << "AMOEBA_ESP_INDUCED_GRID_SPREAD useESP=" << (useESP ? 1 : 0)
                         << " context=" << cc.getContextIndex()
                         << " atom_start=" << recipAtomStart
                         << " atom_count=" << recipAtomCount
                         << " call=" << callIndex << " fixed_point=0 l2=" << setprecision(10) << fixed << computeComplexGridL2(spreadHost) << endl;
                    printVectorSlice("am_esp_induced_spread[0:8]=", spreadHost, printCount);
                }
            };
            auto runFFT = [&]() {
                fft->execFFT(pmeGrid1, pmeGrid2, true);
            };
            auto runConvolution = [&]() {
                (mixed4 ? jConv : pmeConvolutionKernel)->execute(gridElements, 256);
            };
            auto runDebugConvolutionSnapshot = [&]() {
                if (!dumpInducedDebug)
                    return;
                ComputeEvent syncEvent = cc.createEvent();
                syncEvent->enqueue();
                syncEvent->wait();
                vector<double> convHost(2*pmeGrid2.getSize());
                pmeGrid2.download(convHost.data());
                cerr << "AMOEBA_ESP_INDUCED_GRID_CONV useESP=" << (useESP ? 1 : 0)
                     << " context=" << cc.getContextIndex()
                     << " atom_start=" << recipAtomStart
                     << " atom_count=" << recipAtomCount
                     << " call=" << callIndex << " l2=" << setprecision(10) << fixed << computeComplexGridL2(convHost) << endl;
                printVectorSlice("am_esp_induced_conv[0:8]=", convHost, 8);
            };
            auto runTargetIfft = [&]() {
                fft->execFFT(pmeGrid2, pmeGrid1, false);
            };
            auto runDebugRecoveredGridSnapshot = [&]() {
                if (!dumpInducedDebug)
                    return;
                ComputeEvent syncEvent = cc.createEvent();
                syncEvent->enqueue();
                syncEvent->wait();
                vector<double> realGridHost(2*pmeGrid1.getSize());
                pmeGrid1.download(realGridHost.data());
                cerr << "AMOEBA_ESP_INDUCED_GRID_REACHED useESP=" << (useESP ? 1 : 0)
                     << " context=" << cc.getContextIndex()
                     << " atom_start=" << recipAtomStart
                     << " atom_count=" << recipAtomCount
                     << " call=" << callIndex << " l2=" << setprecision(10) << fixed << computeComplexGridL2(realGridHost) << endl;
                printVectorSlice("am_esp_induced_grid_ifft[0:8]=", realGridHost, 8);
            };
            auto runTargetRecover = [&]() {
                const bool useFusedIterativeField = (useESP || ctrlSpline) && useEspInducedGeometryCache &&
                        polarizationType == AmoebaMultipoleForce::Mutual && shouldUseAmoebaEspFusedIterativeField();
                if (useFusedIterativeField) {
                    if (useEspGromacsCachedFieldRecover) {
                        AmoebaEspGromacsCachedLaunchInfo launch = getAmoebaEspGromacsCachedFieldLaunchInfo(recipAtomCount, mixed4 ? 4 : espOrder);
                        if (launch.totalThreads > 0)
                            (mixed4 ? jField : pmeInducedFieldCachedGromacsKernel)->execute(launch.totalThreads, launch.blockSize);
                    }
                    else
                        executeAmoebaEspInducedRecoverKernel(pmeInducedFieldCachedKernel, cc.getNumAtoms());
                    return;
                }
                const bool capturePotentialUpdate = captureInducedUpdate;
                vector<double> phidpBeforeHost;
                vector<double> phidBeforeHost;
                vector<double> phipBeforeHost;
                if (capturePotentialUpdate) {
                    phidpBeforeHost.resize(pmePhidp.getSize());
                    phidBeforeHost.resize(pmePhid.getSize());
                    phipBeforeHost.resize(pmePhip.getSize());
                    pmePhidp.download(phidpBeforeHost.data());
                    pmePhid.download(phidBeforeHost.data());
                    pmePhip.download(phipBeforeHost.data());
                }
                if (useEspInducedGeometryCache)
                    executeAmoebaEspInducedRecoverKernel(pmeInducedPotentialCachedKernel, cc.getNumAtoms());
                else
                    pmeInducedPotentialKernel->execute(cc.getNumAtoms());
                if (!(capturePotentialUpdate || dumpInducedDebug))
                    return;
                ComputeEvent syncEvent = cc.createEvent();
                syncEvent->enqueue();
                syncEvent->wait();
                const int numAtoms = cc.getNumAtoms();
                vector<double> phidpHost(pmePhidp.getSize());
                vector<double> phidHost(pmePhid.getSize());
                vector<double> phipHost(pmePhip.getSize());
                pmePhidp.download(phidpHost.data());
                pmePhid.download(phidHost.data());
                pmePhip.download(phipHost.data());
                if (capturePotentialUpdate) {
                    long double phidBeforeL2 = 0.0;
                    long double phidAfterL2 = 0.0;
                    long double phidDeltaL2 = 0.0;
                    long double phipBeforeL2 = 0.0;
                    long double phipAfterL2 = 0.0;
                    long double phipDeltaL2 = 0.0;
                    long double phidpBeforeL2 = 0.0;
                    long double phidpAfterL2 = 0.0;
                    long double phidpDeltaL2 = 0.0;
                    const int nPhid = pmePhid.getSize();
                    const int nPhip = pmePhip.getSize();
                    const int nPhidp = pmePhidp.getSize();
                    for (int i = 0; i < nPhid; i++) {
                        const long double before = (long double) phidBeforeHost[i];
                        const long double after = (long double) phidHost[i];
                        const long double delta = after-before;
                        phidBeforeL2 += before*before;
                        phidAfterL2 += after*after;
                        phidDeltaL2 += delta*delta;
                    }
                    for (int i = 0; i < nPhip; i++) {
                        const long double before = (long double) phipBeforeHost[i];
                        const long double after = (long double) phipHost[i];
                        const long double delta = after-before;
                        phipBeforeL2 += before*before;
                        phipAfterL2 += after*after;
                        phipDeltaL2 += delta*delta;
                    }
                    for (int i = 0; i < nPhidp; i++) {
                        const long double before = (long double) phidpBeforeHost[i];
                        const long double after = (long double) phidpHost[i];
                        const long double delta = after-before;
                        phidpBeforeL2 += before*before;
                        phidpAfterL2 += after*after;
                        phidpDeltaL2 += delta*delta;
                    }
                    cerr << "AMOEBA_ESP_INDUCED_PHI_UPDATE useESP=" << (useESP ? 1 : 0)
                         << " context=" << cc.getContextIndex()
                         << " atom_start=" << recipAtomStart
                         << " atom_count=" << recipAtomCount
                         << " call=" << callIndex
                         << " phid_pre_l2=" << setprecision(10) << fixed << sqrt((double) phidBeforeL2)
                         << " phid_post_l2=" << setprecision(10) << fixed << sqrt((double) phidAfterL2)
                         << " phid_delta_l2=" << setprecision(10) << fixed << sqrt((double) phidDeltaL2)
                         << " phip_pre_l2=" << setprecision(10) << fixed << sqrt((double) phipBeforeL2)
                         << " phip_post_l2=" << setprecision(10) << fixed << sqrt((double) phipAfterL2)
                         << " phip_delta_l2=" << setprecision(10) << fixed << sqrt((double) phipDeltaL2)
                         << " phidp_pre_l2=" << setprecision(10) << fixed << sqrt((double) phidpBeforeL2)
                         << " phidp_post_l2=" << setprecision(10) << fixed << sqrt((double) phidpAfterL2)
                         << " phidp_delta_l2=" << setprecision(10) << fixed << sqrt((double) phidpDeltaL2)
                         << endl;
                }
                else {
                    cerr << "AMOEBA_ESP_INDUCED_PHI useESP=" << (useESP ? 1 : 0)
                         << " context=" << cc.getContextIndex()
                         << " atom_start=" << recipAtomStart
                         << " atom_count=" << recipAtomCount
                         << " call=" << callIndex
                         << " phidp_l2=" << setprecision(10) << fixed << computeVectorL2(phidpHost)
                         << " phid_l2=" << setprecision(10) << fixed << computeVectorL2(phidHost)
                         << " phip_l2=" << setprecision(10) << fixed << computeVectorL2(phipHost)
                         << endl;
                }
                const int atomsToPrint = std::min(2, numAtoms);
                for (int atom = 0; atom < atomsToPrint; atom++) {
                    vector<double> atomPhid(10), atomPhip(10), atomPhidp(20);
                    for (int comp = 0; comp < 10; comp++) {
                        atomPhid[comp] = phidHost[comp*numAtoms + atom];
                        atomPhip[comp] = phipHost[comp*numAtoms + atom];
                    }
                    for (int comp = 0; comp < 20; comp++)
                        atomPhidp[comp] = phidpHost[comp*numAtoms + atom];
                    ostringstream label;
                    label << "am_esp_induced_phidp_atom" << atom << "[0:20]=";
                    printVectorSlice(label.str(), atomPhidp, 20);
                    label.str("");
                    label << "am_esp_induced_phid_atom" << atom << "[0:10]=";
                    printVectorSlice(label.str(), atomPhid, 10);
                    label.str("");
                    label << "am_esp_induced_phip_atom" << atom << "[0:10]=";
                    printVectorSlice(label.str(), atomPhip, 10);
                    const double q22c = (atomPhidp[10] - atomPhidp[15]);
                    const double q22cAlt = (atomPhidp[13] - atomPhidp[11]);
                    const double q22c2 = (atomPhidp[14] - atomPhidp[19]);
                    const double q22s = atomPhidp[13];
                    const double q22s2 = atomPhidp[15];
                    const double q22s3 = atomPhidp[19];
                    cerr << "am_esp_induced_q22_diagnostics_atom" << atom << " q22c=" << setprecision(10) << fixed << q22c
                         << " q22c_alt=" << q22cAlt << " q22c_2=" << q22c2
                         << " q22s=" << q22s << " q22s_2=" << q22s2 << " q22s_3=" << q22s3 << endl;
                }
            };
            auto runDebugPotentialSnapshot = [&]() {
            };
            auto runRecord = [&]() {
                const bool useFusedIterativeField = (useESP || ctrlSpline) && useEspInducedGeometryCache &&
                        polarizationType == AmoebaMultipoleForce::Mutual && shouldUseAmoebaEspFusedIterativeField();
                if (useFusedIterativeField)
                    return;
                pmeRecordInducedFieldDipolesKernel->execute(cc.getNumAtoms());
            };
            auto runDebugRecordSnapshot = [&]() {
                if (!dumpInducedDebug && !captureInducedUpdate)
                    return;
                ComputeEvent syncEvent = cc.createEvent();
                syncEvent->enqueue();
                syncEvent->wait();
                vector<long long> inducedFieldHost(inducedField.getSize());
                vector<double> inducedDipoleHost(inducedDipole.getSize());
                vector<long long> inducedFieldPolarHost(inducedFieldPolar.getSize());
                vector<double> inducedDipolePolarHost(inducedDipolePolar.getSize());
                inducedField.download(inducedFieldHost.data());
                inducedDipole.download(inducedDipoleHost.data());
                inducedFieldPolar.download(inducedFieldPolarHost.data());
                inducedDipolePolar.download(inducedDipolePolarHost.data());
                cerr << "AMOEBA_ESP_INDUCED_FIELD_RECORD useESP=" << (useESP ? 1 : 0)
                     << " context=" << cc.getContextIndex()
                     << " atom_start=" << recipAtomStart
                     << " atom_count=" << recipAtomCount
                     << " call=" << callIndex
                     << " inducedField_l2=" << setprecision(10) << fixed << computeVectorL2(inducedFieldHost)
                     << " inducedFieldPolar_l2=" << setprecision(10) << fixed << computeVectorL2(inducedFieldPolarHost)
                     << " inducedDipole_l2=" << setprecision(10) << fixed << computeVectorL2(inducedDipoleHost)
                     << " inducedDipolePolar_l2=" << setprecision(10) << fixed << computeVectorL2(inducedDipolePolarHost)
                     << endl;
                printVectorSlice("am_esp_induced_field[0:12]=", inducedFieldHost, 12);
                printVectorSlice("am_esp_induced_field_polar[0:12]=", inducedFieldPolarHost, 12);
                printVectorSlice("am_esp_induced_dipole[0:12]=", inducedDipoleHost, 12);
                if (captureInducedUpdate) {
                    const int nField = inducedFieldHost.size();
                    const int nDipole = inducedDipoleHost.size();
                    long double inducedFieldBeforeL2 = 0.0;
                    long double inducedFieldAfterL2 = 0.0;
                    long double inducedFieldDeltaL2 = 0.0;
                    long double inducedDipoleBeforeL2 = 0.0;
                    long double inducedDipoleAfterL2 = 0.0;
                    long double inducedDipoleDeltaL2 = 0.0;
                    for (int i = 0; i < nField; i++) {
                        const long double before = (long double) inducedFieldBeforeHost[i];
                        const long double after = (long double) inducedFieldHost[i];
                        const long double delta = after - before;
                        inducedFieldBeforeL2 += before*before;
                        inducedFieldAfterL2 += after*after;
                        inducedFieldDeltaL2 += delta*delta;
                    }
                    for (int i = 0; i < nDipole; i++) {
                        const long double before = (long double) inducedDipoleBeforeHost[i];
                        const long double after = (long double) inducedDipoleHost[i];
                        const long double delta = after - before;
                        inducedDipoleBeforeL2 += before*before;
                        inducedDipoleAfterL2 += after*after;
                        inducedDipoleDeltaL2 += delta*delta;
                    }
                    cerr << "AMOEBA_ESP_INDUCED_FIELD_UPDATE useESP=" << (useESP ? 1 : 0)
                         << " context=" << cc.getContextIndex()
                         << " atom_start=" << recipAtomStart
                         << " atom_count=" << recipAtomCount
                         << " call=" << callIndex
                         << " field_before_l2=" << setprecision(10) << fixed << sqrt((double) inducedFieldBeforeL2)
                         << " field_after_l2=" << setprecision(10) << fixed << sqrt((double) inducedFieldAfterL2)
                         << " field_delta_l2=" << setprecision(10) << fixed << sqrt((double) inducedFieldDeltaL2)
                         << " dipole_before_l2=" << setprecision(10) << fixed << sqrt((double) inducedDipoleBeforeL2)
                         << " dipole_after_l2=" << setprecision(10) << fixed << sqrt((double) inducedDipoleAfterL2)
                         << " dipole_delta_l2=" << setprecision(10) << fixed << sqrt((double) inducedDipoleDeltaL2)
                         << endl;
                }
            };
            if (distributedReciprocal) {
                if (profilePmeActive) {
                    profileIterativeRecipClear += timeAndSync(cc, runClear);
                    profileIterativeRecipSpreadKernel += timeAndSync(cc, runSpreadKernel);
                    profileIterativeRecipFinish += timeAndSync(cc, runFinish);
                }
                else {
                    runClear();
                    runSpreadKernel();
                    runFinish();
                }
                runDebugSpreadSnapshot();
                // The phase barrier only synchronizes CPU threads.  The primary
                // context may read the per-GPU grids immediately after it, so
                // each context must flush its spread/finish kernels first.
                syncCurrentContext();
                profiledBarrier(&profileMultiGpuIterativeRecipBarrier);
                if (isPrimaryContext)
                    reduceReciprocalGridToPrimary();
                profiledBarrier(&profileMultiGpuIterativeRecipBarrier);
                if (isPrimaryContext) {
                    if (profilePmeActive) {
                        profileIterativeRecipFFT += timeAndSync(cc, runFFT);
                        profileIterativeRecipConvolution += timeAndSync(cc, runConvolution);
                        profileIterativeRecipTargetIfft += timeAndSync(cc, runTargetIfft);
                    }
                    else {
                        runFFT();
                        runConvolution();
                        runTargetIfft();
                    }
                    runDebugConvolutionSnapshot();
                    runDebugRecoveredGridSnapshot();
                    // Ensure the inverse FFT has completed before the primary
                    // broadcasts the recovered reciprocal grid to secondaries.
                    syncCurrentContext();
                }
                profiledBarrier(&profileMultiGpuIterativeRecipBarrier);
                if (isPrimaryContext)
                    broadcastReciprocalGridFromPrimary();
                profiledBarrier(&profileMultiGpuIterativeRecipBarrier);
                if (profilePmeActive) {
                    profileIterativeRecipTargetRecover += timeAndSync(cc, runTargetRecover);
                    profileIterativeRecipRecord += timeAndSync(cc, runRecord);
                }
                else {
                    runTargetRecover();
                    runDebugPotentialSnapshot();
                    runRecord();
                }
                runDebugPotentialSnapshot();
                runDebugRecordSnapshot();
            }
            else if (profilePmeActive) {
                profileIterativeRecipClear += timeAndSync(cc, runClear);
                profileIterativeRecipBinBuild += timeAndSync(cc, runBuildIterativeSpreadBins);
                profileIterativeRecipSpreadKernel += timeAndSync(cc, runSpreadKernel);
                profileIterativeRecipFinish += timeAndSync(cc, runFinish);
                runDebugSpreadSnapshot();
                profileIterativeRecipFFT += timeAndSync(cc, runFFT);
                profileIterativeRecipConvolution += timeAndSync(cc, runConvolution);
                runDebugConvolutionSnapshot();
                profileIterativeRecipTargetIfft += timeAndSync(cc, runTargetIfft);
                profileIterativeRecipTargetRecover += timeAndSync(cc, runTargetRecover);
                profileIterativeRecipRecord += timeAndSync(cc, runRecord);
                runDebugRecoveredGridSnapshot();
                runDebugPotentialSnapshot();
                runDebugRecordSnapshot();
            }
            else {
                runClear();
                runBuildIterativeSpreadBins();
                runSpreadKernel();
                runFinish();
                runDebugSpreadSnapshot();
                runFFT();
                runConvolution();
                runDebugConvolutionSnapshot();
                runTargetIfft();
                runDebugRecoveredGridSnapshot();
                runTargetRecover();
                runDebugPotentialSnapshot();
                runRecord();
                runDebugRecordSnapshot();
            }
        };
        if (test4) {
            test4=false;
            vector<float> d,p;
            vector<long long> fd,fp,t1,t2;
            inducedDipole.download(d); inducedDipolePolar.download(p);
            inducedField.download(fd); inducedFieldPolar.download(fp);
            int n=cc.getNumAtoms(), stride=cc.getPaddedNumAtoms();
            vector<float> u(d.size(),0),v(p.size(),0);
            for (int i=0;i<3*n;i++) {
                u[i]=0.002*std::sin(0.37*i+0.13);
                v[i]=0.002*std::cos(0.17*i+0.71);
            }
            inducedDipole.upload(u); inducedDipolePolar.upload(v);
            cc.clearBuffer(inducedField); cc.clearBuffer(inducedFieldPolar);
            runReciprocalField();
            inducedField.download(t1); inducedFieldPolar.download(t2);
            double a=0,b=0,x=0,y=0,e=0,f=0;
            for (int i=0;i<3*n;i++) {
                int j=i/3+(i%3)*stride;
                double h=t1[j]/4294967296., k=t2[j]/4294967296.;
                a+=u[i]*k; b+=v[i]*h;
                x+=u[i]*u[i]; y+=v[i]*v[i]; e+=h*h; f+=k*k;
            }
            double defect=std::abs(a-b)/(sqrt(x*f)+sqrt(y*e));
            if (!(defect<2e-6 && x*f*y*e>0)) throw OpenMMException("P4 reciprocity failed");
            std::cerr<<"JOINT_RECIP "<<std::setprecision(16)<<a<<" "<<b<<" "<<defect<<std::endl;
            inducedDipole.upload(d); inducedDipolePolar.upload(p);
            inducedField.upload(fd); inducedFieldPolar.upload(fp);
        }
        if (!multiGpuPrimaryOwnedDipoles || isPrimaryContext || distributedReciprocal) {
            if (profilePmeActive)
                profileIterativeReciprocal += timeAndSync(cc, runReciprocalField);
            else
                runReciprocalField();
        }
        if (distributedReciprocal) {
            prepareInducedFieldsForReduction();
            if (isPrimaryContext) {
                waitForIterativeReducePhaseArmOnPrimary();
                auto runIterativeReducePrimary = [&]() {
                    launchIterativeReduceToPrimary();
                    waitForIterativeReduceOnPrimary();
                };
                if (profilePmeActive)
                    profileMultiGpuIterativeReduce += timeAndSync(cc, runIterativeReducePrimary);
                else
                    runIterativeReducePrimary();
                runDebugReducedFieldSnapshot();
                advanceIterativeReducePhaseGeneration();
            }
            else {
                waitForIterativeReduceOnSecondary();
            }
        }
        if (multiGpuPrimaryOwnedDipoles && polarizationType == AmoebaMultipoleForce::Mutual && !distributedReciprocal &&
                !shouldSkipAmoebaMultiGpuIterativeRecipBarrier())
            profiledBarrier(&profileMultiGpuIterativeRecipBarrier);
    }
    if (profilePmeActive)
        profileIterativeCalls++;
}

bool CommonCalcAmoebaMultipoleForceKernel::iterateDipolesByDIIS(int iteration) {
    auto profileStart = std::chrono::high_resolution_clock::now();
    auto finalizeProfile = [&]() {
        if (profilePmeActive) {
            auto profileEnd = std::chrono::high_resolution_clock::now();
            profileIterativeDiis += std::chrono::duration<double>(profileEnd-profileStart).count();
        }
    };
    auto profileCpuSection = [&](double& accum, const std::function<void()>& fn) {
        if (!profilePmeActive) {
            fn();
            return;
        }
        auto start = std::chrono::high_resolution_clock::now();
        fn();
        auto end = std::chrono::high_resolution_clock::now();
        accum += std::chrono::duration<double>(end-start).count();
    };
    auto syncDiisGpuIfProfiling = [&]() {
        if (!profilePmeActive)
            return;
        auto gpuSyncStart = std::chrono::high_resolution_clock::now();
        ComputeEvent gpuSyncEvent = cc.createEvent();
        gpuSyncEvent->enqueue();
        gpuSyncEvent->wait();
        auto gpuSyncEnd = std::chrono::high_resolution_clock::now();
        profileIterativeDiisGpuSync += std::chrono::duration<double>(gpuSyncEnd-gpuSyncStart).count();
    };
    void* npt = NULL;
    mm_float2* errors = (mm_float2*) cc.getPinnedBuffer();

    // Record the dipoles and errors into the lists of previous dipoles.

    auto runRecord = [&]() {
        recordDIISDipolesKernel->setArg(13, iteration);
        if (gkKernel != NULL) {
            recordDIISDipolesKernel->setArg(6, gkKernel->getField());
            recordDIISDipolesKernel->setArg(7, gkKernel->getInducedField());
            recordDIISDipolesKernel->setArg(8, gkKernel->getInducedFieldPolar());
            recordDIISDipolesKernel->setArg(9, gkKernel->getInducedDipoles());
            recordDIISDipolesKernel->setArg(10, gkKernel->getInducedDipolesPolar());
            recordDIISDipolesKernel->setArg(11, prevDipolesGk);
            recordDIISDipolesKernel->setArg(12, prevDipolesGkPolar);
            recordDIISDipolesKernel->setArg(14, 1);
            recordDIISDipolesKernel->execute(cc.getNumThreadBlocks()*64, 64);
        }
        recordDIISDipolesKernel->setArg(6, npt);
        recordDIISDipolesKernel->setArg(7, inducedField);
        recordDIISDipolesKernel->setArg(8, inducedFieldPolar);
        recordDIISDipolesKernel->setArg(9, inducedDipole);
        recordDIISDipolesKernel->setArg(10, inducedDipolePolar);
        recordDIISDipolesKernel->setArg(11, prevDipoles);
        recordDIISDipolesKernel->setArg(12, prevDipolesPolar);
        recordDIISDipolesKernel->setArg(14, 0);
        recordDIISDipolesKernel->execute(cc.getNumThreadBlocks()*64, 64);
        inducedDipoleErrors.download(errors, false);
        syncEvent->enqueue();
    };
    profileCpuSection(profileIterativeDiisRecord, runRecord);

    // Build the DIIS matrix.

    int numPrev = (iteration+1 < MaxPrevDIISDipoles ? iteration+1 : MaxPrevDIISDipoles);
    int blocksPerElement = max(1, min(MaxDiisBuildBlocksPerElement, cc.getNumThreadBlocks()/numPrev));
    int threadBlocks = numPrev*blocksPerElement;
    int blockSize = min(512, buildMatrixKernel->getMaxBlockSize());
    int reduceBlockSize = min(64, reduceMatrixKernel->getMaxBlockSize());
    auto runBuild = [&]() {
        buildMatrixKernel->setArg(1, iteration);
        buildMatrixKernel->setArg(2, blocksPerElement);
        buildMatrixKernel->execute(threadBlocks*blockSize, blockSize);
        reduceMatrixKernel->setArg(1, iteration);
        reduceMatrixKernel->setArg(2, blocksPerElement);
        reduceMatrixKernel->execute(numPrev*reduceBlockSize, reduceBlockSize);
    };
    if (profilePmeActive)
        profileIterativeDiisBuild += timeAndSync(cc, runBuild);
    else
        runBuild();

    // Solve the matrix.

    auto runSolve = [&]() {
        solveMatrixKernel->setArg(0, iteration);
        solveMatrixKernel->execute(32, 32);
    };
    if (profilePmeActive)
        profileIterativeDiisSolve += timeAndSync(cc, runSolve);
    else
        runSolve();

    // Determine whether the iteration has converged.  Wait for the error download only now, so that the matrix build
    // and solve are already queued and the GPU does not idle during the round trip.

    syncEvent->wait();
    double total1 = 0.0, total2 = 0.0;
    auto runConvergence = [&]() {
        for (int j = 0; j < inducedDipoleErrors.getSize(); j++) {
            total1 += errors[j].x;
            total2 += errors[j].y;
        }
    };
    profileCpuSection(profileIterativeDiisConvergence, runConvergence);
    if (48.033324*sqrt(max(total1, total2)/cc.getNumAtoms()) < inducedEpsilon) {
        syncDiisGpuIfProfiling();
        finalizeProfile();
        return true;
    }

    // Compute the dipoles.

    auto runUpdate = [&]() {
        updateInducedFieldKernel->setArg(0, inducedDipole);
        updateInducedFieldKernel->setArg(1, inducedDipolePolar);
        updateInducedFieldKernel->setArg(2, prevDipoles);
        updateInducedFieldKernel->setArg(3, prevDipolesPolar);
        updateInducedFieldKernel->setArg(5, numPrev);
        updateInducedFieldKernel->execute(3*cc.getNumAtoms(), 256);
        if (gkKernel != NULL) {
            updateInducedFieldKernel->setArg(0, gkKernel->getInducedDipoles());
            updateInducedFieldKernel->setArg(1, gkKernel->getInducedDipolesPolar());
            updateInducedFieldKernel->setArg(2, prevDipolesGk);
            updateInducedFieldKernel->setArg(3, prevDipolesGkPolar);
            updateInducedFieldKernel->execute(3*cc.getNumAtoms(), 256);
        }
    };
    if (profilePmeActive)
        profileIterativeDiisUpdate += timeAndSync(cc, runUpdate);
    else
        runUpdate();
    syncDiisGpuIfProfiling();
    finalizeProfile();
    return false;
}

void CommonCalcAmoebaMultipoleForceKernel::computeExtrapolatedDipoles() {
    // Start by storing the direct dipoles as PT0

    initExtrapolatedKernel->execute(extrapolatedDipole.getSize());

    // Recursively apply alpha.Tau to the µ_(n) components to generate µ_(n+1), and store the result

    for (int order = 1; order < maxExtrapolationOrder; ++order) {
        computeInducedField();
        iterateExtrapolatedKernel->setArg(0, order);
        iterateExtrapolatedKernel->execute(extrapolatedDipole.getSize());
    }
    
    // Take a linear combination of the µ_(n) components to form the total dipole

    computeExtrapolatedKernel->execute(extrapolatedDipole.getSize());
    computeInducedField();
}

void CommonCalcAmoebaMultipoleForceKernel::ensureMultipolesValid(ContextImpl& context) {
    if (multipolesAreValid) {
        int numParticles = cc.getNumAtoms();
        if (cc.getUseDoublePrecision()) {
            vector<mm_double4> pos1, pos2;
            cc.getPosq().download(pos1);
            lastPositions.download(pos2);
            for (int i = 0; i < numParticles; i++)
                if (pos1[i].x != pos2[i].x || pos1[i].y != pos2[i].y || pos1[i].z != pos2[i].z) {
                    multipolesAreValid = false;
                    break;
                }
        }
        else {
            vector<mm_float4> pos1, pos2;
            cc.getPosq().download(pos1);
            lastPositions.download(pos2);
            for (int i = 0; i < numParticles; i++)
                if (pos1[i].x != pos2[i].x || pos1[i].y != pos2[i].y || pos1[i].z != pos2[i].z) {
                    multipolesAreValid = false;
                    break;
                }
        }
    }
    if (!multipolesAreValid)
        context.calcForcesAndEnergy(false, false, context.getIntegrator().getIntegrationForceGroups());
}

void CommonCalcAmoebaMultipoleForceKernel::getLabFramePermanentDipoles(ContextImpl& context, vector<Vec3>& dipoles) {
    ContextSelector selector(cc);
    ensureMultipolesValid(context);
    int numParticles = cc.getNumAtoms();
    dipoles.resize(numParticles);
    const vector<int>& order = cc.getAtomIndex();
    if (cc.getUseDoublePrecision()) {
        vector<double> labDipoleVec;
        labDipoles.download(labDipoleVec);
        for (int i = 0; i < numParticles; i++)
            dipoles[order[i]] = Vec3(labDipoleVec[3*i], labDipoleVec[3*i+1], labDipoleVec[3*i+2]);
    }
    else {
        vector<float> labDipoleVec;
        labDipoles.download(labDipoleVec);
        for (int i = 0; i < numParticles; i++)
            dipoles[order[i]] = Vec3(labDipoleVec[3*i], labDipoleVec[3*i+1], labDipoleVec[3*i+2]);
    }
}


void CommonCalcAmoebaMultipoleForceKernel::getInducedDipoles(ContextImpl& context, vector<Vec3>& dipoles) {
    ContextSelector selector(cc);
    ensureMultipolesValid(context);
    int numParticles = cc.getNumAtoms();
    dipoles.resize(numParticles);
    const vector<int>& order = cc.getAtomIndex();
    if (cc.getUseDoublePrecision()) {
        vector<double> d;
        inducedDipole.download(d);
        for (int i = 0; i < numParticles; i++)
            dipoles[order[i]] = Vec3(d[3*i], d[3*i+1], d[3*i+2]);
    }
    else {
        vector<float> d;
        inducedDipole.download(d);
        for (int i = 0; i < numParticles; i++)
            dipoles[order[i]] = Vec3(d[3*i], d[3*i+1], d[3*i+2]);
    }
}


void CommonCalcAmoebaMultipoleForceKernel::getTotalDipoles(ContextImpl& context, vector<Vec3>& dipoles) {
    ContextSelector selector(cc);
    ensureMultipolesValid(context);
    int numParticles = cc.getNumAtoms();
    dipoles.resize(numParticles);
    const vector<int>& order = cc.getAtomIndex();
    if (cc.getUseDoublePrecision()) {
        vector<mm_double4> posqVec;
        vector<double> labDipoleVec;
        vector<double> inducedDipoleVec;
        double totalDipoleVecX;
        double totalDipoleVecY;
        double totalDipoleVecZ;
        inducedDipole.download(inducedDipoleVec);
        labDipoles.download(labDipoleVec);
        cc.getPosq().download(posqVec);
        for (int i = 0; i < numParticles; i++) {
            totalDipoleVecX = labDipoleVec[3*i] + inducedDipoleVec[3*i];
            totalDipoleVecY = labDipoleVec[3*i+1] + inducedDipoleVec[3*i+1];
            totalDipoleVecZ = labDipoleVec[3*i+2] + inducedDipoleVec[3*i+2];
            dipoles[order[i]] = Vec3(totalDipoleVecX, totalDipoleVecY, totalDipoleVecZ);
        }
    }
    else {
        vector<mm_float4> posqVec;
        vector<float> labDipoleVec;
        vector<float> inducedDipoleVec;
        float totalDipoleVecX;
        float totalDipoleVecY;
        float totalDipoleVecZ;
        inducedDipole.download(inducedDipoleVec);
        labDipoles.download(labDipoleVec);
        cc.getPosq().download(posqVec);
        for (int i = 0; i < numParticles; i++) {
            totalDipoleVecX = labDipoleVec[3*i] + inducedDipoleVec[3*i];
            totalDipoleVecY = labDipoleVec[3*i+1] + inducedDipoleVec[3*i+1];
            totalDipoleVecZ = labDipoleVec[3*i+2] + inducedDipoleVec[3*i+2];
            dipoles[order[i]] = Vec3(totalDipoleVecX, totalDipoleVecY, totalDipoleVecZ);
        }
    }
}

void CommonCalcAmoebaMultipoleForceKernel::getElectrostaticPotential(ContextImpl& context, const vector<Vec3>& inputGrid, vector<double>& outputElectrostaticPotential) {
    ContextSelector selector(cc);
    ensureMultipolesValid(context);
    int numPoints = inputGrid.size();
    int elementSize = (cc.getUseDoublePrecision() ? sizeof(double) : sizeof(float));
    ComputeArray points, potential;
    points.initialize(cc, numPoints, 4*elementSize, "points");
    potential.initialize(cc, numPoints, elementSize, "potential");
    
    // Copy the grid points to the GPU.
    
    if (cc.getUseDoublePrecision()) {
        vector<mm_double4> p(numPoints);
        for (int i = 0; i < numPoints; i++)
            p[i] = mm_double4(inputGrid[i][0], inputGrid[i][1], inputGrid[i][2], 0);
        points.upload(p);
    }
    else {
        vector<mm_float4> p(numPoints);
        for (int i = 0; i < numPoints; i++)
            p[i] = mm_float4((float) inputGrid[i][0], (float) inputGrid[i][1], (float) inputGrid[i][2], 0);
        points.upload(p);
    }
    
    // Compute the potential.
    
    computePotentialKernel->setArg(4, points);
    computePotentialKernel->setArg(5, potential);
    computePotentialKernel->setArg(6, numPoints);
    setPeriodicBoxArgs(cc, computePotentialKernel, 7);
    computePotentialKernel->execute(numPoints, 128);
    outputElectrostaticPotential.resize(numPoints);
    if (cc.getUseDoublePrecision())
        potential.download(outputElectrostaticPotential);
    else {
        vector<float> p(numPoints);
        potential.download(p);
        for (int i = 0; i < numPoints; i++)
            outputElectrostaticPotential[i] = p[i];
    }
}

template <class T, class T4, class M4>
void CommonCalcAmoebaMultipoleForceKernel::computeSystemMultipoleMoments(ContextImpl& context, vector<double>& outputMultipoleMoments) {
    // Compute the local coordinates relative to the center of mass.
    int numAtoms = cc.getNumAtoms();
    vector<T4> posq;
    vector<M4> velm;
    cc.getPosq().download(posq);
    cc.getVelm().download(velm);
    double totalMass = 0.0;
    Vec3 centerOfMass(0, 0, 0);
    for (int i = 0; i < numAtoms; i++) {
        double mass = (velm[i].w > 0 ? 1.0/velm[i].w : 0.0);
        totalMass += mass;
        centerOfMass[0] += mass*posq[i].x;
        centerOfMass[1] += mass*posq[i].y;
        centerOfMass[2] += mass*posq[i].z;
    }
    if (totalMass > 0.0) {
        centerOfMass[0] /= totalMass;
        centerOfMass[1] /= totalMass;
        centerOfMass[2] /= totalMass;
    }
    vector<mm_double4> posqLocal(numAtoms);
    for (int i = 0; i < numAtoms; i++) {
        posqLocal[i].x = posq[i].x - centerOfMass[0];
        posqLocal[i].y = posq[i].y - centerOfMass[1];
        posqLocal[i].z = posq[i].z - centerOfMass[2];
        posqLocal[i].w = posq[i].w;
    }

    // Compute the multipole moments.
    
    double totalCharge = 0.0;
    double xdpl = 0.0;
    double ydpl = 0.0;
    double zdpl = 0.0;
    double xxqdp = 0.0;
    double xyqdp = 0.0;
    double xzqdp = 0.0;
    double yxqdp = 0.0;
    double yyqdp = 0.0;
    double yzqdp = 0.0;
    double zxqdp = 0.0;
    double zyqdp = 0.0;
    double zzqdp = 0.0;
    vector<T> labDipoleVec, inducedDipoleVec, quadrupoleVec;
    labDipoles.download(labDipoleVec);
    inducedDipole.download(inducedDipoleVec);
    labQuadrupoles.download(quadrupoleVec);
    for (int i = 0; i < numAtoms; i++) {
        totalCharge += posqLocal[i].w;
        double netDipoleX = (labDipoleVec[3*i] + inducedDipoleVec[3*i]);
        double netDipoleY = (labDipoleVec[3*i+1] + inducedDipoleVec[3*i+1]);
        double netDipoleZ = (labDipoleVec[3*i+2] + inducedDipoleVec[3*i+2]);
        xdpl += posqLocal[i].x*posqLocal[i].w + netDipoleX;
        ydpl += posqLocal[i].y*posqLocal[i].w + netDipoleY;
        zdpl += posqLocal[i].z*posqLocal[i].w + netDipoleZ;
        xxqdp += posqLocal[i].x*posqLocal[i].x*posqLocal[i].w + 2*posqLocal[i].x*netDipoleX;
        xyqdp += posqLocal[i].x*posqLocal[i].y*posqLocal[i].w + posqLocal[i].x*netDipoleY + posqLocal[i].y*netDipoleX;
        xzqdp += posqLocal[i].x*posqLocal[i].z*posqLocal[i].w + posqLocal[i].x*netDipoleZ + posqLocal[i].z*netDipoleX;
        yxqdp += posqLocal[i].y*posqLocal[i].x*posqLocal[i].w + posqLocal[i].y*netDipoleX + posqLocal[i].x*netDipoleY;
        yyqdp += posqLocal[i].y*posqLocal[i].y*posqLocal[i].w + 2*posqLocal[i].y*netDipoleY;
        yzqdp += posqLocal[i].y*posqLocal[i].z*posqLocal[i].w + posqLocal[i].y*netDipoleZ + posqLocal[i].z*netDipoleY;
        zxqdp += posqLocal[i].z*posqLocal[i].x*posqLocal[i].w + posqLocal[i].z*netDipoleX + posqLocal[i].x*netDipoleZ;
        zyqdp += posqLocal[i].z*posqLocal[i].y*posqLocal[i].w + posqLocal[i].z*netDipoleY + posqLocal[i].y*netDipoleZ;
        zzqdp += posqLocal[i].z*posqLocal[i].z*posqLocal[i].w + 2*posqLocal[i].z*netDipoleZ;
    }

    // Convert the quadrupole from traced to traceless form.
 
    double qave = (xxqdp + yyqdp + zzqdp)/3;
    xxqdp = 1.5*(xxqdp-qave);
    xyqdp = 1.5*xyqdp;
    xzqdp = 1.5*xzqdp;
    yxqdp = 1.5*yxqdp;
    yyqdp = 1.5*(yyqdp-qave);
    yzqdp = 1.5*yzqdp;
    zxqdp = 1.5*zxqdp;
    zyqdp = 1.5*zyqdp;
    zzqdp = 1.5*(zzqdp-qave);

    // Add the traceless atomic quadrupoles to the total quadrupole moment.

    for (int i = 0; i < numAtoms; i++) {
        xxqdp = xxqdp + 3*quadrupoleVec[5*i];
        xyqdp = xyqdp + 3*quadrupoleVec[5*i+1];
        xzqdp = xzqdp + 3*quadrupoleVec[5*i+2];
        yxqdp = yxqdp + 3*quadrupoleVec[5*i+1];
        yyqdp = yyqdp + 3*quadrupoleVec[5*i+3];
        yzqdp = yzqdp + 3*quadrupoleVec[5*i+4];
        zxqdp = zxqdp + 3*quadrupoleVec[5*i+2];
        zyqdp = zyqdp + 3*quadrupoleVec[5*i+4];
        zzqdp = zzqdp + -3*(quadrupoleVec[5*i]+quadrupoleVec[5*i+3]);
    }
 
    double debye = 4.80321;
    outputMultipoleMoments.resize(13);
    outputMultipoleMoments[0] = totalCharge;
    outputMultipoleMoments[1] = 10.0*xdpl*debye;
    outputMultipoleMoments[2] = 10.0*ydpl*debye;
    outputMultipoleMoments[3] = 10.0*zdpl*debye;
    outputMultipoleMoments[4] = 100.0*xxqdp*debye;
    outputMultipoleMoments[5] = 100.0*xyqdp*debye;
    outputMultipoleMoments[6] = 100.0*xzqdp*debye;
    outputMultipoleMoments[7] = 100.0*yxqdp*debye;
    outputMultipoleMoments[8] = 100.0*yyqdp*debye;
    outputMultipoleMoments[9] = 100.0*yzqdp*debye;
    outputMultipoleMoments[10] = 100.0*zxqdp*debye;
    outputMultipoleMoments[11] = 100.0*zyqdp*debye;
    outputMultipoleMoments[12] = 100.0*zzqdp*debye;
}


void CommonCalcAmoebaMultipoleForceKernel::getSystemMultipoleMoments(ContextImpl& context, vector<double>& outputMultipoleMoments) {
    ContextSelector selector(cc);
    ensureMultipolesValid(context);
    if (cc.getUseDoublePrecision())
        computeSystemMultipoleMoments<double, mm_double4, mm_double4>(context, outputMultipoleMoments);
    else if (cc.getUseMixedPrecision())
        computeSystemMultipoleMoments<float, mm_float4, mm_double4>(context, outputMultipoleMoments);
    else
        computeSystemMultipoleMoments<float, mm_float4, mm_float4>(context, outputMultipoleMoments);
}

void CommonCalcAmoebaMultipoleForceKernel::copyParametersToContext(ContextImpl& context, const AmoebaMultipoleForce& force) {
    // Make sure the new parameters are acceptable.
    
    ContextSelector selector(cc);
    if (force.getNumMultipoles() != cc.getNumAtoms())
        throw OpenMMException("updateParametersInContext: The number of multipoles has changed");
    
    // Record the per-multipole parameters.
    
    cc.getPosq().download(cc.getPinnedBuffer());
    mm_float4* posqf = (mm_float4*) cc.getPinnedBuffer();
    mm_double4* posqd = (mm_double4*) cc.getPinnedBuffer();
    vector<mm_float2> dampingAndTholeVec;
    vector<float> polarizabilityVec;
    vector<float> localDipolesVec;
    vector<float> localQuadrupolesVec;
    vector<mm_int4> multipoleParticlesVec;
    totalCharge = 0.0;
    for (int i = 0; i < force.getNumMultipoles(); i++) {
        double charge, thole, damping, polarity;
        int axisType, atomX, atomY, atomZ;
        vector<double> dipole, quadrupole;
        force.getMultipoleParameters(i, charge, dipole, quadrupole, axisType, atomZ, atomX, atomY, thole, damping, polarity);
        totalCharge += charge;
        if (cc.getUseDoublePrecision())
            posqd[i].w = charge;
        else
            posqf[i].w = (float) charge;
        dampingAndTholeVec.push_back(mm_float2((float) damping, (float) thole));
        polarizabilityVec.push_back((float) polarity);
        multipoleParticlesVec.push_back(mm_int4(atomX, atomY, atomZ, axisType));
        for (int j = 0; j < 3; j++)
            localDipolesVec.push_back((float) dipole[j]);
        localQuadrupolesVec.push_back((float) quadrupole[0]);
        localQuadrupolesVec.push_back((float) quadrupole[1]);
        localQuadrupolesVec.push_back((float) quadrupole[2]);
        localQuadrupolesVec.push_back((float) quadrupole[4]);
        localQuadrupolesVec.push_back((float) quadrupole[5]);
    }
    if (!hasQuadrupoles) {
        for (auto q : localQuadrupolesVec)
            if (q != 0.0)
                throw OpenMMException("updateParametersInContext: Cannot set a non-zero quadrupole moment, because quadrupoles were excluded from the kernel");
    }
    // The ESP self terms are skipped when there are no permanent dipoles, so refresh the flag for the new values.
    hasDipoles = false;
    for (auto d : localDipolesVec)
        if (d != 0.0f)
            hasDipoles = true;
    for (int i = force.getNumMultipoles(); i < cc.getPaddedNumAtoms(); i++) {
        dampingAndTholeVec.push_back(mm_float2(0, 0));
        polarizabilityVec.push_back(0);
        multipoleParticlesVec.push_back(mm_int4(0, 0, 0, 0));
        for (int j = 0; j < 3; j++)
            localDipolesVec.push_back(0);
        for (int j = 0; j < 5; j++)
            localQuadrupolesVec.push_back(0);
    }
    dampingAndThole.upload(dampingAndTholeVec);
    polarizability.upload(polarizabilityVec);
    multipoleParticles.upload(multipoleParticlesVec);
    localDipoles.upload(localDipolesVec);
    localQuadrupoles.upload(localQuadrupolesVec);
    cc.getPosq().upload(cc.getPinnedBuffer());
    cc.invalidateMolecules();
    multipolesAreValid = false;
}

void CommonCalcAmoebaMultipoleForceKernel::getPMEParameters(double& alpha, int& nx, int& ny, int& nz) const {
    if (!usePME)
        throw OpenMMException("getPMEParametersInContext: This Context is not using PME");
    // ESP has no Gaussian splitting parameter; report 0 as HippoNonbondedForce does.
    alpha = (useESP ? 0.0 : pmeAlpha);
    nx = gridSizeX;
    ny = gridSizeY;
    nz = gridSizeZ;
}

/* -------------------------------------------------------------------------- *
 *                       AmoebaGeneralizedKirkwood                            *
 * -------------------------------------------------------------------------- */

class CommonCalcAmoebaGeneralizedKirkwoodForceKernel::ForceInfo : public ComputeForceInfo {
public:
    ForceInfo(const AmoebaGeneralizedKirkwoodForce& force) : force(force) {
    }
    bool areParticlesIdentical(int particle1, int particle2) {
        double charge1, charge2, radius1, radius2, scale1, scale2, descreen1, descreen2, neck1, neck2;
        force.getParticleParameters(particle1, charge1, radius1, scale1, descreen1, neck1);
        force.getParticleParameters(particle2, charge2, radius2, scale2, descreen2, neck2);
        return (charge1 == charge2 && radius1 == radius2 && scale1 == scale2 && descreen1 == descreen2 && neck1 == neck2);
    }
private:
    const AmoebaGeneralizedKirkwoodForce& force;
};

CommonCalcAmoebaGeneralizedKirkwoodForceKernel::CommonCalcAmoebaGeneralizedKirkwoodForceKernel(const std::string& name, const Platform& platform, ComputeContext& cc, const System& system) :
           CalcAmoebaGeneralizedKirkwoodForceKernel(name, platform), cc(cc), system(system), hasInitializedKernels(false) {
}

void CommonCalcAmoebaGeneralizedKirkwoodForceKernel::initialize(const System& system, const AmoebaGeneralizedKirkwoodForce& force) {
    ContextSelector selector(cc);
    if (cc.getNumContexts() > 1)
        throw OpenMMException("AmoebaGeneralizedKirkwoodForce does not support using multiple devices");
    const AmoebaMultipoleForce* multipoles = NULL;
    for (int i = 0; i < system.getNumForces() && multipoles == NULL; i++)
        multipoles = dynamic_cast<const AmoebaMultipoleForce*>(&system.getForce(i));
    if (multipoles == NULL)
        throw OpenMMException("AmoebaGeneralizedKirkwoodForce requires the System to also contain an AmoebaMultipoleForce");
    NonbondedUtilities& nb = cc.getNonbondedUtilities();
    int paddedNumAtoms = cc.getPaddedNumAtoms();
    int elementSize = (cc.getUseDoublePrecision() ? sizeof(double) : sizeof(float));
    params.initialize<mm_float4>(cc, paddedNumAtoms,"amoebaGkParams");
    vector<float> neckRadiiVector = AmoebaGeneralizedKirkwoodForceImpl::getNeckRadii();
    unsigned long numNeckRadii = neckRadiiVector.size();
    unsigned long numNeckRadii2 = numNeckRadii * numNeckRadii;
    neckRadii.initialize<float>(cc, numNeckRadii, "neckRadii");
    neckRadii.upload(neckRadiiVector);
    neckA.initialize<float>(cc, numNeckRadii2, "neckA");
    neckA.upload(AmoebaGeneralizedKirkwoodForceImpl::getAij());
    neckB.initialize<float>(cc, numNeckRadii2, "neckB");
    neckB.upload(AmoebaGeneralizedKirkwoodForceImpl::getBij());
    bornRadii.initialize(cc, paddedNumAtoms, elementSize, "bornRadii");
    field.initialize(cc, 3*paddedNumAtoms, sizeof(long long), "gkField");
    bornSum.initialize<long long>(cc, paddedNumAtoms, "bornSum");
    bornForce.initialize<long long>(cc, paddedNumAtoms, "bornForce");
    inducedDipoleS.initialize(cc, 3*paddedNumAtoms, elementSize, "inducedDipoleS");
    inducedDipolePolarS.initialize(cc, 3*paddedNumAtoms, elementSize, "inducedDipolePolarS");
    polarizationType = multipoles->getPolarizationType();
    if (polarizationType != AmoebaMultipoleForce::Direct) {
        inducedField.initialize(cc, 3*paddedNumAtoms, sizeof(long long), "gkInducedField");
        inducedFieldPolar.initialize(cc, 3*paddedNumAtoms, sizeof(long long), "gkInducedFieldPolar");
    }
    cc.addAutoclearBuffer(field);
    cc.addAutoclearBuffer(bornSum);
    cc.addAutoclearBuffer(bornForce);
    vector<mm_float4> paramsVector(paddedNumAtoms);
    for (int i = 0; i < force.getNumParticles(); i++) {
        double charge, radius, scalingFactor, descreenRadius, neckFactor;
        force.getParticleParameters(i, charge, radius, scalingFactor, descreenRadius, neckFactor);
        paramsVector[i] = mm_float4((float) radius,(float) scalingFactor, (float) descreenRadius, (float) neckFactor);
        // Make sure the charge matches the one specified by the AmoebaMultipoleForce.
        double charge2, thole, damping, polarity;
        int axisType, atomX, atomY, atomZ;
        vector<double> dipole, quadrupole;
        multipoles->getMultipoleParameters(i, charge2, dipole, quadrupole, axisType, atomZ, atomX, atomY, thole, damping, polarity);
        if (charge != charge2)
            throw OpenMMException("AmoebaGeneralizedKirkwoodForce and AmoebaMultipoleForce must specify the same charge for every atom");
    }
    params.upload(paramsVector);
    
    // Select the number of threads for each kernel.
    
    double computeBornSumThreadMemory = 4*elementSize+3*sizeof(float);
    double gkForceThreadMemory = 24*elementSize;
    double chainRuleThreadMemory = 10*elementSize;
    double ediffThreadMemory = 28*elementSize+2*sizeof(float)+3*sizeof(int)/(double) cc.TileSize;
    int maxThreads = max(32, cc.getNonbondedUtilities().getForceThreadBlockSize());
    computeBornSumThreads = min(maxThreads, cc.computeThreadBlockSize(computeBornSumThreadMemory));
    gkForceThreads = min(maxThreads, cc.computeThreadBlockSize(gkForceThreadMemory));
    chainRuleThreads = min(maxThreads, cc.computeThreadBlockSize(chainRuleThreadMemory));
    ediffThreads = min(maxThreads, cc.computeThreadBlockSize(ediffThreadMemory));
    
    // Set preprocessor macros we will use when we create the kernels.
    
    defines["NUM_ATOMS"] = cc.intToString(cc.getNumAtoms());
    defines["PADDED_NUM_ATOMS"] = cc.intToString(paddedNumAtoms);
    defines["BORN_SUM_THREAD_BLOCK_SIZE"] = cc.intToString(computeBornSumThreads);
    defines["GK_FORCE_THREAD_BLOCK_SIZE"] = cc.intToString(gkForceThreads);
    defines["CHAIN_RULE_THREAD_BLOCK_SIZE"] = cc.intToString(chainRuleThreads);
    defines["EDIFF_THREAD_BLOCK_SIZE"] = cc.intToString(ediffThreads);
    defines["NUM_BLOCKS"] = cc.intToString(cc.getNumAtomBlocks());
    defines["GK_C"] = cc.doubleToString(2.455);
    double solventDielectric = force.getSolventDielectric();
    defines["GK_FC"] = cc.doubleToString(1*(1-solventDielectric)/(0+1*solventDielectric));
    defines["GK_FD"] = cc.doubleToString(2*(1-solventDielectric)/(1+2*solventDielectric));
    defines["GK_FQ"] = cc.doubleToString(3*(1-solventDielectric)/(2+3*solventDielectric));
    defines["EPSILON_FACTOR"] = cc.doubleToString(ONE_4PI_EPS0);
    defines["M_PI"] = cc.doubleToString(M_PI);
    defines["ENERGY_SCALE_FACTOR"] = cc.doubleToString(ONE_4PI_EPS0/force.getSoluteDielectric());
    if (polarizationType == AmoebaMultipoleForce::Direct)
        defines["DIRECT_POLARIZATION"] = "";
    else if (polarizationType == AmoebaMultipoleForce::Mutual)
        defines["MUTUAL_POLARIZATION"] = "";
    else if (polarizationType == AmoebaMultipoleForce::Extrapolated)
        defines["EXTRAPOLATED_POLARIZATION"] = "";
    defines["DESCREEN_OFFSET"] = cc.doubleToString(force.getDescreenOffset());
    tanhRescaling = force.getTanhRescaling();
    // Max Born radius is 3 nm (30 A).
    defines["BIG_RADIUS"] = cc.doubleToString(3.0);
    if (tanhRescaling) {
        defines["TANH_RESCALING"] = "true";
        double beta0, beta1, beta2;
        force.getTanhParameters(beta0, beta1, beta2);
        defines["BETA0"] = cc.doubleToString(beta0);
        defines["BETA1"] = cc.doubleToString(beta1);
        defines["BETA2"] = cc.doubleToString(beta2);
    }
    else {
        defines["TANH_RESCALING"] = "false";
        defines["BETA0"] = cc.doubleToString(0.0);
        defines["BETA1"] = cc.doubleToString(0.0);
        defines["BETA2"] = cc.doubleToString(0.0);
    }
    includeSurfaceArea = force.getIncludeCavityTerm();
    if (includeSurfaceArea) {
        defines["SURFACE_AREA_FACTOR"] = cc.doubleToString(force.getSurfaceAreaFactor());
        defines["PROBE_RADIUS"] = cc.doubleToString(force.getProbeRadius());
        defines["DIELECTRIC_OFFSET"] = cc.doubleToString(force.getDielectricOffset());
    }
    cc.addForce(new ForceInfo(force));
}

double CommonCalcAmoebaGeneralizedKirkwoodForceKernel::execute(ContextImpl& context, bool includeForces, bool includeEnergy) {
    // Since GK is so tightly entwined with the electrostatics, this method does nothing, and the force calculation
    // is driven by AmoebaMultipoleForce.
    return 0.0;
}

void CommonCalcAmoebaGeneralizedKirkwoodForceKernel::computeBornRadii(ComputeArray& torque, ComputeArray& labDipoles, ComputeArray& labQuadrupoles,
            ComputeArray& inducedDipole, ComputeArray& inducedDipolePolar, ComputeArray& dampingAndThole, ComputeArray& covalentFlags, ComputeArray& polarizationGroupFlags) {
    NonbondedUtilities& nb = cc.getNonbondedUtilities();
    if (!hasInitializedKernels) {
        hasInitializedKernels = true;
        
        // Create the kernels.
        
        int numExclusionTiles = nb.getExclusionTiles().getSize();
        defines["NUM_TILES_WITH_EXCLUSIONS"] = cc.intToString(numExclusionTiles);
        int numContexts = cc.getNumContexts();
        int startExclusionIndex = cc.getContextIndex()*numExclusionTiles/numContexts;
        int endExclusionIndex = (cc.getContextIndex()+1)*numExclusionTiles/numContexts;
        defines["FIRST_EXCLUSION_TILE"] = cc.intToString(startExclusionIndex);
        defines["LAST_EXCLUSION_TILE"] = cc.intToString(endExclusionIndex);
        stringstream forceSource;
        forceSource << CommonAmoebaKernelSources::amoebaGk;
        forceSource << "#define F1\n";
        forceSource << CommonAmoebaKernelSources::gkPairForce1;
        forceSource << CommonAmoebaKernelSources::gkPairForce2;
        forceSource << CommonAmoebaKernelSources::gkEDiffPairForce;
        forceSource << "#undef F1\n";
        forceSource << "#define F2\n";
        forceSource << CommonAmoebaKernelSources::gkPairForce1;
        forceSource << CommonAmoebaKernelSources::gkPairForce2;
        forceSource << "#undef F2\n";
        forceSource << "#define T1\n";
        forceSource << CommonAmoebaKernelSources::gkPairForce1;
        forceSource << CommonAmoebaKernelSources::gkPairForce2;
        forceSource << CommonAmoebaKernelSources::gkEDiffPairForce;
        forceSource << "#undef T1\n";
        forceSource << "#define T2\n";
        forceSource << CommonAmoebaKernelSources::gkPairForce1;
        forceSource << CommonAmoebaKernelSources::gkPairForce2;
        forceSource << "#undef T2\n";
        forceSource << "#define T3\n";
        forceSource << CommonAmoebaKernelSources::gkEDiffPairForce;
        forceSource << "#undef T3\n";
        forceSource << "#define B1\n";
        forceSource << "#define B2\n";
        forceSource << CommonAmoebaKernelSources::gkPairForce1;
        forceSource << CommonAmoebaKernelSources::gkPairForce2;
        ComputeProgram program = cc.compileProgram(forceSource.str(), defines);
        computeBornSumKernel = program->createKernel("computeBornSum");
        computeBornSumKernel->addArg(bornSum);
        computeBornSumKernel->addArg(cc.getPosq());
        computeBornSumKernel->addArg(params);
        computeBornSumKernel->addArg();
        computeBornSumKernel->addArg(neckRadii);
        computeBornSumKernel->addArg(neckA);
        computeBornSumKernel->addArg(neckB);
        reduceBornSumKernel = program->createKernel("reduceBornSum");
        reduceBornSumKernel->addArg(bornSum);
        reduceBornSumKernel->addArg(params);
        reduceBornSumKernel->addArg(bornRadii);
        gkForceKernel = program->createKernel("computeGKForces");
        gkForceKernel->addArg(cc.getLongForceBuffer());
        gkForceKernel->addArg(torque);
        gkForceKernel->addArg(cc.getEnergyBuffer());
        gkForceKernel->addArg(cc.getPosq());
        gkForceKernel->addArg();
        gkForceKernel->addArg();
        gkForceKernel->addArg(labDipoles);
        gkForceKernel->addArg(labQuadrupoles);
        gkForceKernel->addArg(inducedDipoleS);
        gkForceKernel->addArg(inducedDipolePolarS);
        gkForceKernel->addArg(bornRadii);
        gkForceKernel->addArg(bornForce);
        chainRuleKernel = program->createKernel("computeChainRuleForce");
        chainRuleKernel->addArg(cc.getLongForceBuffer());
        chainRuleKernel->addArg(cc.getPosq());
        chainRuleKernel->addArg();
        chainRuleKernel->addArg();
        chainRuleKernel->addArg(params);
        chainRuleKernel->addArg(neckRadii);
        chainRuleKernel->addArg(neckA);
        chainRuleKernel->addArg(neckB);
        chainRuleKernel->addArg(bornSum);
        chainRuleKernel->addArg(bornRadii);
        chainRuleKernel->addArg(bornForce);
        ediffKernel = program->createKernel("computeEDiffForce");
        ediffKernel->addArg(cc.getLongForceBuffer());
        ediffKernel->addArg(torque);
        ediffKernel->addArg(cc.getEnergyBuffer());
        ediffKernel->addArg(cc.getPosq());
        ediffKernel->addArg(covalentFlags);
        ediffKernel->addArg(polarizationGroupFlags);
        ediffKernel->addArg(nb.getExclusionTiles());
        ediffKernel->addArg();
        ediffKernel->addArg();
        ediffKernel->addArg(labDipoles);
        ediffKernel->addArg(labQuadrupoles);
        ediffKernel->addArg(inducedDipole);
        ediffKernel->addArg(inducedDipolePolar);
        ediffKernel->addArg(inducedDipoleS);
        ediffKernel->addArg(inducedDipolePolarS);
        ediffKernel->addArg(dampingAndThole);
        if (includeSurfaceArea) {
            surfaceAreaKernel = program->createKernel("computeSurfaceAreaForce");
            surfaceAreaKernel->addArg(bornForce);
            surfaceAreaKernel->addArg(cc.getEnergyBuffer());
            surfaceAreaKernel->addArg(params);
            surfaceAreaKernel->addArg(bornRadii);
        }
    }
    computeBornSumKernel->setArg(3, nb.getNumTiles());
    int numForceThreadBlocks = nb.getNumForceThreadBlocks();
    computeBornSumKernel->execute(numForceThreadBlocks*computeBornSumThreads, computeBornSumThreads);
    reduceBornSumKernel->execute(cc.getNumAtoms());
}

void CommonCalcAmoebaGeneralizedKirkwoodForceKernel::finishComputation() {
    NonbondedUtilities& nb = cc.getNonbondedUtilities();
    int startTileIndex = nb.getStartTileIndex();
    int numTileIndices = nb.getNumTiles();
    int numForceThreadBlocks = nb.getNumForceThreadBlocks();
    
    // Compute the GK force.
    
    gkForceKernel->setArg(4, startTileIndex);
    gkForceKernel->setArg(5, numTileIndices);
    gkForceKernel->execute(numForceThreadBlocks*gkForceThreads, gkForceThreads);

    // Compute the surface area force.
    
    if (includeSurfaceArea)
        surfaceAreaKernel->execute(cc.getNumAtoms());
    
    // Apply the remaining terms.
    
    chainRuleKernel->setArg(2, startTileIndex);
    chainRuleKernel->setArg(3, numTileIndices);
    chainRuleKernel->execute(numForceThreadBlocks*chainRuleThreads, chainRuleThreads);    
    ediffKernel->setArg(7, startTileIndex);
    ediffKernel->setArg(8, numTileIndices);
    ediffKernel->execute(numForceThreadBlocks*ediffThreads, ediffThreads);
}

void CommonCalcAmoebaGeneralizedKirkwoodForceKernel::copyParametersToContext(ContextImpl& context, const AmoebaGeneralizedKirkwoodForce& force) {
    // Make sure the new parameters are acceptable.
    
    ContextSelector selector(cc);
    if (force.getNumParticles() != cc.getNumAtoms())
        throw OpenMMException("updateParametersInContext: The number of particles has changed");
    
    // Record the per-particle parameters.
    vector<mm_float4> paramsVector(cc.getPaddedNumAtoms());
    for (int i = 0; i < force.getNumParticles(); i++) {
        double charge, radius, scalingFactor, descreenRadius, neckFactor;
        force.getParticleParameters(i, charge, radius, scalingFactor, descreenRadius, neckFactor);
        paramsVector[i] = mm_float4((float) radius, (float) scalingFactor, (float) descreenRadius, (float) neckFactor);
    }
    params.upload(paramsVector);
    cc.invalidateMolecules();
}

/* -------------------------------------------------------------------------- *
 *                           AmoebaVdw                                        *
 * -------------------------------------------------------------------------- */

class CommonCalcAmoebaVdwForceKernel::ForceInfo : public ComputeForceInfo {
public:
    ForceInfo(const AmoebaVdwForce& force) : force(force) {
    }
    bool areParticlesIdentical(int particle1, int particle2) {
        int iv1, iv2, type1, type2;
        double sigma1, sigma2, epsilon1, epsilon2, reduction1, reduction2, scaleFactor1, scaleFactor2;
        bool isAlchemical1, isAlchemical2;
        force.getParticleParameters(particle1, iv1, sigma1, epsilon1, reduction1, isAlchemical1, type1, scaleFactor1);
        force.getParticleParameters(particle2, iv2, sigma2, epsilon2, reduction2, isAlchemical2, type2, scaleFactor2);
        return (sigma1 == sigma2 && epsilon1 == epsilon2 && reduction1 == reduction2 && isAlchemical1 == isAlchemical2 && type1 == type2 && scaleFactor1 == scaleFactor2);
    }
private:
    const AmoebaVdwForce& force;
};

CommonCalcAmoebaVdwForceKernel::CommonCalcAmoebaVdwForceKernel(const std::string& name, const Platform& platform, ComputeContext& cc, const System& system) :
        CalcAmoebaVdwForceKernel(name, platform), cc(cc), system(system), hasInitializedNonbonded(false), nonbonded(NULL) {
}

CommonCalcAmoebaVdwForceKernel::~CommonCalcAmoebaVdwForceKernel() {
    ContextSelector selector(cc);
    if (nonbonded != NULL)
        delete nonbonded;
}

void CommonCalcAmoebaVdwForceKernel::initialize(const System& system, const AmoebaVdwForce& force) {
    ContextSelector selector(cc);
    int paddedNumAtoms = cc.getPaddedNumAtoms();
    bondReductionAtoms.initialize<int>(cc, paddedNumAtoms, "bondReductionAtoms");
    bondReductionFactors.initialize<float>(cc, paddedNumAtoms, "bondReductionFactors");
    scaleFactors.initialize<float>(cc, paddedNumAtoms, "scaleFactors");
    tempPosq.initialize(cc, paddedNumAtoms, cc.getUseDoublePrecision() ? sizeof(mm_double4) : sizeof(mm_float4), "tempPosq");
    tempForces.initialize<long long>(cc, 3*paddedNumAtoms, "tempForces");
    
    // Record atom parameters.
    vector<int> atomTypeVec;
    vector<vector<double> > sigmaMatrix, epsilonMatrix;
    AmoebaVdwForceImpl::createParameterMatrix(force, atomTypeVec, sigmaMatrix, epsilonMatrix);
    atomTypeVec.resize(paddedNumAtoms, 0);
    int numTypes = sigmaMatrix.size();
    atomType.initialize<int>(cc, paddedNumAtoms, "atomType");
    sigmaEpsilon.initialize<mm_float2>(cc, numTypes*numTypes, "sigmaEpsilon");
    vector<mm_float2> sigmaEpsilonVec(sigmaEpsilon.getSize());
    for (int i = 0; i < numTypes; i++)
        for (int j = 0; j < numTypes; j++)
            sigmaEpsilonVec[i*numTypes+j] = mm_float2((float) sigmaMatrix[i][j], (float) epsilonMatrix[i][j]);
    atomType.upload(atomTypeVec);
    sigmaEpsilon.upload(sigmaEpsilonVec);
    
    vector<float> isAlchemicalVec(paddedNumAtoms, 0);
    vector<int> bondReductionAtomsVec(paddedNumAtoms, 0);
    vector<float> bondReductionFactorsVec(paddedNumAtoms, 0);
    vector<float> scaleFactorsVec(paddedNumAtoms, 0);
    vector<vector<int> > exclusions(cc.getNumAtoms());

    // Handle Alchemical parameters.
    hasAlchemical = force.getAlchemicalMethod() != AmoebaVdwForce::None;
    if (hasAlchemical) {
       isAlchemical.initialize<float>(cc, paddedNumAtoms, "isAlchemical");
       vdwLambda.initialize<float>(cc, 1, "vdwLambda");
    }

    for (int i = 0; i < force.getNumParticles(); i++) {
        int ivIndex, type;
        double sigma, epsilon, reductionFactor, scaleFactor;
        bool alchemical;
        force.getParticleParameters(i, ivIndex, sigma, epsilon, reductionFactor, alchemical, type, scaleFactor);
        isAlchemicalVec[i] = (alchemical) ? 1.0f : 0.0f;
        bondReductionAtomsVec[i] = ivIndex;
        bondReductionFactorsVec[i] = (float) reductionFactor;
        scaleFactorsVec[i] = (float) scaleFactor;
        force.getParticleExclusions(i, exclusions[i]);
        exclusions[i].push_back(i);
    }
    bondReductionAtoms.upload(bondReductionAtomsVec);
    bondReductionFactors.upload(bondReductionFactorsVec);
    scaleFactors.upload(scaleFactorsVec);
    if (force.getUseDispersionCorrection())
        dispersionCoefficient = AmoebaVdwForceImpl::calcDispersionCorrection(system, force);
    else
        dispersionCoefficient = 0.0;               

    // This force is applied based on modified atom positions, where hydrogens have been moved slightly
    // closer to their parent atoms.  We therefore create a separate NonbondedUtilities just for
    // this force, so it will have its own neighbor list and interaction kernel.
    
    nonbonded = cc.createNonbondedUtilities();
    nonbonded->addParameter(ComputeParameterInfo(atomType, "atomType", "int", 1));
    nonbonded->addArgument(ComputeParameterInfo(sigmaEpsilon, "sigmaEpsilon", "float", 2));
    if (hasAlchemical) {
       isAlchemical.upload(isAlchemicalVec);
       currentVdwLambda = 1.0f;
       vdwLambda.upload(&currentVdwLambda);
       nonbonded->addParameter(ComputeParameterInfo(isAlchemical, "isAlchemical", "float", 1));
       nonbonded->addArgument(ComputeParameterInfo(vdwLambda, "vdwLambda", "float", 1));
    }
    nonbonded->addParameter(ComputeParameterInfo(scaleFactors, "scaleFactor", "float", 1));
    // Create the interaction kernel.
    
    map<string, string> replacements;
    replacements["VDW_ALCHEMICAL_METHOD"] = cc.intToString(force.getAlchemicalMethod()); 
    replacements["VDW_SOFTCORE_POWER"] = cc.intToString(force.getSoftcorePower());
    replacements["VDW_SOFTCORE_ALPHA"] = cc.doubleToString(force.getSoftcoreAlpha()); 
    replacements["POTENTIAL_FUNCTION"] = cc.intToString(force.getPotentialFunction());
    replacements["NUM_TYPES"] = cc.intToString(numTypes);

    double cutoff = force.getCutoffDistance();
    double taperCutoff = cutoff*0.9;
    replacements["CUTOFF_DISTANCE"] = cc.doubleToString(force.getCutoffDistance());
    replacements["TAPER_CUTOFF"] = cc.doubleToString(taperCutoff);
    replacements["TAPER_C3"] = cc.doubleToString(10/pow(taperCutoff-cutoff, 3.0));
    replacements["TAPER_C4"] = cc.doubleToString(15/pow(taperCutoff-cutoff, 4.0));
    replacements["TAPER_C5"] = cc.doubleToString(6/pow(taperCutoff-cutoff, 5.0));
    const char* profilePath = std::getenv("OPENMM_AMOEBA_BUFFERED147_ESP_PROFILE");
    replacements["USE_BUFFERED147_ESP"] = profilePath != nullptr ? "1" : "0";
    if (profilePath != nullptr) {
        if (getPlatform().getName() != "CUDA" || !cc.getUseMixedPrecision() || cc.getNumContexts() != 1 ||
                force.getNonbondedMethod() != AmoebaVdwForce::CutoffPeriodic ||
                force.getPotentialFunction() != AmoebaVdwForce::Buffered147 || hasAlchemical)
            throw OpenMMException("buffered 14-7 ESP requires single-device CUDA mixed, periodicity and a nonalchemical buffered potential");
        const auto profile = Buffered147EspProfile::load(profilePath);
        if (profile.atoms != cc.getNumAtoms() || std::abs(profile.cutoff-cutoff) > 1e-12)
            throw OpenMMException("buffered 14-7 ESP profile differs from particle count or split radius");
        const int atoms = cc.getNumAtoms();
        set<int> types(atomTypeVec.begin(), atomTypeVec.begin()+atoms);
        if (types.size() != 2)
            throw OpenMMException("buffered 14-7 ESP currently requires two active vdW types");
        int type0 = *types.begin(), type1 = *types.rbegin();
        const array<pair<int, int>, 3> typePairs{{{type0, type0}, {type0, type1}, {type1, type1}}};
        for (int i = 0; i < 3; i++) {
            const auto& pair = profile.pairs[i];
            const int a = typePairs[i].first, b = typePairs[i].second;
            if (std::abs(sigmaMatrix[a][b]-pair[0]) > 1e-12 || std::abs(epsilonMatrix[a][b]-pair[1]) > 1e-12)
                throw OpenMMException("buffered 14-7 ESP profile does not match mixed vdW pair parameters");
            for (int j = 0; j <= profile.scalarSmoothness(); j++)
                replacements["BUFFERED147_ESP_C"+std::to_string(i)+std::to_string(j)] = cc.doubleToString(pair[j+2], true);
        }
        const auto origin = [&profile](const array<double, 8>& p) {
            const double c3Origin = p[2]-p[3]+p[4]-p[5];
            return profile.version == 1 ? c3Origin : c3Origin+p[6]-p[7];
        };
        array<int, 2> speciesCounts{{0, 0}};
        vector<mm_int2> exempt;
        for (int i = 0; i < atoms; i++) {
            if (scaleFactorsVec[i] != 1 || isAlchemicalVec[i] != 0)
                throw OpenMMException("buffered 14-7 ESP requires unit vdW scales");
            const int species = (atomTypeVec[i] == type0 ? 0 : 1);
            speciesCounts[species]++;
            buffered147EspSelf += 0.5*origin(profile.pairs[2*species]);
            set<int> pairList(exclusions[i].begin(), exclusions[i].end());
            for (int j : pairList) {
                if (j < 0 || j >= atoms || std::find(exclusions[j].begin(), exclusions[j].end(), i) == exclusions[j].end())
                    throw OpenMMException("invalid or asymmetric buffered 14-7 exclusions");
                if (j > i)
                    exempt.emplace_back(i, j);
            }
        }
        replacements["BUFFERED147_ESP_SCALAR_SMOOTHNESS"] = cc.intToString(profile.scalarSmoothness());
        replacements["BUFFERED147_ESP_TYPE0"] = cc.intToString(type0);
        replacements["BUFFERED147_ESP_CUTOFF"] = cc.doubleToString(cutoff, true);
        buffered147EspBox = profile.box;
        dispersionCoefficient = 0.0;
        buffered147Esp.reset(new Buffered147EspReciprocal(cc, atomType, type0, type1, profile, speciesCounts, exempt));
        std::ostringstream proof;
        proof << std::setprecision(17)
              << "{\"model\":\"buffered147\",\"window\":\"" << profile.windowName()
              << "\",\"P\":5,\"scalar_smoothness\":" << profile.scalarSmoothness();
        if (profile.version == 2)
            proof << ",\"profile_version\":" << profile.version;
        proof << ",\"grid\":[" << profile.grid << "," << profile.grid << "," << profile.grid << "]"
              << ",\"cutoff_nm\":" << cutoff << ",\"box_nm\":" << profile.box
              << ",\"excluded_pairs\":" << exempt.size() << ",\"tail\":\"explicit_periodic\""
              << ",\"profile_fingerprint\":\"" << profile.fingerprint << "\"}";
        std::cerr << "AMOEBA_BUFFERED147_ESP_CONFIG " << proof.str() << std::endl;
    }
    bool useCutoff = (force.getNonbondedMethod() != AmoebaVdwForce::NoCutoff);
    nonbonded->addInteraction(useCutoff, useCutoff, true, force.getCutoffDistance(), exclusions,
        cc.replaceStrings(CommonAmoebaKernelSources::amoebaVdwForce2, replacements), 0);
    
    // Create the other kernels.
    
    map<string, string> defines;
    defines["PADDED_NUM_ATOMS"] = cc.intToString(paddedNumAtoms);
    ComputeProgram program = cc.compileProgram(CommonAmoebaKernelSources::amoebaVdwForce1, defines);
    prepareKernel = program->createKernel("prepareToComputeForce");
    prepareKernel->addArg(cc.getLongForceBuffer());
    prepareKernel->addArg(cc.getPosq());
    prepareKernel->addArg(tempPosq);
    prepareKernel->addArg(bondReductionAtoms);
    prepareKernel->addArg(bondReductionFactors);
    spreadKernel = program->createKernel("spreadForces");
    spreadKernel->addArg(cc.getLongForceBuffer());
    spreadKernel->addArg(tempForces);
    spreadKernel->addArg(bondReductionAtoms);
    spreadKernel->addArg(bondReductionFactors);
    cc.addForce(new ForceInfo(force));
}

double CommonCalcAmoebaVdwForceKernel::execute(ContextImpl& context, bool includeForces, bool includeEnergy) {
    ContextSelector selector(cc);
    if (!hasInitializedNonbonded) {
        hasInitializedNonbonded = true;
        nonbonded->initialize(system);
    }

    if (hasAlchemical) {
       float contextLambda = context.getParameter(AmoebaVdwForce::Lambda());
       if (contextLambda != currentVdwLambda) {
          vdwLambda.upload(&contextLambda);
          currentVdwLambda = contextLambda;
       }
    }

    Vec3 a, b, c;
    cc.getPeriodicBoxVectors(a, b, c);
    if (buffered147Esp) {
        const double edge = buffered147EspBox;
        const double cellTolerance = 1e-10;
        if (std::abs(a[0]-edge) > cellTolerance || std::abs(b[1]-edge) > cellTolerance ||
                std::abs(c[2]-edge) > cellTolerance || std::abs(a[1]) > cellTolerance ||
                std::abs(a[2]) > cellTolerance || std::abs(b[0]) > cellTolerance ||
                std::abs(b[2]) > cellTolerance || std::abs(c[0]) > cellTolerance ||
                std::abs(c[1]) > cellTolerance)
            throw OpenMMException("buffered 14-7 ESP requires its fixed cubic profile box");
    }
    cc.getPosq().copyTo(tempPosq);
    cc.getLongForceBuffer().copyTo(tempForces);
    prepareKernel->execute(cc.getPaddedNumAtoms());
    nonbonded->prepareInteractions(1);
    nonbonded->computeInteractions(1, includeForces, includeEnergy);
    if (buffered147Esp)
        buffered147Esp->execute(includeForces, includeEnergy);
    spreadKernel->execute(cc.getPaddedNumAtoms());
    tempPosq.copyTo(cc.getPosq());
    tempForces.copyTo(cc.getLongForceBuffer());
    if (buffered147Esp)
        return includeEnergy ? buffered147Esp->getZeroModeEnergy()-buffered147EspSelf : 0.0;
    return dispersionCoefficient/(a[0]*b[1]*c[2]);
}

void CommonCalcAmoebaVdwForceKernel::copyParametersToContext(ContextImpl& context, const AmoebaVdwForce& force) {
    if (buffered147Esp)
        throw OpenMMException("buffered 14-7 ESP parameter changes require a freshly generated profile and Context");
    // Make sure the new parameters are acceptable.
    
    ContextSelector selector(cc);
    if (force.getNumParticles() != cc.getNumAtoms())
        throw OpenMMException("updateParametersInContext: The number of particles has changed");
    
    vector<int> atomTypeVec;
    vector<vector<double> > sigmaMatrix, epsilonMatrix;
    AmoebaVdwForceImpl::createParameterMatrix(force, atomTypeVec, sigmaMatrix, epsilonMatrix);
    atomTypeVec.resize(cc.getPaddedNumAtoms(), 0);
    int numTypes = sigmaMatrix.size();
    if (sigmaEpsilon.getSize() != numTypes*numTypes)
        throw OpenMMException("updateParametersInContext: The number of particle types has changed");
    vector<mm_float2> sigmaEpsilonVec(sigmaEpsilon.getSize());
    for (int i = 0; i < numTypes; i++)
        for (int j = 0; j < numTypes; j++)
            sigmaEpsilonVec[i*numTypes+j] = mm_float2((float) sigmaMatrix[i][j], (float) epsilonMatrix[i][j]);
    atomType.upload(atomTypeVec);
    sigmaEpsilon.upload(sigmaEpsilonVec);

    // Record the per-particle parameters.
    vector<float> isAlchemicalVec(cc.getPaddedNumAtoms(), 0);
    vector<int> bondReductionAtomsVec(cc.getPaddedNumAtoms(), 0);
    vector<float> bondReductionFactorsVec(cc.getPaddedNumAtoms(), 0);
    vector<float> scaleFactorsVec(cc.getPaddedNumAtoms(), 0);
    for (int i = 0; i < force.getNumParticles(); i++) {
        int ivIndex, type;
        double sigma, epsilon, reductionFactor, scaleFactor;
        bool alchemical;
        force.getParticleParameters(i, ivIndex, sigma, epsilon, reductionFactor, alchemical, type, scaleFactor);
        isAlchemicalVec[i] = (alchemical) ? 1.0f : 0.0f;
        bondReductionAtomsVec[i] = ivIndex;
        bondReductionFactorsVec[i] = (float) reductionFactor;
        scaleFactorsVec[i] = (float) scaleFactor;
    }
    if (hasAlchemical) isAlchemical.upload(isAlchemicalVec);
    bondReductionAtoms.upload(bondReductionAtomsVec);
    bondReductionFactors.upload(bondReductionFactorsVec);
    scaleFactors.upload(scaleFactorsVec);
    if (force.getUseDispersionCorrection())
        dispersionCoefficient = AmoebaVdwForceImpl::calcDispersionCorrection(system, force);
    else
        dispersionCoefficient = 0.0;               
    cc.invalidateMolecules();
}

/* -------------------------------------------------------------------------- *
 *                           AmoebaWcaDispersion                              *
 * -------------------------------------------------------------------------- */

class CommonCalcAmoebaWcaDispersionForceKernel::ForceInfo : public ComputeForceInfo {
public:
    ForceInfo(const AmoebaWcaDispersionForce& force) : force(force) {
    }
    bool areParticlesIdentical(int particle1, int particle2) {
        double radius1, radius2, epsilon1, epsilon2;
        force.getParticleParameters(particle1, radius1, epsilon1);
        force.getParticleParameters(particle2, radius2, epsilon2);
        return (radius1 == radius2 && epsilon1 == epsilon2);
    }
private:
    const AmoebaWcaDispersionForce& force;
};

CommonCalcAmoebaWcaDispersionForceKernel::CommonCalcAmoebaWcaDispersionForceKernel(const std::string& name, const Platform& platform, ComputeContext& cc, const System& system) :
           CalcAmoebaWcaDispersionForceKernel(name, platform), cc(cc), system(system) {
}

void CommonCalcAmoebaWcaDispersionForceKernel::initialize(const System& system, const AmoebaWcaDispersionForce& force) {
    int numParticles = system.getNumParticles();
    int paddedNumAtoms = cc.getPaddedNumAtoms();
    
    // Record parameters.
    
    ContextSelector selector(cc);
    vector<mm_float2> radiusEpsilonVec(paddedNumAtoms, mm_float2(0, 0));
    for (int i = 0; i < numParticles; i++) {
        double radius, epsilon;
        force.getParticleParameters(i, radius, epsilon);
        radiusEpsilonVec[i] = mm_float2((float) radius, (float) epsilon);
    }
    radiusEpsilon.initialize<mm_float2>(cc, paddedNumAtoms, "radiusEpsilon");
    radiusEpsilon.upload(radiusEpsilonVec);
    
    // Create the kernel.
    
    forceThreadBlockSize = max(32, cc.getNonbondedUtilities().getForceThreadBlockSize());
    map<string, string> defines;
    defines["NUM_ATOMS"] = cc.intToString(numParticles);
    defines["PADDED_NUM_ATOMS"] = cc.intToString(cc.getPaddedNumAtoms());
    defines["THREAD_BLOCK_SIZE"] = cc.intToString(forceThreadBlockSize);
    defines["NUM_BLOCKS"] = cc.intToString(cc.getNumAtomBlocks());
    defines["EPSO"] = cc.doubleToString(force.getEpso());
    defines["EPSH"] = cc.doubleToString(force.getEpsh());
    defines["RMINO"] = cc.doubleToString(force.getRmino());
    defines["RMINH"] = cc.doubleToString(force.getRminh());
    defines["AWATER"] = cc.doubleToString(force.getAwater());
    defines["DISPOFF"] = cc.doubleToString(force.getDispoff());
    defines["SHCTD"] = cc.doubleToString(force.getShctd());
    defines["M_PI"] = cc.doubleToString(M_PI);
    ComputeProgram program = cc.compileProgram(CommonAmoebaKernelSources::amoebaWcaForce, defines);
    forceKernel = program->createKernel("computeWCAForce");
    forceKernel->addArg(cc.getLongForceBuffer());
    forceKernel->addArg(cc.getEnergyBuffer());
    forceKernel->addArg(cc.getPosq());
    forceKernel->addArg();
    forceKernel->addArg();
    forceKernel->addArg(radiusEpsilon);
    totalMaximumDispersionEnergy = AmoebaWcaDispersionForceImpl::getTotalMaximumDispersionEnergy(force);

    // Add an interaction to the default nonbonded kernel.  This doesn't actually do any calculations.  It's
    // just so that NonbondedUtilities will keep track of the tiles.
    
    vector<vector<int> > exclusions;
    cc.getNonbondedUtilities().addInteraction(false, false, false, 1.0, exclusions, "", force.getForceGroup());
    cc.addForce(new ForceInfo(force));
}

double CommonCalcAmoebaWcaDispersionForceKernel::execute(ContextImpl& context, bool includeForces, bool includeEnergy) {
    ContextSelector selector(cc);
    NonbondedUtilities& nb = cc.getNonbondedUtilities();
    int startTileIndex = nb.getStartTileIndex();
    int numTileIndices = nb.getNumTiles();
    int numForceThreadBlocks = nb.getNumForceThreadBlocks();
    forceKernel->setArg(3, startTileIndex);
    forceKernel->setArg(4, numTileIndices);
    forceKernel->execute(numForceThreadBlocks*forceThreadBlockSize, forceThreadBlockSize);
    return totalMaximumDispersionEnergy;
}

void CommonCalcAmoebaWcaDispersionForceKernel::copyParametersToContext(ContextImpl& context, const AmoebaWcaDispersionForce& force) {
    // Make sure the new parameters are acceptable.
    
    ContextSelector selector(cc);
    if (force.getNumParticles() != cc.getNumAtoms())
        throw OpenMMException("updateParametersInContext: The number of particles has changed");
    
    // Record the per-particle parameters.
    
    vector<mm_float2> radiusEpsilonVec(cc.getPaddedNumAtoms(), mm_float2(0, 0));
    for (int i = 0; i < cc.getNumAtoms(); i++) {
        double radius, epsilon;
        force.getParticleParameters(i, radius, epsilon);
        radiusEpsilonVec[i] = mm_float2((float) radius, (float) epsilon);
    }
    radiusEpsilon.upload(radiusEpsilonVec);
    totalMaximumDispersionEnergy = AmoebaWcaDispersionForceImpl::getTotalMaximumDispersionEnergy(force);
    cc.invalidateMolecules();
}


/* -------------------------------------------------------------------------- *
 *                           HippoNonbondedForce                              *
 * -------------------------------------------------------------------------- */
