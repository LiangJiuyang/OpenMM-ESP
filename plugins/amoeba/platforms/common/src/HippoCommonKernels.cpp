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
  #define _USE_MATH_DEFINES
#endif

#include "AmoebaCommonKernels.h"
#include "CommonAmoebaKernelSources.h"
#include "CommonKernelSources.h"
#include "EspDispersionSplit.h"
#include "HippoEspPswf.h"
#include "HippoC3Coefficients.h"
#include "HippoC5Coefficients.h"
#include "HippoD6C3Coefficients.h"
#include "HippoNearCache.h"
#include "HippoNearRuntime.h"
#include "openmm/common/ContextSelector.h"
#include "openmm/internal/ContextImpl.h"
#include "openmm/internal/HippoNonbondedForceImpl.h"
#include "openmm/internal/NonbondedForceImpl.h"
#include "SimTKOpenMMRealType.h"
#include <locale>
#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <iostream>
#include <limits>
#include <map>
#include <sstream>
#include <vector>

using namespace OpenMM;
using namespace std;

namespace {

static const char* getPrecisionName(ComputeContext& cc) {
    return (cc.getUseDoublePrecision() ? "double" : cc.getUseMixedPrecision() ? "mixed" : "single");
}

static array<int, 3> selectPeriodicEspGrid(ComputeContext& cc, const System& system,
        const hippopswf::EspCoefficients& coefficients, double cutoff, array<int, 3> grid) {
    const double spacing = M_PI*cutoff/coefficients.c_s;
    if (!isfinite(spacing) || spacing <= 0.0)
        throw OpenMMException("HippoNonbondedForce: periodic ESP requires a finite, positive cutoff");
    const int minExplicit = 2*coefficients.P;
    const int minAuto = max(16, minExplicit);
    // Grid kernels and buffers index up to twice the volume with int.
    const int maxElements = numeric_limits<int>::max()/2;
    const int maxAxis = maxElements/minExplicit/minExplicit;
    Vec3 box[3];
    system.getDefaultPeriodicBoxVectors(box[0], box[1], box[2]);
    for (int axis = 0; axis < 3; ++axis) {
        double size = grid[axis];
        if (grid[axis] == 0) {
            // A retained reciprocal mode projects onto the full direct box vector.  At loose tolerances the order is
            // larger than the bandwidth requires, and the window transform (see below) needs a finer grid than the spacing.
            const double length = sqrt(box[axis].dot(box[axis]));
            size = max((double) minAuto, ceil(length/spacing));
            size = max(size, ceil(M_PI*coefficients.P*floor(length/(2*spacing))/coefficients.c_w));
        }
        if (!isfinite(size) || size > maxAxis)
            throw OpenMMException("HippoNonbondedForce: periodic ESP grid dimension exceeds the supported size");
        grid[axis] = (grid[axis] == 0 ? cc.findFastGridDimension((int) size) : cc.findLegalFFTDimension((int) size));
    }
    if ((int64_t) grid[0]*grid[1] > maxElements/grid[2])
        throw OpenMMException("HippoNonbondedForce: periodic ESP grid volume exceeds the supported size");

    // The analytic window transform is evaluated only on [-1, 1].  A mode in the
    // retained sphere can have an axis index as large as |a_i|/(2*spacing).
    if (coefficients.c_w < M_PI*coefficients.P/2) {
        for (int axis = 0; axis < 3; ++axis) {
            const double maxMode = min((double) (grid[axis]/2), floor(sqrt(box[axis].dot(box[axis]))/(2*spacing)));
            if (M_PI*coefficients.P*maxMode > coefficients.c_w*grid[axis])
                throw OpenMMException("HippoNonbondedForce: periodic ESP grid and tolerance place retained modes outside the PSWF window domain");
        }
    }
    return grid;
}

// The cooperative spread kernels (hippoEspSpread.cc, espDispersionSpread.cc) are compiled from their own sources,
// after the kernel sources whose bytes the C3/S6 regression pins.  The explicit C3/S6 configuration does not use
// them and keeps its one-thread-per-atom spread kernels.
static bool useCooperativeFixedSpread(const void* kernel, bool cachedSpread) {
    return cachedSpread && !hippoC3::get(kernel);
}

// Atoms per block of the cooperative fixed-multipole spread.  It uses the threads per atom of the cached induced
// spread, but at most 256 threads per block, which can be launched whatever the kernel's register count.  With the
// 1024-thread block of the induced spread at order 5 (32 threads per atom), its double-precision build needs more
// than the 64 registers per thread that are available, and the launch fails.
static int cooperativeFixedSpreadAtomsPerBlock(int cachedAtomsPerBlock, int cachedBlockSize) {
    const int threadsPerAtom = cachedBlockSize/cachedAtomsPerBlock;
    return max(1, min(cachedAtomsPerBlock, 256/threadsPerAtom));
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

template <class T>
static vector<float> convertHippoEspToFloat(const vector<T>& input) {
    vector<float> output(input.size());
    for (int i = 0; i < (int) input.size(); i++)
        output[i] = (float) input[i];
    return output;
}

template <class T>
static vector<double> convertHippoEspToDouble(const vector<T>& input) {
    vector<double> output(input.size());
    for (int i = 0; i < (int) input.size(); i++)
        output[i] = (double) input[i];
    return output;
}

static int getHippoEspCachedGatherAtomsPerBlock(int numAtoms, int order, int numThreadBlocks, int maxThreadBlockSize, int simdWidth) {
    int atomsPerBlock;
    if (simdWidth == 32) {
        // Target about half of OpenMM's preferred block count, then cap the block by stencil cost.
        const int target = (int) ((2LL*numAtoms+numThreadBlocks/2)/numThreadBlocks);
        const int sizeLimit = (target >= 96 ? 128 : target >= 48 ? 64 : 32);
        const int orderLimit = (order <= 5 ? 128 : order == 6 ? 64 : 32);
        atomsPerBlock = min(sizeLimit, orderLimit);
    }
    else
        atomsPerBlock = 8;
    if (atomsPerBlock > maxThreadBlockSize/order)
        throw OpenMMException("HippoNonbondedForce: ESP cached gather block size exceeds the device limit");
    return atomsPerBlock;
}

static void executeHippoEspCachedPairGather(ComputeKernel& kernel, int numAtoms, int order, int atomsPerBlock) {
    const int blockSize = atomsPerBlock*order;
    const int numBlocks = (numAtoms+atomsPerBlock-1)/atomsPerBlock;
    kernel->execute(numBlocks*blockSize, blockSize);
}


} // namespace

class CommonCalcHippoNonbondedForceKernel::ForceInfo : public ComputeForceInfo {
public:
    ForceInfo(const HippoNonbondedForce& force) : force(force) {
    }
    bool areParticlesIdentical(int particle1, int particle2) {
        double charge1, coreCharge1, alpha1, epsilon1, damping1, c61, pauliK1, pauliQ1, pauliAlpha1, polarizability1;
        double charge2, coreCharge2, alpha2, epsilon2, damping2, c62, pauliK2, pauliQ2, pauliAlpha2, polarizability2;
        int axisType1, multipoleZ1, multipoleX1, multipoleY1;
        int axisType2, multipoleZ2, multipoleX2, multipoleY2;
        vector<double> dipole1, dipole2, quadrupole1, quadrupole2;
        force.getParticleParameters(particle1, charge1, dipole1, quadrupole1, coreCharge1, alpha1, epsilon1, damping1, c61, pauliK1, pauliQ1, pauliAlpha1,
                                    polarizability1, axisType1, multipoleZ1, multipoleX1, multipoleY1);
        force.getParticleParameters(particle2, charge2, dipole2, quadrupole2, coreCharge2, alpha2, epsilon2, damping2, c62, pauliK2, pauliQ2, pauliAlpha2,
                                    polarizability2, axisType2, multipoleZ2, multipoleX2, multipoleY2);
        if (charge1 != charge2 || coreCharge1 != coreCharge2 || alpha1 != alpha2 || epsilon1 != epsilon2 || damping1 != damping2 || c61 != c62 ||
                pauliK1 != pauliK2 || pauliQ1 != pauliQ2 || pauliAlpha1 != pauliAlpha2 || polarizability1 != polarizability2 || axisType1 != axisType2) {
            return false;
        }
        for (int i = 0; i < dipole1.size(); ++i)
            if (dipole1[i] != dipole2[i])
                return false;
        for (int i = 0; i < quadrupole1.size(); ++i)
            if (quadrupole1[i] != quadrupole2[i])
                return false;
        return true;
    }
    int getNumParticleGroups() {
        return force.getNumExceptions();
    }
    void getParticlesInGroup(int index, vector<int>& particles) {
        int particle1, particle2;
        double multipoleMultipoleScale, dipoleMultipoleScale, dipoleDipoleScale, dispersionScale, repulsionScale, chargeTransferScale;
        force.getExceptionParameters(index, particle1, particle2, multipoleMultipoleScale, dipoleMultipoleScale, dipoleDipoleScale, dispersionScale, repulsionScale, chargeTransferScale);
        particles.resize(2);
        particles[0] = particle1;
        particles[1] = particle2;
    }
    bool areGroupsIdentical(int group1, int group2) {
        int particle1, particle2;
        double multipoleMultipoleScale1, dipoleMultipoleScale1, dipoleDipoleScale1, dispersionScale1, repulsionScale1, chargeTransferScale1;
        double multipoleMultipoleScale2, dipoleMultipoleScale2, dipoleDipoleScale2, dispersionScale2, repulsionScale2, chargeTransferScale2;
        force.getExceptionParameters(group1, particle1, particle2, multipoleMultipoleScale1, dipoleMultipoleScale1, dipoleDipoleScale1, dispersionScale1, repulsionScale1, chargeTransferScale1);
        force.getExceptionParameters(group2, particle1, particle2, multipoleMultipoleScale2, dipoleMultipoleScale2, dipoleDipoleScale2, dispersionScale2, repulsionScale2, chargeTransferScale2);
        return (multipoleMultipoleScale1 == multipoleMultipoleScale2 && dipoleMultipoleScale1 == dipoleMultipoleScale2 &&
                dipoleDipoleScale1 == dipoleDipoleScale2 && dispersionScale1 == dispersionScale2 && repulsionScale1 == repulsionScale2 && chargeTransferScale1 == chargeTransferScale2);
    }
private:
    const HippoNonbondedForce& force;
};

class CommonCalcHippoNonbondedForceKernel::TorquePostComputation : public ComputeContext::ForcePostComputation {
public:
    TorquePostComputation(CommonCalcHippoNonbondedForceKernel& owner) : owner(owner) {
    }
    double computeForceAndEnergy(bool includeForces, bool includeEnergy, int groups) {
        owner.addTorquesToForces();
        return 0.0;
    }
private:
    CommonCalcHippoNonbondedForceKernel& owner;
};

CommonCalcHippoNonbondedForceKernel::CommonCalcHippoNonbondedForceKernel(const std::string& name, const Platform& platform, ComputeContext& cc, const System& system) :
        CalcHippoNonbondedForceKernel(name, platform), hippoEspOrder(0), hippoEspSpreadPolyOrder(0),
        hippoEspSpreadDerPolyOrder(0), hippoEspSpreadDer2PolyOrder(0), hippoEspSpreadDer3PolyOrder(0), hippoEspSplitChebOrder(0), hippoDirectTablePoints(hippopswf::HIPPO_DIRECT_TABLE_POINTS),
        hippoEspCachedGatherAtomsPerBlock(0), hippoEspCachedSpreadAtomsPerBlock(0), hippoEspCachedSpreadBlockSize(0),
        pmeAlpha(0.0), dpmeAlpha(0.0), cutoff(0.0), totalCharge(0.0), hippoEspArgScale(0.0), hippoEspPlasmaEnergyFactor(0.0),
        ewaldErrorTolerance(0.0), usePeriodic(false), hasNonzeroC6(false), useESPKernel(false), useHippoEspWindowGather(false),
        useHippoEspPackedRecovery(false), useHippoEspGeometryCache(false), useHippoEspCachedSpread(false),
        useHippoEspPackedDirectTable(false), useEspDispersion(false), useDispersionPme(false),
        hasInitializedKernels(false), multipolesAreValid(false), cc(cc), system(system) {
}

// Embed the validated FP32 coefficients as individual integer literals for the host
// compiler. Only an eligible CUDA Context needs the corresponding device source.
static const string& getHippoWaterDampingSource() {
    static const string source = [] {
        static const unsigned int bits[] = {
#include "HippoWaterDampingCoefficients.inc"
        };
        ostringstream text;
        text.imbue(locale::classic());
        text << "static __device__ const unsigned int hippoWaterBits[] = {\n";
        for (unsigned int value : bits)
            text << value << "u,";
        text << "\n};\n" << CommonAmoebaKernelSources::hippoWaterDamping;
        return text.str();
    }();
    return source;
}

string CommonCalcHippoNonbondedForceKernel::prepareDampingSource(const string& source) const {
    if (useStandardDamping)
        return CommonAmoebaKernelSources::hippoPmeDamping+source;
    return useWaterDamping ? getHippoWaterDampingSource()+source : source;
}

CommonCalcHippoNonbondedForceKernel::~CommonCalcHippoNonbondedForceKernel() {
    hippoNearRuntime::release(this);
    hippoC3::release(this);
    hippoD6C3::release(this);
}

void CommonCalcHippoNonbondedForceKernel::initialize(const System& system, const HippoNonbondedForce& force) {
    ContextSelector selector(cc);
    // The kernel factory creates this kernel on the first device only, while the nonbonded utilities assign that
    // device only its share of the tiles, so a multi-device Context would silently omit interactions.
    if (cc.getNumContexts() > 1)
        throw OpenMMException("HippoNonbondedForce does not support using multiple devices");
    extrapolationCoefficients = force.getExtrapolationCoefficients();
    if (extrapolationCoefficients.empty())
        throw OpenMMException("HippoNonbondedForce: at least one extrapolation coefficient is required");
    usePeriodic = (force.getNonbondedMethod() == HippoNonbondedForce::PME);
    useESPKernel = (usePeriodic && force.getReciprocalSpaceKernelType() != HippoNonbondedForce::PMEKernel);
    const bool useC5 = (useESPKernel && force.getReciprocalSpaceKernelType() == HippoNonbondedForce::ESPC5Kernel);
    ewaldErrorTolerance = force.getEwaldErrorTolerance();
    int requestedEspOrder, espNx, espNy, espNz, dispersionEspNx, dispersionEspNy, dispersionEspNz;
    force.getESPParameters(requestedEspOrder, espNx, espNy, espNz);
    force.getDispersionESPParameters(dispersionEspNx, dispersionEspNy, dispersionEspNz);
    if (useESPKernel && (!isfinite(ewaldErrorTolerance) || ewaldErrorTolerance < (useC5 ? 1e-5 : 5e-7) || ewaldErrorTolerance > 0.1))
        throw OpenMMException(useC5 ? "HippoNonbondedForce: C5 ESP requires an Ewald error tolerance between 1e-5 and 0.1" :
                "HippoNonbondedForce: ESP requires an Ewald error tolerance between 5e-7 and 0.1");
    if (useC5 && requestedEspOrder != 0 && requestedEspOrder != hippoC5::Order)
        throw OpenMMException("HippoNonbondedForce: C5 ESP requires an interpolation order of 0 or 5");
    const int periodicEspOrder = (!useESPKernel ? 0 : useC5 ? hippoC5::Order : requestedEspOrder == 0 ?
            hippopswf::select_periodic_hippo_esp_order(ewaldErrorTolerance) : requestedEspOrder);
    if (useESPKernel) {
        const int minGrid = 2*periodicEspOrder;
        if ((espNx != 0 && (espNx < minGrid || espNy < minGrid || espNz < minGrid)) ||
                (dispersionEspNx != 0 && (dispersionEspNx < minGrid || dispersionEspNy < minGrid || dispersionEspNz < minGrid)))
            throw OpenMMException("HippoNonbondedForce: each explicit ESP grid dimension must be at least twice the spreading order");
    }
    // Periodic ESP uses the validated plain PSWF with polynomial derivatives.
    useEspDispersion = (useESPKernel && supportsEspDispersion());
    useDispersionPme = (usePeriodic && !useEspDispersion);
    if (useESPKernel && dispersionEspNx != 0 && !useEspDispersion)
        throw OpenMMException("HippoNonbondedForce: explicit dispersion ESP grids require single-device CUDA periodic ESP");
    if (useC5) {
        // The functions are built in.  The environment variables for the C3 profiles are ignored.
        if (!useEspDispersion)
            throw OpenMMException("HippoNonbondedForce: C5 ESP is only supported on the CUDA platform");
        if (!isfinite(force.getCutoffDistance()) || force.getCutoffDistance() <= 0)
            throw OpenMMException("HippoNonbondedForce: C5 ESP requires a finite, positive cutoff");
        hippoC5::configure(this, force.getCutoffDistance());
    }
    else {
        // Portable explicit C3/S6 configuration. Unset controls preserve all existing paths.
        hippoD6C3::configure(this, hippoC3::configure(this, periodicEspOrder, force.getCutoffDistance(),
                usePeriodic, useESPKernel, cc.getUseMixedPrecision(), useEspDispersion, force.getEwaldErrorTolerance()));
    }
    const auto hippoC3Coeffs = hippoC3::get(this);
    const auto hippoD6Coeffs = hippoD6C3::get(this);
    Vec3 box[3];
    system.getDefaultPeriodicBoxVectors(box[0], box[1], box[2]);
    const array<double, 3> lengths{{sqrt(box[0].dot(box[0])), sqrt(box[1].dot(box[1])), sqrt(box[2].dot(box[2]))}};
    const bool high = (hippoC3Coeffs && !hippoC3Coeffs->tighterSplit && hippoC3Coeffs->id != "HIPPO-C3-PME-Coulomb-v1");
    if (hippoC3Coeffs && hippoC3Coeffs->automatic) {
        const array<int, 3> chargeGrid{{espNx, espNy, espNz}}, dispersionGrid{{dispersionEspNx, dispersionEspNy, dispersionEspNz}};
        const auto chargeTargets = (useC5 ?
                hippoC5::meshTargets(lengths, force.getCutoffDistance(), hippoC5::PointsPerCutoff, chargeGrid) :
                hippoC3::meshTargets(lengths, force.getCutoffDistance(), ewaldErrorTolerance, high, false, chargeGrid, hippoC3Coeffs->reciprocalCut));
        const auto dispersionTargets = (useC5 ?
                hippoC5::meshTargets(lengths, force.getCutoffDistance(), hippoC5::DispersionPointsPerCutoff, dispersionGrid) :
                hippoC3::meshTargets(lengths, force.getCutoffDistance(), ewaldErrorTolerance, high, true, dispersionGrid));
        const function<int(int)> legalSize = [&](int n) { return cc.findLegalFFTDimension(n); };
        const function<int(int)> fastSize = [&](int n) { return cc.findFastGridDimension(n); };
        try {
            hippoC3::setMesh(*hippoC3Coeffs, hippoC3::fftMesh(chargeTargets, espNx != 0, espNx != 0 ? legalSize : fastSize));
            hippoD6C3::setMesh(*hippoD6Coeffs, hippoC3::fftMesh(dispersionTargets, dispersionEspNx != 0, dispersionEspNx != 0 ? legalSize : fastSize),
                    hippoC3Coeffs->mesh);
        }
        catch (const std::exception&) {
            if (!useC5)
                throw;
            throw OpenMMException("HippoNonbondedForce: C5 ESP does not support the size of the mesh");
        }
    }
    else if (hippoC3Coeffs) {
        hippoC3::validateMeshes(*hippoC3Coeffs, {espNx, espNy, espNz},
                {dispersionEspNx, dispersionEspNy, dispersionEspNz}, hippoD6Coeffs->grid);
        hippoC3::validateFixedMeshes(*hippoC3Coeffs, hippoD6Coeffs->grid, lengths, ewaldErrorTolerance, high);
        if (cc.findLegalFFTDimension(hippoC3Coeffs->grid) != hippoC3Coeffs->grid ||
                cc.findLegalFFTDimension(hippoD6Coeffs->grid) != hippoD6Coeffs->grid)
            throw OpenMMException("HIPPO C3 requires exact supported Coulomb and dispersion FFT meshes");
    }
    if (useESPKernel) {
        const bool cachedCuda = (getPlatform().getName() == "CUDA");
        useHippoEspPackedRecovery = cachedCuda;
        useHippoEspGeometryCache = cachedCuda;
        useHippoEspCachedSpread = cachedCuda;
        useHippoEspPackedDirectTable = !cc.getUseDoublePrecision();
        useHippoEspWindowGather = true;
    }
    const bool hippoNearEnabled = (useC5 ? cc.getUseMixedPrecision() : hippoNearRuntime::narrowFromEnvironment(useESPKernel,
            bool(hippoC3Coeffs && hippoC3Coeffs->nearMode == "table"),
            cc.getUseMixedPrecision(), useHippoEspPackedDirectTable, hippopswf::HIPPO_DIRECT_TABLE_POINTS));
    std::shared_ptr<hippoNearRuntime::State> hippoNearStaged;
    hippopswf::EspCoefficients hippoEspCoeffs;
    bool haveHippoEspCoeffs = false;
    hippoEspSpreadPolyOrder = 0;
    hippoEspSpreadDerPolyOrder = 0;
    hippoEspSpreadDer2PolyOrder = 0;
    hippoEspSpreadDer3PolyOrder = 0;
    hippoEspSplitChebOrder = 0;
    hippoEspArgScale = 0.0;

    // Initialize particle parameters.

    numParticles = force.getNumParticles();
    vector<double> coreChargeVec, valenceChargeVec, alphaVec, epsilonVec, dampingVec, c6Vec, pauliKVec, pauliQVec, pauliAlphaVec, polarizabilityVec;
    vector<double> localDipolesVec, localQuadrupolesVec;
    vector<mm_int4> multipoleParticlesVec;
    vector<vector<int> > exclusions(numParticles);
    totalCharge = 0.0;
    for (int i = 0; i < numParticles; i++) {
        double charge, coreCharge, alpha, epsilon, damping, c6, pauliK, pauliQ, pauliAlpha, polarizability;
        int axisType, atomX, atomY, atomZ;
        vector<double> dipole, quadrupole;
        force.getParticleParameters(i, charge, dipole, quadrupole, coreCharge, alpha, epsilon, damping, c6, pauliK, pauliQ, pauliAlpha,
                                    polarizability, axisType, atomZ, atomX, atomY);
        totalCharge += charge;
        coreChargeVec.push_back(coreCharge);
        valenceChargeVec.push_back(charge-coreCharge);
        alphaVec.push_back(alpha);
        epsilonVec.push_back(epsilon);
        dampingVec.push_back(damping);
        c6Vec.push_back(c6);
        pauliKVec.push_back(pauliK);
        pauliQVec.push_back(pauliQ);
        pauliAlphaVec.push_back(pauliAlpha);
        polarizabilityVec.push_back(polarizability);
        multipoleParticlesVec.push_back(mm_int4(atomX, atomY, atomZ, axisType));
        for (int j = 0; j < 3; j++)
            localDipolesVec.push_back(dipole[j]);
        localQuadrupolesVec.push_back(quadrupole[0]);
        localQuadrupolesVec.push_back(quadrupole[1]);
        localQuadrupolesVec.push_back(quadrupole[2]);
        localQuadrupolesVec.push_back(quadrupole[4]);
        localQuadrupolesVec.push_back(quadrupole[5]);
        exclusions[i].push_back(i);
    }
    int paddedNumAtoms = cc.getPaddedNumAtoms();
    for (int i = numParticles; i < paddedNumAtoms; i++) {
        coreChargeVec.push_back(0);
        valenceChargeVec.push_back(0);
        alphaVec.push_back(0);
        epsilonVec.push_back(0);
        dampingVec.push_back(0);
        c6Vec.push_back(0);
        pauliKVec.push_back(0);
        pauliQVec.push_back(0);
        pauliAlphaVec.push_back(0);
        polarizabilityVec.push_back(0);
        multipoleParticlesVec.push_back(mm_int4(0, 0, 0, 0));
        for (int j = 0; j < 3; j++)
            localDipolesVec.push_back(0);
        for (int j = 0; j < 5; j++)
            localQuadrupolesVec.push_back(0);
    }
    int elementSize = (cc.getUseDoublePrecision() ? sizeof(double) : sizeof(float));
    coreCharge.initialize(cc, paddedNumAtoms, elementSize, "coreCharge");
    valenceCharge.initialize(cc, paddedNumAtoms, elementSize, "valenceCharge");
    alpha.initialize(cc, paddedNumAtoms, elementSize, "alpha");
    epsilon.initialize(cc, paddedNumAtoms, elementSize, "epsilon");
    damping.initialize(cc, paddedNumAtoms, elementSize, "damping");
    c6.initialize(cc, paddedNumAtoms, elementSize, "c6");
    pauliK.initialize(cc, paddedNumAtoms, elementSize, "pauliK");
    pauliQ.initialize(cc, paddedNumAtoms, elementSize, "pauliQ");
    pauliAlpha.initialize(cc, paddedNumAtoms, elementSize, "pauliAlpha");
    polarizability.initialize(cc, paddedNumAtoms, elementSize, "polarizability");
    multipoleParticles.initialize<mm_int4>(cc, paddedNumAtoms, "multipoleParticles");
    localDipoles.initialize(cc, 3*paddedNumAtoms, elementSize, "localDipoles");
    localQuadrupoles.initialize(cc, 5*paddedNumAtoms, elementSize, "localQuadrupoles");
    lastPositions.initialize(cc, cc.getPosq().getSize(), cc.getPosq().getElementSize(), "lastPositions");
    coreCharge.upload(coreChargeVec, true);
    valenceCharge.upload(valenceChargeVec, true);
    alpha.upload(alphaVec, true);
    epsilon.upload(epsilonVec, true);
    damping.upload(dampingVec, true);
    c6.upload(c6Vec, true);
    hasNonzeroC6 = any_of(c6Vec.begin(), c6Vec.end(), [] (double value) { return value != 0; });
    pauliK.upload(pauliKVec, true);
    pauliQ.upload(pauliQVec, true);
    pauliAlpha.upload(pauliAlphaVec, true);
    polarizability.upload(polarizabilityVec, true);
    multipoleParticles.upload(multipoleParticlesVec);
    localDipoles.upload(localDipolesVec, true);
    localQuadrupoles.upload(localQuadrupolesVec, true);

    // Create workspace arrays.

    labDipoles.initialize(cc, 3*paddedNumAtoms, elementSize, "dipole");
    labQuadrupoles[0].initialize(cc, paddedNumAtoms, elementSize, "qXX");
    labQuadrupoles[1].initialize(cc, paddedNumAtoms, elementSize, "qXY");
    labQuadrupoles[2].initialize(cc, paddedNumAtoms, elementSize, "qXZ");
    labQuadrupoles[3].initialize(cc, paddedNumAtoms, elementSize, "qYY");
    labQuadrupoles[4].initialize(cc, paddedNumAtoms, elementSize, "qYZ");
    fracDipoles.initialize(cc, 3*paddedNumAtoms, elementSize, "fracDipoles");
    fracQuadrupoles.initialize(cc, 6*paddedNumAtoms, elementSize, "fracQuadrupoles");
    field.initialize(cc, 3*paddedNumAtoms, sizeof(long long), "field");
    inducedField.initialize(cc, 3*paddedNumAtoms, sizeof(long long), "inducedField");
    torque.initialize(cc, 3*paddedNumAtoms, sizeof(long long), "torque");
    inducedDipole.initialize(cc, 3*paddedNumAtoms, elementSize, "inducedDipole");
    int numOrders = extrapolationCoefficients.size();
    extrapolatedDipole.initialize(cc, 3*numParticles*numOrders, elementSize, "extrapolatedDipole");
    extrapolatedPhi.initialize(cc, 10*numParticles*numOrders, elementSize, "extrapolatedPhi");
    cc.addAutoclearBuffer(field);
    cc.addAutoclearBuffer(torque);

    // Record exceptions and exclusions.

    vector<double> exceptionScaleVec[6];
    vector<mm_int2> exceptionAtomsVec;
    for (int i = 0; i < force.getNumExceptions(); i++) {
        int particle1, particle2;
        double multipoleMultipoleScale, dipoleMultipoleScale, dipoleDipoleScale, dispersionScale, repulsionScale, chargeTransferScale;
        force.getExceptionParameters(i, particle1, particle2, multipoleMultipoleScale, dipoleMultipoleScale, dipoleDipoleScale, dispersionScale, repulsionScale, chargeTransferScale);
        exclusions[particle1].push_back(particle2);
        exclusions[particle2].push_back(particle1);
        if (usePeriodic || multipoleMultipoleScale != 0 || dipoleMultipoleScale != 0 || dipoleDipoleScale != 0 || dispersionScale != 0 || repulsionScale != 0 || chargeTransferScale != 0) {
            exceptionAtomsVec.push_back(mm_int2(particle1, particle2));
            exceptionScaleVec[0].push_back(multipoleMultipoleScale);
            exceptionScaleVec[1].push_back(dipoleMultipoleScale);
            exceptionScaleVec[2].push_back(dipoleDipoleScale);
            exceptionScaleVec[3].push_back(dispersionScale);
            exceptionScaleVec[4].push_back(repulsionScale);
            exceptionScaleVec[5].push_back(chargeTransferScale);
        }
    }
    if (exceptionAtomsVec.size() > 0) {
        exceptionAtoms.initialize<mm_int2>(cc, exceptionAtomsVec.size(), "exceptionAtoms");
        exceptionAtoms.upload(exceptionAtomsVec);
        for (int i = 0; i < 6; i++) {
            exceptionScales[i].initialize(cc, exceptionAtomsVec.size(), elementSize, "exceptionScales");
            exceptionScales[i].upload(exceptionScaleVec[i], true);
        }
    }

    // Create the kernels.

    bool useShuffle = false;//(cc.getComputeCapability() >= 3.0 && !cc.getUseDoublePrecision());
    map<string, string> defines;
    defines["HIPPO"] = "1";
    defines["NUM_ATOMS"] = cc.intToString(numParticles);
    defines["PADDED_NUM_ATOMS"] = cc.intToString(cc.getPaddedNumAtoms());
    defines["NUM_BLOCKS"] = cc.intToString(cc.getNumAtomBlocks());
    defines["ENERGY_SCALE_FACTOR"] = cc.doubleToString(ONE_4PI_EPS0);
    if (useShuffle)
        defines["USE_SHUFFLE"] = "";
    maxExtrapolationOrder = extrapolationCoefficients.size();
    defines["MAX_EXTRAPOLATION_ORDER"] = cc.intToString(maxExtrapolationOrder);
    stringstream coefficients;
    for (int i = 0; i < maxExtrapolationOrder; i++) {
        if (i > 0)
            coefficients << ",";
        double sum = 0;
        for (int j = i; j < maxExtrapolationOrder; j++)
            sum += extrapolationCoefficients[j];
        coefficients << cc.doubleToString(sum);
    }
    defines["EXTRAPOLATION_COEFFICIENTS_SUM"] = coefficients.str();
    extrapolationCoefficientsSum = coefficients.str();
    cutoff = force.getCutoffDistance();
    if (useESPKernel) {
        const double tolerance = force.getEwaldErrorTolerance();
        if (!isfinite(tolerance) || tolerance < 5e-7 || tolerance > 0.1)
            throw OpenMMException("HippoNonbondedForce: ESP requires an Ewald error tolerance between 5e-7 and 0.1");
        // The direct-space split tables are interpolated linearly, energy and force from separate tables, so their spacing
        // sets an energy-force inconsistency.  4096 points keep it small.
        hippoDirectTablePoints = hippopswf::HIPPO_DIRECT_TABLE_POINTS;
        // Coulomb and dispersion share the periodic plain assignment order.
        hippoEspCoeffs = hippopswf::build_periodic_hippo_esp_coefficients(tolerance, periodicEspOrder);
        if (hippoC3Coeffs)
            hippoC3::apply(*hippoC3Coeffs, hippoEspCoeffs);
        haveHippoEspCoeffs = true;
        hippoEspOrder = hippoEspCoeffs.P;
        hippoEspSpreadPolyOrder = hippoEspCoeffs.spread_poly_order;
        hippoEspSpreadDerPolyOrder = hippoEspCoeffs.spread_der_poly_order;
        hippoEspSpreadDer2PolyOrder = hippoEspCoeffs.spread_der2_poly_order;
        hippoEspSpreadDer3PolyOrder = hippoEspCoeffs.spread_der3_poly_order;
        hippoEspSplitChebOrder = hippoEspCoeffs.split_fourier_cheb_order;
        const double reciprocalCut = hippoC3Coeffs ? hippoC3Coeffs->reciprocalCut : hippoEspCoeffs.c_s;
        hippoEspArgScale = 2.0*M_PI*force.getCutoffDistance()/reciprocalCut;
        hippoEspPlasmaEnergyFactor = hippoEspCoeffs.plasma_energy_factor;
        hippoEspBn0EnergyTable.initialize(cc, hippoDirectTablePoints+4, sizeof(float), "hippoEspBn0EnergyTable");
        hippoEspBn1ScaleTable.initialize(cc, hippoDirectTablePoints+4, sizeof(float), "hippoEspBn1ScaleTable");
        hippoEspBn2ScaleTable.initialize(cc, hippoDirectTablePoints+4, sizeof(float), "hippoEspBn2ScaleTable");
        hippoEspBn3ScaleTable.initialize(cc, hippoDirectTablePoints+4, sizeof(float), "hippoEspBn3ScaleTable");
        if (useHippoEspPackedDirectTable)
            hippoEspBn0123ScaleTable.initialize<mm_float4>(cc, hippoDirectTablePoints+4, "hippoEspBn0123ScaleTable");
        hippoEspBn4ScaleTable.initialize(cc, hippoDirectTablePoints+4, sizeof(float), "hippoEspBn4ScaleTable");
        hippoEspBn5ScaleTable.initialize(cc, hippoDirectTablePoints+4, sizeof(float), "hippoEspBn5ScaleTable");
        hippoEspBn1CorrTable.initialize(cc, hippoDirectTablePoints+4, sizeof(float), "hippoEspBn1CorrTable");
        hippoEspBn2CorrTable.initialize(cc, hippoDirectTablePoints+4, sizeof(float), "hippoEspBn2CorrTable");
        hippoEspBn3CorrTable.initialize(cc, hippoDirectTablePoints+4, sizeof(float), "hippoEspBn3CorrTable");
        vector<float> directTables[6];
        vector<float> correctionTables[6];
        if (hippoC3Coeffs)
            hippoC3::buildNativeTables(*hippoC3Coeffs, hippoDirectTablePoints, directTables, correctionTables);
        else
            hippopswf::build_hippo_direct_tables(hippoEspCoeffs, force.getCutoffDistance(), hippoDirectTablePoints, directTables, correctionTables);
        hippoEspBn0EnergyTable.upload(directTables[0]);
        hippoEspBn1ScaleTable.upload(directTables[1]);
        hippoEspBn2ScaleTable.upload(directTables[2]);
        hippoEspBn3ScaleTable.upload(directTables[3]);
        if (useHippoEspPackedDirectTable) {
            vector<mm_float4> packedTable(directTables[1].size());
            for (int i = 0; i < (int) packedTable.size(); i++)
                packedTable[i] = mm_float4(directTables[0][i], directTables[1][i], directTables[2][i], directTables[3][i]);
            hippoEspBn0123ScaleTable.upload(packedTable);
        }
        hippoEspBn4ScaleTable.upload(directTables[4]);
        hippoEspBn5ScaleTable.upload(directTables[5]);
        for (const vector<float>& table : directTables)
            compactTables.addFunction(hippoDirectTablePoints, [&](int i) { return table[i]; });
        hippoEspBn1CorrTable.upload(correctionTables[1]);
        hippoEspBn2CorrTable.upload(correctionTables[2]);
        hippoEspBn3CorrTable.upload(correctionTables[3]);
        hippoNearStaged = hippoNearRuntime::stage(cc, hippoNearEnabled, hippoDirectTablePoints, directTables[1], directTables[2]);
        hippoEspCoeffsHost.reset(new hippopswf::EspCoefficients(hippoEspCoeffs));
    }
    if (useEspDispersion) {
        // The 1/r^6 ESP mesh replaces dispersion PME (DPME_ALPHA = 0 also removes the DPME self term).
        dpmeAlpha = 0.0;
        // Keep the S6 split bandwidth and Fourier multiplier consistent.  The
        // plain PSWF uses the Coulomb order.
        espDispCoeffs.reset(new hippopswf::EspCoefficients(
                hippopswf::build_periodic_hippo_dispersion_coefficients(ewaldErrorTolerance,
                        hippoD6Coeffs ? hippoD6Coeffs->P : periodicEspOrder)));
        if (hippoD6Coeffs)
            hippoD6C3::apply(*hippoD6Coeffs, *espDispCoeffs);
        else
            espDispWindow.reset(new EspDispersion::PswfWindow(espDispCoeffs->c_w));
        // Direct space: S6(s) and dS6/ds on s = r/rc in [0, 1] (two extra nodes for the linear lookup at s -> 1).
        const int tablePoints = hippoDirectTablePoints;
        if (hippoD6Coeffs) {
            // Preserve the kernel argument ABI; the active adapter reads FP64 scalar data.
            const vector<double>& payload = hippoD6C3::nearPayload(*hippoD6Coeffs);
            espDispS6Table.initialize<double>(cc, payload.size(), "espDispS6Table");
            espDispS6Table.upload(payload);
            if (hippoD6Coeffs->evaluator == "hermite") {
                compactTables.addFunction(tablePoints, [&](int i) {
                    const double s = i/(double) tablePoints;
                    return hippoD6C3::hermiteAt(*hippoD6Coeffs, s*s).first;
                });
                compactTables.addFunction(tablePoints, [&](int i) {
                    const double s = i/(double) tablePoints;
                    return 2*s*hippoD6C3::hermiteAt(*hippoD6Coeffs, s*s).second;
                });
            }
        }
        else {
            vector<mm_float2> s6Table(tablePoints+2);
            for (int i = 0; i < tablePoints+2; i++) {
                const double s = i/(double) tablePoints;
                s6Table[i] = mm_float2((float) EspDispersion::S6(*espDispWindow, s), (float) EspDispersion::dS6(*espDispWindow, s));
            }
            espDispS6Table.initialize<mm_float2>(cc, s6Table.size(), "espDispS6Table");
            espDispS6Table.upload(s6Table);
            compactTables.addFunction(tablePoints, [&](int i) { return EspDispersion::S6(*espDispWindow, i/(double) tablePoints); });
            compactTables.addFunction(tablePoints, [&](int i) { return EspDispersion::dS6(*espDispWindow, i/(double) tablePoints); });
        }
    }
    if (usePeriodic) {
        int nx, ny, nz;
        force.getPMEParameters(pmeAlpha, nx, ny, nz);
        if (useESPKernel) {
            if (pmeAlpha != 0 || nx != 0 || ny != 0 || nz != 0)
                throw OpenMMException("HippoNonbondedForce: explicit PME parameters cannot be used with the ESP reciprocal-space kernel");
            pmeAlpha = 0.0;
            const auto grid = (hippoC3Coeffs ? hippoC3Coeffs->mesh.fft :
                    selectPeriodicEspGrid(cc, system, hippoEspCoeffs, cutoff, {espNx, espNy, espNz}));
            gridSizeX = grid[0];
            gridSizeY = grid[1];
            gridSizeZ = grid[2];
        }
        else if (nx == 0 || pmeAlpha == 0) {
            NonbondedForce nb;
            nb.setEwaldErrorTolerance(force.getEwaldErrorTolerance());
            nb.setCutoffDistance(force.getCutoffDistance());
            NonbondedForceImpl::calcPMEParameters(system, nb, pmeAlpha, gridSizeX, gridSizeY, gridSizeZ, false);
            gridSizeX = cc.findLegalFFTDimension(gridSizeX);
            gridSizeY = cc.findLegalFFTDimension(gridSizeY);
            gridSizeZ = cc.findLegalFFTDimension(gridSizeZ);
        }
        else {
            gridSizeX = cc.findLegalFFTDimension(nx);
            gridSizeY = cc.findLegalFFTDimension(ny);
            gridSizeZ = cc.findLegalFFTDimension(nz);
        }
        force.getDPMEParameters(dpmeAlpha, nx, ny, nz);
        if (useEspDispersion) {
            if (dpmeAlpha != 0 || nx != 0 || ny != 0 || nz != 0)
                throw OpenMMException("HippoNonbondedForce: explicit dispersion PME parameters cannot be used with the ESP reciprocal-space kernel");
            dpmeAlpha = 0.0;
            const auto grid = (hippoD6Coeffs ? hippoD6Coeffs->mesh.fft :
                    selectPeriodicEspGrid(cc, system, *espDispCoeffs, cutoff,
                            {dispersionEspNx, dispersionEspNy, dispersionEspNz}));
            dispersionGridSizeX = grid[0];
            dispersionGridSizeY = grid[1];
            dispersionGridSizeZ = grid[2];
        }
        else if (nx == 0 || dpmeAlpha == 0) {
            NonbondedForce nb;
            nb.setEwaldErrorTolerance(force.getEwaldErrorTolerance());
            nb.setCutoffDistance(force.getCutoffDistance());
            NonbondedForceImpl::calcPMEParameters(system, nb, dpmeAlpha, dispersionGridSizeX, dispersionGridSizeY, dispersionGridSizeZ, true);
            dispersionGridSizeX = cc.findLegalFFTDimension(dispersionGridSizeX);
            dispersionGridSizeY = cc.findLegalFFTDimension(dispersionGridSizeY);
            dispersionGridSizeZ = cc.findLegalFFTDimension(dispersionGridSizeZ);
        }
        else {
            dispersionGridSizeX = cc.findLegalFFTDimension(nx);
            dispersionGridSizeY = cc.findLegalFFTDimension(ny);
            dispersionGridSizeZ = cc.findLegalFFTDimension(nz);
        }
        defines["EWALD_ALPHA"] = cc.doubleToString(pmeAlpha);
        defines["SQRT_PI"] = cc.doubleToString(sqrt(M_PI));
        defines["USE_EWALD"] = "";
        defines["USE_CUTOFF"] = "";
        defines["USE_PERIODIC"] = "";
        defines["CUTOFF_SQUARED"] = cc.doubleToString(force.getCutoffDistance()*force.getCutoffDistance());
    }
    if (hippoC3Coeffs && hippoNearCache::reportSettings())
        std::cerr << "HIPPO_C3_CONFIG " << hippoD6C3::coulombEvidence(
                hippoC3::evidence(*hippoC3Coeffs, getPrecisionName(cc)), hippoD6Coeffs) << std::endl;
    ComputeProgram program = cc.compileProgram(CommonAmoebaKernelSources::hippoMultipoles, defines);
    computeMomentsKernel = program->createKernel("computeLabFrameMoments");
    computeMomentsKernel->addArg(cc.getPosq());
    computeMomentsKernel->addArg(multipoleParticles);
    computeMomentsKernel->addArg(localDipoles);
    computeMomentsKernel->addArg(localQuadrupoles);
    computeMomentsKernel->addArg(labDipoles);
    computeMomentsKernel->addArg(labQuadrupoles[0]);
    computeMomentsKernel->addArg(labQuadrupoles[1]);
    computeMomentsKernel->addArg(labQuadrupoles[2]);
    computeMomentsKernel->addArg(labQuadrupoles[3]);
    computeMomentsKernel->addArg(labQuadrupoles[4]);
    recordInducedDipolesKernel = program->createKernel("recordInducedDipoles");
    recordInducedDipolesKernel->addArg(field);
    recordInducedDipolesKernel->addArg(inducedDipole);
    recordInducedDipolesKernel->addArg(polarizability);
    mapTorqueKernel = program->createKernel("mapTorqueToForce");
    mapTorqueKernel->addArg(cc.getLongForceBuffer());
    mapTorqueKernel->addArg(torque);
    mapTorqueKernel->addArg(cc.getPosq());
    mapTorqueKernel->addArg(multipoleParticles);
    program = cc.compileProgram(CommonAmoebaKernelSources::multipoleInducedField, defines);
    initExtrapolatedKernel = program->createKernel("initExtrapolatedDipoles");
    initExtrapolatedKernel->addArg(inducedDipole);
    initExtrapolatedKernel->addArg(extrapolatedDipole);
    iterateExtrapolatedKernel = program->createKernel("iterateExtrapolatedDipoles");
    iterateExtrapolatedKernel->addArg();
    iterateExtrapolatedKernel->addArg(inducedDipole);
    iterateExtrapolatedKernel->addArg(extrapolatedDipole);
    iterateExtrapolatedKernel->addArg(inducedField);
    iterateExtrapolatedKernel->addArg(polarizability);
    computeExtrapolatedKernel = program->createKernel("computeExtrapolatedDipoles");
    computeExtrapolatedKernel->addArg(inducedDipole);
    computeExtrapolatedKernel->addArg(extrapolatedDipole);
    polarizationEnergyKernel = program->createKernel("computePolarizationEnergy");
    polarizationEnergyKernel->addArg(cc.getEnergyBuffer());
    polarizationEnergyKernel->addArg(inducedDipole);
    polarizationEnergyKernel->addArg(extrapolatedDipole);
    polarizationEnergyKernel->addArg(polarizability);

    // Set up PME.

    if (usePeriodic)
        initializeReciprocalSpace();

    // Add the interaction to the default nonbonded kernel.

    NonbondedUtilities& nb = cc.getNonbondedUtilities();
    map<string, string> kernelReplacements;
    kernelReplacements["USE_HIPPO_ESP"] = (useESPKernel ? "1" : "0");
    kernelReplacements["HIPPO_ESP_PACKED_BN0123_TABLE"] = (useHippoEspPackedDirectTable ? "1" : "0");
    kernelReplacements["ESP_REAL_NUM_TABLE_POINTS"] = cc.intToString(hippoDirectTablePoints);
    kernelReplacements["ESP_REAL_INV_DX"] = cc.doubleToString((double) hippoDirectTablePoints/cutoff);
    kernelReplacements["USE_HIPPO_ESP_DISPERSION"] = (useEspDispersion ? "1" : "0");
    kernelReplacements["ESP_DISP_NUM_TABLE_POINTS"] = cc.intToString(hippoDirectTablePoints);
    const string interactionHeader = prepareDampingSource(
            hippoD6C3::nearHeader(hippoC3::nearHeader(CommonAmoebaKernelSources::hippoInteractionHeader, hippoC3Coeffs), hippoD6Coeffs, useBlackwellStandardEsp));
    string compactNonbonded, compactPairInteraction;
    useCompactPairs = (usePeriodic && getCompactKernelSource(compactInfrastructure, compactFieldSource, compactNonbonded, compactPairInteraction) &&
                       nb.requestInteractionMasks());
    if (useCompactPairs && useESPKernel && (!hippoC3Coeffs || hippoC3Coeffs->nearMode == "table") &&
            compactTables.getNumFunctions() == (useEspDispersion ? 8 : 6)) {
        compactTables.initialize(cc, compactTables.getNumFunctions(), "compactTables");
        compactTables.upload();
    }
    if (!useCompactPairs) {
        nb.setKernelSource(cc.replaceStrings(interactionHeader+CommonAmoebaKernelSources::hippoNonbonded, kernelReplacements));
        nb.addArgument(ComputeParameterInfo(torque, "torqueBuffers", "mm_ulong", 1, false));
        nb.addArgument(ComputeParameterInfo(extrapolatedDipole, "extrapolatedDipole", "real", 1));
        if (useESPKernel) {
            if (useHippoEspPackedDirectTable)
                nb.addArgument(ComputeParameterInfo(hippoEspBn0123ScaleTable, "espBn0123ScaleTable", "float4", 1));
            else {
                nb.addArgument(ComputeParameterInfo(hippoEspBn0EnergyTable, "espBn0EnergyTable", "float", 1));
                nb.addArgument(ComputeParameterInfo(hippoEspBn1ScaleTable, "espBn1ScaleTable", "float", 1));
                nb.addArgument(ComputeParameterInfo(hippoEspBn2ScaleTable, "espBn2ScaleTable", "float", 1));
                nb.addArgument(ComputeParameterInfo(hippoEspBn3ScaleTable, "espBn3ScaleTable", "float", 1));
            }
            nb.addArgument(ComputeParameterInfo(hippoEspBn4ScaleTable, "espBn4ScaleTable", "float", 1));
            nb.addArgument(ComputeParameterInfo(hippoEspBn5ScaleTable, "espBn5ScaleTable", "float", 1));
        }
        if (useEspDispersion)
            nb.addArgument(ComputeParameterInfo(espDispS6Table, "espDispS6Table", "float2", 1));
        nb.addParameter(ComputeParameterInfo(coreCharge, "coreCharge", "real", 1));
        nb.addParameter(ComputeParameterInfo(valenceCharge, "valenceCharge", "real", 1));
        nb.addParameter(ComputeParameterInfo(alpha, "alpha", "real", 1));
        nb.addParameter(ComputeParameterInfo(epsilon, "epsilon", "real", 1));
        nb.addParameter(ComputeParameterInfo(damping, "damping", "real", 1));
        nb.addParameter(ComputeParameterInfo(c6, "c6", "real", 1));
        nb.addParameter(ComputeParameterInfo(pauliK, "pauliK", "real", 1));
        nb.addParameter(ComputeParameterInfo(pauliQ, "pauliQ", "real", 1));
        nb.addParameter(ComputeParameterInfo(pauliAlpha, "pauliAlpha", "real", 1));
        nb.addParameter(ComputeParameterInfo(labDipoles,"dipole", "real", 3));
        nb.addParameter(ComputeParameterInfo(inducedDipole, "inducedDipole", "real", 3));
        nb.addParameter(ComputeParameterInfo(labQuadrupoles[0], "qXX", "real", 1));
        nb.addParameter(ComputeParameterInfo(labQuadrupoles[1], "qXY", "real", 1));
        nb.addParameter(ComputeParameterInfo(labQuadrupoles[2], "qXZ", "real", 1));
        nb.addParameter(ComputeParameterInfo(labQuadrupoles[3], "qYY", "real", 1));
        nb.addParameter(ComputeParameterInfo(labQuadrupoles[4], "qYZ", "real", 1));
    }
    map<string, string> replacements;
    replacements["ENERGY_SCALE_FACTOR"] = cc.doubleToString(ONE_4PI_EPS0);
    replacements["SWITCH_CUTOFF"] = cc.doubleToString(force.getSwitchingDistance());
    replacements["SWITCH_C3"] = cc.doubleToString(10/pow(force.getSwitchingDistance()-force.getCutoffDistance(), 3.0));
    replacements["SWITCH_C4"] = cc.doubleToString(15/pow(force.getSwitchingDistance()-force.getCutoffDistance(), 4.0));
    replacements["SWITCH_C5"] = cc.doubleToString(6/pow(force.getSwitchingDistance()-force.getCutoffDistance(), 5.0));
    replacements["MAX_EXTRAPOLATION_ORDER"] = cc.intToString(maxExtrapolationOrder);
    replacements["EXTRAPOLATION_COEFFICIENTS_SUM"] = coefficients.str();
    replacements["USE_EWALD"] = (usePeriodic ? "1" : "0");
    replacements["USE_HIPPO_ESP"] = (useESPKernel ? "1" : "0");
    replacements["HIPPO_ESP_PACKED_BN0123_TABLE"] = (useHippoEspPackedDirectTable ? "1" : "0");
    replacements["PME_ALPHA"] = (usePeriodic ? cc.doubleToString(pmeAlpha) : "0");
    replacements["DPME_ALPHA"] = (usePeriodic ? cc.doubleToString(dpmeAlpha) : "0");
    replacements["SQRT_PI"] = cc.doubleToString(sqrt(M_PI));
    replacements["ESP_REAL_NUM_TABLE_POINTS"] = cc.intToString(hippoDirectTablePoints);
    replacements["ESP_REAL_INV_DX"] = cc.doubleToString((double) hippoDirectTablePoints/cutoff);
    // 1/r^6 ESP dispersion: direct part of the split, E = -c6i c6j [s f^2/r^6 - S6(r/rc)/rc^6] (r < rc).
    replacements["USE_HIPPO_ESP_DISPERSION"] = (useEspDispersion ? "1" : "0");
    replacements["ESP_DISP_NUM_TABLE_POINTS"] = cc.intToString(hippoDirectTablePoints);
    replacements["ESP_DISP_INV_RC6"] = cc.doubleToString(pow(cutoff, -6.0));
    replacements["ESP_DISP_INV_RC7"] = cc.doubleToString(pow(cutoff, -7.0));
    replacements["ESP_DISP_INV_RC"] = cc.doubleToString(1.0/cutoff);
    // Only active pairs need the local multipole rotations and damping functions.
    // The calling kernels initialize pair force, torques, and energy to zero.
    const string activePair = usePeriodic ? "!isExcluded && r2 < CUTOFF_SQUARED" : "!isExcluded";
    string interactionSource = "if ("+activePair+") {\n"+
            cc.replaceStrings(hippoC3::interactionSource(CommonAmoebaKernelSources::hippoInteraction, hippoC3Coeffs), replacements)+"\n}\n";
    if (useCompactPairs) {
        // The pair interactions are computed at the end of execute().  Registering an interaction without any source code
        // still builds the neighbor list.

        nb.addInteraction(usePeriodic, usePeriodic, true, force.getCutoffDistance(), exclusions, "", force.getForceGroup());
        map<string, string> compactReplacements = kernelReplacements;
        compactReplacements["COMPUTE_INTERACTION"] = cc.replaceStrings(hippoC3::interactionSource(compactPairInteraction, hippoC3Coeffs), replacements);
        compactNonbondedSource = cc.replaceStrings(interactionHeader+compactInfrastructure+compactNonbonded, compactReplacements);
    }
    else
        nb.addInteraction(usePeriodic, usePeriodic, true, force.getCutoffDistance(), exclusions, interactionSource, force.getForceGroup());
    nb.setUsePadding(false);

    // Create the kernel for computing exceptions.

    if (exceptionAtoms.isInitialized()) {
        replacements["COMPUTE_INTERACTION"] = interactionSource;
        string exceptionsSrc = interactionHeader+CommonAmoebaKernelSources::hippoNonbondedExceptions;
        exceptionsSrc = cc.replaceStrings(exceptionsSrc, replacements);
        defines["NUM_EXCEPTIONS"] = cc.intToString(exceptionAtoms.getSize());
        defines["USE_HIPPO_ESP"] = (useESPKernel ? "1" : "0");
        program = cc.compileProgram(exceptionsSrc, defines);
        computeExceptionsKernel = program->createKernel("computeNonbondedExceptions");
        computeExceptionsKernel->addArg(cc.getLongForceBuffer());
        computeExceptionsKernel->addArg(cc.getEnergyBuffer());
        computeExceptionsKernel->addArg(torque);
        computeExceptionsKernel->addArg(cc.getPosq());
        computeExceptionsKernel->addArg(exceptionAtoms);
        computeExceptionsKernel->addArg(exceptionScales[0]);
        computeExceptionsKernel->addArg(exceptionScales[1]);
        computeExceptionsKernel->addArg(exceptionScales[2]);
        computeExceptionsKernel->addArg(exceptionScales[3]);
        computeExceptionsKernel->addArg(exceptionScales[4]);
        computeExceptionsKernel->addArg(exceptionScales[5]);
        computeExceptionsKernel->addArg(coreCharge);
        computeExceptionsKernel->addArg(valenceCharge);
        computeExceptionsKernel->addArg(alpha);
        computeExceptionsKernel->addArg(epsilon);
        computeExceptionsKernel->addArg(damping);
        computeExceptionsKernel->addArg(c6);
        computeExceptionsKernel->addArg(pauliK);
        computeExceptionsKernel->addArg(pauliQ);
        computeExceptionsKernel->addArg(pauliAlpha);
        computeExceptionsKernel->addArg(labDipoles);
        computeExceptionsKernel->addArg(inducedDipole);
        computeExceptionsKernel->addArg(labQuadrupoles[0]);
        computeExceptionsKernel->addArg(labQuadrupoles[1]);
        computeExceptionsKernel->addArg(labQuadrupoles[2]);
        computeExceptionsKernel->addArg(labQuadrupoles[3]);
        computeExceptionsKernel->addArg(labQuadrupoles[4]);
        computeExceptionsKernel->addArg(extrapolatedDipole);
        if (useESPKernel) {
            if (useHippoEspPackedDirectTable)
                computeExceptionsKernel->addArg(hippoEspBn0123ScaleTable);
            else {
                computeExceptionsKernel->addArg(hippoEspBn0EnergyTable);
                computeExceptionsKernel->addArg(hippoEspBn1ScaleTable);
                computeExceptionsKernel->addArg(hippoEspBn2ScaleTable);
                computeExceptionsKernel->addArg(hippoEspBn3ScaleTable);
            }
            computeExceptionsKernel->addArg(hippoEspBn4ScaleTable);
            computeExceptionsKernel->addArg(hippoEspBn5ScaleTable);
        }
        if (useEspDispersion)
            computeExceptionsKernel->addArg(espDispS6Table);
        if (nb.getUseCutoff())
            for (int i = 0; i < 5; i++)
                computeExceptionsKernel->addArg();
    }
    cc.addForce(new ForceInfo(force));
    cc.addPostComputation(new TorquePostComputation(*this));
    fieldThreadBlockSize = max(32, cc.getNonbondedUtilities().getForceThreadBlockSize());
    const std::string hippoNearTableEvidence = hippoNearRuntime::evidence(hippoNearStaged, hippoDirectTablePoints);
    hippoNearRuntime::publish(this, hippoNearStaged);
    if (hippoNearStaged && hippoNearCache::reportSettings())
        std::cerr << "HIPPO_NEAR_OPT_TABLE " << hippoNearTableEvidence << std::endl;
}

void CommonCalcHippoNonbondedForceKernel::initializeReciprocalSpace() {
    const auto hippoC3Coeffs = hippoC3::get(this);
    const bool haveHippoEspCoeffs = (hippoEspCoeffsHost != NULL);
    const hippopswf::EspCoefficients noHippoEspCoeffs = hippopswf::EspCoefficients();
    const hippopswf::EspCoefficients& hippoEspCoeffs = (haveHippoEspCoeffs ? *hippoEspCoeffsHost : noHippoEspCoeffs);
    const int elementSize = (cc.getUseDoublePrecision() ? sizeof(double) : sizeof(float));
    ComputeProgram program;
    string brickSource;
    GridBricks::Window window;
    window.order = hippoEspOrder;
    window.coefficients = {hippoEspCoeffs.spread_coeffs, hippoEspCoeffs.spread_der_coeffs, hippoEspCoeffs.spread_der2_coeffs, hippoEspCoeffs.spread_der3_coeffs};
    window.centered = (hippoC3Coeffs != nullptr);
    window.subcells = (hippoC3Coeffs ? hippoC3Coeffs->subcells : 1);
    const bool useGridBricks = (useESPKernel && useHippoEspWindowGather && !useFixedPointChargeSpreading() && cc.getNumContexts() == 1 &&
            GridBricks::supportsGrid(window.order, 1, gridSizeX, gridSizeY, gridSizeZ) &&
            getGridBrickKernelSource(brickSource, dispersionBrickSource, gridConvolutionSource));
    if (useGridBricks)
        useHippoEspGeometryCache = useHippoEspCachedSpread = false;

    // Create required data structures.

    int gridElements = gridSizeX*gridSizeY*gridSizeZ;
    if (useDispersionPme)
        gridElements = max(gridElements, dispersionGridSizeX*dispersionGridSizeY*dispersionGridSizeZ);
    if (useESPKernel) {
        pmeGrid1.initialize(cc, gridElements, 2*elementSize, "pmeGrid1");
        pmeGrid2.initialize(cc, gridElements, 2*elementSize, "pmeGrid2");
    }
    else {
        pmeGrid1.initialize(cc, gridElements, elementSize, "pmeGrid1");
        pmeGrid2.initialize(cc, gridElements, 2*elementSize, "pmeGrid2");
    }
    if (useFixedPointChargeSpreading()) {
        pmeGridLong.initialize(cc, 2*gridElements, sizeof(long long), "pmeGridLong");
        cc.addAutoclearBuffer(pmeGridLong);
    }
    else if (!useGridBricks)
        cc.addAutoclearBuffer(pmeGrid1);
    if (useESPKernel) {
        hippoEspInvModuliX.initialize(cc, gridSizeX, elementSize, "hippoEspInvModuliX");
        hippoEspInvModuliY.initialize(cc, gridSizeY, elementSize, "hippoEspInvModuliY");
        hippoEspInvModuliZ.initialize(cc, gridSizeZ, elementSize, "hippoEspInvModuliZ");
        hippoEspSpreadCoeffs.initialize(cc, hippoEspCoeffs.spread_coeffs.size(), elementSize, "hippoEspSpreadCoeffs");
        hippoEspSpreadDerCoeffs.initialize(cc, hippoEspCoeffs.spread_der_coeffs.size(), elementSize, "hippoEspSpreadDerCoeffs");
        hippoEspSpreadDer2Coeffs.initialize(cc, hippoEspCoeffs.spread_der2_coeffs.size(), elementSize, "hippoEspSpreadDer2Coeffs");
        hippoEspSpreadDer3Coeffs.initialize(cc, hippoEspCoeffs.spread_der3_coeffs.size(), elementSize, "hippoEspSpreadDer3Coeffs");
        hippoEspSplitChebCoeffs.initialize(cc, hippoEspSplitChebOrder, elementSize, "hippoEspSplitChebCoeffs");
        if (useHippoEspGeometryCache) {
            hippoEspCachedGatherAtomsPerBlock = getHippoEspCachedGatherAtomsPerBlock(numParticles, hippoEspOrder,
                    cc.getNumThreadBlocks(), cc.getMaxThreadBlockSize(), cc.getSIMDWidth());
            if (useHippoEspCachedSpread) {
                const int threadsPerAtom = (hippoEspOrder == 5 ? 32 : hippoEspOrder);
                hippoEspCachedSpreadAtomsPerBlock = min(32, cc.getMaxThreadBlockSize()/threadsPerAtom);
                hippoEspCachedSpreadBlockSize = threadsPerAtom*hippoEspCachedSpreadAtomsPerBlock;
                useHippoEspCachedSpread = (hippoEspCachedSpreadAtomsPerBlock > 0);
            }
            // Keep cache allocation bounded and fall back to exact packed recovery as a unit.
            const size_t maxCacheBytes = 384*1024*1024;
            const int numThetaArrays = (useHippoEspCachedSpread ? 6 : 3);
            const size_t bytesPerAtom = sizeof(mm_int4)+numThetaArrays*hippoEspOrder*elementSize;
            useHippoEspGeometryCache = ((size_t) numParticles <= maxCacheBytes/bytesPerAtom);
            if (useHippoEspGeometryCache) {
                hippoEspGridIndexCache.initialize<mm_int4>(cc, numParticles, "hippoEspGridIndexCache");
                hippoEspThetaCache1.initialize(cc, numParticles*hippoEspOrder, elementSize, "hippoEspThetaCache1");
                hippoEspThetaCache2.initialize(cc, numParticles*hippoEspOrder, elementSize, "hippoEspThetaCache2");
                hippoEspThetaCache3.initialize(cc, numParticles*hippoEspOrder, elementSize, "hippoEspThetaCache3");
                if (useHippoEspCachedSpread) {
                    hippoEspThetaDerCache1.initialize(cc, numParticles*hippoEspOrder, elementSize, "hippoEspThetaDerCache1");
                    hippoEspThetaDerCache2.initialize(cc, numParticles*hippoEspOrder, elementSize, "hippoEspThetaDerCache2");
                    hippoEspThetaDerCache3.initialize(cc, numParticles*hippoEspOrder, elementSize, "hippoEspThetaDerCache3");
                }
            }
            else
                useHippoEspCachedSpread = false;
        }
    }
    else {
        pmeBsplineModuliX.initialize(cc, gridSizeX, elementSize, "pmeBsplineModuliX");
        pmeBsplineModuliY.initialize(cc, gridSizeY, elementSize, "pmeBsplineModuliY");
        pmeBsplineModuliZ.initialize(cc, gridSizeZ, elementSize, "pmeBsplineModuliZ");
    }
    if (useDispersionPme) {
        dpmeBsplineModuliX.initialize(cc, dispersionGridSizeX, elementSize, "dpmeBsplineModuliX");
        dpmeBsplineModuliY.initialize(cc, dispersionGridSizeY, elementSize, "dpmeBsplineModuliY");
        dpmeBsplineModuliZ.initialize(cc, dispersionGridSizeZ, elementSize, "dpmeBsplineModuliZ");
    }
    pmePhi.initialize(cc, 20*numParticles, elementSize, "pmePhi");
    pmePhidp.initialize(cc, 20*numParticles, elementSize, "pmePhidp");
    pmeCphi.initialize(cc, 10*numParticles, elementSize, "pmeCphi");
    if (useESPKernel && !useHippoEspWindowGather)
        pmeGrid3.initialize(cc, gridSizeX*gridSizeY*gridSizeZ, 2*elementSize, "hippoEspPmeGrid3");
    pmeAtomGridIndex.initialize<mm_int2>(cc, numParticles, "pmeAtomGridIndex");
    // HIPPO PME and HIPPO ESP with the window gather use a real grid and real-to-complex FFTs; the ESP Fourier recovery
    // needs a full complex grid.
    const bool useGridConvolution = (useGridBricks && GridConvolution::supportsSize(gridSizeX) &&
            GridConvolution::supportsSize(gridSizeY) && GridConvolution::supportsSize(gridSizeZ));
    if (!useGridConvolution)
        fft = cc.createFFT(gridSizeX, gridSizeY, gridSizeZ, !useESPKernel || useHippoEspWindowGather);
    if (useDispersionPme)
        dfft = cc.createFFT(dispersionGridSizeX, dispersionGridSizeY, dispersionGridSizeZ, true);

    // Create the PME kernels.

    map<string, string> pmeDefines;
    pmeDefines["HIPPO"] = "1";
    pmeDefines["EWALD_ALPHA"] = cc.doubleToString(pmeAlpha);
    if (useESPKernel) {
        if (!haveHippoEspCoeffs)
            throw OpenMMException("Internal error: ESP coefficients were not initialized for HIPPO ESP reciprocal path.");
        const double espSelfQuadDiagEnergyScale = -hippoEspCoeffs.quadrupole_far_field_B0/pow(cutoff, 5);
        const double espSelfQuadDiagFieldScale = -2.0*hippoEspCoeffs.quadrupole_far_field_B0/pow(cutoff, 5);
        const double espSelfQuadMixedEnergyScale = espSelfQuadDiagEnergyScale;
        const double espSelfQuadMixedFieldScale = espSelfQuadDiagFieldScale;
        pmeDefines["USE_HIPPO_ESP"] = "1";
        if (hippoC3Coeffs) {
            pmeDefines["HIPPO_C3_CENTERED_HORNER"] = "1";
            if (hippoC3Coeffs->subcells > 1)
                pmeDefines["HIPPO_C3_SUBCELLS"] = cc.intToString(hippoC3Coeffs->subcells);
        }
        pmeDefines["ESP_POLY_ORDER"] = cc.intToString(hippoEspSpreadPolyOrder);
        pmeDefines["ESP_DER_POLY_ORDER"] = cc.intToString(hippoEspSpreadDerPolyOrder);
        pmeDefines["ESP_DER2_POLY_ORDER"] = cc.intToString(hippoEspSpreadDer2PolyOrder);
        pmeDefines["ESP_ORDER"] = cc.intToString(hippoEspOrder);
        pmeDefines["ESP_DER3_POLY_ORDER"] = cc.intToString(hippoEspSpreadDer3PolyOrder);
        if (useHippoEspWindowGather)
            pmeDefines["HIPPO_ESP_REAL_GRID"] = "1";
        pmeDefines["ESP_CHEB_ORDER"] = cc.intToString(hippoEspSplitChebOrder);
        pmeDefines["ESP_ARG_SCALE"] = cc.doubleToString(hippoEspArgScale);
        pmeDefines["ESP_SELF_CHARGE_SCALE"] = cc.doubleToString(hippoEspCoeffs.psi0/(2.0*hippoEspCoeffs.c0*cutoff));
        pmeDefines["ESP_SELF_DIPOLE_FIELD_SCALE"] = cc.doubleToString(-hippoEspCoeffs.dipole_far_field_A0/pow(cutoff, 3));
        pmeDefines["ESP_SELF_DIPOLE_ENERGY_SCALE"] = cc.doubleToString(0.5*hippoEspCoeffs.dipole_far_field_A0/pow(cutoff, 3));
        pmeDefines["ESP_SELF_QUAD_DIAG_ENERGY_SCALE"] = cc.doubleToString(espSelfQuadDiagEnergyScale);
        pmeDefines["ESP_SELF_QUAD_MIXED_ENERGY_SCALE"] = cc.doubleToString(espSelfQuadMixedEnergyScale);
        pmeDefines["ESP_SELF_QUAD_DIAG_FIELD_SCALE"] = cc.doubleToString(espSelfQuadDiagFieldScale);
        pmeDefines["ESP_SELF_QUAD_MIXED_FIELD_SCALE"] = cc.doubleToString(espSelfQuadMixedFieldScale);
        if (useHippoEspGeometryCache)
            pmeDefines["HIPPO_ESP_CACHED_GATHER_ATOMS_PER_BLOCK"] = cc.intToString(hippoEspCachedGatherAtomsPerBlock);
        if (useHippoEspCachedSpread) {
            pmeDefines["HIPPO_ESP_CACHE_DERIVATIVES"] = "1";
            pmeDefines["HIPPO_ESP_CACHED_SPREAD_ATOMS_PER_BLOCK"] = cc.intToString(hippoEspCachedSpreadAtomsPerBlock);
            pmeDefines["HIPPO_ESP_CACHED_SPREAD_THREADS_PER_ATOM"] = cc.intToString(hippoEspCachedSpreadBlockSize/hippoEspCachedSpreadAtomsPerBlock);
        }
    }
    pmeDefines["DISPERSION_EWALD_ALPHA"] = cc.doubleToString(dpmeAlpha);
    pmeDefines["PME_ORDER"] = cc.intToString(useESPKernel ? hippoEspOrder : PmeOrder);
    pmeDefines["NUM_ATOMS"] = cc.intToString(numParticles);
    pmeDefines["PADDED_NUM_ATOMS"] = cc.intToString(cc.getPaddedNumAtoms());
    pmeDefines["NUM_INDICES"] = "0";
    pmeDefines["EPSILON_FACTOR"] = cc.doubleToString(ONE_4PI_EPS0);
    pmeDefines["GRID_SIZE_X"] = cc.intToString(gridSizeX);
    pmeDefines["GRID_SIZE_Y"] = cc.intToString(gridSizeY);
    pmeDefines["GRID_SIZE_Z"] = cc.intToString(gridSizeZ);
    pmeDefines["M_PI"] = cc.doubleToString(M_PI);
    pmeDefines["SQRT_PI"] = cc.doubleToString(sqrt(M_PI));
    pmeDefines["EXTRAPOLATION_COEFFICIENTS_SUM"] = extrapolationCoefficientsSum;
    pmeDefines["MAX_EXTRAPOLATION_ORDER"] = cc.intToString(maxExtrapolationOrder);
    if (useFixedPointChargeSpreading())
        pmeDefines["USE_FIXED_POINT_CHARGE_SPREADING"] = "";
    const bool cooperativeFixedSpread = useCooperativeFixedSpread(this, useHippoEspCachedSpread);
    if (cooperativeFixedSpread)
        pmeDefines["HIPPO_ESP_FIXED_SPREAD_ATOMS_PER_BLOCK"] = cc.intToString(
                cooperativeFixedSpreadAtomsPerBlock(hippoEspCachedSpreadAtomsPerBlock, hippoEspCachedSpreadBlockSize));
    const string pmeSource = hippoC3::pmeSource(CommonAmoebaKernelSources::hippoPme, hippoC3Coeffs)+
            (cooperativeFixedSpread ? CommonAmoebaKernelSources::hippoEspSpread : string());
    program = cc.compileProgram(pmeSource, pmeDefines);
    pmeTransformMultipolesKernel = program->createKernel("transformMultipolesToFractionalCoordinates");
    pmeTransformMultipolesKernel->addArg(labDipoles);
    pmeTransformMultipolesKernel->addArg(labQuadrupoles[0]);
    pmeTransformMultipolesKernel->addArg(labQuadrupoles[1]);
    pmeTransformMultipolesKernel->addArg(labQuadrupoles[2]);
    pmeTransformMultipolesKernel->addArg(labQuadrupoles[3]);
    pmeTransformMultipolesKernel->addArg(labQuadrupoles[4]);
    pmeTransformMultipolesKernel->addArg(fracDipoles);
    pmeTransformMultipolesKernel->addArg(fracQuadrupoles);
    for (int i = 0; i < 3; i++)
        pmeTransformMultipolesKernel->addArg();
    pmeTransformPotentialKernel = program->createKernel("transformPotentialToCartesianCoordinates");
    pmeTransformPotentialKernel->addArg();
    pmeTransformPotentialKernel->addArg(pmeCphi);
    for (int i = 0; i < 3; i++)
        pmeTransformPotentialKernel->addArg();
    pmeSpreadFixedMultipolesKernel = program->createKernel(cooperativeFixedSpread ? "gridSpreadFixedMultipolesCooperative" : "gridSpreadFixedMultipoles");
    pmeSpreadFixedMultipolesKernel->addArg(cc.getPosq());
    pmeSpreadFixedMultipolesKernel->addArg(fracDipoles);
    pmeSpreadFixedMultipolesKernel->addArg(fracQuadrupoles);
    if (useFixedPointChargeSpreading())
        pmeSpreadFixedMultipolesKernel->addArg(pmeGridLong);
    else
        pmeSpreadFixedMultipolesKernel->addArg(pmeGrid1);
    pmeSpreadFixedMultipolesKernel->addArg(coreCharge);
    pmeSpreadFixedMultipolesKernel->addArg(valenceCharge);
    for (int i = 0; i < 6; i++)
        pmeSpreadFixedMultipolesKernel->addArg();
    if (useESPKernel) {
        pmeSpreadFixedMultipolesKernel->addArg(hippoEspSpreadCoeffs);
        pmeSpreadFixedMultipolesKernel->addArg(hippoEspSpreadDerCoeffs);
        pmeSpreadFixedMultipolesKernel->addArg(hippoEspSpreadDer2Coeffs);
        pmeSpreadFixedMultipolesKernel->addArg(hippoEspSpreadDer3Coeffs);
    }
    pmeSpreadFixedMultipolesKernel->addArg(0);
    pmeSpreadFixedMultipolesKernel->addArg(numParticles);
    pmeSpreadInducedDipolesKernel = program->createKernel("gridSpreadInducedDipoles");
    pmeSpreadInducedDipolesKernel->addArg(cc.getPosq());
    pmeSpreadInducedDipolesKernel->addArg(inducedDipole);
    if (useFixedPointChargeSpreading())
        pmeSpreadInducedDipolesKernel->addArg(pmeGridLong);
    else
        pmeSpreadInducedDipolesKernel->addArg(pmeGrid1);
    for (int i = 0; i < 6; i++)
        pmeSpreadInducedDipolesKernel->addArg();
    if (useESPKernel) {
        pmeSpreadInducedDipolesKernel->addArg(hippoEspSpreadCoeffs);
        pmeSpreadInducedDipolesKernel->addArg(hippoEspSpreadDerCoeffs);
    }
    pmeSpreadInducedDipolesKernel->addArg(0);
    pmeSpreadInducedDipolesKernel->addArg(numParticles);
    if (useESPKernel) {
        if (useHippoEspCachedSpread) {
            pmeSpreadInducedDipolesCachedKernel = program->createKernel("gridSpreadInducedDipolesCachedHippo");
            pmeSpreadInducedDipolesCachedKernel->addArg(inducedDipole);
            pmeSpreadInducedDipolesCachedKernel->addArg(hippoEspGridIndexCache);
            pmeSpreadInducedDipolesCachedKernel->addArg(hippoEspThetaCache1);
            pmeSpreadInducedDipolesCachedKernel->addArg(hippoEspThetaCache2);
            pmeSpreadInducedDipolesCachedKernel->addArg(hippoEspThetaCache3);
            pmeSpreadInducedDipolesCachedKernel->addArg(hippoEspThetaDerCache1);
            pmeSpreadInducedDipolesCachedKernel->addArg(hippoEspThetaDerCache2);
            pmeSpreadInducedDipolesCachedKernel->addArg(hippoEspThetaDerCache3);
            if (useFixedPointChargeSpreading())
                pmeSpreadInducedDipolesCachedKernel->addArg(pmeGridLong);
            else
                pmeSpreadInducedDipolesCachedKernel->addArg(pmeGrid1);
            for (int i = 0; i < 3; i++)
                pmeSpreadInducedDipolesCachedKernel->addArg();
        }
    }
    if (useFixedPointChargeSpreading()) {
        pmeFinishSpreadChargeKernel = program->createKernel("finishSpreadCharge");
        pmeFinishSpreadChargeKernel->addArg(pmeGridLong);
        pmeFinishSpreadChargeKernel->addArg(pmeGrid1);
    }
    pmeConvolutionKernel = program->createKernel("reciprocalConvolution");
    pmeConvolutionKernel->addArg(pmeGrid2);
    if (!useESPKernel) {
        pmeConvolutionKernel->addArg(pmeBsplineModuliX);
        pmeConvolutionKernel->addArg(pmeBsplineModuliY);
        pmeConvolutionKernel->addArg(pmeBsplineModuliZ);
    }
    for (int i = 0; i < 4; i++)
        pmeConvolutionKernel->addArg();
    if (useESPKernel) {
        pmeConvolutionKernel->addArg(hippoEspInvModuliX);
        pmeConvolutionKernel->addArg(hippoEspInvModuliY);
        pmeConvolutionKernel->addArg(hippoEspInvModuliZ);
        pmeConvolutionKernel->addArg(hippoEspSplitChebCoeffs);
    }
    if (useESPKernel) {
        espCopyGridKernel = program->createKernel("copyComplexGrid");
        espCopyGridKernel->addArg();
        espCopyGridKernel->addArg();
        espApplyDerivativeKernel = program->createKernel("applyFractionalDerivativeToGrid");
        for (int i = 0; i < 4; i++)
            espApplyDerivativeKernel->addArg();
        espInterpolatePhiComponentKernel = program->createKernel("interpolateGridToPhiComponent");
        espInterpolatePhiComponentKernel->addArg();
        espInterpolatePhiComponentKernel->addArg(pmePhi);
        espInterpolatePhiComponentKernel->addArg();
        espInterpolatePhiComponentKernel->addArg(cc.getPosq());
        for (int i = 0; i < 6; i++)
            espInterpolatePhiComponentKernel->addArg();
        espInterpolatePhiComponentKernel->addArg(hippoEspSpreadCoeffs);
        if (useHippoEspWindowGather) {
            espInterpolateWindowDerivativesKernel = program->createKernel("interpolateGridToPhiWindowDerivatives");
            espInterpolateWindowDerivativesKernel->addArg(pmeGrid1);
            espInterpolateWindowDerivativesKernel->addArg(pmePhi);
            espInterpolateWindowDerivativesKernel->addArg(20);
            espInterpolateWindowDerivativesKernel->addArg(cc.getPosq());
            for (int i = 0; i < 6; i++)
                espInterpolateWindowDerivativesKernel->addArg();
            espInterpolateWindowDerivativesKernel->addArg(hippoEspSpreadCoeffs);
            espInterpolateWindowDerivativesKernel->addArg(hippoEspSpreadDerCoeffs);
            espInterpolateWindowDerivativesKernel->addArg(hippoEspSpreadDer2Coeffs);
            espInterpolateWindowDerivativesKernel->addArg(hippoEspSpreadDer3Coeffs);
        }
        if (useHippoEspPackedRecovery) {
            espPrepareDerivativePairKernel = program->createKernel("prepareFractionalDerivativePair");
            for (int i = 0; i < 8; i++)
                espPrepareDerivativePairKernel->addArg();
            espInterpolatePhiPairKernel = program->createKernel("interpolateGridToPhiPair");
            espInterpolatePhiPairKernel->addArg();
            espInterpolatePhiPairKernel->addArg(pmePhi);
            espInterpolatePhiPairKernel->addArg();
            espInterpolatePhiPairKernel->addArg();
            espInterpolatePhiPairKernel->addArg(cc.getPosq());
            for (int i = 0; i < 6; i++)
                espInterpolatePhiPairKernel->addArg();
            espInterpolatePhiPairKernel->addArg(hippoEspSpreadCoeffs);
            if (useHippoEspGeometryCache) {
                hippoEspUpdateGeometryCacheKernel = program->createKernel("updateHippoEspReciprocalGeometryCache");
                hippoEspUpdateGeometryCacheKernel->addArg(cc.getPosq());
                hippoEspUpdateGeometryCacheKernel->addArg(hippoEspGridIndexCache);
                hippoEspUpdateGeometryCacheKernel->addArg(hippoEspThetaCache1);
                hippoEspUpdateGeometryCacheKernel->addArg(hippoEspThetaCache2);
                hippoEspUpdateGeometryCacheKernel->addArg(hippoEspThetaCache3);
                for (int i = 0; i < 6; i++)
                    hippoEspUpdateGeometryCacheKernel->addArg();
                hippoEspUpdateGeometryCacheKernel->addArg(hippoEspSpreadCoeffs);
                if (useHippoEspCachedSpread) {
                    hippoEspUpdateGeometryCacheKernel->addArg(hippoEspThetaDerCache1);
                    hippoEspUpdateGeometryCacheKernel->addArg(hippoEspThetaDerCache2);
                    hippoEspUpdateGeometryCacheKernel->addArg(hippoEspThetaDerCache3);
                    hippoEspUpdateGeometryCacheKernel->addArg(hippoEspSpreadDerCoeffs);
                }
                espInterpolatePhiPairCachedKernel = program->createKernel("interpolateGridToPhiPairCached");
                espInterpolatePhiPairCachedKernel->addArg();
                espInterpolatePhiPairCachedKernel->addArg(pmePhi);
                espInterpolatePhiPairCachedKernel->addArg();
                espInterpolatePhiPairCachedKernel->addArg();
                espInterpolatePhiPairCachedKernel->addArg(hippoEspGridIndexCache);
                espInterpolatePhiPairCachedKernel->addArg(hippoEspThetaCache1);
                espInterpolatePhiPairCachedKernel->addArg(hippoEspThetaCache2);
                espInterpolatePhiPairCachedKernel->addArg(hippoEspThetaCache3);
            }
        }
        espCopyPhiToExtrapolatedKernel = program->createKernel("copyFirst10PhiComponentsToExtrapolatedPhi");
        espCopyPhiToExtrapolatedKernel->addArg(pmePhidp);
        espCopyPhiToExtrapolatedKernel->addArg(extrapolatedPhi);
        espCopyPhiToExtrapolatedKernel->addArg();
        espComputeFixedFieldKernel = program->createKernel("computeFixedFieldFromPhiFourier");
        espComputeFixedFieldKernel->addArg(pmePhi);
        espComputeFixedFieldKernel->addArg(field);
        espComputeFixedFieldKernel->addArg(labDipoles);
        for (int i = 0; i < 3; i++)
            espComputeFixedFieldKernel->addArg();
    }
    else {
        pmeFixedPotentialKernel = program->createKernel("computeFixedPotentialFromGrid");
        pmeFixedPotentialKernel->addArg(pmeGrid1);
        pmeFixedPotentialKernel->addArg(pmePhi);
        pmeFixedPotentialKernel->addArg(field);
        pmeFixedPotentialKernel->addArg(cc.getPosq());
        pmeFixedPotentialKernel->addArg(labDipoles);
        for (int i = 0; i < 6; i++)
            pmeFixedPotentialKernel->addArg();
        pmeInducedPotentialKernel = program->createKernel("computeInducedPotentialFromGrid");
        pmeInducedPotentialKernel->addArg(pmeGrid1);
        pmeInducedPotentialKernel->addArg(extrapolatedPhi);
        pmeInducedPotentialKernel->addArg();
        pmeInducedPotentialKernel->addArg(pmePhidp);
        pmeInducedPotentialKernel->addArg(cc.getPosq());
        for (int i = 0; i < 6; i++)
            pmeInducedPotentialKernel->addArg();
        pmeInducedPotentialKernel->addArg(0);
        pmeInducedPotentialKernel->addArg(numParticles);
    }
    pmeFixedForceKernel = program->createKernel("computeFixedMultipoleForceAndEnergy");
    pmeFixedForceKernel->addArg(cc.getPosq());
    pmeFixedForceKernel->addArg(cc.getLongForceBuffer());
    pmeFixedForceKernel->addArg(torque);
    pmeFixedForceKernel->addArg(cc.getEnergyBuffer());
    pmeFixedForceKernel->addArg(labDipoles);
    pmeFixedForceKernel->addArg(coreCharge);
    pmeFixedForceKernel->addArg(valenceCharge);
    pmeFixedForceKernel->addArg(labQuadrupoles[0]);
    pmeFixedForceKernel->addArg(labQuadrupoles[1]);
    pmeFixedForceKernel->addArg(labQuadrupoles[2]);
    pmeFixedForceKernel->addArg(labQuadrupoles[3]);
    pmeFixedForceKernel->addArg(labQuadrupoles[4]);
    pmeFixedForceKernel->addArg(fracDipoles);
    pmeFixedForceKernel->addArg(fracQuadrupoles);
    pmeFixedForceKernel->addArg(pmePhi);
    pmeFixedForceKernel->addArg(pmeCphi);
    for (int i = 0; i < 3; i++)
        pmeFixedForceKernel->addArg();
    pmeInducedForceKernel = program->createKernel("computeInducedDipoleForceAndEnergy");
    pmeInducedForceKernel->addArg(cc.getPosq());
    pmeInducedForceKernel->addArg(cc.getLongForceBuffer());
    pmeInducedForceKernel->addArg(torque);
    pmeInducedForceKernel->addArg(cc.getEnergyBuffer());
    pmeInducedForceKernel->addArg(labDipoles);
    pmeInducedForceKernel->addArg(coreCharge);
    pmeInducedForceKernel->addArg(valenceCharge);
    pmeInducedForceKernel->addArg(extrapolatedDipole);
    pmeInducedForceKernel->addArg(extrapolatedPhi);
    pmeInducedForceKernel->addArg(labQuadrupoles[0]);
    pmeInducedForceKernel->addArg(labQuadrupoles[1]);
    pmeInducedForceKernel->addArg(labQuadrupoles[2]);
    pmeInducedForceKernel->addArg(labQuadrupoles[3]);
    pmeInducedForceKernel->addArg(labQuadrupoles[4]);
    pmeInducedForceKernel->addArg(fracDipoles);
    pmeInducedForceKernel->addArg(fracQuadrupoles);
    pmeInducedForceKernel->addArg(inducedDipole);
    pmeInducedForceKernel->addArg(pmePhi);
    pmeInducedForceKernel->addArg(pmePhidp);
    pmeInducedForceKernel->addArg(pmeCphi);
    for (int i = 0; i < 3; i++)
        pmeInducedForceKernel->addArg();
    pmeRecordInducedFieldDipolesKernel = program->createKernel("recordInducedFieldDipoles");
    pmeRecordInducedFieldDipolesKernel->addArg(pmePhidp);
    pmeRecordInducedFieldDipolesKernel->addArg(inducedField);
    pmeRecordInducedFieldDipolesKernel->addArg(inducedDipole);
    for (int i = 0; i < 3; i++)
        pmeRecordInducedFieldDipolesKernel->addArg();
    pmeRecordInducedFieldDipolesKernel->addArg(0);
    pmeRecordInducedFieldDipolesKernel->addArg(numParticles);
    pmeSelfEnergyKernel = program->createKernel("calculateSelfEnergyAndTorque");
    pmeSelfEnergyKernel->addArg(torque);
    pmeSelfEnergyKernel->addArg(cc.getEnergyBuffer());
    pmeSelfEnergyKernel->addArg(labDipoles);
    pmeSelfEnergyKernel->addArg(coreCharge);
    pmeSelfEnergyKernel->addArg(valenceCharge);
    pmeSelfEnergyKernel->addArg(c6);
    pmeSelfEnergyKernel->addArg(inducedDipole);
    pmeSelfEnergyKernel->addArg(labQuadrupoles[0]);
    pmeSelfEnergyKernel->addArg(labQuadrupoles[1]);
    pmeSelfEnergyKernel->addArg(labQuadrupoles[2]);
    pmeSelfEnergyKernel->addArg(labQuadrupoles[3]);
    pmeSelfEnergyKernel->addArg(labQuadrupoles[4]);

    if (useGridBricks)
        createGridBrickKernels(brickSource, window);
    if (useDispersionPme) {
        // Create the dispersion PME kernels.

        pmeDefines.erase("USE_HIPPO_ESP");
        pmeDefines.erase("ESP_ORDER");
        pmeDefines.erase("ESP_POLY_ORDER");
        pmeDefines.erase("ESP_DER_POLY_ORDER");
        pmeDefines.erase("ESP_DER2_POLY_ORDER");
        pmeDefines.erase("ESP_DER3_POLY_ORDER");
        pmeDefines.erase("ESP_CHEB_ORDER");
        pmeDefines.erase("ESP_ARG_SCALE");
        pmeDefines.erase("ESP_SELF_CHARGE_SCALE");
        pmeDefines.erase("ESP_SELF_DIPOLE_FIELD_SCALE");
        pmeDefines.erase("ESP_SELF_DIPOLE_ENERGY_SCALE");
        pmeDefines.erase("ESP_SELF_QUAD_DIAG_ENERGY_SCALE");
        pmeDefines.erase("ESP_SELF_QUAD_DIAG_FIELD_SCALE");
        pmeDefines.erase("ESP_SELF_QUAD_MIXED_ENERGY_SCALE");
        pmeDefines.erase("ESP_SELF_QUAD_MIXED_FIELD_SCALE");
        pmeDefines["PME_ORDER"] = cc.intToString(PmeOrder);
        pmeDefines["EWALD_ALPHA"] = cc.doubleToString(dpmeAlpha);
        pmeDefines["EPSILON_FACTOR"] = "1";
        pmeDefines["GRID_SIZE_X"] = cc.intToString(dispersionGridSizeX);
        pmeDefines["GRID_SIZE_Y"] = cc.intToString(dispersionGridSizeY);
        pmeDefines["GRID_SIZE_Z"] = cc.intToString(dispersionGridSizeZ);
        pmeDefines["RECIP_EXP_FACTOR"] = cc.doubleToString(M_PI*M_PI/(dpmeAlpha*dpmeAlpha));
        pmeDefines["CHARGE"] = "charges[atom]";
        pmeDefines["USE_LJPME"] = "1";
        program = cc.compileProgram(CommonKernelSources::pme, pmeDefines);
        if (useFixedPointChargeSpreading()) {
            dpmeFinishSpreadChargeKernel = program->createKernel("finishSpreadCharge");
            dpmeFinishSpreadChargeKernel->addArg(pmeGrid2);
            dpmeFinishSpreadChargeKernel->addArg(pmeGrid1);
        }
        dpmeGridIndexKernel = program->createKernel("findAtomGridIndex");
        dpmeGridIndexKernel->addArg(cc.getPosq());
        dpmeGridIndexKernel->addArg(pmeAtomGridIndex);
        for (int i = 0; i < 8; i++)
            dpmeGridIndexKernel->addArg();
        dpmeSpreadChargeKernel = program->createKernel("gridSpreadCharge");
        dpmeSpreadChargeKernel->addArg(cc.getPosq());
        if (useFixedPointChargeSpreading())
            dpmeSpreadChargeKernel->addArg(pmeGrid2);
        else
            dpmeSpreadChargeKernel->addArg(pmeGrid1);
        for (int i = 0; i < 8; i++)
            dpmeSpreadChargeKernel->addArg();
        dpmeSpreadChargeKernel->addArg(pmeAtomGridIndex);
        dpmeSpreadChargeKernel->addArg(c6);
        dpmeConvolutionKernel = program->createKernel("reciprocalConvolution");
        dpmeConvolutionKernel->addArg(pmeGrid2);
        dpmeConvolutionKernel->addArg(dpmeBsplineModuliX);
        dpmeConvolutionKernel->addArg(dpmeBsplineModuliY);
        dpmeConvolutionKernel->addArg(dpmeBsplineModuliZ);
        for (int i = 0; i < 3; i++)
            dpmeConvolutionKernel->addArg();
        dpmeEvalEnergyKernel = program->createKernel("gridEvaluateEnergy");
        dpmeEvalEnergyKernel->addArg(pmeGrid2);
        dpmeEvalEnergyKernel->addArg(cc.getEnergyBuffer());
        dpmeEvalEnergyKernel->addArg(dpmeBsplineModuliX);
        dpmeEvalEnergyKernel->addArg(dpmeBsplineModuliY);
        dpmeEvalEnergyKernel->addArg(dpmeBsplineModuliZ);
        for (int i = 0; i < 3; i++)
            dpmeEvalEnergyKernel->addArg();
        dpmeInterpolateForceKernel = program->createKernel("gridInterpolateForce");
        dpmeInterpolateForceKernel->addArg(cc.getPosq());
        dpmeInterpolateForceKernel->addArg(cc.getLongForceBuffer());
        dpmeInterpolateForceKernel->addArg(pmeGrid1);
        for (int i = 0; i < 8; i++)
            dpmeInterpolateForceKernel->addArg();
        dpmeInterpolateForceKernel->addArg(pmeAtomGridIndex);
        dpmeInterpolateForceKernel->addArg(c6);
    }

    // Initialize the B-spline moduli for the PME electrostatics path.

    double data[PmeOrder];
    int maxSize;
    vector<double> bsplines_data;
    if (!useESPKernel) {
        double x = 0.0;
        data[0] = 1.0-x;
        data[1] = x;
        for (int i = 2; i < PmeOrder; i++) {
            double denom = 1.0/i;
            data[i] = x*data[i-1]*denom;
            for (int j = 1; j < i; j++)
                data[i-j] = ((x+j)*data[i-j-1]+((i-j+1)-x)*data[i-j])*denom;
            data[0] = (1.0-x)*data[0]*denom;
        }
        maxSize = max(max(gridSizeX, gridSizeY), gridSizeZ);
        bsplines_data.assign(maxSize+1, 0.0);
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
                int k = i-1;
                if (i > ndata/2)
                    k -= ndata;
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
                moduli[i-1] *= zeta*zeta;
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
    }
    if (useESPKernel) {
        if (!haveHippoEspCoeffs)
            throw OpenMMException("Internal error: ESP coefficients were not initialized for HIPPO ESP upload path.");
        hippopswf::Prolate0Data pdataW;
        if (!hippoC3Coeffs)
            pdataW = hippopswf::prolate0_prepare(hippoEspCoeffs.c_w);
        if (cc.getUseDoublePrecision()) {
            hippoEspSpreadCoeffs.upload(convertHippoEspToDouble(hippoEspCoeffs.spread_coeffs));
            hippoEspSpreadDerCoeffs.upload(convertHippoEspToDouble(hippoEspCoeffs.spread_der_coeffs));
            hippoEspSpreadDer2Coeffs.upload(convertHippoEspToDouble(hippoEspCoeffs.spread_der2_coeffs));
            hippoEspSpreadDer3Coeffs.upload(convertHippoEspToDouble(hippoEspCoeffs.spread_der3_coeffs));
            hippoEspSplitChebCoeffs.upload(hippoEspCoeffs.split_fourier_cheb_coeffs);
            hippoEspInvModuliX.upload((hippoC3Coeffs ? hippoC3::inverseModuli<double>(*hippoC3Coeffs, gridSizeX) : hippopswf::compute_hippo_window_inv_moduli<double>(gridSizeX, hippoEspCoeffs, pdataW)));
            hippoEspInvModuliY.upload((hippoC3Coeffs ? hippoC3::inverseModuli<double>(*hippoC3Coeffs, gridSizeY) : hippopswf::compute_hippo_window_inv_moduli<double>(gridSizeY, hippoEspCoeffs, pdataW)));
            hippoEspInvModuliZ.upload((hippoC3Coeffs ? hippoC3::inverseModuli<double>(*hippoC3Coeffs, gridSizeZ) : hippopswf::compute_hippo_window_inv_moduli<double>(gridSizeZ, hippoEspCoeffs, pdataW)));
        }
        else {
            hippoEspSpreadCoeffs.upload(hippoEspCoeffs.spread_coeffs);
            hippoEspSpreadDerCoeffs.upload(hippoEspCoeffs.spread_der_coeffs);
            hippoEspSpreadDer2Coeffs.upload(hippoEspCoeffs.spread_der2_coeffs);
            hippoEspSpreadDer3Coeffs.upload(hippoEspCoeffs.spread_der3_coeffs);
            hippoEspSplitChebCoeffs.upload(convertHippoEspToFloat(hippoEspCoeffs.split_fourier_cheb_coeffs));
            hippoEspInvModuliX.upload((hippoC3Coeffs ? hippoC3::inverseModuli<float>(*hippoC3Coeffs, gridSizeX) : hippopswf::compute_hippo_window_inv_moduli<float>(gridSizeX, hippoEspCoeffs, pdataW)));
            hippoEspInvModuliY.upload((hippoC3Coeffs ? hippoC3::inverseModuli<float>(*hippoC3Coeffs, gridSizeY) : hippopswf::compute_hippo_window_inv_moduli<float>(gridSizeY, hippoEspCoeffs, pdataW)));
            hippoEspInvModuliZ.upload((hippoC3Coeffs ? hippoC3::inverseModuli<float>(*hippoC3Coeffs, gridSizeZ) : hippopswf::compute_hippo_window_inv_moduli<float>(gridSizeZ, hippoEspCoeffs, pdataW)));
        }
    }

    // Verify all H7 arrays and actual stored-window Fourier responses after upload.
    if(useESPKernel && hippoC3Coeffs && hippoC3Coeffs->subcells>1) {
        ComputeArray* arrays[7]={&hippoEspSpreadCoeffs,&hippoEspSpreadDerCoeffs,
            &hippoEspSpreadDer2Coeffs,&hippoEspSpreadDer3Coeffs,
            &hippoEspInvModuliX,&hippoEspInvModuliY,&hippoEspInvModuliZ};
        std::uint64_t combined=14695981039346656037ULL;
        std::ostringstream evidence;evidence<<"{\"readback_exact\":true,\"subcells_per_unit\":"<<hippoC3Coeffs->subcells<<",\"hashes\":[";
        for(int d=0;d<7;d++) {
            const auto expected=d<4?hippoC3Coeffs->spread[d]:hippoC3::inverseModuli<float>(*hippoC3Coeffs,hippoC3Coeffs->mesh.fft[d-4]);
            std::vector<float> actual;arrays[d]->download(actual);
            if(actual.size()!=expected.size()||std::memcmp(actual.data(),expected.data(),actual.size()*sizeof(float))!=0)
                throw OpenMMException("H7 subcell readback differs from requested stored coefficients");
            std::uint64_t hash=14695981039346656037ULL;
            for(float value:actual){hippoC3::tableHashFloat(hash,value);hippoC3::tableHashFloat(combined,value);}
            if(d)evidence<<',';evidence<<hippoC3::quote(hippoC3::tableHashString(hash));
        }
        evidence<<"],\"combined\":"<<hippoC3::quote(hippoC3::tableHashString(combined))<<"}";
        if (hippoNearCache::reportSettings())
            std::cerr<<"HIPPO_C3_SUBCELL_BUFFERS "<<evidence.str()<<std::endl;
    }

    if (useDispersionPme) {
        // Initialize the b-spline moduli for dispersion PME.

        maxSize = max(max(dispersionGridSizeX, dispersionGridSizeY), dispersionGridSizeZ);
        vector<double> ddata(PmeOrder);
        bsplines_data.resize(maxSize);
        data[PmeOrder-1] = 0.0;
        data[1] = 0.0;
        data[0] = 1.0;
        for (int i = 3; i < PmeOrder; i++) {
            double div = 1.0/(i-1.0);
            data[i-1] = 0.0;
            for (int j = 1; j < (i-1); j++)
                data[i-j-1] = div*(j*data[i-j-2]+(i-j)*data[i-j-1]);
            data[0] = div*data[0];
        }

        // Differentiate.

        ddata[0] = -data[0];
        for (int i = 1; i < PmeOrder; i++)
            ddata[i] = data[i-1]-data[i];
        double div = 1.0/(PmeOrder-1);
        data[PmeOrder-1] = 0.0;
        for (int i = 1; i < (PmeOrder-1); i++)
            data[PmeOrder-i-1] = div*(i*data[PmeOrder-i-2]+(PmeOrder-i)*data[PmeOrder-i-1]);
        data[0] = div*data[0];
        for (int i = 0; i < maxSize; i++)
            bsplines_data[i] = 0.0;
        for (int i = 1; i <= PmeOrder; i++)
            bsplines_data[i] = data[i-1];

        // Evaluate the actual bspline moduli for X/Y/Z.

        for(int dim = 0; dim < 3; dim++) {
            int ndata = (dim == 0 ? dispersionGridSizeX : dim == 1 ? dispersionGridSizeY : dispersionGridSizeZ);
            vector<double> moduli(ndata);
            for (int i = 0; i < ndata; i++) {
                double sc = 0.0;
                double ss = 0.0;
                for (int j = 0; j < ndata; j++) {
                    double arg = (2.0*M_PI*i*j)/ndata;
                    sc += bsplines_data[j]*cos(arg);
                    ss += bsplines_data[j]*sin(arg);
                }
                moduli[i] = sc*sc+ss*ss;
            }
            for (int i = 0; i < ndata; i++)
                if (moduli[i] < 1.0e-7)
                    moduli[i] = (moduli[i-1]+moduli[i+1])*0.5;
            if (dim == 0)
                dpmeBsplineModuliX.upload(moduli, true);
            else if (dim == 1)
                dpmeBsplineModuliY.upload(moduli, true);
            else
                dpmeBsplineModuliZ.upload(moduli, true);
        }
    }
    if (useEspDispersion)
        initializeEspDispersion();
}

void CommonCalcHippoNonbondedForceKernel::createFieldKernel(const string& interactionSrc, vector<ComputeArray*> params,
            ComputeArray& fieldBuffer, ComputeKernel& kernel, ComputeKernel& exceptionKernel, ComputeArray& exceptionScale) {
    // Create the kernel source.

    map<string, string> replacements;
    const auto hippoC3Coeffs = hippoC3::get(this);
    replacements["COMPUTE_FIELD"] = hippoC3::fieldInteraction(interactionSrc, hippoC3Coeffs);
    const auto hippoNearState = hippoNearRuntime::get(this);
    const bool hippoNearNarrow = hippoNearPack::select(bool(hippoNearState),
            bool(hippoC3Coeffs && hippoC3Coeffs->nearMode == "table"),
            useHippoEspPackedDirectTable, replacements["COMPUTE_FIELD"]);
    stringstream extraArgs, atomParams, loadLocal1, loadLocal2, load1, load2, load3;
    const bool useWaterTable = useBlackwellStandardEsp && hippoNearNarrow && &fieldBuffer == &inducedField
            && (hippoC3Coeffs->id == "HIPPO-C3-PME-Coulomb-v1" || hippoC3Coeffs->smoothness == 5) && cutoff <= 0.7;
    if (useWaterTable) {
        extraArgs << ", GLOBAL const float2* RESTRICT waterMutualFieldTable";
        replacements["COMPUTE_FIELD"] =
                "#ifndef COMPUTING_EXCEPTIONS\n"
                "if (!computeWaterMutualField(alpha1, alpha2, r, invR, delta, inducedDipole1, inducedDipole2, "
                "waterMutualFieldTable, &tempField1, &tempField2))\n"
                "#endif\n{\n"+replacements["COMPUTE_FIELD"]+"\n}\n";
    }
    if (useESPKernel) {
        if (useHippoEspPackedDirectTable)
            extraArgs << (hippoNearNarrow ? ", GLOBAL const float2* RESTRICT espBn0123ScaleTable" : ", GLOBAL const float4* RESTRICT espBn0123ScaleTable");
        else
            extraArgs << ", GLOBAL const float* RESTRICT espBn1ScaleTable, GLOBAL const float* RESTRICT espBn2ScaleTable, GLOBAL const float* RESTRICT espBn3ScaleTable";
        extraArgs << ", GLOBAL const float* RESTRICT espBn1CorrTable, GLOBAL const float* RESTRICT espBn2CorrTable, GLOBAL const float* RESTRICT espBn3CorrTable";
    }
    for (auto param : params) {
        string name = param->getName();
        bool isReal3 = (param->getSize() == cc.getPaddedNumAtoms()*3);
        string type = (isReal3 ? "real3" : "real");
        extraArgs << ", GLOBAL const real* RESTRICT " << name;
        atomParams << type << " " << name << ";\n";
        loadLocal1 << "localData[localAtomIndex]." << name << " = " << name << "1;\n";
        if (isReal3) {
            loadLocal2 << "localData[localAtomIndex]." << name << " = make_real3(" << name << "[3*j], " << name << "[3*j+1], " << name << "[3*j+2]);\n";
            load1 << type << " " << name << "1 = make_real3(" << name << "[3*atom1], " << name << "[3*atom1+1], " << name << "[3*atom1+2]);\n";
            load3 << type << " " << name << "2 = make_real3(" << name << "[3*atom2], " << name << "[3*atom2+1], " << name << "[3*atom2+2]);\n";
        }
        else {
            loadLocal2 << "localData[localAtomIndex]." << name << " = " << name << "[j];\n";
            load1 << type << " " << name << "1 = " << name << "[atom1];\n";
            load3 << type << " " << name << "2 = " << name << "[atom2];\n";
        }
        load2 << type << " " << name << "2 = localData[atom2]." << name << ";\n";
    }
    replacements["PARAMETER_ARGUMENTS"] = extraArgs.str();
    replacements["ATOM_PARAMETER_DATA"] = atomParams.str();
    replacements["LOAD_LOCAL_PARAMETERS_FROM_1"] = loadLocal1.str();
    replacements["LOAD_LOCAL_PARAMETERS_FROM_GLOBAL"] = loadLocal2.str();
    replacements["LOAD_ATOM1_PARAMETERS"] = load1.str();
    replacements["LOAD_ATOM2_PARAMETERS"] = load2.str();
    replacements["LOAD_ATOM2_PARAMETERS_FROM_GLOBAL"] = load3.str();
    string src = cc.replaceStrings(hippoNearPack::render(hippoC3::fieldSource(CommonAmoebaKernelSources::hippoComputeField, hippoC3Coeffs), hippoNearNarrow), replacements);
    if (useCompactPairs && !useWaterTable) {
        // The other kernel created here is still used for exceptions.

        vector<pair<ComputeArray*, string> > tables;
        if (compactTables.getArray().isInitialized())
            tables.push_back(make_pair(&compactTables.getArray(), "float4* __restrict__ radialTable"));
        else if (useESPKernel) {
            if (hippoNearNarrow)
                tables.push_back(make_pair(&hippoNearState->table, "float2* __restrict__ espBn0123ScaleTable"));
            else if (useHippoEspPackedDirectTable)
                tables.push_back(make_pair(&hippoEspBn0123ScaleTable, "float4* __restrict__ espBn0123ScaleTable"));
            else {
                tables.push_back(make_pair(&hippoEspBn1ScaleTable, "float* __restrict__ espBn1ScaleTable"));
                tables.push_back(make_pair(&hippoEspBn2ScaleTable, "float* __restrict__ espBn2ScaleTable"));
                tables.push_back(make_pair(&hippoEspBn3ScaleTable, "float* __restrict__ espBn3ScaleTable"));
            }
        }
        const string mutualInteraction = hippoC3::fieldInteraction(CommonAmoebaKernelSources::hippoMutualField, hippoC3Coeffs);
        createCompactFieldKernel(src.substr(0, src.find("typedef struct {")), replacements["COMPUTE_FIELD"], mutualInteraction, tables, &fieldBuffer == &inducedField);
    }
    if (useWaterTable)
        src = CommonAmoebaKernelSources::hippoWaterMutualField+src;
    src = prepareDampingSource(src);

    // Set defines and create the kernel.

    map<string, string> defines;
    if (usePeriodic) {
        defines["USE_CUTOFF"] = "1";
        defines["USE_PERIODIC"] = "1";
        defines["USE_EWALD"] = "1";
        defines["PME_ALPHA"] = cc.doubleToString(pmeAlpha);
        defines["SQRT_PI"] = cc.doubleToString(sqrt(M_PI));
        if (useESPKernel) {
            defines["USE_HIPPO_ESP"] = "";
            defines["HIPPO_ESP_PACKED_BN0123_TABLE"] = (useHippoEspPackedDirectTable ? "1" : "0");
            defines["ESP_REAL_NUM_TABLE_POINTS"] = cc.intToString(hippoDirectTablePoints);
            defines["ESP_REAL_INV_DX"] = cc.doubleToString((double) hippoDirectTablePoints/cutoff);
        }
    }
    defines["WARPS_PER_GROUP"] = cc.intToString(fieldThreadBlockSize/ComputeContext::TileSize);
    defines["THREAD_BLOCK_SIZE"] = cc.intToString(fieldThreadBlockSize);
    defines["CUTOFF"] = cc.doubleToString(cutoff);
    defines["CUTOFF_SQUARED"] = cc.doubleToString(cutoff*cutoff);
    defines["NUM_ATOMS"] = cc.intToString(cc.getNumAtoms());
    defines["PADDED_NUM_ATOMS"] = cc.intToString(cc.getPaddedNumAtoms());
    defines["NUM_BLOCKS"] = cc.intToString(cc.getNumAtomBlocks());
    defines["TILE_SIZE"] = cc.intToString(ComputeContext::TileSize);
    defines["NUM_TILES_WITH_EXCLUSIONS"] = cc.intToString(cc.getNonbondedUtilities().getExclusionTiles().getSize());
    defines["NUM_EXCEPTIONS"] = cc.intToString(exceptionAtoms.isInitialized() ? exceptionAtoms.getSize() : 0);
    ComputeProgram program = cc.compileProgram(src, defines);
    if (useWaterTable) {
        waterMutualFieldTable.initialize<mm_float2>(cc, 3*(hippoDirectTablePoints+2), "waterMutualFieldTable");
        ComputeKernel buildTable = program->createKernel("buildWaterMutualFieldTable");
        buildTable->addArg(hippoNearState->table);
        buildTable->addArg(waterMutualFieldTable);
        buildTable->execute(waterMutualFieldTable.getSize());
    }
    kernel = program->createKernel("computeField");

    // Build the list of arguments.

    NonbondedUtilities& nb = cc.getNonbondedUtilities();
    kernel->addArg(cc.getPosq());
    kernel->addArg(cc.getNonbondedUtilities().getExclusions());
    kernel->addArg(cc.getNonbondedUtilities().getExclusionTiles());
    kernel->addArg(fieldBuffer);
    if (nb.getUseCutoff()) {
        kernel->addArg(nb.getInteractingTiles());
        kernel->addArg(nb.getInteractionCount());
        for (int i = 0; i < 5; i++)
            kernel->addArg();
        kernel->addArg(maxTiles);
        kernel->addArg(nb.getBlockCenters());
        kernel->addArg(nb.getBlockBoundingBoxes());
        kernel->addArg(nb.getInteractingAtoms());
    }
    else
        kernel->addArg(maxTiles);
    if (useWaterTable)
        kernel->addArg(waterMutualFieldTable);
    if (useESPKernel) {
        if (useHippoEspPackedDirectTable)
            kernel->addArg(hippoNearNarrow ? hippoNearState->table : hippoEspBn0123ScaleTable);
        else {
            kernel->addArg(hippoEspBn1ScaleTable);
            kernel->addArg(hippoEspBn2ScaleTable);
            kernel->addArg(hippoEspBn3ScaleTable);
        }
        kernel->addArg(hippoEspBn1CorrTable);
        kernel->addArg(hippoEspBn2CorrTable);
        kernel->addArg(hippoEspBn3CorrTable);
    }
    for (auto param : params)
        kernel->addArg(*param);

    // If there are any exceptions, build the kernel and arguments to compute them.

    if (exceptionAtoms.isInitialized()) {
        exceptionKernel = program->createKernel("computeFieldExceptions");
        exceptionKernel->addArg(cc.getPosq());
        exceptionKernel->addArg(fieldBuffer);
        exceptionKernel->addArg(exceptionAtoms);
        exceptionKernel->addArg(exceptionScale);
        if (nb.getUseCutoff())
            for (int i = 0; i < 5; i++)
                exceptionKernel->addArg();
        if (useWaterTable)
            exceptionKernel->addArg(waterMutualFieldTable);
        if (useESPKernel) {
            if (useHippoEspPackedDirectTable)
                exceptionKernel->addArg(hippoNearNarrow ? hippoNearState->table : hippoEspBn0123ScaleTable);
            else {
                exceptionKernel->addArg(hippoEspBn1ScaleTable);
                exceptionKernel->addArg(hippoEspBn2ScaleTable);
                exceptionKernel->addArg(hippoEspBn3ScaleTable);
            }
            exceptionKernel->addArg(hippoEspBn1CorrTable);
            exceptionKernel->addArg(hippoEspBn2CorrTable);
            exceptionKernel->addArg(hippoEspBn3CorrTable);
        }
        for (auto param : params)
            exceptionKernel->addArg(*param);
    }
}

map<string, string> CommonCalcHippoNonbondedForceKernel::getCompactKernelDefines() {
    map<string, string> defines;
    if (usePeriodic) {
        defines["USE_PERIODIC"] = "1";
        defines["USE_EWALD"] = "1";
    }
    if (useESPKernel) {
        defines["USE_HIPPO_ESP"] = "1";
        defines["HIPPO_ESP_PACKED_BN0123_TABLE"] = (useHippoEspPackedDirectTable ? "1" : "0");
        defines["ESP_REAL_NUM_TABLE_POINTS"] = cc.intToString(hippoDirectTablePoints);
        defines["ESP_REAL_INV_DX"] = cc.doubleToString((double) hippoDirectTablePoints/cutoff);
    }
    defines["CUBIC_SEGMENTS"] = cc.intToString((int) CubicTables::NumSegments);
    defines["CUBIC_SEGMENTS_PER_NM"] = cc.doubleToString(CubicTables::NumSegments/cutoff);
    if (compactTables.getArray().isInitialized()) {
        defines["USE_CUBIC_TABLES"] = "1";
        defines["NUM_RADIAL_FUNCTIONS"] = cc.intToString(compactTables.getNumFunctions());
    }
    defines["PME_ALPHA"] = cc.doubleToString(pmeAlpha);
    defines["SQRT_PI"] = cc.doubleToString(sqrt(M_PI));
    defines["CUTOFF_SQUARED"] = cc.doubleToString(cutoff*cutoff);
    defines["NUM_ATOMS"] = cc.intToString(cc.getNumAtoms());
    defines["PADDED_NUM_ATOMS"] = cc.intToString(cc.getPaddedNumAtoms());
    defines["NUM_BLOCKS"] = cc.intToString(cc.getNumAtomBlocks());
    defines["TILE_SIZE"] = cc.intToString(ComputeContext::TileSize);
    defines["THREAD_BLOCK_SIZE"] = cc.intToString((int) CompactBlockSize);
    defines["NUM_TILES_WITH_EXCLUSIONS"] = cc.intToString(cc.getNonbondedUtilities().getExclusionTiles().getSize());
    defines["NUM_TILE_COUNTERS"] = cc.intToString(maxExtrapolationOrder+3);
    return defines;
}

void CommonCalcHippoNonbondedForceKernel::createCompactFieldKernel(const string& helpers, const string& interaction, const string& mutualInteraction,
            const vector<pair<ComputeArray*, string> >& tables, bool mutual) {
    NonbondedUtilities& nb = cc.getNonbondedUtilities();
    if (!compactTileCounters.isInitialized()) {
        // Every launch of a kernel uses a different counter, so they can all be reset at the start of the evaluation.
        // The last one counts the stored pairs.

        compactTileCounters.initialize<int>(cc, maxExtrapolationOrder+3, "compactTileCounters");
        storedPairs.initialize(cc, cutoff);
        compactPosAlpha.initialize<mm_float4>(cc, cc.getPaddedNumAtoms(), "compactPosAlpha");
        compactMoments.initialize<mm_float4>(cc, 3*cc.getPaddedNumAtoms(), "compactMoments");
    }
    map<string, string> defines = getCompactKernelDefines();
    defines[mutual ? "COMPUTE_MUTUAL_FIELD" : "STORE_PAIRS"] = "1";
    defines["STORE_COEFFICIENTS"] = (storedPairs.getStoreCoefficients() ? "1" : "0");
    string tableParameters;
    for (auto& table : tables)
        tableParameters += ", const "+table.second;
    defines["TABLE_PARAMETERS"] = tableParameters;
    map<string, string> replacements;
    replacements["COMPUTE_FIELD"] = interaction;
    replacements["COMPUTE_MUTUAL_INTERACTION"] = mutualInteraction;
    ComputeProgram program = cc.compileProgram(prepareDampingSource(helpers+cc.replaceStrings(compactInfrastructure+compactFieldSource, replacements)), defines);
    if (!mutual) {
        packFieldAtomsKernel = program->createKernel("packHippoFieldAtoms");
        packFieldAtomsKernel->addArg(cc.getPosq());
        for (ComputeArray* array : {&coreCharge, &valenceCharge, &alpha, &labDipoles, &labQuadrupoles[0], &labQuadrupoles[1], &labQuadrupoles[2],
                &labQuadrupoles[3], &labQuadrupoles[4], &compactPosAlpha, &compactMoments, &compactTileCounters})
            packFieldAtomsKernel->addArg(*array);
    }
    ComputeKernel& kernel = compactFieldKernel[mutual];
    kernel = program->createKernel("computeCompactField");
    kernel->addArg(mutual ? inducedField : field);
    kernel->addArg(compactPosAlpha);
    kernel->addArg(mutual ? inducedDipole : compactMoments);
    kernel->addArg(compactTileCounters);
    kernel->addArg(0);
    kernel->addArg(nb.getExclusions());
    kernel->addArg(nb.getExclusionTiles());
    kernel->addArg(nb.getInteractingTiles());
    kernel->addArg(nb.getInteractingAtoms());
    kernel->addArg(nb.getInteractionMasks());
    kernel->addArg(nb.getInteractionCount());
    kernel->addArg((int) nb.getInteractingTiles().getSize());
    for (int i = 0; i < 5; i++)
        kernel->addArg();
    for (auto& table : tables)
        kernel->addArg(*table.first);
    storedPairs.addArgs(kernel);
    if (!mutual) {
        maxStoredPairsArgIndex = 17+tables.size()+3;
        kernel->addArg();
    }
}

void CommonCalcHippoNonbondedForceKernel::computeCompactField(bool mutual) {
    ComputeKernel& kernel = compactFieldKernel[mutual];
    kernel->setArg(4, nextTileCounter++);
    kernel->setArg(11, (int) cc.getNonbondedUtilities().getInteractingTiles().getSize());
    setPeriodicBoxArgs(cc, kernel, 12);
    if (!mutual) {
        const int maxStoredPairs = storedPairs.prepare(cc);
        kernel->setArg(maxStoredPairsArgIndex, compactFieldKernel[1] ? maxStoredPairs : 0);
    }
    kernel->execute(cc.getNumThreadBlocks()*CompactBlockSize, CompactBlockSize);
}

void CommonCalcHippoNonbondedForceKernel::createCompactKernels() {
    NonbondedUtilities& nb = cc.getNonbondedUtilities();

    // Each atom is described by 23 parameters and moments, and the extrapolated dipoles of all orders but the last.

    hippoRecordSize = (23+3*(maxExtrapolationOrder-1)+3)/4;
    compactAtomData.initialize<mm_float4>(cc, hippoRecordSize*cc.getPaddedNumAtoms(), "compactAtomData");
    map<string, string> defines = getCompactKernelDefines();
    defines["HIPPO_RECORD_SIZE"] = cc.intToString(hippoRecordSize);
    defines["MAX_EXTRAPOLATION_ORDER"] = cc.intToString(maxExtrapolationOrder);
    vector<pair<ComputeArray*, string> > tables;
    const bool useCubicTables = compactTables.getArray().isInitialized();
    if (useCubicTables)
        tables.push_back(make_pair(&compactTables.getArray(), "float4* __restrict__ radialTable"));
    else if (useESPKernel) {
        if (useHippoEspPackedDirectTable)
            tables.push_back(make_pair(&hippoEspBn0123ScaleTable, "float4* __restrict__ espBn0123ScaleTable"));
        else {
            tables.push_back(make_pair(&hippoEspBn0EnergyTable, "float* __restrict__ espBn0EnergyTable"));
            tables.push_back(make_pair(&hippoEspBn1ScaleTable, "float* __restrict__ espBn1ScaleTable"));
            tables.push_back(make_pair(&hippoEspBn2ScaleTable, "float* __restrict__ espBn2ScaleTable"));
            tables.push_back(make_pair(&hippoEspBn3ScaleTable, "float* __restrict__ espBn3ScaleTable"));
        }
        tables.push_back(make_pair(&hippoEspBn4ScaleTable, "float* __restrict__ espBn4ScaleTable"));
        tables.push_back(make_pair(&hippoEspBn5ScaleTable, "float* __restrict__ espBn5ScaleTable"));
    }
    if (useEspDispersion && !useCubicTables)
        tables.push_back(make_pair(&espDispS6Table, "float2* __restrict__ espDispS6Table"));
    string tableParameters;
    for (auto& table : tables)
        tableParameters += ", const "+table.second;
    defines["TABLE_PARAMETERS"] = tableParameters;
    for (int includeEnergy = 0; includeEnergy < 2; includeEnergy++) {
        if (includeEnergy)
            defines["INCLUDE_ENERGY"] = "1";
        ComputeProgram program = cc.compileProgram(compactNonbondedSource, defines);
        ComputeKernel kernel = program->createKernel("computeCompactNonbonded");
        kernel->addArg(cc.getLongForceBuffer());
        kernel->addArg(torque);
        kernel->addArg(cc.getEnergyBuffer());
        kernel->addArg(compactAtomData);
        kernel->addArg(compactTileCounters);
        kernel->addArg(0);
        kernel->addArg(nb.getExclusions());
        kernel->addArg(nb.getExclusionTiles());
        kernel->addArg(nb.getInteractingTiles());
        kernel->addArg(nb.getInteractingAtoms());
        kernel->addArg(nb.getInteractionMasks());
        kernel->addArg(nb.getInteractionCount());
        kernel->addArg((int) nb.getInteractingTiles().getSize());
        for (int i = 0; i < 5; i++)
            kernel->addArg();
        for (auto& table : tables)
            kernel->addArg(*table.first);
        if (includeEnergy)
            compactForceEnergyKernel = kernel;
        else {
            compactForceKernel = kernel;
            packAtomsKernel = program->createKernel("packHippoAtoms");
            packAtomsKernel->addArg(cc.getPosq());
            for (ComputeArray* array : {&coreCharge, &valenceCharge, &alpha, &epsilon, &damping, &c6, &pauliK, &pauliQ, &pauliAlpha, &labDipoles,
                    &inducedDipole, &labQuadrupoles[0], &labQuadrupoles[1], &labQuadrupoles[2], &labQuadrupoles[3], &labQuadrupoles[4],
                    &extrapolatedDipole, &compactAtomData})
                packAtomsKernel->addArg(*array);
        }
    }
    compactNonbondedSource.clear();
}

void CommonCalcHippoNonbondedForceKernel::computeCompactNonbonded(bool includeEnergy) {
    ComputeKernel& kernel = (includeEnergy ? compactForceEnergyKernel : compactForceKernel);
    packAtomsKernel->execute(cc.getNumAtoms());
    kernel->setArg(5, nextTileCounter++);
    kernel->setArg(12, (int) cc.getNonbondedUtilities().getInteractingTiles().getSize());
    setPeriodicBoxArgs(cc, kernel, 13);
    const int numBlocks = min(cc.getNumThreadBlocks(), (int) cc.getEnergyBuffer().getSize()/CompactBlockSize);
    kernel->execute(numBlocks*CompactBlockSize, CompactBlockSize);
}

double CommonCalcHippoNonbondedForceKernel::execute(ContextImpl& context, bool includeForces, bool includeEnergy) {
    ContextSelector selector(cc);
    NonbondedUtilities& nb = cc.getNonbondedUtilities();
    if (!hasInitializedKernels) {
        hasInitializedKernels = true;

        // These kernels can't be compiled in initialize(), because the nonbonded utilities object
        // has not yet been initialized then.

        maxTiles = (nb.getUseCutoff() ? nb.getInteractingTiles().getSize() : cc.getNumAtomBlocks()*(cc.getNumAtomBlocks()+1)/2);
        createFieldKernel(CommonAmoebaKernelSources::hippoFixedField, {&coreCharge, &valenceCharge, &alpha, &labDipoles, &labQuadrupoles[0],
                &labQuadrupoles[1], &labQuadrupoles[2], &labQuadrupoles[3], &labQuadrupoles[4]}, field, fixedFieldKernel,
                fixedFieldExceptionKernel, exceptionScales[1]);
        createFieldKernel(CommonAmoebaKernelSources::hippoMutualField, {&alpha, &inducedDipole}, inducedField, mutualFieldKernel,
                mutualFieldExceptionKernel, exceptionScales[2]);
        if (useCompactPairs)
            createCompactKernels();
    }

    // Compute the lab frame moments.

    computeMomentsKernel->execute(cc.getNumAtoms());

    if (usePeriodic) {
        if (useDispersionPme) {
            setPeriodicBoxArgs(cc, dpmeGridIndexKernel, 2);
            setPeriodicBoxArgs(cc, dpmeSpreadChargeKernel, 2);
            setPeriodicBoxArgs(cc, dpmeInterpolateForceKernel, 3);
        }

        // Compute reciprocal box vectors.

        Vec3 a, b, c;
        cc.getPeriodicBoxVectors(a, b, c);
        mm_double4 recipBoxVectors[3];
        cc.computeReciprocalBoxVectors(recipBoxVectors);
        const int convolutionBoxArg = (useESPKernel ? 1 : 4);
        if (cc.getUseDoublePrecision()) {
            mm_double4 boxVectors[] = {mm_double4(a[0], a[1], a[2], 0), mm_double4(b[0], b[1], b[2], 0), mm_double4(c[0], c[1], c[2], 0)};
            pmeConvolutionKernel->setArg(convolutionBoxArg, mm_double4(a[0], b[1], c[2], 0));
            for (int i = 0; i < 3; i++) {
                pmeTransformMultipolesKernel->setArg(8+i, recipBoxVectors[i]);
                pmeTransformPotentialKernel->setArg(2+i, recipBoxVectors[i]);
                pmeSpreadFixedMultipolesKernel->setArg(6+i, boxVectors[i]);
                pmeSpreadFixedMultipolesKernel->setArg(9+i, recipBoxVectors[i]);
                pmeSpreadInducedDipolesKernel->setArg(3+i, boxVectors[i]);
                pmeSpreadInducedDipolesKernel->setArg(6+i, recipBoxVectors[i]);
                if (useHippoEspCachedSpread)
                    pmeSpreadInducedDipolesCachedKernel->setArg(9+i, recipBoxVectors[i]);
                pmeConvolutionKernel->setArg(convolutionBoxArg+1+i, recipBoxVectors[i]);
                if (!useESPKernel) {
                    pmeFixedPotentialKernel->setArg(5+i, boxVectors[i]);
                    pmeFixedPotentialKernel->setArg(8+i, recipBoxVectors[i]);
                    pmeInducedPotentialKernel->setArg(5+i, boxVectors[i]);
                    pmeInducedPotentialKernel->setArg(8+i, recipBoxVectors[i]);
                }
                if (useESPKernel) {
                    espInterpolatePhiComponentKernel->setArg(4+i, boxVectors[i]);
                    espInterpolatePhiComponentKernel->setArg(7+i, recipBoxVectors[i]);
                    if (useHippoEspWindowGather) {
                        espInterpolateWindowDerivativesKernel->setArg(4+i, boxVectors[i]);
                        espInterpolateWindowDerivativesKernel->setArg(7+i, recipBoxVectors[i]);
                    }
                    if (useHippoEspPackedRecovery) {
                        espInterpolatePhiPairKernel->setArg(5+i, boxVectors[i]);
                        espInterpolatePhiPairKernel->setArg(8+i, recipBoxVectors[i]);
                        if (useHippoEspGeometryCache) {
                            hippoEspUpdateGeometryCacheKernel->setArg(5+i, boxVectors[i]);
                            hippoEspUpdateGeometryCacheKernel->setArg(8+i, recipBoxVectors[i]);
                        }
                    }
                    espComputeFixedFieldKernel->setArg(3+i, recipBoxVectors[i]);
                }
                pmeFixedForceKernel->setArg(16+i, recipBoxVectors[i]);
                pmeInducedForceKernel->setArg(20+i, recipBoxVectors[i]);
                pmeRecordInducedFieldDipolesKernel->setArg(3+i, recipBoxVectors[i]);
                if (useDispersionPme) {
                    dpmeGridIndexKernel->setArg(7+i, recipBoxVectors[i]);
                    dpmeSpreadChargeKernel->setArg(7+i, recipBoxVectors[i]);
                    dpmeConvolutionKernel->setArg(4+i, recipBoxVectors[i]);
                    dpmeEvalEnergyKernel->setArg(5+i, recipBoxVectors[i]);
                    dpmeInterpolateForceKernel->setArg(8+i, recipBoxVectors[i]);
                }
            }
        }
        else {
            mm_float4 boxVectors[] = {mm_float4(a[0], a[1], a[2], 0), mm_float4(b[0], b[1], b[2], 0), mm_float4(c[0], c[1], c[2], 0)};
            pmeConvolutionKernel->setArg(convolutionBoxArg, mm_float4(a[0], b[1], c[2], 0));
            mm_float4 recipBoxVectorsFloat[3];
            recipBoxVectorsFloat[0] = mm_float4((float) recipBoxVectors[0].x, 0, 0, 0);
            recipBoxVectorsFloat[1] = mm_float4((float) recipBoxVectors[1].x, (float) recipBoxVectors[1].y, 0, 0);
            recipBoxVectorsFloat[2] = mm_float4((float) recipBoxVectors[2].x, (float) recipBoxVectors[2].y, (float) recipBoxVectors[2].z, 0);
            for (int i = 0; i < 3; i++) {
                pmeTransformMultipolesKernel->setArg(8+i, recipBoxVectorsFloat[i]);
                pmeTransformPotentialKernel->setArg(2+i, recipBoxVectorsFloat[i]);
                pmeSpreadFixedMultipolesKernel->setArg(6+i, boxVectors[i]);
                pmeSpreadFixedMultipolesKernel->setArg(9+i, recipBoxVectorsFloat[i]);
                pmeSpreadInducedDipolesKernel->setArg(3+i, boxVectors[i]);
                pmeSpreadInducedDipolesKernel->setArg(6+i, recipBoxVectorsFloat[i]);
                if (useHippoEspCachedSpread)
                    pmeSpreadInducedDipolesCachedKernel->setArg(9+i, recipBoxVectorsFloat[i]);
                pmeConvolutionKernel->setArg(convolutionBoxArg+1+i, recipBoxVectorsFloat[i]);
                if (!useESPKernel) {
                    pmeFixedPotentialKernel->setArg(5+i, boxVectors[i]);
                    pmeFixedPotentialKernel->setArg(8+i, recipBoxVectorsFloat[i]);
                    pmeInducedPotentialKernel->setArg(5+i, boxVectors[i]);
                    pmeInducedPotentialKernel->setArg(8+i, recipBoxVectorsFloat[i]);
                }
                if (useESPKernel) {
                    espInterpolatePhiComponentKernel->setArg(4+i, boxVectors[i]);
                    espInterpolatePhiComponentKernel->setArg(7+i, recipBoxVectorsFloat[i]);
                    if (useHippoEspWindowGather) {
                        espInterpolateWindowDerivativesKernel->setArg(4+i, boxVectors[i]);
                        espInterpolateWindowDerivativesKernel->setArg(7+i, recipBoxVectorsFloat[i]);
                    }
                    if (useHippoEspPackedRecovery) {
                        espInterpolatePhiPairKernel->setArg(5+i, boxVectors[i]);
                        espInterpolatePhiPairKernel->setArg(8+i, recipBoxVectorsFloat[i]);
                        if (useHippoEspGeometryCache) {
                            hippoEspUpdateGeometryCacheKernel->setArg(5+i, boxVectors[i]);
                            hippoEspUpdateGeometryCacheKernel->setArg(8+i, recipBoxVectorsFloat[i]);
                        }
                    }
                    espComputeFixedFieldKernel->setArg(3+i, recipBoxVectorsFloat[i]);
                }
                pmeFixedForceKernel->setArg(16+i, recipBoxVectorsFloat[i]);
                pmeInducedForceKernel->setArg(20+i, recipBoxVectorsFloat[i]);
                pmeRecordInducedFieldDipolesKernel->setArg(3+i, recipBoxVectorsFloat[i]);
                if (useDispersionPme) {
                    dpmeGridIndexKernel->setArg(7+i, recipBoxVectorsFloat[i]);
                    dpmeSpreadChargeKernel->setArg(7+i, recipBoxVectorsFloat[i]);
                    dpmeConvolutionKernel->setArg(4+i, recipBoxVectorsFloat[i]);
                    dpmeEvalEnergyKernel->setArg(5+i, recipBoxVectorsFloat[i]);
                    dpmeInterpolateForceKernel->setArg(8+i, recipBoxVectorsFloat[i]);
                }
            }
        }


        // Reciprocal space calculation for electrostatics.

        if (useHippoEspGeometryCache)
            hippoEspUpdateGeometryCacheKernel->execute(cc.getNumAtoms());
        pmeTransformMultipolesKernel->execute(cc.getNumAtoms());
        if (gridBricks) {
            mm_float4 box[3], recipBox[3];
            const Vec3 vectors[] = {a, b, c};
            for (int i = 0; i < 3; i++) {
                box[i] = mm_float4((float) vectors[i][0], (float) vectors[i][1], (float) vectors[i][2], 0);
                recipBox[i] = mm_float4((float) recipBoxVectors[i].x, (float) recipBoxVectors[i].y, (float) recipBoxVectors[i].z, 0);
                brickSpreadInducedKernel->setArg(8+i, recipBox[i]);
                brickFixedPotentialKernel->setArg(9+i, recipBox[i]);
                brickInducedFieldKernel->setArg(9+i, recipBox[i]);
            }
            gridBricks->sortAtoms(box, recipBox);
            if (gridConvolution)
                gridConvolution->updateMultiplier(vectors, pmeGrid2, [&]() {
                    pmeConvolutionKernel->execute(gridSizeX*gridSizeY*gridSizeZ, 256);
                });
            computeGridPotential(brickSpreadFixedKernel);
        }
        else if (useCooperativeFixedSpread(this, useHippoEspCachedSpread)) {
            const int atomsPerBlock = cooperativeFixedSpreadAtomsPerBlock(hippoEspCachedSpreadAtomsPerBlock, hippoEspCachedSpreadBlockSize);
            const int blockSize = atomsPerBlock*(hippoEspCachedSpreadBlockSize/hippoEspCachedSpreadAtomsPerBlock);
            const int numAtomBatches = (cc.getNumAtoms()+atomsPerBlock-1)/atomsPerBlock;
            pmeSpreadFixedMultipolesKernel->execute(numAtomBatches*blockSize, blockSize);
        }
        else
            pmeSpreadFixedMultipolesKernel->execute(cc.getNumAtoms());
        if (useFixedPointChargeSpreading())
            pmeFinishSpreadChargeKernel->execute(pmeGrid1.getSize());
        if (!gridBricks) {
            fft->execFFT(pmeGrid1, pmeGrid2, true);
            pmeConvolutionKernel->execute(gridSizeX*gridSizeY*gridSizeZ, 256);
        }
        if (useESPKernel) {
            static const int phiDerivativeOrder[20][3] = {
                {0, 0, 0},
                {1, 0, 0}, {0, 1, 0}, {0, 0, 1},
                {2, 0, 0}, {0, 2, 0}, {0, 0, 2},
                {1, 1, 0}, {1, 0, 1}, {0, 1, 1},
                {3, 0, 0}, {0, 3, 0}, {0, 0, 3},
                {2, 1, 0}, {2, 0, 1}, {1, 2, 0},
                {0, 2, 1}, {1, 0, 2}, {0, 1, 2},
                {1, 1, 1}
            };
            const int gridElements = gridSizeX*gridSizeY*gridSizeZ;
            if (useHippoEspWindowGather) {
                if (gridBricks)
                    gridBricks->executeGather(brickFixedPotentialKernel);
                else {
                    fft->execFFT(pmeGrid2, pmeGrid1, false);
                    espInterpolateWindowDerivativesKernel->setArg(1, pmePhi);
                    espInterpolateWindowDerivativesKernel->setArg(2, 20);
                    espInterpolateWindowDerivativesKernel->execute(cc.getNumAtoms(), 64);
                }
            }
            else {
            espCopyGridKernel->setArg(0, pmeGrid2);
            espCopyGridKernel->setArg(1, pmeGrid3);
            espCopyGridKernel->execute(gridElements, 256);
            if (useHippoEspPackedRecovery) {
                if (useHippoEspGeometryCache)
                    espInterpolatePhiPairCachedKernel->setArg(1, pmePhi);
                else
                    espInterpolatePhiPairKernel->setArg(1, pmePhi);
                for (int component = 0; component < 20; component += 2) {
                    espPrepareDerivativePairKernel->setArg(0, pmeGrid3);
                    espPrepareDerivativePairKernel->setArg(1, pmeGrid1);
                    for (int i = 0; i < 3; i++) {
                        espPrepareDerivativePairKernel->setArg(2+i, phiDerivativeOrder[component][i]);
                        espPrepareDerivativePairKernel->setArg(5+i, phiDerivativeOrder[component+1][i]);
                    }
                    espPrepareDerivativePairKernel->execute(gridElements, 256);
                    fft->execFFT(pmeGrid1, pmeGrid2, false);
                    if (useHippoEspGeometryCache) {
                        espInterpolatePhiPairCachedKernel->setArg(0, pmeGrid2);
                        espInterpolatePhiPairCachedKernel->setArg(2, component);
                        espInterpolatePhiPairCachedKernel->setArg(3, component+1);
                        executeHippoEspCachedPairGather(espInterpolatePhiPairCachedKernel, cc.getNumAtoms(), hippoEspOrder, hippoEspCachedGatherAtomsPerBlock);
                    }
                    else {
                        espInterpolatePhiPairKernel->setArg(0, pmeGrid2);
                        espInterpolatePhiPairKernel->setArg(2, component);
                        espInterpolatePhiPairKernel->setArg(3, component+1);
                        espInterpolatePhiPairKernel->execute(cc.getNumAtoms());
                    }
                }
            }
            else {
                espInterpolatePhiComponentKernel->setArg(1, pmePhi);
                for (int component = 0; component < 20; component++) {
                    espCopyGridKernel->setArg(0, pmeGrid3);
                    espCopyGridKernel->setArg(1, pmeGrid1);
                    espCopyGridKernel->execute(gridElements, 256);
                    espApplyDerivativeKernel->setArg(0, pmeGrid1);
                    espApplyDerivativeKernel->setArg(1, phiDerivativeOrder[component][0]);
                    espApplyDerivativeKernel->setArg(2, phiDerivativeOrder[component][1]);
                    espApplyDerivativeKernel->setArg(3, phiDerivativeOrder[component][2]);
                    espApplyDerivativeKernel->execute(gridElements, 256);
                    fft->execFFT(pmeGrid1, pmeGrid2, false);
                    espInterpolatePhiComponentKernel->setArg(0, pmeGrid2);
                    espInterpolatePhiComponentKernel->setArg(2, component);
                    espInterpolatePhiComponentKernel->execute(cc.getNumAtoms());
                }
            }
            }
            if (!gridBricks)
                espComputeFixedFieldKernel->execute(cc.getNumAtoms());
        }
        else {
            fft->execFFT(pmeGrid2, pmeGrid1, false);
            pmeFixedPotentialKernel->execute(cc.getNumAtoms());
        }
        pmeTransformPotentialKernel->setArg(0, pmePhi);
        pmeTransformPotentialKernel->execute(cc.getNumAtoms());
        pmeFixedForceKernel->execute(cc.getNumAtoms());

        // Reciprocal space calculation for dispersion: the 1/r^6 ESP mesh or dispersion PME.

        if (useEspDispersion && hasNonzeroC6)
            computeEspDispersion();
        if (useDispersionPme) {
            dpmeGridIndexKernel->execute(cc.getNumAtoms());
            sortGridIndex();
            if (useFixedPointChargeSpreading())
                cc.clearBuffer(pmeGrid2);
            else
                cc.clearBuffer(pmeGrid1);
            dpmeSpreadChargeKernel->execute(PmeOrder*cc.getNumAtoms(), 128);
            if (useFixedPointChargeSpreading()) {
                dpmeFinishSpreadChargeKernel->execute(dispersionGridSizeX*dispersionGridSizeY*dispersionGridSizeZ, 256);
            }
            dfft->execFFT(pmeGrid1, pmeGrid2, true);
            if (includeEnergy) {
                dpmeEvalEnergyKernel->execute(dispersionGridSizeX*dispersionGridSizeY*dispersionGridSizeZ);
            }
            dpmeConvolutionKernel->execute(dispersionGridSizeX*dispersionGridSizeY*dispersionGridSizeZ, 256);
            dfft->execFFT(pmeGrid2, pmeGrid1, false);
            dpmeInterpolateForceKernel->execute(cc.getNumAtoms(), 128);
        }
    }

    // Compute the field from fixed multipoles.

    if (compactFieldKernel[0]) {
        packFieldAtomsKernel->execute(cc.getNumAtoms());
        nextTileCounter = 0;
        computeCompactField(false);
    }
    else {
        if (nb.getUseCutoff()) {
            setPeriodicBoxArgs(cc, fixedFieldKernel, 6);
            fixedFieldKernel->setArg(11, (int) nb.getInteractingTiles().getSize());
        }
        fixedFieldKernel->execute(nb.getNumForceThreadBlocks()*fieldThreadBlockSize, fieldThreadBlockSize);
    }
    if (exceptionAtoms.isInitialized()) {
        if (nb.getUseCutoff())
            setPeriodicBoxArgs(cc, fixedFieldExceptionKernel, 4);
        fixedFieldExceptionKernel->execute(exceptionAtoms.getSize());
    }

    // Iterate the induced dipoles.

    computeExtrapolatedDipoles();
    if (compactFieldKernel[1] && storedPairs.shouldUpdateSize()) {
        vector<int> counters;
        compactTileCounters.download(counters);
        storedPairs.updateSize((unsigned int) counters.back());
    }

    // Add the polarization energy.

    if (includeEnergy)
        polarizationEnergyKernel->execute(cc.getNumAtoms());

    // Compute the forces due to the reciprocal space PME calculation for induced dipoles.

    if (usePeriodic) {
        pmeTransformPotentialKernel->setArg(0, pmePhidp);
        pmeTransformPotentialKernel->execute(cc.getNumAtoms());
        pmeInducedForceKernel->execute(cc.getNumAtoms());
        pmeSelfEnergyKernel->execute(cc.getNumAtoms());
    }

    // Compute the pair interactions, if they are not computed by the default nonbonded kernel.

    if (useCompactPairs && (includeForces || includeEnergy))
        computeCompactNonbonded(includeEnergy);

    // Compute nonbonded exceptions.

    if (exceptionAtoms.isInitialized()) {
        if (nb.getUseCutoff()) {
            const int numEspTableArgs = (useHippoEspPackedDirectTable ? 3 : 6);
            setPeriodicBoxArgs(cc, computeExceptionsKernel, 28+(useESPKernel ? numEspTableArgs : 0)+(useEspDispersion ? 1 : 0));
        }
        computeExceptionsKernel->execute(exceptionAtoms.getSize());
    }

    // Record the current atom positions so we can tell later if they have changed.

    cc.getPosq().copyTo(lastPositions);
    multipolesAreValid = true;

    // Correction for the neutralizing plasma.

    if (usePeriodic) {
        Vec3 a, b, c;
        cc.getPeriodicBoxVectors(a, b, c);
        double volume = a[0] * b[1] * c[2];
        if (useESPKernel)
            return -totalCharge*totalCharge*cutoff*cutoff*hippoEspPlasmaEnergyFactor/(EPSILON0*volume);
        return -totalCharge*totalCharge/(8*EPSILON0*volume*pmeAlpha*pmeAlpha);
    }
    else
        return 0.0;
}

void CommonCalcHippoNonbondedForceKernel::computeInducedField(int optOrder) {
    NonbondedUtilities& nb = cc.getNonbondedUtilities();

    // The field itself is only needed to compute the dipoles of the next order.  The last evaluation, which uses the
    // final dipoles, just has to provide the reciprocal space potential.

    const bool needField = (optOrder < maxExtrapolationOrder-1);
    if (gridBricks) {
        // This stores the reciprocal space part of the field, so it must come before anything is added to it.

        computeGridPotential(brickSpreadInducedKernel);
        if (needField) {
            brickInducedFieldKernel->setArg(12, optOrder);
            gridBricks->executeGather(brickInducedFieldKernel);
        }
        else {
            brickInducedPotentialKernel->setArg(8, optOrder);
            gridBricks->executeGather(brickInducedPotentialKernel);
        }
    }
    if (needField) {
        if (!gridBricks)
            cc.clearBuffer(inducedField);
        if (compactFieldKernel[1])
            computeCompactField(true);
        else {
            if (nb.getUseCutoff()) {
                setPeriodicBoxArgs(cc, mutualFieldKernel, 6);
                mutualFieldKernel->setArg(11, (int) nb.getInteractingTiles().getSize());
            }
            mutualFieldKernel->execute(nb.getNumForceThreadBlocks()*fieldThreadBlockSize, fieldThreadBlockSize);
        }
        if (exceptionAtoms.isInitialized()) {
            if (nb.getUseCutoff())
                setPeriodicBoxArgs(cc, mutualFieldExceptionKernel, 4);
            mutualFieldExceptionKernel->execute(exceptionAtoms.getSize());
        }
    }
    if (usePeriodic && !gridBricks) {
        if (useFixedPointChargeSpreading())
            cc.clearBuffer(pmeGridLong);
        else
            cc.clearBuffer(pmeGrid1);
        if (useHippoEspCachedSpread) {
            const int numAtomBatches = (cc.getNumAtoms()+hippoEspCachedSpreadAtomsPerBlock-1)/hippoEspCachedSpreadAtomsPerBlock;
            pmeSpreadInducedDipolesCachedKernel->execute(numAtomBatches*hippoEspCachedSpreadBlockSize, hippoEspCachedSpreadBlockSize);
        }
        else
            pmeSpreadInducedDipolesKernel->execute(cc.getNumAtoms());
        if (useFixedPointChargeSpreading())
            pmeFinishSpreadChargeKernel->execute(pmeGrid1.getSize());
        fft->execFFT(pmeGrid1, pmeGrid2, true);
        pmeConvolutionKernel->execute(gridSizeX*gridSizeY*gridSizeZ, 256);
        if (useESPKernel) {
            static const int phiDerivativeOrder[20][3] = {
                {0, 0, 0},
                {1, 0, 0}, {0, 1, 0}, {0, 0, 1},
                {2, 0, 0}, {0, 2, 0}, {0, 0, 2},
                {1, 1, 0}, {1, 0, 1}, {0, 1, 1},
                {3, 0, 0}, {0, 3, 0}, {0, 0, 3},
                {2, 1, 0}, {2, 0, 1}, {1, 2, 0},
                {0, 2, 1}, {1, 0, 2}, {0, 1, 2},
                {1, 1, 1}
            };
            const int gridElements = gridSizeX*gridSizeY*gridSizeZ;
            if (useHippoEspWindowGather) {
                fft->execFFT(pmeGrid2, pmeGrid1, false);
                espInterpolateWindowDerivativesKernel->setArg(1, pmePhidp);
                espInterpolateWindowDerivativesKernel->setArg(2, optOrder == maxExtrapolationOrder-1 ? 20 : 10);
                espInterpolateWindowDerivativesKernel->execute(cc.getNumAtoms(), 64);
            }
            else {
            espCopyGridKernel->setArg(0, pmeGrid2);
            espCopyGridKernel->setArg(1, pmeGrid3);
            espCopyGridKernel->execute(gridElements, 256);
            if (useHippoEspPackedRecovery) {
                const int componentCount = (optOrder == maxExtrapolationOrder-1 ? 20 : 10);
                if (useHippoEspGeometryCache)
                    espInterpolatePhiPairCachedKernel->setArg(1, pmePhidp);
                else
                    espInterpolatePhiPairKernel->setArg(1, pmePhidp);
                for (int component = 0; component < componentCount; component += 2) {
                    espPrepareDerivativePairKernel->setArg(0, pmeGrid3);
                    espPrepareDerivativePairKernel->setArg(1, pmeGrid1);
                    for (int i = 0; i < 3; i++) {
                        espPrepareDerivativePairKernel->setArg(2+i, phiDerivativeOrder[component][i]);
                        espPrepareDerivativePairKernel->setArg(5+i, phiDerivativeOrder[component+1][i]);
                    }
                    espPrepareDerivativePairKernel->execute(gridElements, 256);
                    fft->execFFT(pmeGrid1, pmeGrid2, false);
                    if (useHippoEspGeometryCache) {
                        espInterpolatePhiPairCachedKernel->setArg(0, pmeGrid2);
                        espInterpolatePhiPairCachedKernel->setArg(2, component);
                        espInterpolatePhiPairCachedKernel->setArg(3, component+1);
                        executeHippoEspCachedPairGather(espInterpolatePhiPairCachedKernel, cc.getNumAtoms(), hippoEspOrder, hippoEspCachedGatherAtomsPerBlock);
                    }
                    else {
                        espInterpolatePhiPairKernel->setArg(0, pmeGrid2);
                        espInterpolatePhiPairKernel->setArg(2, component);
                        espInterpolatePhiPairKernel->setArg(3, component+1);
                        espInterpolatePhiPairKernel->execute(cc.getNumAtoms());
                    }
                }
            }
            else {
                espInterpolatePhiComponentKernel->setArg(1, pmePhidp);
                for (int component = 0; component < 20; component++) {
                    espCopyGridKernel->setArg(0, pmeGrid3);
                    espCopyGridKernel->setArg(1, pmeGrid1);
                    espCopyGridKernel->execute(gridElements, 256);
                    espApplyDerivativeKernel->setArg(0, pmeGrid1);
                    espApplyDerivativeKernel->setArg(1, phiDerivativeOrder[component][0]);
                    espApplyDerivativeKernel->setArg(2, phiDerivativeOrder[component][1]);
                    espApplyDerivativeKernel->setArg(3, phiDerivativeOrder[component][2]);
                    espApplyDerivativeKernel->execute(gridElements, 256);
                    fft->execFFT(pmeGrid1, pmeGrid2, false);
                    espInterpolatePhiComponentKernel->setArg(0, pmeGrid2);
                    espInterpolatePhiComponentKernel->setArg(2, component);
                    espInterpolatePhiComponentKernel->execute(cc.getNumAtoms());
                }
            }
            }
            espCopyPhiToExtrapolatedKernel->setArg(0, pmePhidp);
            espCopyPhiToExtrapolatedKernel->setArg(2, optOrder);
            espCopyPhiToExtrapolatedKernel->execute(10*cc.getNumAtoms());
        }
        else {
            fft->execFFT(pmeGrid2, pmeGrid1, false);
            pmeInducedPotentialKernel->setArg(2, optOrder);
            pmeInducedPotentialKernel->execute(cc.getNumAtoms());
        }
        if (needField)
            pmeRecordInducedFieldDipolesKernel->execute(cc.getNumAtoms());
    }
}

void CommonCalcHippoNonbondedForceKernel::computeExtrapolatedDipoles() {
    // Start by storing the direct dipoles as PT0

    recordInducedDipolesKernel->execute(cc.getNumAtoms());
    initExtrapolatedKernel->execute(extrapolatedDipole.getSize());

    // Recursively apply alpha.Tau to the µ_(n) components to generate µ_(n+1), and store the result

    for (int order = 1; order < maxExtrapolationOrder; ++order) {
        computeInducedField(order-1);
        iterateExtrapolatedKernel->setArg(0, order);
        iterateExtrapolatedKernel->execute(extrapolatedDipole.getSize());
    }

    // Take a linear combination of the µ_(n) components to form the total dipole

    computeExtrapolatedKernel->execute(extrapolatedDipole.getSize());
    computeInducedField(maxExtrapolationOrder-1);
}

void CommonCalcHippoNonbondedForceKernel::addTorquesToForces() {
    mapTorqueKernel->execute(cc.getNumAtoms());
}

void CommonCalcHippoNonbondedForceKernel::getInducedDipoles(ContextImpl& context, vector<Vec3>& dipoles) {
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

void CommonCalcHippoNonbondedForceKernel::ensureMultipolesValid(ContextImpl& context) {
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
    if (!multipolesAreValid) {
        ContextDeselector deselector(cc);
        context.calcForcesAndEnergy(false, false, context.getIntegrator().getIntegrationForceGroups());
    }
}

void CommonCalcHippoNonbondedForceKernel::getLabFramePermanentDipoles(ContextImpl& context, vector<Vec3>& dipoles) {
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

void CommonCalcHippoNonbondedForceKernel::copyParametersToContext(ContextImpl& context, const HippoNonbondedForce& force) {
    // Make sure the new parameters are acceptable.

    ContextSelector selector(cc);
    if (force.getNumParticles() != cc.getNumAtoms())
        throw OpenMMException("updateParametersInContext: The number of particles has changed");

    // Record the per-particle parameters.

    vector<double> coreChargeVec, valenceChargeVec, alphaVec, epsilonVec, dampingVec, c6Vec, pauliKVec, pauliQVec, pauliAlphaVec, polarizabilityVec;
    vector<double> localDipolesVec, localQuadrupolesVec;
    vector<mm_int4> multipoleParticlesVec;
    totalCharge = 0.0;
    for (int i = 0; i < numParticles; i++) {
        double charge, coreCharge, alpha, epsilon, damping, c6, pauliK, pauliQ, pauliAlpha, polarizability;
        int axisType, atomX, atomY, atomZ;
        vector<double> dipole, quadrupole;
        force.getParticleParameters(i, charge, dipole, quadrupole, coreCharge, alpha, epsilon, damping, c6, pauliK, pauliQ, pauliAlpha,
                                    polarizability, axisType, atomZ, atomX, atomY);
        totalCharge += charge;
        coreChargeVec.push_back(coreCharge);
        valenceChargeVec.push_back(charge-coreCharge);
        alphaVec.push_back(alpha);
        epsilonVec.push_back(epsilon);
        dampingVec.push_back(damping);
        c6Vec.push_back(c6);
        pauliKVec.push_back(pauliK);
        pauliQVec.push_back(pauliQ);
        pauliAlphaVec.push_back(pauliAlpha);
        polarizabilityVec.push_back(polarizability);
        multipoleParticlesVec.push_back(mm_int4(atomX, atomY, atomZ, axisType));
        for (int j = 0; j < 3; j++)
            localDipolesVec.push_back(dipole[j]);
        localQuadrupolesVec.push_back(quadrupole[0]);
        localQuadrupolesVec.push_back(quadrupole[1]);
        localQuadrupolesVec.push_back(quadrupole[2]);
        localQuadrupolesVec.push_back(quadrupole[4]);
        localQuadrupolesVec.push_back(quadrupole[5]);
    }
    int paddedNumAtoms = cc.getPaddedNumAtoms();
    for (int i = numParticles; i < paddedNumAtoms; i++) {
        coreChargeVec.push_back(0);
        valenceChargeVec.push_back(0);
        alphaVec.push_back(0);
        epsilonVec.push_back(0);
        dampingVec.push_back(0);
        c6Vec.push_back(0);
        pauliKVec.push_back(0);
        pauliQVec.push_back(0);
        pauliAlphaVec.push_back(0);
        polarizabilityVec.push_back(0);
        multipoleParticlesVec.push_back(mm_int4(0, 0, 0, 0));
        for (int j = 0; j < 3; j++)
            localDipolesVec.push_back(0);
        for (int j = 0; j < 5; j++)
            localQuadrupolesVec.push_back(0);
    }
    coreCharge.upload(coreChargeVec, true);
    valenceCharge.upload(valenceChargeVec, true);
    alpha.upload(alphaVec, true);
    epsilon.upload(epsilonVec, true);
    damping.upload(dampingVec, true);
    c6.upload(c6Vec, true);
    hasNonzeroC6 = any_of(c6Vec.begin(), c6Vec.end(), [] (double value) { return value != 0; });
    pauliK.upload(pauliKVec, true);
    pauliQ.upload(pauliQVec, true);
    pauliAlpha.upload(pauliAlphaVec, true);
    polarizability.upload(polarizabilityVec, true);
    multipoleParticles.upload(multipoleParticlesVec);
    localDipoles.upload(localDipolesVec, true);
    localQuadrupoles.upload(localQuadrupolesVec, true);

    // Record the per-exception parameters.

    vector<double> exceptionScaleVec[6];
    vector<mm_int2> exceptionAtomsVec;
    for (int i = 0; i < force.getNumExceptions(); i++) {
        int particle1, particle2;
        double multipoleMultipoleScale, dipoleMultipoleScale, dipoleDipoleScale, dispersionScale, repulsionScale, chargeTransferScale;
        force.getExceptionParameters(i, particle1, particle2, multipoleMultipoleScale, dipoleMultipoleScale, dipoleDipoleScale, dispersionScale, repulsionScale, chargeTransferScale);
        if (usePeriodic || multipoleMultipoleScale != 0 || dipoleMultipoleScale != 0 || dipoleDipoleScale != 0 || dispersionScale != 0 || repulsionScale != 0 || chargeTransferScale != 0) {
            exceptionAtomsVec.push_back(mm_int2(particle1, particle2));
            exceptionScaleVec[0].push_back(multipoleMultipoleScale);
            exceptionScaleVec[1].push_back(dipoleMultipoleScale);
            exceptionScaleVec[2].push_back(dipoleDipoleScale);
            exceptionScaleVec[3].push_back(dispersionScale);
            exceptionScaleVec[4].push_back(repulsionScale);
            exceptionScaleVec[5].push_back(chargeTransferScale);
        }
    }
    if (exceptionAtomsVec.size() > 0) {
        if (!exceptionAtoms.isInitialized() || exceptionAtoms.getSize() != exceptionAtomsVec.size())
            throw OpenMMException("updateParametersInContext: The number of exceptions has changed");
        exceptionAtoms.upload(exceptionAtomsVec);
        for (int i = 0; i < 6; i++)
            exceptionScales[i].upload(exceptionScaleVec[i], true);
    }
    else if (exceptionAtoms.isInitialized())
        throw OpenMMException("updateParametersInContext: The number of exceptions has changed");
    cc.invalidateMolecules();
    multipolesAreValid = false;
}

void CommonCalcHippoNonbondedForceKernel::getPMEParameters(double& alpha, int& nx, int& ny, int& nz) const {
    alpha = pmeAlpha;
    nx = gridSizeX;
    ny = gridSizeY;
    nz = gridSizeZ;
}

void CommonCalcHippoNonbondedForceKernel::getDPMEParameters(double& alpha, int& nx, int& ny, int& nz) const {
    // With the 1/r^6 ESP mesh: alpha 0 and the size of that mesh.
    alpha = dpmeAlpha;
    nx = dispersionGridSizeX;
    ny = dispersionGridSizeY;
    nz = dispersionGridSizeZ;
}

void CommonCalcHippoNonbondedForceKernel::createGridBrickKernels(const string& source, const GridBricks::Window& window) {
    const bool useGridConvolution = (GridConvolution::supportsSize(gridSizeX) && GridConvolution::supportsSize(gridSizeY) && GridConvolution::supportsSize(gridSizeZ));
    gridBricks.reset(new GridBricks(cc, numParticles, gridSizeX, gridSizeY, gridSizeZ, window, {{2, 1}, {1, 1}},
            useGridConvolution ? cc.getCacheBlockSize() : 0));
    if (useGridConvolution)
        gridConvolution.reset(new GridConvolution(cc, *gridBricks, gridConvolutionSource, true, 1/hippoEspArgScale));
    map<string, string> defines = gridBricks->getDefines();
    defines["HIPPO"] = "1";
    defines["GRID_TYPE"] = "real";
    defines["ESP_SELF_DIPOLE_FIELD_SCALE"] = cc.doubleToString(-hippoEspCoeffsHost->dipole_far_field_A0/pow(cutoff, 3));
    ComputeProgram program = cc.compileProgram(gridBricks->getWindowSource()+source, defines);
    gridBricks->createKernels(program, cc.getPosq());
    brickSpreadFixedKernel = program->createKernel("spreadFixedMultipoles");
    brickSpreadFixedKernel->addArg();
    brickSpreadFixedKernel->addArg(coreCharge);
    brickSpreadFixedKernel->addArg(valenceCharge);
    brickSpreadFixedKernel->addArg(fracDipoles);
    brickSpreadFixedKernel->addArg(fracQuadrupoles);
    brickSpreadFixedKernel->addArg(gridBricks->getBrickGrid());
    gridBricks->addAtomArgs(brickSpreadFixedKernel);
    brickSpreadInducedKernel = program->createKernel("spreadInducedDipoles");
    brickSpreadInducedKernel->addArg();
    brickSpreadInducedKernel->addArg(inducedDipole);
    brickSpreadInducedKernel->addArg(gridBricks->getBrickGrid());
    gridBricks->addAtomArgs(brickSpreadInducedKernel);
    brickFixedPotentialKernel = program->createKernel("gatherFixedPotential");
    brickFixedPotentialKernel->addArg(pmeGrid1);
    brickFixedPotentialKernel->addArg(pmePhi);
    brickFixedPotentialKernel->addArg(field);
    brickFixedPotentialKernel->addArg(labDipoles);
    gridBricks->addAtomArgs(brickFixedPotentialKernel);
    brickInducedFieldKernel = program->createKernel("gatherInducedField");
    brickInducedFieldKernel->addArg(pmeGrid1);
    brickInducedFieldKernel->addArg(extrapolatedPhi);
    brickInducedFieldKernel->addArg(inducedField);
    brickInducedFieldKernel->addArg(inducedDipole);
    gridBricks->addAtomArgs(brickInducedFieldKernel);
    brickInducedPotentialKernel = program->createKernel("gatherInducedPotential");
    brickInducedPotentialKernel->addArg(pmeGrid1);
    brickInducedPotentialKernel->addArg(extrapolatedPhi);
    brickInducedPotentialKernel->addArg(pmePhidp);
    gridBricks->addAtomArgs(brickInducedPotentialKernel);
    for (int i = 0; i < 3; i++) {
        brickSpreadInducedKernel->addArg();
        brickFixedPotentialKernel->addArg();
        brickInducedFieldKernel->addArg();
    }
    brickInducedFieldKernel->addArg();
    brickInducedPotentialKernel->addArg();
}

void CommonCalcHippoNonbondedForceKernel::computeGridPotential(ComputeKernel& spreadKernel) {
    if (gridConvolution) {
        gridConvolution->spreadAndExecute(spreadKernel, pmeGrid1);
        return;
    }
    gridBricks->executeSpread(spreadKernel);
    gridBricks->sumBricks(pmeGrid1, GridBricks::RealGrid);
    fft->execFFT(pmeGrid1, pmeGrid2, true);
    pmeConvolutionKernel->execute(gridSizeX*gridSizeY*gridSizeZ, 256);
    fft->execFFT(pmeGrid2, pmeGrid1, false);
}

void CommonCalcHippoNonbondedForceKernel::createDispersionBrickKernels(const string& source, const GridBricks::Window& window, double selfEnergyScale, double dispersionBandLimit) {
    const bool useGridConvolution = (GridConvolution::supportsSize(dispersionGridSizeX) && GridConvolution::supportsSize(dispersionGridSizeY) &&
            GridConvolution::supportsSize(dispersionGridSizeZ));
    dispersionBricks.reset(new GridBricks(cc, numParticles, dispersionGridSizeX, dispersionGridSizeY, dispersionGridSizeZ, window, {{0, 1}},
            useGridConvolution ? cc.getCacheBlockSize() : 0));
    if (useGridConvolution)
        dispersionConvolution.reset(new GridConvolution(cc, *dispersionBricks, gridConvolutionSource, true, dispersionBandLimit));
    map<string, string> defines = dispersionBricks->getDefines();
    defines["WEIGHT_TYPE"] = "real";
    defines["WEIGHT(atom)"] = "weight[atom]";
    defines["FORCE_SCALE"] = "1";
    defines["INTERPOLATE_ENERGY"] = "1";
    defines["ENERGY_SCALE"] = "(-0.5)";
    defines["SELF_ENERGY_SCALE"] = cc.doubleToString(selfEnergyScale);
    ComputeProgram program = cc.compileProgram(dispersionBricks->getWindowSource()+source, defines);
    dispersionBricks->createKernels(program, cc.getPosq());
    brickSpreadDispersionKernel = program->createKernel("spreadScalar");
    brickSpreadDispersionKernel->addArg();
    brickSpreadDispersionKernel->addArg(c6);
    brickSpreadDispersionKernel->addArg(dispersionBricks->getBrickGrid());
    dispersionBricks->addAtomArgs(brickSpreadDispersionKernel);
    brickDispersionForceKernel = program->createKernel("gatherScalar");
    brickDispersionForceKernel->addArg(espDispGrid);
    brickDispersionForceKernel->addArg(c6);
    brickDispersionForceKernel->addArg(cc.getLongForceBuffer());
    brickDispersionForceKernel->addArg(cc.getEnergyBuffer());
    dispersionBricks->addAtomArgs(brickDispersionForceKernel);
    for (int i = 0; i < 3; i++)
        brickDispersionForceKernel->addArg();
}

// Atoms per block of the cooperative dispersion spread kernel, which uses one thread per stencil point of an atom.
static int espDispSpreadAtomsPerBlock(int order) {
    return max(1, 256/order);
}

void CommonCalcHippoNonbondedForceKernel::initializeEspDispersion() {
    const auto hippoD6Coeffs = hippoD6C3::get(this);
    const hippopswf::EspCoefficients& esp = *espDispCoeffs;
    const bool useDouble = cc.getUseDoublePrecision();
    const int elementSize = (useDouble ? sizeof(double) : sizeof(float));
    const int nx = dispersionGridSizeX, ny = dispersionGridSizeY, nz = dispersionGridSizeZ;
    const int gridElements = nx*ny*nz;
    const int complexElements = nx*ny*(nz/2+1);

    // The transform of the long-range kernel up to its band limit c/rc, on a uniform |k| table.
    EspDispersion::MultiplierTable table;
    if (hippoD6Coeffs) {
        table.dk = hippoD6Coeffs->qmax/(cutoff*hippoD6Coeffs->nodes);
        espDispMultiplierTable.initialize<double>(cc, hippoD6Coeffs->fourier.size(), "espDispMultiplierTable");
        espDispMultiplierTable.upload(hippoD6Coeffs->fourier);
    }
    else {
        table = EspDispersion::buildPeriodicTable6(*espDispWindow, esp.c_w, cutoff);
        espDispMultiplierTable.initialize<float>(cc, table.values.size(), "espDispMultiplierTable");
        espDispMultiplierTable.upload(table.values);
    }

    // Grids (a separate real/complex pair for the R2C transform) and the window.
    espDispGrid.initialize(cc, gridElements, elementSize, "espDispGrid");
    espDispComplexGrid.initialize(cc, complexElements, 2*elementSize, "espDispComplexGrid");
    if (useFixedPointChargeSpreading())
        espDispGridLong.initialize(cc, gridElements, sizeof(long long), "espDispGridLong");
    espDispSpreadCoeffs.initialize(cc, esp.spread_coeffs.size(), elementSize, "espDispSpreadCoeffs");
    espDispSpreadDerCoeffs.initialize(cc, esp.spread_der_coeffs.size(), elementSize, "espDispSpreadDerCoeffs");
    espDispInvModuliX.initialize(cc, nx, elementSize, "espDispInvModuliX");
    espDispInvModuliY.initialize(cc, ny, elementSize, "espDispInvModuliY");
    espDispInvModuliZ.initialize(cc, nz, elementSize, "espDispInvModuliZ");
    // compute_pswf_inv_moduli_hippo, not compute_pswf_inv_moduli_with_options: on an odd grid the latter overwrites
    // entry (n-1)/2 with the value for |k| = (n+1)/2 (0 here), zeroing one of the two Hermitian +-(n-1)/2 planes.
    // Same normalisation and threshold otherwise.
    hippopswf::Prolate0Data pdataW;
    if (!hippoD6Coeffs)
        pdataW = hippopswf::prolate0_prepare(esp.c_w);
    if (useDouble) {
        espDispSpreadCoeffs.upload(vector<double>(esp.spread_coeffs.begin(), esp.spread_coeffs.end()));
        espDispSpreadDerCoeffs.upload(vector<double>(esp.spread_der_coeffs.begin(), esp.spread_der_coeffs.end()));
        espDispInvModuliX.upload((hippoD6Coeffs ? hippoD6C3::inverseModuli<double>(*hippoD6Coeffs, nx) : hippopswf::compute_pswf_inv_moduli_hippo<double>(nx, esp.P, pdataW, esp.c_w, esp.lambda_w)));
        espDispInvModuliY.upload((hippoD6Coeffs ? hippoD6C3::inverseModuli<double>(*hippoD6Coeffs, ny) : hippopswf::compute_pswf_inv_moduli_hippo<double>(ny, esp.P, pdataW, esp.c_w, esp.lambda_w)));
        espDispInvModuliZ.upload((hippoD6Coeffs ? hippoD6C3::inverseModuli<double>(*hippoD6Coeffs, nz) : hippopswf::compute_pswf_inv_moduli_hippo<double>(nz, esp.P, pdataW, esp.c_w, esp.lambda_w)));
    }
    else {
        espDispSpreadCoeffs.upload(esp.spread_coeffs);
        espDispSpreadDerCoeffs.upload(esp.spread_der_coeffs);
        espDispInvModuliX.upload((hippoD6Coeffs ? hippoD6C3::inverseModuli<float>(*hippoD6Coeffs, nx) : hippopswf::compute_pswf_inv_moduli_hippo<float>(nx, esp.P, pdataW, esp.c_w, esp.lambda_w)));
        espDispInvModuliY.upload((hippoD6Coeffs ? hippoD6C3::inverseModuli<float>(*hippoD6Coeffs, ny) : hippopswf::compute_pswf_inv_moduli_hippo<float>(ny, esp.P, pdataW, esp.c_w, esp.lambda_w)));
        espDispInvModuliZ.upload((hippoD6Coeffs ? hippoD6C3::inverseModuli<float>(*hippoD6Coeffs, nz) : hippopswf::compute_pswf_inv_moduli_hippo<float>(nz, esp.P, pdataW, esp.c_w, esp.lambda_w)));
    }

    // Kernels (espDispersion.cc compiled alone).
    map<string, string> defines;
    defines["NUM_ATOMS"] = cc.intToString(numParticles);
    defines["PADDED_NUM_ATOMS"] = cc.intToString(cc.getPaddedNumAtoms());
    defines["M_PI"] = cc.doubleToString(M_PI);
    defines["ESP_DISP_ORDER"] = cc.intToString(esp.P);
    // P5 uses one thread per z stencil lane, with the same contribution order.
    const bool zLaneSpread = hippoD6Coeffs && hippoEspOrder == 5;
    const bool cooperativeSpread = !hippoD6Coeffs;
    if (cooperativeSpread)
        defines["ESP_DISP_ATOMS_PER_BLOCK"] = cc.intToString(espDispSpreadAtomsPerBlock(esp.P));
    defines["ESP_DISP_POLY_ORDER"] = cc.intToString(esp.spread_poly_order);
    defines["ESP_DISP_DER_POLY_ORDER"] = cc.intToString(esp.spread_der_poly_order);
    defines["ESP_DISP_GRID_SIZE_X"] = cc.intToString(nx);
    defines["ESP_DISP_GRID_SIZE_Y"] = cc.intToString(ny);
    defines["ESP_DISP_GRID_SIZE_Z"] = cc.intToString(nz);
    defines["ESP_DISP_TABLE_SIZE"] = cc.intToString(hippoD6Coeffs ? hippoD6Coeffs->fourier.size() : table.values.size());
    defines["ESP_DISP_SELF"] = cc.doubleToString(hippoD6Coeffs ? hippoD6Coeffs->self : EspDispersion::S6(*espDispWindow, 0.0)/pow(cutoff, 6.0));
    if (useFixedPointChargeSpreading())
        defines["USE_FIXED_POINT_CHARGE_SPREADING"] = "1";
    ComputeProgram program = cc.compileProgram(hippoD6C3::dispersionSource(CommonAmoebaKernelSources::espDispersion, hippoD6Coeffs)+
            (zLaneSpread ? CommonAmoebaKernelSources::hippoD6ZLaneSpread :
             cooperativeSpread ? CommonAmoebaKernelSources::espDispersionSpread : string()), defines);
    espDispSpreadKernel = program->createKernel(zLaneSpread ? "gridSpreadScalarEspZLanes" :
            cooperativeSpread ? "gridSpreadScalarEspCooperative" : "gridSpreadScalarEsp");
    espDispConvolutionKernel = program->createKernel("espDispersionConvolution");
    espDispGatherKernel = program->createKernel("gridGatherScalarEsp");
    // The reciprocal cell vectors (arguments 3-5 of the spread and convolution kernels, 5-7 of the gather) are set by
    // computeEspDispersion(), since a periodic box can change.
    espDispSpreadKernel->addArg(cc.getPosq());
    espDispSpreadKernel->addArg(c6);
    if (useFixedPointChargeSpreading()) {
        espDispSpreadKernel->addArg(espDispGridLong);
        espDispFinishSpreadKernel = program->createKernel("finishSpreadScalarEsp");
        espDispFinishSpreadKernel->addArg(espDispGridLong);
        espDispFinishSpreadKernel->addArg(espDispGrid);
    }
    else
        espDispSpreadKernel->addArg(espDispGrid);
    for (int i = 0; i < 3; i++)
        espDispSpreadKernel->addArg();
    espDispSpreadKernel->addArg(espDispSpreadCoeffs);
    espDispConvolutionKernel->addArg(espDispComplexGrid);
    espDispConvolutionKernel->addArg(espDispMultiplierTable);
    if (hippoD6Coeffs || useDouble)
        espDispConvolutionKernel->addArg(1/table.dk);
    else
        espDispConvolutionKernel->addArg((float) (1/table.dk));
    for (int i = 0; i < 3; i++)
        espDispConvolutionKernel->addArg();
    espDispConvolutionKernel->addArg(espDispInvModuliX);
    espDispConvolutionKernel->addArg(espDispInvModuliY);
    espDispConvolutionKernel->addArg(espDispInvModuliZ);
    if (hippoD6Coeffs && hippoD6Coeffs->automatic)
        espDispConvolutionKernel->addArg(static_cast<int>(hippoD6Coeffs->fourier.size()));
    espDispGatherKernel->addArg(espDispGrid);
    espDispGatherKernel->addArg(cc.getPosq());
    espDispGatherKernel->addArg(c6);
    espDispGatherKernel->addArg(cc.getLongForceBuffer());
    espDispGatherKernel->addArg(cc.getEnergyBuffer());
    for (int i = 0; i < 3; i++)
        espDispGatherKernel->addArg();
    espDispGatherKernel->addArg(espDispSpreadCoeffs);
    espDispGatherKernel->addArg(espDispSpreadDerCoeffs);
    GridBricks::Window window;
    window.order = esp.P;
    window.coefficients = {esp.spread_coeffs, esp.spread_der_coeffs};
    window.centered = (hippoD6Coeffs != nullptr);
    if (gridBricks && GridBricks::supportsGrid(window.order, 1, nx, ny, nz)) {
        // The table contains the multiplier up to its band limit.  The one for the C3 window covers the full grid.

        const double selfEnergyScale = 0.5*(hippoD6Coeffs ? hippoD6Coeffs->self : EspDispersion::S6(*espDispWindow, 0.0)/pow(cutoff, 6.0));
        const double bandLimit = (hippoD6Coeffs ? numeric_limits<double>::infinity() : table.dk*table.values.size()/(2*M_PI));
        createDispersionBrickKernels(dispersionBrickSource, window, selfEnergyScale, bandLimit);
    }
    if (!dispersionConvolution)
        espDispFFT = cc.createFFT(nx, ny, nz, true);
    if (hippoD6Coeffs && hippoNearCache::reportSettings())
        std::cerr << "HIPPO_D6_C3_CONFIG " << hippoD6C3::evidence(*hippoD6Coeffs, hippoEspOrder, nx, ny, nz,
                getPrecisionName(cc), useBlackwellStandardEsp) << std::endl;
}

void CommonCalcHippoNonbondedForceKernel::computeEspDispersion() {
    const auto hippoD6Coeffs = hippoD6C3::get(this);
    const int gridElements = dispersionGridSizeX*dispersionGridSizeY*dispersionGridSizeZ;
    mm_double4 recip[3];
    cc.computeReciprocalBoxVectors(recip);
    if (hippoD6Coeffs) {
        double matrix[3][3];
        for (int i=0; i<3; i++) {matrix[i][0]=recip[i].x; matrix[i][1]=recip[i].y; matrix[i][2]=recip[i].z;}
        const double required = hippoD6C3::requiredCoverage(*hippoD6Coeffs, matrix, dispersionGridSizeX,
                dispersionGridSizeY, dispersionGridSizeZ);
        if (required >= hippoD6Coeffs->qmax) {
            if (!hippoD6Coeffs->automatic)
                throw OpenMMException("HIPPO D6 C3: compact Fourier qmax does not cover represented FFT cube; box rejected");
            hippoD6C3::extendFourier(*hippoD6Coeffs, required);
            espDispMultiplierTable.resize(hippoD6Coeffs->fourier.size());
            espDispMultiplierTable.upload(hippoD6Coeffs->fourier);
            espDispConvolutionKernel->setArg(1, espDispMultiplierTable);
            espDispConvolutionKernel->setArg(9, static_cast<int>(hippoD6Coeffs->fourier.size()));
        }
    }
    for (int i = 0; i < 3; i++) {
        if (cc.getUseDoublePrecision()) {
            espDispSpreadKernel->setArg(3+i, recip[i]);
            espDispConvolutionKernel->setArg(3+i, recip[i]);
            espDispGatherKernel->setArg(5+i, recip[i]);
        }
        else {
            const mm_float4 r((float) recip[i].x, (float) recip[i].y, (float) recip[i].z, 0);
            espDispSpreadKernel->setArg(3+i, r);
            espDispConvolutionKernel->setArg(3+i, r);
            espDispGatherKernel->setArg(5+i, r);
        }
    }
    if (dispersionBricks) {
        mm_float4 box[3], recipBox[3];
        Vec3 vectors[3];
        cc.getPeriodicBoxVectors(vectors[0], vectors[1], vectors[2]);
        for (int i = 0; i < 3; i++) {
            box[i] = mm_float4((float) vectors[i][0], (float) vectors[i][1], (float) vectors[i][2], 0);
            recipBox[i] = mm_float4((float) recip[i].x, (float) recip[i].y, (float) recip[i].z, 0);
            brickDispersionForceKernel->setArg(9+i, recipBox[i]);
        }
        const int numComplexElements = dispersionGridSizeX*dispersionGridSizeY*(dispersionGridSizeZ/2+1);
        dispersionBricks->sortAtoms(box, recipBox);
        if (dispersionConvolution) {
            dispersionConvolution->updateMultiplier(vectors, espDispComplexGrid, [&]() {
                espDispConvolutionKernel->execute(numComplexElements, 256);
            });
            dispersionConvolution->spreadAndExecute(brickSpreadDispersionKernel, espDispGrid);
        }
        else {
            dispersionBricks->executeSpread(brickSpreadDispersionKernel);
            dispersionBricks->sumBricks(espDispGrid, GridBricks::RealGrid);
            espDispFFT->execFFT(espDispGrid, espDispComplexGrid, true);
            espDispConvolutionKernel->execute(numComplexElements, 256);
            espDispFFT->execFFT(espDispComplexGrid, espDispGrid, false);
        }
        dispersionBricks->executeGather(brickDispersionForceKernel);
        return;
    }
    if (useFixedPointChargeSpreading())
        cc.clearBuffer(espDispGridLong);
    else
        cc.clearBuffer(espDispGrid);
    if (hippoD6Coeffs) {
        if (hippoEspOrder == 5) {
            const int points = espDispCoeffs->P;
            if (cc.getNumAtoms() > std::numeric_limits<int>::max()/points)
                throw OpenMMException("Periodic HIPPO ESP dispersion launch is too large");
            espDispSpreadKernel->execute(cc.getNumAtoms()*points, 128);
        }
        else
            espDispSpreadKernel->execute(cc.getNumAtoms());
    }
    else {
        const int atomsPerBlock = espDispSpreadAtomsPerBlock(espDispCoeffs->P);
        const int numBatches = (cc.getNumAtoms()+atomsPerBlock-1)/atomsPerBlock;
        espDispSpreadKernel->execute(numBatches*atomsPerBlock*espDispCoeffs->P, atomsPerBlock*espDispCoeffs->P);
    }
    if (useFixedPointChargeSpreading())
        espDispFinishSpreadKernel->execute(gridElements, 256);
    espDispFFT->execFFT(espDispGrid, espDispComplexGrid, true);
    espDispConvolutionKernel->execute(dispersionGridSizeX*dispersionGridSizeY*(dispersionGridSizeZ/2+1), 256);
    espDispFFT->execFFT(espDispComplexGrid, espDispGrid, false);
    espDispGatherKernel->execute(cc.getNumAtoms());
}
