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
#include "HippoD6C3Coefficients.h"
#include "HippoMeasuredADRuntime.h"
#include "HippoNearRuntime.h"
#include "HippoD6Spread.h"
extern "C" int hippo_measured_ad_update(void* context, const HippoMeasuredADWindow* window,
                                       char* evidence, size_t capacity) {
    return hippoMeasuredAD::update(context, window, evidence, capacity);
}

#include "openmm/common/ContextSelector.h"
#include "openmm/internal/ContextImpl.h"
#include "openmm/internal/HippoNonbondedForceImpl.h"
#include "openmm/internal/NonbondedForceImpl.h"
#include "SimTKOpenMMRealType.h"
#include <algorithm>
#include <cmath>
#include <cstdlib>
#include <iomanip>
#include <iostream>
#include <locale>
#include <limits>
#include <map>
#include <sstream>
#include <vector>

using namespace OpenMM;
using namespace std;

namespace {

// Explicit small-box control; default and every other physical setting stay unchanged.
static int hippoPlainH2kMinimum(int order, int particles) {
    const char* value = std::getenv("OPENMM_HIPPO_PLAIN_H2K_COULOMB_MIN_GRID");
    if (value == NULL) return std::max(32, 2*order);
    if (particles != 2685)
        throw OpenMMException("OPENMM_HIPPO_PLAIN_H2K_COULOMB_MIN_GRID is restricted to the 2685-atom H2k input");
    if (std::string(value) == "16") return std::max(16, 2*order);
    if (std::string(value) == "2P") return 2*order;
    throw OpenMMException("OPENMM_HIPPO_PLAIN_H2K_COULOMB_MIN_GRID must be exactly 16 or 2P");
}
static std::string hippoPlainH2kEvidence(std::string body, int minimum) {
    if (body.empty() || body.back() != '}') throw OpenMMException("Invalid HIPPO host evidence");
    body.pop_back();
    body += ",\"h2k_coulomb_min_grid\":"+std::to_string(minimum)+",\"h2k_grid_control\":"+(minimum != 32 ? "true" : "false")+"}";
    return body;
}

static double hippoPlainDiagIndependentScale(const char* name,double fallback) {
    const char* value=std::getenv(name);
    if(value==NULL)return fallback;
    std::istringstream input(value);input.imbue(std::locale::classic());
    double scale=0;input>>std::noskipws>>scale;
    if(!input||!input.eof()||!std::isfinite(scale)||scale<0.5||scale>3.0)
        throw OpenMMException(std::string(name)+" must be finite in [0.5,3.0] without whitespace or trailing text");
    return scale;
}

// Isolated plain-PSWF experiment; validate before ESP coefficient allocation.
static int hippoPlainPswfOrder() {
    const char* value = std::getenv("OPENMM_HIPPO_PLAIN_ORDER");
    if (value == NULL) return 5;
    if (std::string(value) == "5") return 5;
    if (std::string(value) == "6") return 6;
    if (std::string(value) == "7") return 7;
    throw OpenMMException("OPENMM_HIPPO_PLAIN_ORDER must be exactly 5, 6, or 7");
}
static double hippoPlainPswfGridScale() {
    const char* value = std::getenv("OPENMM_HIPPO_PLAIN_GRID_SCALE");
    if (value == NULL) return 1.0;
    std::istringstream input(value);
    input.imbue(std::locale::classic());
    double scale = 0.0;
    input >> std::noskipws >> scale;
    if (!input || !input.eof() || !std::isfinite(scale) || scale < 0.5 || scale > 3.0)
        throw OpenMMException("OPENMM_HIPPO_PLAIN_GRID_SCALE must be a finite number in [0.5,3.0] without whitespace or trailing text");
    return scale;
}
static std::string hippoPlainDiagConfigJson(int chargeOrder, int dispOrder, double coulombScale, double dispersionScale,
        const std::vector<int>& chargeGrid, const std::vector<int>& dispGrid,
        double cs, double cw, double dispCs, double dispCw, double alpha, double dispAlpha,
        bool useDouble, bool useMixed, bool dispersionUsesEsp, int chargeTerms, int dispTerms) {
    std::ostringstream out;
    out.imbue(std::locale::classic());
    out << std::setprecision(17);
    const char* precision = (useDouble ? "double" : (useMixed ? "mixed" : "single"));
    out << "{\"model\":\"hippo\",\"method\":\"ESP\",\"periodic\":true,\"taper\":0"
        << ",\"P_charge\":" << chargeOrder << ",\"P_disp\":" << dispOrder
        << ",\"coulomb_poly_terms\":" << chargeTerms << ",\"dispersion_poly_terms\":" << dispTerms << ",\"requested_coulomb_grid_scale\":" << coulombScale << ",\"requested_dispersion_grid_scale\":" << dispersionScale << ",\"c_s\":" << cs << ",\"c_w\":" << cw
        << ",\"electrostatic_alpha\":" << alpha << ",\"dispersion_alpha\":" << dispAlpha
        << ",\"precision\":\"" << precision << "\",\"dispersion_uses_esp\":" << (dispersionUsesEsp ? "true" : "false");
    out << ",\"window_fit_policy\":{\"coulomb_q0_factor\":0.0001,\"dispersion_factor\":0.01,\"physical_split_tolerance_unchanged\":true}";
    out << ",\"electrostatic_grid\":[" << chargeGrid[0] << ',' << chargeGrid[1] << ',' << chargeGrid[2] << ']'
        << ",\"dispersion_grid\":[" << dispGrid[0] << ',' << dispGrid[1] << ',' << dispGrid[2] << ']';
    out << ",\"channels\":{\"electrostatic\":{\"P\":" << chargeOrder
        << ",\"requested_grid_scale\":" << coulombScale << ",\"c_s\":" << cs << ",\"c_w\":" << cw << ",\"alpha_per_nm\":" << alpha
        << ",\"grid\":[" << chargeGrid[0] << ',' << chargeGrid[1] << ',' << chargeGrid[2] << "]},"
        << "\"dispersion\":{\"P\":" << dispOrder << ",\"c_s\":" << dispCs << ",\"c_w\":" << dispCw
        << ",\"requested_grid_scale\":" << dispersionScale << ",\"alpha_per_nm\":" << dispAlpha
        << ",\"grid\":[" << dispGrid[0] << ',' << dispGrid[1] << ',' << dispGrid[2] << "]}}}";
    return out.str();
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
        if (charge1 != charge2 || coreCharge1 != coreCharge2 || alpha1 != alpha2 || epsilon1 != epsilon1 || damping1 != damping2 || c61 != c62 ||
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

CommonCalcHippoNonbondedForceKernel::~CommonCalcHippoNonbondedForceKernel() {
    hippoNearRuntime::release(this);
    hippoD6Spread::release(this);
    hippoMeasuredAD::release(this);
    hippoC3::release(this);
    hippoD6C3::release(this);
}

void CommonCalcHippoNonbondedForceKernel::initialize(const System& system, const HippoNonbondedForce& force) {
    ContextSelector selector(cc);
    extrapolationCoefficients = force.getExtrapolationCoefficients();
    if (extrapolationCoefficients.empty())
        throw OpenMMException("HippoNonbondedForce: at least one extrapolation coefficient is required");
    usePeriodic = (force.getNonbondedMethod() == HippoNonbondedForce::PME);
    useESPKernel = (usePeriodic && force.getReciprocalSpaceKernelType() == HippoNonbondedForce::ESPKernel);
    ewaldErrorTolerance = force.getEwaldErrorTolerance();
    // Isolated plain-PSWF candidate: same differentiated-polynomial/cache paths;
    // requested P applies to both ESP channels, with c_w = c_s.
    useEspDispersion = (useESPKernel && supportsEspDispersion() && cc.getNumContexts() == 1);
    useDispersionPme = (usePeriodic && !useEspDispersion);
    const int hippoEspTaper = 0;
    const int hippoPlainOrder = (useESPKernel ? hippoPlainPswfOrder() : 5);
    const double hippoPlainGridScale = (usePeriodic && useESPKernel ? hippoPlainPswfGridScale() : 1.0);
    const double hippoPlainCoulombGridScale = (usePeriodic && useESPKernel ? hippoPlainDiagIndependentScale("OPENMM_HIPPO_PLAIN_COULOMB_GRID_SCALE", hippoPlainGridScale) : 1.0);
    const double hippoPlainDispersionGridScale = (usePeriodic && useESPKernel ? hippoPlainDiagIndependentScale("OPENMM_HIPPO_PLAIN_DISPERSION_GRID_SCALE", hippoPlainGridScale) : 1.0);
    const int hippoPlainH2kMinGrid = (usePeriodic && useESPKernel ? hippoPlainH2kMinimum(hippoPlainOrder, system.getNumParticles()) : 32);
    // OPENMM_HIPPO_C3_COEFFICIENTS and OPENMM_HIPPO_C3_GRID are an explicit paired opt-in.
    const auto hippoC3Coeffs = hippoC3::configure(this, hippoPlainOrder, force.getCutoffDistance(), usePeriodic, useESPKernel, cc.getUseMixedPrecision(), useEspDispersion && cc.getNumContexts()==1, force.getEwaldErrorTolerance());
    const auto hippoD6Coeffs = hippoD6C3::configure(this, hippoC3Coeffs);
    if (useESPKernel) {
        const bool cachedCuda = (getPlatform().getName() == "CUDA");
        useHippoEspPackedRecovery = cachedCuda;
        useHippoEspGeometryCache = cachedCuda;
        useHippoEspCachedSpread = cachedCuda;
        useHippoEspPackedDirectTable = !cc.getUseDoublePrecision();
        useHippoEspWindowGather = true;
    }
    const bool hippoNearEnabled = hippoNearRuntime::narrowFromEnvironment(useESPKernel,
            bool(hippoC3Coeffs && hippoC3Coeffs->nearMode == "table"),
            cc.getUseMixedPrecision(), useHippoEspPackedDirectTable, hippoDirectTablePoints);
    const auto hippoNearCacheResult = hippoNearCache::configureFromEnvironment();
    std::cerr << "HIPPO_NEAR_OPT_CACHE " << hippoNearCache::encode(hippoNearCacheResult) << std::endl;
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
        const bool scalarTable=hippoC3Coeffs && hippoC3Coeffs->nearMode=="c5-hermite";
        if (!isfinite(tolerance) || tolerance < 5e-7 || tolerance > 0.1)
            throw OpenMMException("HippoNonbondedForce: ESP requires an Ewald error tolerance between 5e-7 and 0.1");
        // The direct-space split tables are interpolated linearly, energy and force from separate tables, so their spacing
        // sets an energy-force inconsistency.  4096 points keep it small.
        hippoDirectTablePoints = hippopswf::HIPPO_DIRECT_TABLE_POINTS;
        const int espP = hippoPlainOrder;
        hippoEspCoeffs = hippopswf::build_esp_coefficients(tolerance, espP, hippoEspTaper, 1.0);
        if (hippoC3Coeffs) hippoC3::apply(*hippoC3Coeffs, hippoEspCoeffs);
        haveHippoEspCoeffs = true;
        hippoEspOrder = hippoEspCoeffs.P;
        hippoEspSpreadPolyOrder = hippoEspCoeffs.spread_poly_order;
        hippoEspSpreadDerPolyOrder = hippoEspCoeffs.spread_der_poly_order;
        hippoEspSpreadDer2PolyOrder = hippoEspCoeffs.spread_der2_poly_order;
        hippoEspSpreadDer3PolyOrder = hippoEspCoeffs.spread_der3_poly_order;
        hippoEspSplitChebOrder = hippoEspCoeffs.split_fourier_cheb_order;
        hippoEspArgScale = 2.0*M_PI*force.getCutoffDistance()/(hippoC3Coeffs ? hippoC3Coeffs->qCut : hippoEspCoeffs.c_s);
        hippoEspPlasmaEnergyFactor = hippoEspCoeffs.plasma_energy_factor;
        hippoEspBn0EnergyTable.initialize(cc, hippoDirectTablePoints+4, sizeof(float), "hippoEspBn0EnergyTable");
        hippoEspBn1ScaleTable.initialize(cc, hippoDirectTablePoints+4, sizeof(float), "hippoEspBn1ScaleTable");
        hippoEspBn2ScaleTable.initialize(cc, hippoDirectTablePoints+4, sizeof(float), "hippoEspBn2ScaleTable");
        hippoEspBn3ScaleTable.initialize(cc, hippoDirectTablePoints+4, sizeof(float), "hippoEspBn3ScaleTable");
        if (useHippoEspPackedDirectTable && !scalarTable)
            hippoEspBn0123ScaleTable.initialize<mm_float4>(cc, hippoDirectTablePoints+4, "hippoEspBn0123ScaleTable");
        hippoEspBn4ScaleTable.initialize(cc, hippoDirectTablePoints+4, sizeof(float), "hippoEspBn4ScaleTable");
        hippoEspBn5ScaleTable.initialize(cc, hippoDirectTablePoints+4, sizeof(float), "hippoEspBn5ScaleTable");
        hippoEspBn1CorrTable.initialize(cc, hippoDirectTablePoints+4, sizeof(float), "hippoEspBn1CorrTable");
        hippoEspBn2CorrTable.initialize(cc, hippoDirectTablePoints+4, sizeof(float), "hippoEspBn2CorrTable");
        hippoEspBn3CorrTable.initialize(cc, hippoDirectTablePoints+4, sizeof(float), "hippoEspBn3CorrTable");
        vector<float> directTables[6];
        vector<float> correctionTables[6];
        if (hippoC3Coeffs && hippoC3Coeffs->nearMode=="table")
            hippoC3::buildNativeTables(*hippoC3Coeffs, hippoDirectTablePoints, directTables, correctionTables);
        else if (hippoC3Coeffs) {
            // Legacy ABI arguments remain allocated but are unused by every C3 near kernel.
            for (int m=0;m<6;m++) { directTables[m].assign(hippoDirectTablePoints+4,0.0f); correctionTables[m].assign(hippoDirectTablePoints+4,0.0f); }
        }
        else hippopswf::build_hippo_direct_tables(hippoEspCoeffs, force.getCutoffDistance(), hippoDirectTablePoints, directTables, correctionTables);
        hippoEspBn0EnergyTable.upload(directTables[0]);
        hippoEspBn1ScaleTable.upload(directTables[1]);
        hippoEspBn2ScaleTable.upload(directTables[2]);
        hippoEspBn3ScaleTable.upload(directTables[3]);
        if (scalarTable) {
            if(!useHippoEspPackedDirectTable || getPlatform().getName()!="CUDA")
                throw OpenMMException("C5 scalar lookup requires the mixed CUDA packed argument");
            static_assert(sizeof(mm_double2)==2*sizeof(double),"unexpected C5 near table element ABI");
            const int count=hippoC5NearData::intervals*6;
            const auto* a=hippoC5NearData::values;
            vector<mm_double2> data(count);
            for(int i=0;i<count;i++) data[i]=mm_double2(a[2*i],a[2*i+1]);
            hippoEspBn0123ScaleTable.initialize<mm_double2>(cc,count,"hippoEspBn0123ScaleTable");
            hippoEspBn0123ScaleTable.upload(data);
            vector<mm_double2> actual;
            hippoEspBn0123ScaleTable.download(actual);
            if(actual.size()!=data.size() || std::memcmp(actual.data(),data.data(),count*sizeof(mm_double2))!=0)
                throw OpenMMException("C5 scalar near table GPU readback differs");
            const vector<double> bytes(a,a+count*2);
            const auto hash=hippoD6C3::bufferFingerprint(bytes);
            if(hash!=hippoC5NearData::tableFingerprint)
                throw OpenMMException("C5 scalar near table packing fingerprint differs");
            std::cerr<<"HIPPO_C5_SCALAR_TABLE {\"intervals\":"<<hippoC5NearData::intervals
                     <<",\"degree\":11,\"readback_exact\":true,\"fingerprint\":"
                     <<hippoC3::quote(hash)<<"}"<<std::endl;
        } else if (useHippoEspPackedDirectTable) {
            vector<mm_float4> packedTable(directTables[1].size());
            for (int i = 0; i < (int) packedTable.size(); i++)
                packedTable[i] = mm_float4(directTables[0][i], directTables[1][i], directTables[2][i], directTables[3][i]);
            hippoEspBn0123ScaleTable.upload(packedTable);
        }
        hippoEspBn4ScaleTable.upload(directTables[4]);
        hippoEspBn5ScaleTable.upload(directTables[5]);
        hippoEspBn1CorrTable.upload(correctionTables[1]);
        hippoEspBn2CorrTable.upload(correctionTables[2]);
        hippoEspBn3CorrTable.upload(correctionTables[3]);
        hippoNearStaged = hippoNearRuntime::stage(cc, hippoNearEnabled, hippoDirectTablePoints, directTables[1], directTables[2]);
        hippoEspCoeffsHost.reset(new hippopswf::EspCoefficients(hippoEspCoeffs));
    }
    if (useEspDispersion) {
        // The 1/r^6 ESP mesh replaces dispersion PME (DPME_ALPHA = 0 also removes the DPME self term).
        dpmeAlpha = 0.0;
        // Dispersion ESP window: the AMOEBA builder at this tolerance.  Its bandwidth c is also the bandwidth of the
        // S6 split, so the direct-space table and the mesh multiplier match.
        const int dispP = (hippoD6Coeffs ? hippoD6Coeffs->P : (hippoC3Coeffs ? 7 : hippoPlainOrder)); // opt-in D6 has an independent P_D
        espDispCoeffs.reset(new hippopswf::EspCoefficients(hippopswf::build_esp_coefficients_with_P(ewaldErrorTolerance, dispP)));
        if (hippoD6Coeffs) hippoD6C3::apply(*hippoD6Coeffs, *espDispCoeffs);
        else espDispWindow.reset(new EspDispersion::PswfWindow(espDispCoeffs->c_w));
        // Direct space: S6(s) and dS6/ds on s = r/rc in [0, 1] (two extra nodes for the linear lookup at s -> 1).
        const int tablePoints = hippoDirectTablePoints;
        if (hippoD6Coeffs) {
            // Keep the ComputeArray argument ABI; only active D6 kernels reinterpret float2* as FP64.
            const vector<double>& payload = hippoD6C3::nearPayload(*hippoD6Coeffs);
            espDispS6Table.initialize<double>(cc, payload.size(), "espDispS6Table");
            espDispS6Table.upload(payload);
        }
        else {
        vector<mm_float2> s6Table(tablePoints+2);
        for (int i = 0; i < tablePoints+2; i++) {
            const double s = i/(double) tablePoints;
            s6Table[i] = mm_float2((float) EspDispersion::S6(*espDispWindow, s), (float) EspDispersion::dS6(*espDispWindow, s));
        }
        espDispS6Table.initialize<mm_float2>(cc, s6Table.size(), "espDispS6Table");
        espDispS6Table.upload(s6Table);
        }
    }
    if (usePeriodic) {
        int nx, ny, nz;
        force.getPMEParameters(pmeAlpha, nx, ny, nz);
        if (useESPKernel) {
            if (pmeAlpha != 0 || nx != 0 || ny != 0 || nz != 0)
                throw OpenMMException("HippoNonbondedForce: explicit PME parameters cannot be used with the ESP reciprocal-space kernel");
            pmeAlpha = 0.0;
            const double c = hippopswf::get_prolate_c(force.getEwaldErrorTolerance());
            const double spacing = M_PI*force.getCutoffDistance()/(c*hippoPlainCoulombGridScale);
            const int minGrid = hippoPlainH2kMinGrid;
            Vec3 a, b, cvec;
            system.getDefaultPeriodicBoxVectors(a, b, cvec);
            gridSizeX = cc.findLegalFFTDimension(max((int) ceil(a[0]/spacing), minGrid));
            gridSizeY = cc.findLegalFFTDimension(max((int) ceil(b[1]/spacing), minGrid));
            gridSizeZ = cc.findLegalFFTDimension(max((int) ceil(cvec[2]/spacing), minGrid));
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
            // The spacing pi rc/c of the 1/r mesh: its Nyquist wavenumber is the band limit c/rc of the S6 split.
            const double spacing = M_PI*cutoff/(espDispCoeffs->c_w*hippoPlainDispersionGridScale);
            const int minGrid = 2*espDispCoeffs->P;
            Vec3 a, b, cvec;
            system.getDefaultPeriodicBoxVectors(a, b, cvec);
            dispersionGridSizeX = cc.findLegalFFTDimension(max((int) ceil(a[0]/spacing), minGrid));
            dispersionGridSizeY = cc.findLegalFFTDimension(max((int) ceil(b[1]/spacing), minGrid));
            dispersionGridSizeZ = cc.findLegalFFTDimension(max((int) ceil(cvec[2]/spacing), minGrid));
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
    if (hippoC3Coeffs) {
        const int size=hippoC3Coeffs->grid;
        if (cc.findLegalFFTDimension(size)!=size) throw OpenMMException("HIPPO C3 fixed mesh is not an FFT dimension");
        gridSizeX=gridSizeY=gridSizeZ=size;
        const int dispersionSize = (hippoD6Coeffs ? hippoD6Coeffs->grid : size);
        if (cc.findLegalFFTDimension(dispersionSize)!=dispersionSize) throw OpenMMException("HIPPO C3 dispersion mesh is not an FFT dimension");
        dispersionGridSizeX=dispersionGridSizeY=dispersionGridSizeZ=dispersionSize;
        std::cerr << "HIPPO_C3_CONFIG " << hippoD6C3::coulombEvidence(hippoC3::evidence(*hippoC3Coeffs, cc.getUseMixedPrecision()), hippoD6Coeffs) << std::endl;
    }
    if (usePeriodic && useESPKernel && !hippoC3Coeffs) {
        const std::string evidence = hippoPlainH2kEvidence(hippoPlainDiagConfigJson(hippoEspOrder,
                (useEspDispersion ? espDispCoeffs->P : 0), hippoPlainCoulombGridScale, hippoPlainDispersionGridScale,
                std::vector<int>{gridSizeX, gridSizeY, gridSizeZ},
                std::vector<int>{dispersionGridSizeX, dispersionGridSizeY, dispersionGridSizeZ},
                hippoEspCoeffs.c_s, hippoEspCoeffs.c_w,
                (useEspDispersion ? espDispCoeffs->c_s : 0.0), (useEspDispersion ? espDispCoeffs->c_w : 0.0),
                pmeAlpha, dpmeAlpha, cc.getUseDoublePrecision(), cc.getUseMixedPrecision(), useEspDispersion,
                hippoEspCoeffs.spread_poly_order, (useEspDispersion ? espDispCoeffs->spread_poly_order : 0)), hippoPlainH2kMinGrid);
        std::cerr << "HIPPO_PLAIN_DIAG_CONFIG " << evidence << std::endl;
    }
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
    nb.setKernelSource(cc.replaceStrings(hippoD6C3::nearHeader(hippoC3::nearHeader(CommonAmoebaKernelSources::hippoInteractionHeader, hippoC3Coeffs), hippoD6Coeffs)+CommonAmoebaKernelSources::hippoNonbonded, kernelReplacements));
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
    string interactionSource = cc.replaceStrings(hippoC3::interactionSource(CommonAmoebaKernelSources::hippoInteraction, hippoC3Coeffs), replacements);
    nb.addInteraction(usePeriodic, usePeriodic, true, force.getCutoffDistance(), exclusions, interactionSource, force.getForceGroup());
    nb.setUsePadding(false);

    // Create the kernel for computing exceptions.

    if (exceptionAtoms.isInitialized()) {
        replacements["COMPUTE_INTERACTION"] = interactionSource;
        string exceptionsSrc = hippoD6C3::nearHeader(hippoC3::nearHeader(CommonAmoebaKernelSources::hippoInteractionHeader, hippoC3Coeffs), hippoD6Coeffs)+CommonAmoebaKernelSources::hippoNonbondedExceptions;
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
    std::cerr << "HIPPO_NEAR_OPT_TABLE " << hippoNearTableEvidence << std::endl;
}

void CommonCalcHippoNonbondedForceKernel::initializeReciprocalSpace() {
    const auto hippoC3Coeffs = hippoC3::get(this);
    const bool haveHippoEspCoeffs = (hippoEspCoeffsHost != NULL);
    const hippopswf::EspCoefficients noHippoEspCoeffs = hippopswf::EspCoefficients();
    const hippopswf::EspCoefficients& hippoEspCoeffs = (haveHippoEspCoeffs ? *hippoEspCoeffsHost : noHippoEspCoeffs);
    const int elementSize = (cc.getUseDoublePrecision() ? sizeof(double) : sizeof(float));
    ComputeProgram program;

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
    else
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
    if (useESPKernel) {
        pmeGrid3.initialize(cc, gridSizeX*gridSizeY*gridSizeZ, 2*elementSize, "hippoEspPmeGrid3");
    }
    pmeAtomGridIndex.initialize<mm_int2>(cc, numParticles, "pmeAtomGridIndex");
    // HIPPO PME and HIPPO ESP with the window gather use a real grid and real-to-complex FFTs; the ESP Fourier recovery
    // needs a full complex grid.
    fft = cc.createFFT(gridSizeX, gridSizeY, gridSizeZ, !useESPKernel || useHippoEspWindowGather);
    if (useDispersionPme)
        dfft = cc.createFFT(dispersionGridSizeX, dispersionGridSizeY, dispersionGridSizeZ, true);

    // Create the PME kernels.

    std::string hippoC3ReciprocalArgDefine, hippoC3ReciprocalOrderDefine;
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
        hippoC3ReciprocalArgDefine = pmeDefines["ESP_ARG_SCALE"];
        hippoC3ReciprocalOrderDefine = pmeDefines["ESP_CHEB_ORDER"];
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
    program = cc.compileProgram(hippoC3::pmeSource(CommonAmoebaKernelSources::hippoPme, hippoC3Coeffs), pmeDefines);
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
    pmeSpreadFixedMultipolesKernel = program->createKernel("gridSpreadFixedMultipoles");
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
        hippopswf::Prolate0Data pdataW = hippopswf::prolate0_prepare(hippoEspCoeffs.c_w);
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



    // Qcut evidence is bound to the actual compile defines and uploaded array.
    if(useESPKernel && hippoC3Coeffs) {
        const std::vector<float> expected=convertHippoEspToFloat(hippoEspCoeffs.split_fourier_cheb_coeffs);
        std::vector<float> actual;hippoEspSplitChebCoeffs.download(actual);
        std::cerr<<"HIPPO_C3_RECIPROCAL_CONFIG "<<hippoC3::reciprocalConfigEvidence(*hippoC3Coeffs,hippoC3ReciprocalArgDefine,hippoC3ReciprocalOrderDefine,expected,actual)<<std::endl;
    }

    // Verify all H7 arrays and actual stored-window Fourier responses after upload.
    if(useESPKernel && hippoC3Coeffs && (hippoC3Coeffs->subcells>1 ||
       (hippoC3Coeffs->scalarSmoothness==5 && hippoC3Coeffs->windowEndpoint==5))) {
        ComputeArray* arrays[7]={&hippoEspSpreadCoeffs,&hippoEspSpreadDerCoeffs,
            &hippoEspSpreadDer2Coeffs,&hippoEspSpreadDer3Coeffs,
            &hippoEspInvModuliX,&hippoEspInvModuliY,&hippoEspInvModuliZ};
        std::uint64_t combined=14695981039346656037ULL;
        std::ostringstream evidence;evidence<<"{\"readback_exact\":true,\"subcells_per_unit\":"<<hippoC3Coeffs->subcells<<",\"hashes\":[";
        for(int d=0;d<7;d++) {
            const auto expected=d<4?hippoC3Coeffs->spread[d]:hippoC3::inverseModuli<float>(*hippoC3Coeffs,gridSizeX);
            std::vector<float> actual;arrays[d]->download(actual);
            if(actual.size()!=expected.size()||std::memcmp(actual.data(),expected.data(),actual.size()*sizeof(float))!=0)
                throw OpenMMException("H7 subcell readback differs from requested stored coefficients");
            std::uint64_t hash=14695981039346656037ULL;
            for(float value:actual){hippoC3::tableHashFloat(hash,value);hippoC3::tableHashFloat(combined,value);}
            if(d)evidence<<',';evidence<<hippoC3::quote(hippoC3::tableHashString(hash));
        }
        evidence<<"],\"combined\":"<<hippoC3::quote(hippoC3::tableHashString(combined))<<"}";
        std::cerr<<"HIPPO_C3_SUBCELL_BUFFERS "<<evidence.str()<<std::endl;
    }

    // This private opt-in changes only the live Coulomb window arrays.
    const char* measuredUpdates = std::getenv("OPENMM_HIPPO_MEASURED_AD_UPDATES");
    if (measuredUpdates != NULL && std::string(measuredUpdates) != "0" && std::string(measuredUpdates) != "1")
        throw OpenMMException("OPENMM_HIPPO_MEASURED_AD_UPDATES must be exactly 0 or 1");
    if (measuredUpdates != NULL && std::string(measuredUpdates) == "1") {
        if(hippoC3Coeffs && hippoC3Coeffs->subcells>1)
            throw OpenMMException("H7 subcell runtime requires a fresh Context; legacy live updates are disabled");
        if (!usePeriodic || !useESPKernel || !cc.getUseMixedPrecision() ||
                cc.getUseDoublePrecision() || cc.getNumContexts() != 1 || getPlatform().getName() != "CUDA" ||
                !hippoC3Coeffs || hippoC3Coeffs->nearMode != "table" || hippoDirectTablePoints != 4096 ||
                gridSizeX != gridSizeY || gridSizeX != gridSizeZ)
            throw OpenMMException("HIPPO measured AD requires periodic mixed CUDA C3 native4096 and one Context");
        const int counts[4] = {hippoEspSpreadPolyOrder, hippoEspSpreadDerPolyOrder,
                              hippoEspSpreadDer2PolyOrder, hippoEspSpreadDer3PolyOrder};
        const hippoMeasuredAD::Shape shape(hippoEspOrder, gridSizeX, counts);
        hippoMeasuredAD::registerKernel(&cc.getContextImpl()->getOwner(), this, shape,
            [this, shape](const hippoMeasuredAD::Snapshot& window, std::uint64_t) -> hippoMeasuredAD::Readback {
                ContextSelector selector(cc);
                ComputeArray* arrays[7] = {&hippoEspSpreadCoeffs, &hippoEspSpreadDerCoeffs,
                    &hippoEspSpreadDer2Coeffs, &hippoEspSpreadDer3Coeffs,
                    &hippoEspInvModuliX, &hippoEspInvModuliY, &hippoEspInvModuliZ};
                for (int d = 0; d < 7; ++d) {
                    const size_t size = (d < 4 ? shape.support*shape.counts[d] : shape.mesh);
                    if (arrays[d]->getElementSize() != sizeof(float) || arrays[d]->getSize() != size)
                        throw OpenMMException("HIPPO measured AD live buffer shape or precision changed");
                }
                // All host validation and shape checks finish before the first upload.
                for (int d = 0; d < 7; ++d)
                    arrays[d]->upload(d < 4 ? window.coefficients[d] : window.inverse);
                hippoMeasuredAD::Readback evidence;
                std::uint64_t combined = 14695981039346656037ULL;
                for (int d = 0; d < 7; ++d) {
                    const std::vector<float>& expected = (d < 4 ? window.coefficients[d] : window.inverse);
                    std::vector<float> actual;
                    arrays[d]->download(actual);
                    if (actual.size() != expected.size() ||
                            std::memcmp(actual.data(), expected.data(), actual.size()*sizeof(float)) != 0)
                        throw OpenMMException("HIPPO measured AD GPU readback differs from requested FP32 bytes");
                    std::uint64_t hash = 14695981039346656037ULL;
                    hippoMeasuredAD::hashFloats(hash, actual);
                    hippoMeasuredAD::hashFloats(combined, actual);
                    evidence.hashes[d] = hippoMeasuredAD::hashString(hash);
                }
                evidence.combined = hippoMeasuredAD::hashString(combined);
                multipolesAreValid = false;
                cc.getContextImpl()->systemChanged();
                // HIPPO_C3_CONFIG describes initialization only. This bridge's
                // readback hashes are the authoritative live-window evidence.
                return evidence;
            });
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

double CommonCalcHippoNonbondedForceKernel::execute(ContextImpl& context, bool includeForces, bool includeEnergy) {
    hippoMeasuredAD::assertUsable(this);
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

        // Recompute geometry and window derivatives on every evaluation, including after live updates.
        if (useHippoEspGeometryCache)
            hippoEspUpdateGeometryCacheKernel->execute(cc.getNumAtoms());
        pmeTransformMultipolesKernel->execute(cc.getNumAtoms());
        pmeSpreadFixedMultipolesKernel->execute(cc.getNumAtoms());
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
                espInterpolateWindowDerivativesKernel->setArg(1, pmePhi);
                espInterpolateWindowDerivativesKernel->setArg(2, 20);
                espInterpolateWindowDerivativesKernel->execute(cc.getNumAtoms(), 64);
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

    if (nb.getUseCutoff())
        setPeriodicBoxArgs(cc, fixedFieldKernel, 6);
    fixedFieldKernel->execute(nb.getNumForceThreadBlocks()*fieldThreadBlockSize, fieldThreadBlockSize);
    if (exceptionAtoms.isInitialized()) {
        if (nb.getUseCutoff())
            setPeriodicBoxArgs(cc, fixedFieldExceptionKernel, 4);
        fixedFieldExceptionKernel->execute(exceptionAtoms.getSize());
    }

    // Iterate the induced dipoles.

    computeExtrapolatedDipoles();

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
    cc.clearBuffer(inducedField);
    if (nb.getUseCutoff())
        setPeriodicBoxArgs(cc, mutualFieldKernel, 6);
    mutualFieldKernel->execute(nb.getNumForceThreadBlocks()*fieldThreadBlockSize, fieldThreadBlockSize);
    if (exceptionAtoms.isInitialized()) {
        if (nb.getUseCutoff())
            setPeriodicBoxArgs(cc, mutualFieldExceptionKernel, 4);
        mutualFieldExceptionKernel->execute(exceptionAtoms.getSize());
    }
    if (usePeriodic) {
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
    espDispFFT = cc.createFFT(nx, ny, nz, true);
    espDispSpreadCoeffs.initialize(cc, esp.spread_coeffs.size(), elementSize, "espDispSpreadCoeffs");
    espDispSpreadDerCoeffs.initialize(cc, esp.spread_der_coeffs.size(), elementSize, "espDispSpreadDerCoeffs");
    espDispInvModuliX.initialize(cc, nx, elementSize, "espDispInvModuliX");
    espDispInvModuliY.initialize(cc, ny, elementSize, "espDispInvModuliY");
    espDispInvModuliZ.initialize(cc, nz, elementSize, "espDispInvModuliZ");
    // compute_pswf_inv_moduli_hippo, not compute_pswf_inv_moduli_with_options: on an odd grid the latter overwrites
    // entry (n-1)/2 with the value for |k| = (n+1)/2 (0 here), zeroing one of the two Hermitian +-(n-1)/2 planes.
    // Same normalisation and threshold otherwise.
    hippopswf::Prolate0Data pdataW = hippopswf::prolate0_prepare(esp.c_w);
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
    defines["ESP_DISP_POLY_ORDER"] = cc.intToString(esp.spread_poly_order);
    defines["ESP_DISP_DER_POLY_ORDER"] = cc.intToString(esp.spread_der_poly_order);
    defines["ESP_DISP_GRID_SIZE_X"] = cc.intToString(nx);
    defines["ESP_DISP_GRID_SIZE_Y"] = cc.intToString(ny);
    defines["ESP_DISP_GRID_SIZE_Z"] = cc.intToString(nz);
    defines["ESP_DISP_TABLE_SIZE"] = cc.intToString(hippoD6Coeffs ? hippoD6Coeffs->fourier.size() : table.values.size());
    defines["ESP_DISP_SELF"] = cc.doubleToString(hippoD6Coeffs ? hippoD6Coeffs->self : EspDispersion::S6(*espDispWindow, 0.0)/pow(cutoff, 6.0));
    if (useFixedPointChargeSpreading())
        defines["USE_FIXED_POINT_CHARGE_SPREADING"] = "1";
    const auto hippoD6SpreadMode = hippoD6Spread::parseMode(std::getenv("OPENMM_HIPPO_D6_SPREAD_MODE"));
    if (hippoD6SpreadMode != hippoD6Spread::Mode::Serial && !hippoD6Coeffs)
        throw OpenMMException("Optimized S6 spreading requires the retained C3 dispersion coefficients");
    const std::string hippoD6SpreadSource = hippoD6Spread::render(
            hippoD6C3::dispersionSource(CommonAmoebaKernelSources::espDispersion, hippoD6Coeffs), hippoD6SpreadMode);
    const auto hippoD6SpreadPlan = hippoD6Spread::makePlan(hippoD6SpreadMode, esp.P,
            cc.getNumAtoms(), useFixedPointChargeSpreading(), cc.getUseDoublePrecision(), hippoD6SpreadSource);
    ComputeProgram program = cc.compileProgram(hippoD6SpreadSource, defines);
    espDispSpreadKernel = program->createKernel("gridSpreadScalarEsp");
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
    espDispGatherKernel->addArg(espDispGrid);
    espDispGatherKernel->addArg(cc.getPosq());
    espDispGatherKernel->addArg(c6);
    espDispGatherKernel->addArg(cc.getLongForceBuffer());
    espDispGatherKernel->addArg(cc.getEnergyBuffer());
    for (int i = 0; i < 3; i++)
        espDispGatherKernel->addArg();
    espDispGatherKernel->addArg(espDispSpreadCoeffs);
    espDispGatherKernel->addArg(espDispSpreadDerCoeffs);
    hippoD6Spread::install(this, hippoD6SpreadPlan);
    std::cerr << "HIPPO_D6_SPREAD_CONFIG " << hippoD6Spread::evidence(hippoD6SpreadPlan) << std::endl;
    if (hippoD6Coeffs)
        std::cerr << "HIPPO_D6_C3_CONFIG " << hippoD6C3::evidence(*hippoD6Coeffs, hippoEspOrder, nx, ny, nz) << std::endl;
}

void CommonCalcHippoNonbondedForceKernel::computeEspDispersion() {
    const auto hippoD6Coeffs = hippoD6C3::get(this);
    const int gridElements = dispersionGridSizeX*dispersionGridSizeY*dispersionGridSizeZ;
    mm_double4 recip[3];
    cc.computeReciprocalBoxVectors(recip);
    if (hippoD6Coeffs) {
        double matrix[3][3];
        for (int i=0;i<3;i++) {matrix[i][0]=recip[i].x;matrix[i][1]=recip[i].y;matrix[i][2]=recip[i].z;}
        hippoD6C3::validateCoverage(*hippoD6Coeffs, matrix, dispersionGridSizeX, dispersionGridSizeY, dispersionGridSizeZ);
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
    if (useFixedPointChargeSpreading())
        cc.clearBuffer(espDispGridLong);
    else
        cc.clearBuffer(espDispGrid);
    const auto hippoD6SpreadLaunch = hippoD6Spread::get(this);
    if (hippoD6SpreadLaunch.atoms != cc.getNumAtoms() || hippoD6SpreadLaunch.P != espDispCoeffs->P)
        throw OpenMMException("S6 spreading launch plan differs from its initialized kernel");
    espDispSpreadKernel->execute(hippoD6SpreadLaunch.workItems(), hippoD6SpreadLaunch.blockSize());
    if (useFixedPointChargeSpreading())
        espDispFinishSpreadKernel->execute(gridElements, 256);
    espDispFFT->execFFT(espDispGrid, espDispComplexGrid, true);
    espDispConvolutionKernel->execute(dispersionGridSizeX*dispersionGridSizeY*(dispersionGridSizeZ/2+1), 256);
    espDispFFT->execFFT(espDispComplexGrid, espDispGrid, false);
    espDispGatherKernel->execute(cc.getNumAtoms());
}
