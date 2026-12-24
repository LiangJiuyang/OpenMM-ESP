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
#include "AmoebaCudaKernels.h"
#include "HippoNearCache.h"
#include <iostream>
#include "CudaAmoebaKernelSources.h"
#include "openmm/common/ContextSelector.h"
#include "openmm/internal/ContextImpl.h"
#include "openmm/internal/AmoebaGeneralizedKirkwoodForceImpl.h"
#include "openmm/internal/AmoebaMultipoleForceImpl.h"
#include "openmm/internal/AmoebaWcaDispersionForceImpl.h"
#include "openmm/internal/AmoebaTorsionTorsionForceImpl.h"
#include "openmm/internal/AmoebaVdwForceImpl.h"
#include "openmm/internal/NonbondedForceImpl.h"
#include "CudaBondedUtilities.h"
#include "CudaForceInfo.h"
#include "CudaKernelSources.h"
#include "SimTKOpenMMRealType.h"
#include "jama_lu.h"

#include <algorithm>
#include <cmath>
#ifdef _MSC_VER
#include <windows.h>
#endif

using namespace OpenMM;
using namespace std;

#define CHECK_RESULT(result, prefix) \
    if (result != CUDA_SUCCESS) { \
        std::stringstream m; \
        m<<prefix<<": "<<cu.getErrorString(result)<<" ("<<result<<")"<<" at "<<__FILE__<<":"<<__LINE__; \
        throw OpenMMException(m.str());\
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
 *                           HippoNonbondedForce                              *
 * -------------------------------------------------------------------------- */

void CudaCalcHippoNonbondedForceKernel::initialize(const System& system, const HippoNonbondedForce& force) {
    // The portable helper contains policy only. Use the typed platform driver
    // with the caller's CUDA Context current; no dynamic-loader dependency.
    const std::string policy = hippoNearCache::policyFromEnvironment();
    if (std::getenv("OPENMM_HIPPO_NEAR_CACHE") != nullptr) {
        ContextSelector selector(cc);
        struct Driver {
            int get(int& value) {
                CUfunc_cache actual;
                const CUresult result = cuCtxGetCacheConfig(&actual);
                if (result == CUDA_SUCCESS) value = static_cast<int>(actual);
                return static_cast<int>(result);
            }
            int set(int value) {
                return static_cast<int>(cuCtxSetCacheConfig(static_cast<CUfunc_cache>(value)));
            }
        } driver;
        static_assert(CU_FUNC_CACHE_PREFER_NONE == 0 && CU_FUNC_CACHE_PREFER_SHARED == 1 &&
                CU_FUNC_CACHE_PREFER_L1 == 2 && CU_FUNC_CACHE_PREFER_EQUAL == 3,
                "HIPPO cache policy values disagree with the CUDA driver enums");
        const auto result = hippoNearCache::applyPolicy(policy, driver);
        if (hippoNearCache::reportSettings())
            std::cerr << "HIPPO_NEAR_OPT_CACHE " << hippoNearCache::encode(result) << std::endl;
    }
#ifdef OPENMM_ESP_STANDALONE
    // The official CUDA platform does not have this property.  create_hippo_esp_context() sets the variable.
    const char* dampingSetting = std::getenv("OPENMM_HIPPO_DAMPING");
    const string damping = (dampingSetting == nullptr ? "Standard" : dampingSetting);
    if (damping != "Accurate" && damping != "Auto" && damping != "Standard")
        throw OpenMMException("Illegal HippoDamping value: "+damping+" (expected Accurate, Auto or Standard)");
#else
    const auto& properties = cu.getPlatformData().propertyValues;
    auto dampingProperty = properties.find(CudaPlatform::CudaHippoDamping());
    const string damping = (dampingProperty == properties.end() ? "" : dampingProperty->second);
#endif
    const bool splitMixed = cu.getUseMixedPrecision() && force.getNonbondedMethod() == HippoNonbondedForce::PME;
    useStandardDamping = (splitMixed && damping == "Standard");
    if (splitMixed && damping == "Auto") {
        int floatToDoubleRatio;
        CHECK_RESULT(cuDeviceGetAttribute(&floatToDoubleRatio, CU_DEVICE_ATTRIBUTE_SINGLE_TO_DOUBLE_PRECISION_PERF_RATIO,
                                          cu.getDevice()), "Error querying device FP64 throughput");
        useWaterDamping = (floatToDoubleRatio >= 16);
    }
    // SM 12.0 has low FP64 throughput. Use the mixed Hermite evaluator for the
    // standard ESP tier and schedule its pair and field kernels independently.
    bool tuneEsp = useStandardDamping && cu.getComputeCapability() == 12.0 &&
            force.getReciprocalSpaceKernelType() != HippoNonbondedForce::PMEKernel;
    useBlackwellStandardEsp = tuneEsp;
    CommonCalcHippoNonbondedForceKernel::initialize(system, force);
    if (tuneEsp) {
#ifndef OPENMM_ESP_STANDALONE
        cu.getNonbondedUtilities().setInteractionKernelBlockSize(64);
#endif
        fieldThreadBlockSize = 128;
    }
    if (usePeriodic) {
        ContextSelector selector(cc);
        CudaContext& cu = dynamic_cast<CudaContext&>(cc);
        sort = cu.createSort(new SortTrait(), cc.getNumAtoms());
    }
}

bool CudaCalcAmoebaMultipoleForceKernel::getCompactKernelSource(string& source) const {
    // These kernels are written for single precision interactions.

    CudaContext& cu = dynamic_cast<CudaContext&>(cc);
    if (cu.getUseDoublePrecision() || cu.getPlatformData().deterministicForces)
        return false;
    source = CudaAmoebaKernelSources::compactTiles+CudaAmoebaKernelSources::amoebaPairInteraction+CudaAmoebaKernelSources::amoebaCompact;
    return true;
}

bool CudaCalcAmoebaMultipoleForceKernel::getGridBrickKernelSource(string& source, string& convolution) const {
    CudaContext& cu = dynamic_cast<CudaContext&>(cc);
    if (cu.getUseDoublePrecision() || cu.getPlatformData().deterministicForces)
        return false;
    source = CudaKernelSources::gridBricks+CudaAmoebaKernelSources::multipoleBricks;
    convolution = CudaKernelSources::gridBricks+CudaKernelSources::gridConvolution;
    return true;
}

bool CudaCalcAmoebaMultipoleForceKernel::getMutualSolverKernelSource(string& source) const {
    CudaContext& cu = dynamic_cast<CudaContext&>(cc);
    if (cu.getUseDoublePrecision() || cu.getPlatformData().deterministicForces)
        return false;
    source = CudaAmoebaKernelSources::amoebaMutualSolver;
    return true;
}

bool CudaCalcHippoNonbondedForceKernel::getCompactKernelSource(string& infrastructure, string& field, string& nonbonded, string& pairInteraction) const {
    // These kernels are written for single precision interactions.

    if (cu.getUseDoublePrecision() || cu.getPlatformData().deterministicForces)
        return false;
    infrastructure = CudaAmoebaKernelSources::compactTiles;
    field = CudaAmoebaKernelSources::hippoCompactField;
    nonbonded = CudaAmoebaKernelSources::hippoCompactNonbonded;
    pairInteraction = CudaAmoebaKernelSources::hippoPairInteraction;
    return true;
}

bool CudaCalcHippoNonbondedForceKernel::getGridBrickKernelSource(string& multipole, string& dispersion, string& convolution) const {
    if (cu.getUseDoublePrecision() || cu.getPlatformData().deterministicForces)
        return false;
    multipole = CudaKernelSources::gridBricks+CudaAmoebaKernelSources::multipoleBricks;
    dispersion = CudaKernelSources::gridBricks+CudaKernelSources::scalarBricks;
    convolution = CudaKernelSources::gridBricks+CudaKernelSources::gridConvolution;
    return true;
}

void CudaCalcHippoNonbondedForceKernel::sortGridIndex() {
    sort->sort(dynamic_cast<CudaContext&>(cc).unwrap(pmeAtomGridIndex));
}
