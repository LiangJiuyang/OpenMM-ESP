/* -------------------------------------------------------------------------- *
 *                                   OpenMM                                   *
 * -------------------------------------------------------------------------- *
 * This is part of the OpenMM molecular simulation toolkit.                   *
 * See https://openmm.org/development.                                        *
 *                                                                            *
 * Portions copyright (c) 2008-2025 Stanford University and the Authors.      *
 * Authors: Peter Eastman                                                     *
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

#include "openmm/Context.h"
#include "openmm/internal/NonbondedForceImpl.h"
#include "openmm/common/BondedUtilities.h"
#include "openmm/common/CommonCalcNonbondedForce.h"
#include "openmm/common/CommonKernelUtilities.h"
#include "openmm/common/ContextSelector.h"
#include "openmm/common/NonbondedUtilities.h"
#include "CommonKernelSources.h"
#include "FixedChargeEsp.h"
#include "SimTKOpenMMRealType.h"
#include <algorithm>
#include <assert.h>
#include <cmath>
#include <iterator>
#include <set>

using namespace OpenMM;
using namespace std;

class CommonCalcNonbondedForceKernel::ForceInfo : public ComputeForceInfo {
public:
    ForceInfo(const NonbondedForce& force) : force(force) {
        particleOffset.resize(force.getNumParticles(), -1);
        exceptionOffset.resize(force.getNumExceptions(), -1);
        for (int i = 0; i < force.getNumParticleParameterOffsets(); i++) {
            string parameter;
            int particleIndex;
            double chargeScale, sigmaScale, epsilonScale;
            force.getParticleParameterOffset(i, parameter, particleIndex, chargeScale, sigmaScale, epsilonScale);
            particleOffset[particleIndex] = i;
        }
        for (int i = 0; i < force.getNumExceptionParameterOffsets(); i++) {
            string parameter;
            int exceptionIndex;
            double chargeProdScale, sigmaScale, epsilonScale;
            force.getExceptionParameterOffset(i, parameter, exceptionIndex, chargeProdScale, sigmaScale, epsilonScale);
            exceptionOffset[exceptionIndex] = i;
        }
    }
    bool areParticlesIdentical(int particle1, int particle2) {
        if (particleOffset[particle1] != -1 || particleOffset[particle2] != -1) {
            if (particleOffset[particle1] == -1 || particleOffset[particle2] == -1)
                return false;
            string parameter1, parameter2;
            int particleIndex1, particleIndex2;
            double chargeScale1, sigmaScale1, epsilonScale1, chargeScale2, sigmaScale2, epsilonScale2;
            force.getParticleParameterOffset(particleOffset[particle1], parameter1, particleIndex1, chargeScale1, sigmaScale1, epsilonScale1);
            force.getParticleParameterOffset(particleOffset[particle2], parameter2, particleIndex2, chargeScale2, sigmaScale2, epsilonScale2);
            if (parameter1 != parameter2 || chargeScale1 != chargeScale2 || sigmaScale1 != sigmaScale2 || epsilonScale1 != epsilonScale2)
                return false;
        }
        double charge1, charge2, sigma1, sigma2, epsilon1, epsilon2;
        force.getParticleParameters(particle1, charge1, sigma1, epsilon1);
        force.getParticleParameters(particle2, charge2, sigma2, epsilon2);
        return (charge1 == charge2 && sigma1 == sigma2 && epsilon1 == epsilon2);
    }
    int getNumParticleGroups() {
        return force.getNumExceptions();
    }
    void getParticlesInGroup(int index, vector<int>& particles) {
        int particle1, particle2;
        double chargeProd, sigma, epsilon;
        force.getExceptionParameters(index, particle1, particle2, chargeProd, sigma, epsilon);
        particles.resize(2);
        particles[0] = particle1;
        particles[1] = particle2;
    }
    bool areGroupsIdentical(int group1, int group2) {
        if (exceptionOffset[group1] != -1 || exceptionOffset[group2] != -1) {
            if (exceptionOffset[group1] == -1 || exceptionOffset[group2] == -1)
                return false;
            string parameter1, parameter2;
            int exceptionIndex1, exceptionIndex2;
            double chargeProdScale1, sigmaScale1, epsilonScale1, chargeProdScale2, sigmaScale2, epsilonScale2;
            force.getExceptionParameterOffset(exceptionOffset[group1], parameter1, exceptionIndex1, chargeProdScale1, sigmaScale1, epsilonScale1);
            force.getExceptionParameterOffset(exceptionOffset[group2], parameter2, exceptionIndex2, chargeProdScale2, sigmaScale2, epsilonScale2);
            if (parameter1 != parameter2 || chargeProdScale1 != chargeProdScale2 || sigmaScale1 != sigmaScale2 || epsilonScale1 != epsilonScale2)
                return false;
        }
        int particle1, particle2;
        double chargeProd1, chargeProd2, sigma1, sigma2, epsilon1, epsilon2;
        force.getExceptionParameters(group1, particle1, particle2, chargeProd1, sigma1, epsilon1);
        force.getExceptionParameters(group2, particle1, particle2, chargeProd2, sigma2, epsilon2);
        return (chargeProd1 == chargeProd2 && sigma1 == sigma2 && epsilon1 == epsilon2);
    }
private:
    const NonbondedForce& force;
    vector<int> particleOffset, exceptionOffset;
};

class CommonCalcNonbondedForceKernel::PmeIO : public CalcPmeReciprocalForceKernel::IO {
public:
    PmeIO(ComputeContext& cc, ComputeKernel addForcesKernel) : cc(cc), addForcesKernel(addForcesKernel) {
        forceTemp.initialize<mm_float4>(cc, cc.getNumAtoms(), "PmeForce");
        addForcesKernel->addArg(forceTemp);
        addForcesKernel->addArg();
    }
    float* getPosq() {
        ContextSelector selector(cc);
        cc.getPosq().download(posq);
        return (float*) &posq[0];
    }
    void setForce(float* force) {
        forceTemp.upload(force);
        addForcesKernel->setArg(1, cc.getLongForceBuffer());
        addForcesKernel->execute(cc.getNumAtoms());
    }
    void setChargeDerivatives(float* chargeDerivatives) {
    }
private:
    ComputeContext& cc;
    vector<mm_float4> posq;
    ComputeArray forceTemp;
    ComputeKernel addForcesKernel;
};

class CommonCalcNonbondedForceKernel::PmePreComputation : public ComputeContext::ForcePreComputation {
public:
    PmePreComputation(ComputeContext& cc, Kernel& pme, CalcPmeReciprocalForceKernel::IO& io) : cc(cc), pme(pme), io(io) {
    }
    void computeForceAndEnergy(bool includeForces, bool includeEnergy, int groups) {
        Vec3 boxVectors[3];
        cc.getPeriodicBoxVectors(boxVectors[0], boxVectors[1], boxVectors[2]);
        pme.getAs<CalcPmeReciprocalForceKernel>().beginComputation(io, boxVectors, includeEnergy, true, false);
    }
private:
    ComputeContext& cc;
    Kernel pme;
    CalcPmeReciprocalForceKernel::IO& io;
};

class CommonCalcNonbondedForceKernel::PmePostComputation : public ComputeContext::ForcePostComputation {
public:
    PmePostComputation(Kernel& pme, CalcPmeReciprocalForceKernel::IO& io) : pme(pme), io(io) {
    }
    double computeForceAndEnergy(bool includeForces, bool includeEnergy, int groups) {
        return pme.getAs<CalcPmeReciprocalForceKernel>().finishComputation(io);
    }
private:
    Kernel pme;
    CalcPmeReciprocalForceKernel::IO& io;
};

class CommonCalcNonbondedForceKernel::SyncQueuePreComputation : public ComputeContext::ForcePreComputation {
public:
    SyncQueuePreComputation(ComputeContext& cc, ComputeQueue queue, ComputeEvent event, int forceGroup) : cc(cc), queue(queue), event(event), forceGroup(forceGroup) {
    }
    void computeForceAndEnergy(bool includeForces, bool includeEnergy, int groups) {
        if ((groups&(1<<forceGroup)) != 0) {
            event->enqueue();
            event->queueWait(queue);
        }
    }
private:
    ComputeContext& cc;
    ComputeQueue queue;
    ComputeEvent event;
    int forceGroup;
};

class CommonCalcNonbondedForceKernel::SyncQueuePostComputation : public ComputeContext::ForcePostComputation {
public:
    SyncQueuePostComputation(ComputeContext& cc, ComputeEvent event, ComputeArray& pmeEnergyBuffer, int forceGroup) : cc(cc), event(event),
            pmeEnergyBuffer(pmeEnergyBuffer), forceGroup(forceGroup) {
    }
    void setKernel(ComputeKernel kernel) {
        addEnergyKernel = kernel;
        addEnergyKernel->addArg(pmeEnergyBuffer);
        addEnergyKernel->addArg(cc.getEnergyBuffer());
        addEnergyKernel->addArg((int) pmeEnergyBuffer.getSize());
    }
    double computeForceAndEnergy(bool includeForces, bool includeEnergy, int groups) {
        if ((groups&(1<<forceGroup)) != 0) {
            event->queueWait(cc.getCurrentQueue());
            if (includeEnergy)
                addEnergyKernel->execute(pmeEnergyBuffer.getSize());
        }
        return 0.0;
    }
private:
    ComputeContext& cc;
    ComputeEvent event;
    ComputeKernel addEnergyKernel;
    ComputeArray& pmeEnergyBuffer;
    int forceGroup;
};

CommonCalcNonbondedForceKernel::~CommonCalcNonbondedForceKernel() {
    ContextSelector selector(cc);
    if (pmeio != NULL)
        delete pmeio;
}

/**
 * Convert the window function to the form that is expected by GridBricks.
 */
static GridBricks::Window getBrickWindow(const FixedChargeEsp::Window& window) {
    const int order = window.order, degree = window.coefficients.size/order-1;
    GridBricks::Window result;
    result.order = order;
    result.centered = true;
    result.coefficients.resize(2);
    for (int point = 0; point < order; point++)
        for (int power = degree; power >= 0; power--) {
            const double c = window.coefficients[power*order+point];
            result.coefficients[0].push_back((float) c);
            if (power > 0)
                result.coefficients[1].push_back((float) (power*c));
        }
    return result;
}

void CommonCalcNonbondedForceKernel::commonInitialize(const System& system, const NonbondedForce& force, bool usePmeQueue,
        bool deviceIsCpu, bool useFixedPointChargeSpreading, bool useCpuPme, bool compensateEspPair) {
    commonInitialize(system, force, usePmeQueue, deviceIsCpu, useFixedPointChargeSpreading, useCpuPme,
                     compensateEspPair ? EspPairMode::Compensated : EspPairMode::Default);
}

void CommonCalcNonbondedForceKernel::commonInitialize(const System& system, const NonbondedForce& force, bool usePmeQueue,
        bool deviceIsCpu, bool useFixedPointChargeSpreading, bool useCpuPme, EspPairMode espPairMode) {
    if (force.getReciprocalSpaceKernelType() == NonbondedForce::ESPKernel)
        espProfile = &FixedChargeEsp::c3;
    else if (force.getReciprocalSpaceKernelType() == NonbondedForce::ESPC2Kernel)
        espProfile = &FixedChargeEsp::c2;
    int espOrder, espNx, espNy, espNz;
    force.getESPParameters(espOrder, espNx, espNy, espNz);
    if (espProfile) {
        if (espProfile->continuity == 2)
            espWindow = (espOrder == 5 ? &FixedChargeEsp::c2p5 : &FixedChargeEsp::c2p7);
        else
            espWindow = (espOrder == 5 ? &FixedChargeEsp::c3p5 : &FixedChargeEsp::c3p7);
    }
    espCutoff = force.getCutoffDistance();
    if (espProfile && (cc.getNumContexts() != 1 || useCpuPme))
        throw OpenMMException("NonbondedForce: ESP requires one CUDA device with UseCpuPme=false");
    this->usePmeQueue = false;
    this->deviceIsCpu = deviceIsCpu;
    this->useFixedPointChargeSpreading = useFixedPointChargeSpreading;
    ContextSelector selector(cc);
    int forceIndex;
    for (forceIndex = 0; forceIndex < system.getNumForces() && &system.getForce(forceIndex) != &force; ++forceIndex)
        ;
    string prefix = "nonbonded"+cc.intToString(forceIndex)+"_";

    // Identify which exceptions are 1-4 interactions.

    set<int> exceptionsWithOffsets;
    for (int i = 0; i < force.getNumExceptionParameterOffsets(); i++) {
        string param;
        int exception;
        double charge, sigma, epsilon;
        force.getExceptionParameterOffset(i, param, exception, charge, sigma, epsilon);
        exceptionsWithOffsets.insert(exception);
    }
    vector<pair<int, int> > exclusions;
    vector<int> exceptions;
    for (int i = 0; i < force.getNumExceptions(); i++) {
        int particle1, particle2;
        double chargeProd, sigma, epsilon;
        force.getExceptionParameters(i, particle1, particle2, chargeProd, sigma, epsilon);
        exclusions.push_back(pair<int, int>(particle1, particle2));
        if (chargeProd != 0.0 || epsilon != 0.0 || exceptionsWithOffsets.find(i) != exceptionsWithOffsets.end()) {
            exceptionIndex[i] = exceptions.size();
            exceptions.push_back(i);
        }
    }

    // Initialize nonbonded interactions.

    int numParticles = force.getNumParticles();
    vector<mm_float4> baseParticleParamVec(cc.getPaddedNumAtoms(), mm_float4(0, 0, 0, 0));
    vector<vector<int> > exclusionList(numParticles);
    hasCoulomb = false;
    hasLJ = false;
    for (int i = 0; i < numParticles; i++) {
        double charge, sigma, epsilon;
        force.getParticleParameters(i, charge, sigma, epsilon);
        baseParticleParamVec[i] = mm_float4(charge, sigma, epsilon, 0);
        exclusionList[i].push_back(i);
        if (charge != 0.0)
            hasCoulomb = true;
        if (epsilon != 0.0)
            hasLJ = true;
    }
    for (int i = 0; i < force.getNumParticleParameterOffsets(); i++) {
        string param;
        int particle;
        double charge, sigma, epsilon;
        force.getParticleParameterOffset(i, param, particle, charge, sigma, epsilon);
        if (charge != 0.0)
            hasCoulomb = true;
        if (epsilon != 0.0)
            hasLJ = true;
    }
    for (auto exclusion : exclusions) {
        exclusionList[exclusion.first].push_back(exclusion.second);
        exclusionList[exclusion.second].push_back(exclusion.first);
    }
    nonbondedMethod = CalcNonbondedForceKernel::NonbondedMethod(force.getNonbondedMethod());
    bool useCutoff = (nonbondedMethod != NoCutoff);
    bool usePeriodic = (nonbondedMethod != NoCutoff && nonbondedMethod != CutoffNonPeriodic);
    doLJPME = (nonbondedMethod == LJPME && hasLJ);
    const bool blackwellChargeOnly = espPairMode == EspPairMode::Blackwell && hasCoulomb && !hasLJ;
    usePosqCharges = hasCoulomb ? cc.requestPosqCharges() : false;
    map<string, string> defines;
    defines["USE_FIXED_CHARGE_ESP"] = espProfile ? "1" : "0";
    if (espProfile) {
        defines["CHARGE_SCALAR"] = FixedChargeEsp::scalarSource(cc, false, espCutoff, *espProfile);
        if (doLJPME)
            defines["DISPERSION_SCALAR"] = FixedChargeEsp::scalarSource(cc, true, espCutoff, *espProfile);
    }
    defines["HAS_COULOMB"] = (hasCoulomb ? "1" : "0");
    defines["HAS_LENNARD_JONES"] = (hasLJ ? "1" : "0");
    defines["USE_LJ_SWITCH"] = (useCutoff && force.getUseSwitchingFunction() && !(espProfile && nonbondedMethod == LJPME) ? "1" : "0");
    if (useCutoff) {
        // Compute the reaction field constants.

        double reactionFieldK = pow(force.getCutoffDistance(), -3.0)*(force.getReactionFieldDielectric()-1.0)/(2.0*force.getReactionFieldDielectric()+1.0);
        double reactionFieldC = (1.0 / force.getCutoffDistance())*(3.0*force.getReactionFieldDielectric())/(2.0*force.getReactionFieldDielectric()+1.0);
        defines["REACTION_FIELD_K"] = cc.doubleToString(reactionFieldK);
        defines["REACTION_FIELD_C"] = cc.doubleToString(reactionFieldC);

        // Compute the switching coefficients.

        if (force.getUseSwitchingFunction()) {
            defines["LJ_SWITCH_CUTOFF"] = cc.doubleToString(force.getSwitchingDistance());
            defines["LJ_SWITCH_C3"] = cc.doubleToString(10/pow(force.getSwitchingDistance()-force.getCutoffDistance(), 3.0));
            defines["LJ_SWITCH_C4"] = cc.doubleToString(15/pow(force.getSwitchingDistance()-force.getCutoffDistance(), 4.0));
            defines["LJ_SWITCH_C5"] = cc.doubleToString(6/pow(force.getSwitchingDistance()-force.getCutoffDistance(), 5.0));
        }
    }
    if (force.getUseDispersionCorrection() && cc.getContextIndex() == 0 && !doLJPME)
        dispersionCoefficient = NonbondedForceImpl::calcDispersionCorrection(system, force);
    else
        dispersionCoefficient = 0.0;
    alpha = dispersionAlpha = 0;
    gridSizeX = gridSizeY = gridSizeZ = 0;
    dispersionGridSizeX = dispersionGridSizeY = dispersionGridSizeZ = 0;
    ewaldSelfEnergy = 0.0;
    totalCharge = 0.0;
    map<string, string> paramsDefines;
    paramsDefines["ONE_4PI_EPS0"] = cc.doubleToString(ONE_4PI_EPS0);
    paramsDefines["EPSILON0"] = cc.doubleToString(EPSILON0);
    paramsDefines["WORK_GROUP_SIZE"] = cc.intToString(cc.ThreadBlockSize);
    paramsDefines["CHARGE_BUFFER_SIZE"] = cc.intToString(cc.getNumThreadBlocks());
    hasOffsets = (force.getNumParticleParameterOffsets() > 0 || force.getNumExceptionParameterOffsets() > 0);
    if (hasOffsets)
        paramsDefines["HAS_OFFSETS"] = "1";
    if (force.getNumParticleParameterOffsets() > 0)
        paramsDefines["HAS_PARTICLE_OFFSETS"] = "1";
    if (force.getNumExceptionParameterOffsets() > 0)
        paramsDefines["HAS_EXCEPTION_OFFSETS"] = "1";
    if (usePosqCharges)
        paramsDefines["USE_POSQ_CHARGES"] = "1";
    if (doLJPME)
        paramsDefines["INCLUDE_LJPME_EXCEPTIONS"] = "1";
    if (nonbondedMethod == Ewald) {
        // Compute the Ewald parameters.

        int kmaxx, kmaxy, kmaxz;
        NonbondedForceImpl::calcEwaldParameters(system, force, alpha, kmaxx, kmaxy, kmaxz);
        defines["EWALD_ALPHA"] = cc.doubleToString(alpha);
        defines["TWO_OVER_SQRT_PI"] = cc.doubleToString(2.0/sqrt(M_PI));
        defines["USE_EWALD"] = "1";
        if (cc.getContextIndex() == 0) {
            paramsDefines["INCLUDE_EWALD"] = "1";
            chargeSelfScale = ONE_4PI_EPS0*alpha/sqrt(M_PI);
            plasmaScale = 1/(8*EPSILON0*alpha*alpha);
            paramsDefines["EWALD_SELF_ENERGY_SCALE"] = cc.doubleToString(chargeSelfScale);
            for (int i = 0; i < numParticles; i++) {
                ewaldSelfEnergy -= baseParticleParamVec[i].x*baseParticleParamVec[i].x*chargeSelfScale;
                totalCharge += baseParticleParamVec[i].x;
            }

            // Create the reciprocal space kernels.

            map<string, string> replacements;
            replacements["NUM_ATOMS"] = cc.intToString(numParticles);
            replacements["PADDED_NUM_ATOMS"] = cc.intToString(cc.getPaddedNumAtoms());
            replacements["KMAX_X"] = cc.intToString(kmaxx);
            replacements["KMAX_Y"] = cc.intToString(kmaxy);
            replacements["KMAX_Z"] = cc.intToString(kmaxz);
            replacements["EXP_COEFFICIENT"] = cc.doubleToString(-1.0/(4.0*alpha*alpha));
            replacements["ONE_4PI_EPS0"] = cc.doubleToString(ONE_4PI_EPS0);
            replacements["M_PI"] = cc.doubleToString(M_PI);
            ComputeProgram program = cc.compileProgram(CommonKernelSources::ewald, replacements);
            ewaldSumsKernel = program->createKernel("calculateEwaldCosSinSums");
            ewaldForcesKernel = program->createKernel("calculateEwaldForces");
            int elementSize = (cc.getUseDoublePrecision() ? sizeof(mm_double2) : sizeof(mm_float2));
            cosSinSums.initialize(cc, (2*kmaxx-1)*(2*kmaxy-1)*(2*kmaxz-1), elementSize, "cosSinSums");
        }
    }
    else if (((nonbondedMethod == PME || nonbondedMethod == LJPME) && hasCoulomb) || doLJPME) {
        // Compute the PME parameters.

        if (espProfile) {
            Vec3 a, b, c;
            system.getDefaultPeriodicBoxVectors(a, b, c);
            auto size = [&](const Vec3& axis, int requested) {
                if (requested != 0)
                    return cc.findLegalFFTDimension(requested);
                return cc.findFastGridDimension(std::max(espOrder, (int) std::ceil(espWindow->meshPointsPerCutoff*std::sqrt(axis.dot(axis))/espCutoff)));
            };
            gridSizeX = dispersionGridSizeX = size(a, espNx);
            gridSizeY = dispersionGridSizeY = size(b, espNy);
            gridSizeZ = dispersionGridSizeZ = size(c, espNz);
            pmeDefines["USE_FIXED_CHARGE_ESP"] = "1";
        }
        else {
            NonbondedForceImpl::calcPMEParameters(system, force, alpha, gridSizeX, gridSizeY, gridSizeZ, false);
            gridSizeX = cc.findLegalFFTDimension(gridSizeX);
            gridSizeY = cc.findLegalFFTDimension(gridSizeY);
            gridSizeZ = cc.findLegalFFTDimension(gridSizeZ);
            if (doLJPME) {
                NonbondedForceImpl::calcPMEParameters(system, force, dispersionAlpha, dispersionGridSizeX,
                                                      dispersionGridSizeY, dispersionGridSizeZ, true);
                dispersionGridSizeX = cc.findLegalFFTDimension(dispersionGridSizeX);
                dispersionGridSizeY = cc.findLegalFFTDimension(dispersionGridSizeY);
                dispersionGridSizeZ = cc.findLegalFFTDimension(dispersionGridSizeZ);
            }
        }
        defines["EWALD_ALPHA"] = cc.doubleToString(alpha);
        defines["TWO_OVER_SQRT_PI"] = cc.doubleToString(2.0/sqrt(M_PI));
        defines["USE_EWALD"] = "1";
        defines["DO_LJPME"] = doLJPME ? "1" : "0";
        if (doLJPME) {
            defines["EWALD_DISPERSION_ALPHA"] = cc.doubleToString(dispersionAlpha);
            double invRCut6 = pow(force.getCutoffDistance(), -6);
            double dalphaR = dispersionAlpha * force.getCutoffDistance();
            double dar2 = dalphaR*dalphaR;
            double dar4 = dar2*dar2;
            double multShift6 = -invRCut6*(1.0 - exp(-dar2) * (1.0 + dar2 + 0.5*dar4));
            defines["INVCUT6"] = cc.doubleToString(invRCut6);
            defines["MULTSHIFT6"] = cc.doubleToString(espProfile ? -invRCut6 : multShift6);
        }
        if (cc.getContextIndex() == 0) {
            paramsDefines["INCLUDE_EWALD"] = "1";
            if (espProfile) {
                chargeSelfScale = 0.5*ONE_4PI_EPS0*FixedChargeEsp::chebyshev(espProfile->chargeScalar, -1)/espCutoff;
                // Subtract the uniform-background interaction with the compact near part.
                plasmaScale = 0.5*espCutoff*espCutoff/EPSILON0*FixedChargeEsp::integrate(0, 1, [this](double x) {
                    return x-x*x*FixedChargeEsp::chebyshev(espProfile->chargeScalar, 2*x*x-1);
                });
            }
            else {
                chargeSelfScale = ONE_4PI_EPS0*alpha/sqrt(M_PI);
                plasmaScale = 1/(8*EPSILON0*alpha*alpha);
            }
            paramsDefines["EWALD_SELF_ENERGY_SCALE"] = cc.doubleToString(chargeSelfScale);
            for (int i = 0; i < numParticles; i++) {
                ewaldSelfEnergy -= baseParticleParamVec[i].x*baseParticleParamVec[i].x*chargeSelfScale;
                totalCharge += baseParticleParamVec[i].x;
            }
            if (doLJPME) {
                paramsDefines["INCLUDE_LJPME"] = "1";
                dispersionSelfScale = espProfile ? 2*FixedChargeEsp::chebyshev(espProfile->dispersionScalar, -1)*pow(espCutoff, -6)
                                             : pow(dispersionAlpha, 6)/3.0;
                paramsDefines["LJPME_SELF_ENERGY_SCALE"] = cc.doubleToString(dispersionSelfScale);
                for (int i = 0; i < numParticles; i++)
                    ewaldSelfEnergy += baseParticleParamVec[i].z*pow(baseParticleParamVec[i].y, 6)*dispersionSelfScale;
            }
            pmeDefines["PME_ORDER"] = cc.intToString(espProfile ? espOrder : PmeOrder);
            if (espProfile && nonbondedMethod == PME && !cc.getUseDoublePrecision() && !useFixedPointChargeSpreading)
                pmeDefines["USE_ESP_COULOMB_SPREAD"] = "1";
            pmeDefines["NUM_ATOMS"] = cc.intToString(numParticles);
            pmeDefines["PADDED_NUM_ATOMS"] = cc.intToString(cc.getPaddedNumAtoms());
            pmeDefines["NUM_INDICES"] = "0";
            if (!espProfile)
                pmeDefines["RECIP_EXP_FACTOR"] = cc.doubleToString(M_PI*M_PI/(alpha*alpha));
            pmeDefines["GRID_SIZE_X"] = cc.intToString(gridSizeX);
            pmeDefines["GRID_SIZE_Y"] = cc.intToString(gridSizeY);
            pmeDefines["GRID_SIZE_Z"] = cc.intToString(gridSizeZ);
            pmeDefines["EPSILON_FACTOR"] = cc.doubleToString(sqrt(ONE_4PI_EPS0));
            pmeDefines["M_PI"] = cc.doubleToString(M_PI);
            if (useFixedPointChargeSpreading)
                pmeDefines["USE_FIXED_POINT_CHARGE_SPREADING"] = "1";
            if (deviceIsCpu)
                pmeDefines["DEVICE_IS_CPU"] = "1";
            if (useCpuPme && !doLJPME && usePosqCharges) {
                // Create the CPU PME kernel.

                try {
                    cpuPme = getPlatform().createKernel(CalcPmeReciprocalForceKernel::Name(), *cc.getContextImpl());
                    cpuPme.getAs<CalcPmeReciprocalForceKernel>().initialize(gridSizeX, gridSizeY, gridSizeZ, numParticles, {}, alpha, false);
                    ComputeProgram program = cc.compileProgram(CommonKernelSources::pme, pmeDefines);
                    ComputeKernel addForcesKernel = program->createKernel("addForces");
                    pmeio = new PmeIO(cc, addForcesKernel);
                    usingCpuPme = true;
                    cc.addPreComputation(new PmePreComputation(cc, cpuPme, *pmeio));
                    cc.addPostComputation(new PmePostComputation(cpuPme, *pmeio));
                }
                catch (OpenMMException& ex) {
                    // The CPU PME plugin isn't available.
                }
            }
            if (pmeio == NULL) {
                // Create required data structures.

                int elementSize = (cc.getUseDoublePrecision() ? sizeof(double) : sizeof(float));
                int gridElements = gridSizeX*gridSizeY*gridSizeZ;
                if (doLJPME) {
                    gridElements = max(gridElements, dispersionGridSizeX*dispersionGridSizeY*dispersionGridSizeZ);
                }
                useEspBricks = (espProfile && !useFixedPointChargeSpreading && !deviceIsCpu && GridBricks::supportsGrid(espOrder, 1, gridSizeX, gridSizeY, gridSizeZ) &&
                        GridConvolution::supportsSize(gridSizeX) && GridConvolution::supportsSize(gridSizeY) &&
                        GridConvolution::supportsSize(gridSizeZ) && getGridBrickKernelSource(espBrickSource, espConvolutionSource));
                pmeGrid1.initialize(cc, gridElements, 2*elementSize, "pmeGrid1");
                pmeGrid2.initialize(cc, gridElements, 2*elementSize, "pmeGrid2");
                if (useFixedPointChargeSpreading)
                    cc.addAutoclearBuffer(pmeGrid2);
                else if (!useEspBricks)
                    cc.addAutoclearBuffer(pmeGrid1);
                if (!espProfile) {
                    pmeBsplineModuliX.initialize(cc, gridSizeX, elementSize, "pmeBsplineModuliX");
                    pmeBsplineModuliY.initialize(cc, gridSizeY, elementSize, "pmeBsplineModuliY");
                    pmeBsplineModuliZ.initialize(cc, gridSizeZ, elementSize, "pmeBsplineModuliZ");
                    if (doLJPME) {
                        pmeDispersionBsplineModuliX.initialize(cc, dispersionGridSizeX, elementSize, "pmeDispersionBsplineModuliX");
                        pmeDispersionBsplineModuliY.initialize(cc, dispersionGridSizeY, elementSize, "pmeDispersionBsplineModuliY");
                        pmeDispersionBsplineModuliZ.initialize(cc, dispersionGridSizeZ, elementSize, "pmeDispersionBsplineModuliZ");
                    }
                }
                pmeAtomGridIndex.initialize<mm_int2>(cc, numParticles, "pmeAtomGridIndex");
                int energyElementSize = (cc.getUseDoublePrecision() || cc.getUseMixedPrecision() ? sizeof(double) : sizeof(float));
                pmeEnergyBuffer.initialize(cc, cc.getNumThreadBlocks()*ComputeContext::ThreadBlockSize, energyElementSize, "pmeEnergyBuffer");
                cc.clearBuffer(pmeEnergyBuffer);
                sort = cc.createSort(new SortTrait(), cc.getNumAtoms());
                if (!useEspBricks)
                    fft = cc.createFFT(gridSizeX, gridSizeY, gridSizeZ, true);
                if (doLJPME)
                    dispersionFft = espProfile ? fft : cc.createFFT(dispersionGridSizeX, dispersionGridSizeY, dispersionGridSizeZ, true);
                this->usePmeQueue = usePmeQueue;
                if (usePmeQueue) {
                    pmeDefines["USE_PME_STREAM"] = "1";
                    pmeQueue = cc.createQueue();
                    int recipForceGroup = force.getReciprocalSpaceForceGroup();
                    if (recipForceGroup < 0)
                        recipForceGroup = force.getForceGroup();
                    pmeSyncEvent = cc.createEvent();
                    paramsSyncEvent = cc.createEvent();
                    cc.addPreComputation(new SyncQueuePreComputation(cc, pmeQueue, pmeSyncEvent, recipForceGroup));
                    cc.addPostComputation(syncQueue = new SyncQueuePostComputation(cc, pmeSyncEvent, pmeEnergyBuffer, recipForceGroup));
                }

                // Initialize the b-spline moduli.

                for (int grid = 0; !espProfile && grid < 2; grid++) {
                    int xsize, ysize, zsize;
                    ComputeArray *xmoduli, *ymoduli, *zmoduli;
                    if (grid == 0) {
                        xsize = gridSizeX;
                        ysize = gridSizeY;
                        zsize = gridSizeZ;
                        xmoduli = &pmeBsplineModuliX;
                        ymoduli = &pmeBsplineModuliY;
                        zmoduli = &pmeBsplineModuliZ;
                    }
                    else {
                        if (!doLJPME)
                            continue;
                        xsize = dispersionGridSizeX;
                        ysize = dispersionGridSizeY;
                        zsize = dispersionGridSizeZ;
                        xmoduli = &pmeDispersionBsplineModuliX;
                        ymoduli = &pmeDispersionBsplineModuliY;
                        zmoduli = &pmeDispersionBsplineModuliZ;
                    }
                    int maxSize = max(max(xsize, ysize), zsize);
                    vector<double> data(PmeOrder);
                    vector<double> ddata(PmeOrder);
                    vector<double> bsplines_data(maxSize);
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

                    for (int dim = 0; dim < 3; dim++) {
                        int ndata = (dim == 0 ? xsize : dim == 1 ? ysize : zsize);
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
                                moduli[i] = (moduli[(i-1+ndata)%ndata]+moduli[(i+1)%ndata])*0.5;
                        if (dim == 0)
                            xmoduli->upload(moduli, true);
                        else if (dim == 1)
                            ymoduli->upload(moduli, true);
                        else
                            zmoduli->upload(moduli, true);
                    }
                }
            }
        }
    }

    // Add code to subtract off the reciprocal part of excluded interactions.

    if ((nonbondedMethod == Ewald || nonbondedMethod == PME || nonbondedMethod == LJPME) && pmeio == NULL) {
        int numContexts = cc.getNumContexts();
        int startIndex = cc.getContextIndex()*force.getNumExceptions()/numContexts;
        int endIndex = (cc.getContextIndex()+1)*force.getNumExceptions()/numContexts;
        int numExclusions = endIndex-startIndex;
        if (numExclusions > 0) {
            paramsDefines["HAS_EXCLUSIONS"] = "1";
            vector<vector<int> > atoms(numExclusions, vector<int>(2));
            exclusionAtoms.initialize<mm_int2>(cc, numExclusions, "exclusionAtoms");
            exclusionParams.initialize<mm_float4>(cc, numExclusions, "exclusionParams");
            vector<mm_int2> exclusionAtomsVec(numExclusions);
            for (int i = 0; i < numExclusions; i++) {
                int j = i+startIndex;
                exclusionAtomsVec[i] = mm_int2(exclusions[j].first, exclusions[j].second);
                atoms[i][0] = exclusions[j].first;
                atoms[i][1] = exclusions[j].second;
            }
            exclusionAtoms.upload(exclusionAtomsVec);
            map<string, string> replacements;
            replacements["PARAMS"] = cc.getBondedUtilities().addArgument(exclusionParams, "float4");
            replacements["EWALD_ALPHA"] = cc.doubleToString(alpha);
            replacements["TWO_OVER_SQRT_PI"] = cc.doubleToString(2.0/sqrt(M_PI));
            replacements["DO_LJPME"] = doLJPME ? "1" : "0";
            replacements["USE_PERIODIC"] = force.getExceptionsUsePeriodicBoundaryConditions() ? "1" : "0";
            if (doLJPME)
                replacements["EWALD_DISPERSION_ALPHA"] = cc.doubleToString(dispersionAlpha);
            if (force.getIncludeDirectSpace()) {
                if (espProfile) {
                    replacements["ESP_CUTOFF_SQUARED"] = cc.doubleToString(espCutoff*espCutoff);
                    replacements["SKIP_ZERO_ESP_C6"] = espPairMode == EspPairMode::Blackwell ? "1" : "0";
                    // Short intramolecular separations make the total energy sensitive
                    // to rounding of the excluded-pair far potential.
                    replacements["CHARGE_SCALAR"] = blackwellChargeOnly ?
                            FixedChargeEsp::radialPairSource(cc, espCutoff, *espProfile, false, true) : defines["CHARGE_SCALAR"];
                    replacements["DISPERSION_SCALAR"] = defines["DISPERSION_SCALAR"];
                }
                const string& source = espProfile ? CommonKernelSources::espExclusions : CommonKernelSources::pmeExclusions;
                cc.getBondedUtilities().addInteraction(atoms, cc.replaceStrings(source, replacements), force.getForceGroup());
            }
        }
    }

    // Add the interaction to the default nonbonded kernel.

    bool compensateEspPair = (espPairMode == EspPairMode::Compensated || espPairMode == EspPairMode::Blackwell);
    bool useEspLjPair = espProfile && doLJPME && compensateEspPair && !cc.getUseDoublePrecision();
    const bool blackwellLJPME = espPairMode == EspPairMode::Blackwell && doLJPME;
    // For the shorter SM 12.0 force loop, masking the result avoids divergent branches.
    // When energy is requested, skip the radial polynomials for inactive pairs.
    defines["USE_ESP_LJ_PAIR"] = blackwellLJPME ? "defined(INCLUDE_ENERGY)" : (useEspLjPair ? "1" : "0");
    if (espProfile && !cc.getUseDoublePrecision()) {
        if (espPairMode == EspPairMode::FloatGradient || blackwellLJPME || blackwellChargeOnly) {
            using FixedChargeEsp::ScalarForm;
            auto chargeForm = espPairMode == EspPairMode::Blackwell ? ScalarForm::PairFusedEnergyScale : ScalarForm::Pair;
            defines["CHARGE_SCALAR"] = FixedChargeEsp::scalarSource(cc, false, espCutoff, *espProfile, chargeForm);
            if (doLJPME)
                defines["DISPERSION_SCALAR"] = FixedChargeEsp::scalarSource(cc, true, espCutoff, *espProfile, ScalarForm::Pair);
        }
        else {
            if ((nonbondedMethod == PME && (hasLJ || compensateEspPair)) || useEspLjPair)
                defines["CHARGE_SCALAR"] = FixedChargeEsp::radialPairSource(cc, espCutoff, *espProfile, false, compensateEspPair);
            if (useEspLjPair)
                defines["DISPERSION_SCALAR"] = FixedChargeEsp::radialPairSource(cc, espCutoff, *espProfile, true, true);
        }
    }
    string source = cc.replaceStrings(CommonKernelSources::coulombLennardJones, defines);
    charges.initialize(cc, cc.getPaddedNumAtoms(), cc.getUseDoublePrecision() ? sizeof(double) : sizeof(float), "charges");
    baseParticleParams.initialize<mm_float4>(cc, cc.getPaddedNumAtoms(), "baseParticleParams");
    baseParticleParams.upload(baseParticleParamVec);
    map<string, string> replacements;
    replacements["ONE_4PI_EPS0"] = cc.doubleToString(ONE_4PI_EPS0);
    if (usePosqCharges) {
        replacements["CHARGE1"] = "posq1.w";
        replacements["CHARGE2"] = "posq2.w";
    }
    else {
        replacements["CHARGE1"] = prefix+"charge1";
        replacements["CHARGE2"] = prefix+"charge2";
    }
    if (hasCoulomb && !usePosqCharges)
        cc.getNonbondedUtilities().addParameter(ComputeParameterInfo(charges, prefix+"charge", "real", 1));
    sigmaEpsilon.initialize<mm_float2>(cc, cc.getPaddedNumAtoms(), "sigmaEpsilon");
    if (hasLJ) {
        replacements["SIGMA_EPSILON1"] = prefix+"sigmaEpsilon1";
        replacements["SIGMA_EPSILON2"] = prefix+"sigmaEpsilon2";
        cc.getNonbondedUtilities().addParameter(ComputeParameterInfo(sigmaEpsilon, prefix+"sigmaEpsilon", "float", 2));
    }
    source = cc.replaceStrings(source, replacements);
    if (force.getIncludeDirectSpace()) {
        cc.getNonbondedUtilities().addInteraction(useCutoff, usePeriodic, true, force.getCutoffDistance(), exclusionList, source, force.getForceGroup(), numParticles > 3000, true);

        // The forces between real atoms are large enough to be rounded.  Do not allow that if all parameters are unusually small.

        double sumSquaredCharges = 0, sumSquaredEpsilons = 0;
        for (const mm_float4& params : baseParticleParamVec) {
            sumSquaredCharges += params.x*params.x;
            sumSquaredEpsilons += params.z*params.z;
        }
        const bool hasLargeForces = (sumSquaredCharges > 1e-2*numParticles);
        if (hasLargeForces || sumSquaredEpsilons > 1e-4*numParticles)
            cc.getNonbondedUtilities().allowRoundedForces(force.getForceGroup(), hasLargeForces);
    }

    // Initialize the exceptions.

    int numContexts = cc.getNumContexts();
    int startIndex = cc.getContextIndex()*exceptions.size()/numContexts;
    int endIndex = (cc.getContextIndex()+1)*exceptions.size()/numContexts;
    int numExceptions = endIndex-startIndex;
    if (numExceptions > 0) {
        paramsDefines["HAS_EXCEPTIONS"] = "1";
        exceptionAtoms.resize(numExceptions);
        vector<vector<int> > atoms(numExceptions, vector<int>(2));
        exceptionParams.initialize<mm_float4>(cc, numExceptions, "exceptionParams");
        baseExceptionParams.initialize<mm_float4>(cc, numExceptions, "baseExceptionParams");
        vector<mm_float4> baseExceptionParamsVec(numExceptions);
        for (int i = 0; i < numExceptions; i++) {
            double chargeProd, sigma, epsilon;
            force.getExceptionParameters(exceptions[startIndex+i], atoms[i][0], atoms[i][1], chargeProd, sigma, epsilon);
            baseExceptionParamsVec[i] = mm_float4(chargeProd, sigma, epsilon, 0);
            exceptionAtoms[i] = make_pair(atoms[i][0], atoms[i][1]);
        }
        baseExceptionParams.upload(baseExceptionParamsVec);
        map<string, string> replacements;
        replacements["APPLY_PERIODIC"] = (usePeriodic && force.getExceptionsUsePeriodicBoundaryConditions() ? "1" : "0");
        replacements["PARAMS"] = cc.getBondedUtilities().addArgument(exceptionParams, "float4");
        if (force.getIncludeDirectSpace())
            cc.getBondedUtilities().addInteraction(atoms, cc.replaceStrings(CommonKernelSources::nonbondedExceptions, replacements), force.getForceGroup());
    }

    // Initialize parameter offsets.

    vector<vector<mm_float4> > particleOffsetVec(force.getNumParticles());
    vector<vector<mm_float4> > exceptionOffsetVec(numExceptions);
    for (int i = 0; i < force.getNumParticleParameterOffsets(); i++) {
        string param;
        int particle;
        double charge, sigma, epsilon;
        force.getParticleParameterOffset(i, param, particle, charge, sigma, epsilon);
        int paramIndex = cc.registerGlobalParam(param);
        paramIndices[param] = paramIndex;
        particleOffsetVec[particle].push_back(mm_float4(charge, sigma, epsilon, (float) paramIndex));
    }
    for (int i = 0; i < force.getNumExceptionParameterOffsets(); i++) {
        string param;
        int exception;
        double charge, sigma, epsilon;
        force.getExceptionParameterOffset(i, param, exception, charge, sigma, epsilon);
        int index = exceptionIndex[exception];
        if (index < startIndex || index >= endIndex)
            continue;
        int paramIndex = cc.registerGlobalParam(param);
        paramIndices[param] = paramIndex;
        exceptionOffsetVec[index-startIndex].push_back(mm_float4(charge, sigma, epsilon, (float) paramIndex));
    }
    for (int i = 0; i < force.getNumGlobalParameters(); i++)
        paramValues[force.getGlobalParameterName(i)] = force.getGlobalParameterDefaultValue(i);
    particleParamOffsets.initialize<mm_float4>(cc, max(force.getNumParticleParameterOffsets(), 1), "particleParamOffsets");
    particleOffsetIndices.initialize<int>(cc, cc.getPaddedNumAtoms()+1, "particleOffsetIndices");
    vector<int> particleOffsetIndicesVec, exceptionOffsetIndicesVec;
    vector<mm_float4> p, e;
    for (int i = 0; i < particleOffsetVec.size(); i++) {
        particleOffsetIndicesVec.push_back(p.size());
        for (int j = 0; j < particleOffsetVec[i].size(); j++)
            p.push_back(particleOffsetVec[i][j]);
    }
    while (particleOffsetIndicesVec.size() < particleOffsetIndices.getSize())
        particleOffsetIndicesVec.push_back(p.size());
    for (int i = 0; i < exceptionOffsetVec.size(); i++) {
        exceptionOffsetIndicesVec.push_back(e.size());
        for (int j = 0; j < exceptionOffsetVec[i].size(); j++)
            e.push_back(exceptionOffsetVec[i][j]);
    }
    exceptionOffsetIndicesVec.push_back(e.size());
    if (force.getNumParticleParameterOffsets() > 0) {
        particleParamOffsets.upload(p);
        particleOffsetIndices.upload(particleOffsetIndicesVec);
    }
    exceptionParamOffsets.initialize<mm_float4>(cc, max((int) e.size(), 1), "exceptionParamOffsets");
    exceptionOffsetIndices.initialize<int>(cc, exceptionOffsetIndicesVec.size(), "exceptionOffsetIndices");
    if (e.size() > 0) {
        exceptionParamOffsets.upload(e);
        exceptionOffsetIndices.upload(exceptionOffsetIndicesVec);
    }
    chargeBuffer.initialize(cc, cc.getNumThreadBlocks(), cc.getUseDoublePrecision() ? sizeof(double) : sizeof(float), "chargeBuffer");
    cc.clearBuffer(chargeBuffer);
    recomputeParams = true;

    // Initialize the kernel for updating parameters.

    ComputeProgram program = cc.compileProgram(CommonKernelSources::nonbondedParameters, paramsDefines);
    computeParamsKernel = program->createKernel("computeParameters");
    computeExclusionParamsKernel = program->createKernel("computeExclusionParameters");
    computePlasmaCorrectionKernel = program->createKernel("computePlasmaCorrection");
    info = new ForceInfo(force);
    cc.addForce(info);
}

double CommonCalcNonbondedForceKernel::execute(ContextImpl& context, bool includeForces, bool includeEnergy, bool includeDirect, bool includeReciprocal) {
    ContextSelector selector(cc);
    if (!hasInitializedKernel) {
        hasInitializedKernel = true;
        computeParamsKernel->addArg(cc.getEnergyBuffer());
        computeParamsKernel->addArg();
        computeParamsKernel->addArg(cc.getGlobalParamValues());
        computeParamsKernel->addArg(cc.getPaddedNumAtoms());
        computeParamsKernel->addArg(baseParticleParams);
        computeParamsKernel->addArg(cc.getPosq());
        computeParamsKernel->addArg(charges);
        computeParamsKernel->addArg(sigmaEpsilon);
        computeParamsKernel->addArg(particleParamOffsets);
        computeParamsKernel->addArg(particleOffsetIndices);
        computeParamsKernel->addArg(chargeBuffer);
        if (exceptionParams.isInitialized()) {
            computeParamsKernel->addArg((int) exceptionParams.getSize());
            computeParamsKernel->addArg(baseExceptionParams);
            computeParamsKernel->addArg(exceptionParams);
            computeParamsKernel->addArg(exceptionParamOffsets);
            computeParamsKernel->addArg(exceptionOffsetIndices);
        }
        if (exclusionParams.isInitialized()) {
            computeExclusionParamsKernel->addArg(cc.getPosq());
            computeExclusionParamsKernel->addArg(charges);
            computeExclusionParamsKernel->addArg(sigmaEpsilon);
            computeExclusionParamsKernel->addArg((int) exclusionParams.getSize());
            computeExclusionParamsKernel->addArg(exclusionAtoms);
            computeExclusionParamsKernel->addArg(exclusionParams);
        }
        computePlasmaCorrectionKernel->addArg(chargeBuffer);
        computePlasmaCorrectionKernel->addArg(cc.getEnergyBuffer());
        if (cc.getUseDoublePrecision())
            computePlasmaCorrectionKernel->addArg(plasmaScale);
        else
            computePlasmaCorrectionKernel->addArg((float) plasmaScale);
        computePlasmaCorrectionKernel->addArg();
        if (cosSinSums.isInitialized()) {
            ewaldSumsKernel->addArg(cc.getEnergyBuffer());
            ewaldSumsKernel->addArg(cc.getPosq());
            ewaldSumsKernel->addArg(cosSinSums);
            ewaldSumsKernel->addArg();
            ewaldForcesKernel->addArg(cc.getLongForceBuffer());
            ewaldForcesKernel->addArg(cc.getPosq());
            ewaldForcesKernel->addArg(cosSinSums);
            ewaldForcesKernel->addArg();
        }
        if (pmeGrid1.isInitialized()) {
            // Create kernels for Coulomb PME.

            map<string, string> replacements;
            replacements["CHARGE"] = (usePosqCharges ? "pos.w" : "charges[atom]");
            string meshCode = espProfile ? FixedChargeEsp::meshSource(cc, *espWindow, *espProfile, espCutoff) : "";
            ComputeProgram program = cc.compileProgram(meshCode+cc.replaceStrings(CommonKernelSources::pme, replacements), pmeDefines);
            if (hasCoulomb)
                initializePmeKernels(program, false);
            if (usePmeQueue)
                syncQueue->setKernel(program->createKernel("addEnergy"));

            if (doLJPME) {
                // Create kernels for LJ PME.

                if (!espProfile) {
                    pmeDefines["EWALD_ALPHA"] = cc.doubleToString(dispersionAlpha);
                    pmeDefines["RECIP_EXP_FACTOR"] = cc.doubleToString(M_PI*M_PI/(dispersionAlpha*dispersionAlpha));
                }
                pmeDefines["GRID_SIZE_X"] = cc.intToString(dispersionGridSizeX);
                pmeDefines["GRID_SIZE_Y"] = cc.intToString(dispersionGridSizeY);
                pmeDefines["GRID_SIZE_Z"] = cc.intToString(dispersionGridSizeZ);
                pmeDefines["EPSILON_FACTOR"] = "1";
                pmeDefines["USE_LJPME"] = "1";
                pmeDefines["CHARGE_FROM_SIGEPS"] = "1";
                program = cc.compileProgram(meshCode+CommonKernelSources::pme, pmeDefines);
                initializePmeKernels(program, true);
            }
            if (useEspBricks) {
                if (usePmeQueue)
                    cc.setCurrentQueue(pmeQueue);
                createEspBricks();
                if (usePmeQueue)
                    cc.restoreDefaultQueue();
            }
        }
    }

    // Update particle and exception parameters.

    for (auto param : paramValues) {
        double value = context.getParameter(param.first);
        if (value != param.second) {
            paramValues[param.first] = value;
            recomputeParams = true;
        }
    }
    double energy = 0.0;
    if (includeReciprocal && (pmeGrid1.isInitialized() || cosSinSums.isInitialized())) {
        Vec3 a, b, c;
        cc.getPeriodicBoxVectors(a, b, c);
        double volume = a[0]*b[1]*c[2];
        energy = ewaldSelfEnergy - totalCharge*totalCharge*plasmaScale/volume;
    }
    if (recomputeParams || hasOffsets) {
        computeParamsKernel->setArg(1, (int) (includeEnergy && includeReciprocal));
        computeParamsKernel->execute(cc.getNumAtoms());
        if (exclusionParams.isInitialized())
            computeExclusionParamsKernel->execute(exclusionParams.getSize());
        if (usePmeQueue) {
            paramsSyncEvent->enqueue();
            paramsSyncEvent->queueWait(pmeQueue);
        }
        if (hasOffsets) {
            // The Ewald self energy was computed in the kernel.

            energy = 0.0;
            if ((pmeGrid1.isInitialized() || cosSinSums.isInitialized()) && includeReciprocal) {
                // Invoke a kernel to compute the correction for the neutralizing plasma.

                Vec3 a, b, c;
                cc.getPeriodicBoxVectors(a, b, c);
                double volume = a[0]*b[1]*c[2];
                if (cc.getUseDoublePrecision())
                    computePlasmaCorrectionKernel->setArg(3, volume);
                else
                    computePlasmaCorrectionKernel->setArg(3, (float) volume);
                computePlasmaCorrectionKernel->execute(ComputeContext::ThreadBlockSize, ComputeContext::ThreadBlockSize);
            }
        }
        recomputeParams = false;
    }

    // Do reciprocal space calculations.

    if (cosSinSums.isInitialized() && includeReciprocal) {
        Vec3 a, b, c;
        cc.getPeriodicBoxVectors(a, b, c);
        if (cc.getUseDoublePrecision()) {
            ewaldSumsKernel->setArg(3, mm_double4(a[0], b[1], c[2], 0));
            ewaldForcesKernel->setArg(3, mm_double4(a[0], b[1], c[2], 0));
        }
        else {
            ewaldSumsKernel->setArg(3, mm_float4((float) a[0], (float) b[1], (float) c[2], 0));
            ewaldForcesKernel->setArg(3, mm_float4((float) a[0], (float) b[1], (float) c[2], 0));
        }
        ewaldSumsKernel->execute(cosSinSums.getSize());
        ewaldForcesKernel->execute(cc.getNumAtoms());
    }
    if (pmeGrid1.isInitialized() && includeReciprocal) {
        if (usePmeQueue)
            cc.setCurrentQueue(pmeQueue);
        updatePmeBox();

        // Execute the reciprocal space kernels.

        if (useEspBricks)
            computeEspReciprocal(includeEnergy);
        else if (hasCoulomb) {
            if (stepsToSort <= 0 || (doLJPME && !espProfile)) {
                coulombKernels.gridIndex->execute(cc.getNumAtoms());
                sort->sort(pmeAtomGridIndex);
                // The sorted list orders atom visits for locality. Both mesh kernels use
                // current positions, so the permutation can span several force evaluations.
                if (espProfile && cc.getNumAtoms() > 15000)
                    stepsToSort = 15;
                else
                    stepsToSort = (cc.getNumAtoms() > 15000) ? 1 : 3;
            }
            else
                stepsToSort--;
            coulombKernels.spreadCharge->execute(cc.getNumAtoms());
            if (useFixedPointChargeSpreading)
                coulombKernels.finishSpread->execute(gridSizeX*gridSizeY*gridSizeZ);
            fft->execFFT(pmeGrid1, pmeGrid2, true);
            if (espProfile) {
                espApply[0]->setArg(3, (int)includeEnergy);
                espApply[0]->execute(espInfluence[0].getSize());
            }
            else {
                if (includeEnergy)
                    coulombKernels.energy->execute(gridSizeX*gridSizeY*gridSizeZ);
                coulombKernels.convolution->execute(gridSizeX*gridSizeY*gridSizeZ);
            }
            fft->execFFT(pmeGrid2, pmeGrid1, false);
            if (deviceIsCpu)
                coulombKernels.interpolateForce->execute(cc.getNumThreadBlocks(), 1);
            else
                coulombKernels.interpolateForce->execute(cc.getNumAtoms());
        }

        if (doLJPME && hasLJ && !useEspBricks) {
            // Both ESP transforms use the same mesh, window and sorted atom list.
            if (!espProfile || !hasCoulomb) {
                dispersionKernels.gridIndex->execute(cc.getNumAtoms());
                sort->sort(pmeAtomGridIndex);
            }
            if (useFixedPointChargeSpreading)
                cc.clearBuffer(pmeGrid2);
            else
                cc.clearBuffer(pmeGrid1);
            dispersionKernels.spreadCharge->execute(cc.getNumAtoms());
            if (useFixedPointChargeSpreading)
                dispersionKernels.finishSpread->execute(gridSizeX*gridSizeY*gridSizeZ);
            dispersionFft->execFFT(pmeGrid1, pmeGrid2, true);
            if (!hasCoulomb)
                cc.clearBuffer(pmeEnergyBuffer);
            if (espProfile) {
                espApply[1]->setArg(3, (int)includeEnergy);
                espApply[1]->execute(espInfluence[1].getSize());
            }
            else {
                if (includeEnergy)
                    dispersionKernels.energy->execute(gridSizeX*gridSizeY*gridSizeZ);
                dispersionKernels.convolution->execute(gridSizeX*gridSizeY*gridSizeZ);
            }
            dispersionFft->execFFT(pmeGrid2, pmeGrid1, false);
            if (deviceIsCpu)
                dispersionKernels.interpolateForce->execute(cc.getNumThreadBlocks(), 1);
            else
                dispersionKernels.interpolateForce->execute(cc.getNumAtoms());
        }
        if (usePmeQueue) {
            pmeSyncEvent->enqueue();
            cc.restoreDefaultQueue();
        }
    }
    if (dispersionCoefficient != 0.0 && includeDirect) {
        Vec3 a, b, c;
        cc.getPeriodicBoxVectors(a, b, c);
        energy += dispersionCoefficient/(a[0]*b[1]*c[2]);
    }
    return energy;
}

void CommonCalcNonbondedForceKernel::copyParametersToContext(ContextImpl& context, const NonbondedForce& force, int firstParticle, int lastParticle, int firstException, int lastException) {
    // Make sure the new parameters are acceptable.

    ContextSelector selector(cc);
    if (force.getNumParticles() != cc.getNumAtoms())
        throw OpenMMException("updateParametersInContext: The number of particles has changed");
    if (!hasCoulomb || !hasLJ) {
        for (int i = 0; i < force.getNumParticles(); i++) {
            double charge, sigma, epsilon;
            force.getParticleParameters(i, charge, sigma, epsilon);
            if (!hasCoulomb && charge != 0.0)
                throw OpenMMException("updateParametersInContext: The nonbonded force kernel does not include Coulomb interactions, because all charges were originally 0");
            if (!hasLJ && epsilon != 0.0)
                throw OpenMMException("updateParametersInContext: The nonbonded force kernel does not include Lennard-Jones interactions, because all epsilons were originally 0");
        }
    }
    set<int> exceptionsWithOffsets;
    for (int i = 0; i < force.getNumExceptionParameterOffsets(); i++) {
        string param;
        int exception;
        double charge, sigma, epsilon;
        force.getExceptionParameterOffset(i, param, exception, charge, sigma, epsilon);
        exceptionsWithOffsets.insert(exception);
    }
    vector<int> exceptions;
    for (int i = 0; i < force.getNumExceptions(); i++) {
        int particle1, particle2;
        double chargeProd, sigma, epsilon;
        force.getExceptionParameters(i, particle1, particle2, chargeProd, sigma, epsilon);
        if (exceptionIndex.find(i) == exceptionIndex.end()) {
            if (chargeProd != 0.0 || epsilon != 0.0 || exceptionsWithOffsets.find(i) != exceptionsWithOffsets.end())
                throw OpenMMException("updateParametersInContext: The set of non-excluded exceptions has changed");
        }
        else
            exceptions.push_back(i);
    }
    int numContexts = cc.getNumContexts();
    int startIndex = cc.getContextIndex()*exceptions.size()/numContexts;
    int endIndex = (cc.getContextIndex()+1)*exceptions.size()/numContexts;
    int numExceptions = endIndex-startIndex;
    if (numExceptions != exceptionAtoms.size())
        throw OpenMMException("updateParametersInContext: The set of non-excluded exceptions has changed");

    // Record the per-particle parameters.

    if (firstParticle <= lastParticle) {
        vector<mm_float4> baseParticleParamVec(cc.getPaddedNumAtoms(), mm_float4(0, 0, 0, 0));
        for (int i = 0; i < force.getNumParticles(); i++) {
            double charge, sigma, epsilon;
            force.getParticleParameters(i, charge, sigma, epsilon);
            baseParticleParamVec[i] = mm_float4(charge, sigma, epsilon, 0);
        }
        baseParticleParams.uploadSubArray(&baseParticleParamVec[firstParticle], firstParticle, lastParticle-firstParticle+1);

        // Compute the self energy.

        ewaldSelfEnergy = 0.0;
        totalCharge = 0.0;
        if (nonbondedMethod == Ewald || nonbondedMethod == PME || nonbondedMethod == LJPME) {
            if (cc.getContextIndex() == 0) {
                for (int i = 0; i < force.getNumParticles(); i++) {
                    ewaldSelfEnergy -= baseParticleParamVec[i].x*baseParticleParamVec[i].x*chargeSelfScale;
                    totalCharge += baseParticleParamVec[i].x;
                    if (doLJPME)
                        ewaldSelfEnergy += baseParticleParamVec[i].z*pow(baseParticleParamVec[i].y, 6)*dispersionSelfScale;
                }
            }
        }
    }

    // Record the exceptions.

    if (firstException <= lastException && numExceptions > 0) {
        vector<mm_float4> baseExceptionParamsVec(numExceptions);
        for (int i = 0; i < numExceptions; i++) {
            int particle1, particle2;
            double chargeProd, sigma, epsilon;
            force.getExceptionParameters(exceptions[startIndex+i], particle1, particle2, chargeProd, sigma, epsilon);
            if (make_pair(particle1, particle2) != exceptionAtoms[i])
                throw OpenMMException("updateParametersInContext: The set of non-excluded exceptions has changed");
            baseExceptionParamsVec[i] = mm_float4(chargeProd, sigma, epsilon, 0);
        }
        baseExceptionParams.upload(baseExceptionParamsVec);
    }

    // Record parameter offsets.

    vector<vector<mm_float4> > particleOffsetVec(force.getNumParticles());
    vector<vector<mm_float4> > exceptionOffsetVec(numExceptions);
    for (int i = 0; i < force.getNumParticleParameterOffsets(); i++) {
        string param;
        int particle;
        double charge, sigma, epsilon;
        force.getParticleParameterOffset(i, param, particle, charge, sigma, epsilon);
        auto paramIndex = paramIndices.find(param);
        if (paramIndex == paramIndices.end())
            throw OpenMMException("updateParametersInContext: The parameter of a particle parameter offset has changed");
        particleOffsetVec[particle].push_back(mm_float4(charge, sigma, epsilon, paramIndex->second));
    }
    for (int i = 0; i < force.getNumExceptionParameterOffsets(); i++) {
        string param;
        int exception;
        double charge, sigma, epsilon;
        force.getExceptionParameterOffset(i, param, exception, charge, sigma, epsilon);
        int index = exceptionIndex[exception];
        if (index < startIndex || index >= endIndex)
            continue;
        auto paramIndex = paramIndices.find(param);
        if (paramIndex == paramIndices.end())
            throw OpenMMException("updateParametersInContext: The parameter of an exception parameter offset has changed");
        exceptionOffsetVec[index-startIndex].push_back(mm_float4(charge, sigma, epsilon, paramIndex->second));
    }
    if (max(force.getNumParticleParameterOffsets(), 1) != particleParamOffsets.getSize())
        throw OpenMMException("updateParametersInContext: The number of particle parameter offsets has changed");
    vector<mm_float4> p, e;
    for (int i = 0; i < particleOffsetVec.size(); i++)
        for (int j = 0; j < particleOffsetVec[i].size(); j++)
            p.push_back(particleOffsetVec[i][j]);
    for (int i = 0; i < exceptionOffsetVec.size(); i++)
        for (int j = 0; j < exceptionOffsetVec[i].size(); j++)
            e.push_back(exceptionOffsetVec[i][j]);
    if (force.getNumParticleParameterOffsets() > 0)
        particleParamOffsets.upload(p);
    if (max((int) e.size(), 1) != exceptionParamOffsets.getSize())
        throw OpenMMException("updateParametersInContext: The number of exception parameter offsets has changed");
    if (e.size() > 0)
        exceptionParamOffsets.upload(e);

    // Compute other values.

    if (force.getUseDispersionCorrection() && cc.getContextIndex() == 0 && (nonbondedMethod == CutoffPeriodic || nonbondedMethod == Ewald || nonbondedMethod == PME))
        dispersionCoefficient = NonbondedForceImpl::calcDispersionCorrection(context.getSystem(), force);
    cc.invalidateMolecules(info, firstParticle <= lastParticle || force.getNumParticleParameterOffsets() > 0,
                           firstException <= lastException || force.getNumExceptionParameterOffsets() > 0);
    recomputeParams = true;
}

void CommonCalcNonbondedForceKernel::initializePmeKernels(ComputeProgram program, bool dispersion) {
    PmeKernels& kernels = dispersion ? dispersionKernels : coulombKernels;
    ComputeArray& particleParams = dispersion ? sigmaEpsilon : charges;
    if (useEspBricks) {
        initializeEspConvolution(program, dispersion ? 1 : 0);
        return;
    }

    kernels.gridIndex = program->createKernel("findAtomGridIndex");
    kernels.gridIndex->addArg(cc.getPosq());
    kernels.gridIndex->addArg(pmeAtomGridIndex);
    for (int i = 0; i < 8; i++)
        kernels.gridIndex->addArg();

    kernels.spreadCharge = program->createKernel("gridSpreadCharge");
    kernels.spreadCharge->addArg(cc.getPosq());
    kernels.spreadCharge->addArg(useFixedPointChargeSpreading ? pmeGrid2 : pmeGrid1);
    for (int i = 0; i < 8; i++)
        kernels.spreadCharge->addArg();
    kernels.spreadCharge->addArg(pmeAtomGridIndex);
    kernels.spreadCharge->addArg(particleParams);

    kernels.interpolateForce = program->createKernel("gridInterpolateForce");
    kernels.interpolateForce->addArg(cc.getPosq());
    kernels.interpolateForce->addArg(cc.getLongForceBuffer());
    kernels.interpolateForce->addArg(pmeGrid1);
    for (int i = 0; i < 8; i++)
        kernels.interpolateForce->addArg();
    kernels.interpolateForce->addArg(pmeAtomGridIndex);
    kernels.interpolateForce->addArg(particleParams);

    if (useFixedPointChargeSpreading) {
        kernels.finishSpread = program->createKernel("finishSpreadCharge");
        kernels.finishSpread->addArg(pmeGrid2);
        kernels.finishSpread->addArg(pmeGrid1);
    }
    if (espProfile) {
        initializeEspConvolution(program, dispersion ? 1 : 0);
    }
    else {
        kernels.convolution = program->createKernel("reciprocalConvolution");
        kernels.energy = program->createKernel("gridEvaluateEnergy");
        kernels.convolution->addArg(pmeGrid2);
        kernels.energy->addArg(pmeGrid2);
        if (usePmeQueue)
            kernels.energy->addArg(pmeEnergyBuffer);
        else
            kernels.energy->addArg(cc.getEnergyBuffer());
        for (const auto& kernel : {kernels.convolution, kernels.energy}) {
            kernel->addArg(dispersion ? pmeDispersionBsplineModuliX : pmeBsplineModuliX);
            kernel->addArg(dispersion ? pmeDispersionBsplineModuliY : pmeBsplineModuliY);
            kernel->addArg(dispersion ? pmeDispersionBsplineModuliZ : pmeBsplineModuliZ);
            for (int i = 0; i < 3; i++)
                kernel->addArg();
        }
    }
}

void CommonCalcNonbondedForceKernel::createEspBricks() {
    espBricks.reset(new GridBricks(cc, cc.getNumAtoms(), gridSizeX, gridSizeY, gridSizeZ, getBrickWindow(*espWindow), {{0, 1}},
            cc.getCacheBlockSize()));

    // Create the kernels for each interaction.

    bool isFirst = true;
    for (int channel = 0; channel < 2; channel++) {
        if (channel == 0 ? !hasCoulomb : !(doLJPME && hasLJ))
            continue;
        map<string, string> defines = espBricks->getDefines();
        defines["FORCE_SCALE"] = "(-1)";
        ComputeArray& weights = (channel == 1 ? sigmaEpsilon : charges);
        if (channel == 1) {
            defines["WEIGHT_TYPE"] = "float2";
            defines["WEIGHT(atom)"] = "(8*weight[atom].x*weight[atom].x*weight[atom].x*weight[atom].y)";
        }
        else {
            const string scale = cc.doubleToString(sqrt(ONE_4PI_EPS0));
            defines["WEIGHT_TYPE"] = (usePosqCharges ? "real4" : "real");
            defines["WEIGHT(atom)"] = (usePosqCharges ? "("+scale+"*weight[atom].w)" : "("+scale+"*weight[atom])");
        }
        ComputeProgram program = cc.compileProgram(espBricks->getWindowSource()+espBrickSource, defines);
        if (isFirst)
            espBricks->createKernels(program, cc.getPosq());
        espSpreadKernel[channel] = program->createKernel("spreadScalar");
        espGatherKernel[channel] = program->createKernel("gatherScalar");
        espSpreadKernel[channel]->addArg();
        espGatherKernel[channel]->addArg(pmeGrid1);
        for (ComputeKernel& kernel : {ref(espSpreadKernel[channel]), ref(espGatherKernel[channel])}) {
            if (channel == 0 && usePosqCharges)
                kernel->addArg(cc.getPosq());
            else
                kernel->addArg(weights);
        }
        espSpreadKernel[channel]->addArg(espBricks->getBrickGrid());
        espGatherKernel[channel]->addArg(cc.getLongForceBuffer());
        espBricks->addAtomArgs(espSpreadKernel[channel]);
        espBricks->addAtomArgs(espGatherKernel[channel]);
        for (int i = 0; i < 3; i++)
            espGatherKernel[channel]->addArg();

        // The transform of the Coulomb interaction is zero for k*cutoff > 14.471 (see espMesh.cc).  The one for dispersion
        // extends over the full grid.

        const double bandLimit = (channel == 1 ? numeric_limits<double>::infinity() : 14.471/(2*M_PI*espCutoff));
        espConvolution[channel].reset(new GridConvolution(cc, *espBricks, espConvolutionSource, true, bandLimit));
        espConvolution[channel]->setEnergyBuffer(usePmeQueue ? pmeEnergyBuffer : cc.getEnergyBuffer());
        isFirst = false;
    }
}

void CommonCalcNonbondedForceKernel::computeEspReciprocal(bool includeEnergy) {
    Vec3 boxVectors[3];
    cc.getPeriodicBoxVectors(boxVectors[0], boxVectors[1], boxVectors[2]);
    mm_double4 recipBoxVectors[3];
    cc.computeReciprocalBoxVectors(recipBoxVectors);
    mm_float4 box[3], recipBox[3];
    for (int i = 0; i < 3; i++) {
        box[i] = mm_float4((float) boxVectors[i][0], (float) boxVectors[i][1], (float) boxVectors[i][2], 0);
        recipBox[i] = mm_float4((float) recipBoxVectors[i].x, (float) recipBoxVectors[i].y, (float) recipBoxVectors[i].z, 0);
    }
    if (espConvolution[0] || espConvolution[1])
        espBricks->sortAtoms(box, recipBox);
    if (includeEnergy && usePmeQueue)
        cc.clearBuffer(pmeEnergyBuffer);
    for (int channel = 0; channel < 2; channel++) {
        if (!espConvolution[channel])
            continue;
        espConvolution[channel]->updateMultiplier(boxVectors, pmeGrid2, [&]() {
            espApply[channel]->setArg(3, 0);
            espApply[channel]->execute(espInfluence[channel].getSize());
        });
        espConvolution[channel]->spreadAndExecute(espSpreadKernel[channel], pmeGrid1, false, includeEnergy);
        for (int i = 0; i < 3; i++)
            espGatherKernel[channel]->setArg(8+i, recipBox[i]);
        espBricks->executeGather(espGatherKernel[channel]);
    }
}

void CommonCalcNonbondedForceKernel::initializeEspConvolution(ComputeProgram program, int channel) {
    int size = gridSizeX*gridSizeY*(gridSizeZ/2+1);
    espInfluence[channel].initialize(cc, size, cc.getUseDoublePrecision() ? sizeof(double) : sizeof(float), "espInfluence");
    if (!espModuli.isInitialized()) {
        vector<double> values;
        for (int n : {gridSizeX, gridSizeY, gridSizeZ}) {
            auto axis = FixedChargeEsp::inverseModuli(n, *espWindow);
            values.insert(values.end(), axis.begin(), axis.end());
        }
        espModuli.initialize<double>(cc, values.size(), "espWindowModuli");
        espModuli.upload(values);
    }
    espBuildInfluence[channel] = program->createKernel("buildEspInfluence");
    espBuildInfluence[channel]->addArg(espInfluence[channel]);
    espBuildInfluence[channel]->addArg(espModuli);
    for (int i = 0; i < 4; ++i)
        espBuildInfluence[channel]->addArg();
    if (channel == 1)
        espBuildInfluence[channel]->addArg();
    else
        espBuildInfluence[channel]->addArg(espModuli); // Only dispersion reads Fourier samples.
    espApply[channel] = program->createKernel("applyEspInfluence");
    espApply[channel]->addArg(pmeGrid2);
    espApply[channel]->addArg(espInfluence[channel]);
    if (usePmeQueue)
        espApply[channel]->addArg(pmeEnergyBuffer);
    else
        espApply[channel]->addArg(cc.getEnergyBuffer());
    espApply[channel]->addArg();
}

void CommonCalcNonbondedForceKernel::updatePmeBox() {
    Vec3 boxVectors[3];
    cc.getPeriodicBoxVectors(boxVectors[0], boxVectors[1], boxVectors[2]);
    if (std::equal(boxVectors, boxVectors+3, pmeBox))
        return;

    double determinant = boxVectors[0][0]*boxVectors[1][1]*boxVectors[2][2];
    double scale = 1.0/determinant;
    mm_double4 recipBoxVectors[3];
    recipBoxVectors[0] = mm_double4(boxVectors[1][1]*boxVectors[2][2]*scale, 0, 0, 0);
    recipBoxVectors[1] = mm_double4(-boxVectors[1][0]*boxVectors[2][2]*scale, boxVectors[0][0]*boxVectors[2][2]*scale, 0, 0);
    recipBoxVectors[2] = mm_double4((boxVectors[1][0]*boxVectors[2][1]-boxVectors[1][1]*boxVectors[2][0])*scale, -boxVectors[0][0]*boxVectors[2][1]*scale, boxVectors[0][0]*boxVectors[1][1]*scale, 0);
    mm_float4 recipBoxVectorsFloat[3];
    for (int i = 0; i < 3; i++)
        recipBoxVectorsFloat[i] = mm_float4((float) recipBoxVectors[i].x, (float) recipBoxVectors[i].y, (float) recipBoxVectors[i].z, 0);

    auto setReciprocalBoxArgs = [&](const ComputeKernel& kernel, int firstArg) {
        if (cc.getUseDoublePrecision())
            for (int i = 0; i < 3; i++)
                kernel->setArg(firstArg+i, recipBoxVectors[i]);
        else
            for (int i = 0; i < 3; i++)
                kernel->setArg(firstArg+i, recipBoxVectorsFloat[i]);
    };

    // Bind every active mesh kernel here, including index kernels that are
    // launched only when the atom list is sorted again.
    auto setMeshBoxArgs = [&](PmeKernels& kernels) {
        setPeriodicBoxArgs(cc, kernels.gridIndex, 2);
        setReciprocalBoxArgs(kernels.gridIndex, 7);
        setPeriodicBoxArgs(cc, kernels.spreadCharge, 2);
        setReciprocalBoxArgs(kernels.spreadCharge, 7);
        setPeriodicBoxArgs(cc, kernels.interpolateForce, 3);
        setReciprocalBoxArgs(kernels.interpolateForce, 8);
        if (!espProfile) {
            setReciprocalBoxArgs(kernels.convolution, 4);
            setReciprocalBoxArgs(kernels.energy, 5);
        }
    };
    if (hasCoulomb && !useEspBricks)
        setMeshBoxArgs(coulombKernels);
    if (doLJPME && !useEspBricks)
        setMeshBoxArgs(dispersionKernels);
    if (espProfile)
        updateEspInfluence(boxVectors);
    std::copy(boxVectors, boxVectors+3, pmeBox);
}

void CommonCalcNonbondedForceKernel::updateEspInfluence(const Vec3* box) {
    double volume = box[0][0]*box[1][1]*box[2][2];
    Vec3 a = box[1].cross(box[2])*(2*M_PI/volume);
    Vec3 b = box[2].cross(box[0])*(2*M_PI/volume);
    Vec3 c = box[0].cross(box[1])*(2*M_PI/volume);
    if (doLJPME) {
        if (espDispersionTable.empty()) {
            // The release table is dimensional at rc=0.7 nm. Store a universal transform.
            for (int i = 0; i < espProfile->dispersionFourier.size; ++i)
                espDispersionTable.push_back(espProfile->dispersionFourier[i]*(0.7*0.7*0.7));
        }
        // The maximum reciprocal norm is at a corner of the mode box. Include
        // all four cubic interpolation samples and allow a small margin for NPT moves.
        double maxK2 = 0;
        for (int sx : {-1, 1})
            for (int sy : {-1, 1}) {
                Vec3 corner = a*(sx*(dispersionGridSizeX/2))+b*(sy*(dispersionGridSizeY/2))+c*(dispersionGridSizeZ/2);
                maxK2 = std::max(maxK2, corner.dot(corner));
            }
        size_t needed = (size_t) std::ceil(128*espCutoff*std::sqrt(maxK2))+3;
        if (needed > espDispersionTable.size()) {
            while (espDispersionTable.size() < needed+32)
                espDispersionTable.push_back(FixedChargeEsp::dispersionTailSample(espDispersionTable.size()/128.0, espProfile->dispersionScalar));
        }
        if (!espDispersionSamples.isInitialized() || espDispersionSamples.getSize() < espDispersionTable.size()) {
            if (!espDispersionSamples.isInitialized())
                espDispersionSamples.initialize<double>(cc, espDispersionTable.size(), "espDispersionSamples");
            else
                espDispersionSamples.resize(espDispersionTable.size());
            espDispersionSamples.upload(espDispersionTable);
            espBuildInfluence[1]->setArg(6, espDispersionSamples);
        }
    }
    if (usePmeQueue) {
        // An upload can return before the data has arrived on the device.  Only the default queue waits for it, so the
        // kernels launched below on the PME queue must wait for the default queue.

        cc.restoreDefaultQueue();
        paramsSyncEvent->enqueue();
        paramsSyncEvent->queueWait(pmeQueue);
        cc.setCurrentQueue(pmeQueue);
    }
    for (int channel = 0; channel < 2; ++channel) {
        if (!espBuildInfluence[channel])
            continue;
        auto kernel = espBuildInfluence[channel];
        kernel->setArg(2, mm_double4(a[0], a[1], a[2], 0));
        kernel->setArg(3, mm_double4(b[0], b[1], b[2], 0));
        kernel->setArg(4, mm_double4(c[0], c[1], c[2], 0));
        kernel->setArg(5, 1/volume);
        kernel->execute(espInfluence[channel].getSize());
    }
}

void CommonCalcNonbondedForceKernel::getPMEParameters(double& alpha, int& nx, int& ny, int& nz) const {
    if (nonbondedMethod != PME && nonbondedMethod != LJPME)
        throw OpenMMException("getPMEParametersInContext: This Context is not using PME or LJPME");
    if (usingCpuPme)
        cpuPme.getAs<CalcPmeReciprocalForceKernel>().getPMEParameters(alpha, nx, ny, nz);
    else {
        alpha = this->alpha;
        nx = gridSizeX;
        ny = gridSizeY;
        nz = gridSizeZ;
    }
}

void CommonCalcNonbondedForceKernel::getLJPMEParameters(double& alpha, int& nx, int& ny, int& nz) const {
    if (nonbondedMethod != LJPME)
        throw OpenMMException("getLJPMEParametersInContext: This Context is not using LJPME");
    alpha = dispersionAlpha;
    nx = dispersionGridSizeX;
    ny = dispersionGridSizeY;
    nz = dispersionGridSizeZ;
}
