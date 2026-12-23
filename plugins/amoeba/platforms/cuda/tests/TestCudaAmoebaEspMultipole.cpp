/* -------------------------------------------------------------------------- *
 *                                   OpenMM                                   *
 * -------------------------------------------------------------------------- *
 * This is part of the OpenMM molecular simulation toolkit.                   *
 * See https://openmm.org/development.                                        *
 * -------------------------------------------------------------------------- */

#include "CudaAmoebaTests.h"
#include "openmm/AmoebaMultipoleForce.h"
#include "openmm/Context.h"
#include "openmm/CustomBondForce.h"
#include "openmm/LangevinIntegrator.h"
#include "openmm/OpenMMException.h"
#include "openmm/System.h"
#include "openmm/internal/AssertionUtilities.h"
#include "sfmt/SFMT.h"
#include <cmath>
#include <iostream>
#include <limits>
#include <map>
#include <string>
#include <vector>

using namespace OpenMM;
using namespace std;

namespace {

struct Evaluation {
    double energy;
    vector<Vec3> forces;
};

static void addWaters(System& system, AmoebaMultipoleForce* force, int numParticles) {
    for (int i = 0; i < numParticles; i += 3) {
        system.addParticle(15.995);
        system.addParticle(1.008);
        system.addParticle(1.008);
    }

    vector<double> oxygenDipole(3), hydrogenDipole(3), oxygenQuadrupole(9), hydrogenQuadrupole(9);
    oxygenDipole[2] = 7.5561214e-3;
    oxygenQuadrupole[0] = 3.5403072e-4;
    oxygenQuadrupole[4] = -3.9025708e-4;
    oxygenQuadrupole[8] = 3.6226356e-5;
    hydrogenDipole[0] = -2.0420949e-3;
    hydrogenDipole[2] = -3.0787530e-3;
    hydrogenQuadrupole[0] = -3.4284825e-5;
    hydrogenQuadrupole[2] = -1.8948597e-6;
    hydrogenQuadrupole[4] = -1.0024088e-4;
    hydrogenQuadrupole[6] = -1.8948597e-6;
    hydrogenQuadrupole[8] = 1.3452570e-4;

    for (int i = 0; i < numParticles; i += 3) {
        force->addMultipole(-5.1966000e-1, oxygenDipole, oxygenQuadrupole, AmoebaMultipoleForce::Bisector,
                i+1, i+2, -1, 3.9000000e-1, 3.0698765e-1, 8.3700000e-4);
        force->addMultipole(2.5983000e-1, hydrogenDipole, hydrogenQuadrupole, AmoebaMultipoleForce::ZThenX,
                i, i+2, -1, 3.9000000e-1, 2.8135002e-1, 4.9600000e-4);
        force->addMultipole(2.5983000e-1, hydrogenDipole, hydrogenQuadrupole, AmoebaMultipoleForce::ZThenX,
                i, i+1, -1, 3.9000000e-1, 2.8135002e-1, 4.9600000e-4);

        vector<int> covalentMap;
        covalentMap.push_back(i+1);
        covalentMap.push_back(i+2);
        force->setCovalentMap(i, AmoebaMultipoleForce::Covalent12, covalentMap);

        covalentMap.clear();
        covalentMap.push_back(i);
        covalentMap.push_back(i+1);
        covalentMap.push_back(i+2);
        force->setCovalentMap(i, AmoebaMultipoleForce::PolarizationCovalent11, covalentMap);
        force->setCovalentMap(i+1, AmoebaMultipoleForce::PolarizationCovalent11, covalentMap);
        force->setCovalentMap(i+2, AmoebaMultipoleForce::PolarizationCovalent11, covalentMap);

        covalentMap.clear();
        covalentMap.push_back(i);
        force->setCovalentMap(i+1, AmoebaMultipoleForce::Covalent12, covalentMap);
        force->setCovalentMap(i+2, AmoebaMultipoleForce::Covalent12, covalentMap);

        covalentMap.clear();
        covalentMap.push_back(i+2);
        force->setCovalentMap(i+1, AmoebaMultipoleForce::Covalent13, covalentMap);
        covalentMap[0] = i+1;
        force->setCovalentMap(i+2, AmoebaMultipoleForce::Covalent13, covalentMap);
    }
}

static void setupWaterSystem(System& system, AmoebaMultipoleForce* force,
        AmoebaMultipoleForce::PolarizationType polarizationType,
        AmoebaMultipoleForce::ReciprocalSpaceKernelType reciprocalType,
        vector<Vec3>& positions, double ionCharge = 0.0) {
    const int numParticles = 12;
    const double boxDimension = 1.8643;
    system.setDefaultPeriodicBoxVectors(Vec3(boxDimension, 0.0, 0.0),
                                        Vec3(0.0, boxDimension, 0.0),
                                        Vec3(0.0, 0.0, boxDimension));

    force->setNonbondedMethod(AmoebaMultipoleForce::PME);
    force->setReciprocalSpaceKernelType(reciprocalType);
    force->setPolarizationType(polarizationType);
    force->setCutoffDistance(0.70);
    force->setMutualInducedTargetEpsilon(1.0e-6);
    force->setMutualInducedMaxIterations(500);
    force->setAEwald(5.4459052);
    force->setEwaldErrorTolerance(1.0e-4);
    if (polarizationType == AmoebaMultipoleForce::Extrapolated) {
        vector<double> coefs;
        coefs.push_back(0.0);
        coefs.push_back(-0.3);
        coefs.push_back(0.0);
        coefs.push_back(1.3);
        force->setExtrapolationCoefficients(coefs);
    }

    vector<int> pmeGridDimension(3, 20);
    force->setPmeGridDimensions(pmeGridDimension);

    addWaters(system, force, numParticles);

    if (ionCharge != 0.0) {
        // A non-polarizable ion between the waters gives the system a net charge.
        system.addParticle(22.99);
        force->addMultipole(ionCharge, vector<double>(3, 0.0), vector<double>(9, 0.0), AmoebaMultipoleForce::NoAxisType,
                -1, -1, -1, 3.9000000e-1, 0.0, 0.0);
    }

    CustomBondForce* bonds = new CustomBondForce("0");
    for (int i = 0; i < numParticles; i += 3) {
        bonds->addBond(i, i+1, vector<double>());
        bonds->addBond(i, i+2, vector<double>());
    }
    system.addForce(bonds);
    system.addForce(force);

    positions.resize(numParticles);
    positions[0] = Vec3(-8.7387270e-01, 5.3220410e-01, 7.4214000e-03);
    positions[1] = Vec3(-9.6050090e-01, 5.1173410e-01, -2.2202700e-02);
    positions[2] = Vec3(-8.5985900e-01, 4.9658230e-01, 1.0283390e-01);
    positions[3] = Vec3(9.1767100e-02, -7.8956650e-01, 4.3804200e-01);
    positions[4] = Vec3(1.2333420e-01, -7.0267430e-01, 4.2611550e-01);
    positions[5] = Vec3(1.7267090e-01, -8.2320810e-01, 4.8124750e-01);
    positions[6] = Vec3(8.6290110e-01, 6.2153500e-02, 4.1280850e-01);
    positions[7] = Vec3(8.6385200e-01, 1.2684730e-01, 3.3887060e-01);
    positions[8] = Vec3(9.5063550e-01, 5.3173300e-02, 4.4799160e-01);
    positions[9] = Vec3(5.0844930e-01, 2.8684740e-01, -6.9293750e-01);
    positions[10] = Vec3(6.0459330e-01, 3.0620510e-01, -7.0100130e-01);
    positions[11] = Vec3(5.0590640e-01, 1.8880920e-01, -6.8813470e-01);
    if (ionCharge != 0.0)
        positions.push_back(Vec3(0.1, -0.1, 0.05));
}

static Evaluation evaluate(AmoebaMultipoleForce::PolarizationType polarizationType,
        AmoebaMultipoleForce::ReciprocalSpaceKernelType reciprocalType, double ionCharge = 0.0, double tolerance = 0.0) {
    System system;
    AmoebaMultipoleForce* force = new AmoebaMultipoleForce();
    vector<Vec3> positions;
    setupWaterSystem(system, force, polarizationType, reciprocalType, positions, ionCharge);
    if (tolerance > 0.0 || reciprocalType != AmoebaMultipoleForce::PMEKernel) {
        // Let both kernels choose their parameters from the tolerance.  ESP always does: it rejects explicit PME
        // parameters.
        force->setAEwald(0.0);
        force->setPmeGridDimensions(vector<int>(3, 0));
        if (tolerance > 0.0)
            force->setEwaldErrorTolerance(tolerance);
    }

    LangevinIntegrator integrator(0.0, 0.1, 0.01);
    Context context(system, integrator, platform);
    context.setPositions(positions);
    State state = context.getState(State::Forces | State::Energy);
    Evaluation result;
    result.energy = state.getPotentialEnergy();
    result.forces = state.getForces();
    return result;
}

static void assertFiniteResult(const Evaluation& result, const string& label) {
    ASSERT(std::isfinite(result.energy));
    double norm2 = 0.0;
    for (int i = 0; i < (int) result.forces.size(); i++) {
        ASSERT(std::isfinite(result.forces[i][0]));
        ASSERT(std::isfinite(result.forces[i][1]));
        ASSERT(std::isfinite(result.forces[i][2]));
        norm2 += result.forces[i][0]*result.forces[i][0] +
                 result.forces[i][1]*result.forces[i][1] +
                 result.forces[i][2]*result.forces[i][2];
    }
    ASSERT(norm2 > 1.0e-12);
    cout << label << " energy=" << result.energy << " forceNorm=" << sqrt(norm2) << endl;
}

static void testEspExecutesForPolarizationModes() {
    const Evaluation direct = evaluate(AmoebaMultipoleForce::Direct, AmoebaMultipoleForce::ESPKernel);
    const Evaluation mutual = evaluate(AmoebaMultipoleForce::Mutual, AmoebaMultipoleForce::ESPKernel);
    const Evaluation extrapolated = evaluate(AmoebaMultipoleForce::Extrapolated, AmoebaMultipoleForce::ESPKernel);
    assertFiniteResult(direct, "direct ESP");
    assertFiniteResult(mutual, "mutual ESP");
    assertFiniteResult(extrapolated, "extrapolated ESP");
    const double energyScale = max(1.0, fabs(direct.energy));
    ASSERT(fabs(mutual.energy-direct.energy)/energyScale < 0.2);
    ASSERT(fabs(extrapolated.energy-direct.energy)/energyScale < 0.2);
}

static void testEspAndPmeAreReasonablyCloseForDirect() {
    const Evaluation pme = evaluate(AmoebaMultipoleForce::Direct, AmoebaMultipoleForce::PMEKernel);
    const Evaluation esp = evaluate(AmoebaMultipoleForce::Direct, AmoebaMultipoleForce::ESPKernel);
    assertFiniteResult(pme, "direct PME");
    assertFiniteResult(esp, "direct ESP close-check");
    const double energyScale = max(1.0, fabs(pme.energy));
    ASSERT(fabs(esp.energy-pme.energy)/energyScale < 0.2);
}

static double relativeError(const vector<Vec3>& value, const vector<Vec3>& reference) {
    double diff2 = 0.0, norm2 = 0.0;
    for (int i = 0; i < (int) reference.size(); i++) {
        const Vec3 d = value[i]-reference[i];
        diff2 += d.dot(d);
        norm2 += reference[i].dot(reference[i]);
    }
    return sqrt(diff2/norm2);
}

static double relativeForceError(const Evaluation& value, const Evaluation& reference) {
    return relativeError(value.forces, reference.forces);
}

// Against a tightly converged PME reference, ESP must be about as accurate as PME at the same tolerance.  (Absolute
// thresholds do not work on this four-water system: its forces are small, and even PME at 1e-6 is off by ~1e-3.)
static void testEspAccuracyMatchesPme() {
    const double tol = 1e-6;
    for (AmoebaMultipoleForce::PolarizationType type : {AmoebaMultipoleForce::Direct, AmoebaMultipoleForce::Mutual}) {
        const Evaluation reference = evaluate(type, AmoebaMultipoleForce::PMEKernel, 0.0, 1e-8);
        const Evaluation pme = evaluate(type, AmoebaMultipoleForce::PMEKernel, 0.0, tol);
        const Evaluation esp = evaluate(type, AmoebaMultipoleForce::ESPKernel, 0.0, tol);
        const double pmeForceError = relativeForceError(pme, reference);
        const double espForceError = relativeForceError(esp, reference);
        const double pmeEnergyError = fabs(pme.energy-reference.energy)/fabs(reference.energy);
        const double espEnergyError = fabs(esp.energy-reference.energy)/fabs(reference.energy);
        cout << "polarization " << type << ": relative force error PME " << pmeForceError << " ESP " << espForceError
             << ", energy error PME " << pmeEnergyError << " ESP " << espEnergyError << endl;
        ASSERT(espForceError < 2*pmeForceError+1e-4);
        ASSERT(espEnergyError < 2*pmeEnergyError+1e-4);
    }
}

// Permanent dipoles switched on by updateParametersInContext() after the Context was created without them must give
// the same result as a Context created with them.  The quadrupoles are zero, so the ESP self-term kernel, which is
// skipped when there are neither dipoles nor quadrupoles, depends on the refreshed dipole flag (before the fix the
// updated Context was 478 kJ/mol off on a 2,685-atom water box).
static void testEspDipolesAddedByUpdateParameters() {
    System system;
    AmoebaMultipoleForce* force = new AmoebaMultipoleForce();
    vector<Vec3> positions;
    setupWaterSystem(system, force, AmoebaMultipoleForce::Mutual, AmoebaMultipoleForce::ESPKernel, positions);
    force->setAEwald(0.0);
    force->setPmeGridDimensions(vector<int>(3, 0));
    force->setEwaldErrorTolerance(1e-5);
    vector<vector<double> > dipoles(force->getNumMultipoles());
    for (int i = 0; i < force->getNumMultipoles(); i++) {
        double charge, thole, damping, polarity;
        int axisType, atomZ, atomX, atomY;
        vector<double> quadrupole;
        force->getMultipoleParameters(i, charge, dipoles[i], quadrupole, axisType, atomZ, atomX, atomY, thole, damping, polarity);
        force->setMultipoleParameters(i, charge, vector<double>(3, 0.0), vector<double>(9, 0.0), axisType, atomZ, atomX, atomY, thole, damping, polarity);
    }
    LangevinIntegrator integrator1(0.0, 0.1, 0.01);
    Context context1(system, integrator1, platform);
    context1.setPositions(positions);
    context1.getState(State::Energy);
    for (int i = 0; i < force->getNumMultipoles(); i++) {
        double charge, thole, damping, polarity;
        int axisType, atomZ, atomX, atomY;
        vector<double> dipole, quadrupole;
        force->getMultipoleParameters(i, charge, dipole, quadrupole, axisType, atomZ, atomX, atomY, thole, damping, polarity);
        force->setMultipoleParameters(i, charge, dipoles[i], vector<double>(9, 0.0), axisType, atomZ, atomX, atomY, thole, damping, polarity);
    }
    force->updateParametersInContext(context1);
    State updated = context1.getState(State::Energy | State::Forces);
    LangevinIntegrator integrator2(0.0, 0.1, 0.01);
    Context context2(system, integrator2, platform);
    context2.setPositions(positions);
    State fresh = context2.getState(State::Energy | State::Forces);

    // The energy is the sum of much larger terms, and it is not reproducible to all digits in single precision.

    ASSERT_EQUAL_TOL(fresh.getPotentialEnergy(), updated.getPotentialEnergy(), 1e-4);
    for (int i = 0; i < (int) positions.size(); i++)
        ASSERT_EQUAL_VEC(fresh.getForces()[i], updated.getForces()[i], 1e-4);
}

// Very small damping factors, such as in alchemical calculations, turn off the damping.  The powers of the distance divided by
// them must not overflow.  The hydrogens are not polarizable, because undamped dipoles inside a molecule are not stable.
static void testSmallDampingFactors() {
    for (AmoebaMultipoleForce::PolarizationType type : {AmoebaMultipoleForce::Direct, AmoebaMultipoleForce::Mutual})
        for (AmoebaMultipoleForce::ReciprocalSpaceKernelType kernel : {AmoebaMultipoleForce::PMEKernel, AmoebaMultipoleForce::ESPKernel}) {
            Evaluation reference;
            for (double damping : {1e-2, 1e-3, 1e-4, 1e-8, 1e-15, 0.0}) {
                System system;
                AmoebaMultipoleForce* force = new AmoebaMultipoleForce();
                vector<Vec3> positions;
                setupWaterSystem(system, force, type, kernel, positions);
                force->setAEwald(0.0);
                force->setPmeGridDimensions(vector<int>(3, 0));
                for (int i = 0; i < force->getNumMultipoles(); i++) {
                    double charge, thole, oldDamping, polarity;
                    int axisType, atomZ, atomX, atomY;
                    vector<double> dipole, quadrupole;
                    force->getMultipoleParameters(i, charge, dipole, quadrupole, axisType, atomZ, atomX, atomY, thole, oldDamping, polarity);
                    force->setMultipoleParameters(i, charge, dipole, quadrupole, axisType, atomZ, atomX, atomY, thole, damping, i%3 == 0 ? polarity : 0.0);
                }
                LangevinIntegrator integrator(0.0, 0.1, 0.01);
                Context context(system, integrator, platform);
                context.setPositions(positions);
                State state = context.getState(State::Forces | State::Energy);
                if (damping == 1e-2) {
                    reference.energy = state.getPotentialEnergy();
                    reference.forces = state.getForces();
                    assertFiniteResult(reference, "small damping factors");
                }
                ASSERT_EQUAL_TOL(reference.energy, state.getPotentialEnergy(), 1e-4);
                for (int i = 0; i < (int) positions.size(); i++)
                    ASSERT_EQUAL_VEC(reference.forces[i], state.getForces()[i], 1e-4);
            }
        }
}

// The solver only keeps the errors of the most recent iterations, and it does not reserve memory for every possible one.
static void testManyIterations() {
    Evaluation results[3];
    for (int i = 0; i < 3; i++) {
        System system;
        AmoebaMultipoleForce* force = new AmoebaMultipoleForce();
        vector<Vec3> positions;
        setupWaterSystem(system, force, AmoebaMultipoleForce::Mutual, AmoebaMultipoleForce::ESPKernel, positions);
        force->setAEwald(0.0);
        force->setPmeGridDimensions(vector<int>(3, 0));
        if (i == 1) {
            force->setMutualInducedTargetEpsilon(1e-20);
            force->setMutualInducedMaxIterations(700);
        }
        if (i == 2)
            force->setMutualInducedMaxIterations(numeric_limits<int>::max());
        LangevinIntegrator integrator(0.0, 0.1, 0.01);
        Context context(system, integrator, platform);
        context.setPositions(positions);
        State state = context.getState(State::Forces | State::Energy);
        results[i].energy = state.getPotentialEnergy();
        results[i].forces = state.getForces();
    }
    for (int i = 1; i < 3; i++) {
        ASSERT_EQUAL_TOL(results[0].energy, results[i].energy, 1e-4);
        ASSERT(relativeForceError(results[i], results[0]) < 1e-4);
    }
}

// Select a random point in a cube of width 1 around the origin.
static Vec3 selectRandomPoint(OpenMM_SFMT::SFMT& sfmt) {
    // The compiler may evaluate the arguments of a function in any order, so every number has its own statement.

    Vec3 point;
    for (int i = 0; i < 3; i++)
        point[i] = genrand_real2(sfmt)-0.5;
    return point;
}

// Select two random orthogonal unit vectors.
static void selectRandomAxes(OpenMM_SFMT::SFMT& sfmt, Vec3 (&direction)[2]) {
    for (Vec3& d : direction)
        d = selectRandomPoint(sfmt);
    direction[0] /= sqrt(direction[0].dot(direction[0]));
    direction[1] -= direction[0]*direction[0].dot(direction[1]);
    direction[1] /= sqrt(direction[1].dot(direction[1]));
}

// Molecules that only differ in which atoms define the axes of the multipoles must not be exchanged when atoms are reordered.
static void testDifferentAxisAtoms(bool differentChirality) {
    const int gridSize = 7, numMolecules = gridSize*gridSize*gridSize, moleculeSize = 5;
    const double spacing = 0.32;
    OpenMM_SFMT::SFMT sfmt;
    init_gen_rand(0, sfmt);
    vector<Vec3> positions;
    for (int i = 0; i < numMolecules; i++) {
        const Vec3 center = Vec3(i/(gridSize*gridSize), (i/gridSize)%gridSize, i%gridSize)*spacing;
        Vec3 direction[2];
        selectRandomAxes(sfmt, direction);
        positions.push_back(center);
        positions.push_back(center+direction[0]*0.0957);
        positions.push_back(center-direction[0]*0.024+direction[1]*0.0927);
        const Vec3 normal = direction[0].cross(direction[1]);
        positions.push_back(center+normal*0.1);
        positions.push_back(center-normal*0.1);
    }
    Evaluation results[2];
    for (int i = 0; i < 2; i++) {
        System system;
        system.setDefaultPeriodicBoxVectors(Vec3(gridSize*spacing, 0, 0), Vec3(0, gridSize*spacing, 0), Vec3(0, 0, gridSize*spacing));
        AmoebaMultipoleForce* force = new AmoebaMultipoleForce();
        force->setNonbondedMethod(AmoebaMultipoleForce::PME);
        force->setReciprocalSpaceKernelType(AmoebaMultipoleForce::ESPKernel);
        force->setCutoffDistance(0.7);
        force->setMutualInducedTargetEpsilon(1e-6);
        force->setEwaldErrorTolerance(1e-4);
        system.addForce(force);
        for (int j = 0; j < numMolecules; j++) {
            const int first = moleculeSize*j, type = j%2;
            const vector<double> none(3, 0), noQuadrupole(9, 0), dipole = {0, 0.01, 0.01};
            if (differentChirality)
                force->addMultipole(-0.5, dipole, noQuadrupole, AmoebaMultipoleForce::ZThenX, first+1, first+2, first+3+type, 0.39, 0.307, 8.37e-4);
            else
                force->addMultipole(-0.5, dipole, noQuadrupole, AmoebaMultipoleForce::ZThenX, first+1+type, first+2-type, -1, 0.39, 0.307, 8.37e-4);
            for (int k = 1; k < moleculeSize; k++)
                force->addMultipole(k < 3 ? 0.25 : 0, none, noQuadrupole, AmoebaMultipoleForce::NoAxisType, -1, -1, -1, 0.39, 0.281, k < 3 ? 4.96e-4 : 0);
            for (int k = 0; k < moleculeSize; k++) {
                // No atoms are reordered if all of them have different masses.

                system.addParticle(i == 0 ? 1.0 : 1.0+0.001*(first+k));
                force->setCovalentMap(first+k, AmoebaMultipoleForce::PolarizationCovalent11, {first, first+1, first+2, first+3, first+4});
                if (k == 0)
                    force->setCovalentMap(first, AmoebaMultipoleForce::Covalent12, {first+1, first+2, first+3, first+4});
                else {
                    force->setCovalentMap(first+k, AmoebaMultipoleForce::Covalent12, {first});
                    vector<int> others;
                    for (int m = 1; m < moleculeSize; m++)
                        if (m != k)
                            others.push_back(first+m);
                    force->setCovalentMap(first+k, AmoebaMultipoleForce::Covalent13, others);
                }
            }
        }
        LangevinIntegrator integrator(0.0, 0.1, 0.01);
        Context context(system, integrator, platform);
        context.setPositions(positions);
        State state = context.getState(State::Forces | State::Energy);
        results[i].energy = state.getPotentialEnergy();
        results[i].forces = state.getForces();
    }
    ASSERT_EQUAL_TOL(results[1].energy, results[0].energy, 1e-5);
    ASSERT(relativeForceError(results[0], results[1]) < 1e-4);
}

// The neutralizing-plasma energy of a net charge depends on the splitting.  ESP must use its own PSWF background
// term, not the Gaussian one, or ESP and PME differ by a constant proportional to Q^2/V.
static void testEspNeutralizingPlasmaEnergy() {
    const double tol = 1e-6;
    const double pmeNeutral = evaluate(AmoebaMultipoleForce::Direct, AmoebaMultipoleForce::PMEKernel, 0.0, tol).energy;
    const double pmeCharged = evaluate(AmoebaMultipoleForce::Direct, AmoebaMultipoleForce::PMEKernel, 1.0, tol).energy;
    for (AmoebaMultipoleForce::ReciprocalSpaceKernelType kernel : {AmoebaMultipoleForce::ESPKernel, AmoebaMultipoleForce::ESPC5Kernel}) {
        const double espTol = (kernel == AmoebaMultipoleForce::ESPC5Kernel ? 1e-5 : tol);
        const double neutral = evaluate(AmoebaMultipoleForce::Direct, kernel, 0.0, espTol).energy-pmeNeutral;
        const double charged = evaluate(AmoebaMultipoleForce::Direct, kernel, 1.0, espTol).energy-pmeCharged;
        cout << "ESP-PME energy: neutral " << neutral << " charged " << charged << endl;
        ASSERT(fabs(charged-neutral) < 0.01);  // 0.6 to 0.7 kJ/mol with the Gaussian term
    }
}

// Explicit PME parameters would replace the mesh that ESP derives from the cutoff and tolerance, so they are rejected.
static void testEspRejectsExplicitPmeParameters(AmoebaMultipoleForce::ReciprocalSpaceKernelType kernel) {
    System system;
    AmoebaMultipoleForce* force = new AmoebaMultipoleForce();
    vector<Vec3> positions;
    setupWaterSystem(system, force, AmoebaMultipoleForce::Direct, kernel, positions);
    LangevinIntegrator integrator(0.0, 0.1, 0.01);
    bool threwException = false;
    try {
        Context context(system, integrator, platform);
    }
    catch (const OpenMMException& e) {
        threwException = true;
        ASSERT(string(e.what()).find("explicit PME parameters") != string::npos);
    }
    ASSERT(threwException);
}

// Tolerances outside the supported range must be rejected when the Context is created, not mapped to an
// arbitrary (or out-of-range) entry of the tolerance-to-bandwidth table.
static void testEspToleranceRangeIsChecked(AmoebaMultipoleForce::ReciprocalSpaceKernelType kernel, double tooSmall, const string& range) {
    for (double tolerance : {0.5, 2.0, tooSmall}) {
        bool threwException = false;
        try {
            evaluate(AmoebaMultipoleForce::Direct, kernel, 0.0, tolerance);
        }
        catch (const OpenMMException& e) {
            threwException = true;
            ASSERT(string(e.what()).find(range) != string::npos);
        }
        ASSERT(threwException);
    }
}

// 343 waters in a box with these periodic vectors, and optionally an ion that gives it a net charge.
struct WaterBox {
    Vec3 box[3];
    AmoebaMultipoleForce::PolarizationType polarization = AmoebaMultipoleForce::Mutual;
    double cutoff = 0.7;
    double ionCharge = 0.0;
    map<string, string> properties;
};

struct WaterBoxResult {
    Evaluation evaluation;
    vector<Vec3> inducedDipoles;
    double alpha;
    int grid[3];
};

static WaterBoxResult evaluateWaterBox(const WaterBox& options, AmoebaMultipoleForce::ReciprocalSpaceKernelType kernel, double tolerance) {
    const int gridSize = 7, numMolecules = gridSize*gridSize*gridSize;
    System system;
    system.setDefaultPeriodicBoxVectors(options.box[0], options.box[1], options.box[2]);
    AmoebaMultipoleForce* force = new AmoebaMultipoleForce();
    force->setNonbondedMethod(AmoebaMultipoleForce::PME);
    force->setReciprocalSpaceKernelType(kernel);
    force->setPolarizationType(options.polarization);
    force->setCutoffDistance(options.cutoff);
    force->setMutualInducedTargetEpsilon(1e-6);
    force->setEwaldErrorTolerance(tolerance);
    addWaters(system, force, 3*numMolecules);
    system.addForce(force);
    vector<Vec3> positions;
    OpenMM_SFMT::SFMT sfmt;
    init_gen_rand(0, sfmt);
    for (int i = 0; i < numMolecules; i++) {
        // The displacements avoid that all atoms are at the same place relative to the mesh points.

        const Vec3 oxygen = (options.box[0]*(i/(gridSize*gridSize))+options.box[1]*((i/gridSize)%gridSize)+options.box[2]*(i%gridSize))/gridSize
                +selectRandomPoint(sfmt)*0.02;
        Vec3 direction[2];
        selectRandomAxes(sfmt, direction);
        positions.push_back(oxygen);
        positions.push_back(oxygen+direction[0]*0.0957);
        positions.push_back(oxygen-direction[0]*0.024+direction[1]*0.0927);
    }
    if (options.ionCharge != 0.0) {
        system.addParticle(22.99);
        force->addMultipole(options.ionCharge, vector<double>(3, 0.0), vector<double>(9, 0.0), AmoebaMultipoleForce::NoAxisType, -1, -1, -1, 0.39, 0.0, 0.0);
        positions.push_back((options.box[0]+options.box[1]+options.box[2])*(0.5/gridSize));
    }
    LangevinIntegrator integrator(0.0, 0.1, 0.01);
    Context context(system, integrator, platform, options.properties);
    context.setPositions(positions);
    State state = context.getState(State::Forces | State::Energy);
    WaterBoxResult result;
    result.evaluation.energy = state.getPotentialEnergy();
    result.evaluation.forces = state.getForces();
    force->getInducedDipoles(context, result.inducedDipoles);
    force->getPMEParametersInContext(context, result.alpha, result.grid[0], result.grid[1], result.grid[2]);
    return result;
}

// Compare C5 ESP to a converged PME calculation for the polarization types, and for different cutoffs, box shapes and charges.
static void testC5Accuracy() {
    WaterBox cases[3];
    for (WaterBox& options : cases) {
        options.box[0] = Vec3(2.2, 0, 0);
        options.box[1] = Vec3(0, 2.4, 0);
        options.box[2] = Vec3(0, 0, 2.3);
    }
    cases[1].polarization = AmoebaMultipoleForce::Direct;
    cases[1].cutoff = 0.9;
    cases[2].polarization = AmoebaMultipoleForce::Extrapolated;
    cases[2].box[1] = Vec3(0.7, 2.4, 0);
    cases[2].box[2] = Vec3(-0.6, 0.8, 2.3);
    cases[2].ionCharge = 1.0;
    for (WaterBox& options : cases) {
        const WaterBoxResult reference = evaluateWaterBox(options, AmoebaMultipoleForce::PMEKernel, 1e-7);
        const WaterBoxResult result = evaluateWaterBox(options, AmoebaMultipoleForce::ESPC5Kernel, 1e-5);
        const double forceError = relativeForceError(result.evaluation, reference.evaluation);
        const double dipoleError = relativeError(result.inducedDipoles, reference.inducedDipoles);
        const double energyError = fabs(result.evaluation.energy-reference.evaluation.energy)/reference.inducedDipoles.size();
        cout << "C5: polarization " << options.polarization << ", mesh " << result.grid[0] << " " << result.grid[1] << " " << result.grid[2]
             << ", relative error of forces " << forceError << " and induced dipoles " << dipoleError
             << ", energy error per atom " << energyError << endl;
        ASSERT(forceError < 5e-4);
        ASSERT(dipoleError < 5e-4);
        ASSERT(energyError < 1e-3);
        ASSERT_EQUAL(0.0, result.alpha);
        for (int i = 0; i < 3; i++)
            ASSERT(result.grid[i]*options.cutoff >= 9*sqrt(options.box[i].dot(options.box[i])));

        // Deterministic forces are computed with different kernels.

        if (options.polarization == AmoebaMultipoleForce::Direct)
            continue;
        options.properties["DeterministicForces"] = "true";
        const WaterBoxResult deterministic = evaluateWaterBox(options, AmoebaMultipoleForce::ESPC5Kernel, 1e-5);
        ASSERT(relativeForceError(deterministic.evaluation, result.evaluation) < 2e-5);
        ASSERT(relativeError(deterministic.inducedDipoles, result.inducedDipoles) < 2e-5);
        ASSERT_EQUAL_TOL(result.evaluation.energy, deterministic.evaluation.energy, 1e-5);
    }
}

// A tighter tolerance must never make the forces less accurate.  The number of points covered by the window has to increase before
// its aliasing error dominates.  This tests both sides of the tolerances at which it does.
static void testEspErrorFollowsTolerance() {
    WaterBox options;
    options.box[0] = Vec3(2.2, 0, 0);
    options.box[1] = Vec3(0, 2.4, 0);
    options.box[2] = Vec3(0, 0, 2.3);
    options.polarization = AmoebaMultipoleForce::Direct;
    const WaterBoxResult reference = evaluateWaterBox(options, AmoebaMultipoleForce::PMEKernel, 1e-7);
    double smallest = numeric_limits<double>::infinity();
    for (double tolerance : {1e-3, 1e-4, 2.1e-5, 1.1e-5, 1e-5, 3e-6, 1e-6, 5e-7}) {
        const double error = relativeForceError(evaluateWaterBox(options, AmoebaMultipoleForce::ESPKernel, tolerance).evaluation, reference.evaluation);
        cout << "ESP: tolerance " << tolerance << ", relative error of forces " << error << endl;
        ASSERT(error < 1.2*smallest);
        smallest = min(smallest, error);
    }
    ASSERT(smallest < 5e-5);
}

// With DeterministicForces, repeating a calculation must give exactly the same forces.
static void testDeterministicForces(AmoebaMultipoleForce::ReciprocalSpaceKernelType kernel) {
    WaterBox options;
    options.box[0] = Vec3(2.2, 0, 0);
    options.box[1] = Vec3(0, 2.4, 0);
    options.box[2] = Vec3(0, 0, 2.3);
    options.properties["DeterministicForces"] = "true";
    const WaterBoxResult first = evaluateWaterBox(options, kernel, 1e-4);
    for (int i = 0; i < 3; i++) {
        const WaterBoxResult result = evaluateWaterBox(options, kernel, 1e-4);
        for (int j = 0; j < (int) result.evaluation.forces.size(); j++)
            ASSERT(result.evaluation.forces[j] == first.evaluation.forces[j]);
    }
}

// The covalent maps can be the only connection between the atoms of a molecule.  These atoms must stay together when the
// platform reorders molecules.
static void testMoleculesConnectedByCovalentMaps(AmoebaMultipoleForce::ReciprocalSpaceKernelType kernel) {
    const int gridSize = 6, numMolecules = gridSize*gridSize*gridSize;
    const double spacing = 0.4, boxSize = gridSize*spacing;
    OpenMM_SFMT::SFMT sfmt;
    init_gen_rand(0, sfmt);
    vector<Vec3> positions;
    for (int i = 0; i < numMolecules; i++) {
        Vec3 direction[2];
        selectRandomAxes(sfmt, direction);
        const Vec3 first = Vec3(i/(gridSize*gridSize), (i/gridSize)%gridSize, i%gridSize)*spacing;
        positions.push_back(first);
        positions.push_back(first+direction[0]*0.1);
    }
    Evaluation results[2];
    for (int i = 0; i < 2; i++) {
        System system;
        system.setDefaultPeriodicBoxVectors(Vec3(boxSize, 0, 0), Vec3(0, boxSize, 0), Vec3(0, 0, boxSize));
        AmoebaMultipoleForce* force = new AmoebaMultipoleForce();
        force->setNonbondedMethod(AmoebaMultipoleForce::PME);
        force->setReciprocalSpaceKernelType(kernel);
        force->setPolarizationType(AmoebaMultipoleForce::Direct);
        force->setCutoffDistance(0.7);
        force->setEwaldErrorTolerance(1e-4);
        system.addForce(force);
        for (int j = 0; j < 2*numMolecules; j++) {
            // No atoms are reordered if all of them have different masses.

            system.addParticle(i == 0 ? 1.0 : 1.0+0.001*j);
            force->addMultipole(j%2 == 0 ? -0.3 : 0.3, vector<double>(3, 0), vector<double>(9, 0), AmoebaMultipoleForce::NoAxisType, -1, -1, -1,
                    0.39, 0.3, 5e-4);
            force->setCovalentMap(j, AmoebaMultipoleForce::Covalent12, {j%2 == 0 ? j+1 : j-1});
            force->setCovalentMap(j, AmoebaMultipoleForce::PolarizationCovalent11, {j});
        }
        LangevinIntegrator integrator(0.0, 0.1, 0.01);
        Context context(system, integrator, platform);
        context.setPositions(positions);
        State state = context.getState(State::Forces | State::Energy);
        results[i].energy = state.getPotentialEnergy();
        results[i].forces = state.getForces();
    }
    ASSERT_EQUAL_TOL(results[1].energy, results[0].energy, 1e-4);
    ASSERT(relativeForceError(results[0], results[1]) < 1e-4);
}

static bool isDoublePrecisionTest() {
    return platform.getPropertyDefaultValue("Precision") == "double";
}

static void testDoublePrecisionEspIsRejected(AmoebaMultipoleForce::ReciprocalSpaceKernelType kernel) {
    bool threwException = false;
    try {
        evaluate(AmoebaMultipoleForce::Direct, kernel);
    }
    catch (const OpenMMException& e) {
        threwException = true;
        ASSERT(string(e.what()).find("not double precision") != string::npos);
    }
    ASSERT(threwException);
}

}

void runPlatformTests() {
    if (isDoublePrecisionTest()) {
        testDoublePrecisionEspIsRejected(AmoebaMultipoleForce::ESPKernel);
        testDoublePrecisionEspIsRejected(AmoebaMultipoleForce::ESPC5Kernel);
        testMoleculesConnectedByCovalentMaps(AmoebaMultipoleForce::PMEKernel);
    }
    else {
        testEspExecutesForPolarizationModes();
        testEspAndPmeAreReasonablyCloseForDirect();
        testEspNeutralizingPlasmaEnergy();
        testEspToleranceRangeIsChecked(AmoebaMultipoleForce::ESPKernel, 1e-8, "between 5e-7 and 0.1");
        testEspToleranceRangeIsChecked(AmoebaMultipoleForce::ESPC5Kernel, 9e-6, "between 1e-5 and 0.1");
        testEspRejectsExplicitPmeParameters(AmoebaMultipoleForce::ESPKernel);
        testEspRejectsExplicitPmeParameters(AmoebaMultipoleForce::ESPC5Kernel);
        testEspAccuracyMatchesPme();
        testEspDipolesAddedByUpdateParameters();
        testSmallDampingFactors();
        testManyIterations();
        testDifferentAxisAtoms(false);
        testDifferentAxisAtoms(true);
        testC5Accuracy();
        testEspErrorFollowsTolerance();
        for (auto kernel : {AmoebaMultipoleForce::PMEKernel, AmoebaMultipoleForce::ESPKernel, AmoebaMultipoleForce::ESPC5Kernel})
            testDeterministicForces(kernel);
        testMoleculesConnectedByCovalentMaps(AmoebaMultipoleForce::PMEKernel);
        testMoleculesConnectedByCovalentMaps(AmoebaMultipoleForce::ESPKernel);
    }
}

int main(int argc, char* argv[]) {
    try {
        setupKernels(argc, argv);
        runPlatformTests();
    }
    catch (const std::exception& e) {
        cout << "exception: " << e.what() << endl;
        cout << "FAIL - ERROR.  Test failed." << endl;
        return 1;
    }
    cout << "Done" << endl;
    return 0;
}
