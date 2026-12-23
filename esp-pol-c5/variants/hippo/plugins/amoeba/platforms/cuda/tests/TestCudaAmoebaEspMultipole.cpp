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
#include <cmath>
#include <iostream>
#include <vector>

using namespace OpenMM;
using namespace std;

namespace {

struct Evaluation {
    double energy;
    vector<Vec3> forces;
};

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
    if (tolerance > 0.0) {
        // Let both kernels choose their parameters from the tolerance.
        force->setAEwald(0.0);
        force->setPmeGridDimensions(vector<int>(3, 0));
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

// The neutralizing-plasma energy of a net charge depends on the splitting.  ESP must use its own PSWF background
// term, not the Gaussian one, or ESP and PME differ by a constant proportional to Q^2/V.
static void testEspNeutralizingPlasmaEnergy() {
    const double tol = 1e-6;
    const double neutral = evaluate(AmoebaMultipoleForce::Direct, AmoebaMultipoleForce::ESPKernel, 0.0, tol).energy-
                           evaluate(AmoebaMultipoleForce::Direct, AmoebaMultipoleForce::PMEKernel, 0.0, tol).energy;
    const double charged = evaluate(AmoebaMultipoleForce::Direct, AmoebaMultipoleForce::ESPKernel, 1.0, tol).energy-
                           evaluate(AmoebaMultipoleForce::Direct, AmoebaMultipoleForce::PMEKernel, 1.0, tol).energy;
    cout << "ESP-PME energy: neutral " << neutral << " charged " << charged << endl;
    ASSERT(fabs(charged-neutral) < 0.01);  // 0.608 kJ/mol with the Gaussian term, ~3e-4 with the ESP term
}

static bool isDoublePrecisionTest() {
    return platform.getPropertyDefaultValue("Precision") == "double";
}

static void testDoublePrecisionEspIsRejected() {
    bool threwException = false;
    try {
        evaluate(AmoebaMultipoleForce::Direct, AmoebaMultipoleForce::ESPKernel);
    }
    catch (const OpenMMException& e) {
        threwException = true;
        ASSERT(string(e.what()).find("not double precision") != string::npos);
    }
    ASSERT(threwException);
}

}

void runPlatformTests() {
    if (isDoublePrecisionTest())
        testDoublePrecisionEspIsRejected();
    else {
        testEspExecutesForPolarizationModes();
        testEspAndPmeAreReasonablyCloseForDirect();
        testEspNeutralizingPlasmaEnergy();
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
