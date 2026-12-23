// Numerical regression for fixed-charge Coulomb and inverse-sixth C2 and C3 ESP.
#include "CudaTests.h"
#include "OpenMM.h"
#include "openmm/internal/AssertionUtilities.h"
#include <cmath>
#include <iostream>

using namespace OpenMM;
using namespace std;

static NonbondedForce& makeSystem(System& system, NonbondedForce::ReciprocalSpaceKernelType kernel, bool charge, bool lj, bool ljMesh, bool offsets) {
    auto* force = new NonbondedForce();
    system.addForce(force);
    system.setDefaultPeriodicBoxVectors(Vec3(2.6, 0, 0), Vec3(0.1, 2.7, 0), Vec3(0, 0, 2.8));
    force->setNonbondedMethod(ljMesh ? NonbondedForce::LJPME : NonbondedForce::PME);
    force->setCutoffDistance(0.85);
    force->setEwaldErrorTolerance(kernel == NonbondedForce::PMEKernel ? 1e-7 : 1e-5);
    force->setReciprocalSpaceKernelType(kernel);
    force->setReciprocalSpaceForceGroup(1);
    force->setExceptionsUsePeriodicBoundaryConditions(true);
    for (int i = 0; i < 9; i++) {
        system.addParticle(12+i);
        force->addParticle(charge ? (i%2 ? -0.18 : 0.23) : 0, 0.30+0.015*i, lj ? 0.4+0.08*i : 0);
    }
    force->addException(0, 1, 0, 1, 0);
    force->addException(2, 3, charge ? -0.011 : 0, 0.38, lj ? 0.35 : 0);
    force->addException(1, 7, 0, 1, 0); // Beyond rc.
    if (offsets) {
        force->addGlobalParameter("lambda", 0.2);
        force->addParticleParameterOffset("lambda", 2, charge ? 0.08 : 0, 0.04, lj ? 0.25 : 0);
        force->addExceptionParameterOffset("lambda", 1, charge ? 0.012 : 0, 0.02, lj ? 0.1 : 0);
    }
    return *force;
}

static void compare(Context& test, Context& reference) {
    State state = test.getState(State::Forces | State::Energy);
    State truth = reference.getState(State::Forces | State::Energy);
    double delta2 = 0, norm2 = 0;
    for (int i = 0; i < test.getSystem().getNumParticles(); ++i) {
        Vec3 delta = state.getForces()[i]-truth.getForces()[i];
        delta2 += delta.dot(delta);
        norm2 += truth.getForces()[i].dot(truth.getForces()[i]);
    }
    double relativeForce = sqrt(delta2/norm2);
    double deltaEnergy = state.getPotentialEnergy()-truth.getPotentialEnergy();
    cout << "relative RMS force " << relativeForce << ", energy delta " << deltaEnergy << " kJ/mol" << endl;
    ASSERT(relativeForce < 1e-3);
    ASSERT(abs(deltaEnergy) < 0.003);
    State direct = test.getState(State::Energy | State::Forces, false, 1);
    State reciprocal = test.getState(State::Energy | State::Forces, false, 2);
    ASSERT_EQUAL_TOL(state.getPotentialEnergy(), direct.getPotentialEnergy()+reciprocal.getPotentialEnergy(), 2e-5);
    for (int i = 0; i < test.getSystem().getNumParticles(); ++i)
        ASSERT_EQUAL_VEC(state.getForces()[i], direct.getForces()[i]+reciprocal.getForces()[i], 3e-5);
}

static double runCase(NonbondedForce::ReciprocalSpaceKernelType kernel, bool charge, bool lj, bool ljMesh, bool offsets) {
    System system, baseline;
    auto& force = makeSystem(system, kernel, charge, lj, ljMesh, offsets);
    auto& referenceForce = makeSystem(baseline, NonbondedForce::PMEKernel, charge, lj, ljMesh, offsets);
    VerletIntegrator integrator(0.001), referenceIntegrator(0.001);
    Context test(system, integrator, platform);
    Context reference(baseline, referenceIntegrator, Platform::getPlatformByName("Reference"));
    vector<Vec3> positions = {{0.14,0.21,0.19}, {0.44,0.31,0.29}, {0.31,0.69,0.32},
        {0.67,0.76,0.20}, {1.30,0.29,0.14}, {0.77,0.35,0.53}, {1.19,0.71,0.56},
        {2.08,1.68,1.51}, {2.42,0.37,0.35}};
    // A triclinic default also lets CUDA evaluate an orthorhombic instantaneous cell.
    for (auto* c : {&test, &reference}) {
        c->setPeriodicBoxVectors(Vec3(2.6, 0, 0), Vec3(0, 2.7, 0), Vec3(0, 0, 2.8));
        c->setPositions(positions);
    }
    double alpha;
    int nx, ny, nz;
    // These are the legal FFT dimensions for the default box above at rc=0.85 nm.
    const bool c2 = kernel == NonbondedForce::ESPC2Kernel;
    auto checkMesh = [&]() {
        ASSERT_EQUAL(0.0, alpha);
        ASSERT_EQUAL(c2 ? 15 : 16, nx);
        ASSERT_EQUAL(c2 ? 15 : 16, ny);
        ASSERT_EQUAL(c2 ? 16 : 18, nz);
    };
    if (charge) {
        force.getPMEParametersInContext(test, alpha, nx, ny, nz);
        checkMesh();
    }
    if (ljMesh && lj) {
        force.getLJPMEParametersInContext(test, alpha, nx, ny, nz);
        checkMesh();
    }
    cout << "Coulomb=" << charge << " LJ=" << lj << " LJ mesh=" << ljMesh << " offsets=" << offsets << endl;
    double initialDirectEnergy = test.getState(State::Energy, false, 1).getPotentialEnergy();
    compare(test, reference);
    if (offsets) {
        test.setParameter("lambda", 0.85);
        reference.setParameter("lambda", 0.85);
    }
    for (auto* f : {&force, &referenceForce})
        f->setParticleParameters(4, charge ? -0.28 : 0, 0.39, lj ? 0.51 : 0);
    force.updateParametersInContext(test);
    referenceForce.updateParametersInContext(reference);
    for (auto* c : {&test, &reference})
        c->setPeriodicBoxVectors(Vec3(2.45,0,0), Vec3(0.65,2.55,0), Vec3(-0.38,0.24,2.60));
    compare(test, reference);

    // Finite difference of the full energy includes assignment derivatives and exceptions.
    double fx = test.getState(State::Forces).getForces()[2][0];
    const double h = 0.0005;
    positions[2][0] += h;
    test.setPositions(positions);
    double plus = test.getState(State::Energy).getPotentialEnergy();
    positions[2][0] -= 2*h;
    test.setPositions(positions);
    double minus = test.getState(State::Energy).getPotentialEnergy();
    ASSERT(abs(fx+(plus-minus)/(2*h)) < 0.025*(1+abs(fx)));
    return initialDirectEnergy;
}

int main(int argc, char** argv) {
    try {
        initializeTests(argc, argv);
        double direct[2][2];
        int i = 0;
        for (auto kernel : {NonbondedForce::ESPC2Kernel, NonbondedForce::ESPKernel}) {
            cout << (i == 0 ? "C2" : "C3") << " ESP" << endl;
            direct[i][0] = runCase(kernel, true, false, false, false);
            direct[i][1] = runCase(kernel, false, true, true, false);
            runCase(kernel, true, true, true, true);
            runCase(kernel, true, true, false, false);
            ++i;
        }
        // The two splittings recover the same total but partition it differently.
        for (int channel = 0; channel < 2; ++channel)
            ASSERT(abs(direct[0][channel]-direct[1][channel]) > 1e-5);
    }
    catch (const exception& e) {
        cerr << e.what() << endl;
        return 1;
    }
    return 0;
}
