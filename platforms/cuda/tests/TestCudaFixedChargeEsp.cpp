// Numerical regression for fixed-charge Coulomb and inverse-sixth C2 and C3 ESP.
#include "CudaTests.h"
#include "OpenMM.h"
#include "openmm/internal/AssertionUtilities.h"
#include "sfmt/SFMT.h"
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
    State directForces = test.getState(State::Forces, false, 1);
    State directEnergy = test.getState(State::Energy, false, 1);
    ASSERT_EQUAL_TOL(direct.getPotentialEnergy(), directEnergy.getPotentialEnergy(), 2e-5);
    State reciprocal = test.getState(State::Energy | State::Forces, false, 2);
    ASSERT_EQUAL_TOL(state.getPotentialEnergy(), direct.getPotentialEnergy()+reciprocal.getPotentialEnergy(), 2e-5);
    for (int i = 0; i < test.getSystem().getNumParticles(); ++i) {
        ASSERT_EQUAL_VEC(direct.getForces()[i], directForces.getForces()[i], 3e-5);
        ASSERT_EQUAL_VEC(state.getForces()[i], direct.getForces()[i]+reciprocal.getForces()[i], 3e-5);
    }
}

static double runCase(NonbondedForce::ReciprocalSpaceKernelType kernel, bool charge, bool lj, bool ljMesh, bool offsets, int order) {
    System system, baseline;
    auto& force = makeSystem(system, kernel, charge, lj, ljMesh, offsets);
    if (order == 5)
        force.setESPParameters(5, 23, 25, 27);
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
        ASSERT_EQUAL(order == 5 ? 24 : (c2 ? 15 : 16), nx);
        ASSERT_EQUAL(order == 5 ? 25 : (c2 ? 15 : 16), ny);
        ASSERT_EQUAL(order == 5 ? 27 : (c2 ? 16 : 18), nz);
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
    State originalCell = test.getState(State::Energy | State::Forces, false, 2);
    for (auto* c : {&test, &reference})
        c->setPeriodicBoxVectors(Vec3(2.45,0,0), Vec3(0.65,2.55,0), Vec3(-0.38,0.24,2.60));
    compare(test, reference);

    // Rejected barostat moves restore the old box while retaining the positions.
    test.setPeriodicBoxVectors(Vec3(2.6, 0, 0), Vec3(0, 2.7, 0), Vec3(0, 0, 2.8));
    State restored = test.getState(State::Energy | State::Forces, false, 2);
    ASSERT_EQUAL_TOL(originalCell.getPotentialEnergy(), restored.getPotentialEnergy(), 2e-5);
    for (int i = 0; i < system.getNumParticles(); ++i)
        ASSERT_EQUAL_VEC(originalCell.getForces()[i], restored.getForces()[i], 3e-5);
    test.setPeriodicBoxVectors(Vec3(2.45,0,0), Vec3(0.65,2.55,0), Vec3(-0.38,0.24,2.60));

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

// Exercise a partial warp, neutral subgroups and deposition across a periodic face.
static void testChargeSpreading(NonbondedForce::ReciprocalSpaceKernelType profile, int order) {
    System system;
    system.setDefaultPeriodicBoxVectors(Vec3(3, 0, 0), Vec3(0, 3, 0), Vec3(0, 0, 3));
    auto* nb = new NonbondedForce();
    system.addForce(nb);
    nb->setNonbondedMethod(NonbondedForce::PME);
    nb->setCutoffDistance(0.9);
    nb->setEwaldErrorTolerance(1e-5);
    nb->setReciprocalSpaceKernelType(profile);
    nb->setESPParameters(order);
    nb->setReciprocalSpaceForceGroup(1);
    vector<Vec3> positions;
    for (int i = 0; i < 37; ++i) {
        system.addParticle(12);
        nb->addParticle(i%3 == 0 ? 0 : (i%2 == 0 ? 0.4 : -0.3), 0.3, 0);
        positions.push_back(Vec3(0.08*(i%7), 0.25*(i%11), 2.98-0.14*(i%17)));
    }
    VerletIntegrator a(0.001), b(0.001);
    Context fast(system, a, platform, {{"DeterministicForces", "false"}});
    Context fixed(system, b, platform, {{"DeterministicForces", "true"}});
    for (int i = 0; i < 4; ++i) {
        fast.setPositions(positions);
        fixed.setPositions(positions);
        State left = fast.getState(State::Forces | State::Energy, false, 2);
        State right = fixed.getState(State::Forces | State::Energy, false, 2);
        ASSERT_EQUAL_TOL(right.getPotentialEnergy(), left.getPotentialEnergy(), 2e-5);
        for (int j = 0; j < (int) positions.size(); ++j) {
            ASSERT_EQUAL_VEC(right.getForces()[j], left.getForces()[j], 5e-5);
            positions[j] += Vec3(0.39*(j%3), -0.17, 0.26*(j%5));
        }
    }
}

/**
 * Use an odd number of grid points along every axis, so the lines of the grid cannot all be processed in pairs.  The direct
 * space kernels run at the same time as the ones for reciprocal space, and leave arbitrary data in shared memory.
 */
static void testOddGrid(NonbondedForce::ReciprocalSpaceKernelType profile, int order) {
    const int numCells = 12;
    const double boxSize = 3.0, spacing = boxSize/numCells;
    System system;
    system.setDefaultPeriodicBoxVectors(Vec3(boxSize, 0, 0), Vec3(0, boxSize, 0), Vec3(0, 0, boxSize));
    auto* nb = new NonbondedForce();
    system.addForce(nb);
    nb->setNonbondedMethod(NonbondedForce::LJPME);
    nb->setCutoffDistance(0.9);
    nb->setEwaldErrorTolerance(1e-5);
    nb->setReciprocalSpaceKernelType(profile);
    nb->setESPParameters(order, 25, 27, 25);
    vector<Vec3> positions;
    for (int i = 0; i < numCells; i++)
        for (int j = 0; j < numCells; j++)
            for (int k = 0; k < numCells; k++) {
                system.addParticle(12);
                nb->addParticle((i+j+k)%2 == 0 ? 0.4 : -0.4, 0.2, 0.3);
                positions.push_back(Vec3(i, j, k)*spacing+Vec3(0.031*((7*i+3*j+k)%5), 0.029*((i+5*j+2*k)%6), 0.027*((2*i+j+3*k)%7)));
            }
    VerletIntegrator a(0.001), b(0.001);
    Context fast(system, a, platform);
    Context reference(system, b, platform, {{"DeterministicForces", "true"}, {"DisablePmeStream", "true"}});
    for (int i = 0; i < 10; i++) {
        fast.setPositions(positions);
        reference.setPositions(positions);
        const int types = (i%2 == 0 ? State::Forces : State::Forces | State::Energy);
        State left = fast.getState(types), right = reference.getState(types);
        if (i%2 == 1)
            ASSERT_EQUAL_TOL(right.getPotentialEnergy(), left.getPotentialEnergy(), 2e-5);
        for (int j = 0; j < (int) positions.size(); j++) {
            ASSERT_EQUAL_VEC(right.getForces()[j], left.getForces()[j], 1e-3);
            positions[j] += Vec3(0.004*(j%3), -0.003*(j%2), 0.002*(j%5));
        }
    }
}

/**
 * Compare a system with the density of a liquid to native PME or LJPME.  It has enough atoms that a neighbor list is used, which
 * records the pairs that are close enough to interact.
 */
static void testLiquid(NonbondedForce::ReciprocalSpaceKernelType profile, int order, NonbondedForce::NonbondedMethod method) {
    const int gridSize = 16, numParticles = gridSize*gridSize*gridSize;
    const double spacing = 0.23, boxSize = gridSize*spacing;
    OpenMM_SFMT::SFMT sfmt;
    init_gen_rand(0, sfmt);
    vector<Vec3> positions;
    for (int i = 0; i < numParticles; i++)
        positions.push_back(Vec3(i/(gridSize*gridSize), (i/gridSize)%gridSize, i%gridSize)*spacing
                +Vec3(genrand_real2(sfmt), genrand_real2(sfmt), genrand_real2(sfmt))*0.08);
    State results[2];
    for (int i = 0; i < 2; i++) {
        System system;
        system.setDefaultPeriodicBoxVectors(Vec3(boxSize, 0, 0), Vec3(0.3, boxSize, 0), Vec3(-0.4, 0.5, boxSize));
        auto* nb = new NonbondedForce();
        system.addForce(nb);
        nb->setNonbondedMethod(method);
        nb->setCutoffDistance(0.9);
        nb->setEwaldErrorTolerance(1e-5);
        if (i == 0) {
            nb->setReciprocalSpaceKernelType(profile);
            nb->setESPParameters(order);
        }
        else {
            nb->setPMEParameters(4.3, 128, 128, 128);
            nb->setLJPMEParameters(4.3, 100, 100, 100);
        }
        for (int j = 0; j < numParticles; j++) {
            system.addParticle(12);
            nb->addParticle((j/(gridSize*gridSize)+j/gridSize+j)%2 == 0 ? 0.4 : -0.4, 0.2, 0.3);
        }
        for (int j = 0; j < numParticles; j += 2)
            nb->addException(j, j+1, 0, 1, 0);
        nb->setExceptionsUsePeriodicBoundaryConditions(true);
        VerletIntegrator integrator(0.001);
        Context context(system, integrator, platform);
        context.setPositions(positions);
        results[i] = context.getState(State::Forces | State::Energy);

        // Kernels that compute only forces, or only the energy, must agree with this.

        const vector<Vec3> forces = context.getState(State::Forces).getForces();
        for (int j = 0; j < numParticles; j++)
            ASSERT_EQUAL_VEC(results[i].getForces()[j], forces[j], 1e-3);
        ASSERT_EQUAL_TOL(results[i].getPotentialEnergy(), context.getState(State::Energy).getPotentialEnergy(), 1e-5);
    }
    double difference = 0, norm = 0;
    for (int i = 0; i < numParticles; i++) {
        const Vec3 delta = results[0].getForces()[i]-results[1].getForces()[i];
        difference += delta.dot(delta);
        norm += results[1].getForces()[i].dot(results[1].getForces()[i]);
    }
    const double energyError = (results[0].getPotentialEnergy()-results[1].getPotentialEnergy())/numParticles;
    cout << "Liquid: relative RMS force error " << sqrt(difference/norm) << ", energy error per atom " << energyError << " kJ/mol" << endl;
    ASSERT(sqrt(difference/norm) < 1e-4);
    ASSERT(fabs(energyError) < 1e-3);
}

/**
 * When forces are very large, the minimizer evaluates them on the CPU, where ESP is not available.  It has to use PME there.
 */
static void testMinimizeOverlappingAtoms(NonbondedForce::ReciprocalSpaceKernelType profile, NonbondedForce::NonbondedMethod method) {
    const int numCells = 6;
    const double spacing = 0.35, boxSize = numCells*spacing;
    System system;
    system.setDefaultPeriodicBoxVectors(Vec3(boxSize, 0, 0), Vec3(0, boxSize, 0), Vec3(0, 0, boxSize));
    auto* nb = new NonbondedForce();
    system.addForce(nb);
    nb->setNonbondedMethod(method);
    nb->setCutoffDistance(0.9);
    nb->setReciprocalSpaceKernelType(profile);
    vector<Vec3> positions;
    for (int i = 0; i < numCells; i++)
        for (int j = 0; j < numCells; j++)
            for (int k = 0; k < numCells; k++) {
                system.addParticle(12);
                nb->addParticle((i+j+k)%2 == 0 ? 0.3 : -0.3, 0.3, 0.5);
                positions.push_back(Vec3(i, j, k)*spacing);
            }
    positions[1] = positions[0]+Vec3(0.05, 0, 0);
    VerletIntegrator integrator(0.001);
    Context context(system, integrator, platform);
    context.setPositions(positions);

    // How much a few iterations change the energy depends on the platform that evaluates these forces.  Only check that they
    // are possible.

    LocalEnergyMinimizer::minimize(context, 10.0, 3);
    ASSERT(isfinite(context.getState(State::Energy).getPotentialEnergy()));
    ASSERT_EQUAL(profile, nb->getReciprocalSpaceKernelType());
}

int main(int argc, char** argv) {
    try {
        initializeTests(argc, argv);
        double direct[2][2];
        int i = 0;
        for (auto kernel : {NonbondedForce::ESPC2Kernel, NonbondedForce::ESPKernel}) {
            cout << (i == 0 ? "C2" : "C3") << " ESP" << endl;
            for (int order : {7, 5}) {
                cout << "Window order " << order << endl;
                double chargeEnergy = runCase(kernel, true, false, false, false, order);
                double dispersionEnergy = runCase(kernel, false, true, true, false, order);
                if (order == 7) {
                    direct[i][0] = chargeEnergy;
                    direct[i][1] = dispersionEnergy;
                }
                else {
                    ASSERT_EQUAL_TOL(direct[i][0], chargeEnergy, 1e-8);
                    ASSERT_EQUAL_TOL(direct[i][1], dispersionEnergy, 1e-8);
                }
                runCase(kernel, true, true, true, true, order);
                runCase(kernel, true, false, true, true, order);
                runCase(kernel, true, true, false, false, order);
                testChargeSpreading(kernel, order);
                testOddGrid(kernel, order);
                testLiquid(kernel, order, NonbondedForce::PME);
                testLiquid(kernel, order, NonbondedForce::LJPME);
            }
            testMinimizeOverlappingAtoms(kernel, NonbondedForce::PME);
            testMinimizeOverlappingAtoms(kernel, NonbondedForce::LJPME);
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
