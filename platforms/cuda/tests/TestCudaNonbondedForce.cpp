/* -------------------------------------------------------------------------- *
 *                                   OpenMM                                   *
 * -------------------------------------------------------------------------- *
 * This is part of the OpenMM molecular simulation toolkit.                   *
 * See https://openmm.org/development.                                        *
 *                                                                            *
 * Portions copyright (c) 2008-2024 Stanford University and the Authors.      *
 * Authors: Peter Eastman                                                     *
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

#include "CudaTests.h"
#include "CudaContext.h"
#include "CudaNonbondedUtilities.h"
#include "TestNonbondedForce.h"
#include "openmm/CustomNonbondedForce.h"
#include "openmm/internal/ContextImpl.h"
#include <cuda.h>
#include <string>

void testDeterministicForces() {
    // Check that the CudaDeterministicForces property works correctly.
    
    const int numParticles = 1000;
    System system;
    system.setDefaultPeriodicBoxVectors(Vec3(6, 0, 0), Vec3(2.1, 6, 0), Vec3(-1.5, -0.5, 6));
    NonbondedForce *nonbonded = new NonbondedForce();
    nonbonded->setNonbondedMethod(NonbondedForce::PME);
    system.addForce(nonbonded);
    vector<Vec3> positions;
    OpenMM_SFMT::SFMT sfmt;
    init_gen_rand(0, sfmt);
    for (int i = 0; i < numParticles; i++) {
        system.addParticle(1.0);
        nonbonded->addParticle(i%2 == 0 ? 1 : -1, 1, 0);
        positions.push_back(Vec3(genrand_real2(sfmt)-0.5, genrand_real2(sfmt)-0.5, genrand_real2(sfmt)-0.5)*6);
    }
    VerletIntegrator integrator(0.001);
    map<string, string> properties;
    properties[CudaPlatform::CudaDeterministicForces()] = "true";
    Context context(system, integrator, platform, properties);
    context.setPositions(positions);
    State state1 = context.getState(State::Forces);
    State state2 = context.getState(State::Forces);
    
    // All forces should be *exactly* equal.
    
    for (int i = 0; i < numParticles; i++) {
        ASSERT_EQUAL(state1.getForces()[i][0], state2.getForces()[i][0]);
        ASSERT_EQUAL(state1.getForces()[i][1], state2.getForces()[i][1]);
        ASSERT_EQUAL(state1.getForces()[i][2], state2.getForces()[i][2]);
    }
}

/**
 * Check that a neighbor list can still be used after the particles have moved a little, and that changing the box leads to
 * a new one.  The force does not become small until close to the cutoff, so every missing interaction is noticed.
 * CustomNonbondedForce only uses a neighbor list for more than 2000 particles.
 *
 * The kernel uses a different algorithm if there is also a NonbondedForce, and it depends on whether the particles have
 * charges.  The NonbondedForce is omitted if charge and epsilon are both 0.  Blocks of particles are more compact if there
 * are no exclusions.
 */
void testReusingNeighborList(Vec3 a, Vec3 b, Vec3 c, int numParticles, double charge, double epsilon, bool hasExclusions=true) {
    const double cutoff = 0.9;
    System system;
    system.setDefaultPeriodicBoxVectors(a, b, c);
    CustomNonbondedForce* force = new CustomNonbondedForce("(cutoff-r)^2");
    force->addGlobalParameter("cutoff", cutoff);
    force->setNonbondedMethod(CustomNonbondedForce::CutoffPeriodic);
    force->setCutoffDistance(cutoff);
    system.addForce(force);
    NonbondedForce* nonbonded = NULL;
    if (charge != 0 || epsilon != 0) {
        nonbonded = new NonbondedForce();
        nonbonded->setNonbondedMethod(NonbondedForce::CutoffPeriodic);
        nonbonded->setCutoffDistance(cutoff);
        system.addForce(nonbonded);
    }
    vector<Vec3> positions;
    OpenMM_SFMT::SFMT sfmt;
    init_gen_rand(0, sfmt);
    for (int i = 0; i < numParticles; i++) {
        system.addParticle(1.0);
        force->addParticle();
        if (nonbonded != NULL)
            nonbonded->addParticle(i%2 == 0 ? charge : -charge, 0.01, epsilon);
        positions.push_back(a*genrand_real2(sfmt)+b*genrand_real2(sfmt)+c*genrand_real2(sfmt));
    }
    for (int i = 0; hasExclusions && i+1 < numParticles; i += 5) {
        force->addExclusion(i, i+1);
        if (nonbonded != NULL)
            nonbonded->addException(i, i+1, 0, 1, 0);
    }
    VerletIntegrator integrator1(0.001), integrator2(0.001);
    Context reused(system, integrator1, platform);
    Context fresh(system, integrator2, platform);
    const vector<Vec3> initialPositions = positions;
    for (int i = 0; i < 8; i++) {
        reused.setPeriodicBoxVectors(a, b, c);
        reused.setPositions(initialPositions);
        reused.getState(State::Forces);
        if (i%2 == 0) {
            // The list is only valid as long as no particle has moved by more than 0.036 nm.

            for (int j = 0; j < numParticles; j++) {
                Vec3 delta(genrand_real2(sfmt)-0.5, genrand_real2(sfmt)-0.5, genrand_real2(sfmt)-0.5);
                positions[j] = initialPositions[j]+delta*(0.035/sqrt(delta.dot(delta)));
            }
            fresh.setPeriodicBoxVectors(a, b, c);
        }
        else {
            const double scale = 1-0.01*i*min(1.0, 12*(min(b[1], c[2])/(2*cutoff)-1));
            positions = initialPositions;
            fresh.setPeriodicBoxVectors(a*scale, b*scale, c*scale);
            reused.setPeriodicBoxVectors(a*scale, b*scale, c*scale);
        }
        reused.setPositions(positions);
        fresh.reinitialize(true);
        fresh.setPositions(positions);
        State state1 = reused.getState(State::Forces | State::Energy);
        State state2 = fresh.getState(State::Forces | State::Energy);
        ASSERT_EQUAL_TOL(state2.getPotentialEnergy(), state1.getPotentialEnergy(), 1e-5);
        for (int j = 0; j < numParticles; j++)
            ASSERT_EQUAL_VEC(state2.getForces()[j], state1.getForces()[j], charge == 0 ? 1e-4 : 1e-3);
    }
}

/**
 * The kernel can round the forces between charged particles.  Check that this does not affect a force that is evaluated
 * separately and is very small.
 */
void testSmallForces() {
    const int numParticles = 4000;
    const double boxSize = 4.5, cutoff = 1.0;
    System system;
    system.setDefaultPeriodicBoxVectors(Vec3(boxSize, 0, 0), Vec3(0, boxSize, 0), Vec3(0, 0, boxSize));
    NonbondedForce* nonbonded = new NonbondedForce();
    nonbonded->setNonbondedMethod(NonbondedForce::CutoffPeriodic);
    nonbonded->setCutoffDistance(cutoff);
    system.addForce(nonbonded);
    CustomNonbondedForce* custom = new CustomNonbondedForce("scale*(cutoff-r)^2");
    custom->addGlobalParameter("scale", 1.0);
    custom->addGlobalParameter("cutoff", cutoff);
    custom->setNonbondedMethod(CustomNonbondedForce::CutoffPeriodic);
    custom->setCutoffDistance(cutoff);
    custom->setForceGroup(1);
    system.addForce(custom);
    vector<Vec3> positions;
    OpenMM_SFMT::SFMT sfmt;
    init_gen_rand(0, sfmt);
    for (int i = 0; i < numParticles; i++) {
        system.addParticle(1.0);
        nonbonded->addParticle(i%2 == 0 ? 1 : -1, 1, 0);
        custom->addParticle();
        positions.push_back(Vec3(genrand_real2(sfmt), genrand_real2(sfmt), genrand_real2(sfmt))*boxSize);
    }
    VerletIntegrator integrator(0.001);
    Context context(system, integrator, platform);
    context.setPositions(positions);
    const double scale = 1e-5;
    vector<Vec3> forces1 = context.getState(State::Forces, false, 1<<1).getForces();
    context.setParameter("scale", scale);
    vector<Vec3> forces2 = context.getState(State::Forces, false, 1<<1).getForces();
    for (int i = 0; i < numParticles; i++)
        ASSERT_EQUAL_VEC(forces1[i], forces2[i]/scale, 1e-3);
}

/**
 * Check that no interactions are missing when neighboring particles belong to blocks that also contain very distant ones.
 */
void testLargeBlocks() {
    const int gridSize = 12, numParticles = 2*gridSize*gridSize*gridSize;
    System system;
    NonbondedForce* nonbonded = new NonbondedForce();
    nonbonded->setNonbondedMethod(NonbondedForce::CutoffNonPeriodic);
    nonbonded->setCutoffDistance(0.8);
    system.addForce(nonbonded);
    vector<Vec3> positions;
    OpenMM_SFMT::SFMT sfmt;
    init_gen_rand(0, sfmt);
    for (int i = 0; i < numParticles; i++) {
        // The particles cannot be reordered, because they are all different.

        system.addParticle(1.0+0.001*i);
        nonbonded->addParticle(i%4 < 2 ? 0.5 : -0.5, 0.2, 0.5);

        // Avoid round-off error by using numbers that can be represented exactly even after adding a large offset.

        const int site = i/2;
        Vec3 pos = Vec3(site/(gridSize*gridSize), (site/gridSize)%gridSize, site%gridSize)*0.22;
        for (int j = 0; j < 3; j++)
            pos[j] = floor(1024*(pos[j]+0.04*genrand_real2(sfmt)))/1024;
        positions.push_back(pos);
    }
    VerletIntegrator integrator(0.001);
    Context context(system, integrator, platform);
    vector<Vec3> expected;
    for (double distance : {8.0, 64.0, 8192.0}) {
        vector<Vec3> shifted = positions;
        for (int i = 1; i < numParticles; i += 2)
            shifted[i][0] += distance;
        context.setPositions(shifted);
        vector<Vec3> forces = context.getState(State::Forces).getForces();
        if (expected.size() == 0)
            expected = forces;
        for (int i = 0; i < numParticles; i++)
            ASSERT_EQUAL_VEC(expected[i], forces[i], 1e-4);
    }
}

/**
 * When a simulation uses several devices, load balancing can leave no part of the neighbor list for one of them.  Check that
 * the forces and energy are still correct.
 */
void testEmptyNeighborList() {
    const int numParticles = 4000;
    const int numCells = 13;
    const double spacing = 0.31;
    System system;
    system.setDefaultPeriodicBoxVectors(Vec3(numCells*spacing, 0, 0), Vec3(0, numCells*spacing, 0), Vec3(0, 0, numCells*spacing));
    NonbondedForce* nonbonded = new NonbondedForce();
    nonbonded->setNonbondedMethod(NonbondedForce::PME);
    nonbonded->setCutoffDistance(0.9);
    system.addForce(nonbonded);
    vector<Vec3> positions;
    OpenMM_SFMT::SFMT sfmt;
    init_gen_rand(0, sfmt);
    for (int i = 0; i < numParticles; i += 2) {
        // Add a molecule of two particles close to a point of a lattice.

        const int cell = i/2;
        for (int j = 0; j < 2; j++) {
            system.addParticle(1.0);
            nonbonded->addParticle(j == 0 ? 0.5 : -0.5, 0.1, 0.5);
        }
        nonbonded->addException(i, i+1, 0, 1, 0);
        positions.push_back(Vec3(cell%numCells+0.2*genrand_real2(sfmt), (cell/numCells)%numCells+0.2*genrand_real2(sfmt),
                cell/(numCells*numCells)+0.2*genrand_real2(sfmt))*spacing);
        positions.push_back(positions[i]+Vec3(0.1, 0, 0));
    }
    VerletIntegrator integrator1(0.001), integrator2(0.001);
    Context context1(system, integrator1, platform);
    context1.setPositions(positions);
    State state1 = context1.getState(State::Forces | State::Energy);
    string deviceIndex = platform.getPropertyValue(context1, "DeviceIndex");
    map<string, string> properties;
    properties["DeviceIndex"] = deviceIndex+","+deviceIndex;
    Context context2(system, integrator2, platform, properties);
    context2.setPositions(positions);
    context2.getState(State::Forces);
    ContextImpl* impl = *reinterpret_cast<ContextImpl**>(&context2);
    CudaPlatform::PlatformData& data = *reinterpret_cast<CudaPlatform::PlatformData*>(impl->getPlatformData());
    for (int i = 0; i < 2; i++) {
        data.contexts[i]->getNonbondedUtilities().setAtomBlockRange(i, i);
        data.contexts[1-i]->getNonbondedUtilities().setAtomBlockRange(0, 1);

        // The work is only distributed again after computing forces.

        for (int j = 0; j < 3; j++) {
            State state2 = context2.getState(State::Energy);
            ASSERT_EQUAL_TOL(state1.getPotentialEnergy(), state2.getPotentialEnergy(), 1e-4);
        }
        State state2 = context2.getState(State::Forces);
        for (int j = 0; j < numParticles; j++)
            ASSERT_EQUAL_VEC(state1.getForces()[j], state2.getForces()[j], 1e-3);
    }
}

bool canRunHugeTest() {
    // Create a minimal context just to see which device is being used.

    System system;
    system.addParticle(1.0);
    VerletIntegrator integrator(1.0);
    Context context(system, integrator, platform);
    int deviceIndex = stoi(platform.getPropertyValue(context, CudaPlatform::CudaDeviceIndex()));

    // Find out how much memory the device has.

    CUdevice device;
    cuDeviceGet(&device, deviceIndex);
    size_t memory;
    cuDeviceTotalMem(&memory, device);

    // Only run the huge test if the device has at least 4 GB of memory.

    return (memory >= 4L*(1<<30));
}

void runPlatformTests() {
    testParallelComputation(NonbondedForce::NoCutoff);
    testParallelComputation(NonbondedForce::Ewald);
    testParallelComputation(NonbondedForce::PME);
    testParallelComputation(NonbondedForce::LJPME);
    testReordering();
    testDeterministicForces();
    testReusingNeighborList(Vec3(3.1, 0, 0), Vec3(0, 3.0, 0), Vec3(0, 0, 3.2), 2976, 0, 0);
    testReusingNeighborList(Vec3(2.385, 0, 0), Vec3(0, 2.385, 0), Vec3(0, 0, 2.385), 5100, 0, 0, false);
    testReusingNeighborList(Vec3(3.1, 0, 0), Vec3(0, 3.0, 0), Vec3(0, 0, 3.2), 2976, 0.15, 0);
    testReusingNeighborList(Vec3(3.1, 0, 0), Vec3(0.8, 3.0, 0), Vec3(-0.7, 0.6, 3.2), 3000, 0, 0.02);
    testReusingNeighborList(Vec3(2.1, 0, 0), Vec3(0.9, 1.84, 0), Vec3(-0.8, 0.7, 1.86), 2100, 0.15, 0);
    testSmallForces();
    testLargeBlocks();
    testEmptyNeighborList();
    if (canRunHugeTest())
        testHugeSystem();
}
