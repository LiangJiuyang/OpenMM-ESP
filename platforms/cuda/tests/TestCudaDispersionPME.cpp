/* -------------------------------------------------------------------------- *
 *                                   OpenMM                                   *
 * -------------------------------------------------------------------------- *
 * This is part of the OpenMM molecular simulation toolkit.                   *
 * See https://openmm.org/development.                                        *
 *                                                                            *
 * Portions copyright (c) 2017 Stanford University and the Authors.           *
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
#include "TestDispersionPME.h"

void runPlatformTests() {
    // Native LJPME always computes dispersion on the GPU.  Both getters must
    // describe the active meshes, including when CPU PME was requested.
    System system;
    const Vec3 initialA(3, 0, 0), initialB(0.1, 3, 0), initialC(0, 0.05, 3);
    system.setDefaultPeriodicBoxVectors(initialA, initialB, initialC);
    NonbondedForce* force = new NonbondedForce();
    system.addForce(force);
    for (double charge : {-1.0, 1.0}) {
        system.addParticle(1.0);
        force->addParticle(charge, 0.3, 0.5);
    }
    force->setNonbondedMethod(NonbondedForce::LJPME);
    force->setPMEParameters(3.5, 24, 30, 32);
    force->setLJPMEParameters(4.0, 16, 18, 20);
    force->setReciprocalSpaceForceGroup(1);
    const vector<Vec3> positions = {Vec3(0, 0, 0), Vec3(0.45, 0.3, 0.2)};
    for (const char* useCpu : {"false", "true"}) {
        VerletIntegrator integrator(0.001);
        Context context(system, integrator, platform, {{"UseCpuPme", useCpu}});
        double alpha;
        int nx, ny, nz;
        force->getPMEParametersInContext(context, alpha, nx, ny, nz);
        ASSERT_EQUAL(3.5, alpha);
        ASSERT(nx == 24 && ny == 30 && nz == 32);
        force->getLJPMEParametersInContext(context, alpha, nx, ny, nz);
        ASSERT_EQUAL(4.0, alpha);
        ASSERT(nx == 16 && ny == 18 && nz == 20);

        // Compare cached reciprocal arguments to a fresh Context after a cell
        // change, then restore the original box as on a rejected barostat move.
        context.setPositions(positions);
        const int groups = 1 << 1;
        const int types = State::Energy | State::Forces;
        State initial = context.getState(types, false, groups);
        Vec3 a(2.9, 0, 0), b(0.3, 3.1, 0), c(-0.2, 0.15, 2.8);
        context.setPeriodicBoxVectors(a, b, c);
        State moved = context.getState(types, false, groups);
        VerletIntegrator otherIntegrator(0.001);
        Context fresh(system, otherIntegrator, platform, {{"UseCpuPme", useCpu}});
        fresh.setPeriodicBoxVectors(a, b, c);
        fresh.setPositions(positions);
        State expected = fresh.getState(types, false, groups);
        ASSERT(fabs(expected.getPotentialEnergy()-initial.getPotentialEnergy()) > 1e-4);
        context.setPeriodicBoxVectors(initialA, initialB, initialC);
        State restored = context.getState(types, false, groups);
        ASSERT_EQUAL_TOL(expected.getPotentialEnergy(), moved.getPotentialEnergy(), 1e-5);
        ASSERT_EQUAL_TOL(initial.getPotentialEnergy(), restored.getPotentialEnergy(), 1e-5);
        for (int i = 0; i < system.getNumParticles(); i++) {
            ASSERT_EQUAL_VEC(expected.getForces()[i], moved.getForces()[i], 1e-5);
            ASSERT_EQUAL_VEC(initial.getForces()[i], restored.getForces()[i], 1e-5);
        }
    }
}
