/* -------------------------------------------------------------------------- *
 *                                   OpenMM                                   *
 * -------------------------------------------------------------------------- *
 * This is part of the OpenMM molecular simulation toolkit.                   *
 * See https://openmm.org/development.                                        *
 *                                                                            *
 * Portions copyright (c) 2021 Stanford University and the Authors.           *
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

#include "ReferenceAmoebaTests.h"
#include "TestAmoebaMultipoleForce.h"
#include "openmm/VerletIntegrator.h"

void runPlatformTests() {
    // The ESP kernels are not implemented on the Reference (and CPU) platform: they must be rejected, never silently
    // replaced by PME.
    System system;
    AmoebaMultipoleForce* force = new AmoebaMultipoleForce();
    for (int i = 0; i < 2; i++) {
        system.addParticle(1.0);
        force->addMultipole(i == 0 ? 0.2 : -0.2, vector<double>(3, 0.0), vector<double>(9, 0.0), AmoebaMultipoleForce::NoAxisType, -1, -1, -1, 0.0, 0.0, 0.0);
    }
    system.setDefaultPeriodicBoxVectors(Vec3(2, 0, 0), Vec3(0, 2, 0), Vec3(0, 0, 2));
    force->setNonbondedMethod(AmoebaMultipoleForce::PME);
    force->setPolarizationType(AmoebaMultipoleForce::Direct);
    force->setCutoffDistance(0.7);
    system.addForce(force);
    for (AmoebaMultipoleForce::ReciprocalSpaceKernelType kernel : {AmoebaMultipoleForce::ESPKernel, AmoebaMultipoleForce::ESPC5Kernel}) {
        force->setReciprocalSpaceKernelType(kernel);
        VerletIntegrator integrator(0.001);
        bool threw = false;
        try {
            Context context(system, integrator, platform);
        }
        catch (const OpenMMException& e) {
            threw = true;
            ASSERT(string(e.what()).find("not supported on the Reference platform") != string::npos);
        }
        ASSERT(threw);
    }
}
