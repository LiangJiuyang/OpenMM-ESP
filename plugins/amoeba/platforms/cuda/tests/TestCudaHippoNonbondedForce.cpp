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

#include "CudaAmoebaTests.h"
#include "TestHippoNonbondedForce.h"
#include <algorithm>
#include <cmath>


// Geometry and induced-field caches must refresh after positions change. Compare
// an existing Context against an independently created Context at every frame.
static void testHippoEspCacheRefresh() {
    const Vec3 boxX(2.4, 0, 0), boxY(0.17, 2.2, 0), boxZ(0.09, 0.13, 2.1);
    const vector<vector<double> > coefficientSets = {
        {1.0}, {0.042, 0.635, 0.414}, {0.0, -0.3, 0.0, 1.3}
    };
    const bool dbl = platform.getPropertyDefaultValue("Precision") == "double";
    const double limit = dbl ? 1e-10 : 5e-6;
    for (const vector<double>& coefficients : coefficientSets) {
        System system;
        HippoNonbondedForce* force = new HippoNonbondedForce();
        buildWaterSystem(system, 2, force);
        system.setDefaultPeriodicBoxVectors(boxX, boxY, boxZ);
        force->setNonbondedMethod(HippoNonbondedForce::PME);
        force->setReciprocalSpaceKernelType(HippoNonbondedForce::ESPKernel);
        force->setExtrapolationCoefficients(coefficients);
        force->setCutoffDistance(0.7);
        force->setSwitchingDistance(0.6);
        force->setEwaldErrorTolerance(5e-5);
        VerletIntegrator integrator(0.001);
        Context reused(system, integrator, platform);
        vector<Vec3> positions = getWaterDimerPositions();
        // Keep float coordinates in the primary cell: OpenMM's first reorder
        // wraps molecules, while subsequent setPositions calls can skip it.
        // Different wrapping paths introduce float roundoff unrelated to this
        // cache test. Float boundary rounding has its own regression below.
        for (Vec3& position : positions)
            position += Vec3(1, 1, 1);
        for (int frame = 0; frame < 3; frame++) {
            for (int i = 0; i < (int) positions.size(); i++)
                positions[i] += (i < 3 ? Vec3(0.027, 0.011, -0.018) : Vec3(-0.013, 0.019, 0.021));
            if (frame == 2 && dbl)
                for (int i = 0; i < 3; i++)
                    positions[i] += boxX*2-boxY*3;
            reused.setPositions(positions);
            State actual = reused.getState(State::Energy | State::Forces);
            vector<Vec3> actualDipoles;
            force->getInducedDipoles(reused, actualDipoles);
            VerletIntegrator freshIntegrator(0.001);
            Context fresh(system, freshIntegrator, platform);
            // Use the coordinates actually represented by the reused Context,
            // including its periodic-image/float conversion, as the reference.
            State represented = reused.getState(State::Positions);
            fresh.setPositions(represented.getPositions());
            State expected = fresh.getState(State::Energy | State::Forces);
            vector<Vec3> expectedDipoles;
            force->getInducedDipoles(fresh, expectedDipoles);
            const double e = abs(actual.getPotentialEnergy()-expected.getPotentialEnergy())/
                    max(abs(expected.getPotentialEnergy()), 1.0);
            double df2=0, f2=0, dd2=0, d2=0;
            for (int i = 0; i < (int) positions.size(); i++) {
                Vec3 df = actual.getForces()[i]-expected.getForces()[i];
                Vec3 dd = actualDipoles[i]-expectedDipoles[i];
                df2 += df.dot(df);
                f2 += expected.getForces()[i].dot(expected.getForces()[i]);
                dd2 += dd.dot(dd);
                d2 += expectedDipoles[i].dot(expectedDipoles[i]);
            }
            const double f = sqrt(df2/max(f2, 1e-30));
            const double d = sqrt(dd2/max(d2, 1e-30));
            cout << "HIPPO cache refresh, coefficients " << coefficients.size()
                 << " frame " << frame << ": energy " << e << " force " << f << " dipole " << d << endl;
            ASSERT(e < limit);
            ASSERT(f < limit);
            ASSERT(d < limit);
        }
    }
}

// The water tuple, a non-water exponent, and both table edges exercise pair-level dispatch.
static void testHippoDampingPolicy() {
    System system;
    HippoNonbondedForce* force = new HippoNonbondedForce();
    buildWaterSystem(system, 2, force);
    system.setDefaultPeriodicBoxVectors(Vec3(3, 0, 0), Vec3(0, 3, 0), Vec3(0, 0, 3));
    force->setNonbondedMethod(HippoNonbondedForce::PME);
    force->setCutoffDistance(0.9);
    force->setSwitchingDistance(0.8);
    force->setReciprocalSpaceKernelType(HippoNonbondedForce::ESPKernel);
    VerletIntegrator ia(0.001), ib(0.001), ic(0.001), id(0.001);
    Context accurate(system, ia, platform, {{"HippoDamping", "accurate"}});
    Context automatic(system, ib, platform, {{"HippoDamping", "auto"}});
    Context compatible(system, ic, platform, {{"HippoDamping", "sTaNdArD"}});
    Context standard(system, id, platform);
    ASSERT_EQUAL(string("Standard"), platform.getPropertyValue(standard, "HippoDamping"));
    ASSERT_EQUAL(string("Accurate"), platform.getPropertyValue(accurate, "HippoDamping"));
    ASSERT_EQUAL(string("Auto"), platform.getPropertyValue(automatic, "HippoDamping"));
    const vector<Vec3> original = getWaterDimerPositions();
    {
        ASSERT_EQUAL(string("Standard"), platform.getPropertyValue(compatible, "HippoDamping"));
        accurate.setPositions(original);
        compatible.setPositions(original);
        const State ref = accurate.getState(State::Energy | State::Forces);
        const State result = compatible.getState(State::Energy | State::Forces);
        ASSERT(std::isfinite(result.getPotentialEnergy()));
        for (const Vec3& v : result.getForces())
            ASSERT(std::isfinite(v.dot(v)));
        if (platform.getPropertyValue(compatible, "Precision") != "mixed")
            ASSERT_EQUAL_TOL(ref.getPotentialEnergy(), result.getPotentialEnergy(), 1e-5);
    }
    for (int types = 0; types < 2; types++) {
        if (types == 1) {
            double charge, core, alpha, eps, damping, c6, k, q, pauliAlpha, polarizability;
            int axis, z, x, y;
            vector<double> dipole, quadrupole;
            force->getParticleParameters(0, charge, dipole, quadrupole, core, alpha, eps, damping,
                    c6, k, q, pauliAlpha, polarizability, axis, z, x, y);
            force->setParticleParameters(0, charge, dipole, quadrupole, core, 37.0, eps, damping,
                    c6, k, q, 39.0, polarizability, axis, z, x, y);
            force->updateParametersInContext(accurate);
            force->updateParametersInContext(automatic);
            force->updateParametersInContext(compatible);
        }
        for (double distance : {0.077, 0.079, 0.32, 0.718, 0.720, 0.85}) {
            vector<Vec3> pos = original;
            Vec3 shift = original[0]+Vec3(distance, 0, 0)-original[3];
            for (int i = 0; i < 6; i++)
                pos[i] += Vec3(1, 1, 1)+(i < 3 ? Vec3() : shift);
            accurate.setPositions(pos);
            State a = accurate.getState(State::Energy | State::Forces);
            for (Context* fast : {&automatic, &compatible}) {
                fast->setPositions(pos);
                State b = fast->getState(State::Energy | State::Forces);
                double delta2 = 0.0, norm2 = 0.0;
                for (int i = 0; i < 6; i++) {
                    Vec3 delta = b.getForces()[i]-a.getForces()[i];
                    delta2 += delta.dot(delta);
                    norm2 += a.getForces()[i].dot(a.getForces()[i]);
                }
                ASSERT(sqrt(delta2/max(1.0, norm2)) < 1e-4);
                ASSERT(abs(a.getPotentialEnergy()-b.getPotentialEnergy()) < 1e-4*max(1.0, abs(a.getPotentialEnergy())));
            }
        }
    }
    VerletIntegrator invalidIntegrator(0.001);
    bool rejected = false;
    try {
        Context invalid(system, invalidIntegrator, platform, {{"HippoDamping", "unknown"}});
    }
    catch (const OpenMMException& e) {
        rejected = string(e.what()).find("HippoDamping") != string::npos;
    }
    ASSERT(rejected);
}

// With a long cutoff the first evaluation finds more tiles than the neighbor list can hold.  The list is then enlarged, and
// every kernel must use the new size.
static void testNeighborListGrowth() {
    const vector<Vec3> positions = buildTiledWaterDimerPositions(5, 8, 8, Vec3(0.3, 0.2, 0.2), Vec3(0.55, 0.33, 0.33));
    vector<Vec3> dipoles[2];
    for (int i = 0; i < 2; i++) {
        System system;
        HippoNonbondedForce* force = new HippoNonbondedForce();
        buildWaterSystem(system, positions.size()/3, force);
        system.setDefaultPeriodicBoxVectors(Vec3(2.75, 0, 0), Vec3(0, 2.64, 0), Vec3(0, 0, 2.64));
        force->setNonbondedMethod(HippoNonbondedForce::PME);
        force->setReciprocalSpaceKernelType(HippoNonbondedForce::ESPKernel);
        force->setCutoffDistance(i == 0 ? 0.7 : 1.25);
        force->setSwitchingDistance(force->getCutoffDistance()-0.1);
        force->setEwaldErrorTolerance(1e-5);
        VerletIntegrator integrator(0.001);
        Context context(system, integrator, platform);
        context.setPositions(positions);
        context.getState(State::Forces);
        force->getInducedDipoles(context, dipoles[i]);
    }
    double difference = 0.0, norm = 0.0;
    for (int i = 0; i < (int) positions.size(); i++) {
        const Vec3 delta = dipoles[1][i]-dipoles[0][i];
        difference += delta.dot(delta);
        norm += dipoles[0][i].dot(dipoles[0][i]);
    }
    cout << "HIPPO neighbor list growth: relative dipole difference " << sqrt(difference/norm) << endl;
    ASSERT(sqrt(difference/norm) < 1e-3);
}

// At loose tolerances, the window needs a finer mesh than the splitting function.  The automatic mesh must be accepted for every box.
static void testAutomaticMeshAtLooseTolerances() {
    const double cases[][2] = {{0.1, 5.0}, {1e-2, 4.0}, {1e-3, 3.5}, {1e-3, 6.084}, {5e-4, 6.5}, {5e-4, 10.0}};
    for (auto& options : cases) {
        const double tolerance = options[0], boxSize = options[1];
        vector<Vec3> forces[2];
        for (int i = 0; i < 2; i++) {
            System system;
            HippoNonbondedForce* force = new HippoNonbondedForce();
            buildWaterSystem(system, 2, force);
            system.setDefaultPeriodicBoxVectors(Vec3(boxSize, 0, 0), Vec3(0, boxSize, 0), Vec3(0, 0, boxSize));
            force->setNonbondedMethod(HippoNonbondedForce::PME);
            force->setReciprocalSpaceKernelType(i == 0 ? HippoNonbondedForce::PMEKernel : HippoNonbondedForce::ESPKernel);
            force->setCutoffDistance(0.7);
            force->setSwitchingDistance(0.6);
            force->setEwaldErrorTolerance(i == 0 ? 1e-5 : tolerance);
            VerletIntegrator integrator(0.001);
            Context context(system, integrator, platform);
            context.setPositions(getWaterDimerPositions());
            forces[i] = context.getState(State::Forces).getForces();
        }
        const double error = getRelativeDifference(forces[1], forces[0]);
        cout << "HIPPO ESP tolerance " << tolerance << ", box " << boxSize << ": relative force error " << error << endl;
        ASSERT(error < 2*tolerance+2e-3);
    }
}

// With DeterministicForces, repeating a calculation must give exactly the same forces.
static void testDeterministicForces(HippoNonbondedForce::ReciprocalSpaceKernelType kernel) {
    const vector<Vec3> positions = buildTiledWaterDimerPositions(4, 4, 4, Vec3(0.3, 0.2, 0.2), Vec3(0.55, 0.45, 0.45));
    vector<Vec3> reference;
    for (int i = 0; i < 4; i++) {
        System system;
        HippoNonbondedForce* force = new HippoNonbondedForce();
        buildWaterSystem(system, positions.size()/3, force);
        system.setDefaultPeriodicBoxVectors(Vec3(2.2, 0, 0), Vec3(0, 1.8, 0), Vec3(0, 0, 1.8));
        force->setNonbondedMethod(HippoNonbondedForce::PME);
        force->setReciprocalSpaceKernelType(kernel);
        force->setCutoffDistance(0.7);
        force->setSwitchingDistance(0.6);
        VerletIntegrator integrator(0.001);
        Context context(system, integrator, platform, {{"DeterministicForces", "true"}});
        context.setPositions(positions);
        const vector<Vec3> forces = context.getState(State::Forces).getForces();
        if (i == 0)
            reference = forces;
        for (int j = 0; j < (int) forces.size(); j++)
            ASSERT(forces[j] == reference[j]);
    }
}

void runPlatformTests() {
    testAutomaticMeshAtLooseTolerances();
    testDeterministicForces(HippoNonbondedForce::PMEKernel);
    testDeterministicForces(HippoNonbondedForce::ESPKernel);
    testHippoDampingPolicy();
    testHippoEspCacheRefresh();
    testNeighborListGrowth();
    runHippoEspTests();
}
