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
#include <cstdlib>


// Geometry and induced-field caches must refresh after positions change. Compare
// an existing Context against an independently created Context at every frame.
static void testHippoEspCacheRefresh(HippoNonbondedForce::ReciprocalSpaceKernelType kernelType) {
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
        force->setReciprocalSpaceKernelType(kernelType);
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
            cout << "HIPPO cache refresh, kernel " << kernelType << " coefficients " << coefficients.size()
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

struct C5Options {
    HippoNonbondedForce::ReciprocalSpaceKernelType kernelType = HippoNonbondedForce::ESPC5Kernel;
    double cutoff = 0.7, tolerance = 1e-5;
    vector<int> mesh = {0, 0, 0}, dispersionMesh = {0, 0, 0};
    int order = 0;
};

static HippoNonbondedForce* buildC5System(System& system, int numWaters, const Vec3* box, const C5Options& options) {
    HippoNonbondedForce* force = new HippoNonbondedForce();
    buildWaterSystem(system, numWaters, force);
    system.setDefaultPeriodicBoxVectors(box[0], box[1], box[2]);
    force->setNonbondedMethod(HippoNonbondedForce::PME);
    force->setReciprocalSpaceKernelType(options.kernelType);
    force->setCutoffDistance(options.cutoff);
    force->setSwitchingDistance(options.cutoff-0.1);
    force->setEwaldErrorTolerance(options.tolerance);
    force->setESPParameters(options.order, options.mesh[0], options.mesh[1], options.mesh[2]);
    force->setDispersionESPParameters(options.dispersionMesh[0], options.dispersionMesh[1], options.dispersionMesh[2]);
    return force;
}

/**
 * Compare the forces and induced dipoles of the C5 kernel to the ones of PME, for a rectangular and a triclinic box, for two cutoffs
 * and for automatic and explicit meshes.  The limits are about twice the largest errors, which are the same in all precisions.
 */
static void testC5Accuracy() {
    const vector<Vec3> positions = buildTiledWaterDimerPositions(4, 4, 4, Vec3(0.3, 0.2, 0.2), Vec3(0.55, 0.45, 0.45));
    const Vec3 rectangular[3] = {Vec3(2.2, 0, 0), Vec3(0, 1.9, 0), Vec3(0, 0, 1.85)};
    const Vec3 triclinic[3] = {Vec3(2.25, 0, 0), Vec3(0.35, 1.9, 0), Vec3(-0.3, 0.4, 1.9)};
    auto evaluate = [&](const Vec3* box, const C5Options& options, vector<Vec3>& dipoles, vector<int>& mesh) {
        System system;
        HippoNonbondedForce* force = buildC5System(system, positions.size()/3, box, options);
        VerletIntegrator integrator(0.001);
        Context context(system, integrator, platform);
        context.setPositions(positions);
        const vector<Vec3> forces = context.getState(State::Forces).getForces();
        force->getInducedDipoles(context, dipoles);
        double alpha;
        force->getPMEParametersInContext(context, alpha, mesh[0], mesh[1], mesh[2]);
        force->getDPMEParametersInContext(context, alpha, mesh[3], mesh[4], mesh[5]);
        return forces;
    };
    for (const Vec3* box : {rectangular, triclinic})
        for (double cutoff : {0.6, 0.9}) {
            const double forceLimit = (cutoff == 0.6 ? 6e-4 : 6e-5), dipoleLimit = (cutoff == 0.6 ? 1.2e-4 : 2.5e-5);
            vector<Vec3> referenceDipoles, dipoles;
            vector<int> mesh(6);
            C5Options reference;
            reference.kernelType = HippoNonbondedForce::PMEKernel;
            reference.cutoff = cutoff;
            reference.tolerance = 1e-6;
            const vector<Vec3> referenceForces = evaluate(box, reference, referenceDipoles, mesh);
            for (int refined = 0; refined < (box == triclinic ? 2 : 1); refined++) {
                C5Options options;
                options.cutoff = cutoff;
                if (refined == 1) {
                    options.mesh = {50, 48, 54};
                    options.dispersionMesh = {40, 36, 42};
                }
                const vector<Vec3> forces = evaluate(box, options, dipoles, mesh);
                const double forceError = getRelativeDifference(forces, referenceForces);
                const double dipoleError = getRelativeDifference(dipoles, referenceDipoles);
                cout << "HIPPO C5, " << (box == rectangular ? "rectangular" : "triclinic") << " box, cutoff " << cutoff << ", mesh "
                     << mesh[0] << " " << mesh[1] << " " << mesh[2] << ", dispersion mesh " << mesh[3] << " " << mesh[4] << " " << mesh[5]
                     << ": relative error of the forces " << forceError << ", of the dipoles " << dipoleError << endl;
                ASSERT(forceError < forceLimit);
                ASSERT(dipoleError < dipoleLimit);
                for (int i = 0; i < 6; i++) {
                    if (refined == 1)
                        ASSERT_EQUAL(i < 3 ? options.mesh[i] : options.dispersionMesh[i-3], mesh[i]);
                    const double length = sqrt(box[i%3].dot(box[i%3]));
                    ASSERT(mesh[i] >= (i < 3 ? 10.2 : 4.8)*length/cutoff-1e-9);
                }
            }
        }
}

/**
 * The force must be the derivative of the energy, also after the box has changed.
 */
static void testC5Consistency() {
    const string precision = platform.getPropertyDefaultValue("Precision");
    const vector<Vec3> positions = buildTiledWaterDimerPositions(3, 4, 4, Vec3(0.3, 0.2, 0.2), Vec3(0.6, 0.45, 0.45));
    const Vec3 box[3] = {Vec3(1.9, 0, 0), Vec3(0.2, 1.9, 0), Vec3(0.1, -0.3, 1.9)};
    const Vec3 newBox[3] = {Vec3(1.95, 0, 0), Vec3(0.25, 1.93, 0), Vec3(0.05, -0.25, 1.91)};
    C5Options options;
    options.mesh = {30, 30, 30};
    options.dispersionMesh = {16, 16, 16};
    System system;
    buildC5System(system, positions.size()/3, box, options);
    VerletIntegrator integrator(0.001);
    Context context(system, integrator, platform);
    context.setPositions(positions);
    const vector<Vec3> oldForces = context.getState(State::Forces).getForces();
    context.setPeriodicBoxVectors(newBox[0], newBox[1], newBox[2]);
    context.setPositions(positions);
    const vector<Vec3> forces = context.getState(State::Forces).getForces();
    ASSERT(getRelativeDifference(forces, oldForces) > 1e-3);

    // A new Context with this box must give the same forces.

    system.setDefaultPeriodicBoxVectors(newBox[0], newBox[1], newBox[2]);
    VerletIntegrator freshIntegrator(0.001);
    Context fresh(system, freshIntegrator, platform);
    fresh.setPositions(positions);
    ASSERT(getRelativeDifference(forces, fresh.getState(State::Forces).getForces()) < (precision == "double" ? 1e-9 : 1e-4));

    // Move all atoms along the force.

    double norm = 0.0;
    for (const Vec3& f : forces)
        norm += f.dot(f);
    norm = sqrt(norm);
    const double step = (precision == "double" ? 1e-4 : 2e-3);
    double energy[2];
    for (int i = 0; i < 2; i++) {
        vector<Vec3> moved(positions);
        for (int j = 0; j < (int) moved.size(); j++)
            moved[j] += forces[j]*((i-0.5)*step/norm);
        context.setPositions(moved);
        energy[i] = context.getState(State::Energy).getPotentialEnergy();
    }
    ASSERT_EQUAL_TOL(norm, (energy[0]-energy[1])/step, (precision == "double" ? 1e-4 : 1e-2));
}

/**
 * The C5 kernel accepts only the settings that its functions support.  It does not use the environment variables of the C3 profiles.
 */
static void testC5Settings() {
    const Vec3 box[3] = {Vec3(2, 0, 0), Vec3(0, 2, 0), Vec3(0, 0, 2)};
    auto computeEnergy = [&](const C5Options& options) {
        System system;
        buildC5System(system, 2, box, options);
        VerletIntegrator integrator(0.001);
        Context context(system, integrator, platform);
        context.setPositions(getWaterDimerPositions());
        return context.getState(State::Energy).getPotentialEnergy();
    };
    const double expected = computeEnergy(C5Options());

    // The functions and the automatic meshes do not depend on the tolerance.

    C5Options valid;
    valid.tolerance = 0.1;
    valid.order = 5;
    ASSERT_EQUAL_TOL(expected, computeEnergy(valid), 1e-6);
#ifndef WIN32
    setenv("OPENMM_HIPPO_C3_COEFFICIENTS", "missing.profile", 1);
    const double energy = computeEnergy(C5Options());
    unsetenv("OPENMM_HIPPO_C3_COEFFICIENTS");
    ASSERT_EQUAL_TOL(expected, energy, 1e-6);
#endif
    C5Options invalid[5];
    invalid[0].tolerance = 5e-6;
    invalid[1].order = 6;
    invalid[2].order = 7;
    invalid[3].cutoff = -0.7;
    invalid[3].mesh = invalid[3].dispersionMesh = {30, 30, 30};
    invalid[4].mesh = {1200, 1200, 1200};
    for (const C5Options& options : invalid) {
        bool threw = false;
        try {
            computeEnergy(options);
        }
        catch (const OpenMMException& e) {
            threw = (string(e.what()).find("C5 ESP") != string::npos);
        }
        ASSERT(threw);
    }
}

void runPlatformTests() {
    testAutomaticMeshAtLooseTolerances();
    testDeterministicForces(HippoNonbondedForce::PMEKernel);
    testDeterministicForces(HippoNonbondedForce::ESPKernel);
    testDeterministicForces(HippoNonbondedForce::ESPC5Kernel);
    testHippoDampingPolicy();
    testHippoEspCacheRefresh(HippoNonbondedForce::ESPKernel);
    testHippoEspCacheRefresh(HippoNonbondedForce::ESPC5Kernel);
    testNeighborListGrowth();
    runHippoEspTests();
    testC5Accuracy();
    testC5Consistency();
    testC5Settings();
    testNeutralizingPlasmaCorrection(HippoNonbondedForce::ESPC5Kernel);
}
