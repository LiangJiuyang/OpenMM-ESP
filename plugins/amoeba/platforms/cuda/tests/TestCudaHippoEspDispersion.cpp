/**
 * This tests the 1/r^6 ESP mesh that the CUDA platform uses for the dispersion of HippoNonbondedForce with ESPKernel.  The
 * host functions that compute the split are tested by TestCudaEspDispersionSplit.
 */

#include "CudaAmoebaTests.h"
#include "EspDispersionSplit.h"
#include "HippoC5Coefficients.h"
#include "openmm/Context.h"
#include "openmm/HippoNonbondedForce.h"
#include "openmm/OpenMMException.h"
#include "openmm/System.h"
#include "openmm/VerletIntegrator.h"
#include "openmm/internal/AssertionUtilities.h"
#include <cmath>
#include <iostream>
#include <map>
#include <string>
#include <vector>

using namespace OpenMM;
using namespace std;

struct Evaluation {
    double energy;
    vector<Vec3> forces, dipoles;
};

struct Options {
    HippoNonbondedForce::ReciprocalSpaceKernelType kernel = HippoNonbondedForce::ESPKernel;
    double cutoff = 0.7;
    double tolerance = 1e-5;
    bool zeroC6 = false;
    // Every charge, dipole, quadrupole, Pauli K and charge transfer epsilon is zero, so only dispersion is left.
    bool dispersionOnly = false;
    double dispersionExceptionScale = 0.0;  // the dispersion scale of the intramolecular exceptions
    vector<int> dispersionMesh = {0, 0, 0};
    string damping;  // the platform property HippoDamping, or empty for the default (Standard)
};

/**
 * Create n x n x n waters on a cubic lattice.  Their orientations cycle through the axes.
 */
static vector<Vec3> makeCluster(int n, double spacing) {
    const Vec3 h1(-8.662820e-02, -2.047000e-02, -2.962410e-02), h2(1.401370e-02, -3.562180e-02, 9.541250e-02);
    vector<Vec3> pos;
    for (int i = 0; i < n*n*n; i++) {
        const Vec3 o(i/(n*n)*spacing, i/n%n*spacing, i%n*spacing);
        const int r = 3-i%3;
        pos.push_back(o);
        pos.push_back(o+Vec3(h1[r%3], h1[(r+1)%3], h1[(r+2)%3]));
        pos.push_back(o+Vec3(h2[r%3], h2[(r+1)%3], h2[(r+2)%3]));
    }
    return pos;
}

/**
 * Create a System with the HIPPO water parameters of TestHippoNonbondedForce.h.
 */
static HippoNonbondedForce* buildSystem(System& system, int numWaters, const Vec3* box, const Options& opt) {
    system.setDefaultPeriodicBoxVectors(box[0], box[1], box[2]);
    HippoNonbondedForce* hippo = new HippoNonbondedForce();
    system.addForce(hippo);
    hippo->setNonbondedMethod(HippoNonbondedForce::PME);
    hippo->setReciprocalSpaceKernelType(opt.kernel);
    hippo->setCutoffDistance(opt.cutoff);
    hippo->setSwitchingDistance(opt.cutoff-0.1);
    hippo->setEwaldErrorTolerance(opt.tolerance);
    hippo->setDispersionESPParameters(opt.dispersionMesh[0], opt.dispersionMesh[1], opt.dispersionMesh[2]);
    hippo->setExtrapolationCoefficients({0.042, 0.635, 0.414});
    const double bohr = 0.52917720859;
    const double es = (opt.dispersionOnly ? 0.0 : 1.0);  // electrostatics, repulsion and charge transfer
    const double ds = es*0.1*bohr;
    const double qs = es*0.01*bohr*bohr/3.0;
    const double c6s = (opt.zeroC6 ? 0.0 : sqrt(4.184)*0.001);
    const double ps = es*sqrt(4.184*0.1);
    for (int mol = 0; mol < numWaters; mol++) {
        system.addParticle(15.995);
        system.addParticle(1.008);
        system.addParticle(1.008);
        hippo->addParticle(es*-0.38280, {0.0, 0.0, ds*0.05477}, {qs*0.69866, 0.0, 0.0, 0.0, qs*-0.60471, 0.0, 0.0, 0.0, qs*-0.09395}, es*6.0,
                    10*4.7075, es*4.184*1326.0, 10*40.0, c6s*18.7737, ps*2.7104, -2.4233, 10*4.3097,
                    0.001*0.795, HippoNonbondedForce::Bisector, 3*mol+1, 3*mol+2, -1);
        for (int i = 1; i < 3; i++)
            hippo->addParticle(es*0.19140, {0.0, 0.0, ds*-0.20097}, {qs*0.03881, 0.0, 0.0, 0.0, qs*0.02214, 0.0, 0.0, 0.0, qs*-0.06095}, es*1.0,
                        10*4.7909, 0.0, 10*3.5582, c6s*4.5670, ps*2.0037, -0.8086, 10*4.6450,
                        0.001*0.341, HippoNonbondedForce::ZThenX, 3*mol, 3*mol+3-i, -1);
        hippo->addException(3*mol, 3*mol+1, 0.0, 0.0, 0.2, opt.dispersionExceptionScale, 0.0, 0.0);
        hippo->addException(3*mol, 3*mol+2, 0.0, 0.0, 0.2, opt.dispersionExceptionScale, 0.0, 0.0);
        hippo->addException(3*mol+1, 3*mol+2, 0.0, 0.0, 1.0, opt.dispersionExceptionScale, 0.0, 0.0);
    }
    return hippo;
}

/**
 * Compute the energy, forces and induced dipoles.
 *
 * @param newBox   if this is not NULL, the forces are first computed in box, which is then changed to newBox
 * @param mesh     if this is not NULL, the dimensions of the dispersion mesh are stored into it
 */
static Evaluation evaluate(const vector<Vec3>& positions, const Vec3* box, const Options& opt, const Vec3* newBox=NULL, vector<int>* mesh=NULL) {
    System system;
    HippoNonbondedForce* force = buildSystem(system, positions.size()/3, box, opt);
    VerletIntegrator integrator(0.001);
    map<string, string> properties;
    if (!opt.damping.empty())
        properties["HippoDamping"] = opt.damping;
    Context context(system, integrator, platform, properties);
    context.setPositions(positions);
    if (newBox != NULL) {
        context.getState(State::Forces | State::Energy);
        context.setPeriodicBoxVectors(newBox[0], newBox[1], newBox[2]);
        context.setPositions(positions);
    }
    State state = context.getState(State::Forces | State::Energy);
    Evaluation result = {state.getPotentialEnergy(), state.getForces()};
    force->getInducedDipoles(context, result.dipoles);
    if (mesh != NULL) {
        double alpha;
        mesh->resize(3);
        force->getDPMEParametersInContext(context, alpha, (*mesh)[0], (*mesh)[1], (*mesh)[2]);
        ASSERT_EQUAL(0.0, alpha);
    }
    return result;
}

static double relativeError(double test, double ref) {
    return fabs(test-ref)/fabs(ref);
}

static double relativeError(const vector<Vec3>& test, const vector<Vec3>& ref) {
    ASSERT_EQUAL(ref.size(), test.size());
    double error = 0, norm = 0;
    for (int i = 0; i < (int) ref.size(); i++) {
        const Vec3 delta = test[i]-ref[i];
        error += delta.dot(delta);
        norm += ref[i].dot(ref[i]);
    }
    return sqrt(error/norm);
}

static void compare(const string& name, const Evaluation& test, const Evaluation& ref, double energyLimit, double forceLimit) {
    const double energyError = relativeError(test.energy, ref.energy), forceError = relativeError(test.forces, ref.forces);
    cout << name << ": relative error of the energy " << energyError << ", of the forces " << forceError << endl;
    ASSERT(energyError < energyLimit);
    ASSERT(forceError < forceLimit);
}

/**
 * Compare the dispersion of 64 waters in a triclinic box to the one computed with dispersion PME.
 */
static void testAgainstDispersionPme() {
    const string precision = platform.getPropertyDefaultValue("Precision");
    const bool isDouble = (precision == "double");
    const double energyLimit = (isDouble ? 1e-5 : 1e-4), forceLimit = (isDouble ? 2e-5 : 2e-4);
    const vector<Vec3> pos = makeCluster(4, 0.31);
    const Vec3 box[3] = {Vec3(1.6, 0, 0), Vec3(0.2, 1.5, 0), Vec3(0.1, 0.3, 1.45)};
    Options espOptions;
    espOptions.dispersionOnly = true;
    espOptions.tolerance = 1e-6;
    Options pmeOptions = espOptions;
    pmeOptions.kernel = HippoNonbondedForce::PMEKernel;
    vector<int> mesh;
    const Evaluation esp = evaluate(pos, box, espOptions, NULL, &mesh);
    ASSERT(mesh[0] > 0 && mesh[1] > 0 && mesh[2] > 0);
    compare("automatic mesh against PME", esp, evaluate(pos, box, pmeOptions), energyLimit, forceLimit);

    // Use an odd number of points along every axis.

    Options odd = espOptions;
    odd.dispersionMesh = {21, 25, 27};
    vector<int> oddMesh;
    compare("odd mesh against automatic mesh", evaluate(pos, box, odd, NULL, &oddMesh), esp, energyLimit, forceLimit);
    ASSERT_EQUAL_CONTAINERS(odd.dispersionMesh, oddMesh);

    // Exceptions can have a nonzero scale.

    Options espScaled = espOptions, pmeScaled = pmeOptions;
    espScaled.dispersionExceptionScale = pmeScaled.dispersionExceptionScale = 0.5;
    const Evaluation scaled = evaluate(pos, box, espScaled);
    ASSERT(relativeError(scaled.energy, esp.energy) > 0.01);
    compare("scaled exceptions against PME", scaled, evaluate(pos, box, pmeScaled), energyLimit, forceLimit);

    // The direct and reciprocal space parts add up to the same sum for every cutoff.

    if (isDouble) {
        Options shorter = espOptions;
        shorter.cutoff = 0.6;
        compare("cutoff 0.6 against 0.7", evaluate(pos, box, shorter), esp, energyLimit, forceLimit);
    }

    // After the box changes, the result must be the same as for a Context that is created with this box.  Both of them have
    // the same mesh.

    const Vec3 newBox[3] = {Vec3(1.62, 0, 0), Vec3(0.2, 1.52, 0), Vec3(0.1, 0.3, 1.47)};
    vector<int> newMesh;
    const Evaluation fresh = evaluate(pos, newBox, espOptions, NULL, &newMesh);
    ASSERT_EQUAL_CONTAINERS(mesh, newMesh);
    ASSERT(relativeError(fresh.energy, esp.energy) > 1e-4);
    const double boxLimit = (isDouble ? 1e-10 : precision == "mixed" ? 1e-5 : 5e-4);
    compare("box change", evaluate(pos, box, espOptions, newBox), fresh, boxLimit, boxLimit);
}

/**
 * Compare the dispersion of ESPC5Kernel to the one computed with dispersion PME, for an automatic mesh and for one that is so fine
 * that the table of the Fourier transform must be extended.
 */
static void testC5() {
    const vector<Vec3> pos = makeCluster(4, 0.31);
    const Vec3 box[3] = {Vec3(1.6, 0, 0), Vec3(0.2, 1.5, 0), Vec3(0.1, 0.3, 1.45)};
    Options options;
    options.kernel = HippoNonbondedForce::ESPC5Kernel;
    options.dispersionOnly = true;
    Options pmeOptions = options;
    pmeOptions.kernel = HippoNonbondedForce::PMEKernel;
    pmeOptions.tolerance = 1e-6;
    const Evaluation reference = evaluate(pos, box, pmeOptions);
    compare("C5 against PME", evaluate(pos, box, options), reference, 1e-3, 1e-3);
    Options fine = options;
    fine.dispersionMesh = {48, 45, 42};
    vector<int> mesh;
    compare("C5 with a fine mesh against PME", evaluate(pos, box, fine, NULL, &mesh), reference, 1e-4, 2e-4);
    ASSERT_EQUAL_CONTAINERS(fine.dispersionMesh, mesh);
    Options shorter = fine;
    shorter.cutoff = 0.6;
    compare("C5 with cutoff 0.6 against PME", evaluate(pos, box, shorter), reference, 1e-4, 2e-4);
}

/**
 * Dispersion PME parameters cannot be specified when dispersion uses the ESP mesh.
 */
static void testRejectsDispersionPmeParameters() {
    const Vec3 box[3] = {Vec3(1.6, 0, 0), Vec3(0, 1.6, 0), Vec3(0, 0, 1.6)};
    System system;
    buildSystem(system, 1, box, Options())->setDPMEParameters(3.0, 20, 20, 20);
    VerletIntegrator integrator(0.001);
    bool threw = false;
    try {
        Context context(system, integrator, platform);
    }
    catch (const OpenMMException& e) {
        threw = (string(e.what()).find("explicit dispersion PME parameters") != string::npos);
    }
    ASSERT(threw);
}

/**
 * Compute the sum of 1/r^6 over all periodic copies of a particle: directly up to a radius, and by integration beyond it.
 */
static double computeLatticeSum(const Vec3* box) {
    const double radius = 40*box[0][0];
    double sum = 4*M_PI/(3*radius*radius*radius*box[0][0]*box[1][1]*box[2][2]);
    const int nz = (int) floor(radius/box[2][2]);
    for (int k = -nz; k <= nz; k++) {
        const double y0 = k*box[2][1];
        for (int j = (int) ceil((-radius-y0)/box[1][1]); j <= (int) floor((radius-y0)/box[1][1]); j++) {
            const double x0 = k*box[2][0]+j*box[1][0];
            for (int i = (int) ceil((-radius-x0)/box[0][0]); i <= (int) floor((radius-x0)/box[0][0]); i++) {
                const Vec3 r = box[0]*i+box[1]*j+box[2]*k;
                const double r2 = r.dot(r);
                if (r2 > 0 && r2 < radius*radius)
                    sum += 1/(r2*r2*r2);
            }
        }
    }
    return sum;
}

/**
 * A single particle interacts only with its periodic copies.  The mesh also contains its interaction with itself, which is
 * subtracted.  It is about 1000 times larger, and the error is a fraction of it that depends on the tolerance.  The exact
 * force is 0.  With ESPKernel, the force error is largest for a particle on a mesh point, where the stencil has a point at the
 * end of the window.  The limits are more than twice the errors at these positions, which are the same in all precisions.
 */
static void testLatticeSum() {
    const double cutoff = 0.7, c6 = 0.04;
    const Vec3 cubic[3] = {Vec3(1.5, 0, 0), Vec3(0, 1.5, 0), Vec3(0, 0, 1.5)};
    const Vec3 triclinic[3] = {Vec3(1.6, 0, 0), Vec3(0.3, 1.5, 0), Vec3(-0.4, 0.5, 1.45)};
    ASSERT_EQUAL_TOL(8.40192397482754, computeLatticeSum(cubic)*pow(1.5, 6), 1e-7);
    for (int i = 0; i < 3; i++) {
        const bool useC5 = (i == 2);
        const double tolerance = (i == 1 ? 5e-7 : 1e-5);
        double selfEnergy;
        if (useC5)
            selfEnergy = 0.5*c6*c6*hippoC5::createDispersion(cutoff)->self;
        else {
            const int order = hippopswf::select_periodic_hippo_esp_order(tolerance);
            const EspDispersion::PswfWindow window(hippopswf::build_periodic_hippo_dispersion_coefficients(tolerance, order).c_w);
            selfEnergy = 0.5*c6*c6*EspDispersion::S6(window, 0.0)/pow(cutoff, 6);
        }
        const double energyLimit = (useC5 ? 2e-4 : i == 0 ? 3e-5 : 2e-6), forceLimit = (useC5 ? 6e-3 : i == 1 ? 5e-5 : 2e-3);
        for (const Vec3* box : {cubic, triclinic}) {
            System system;
            system.setDefaultPeriodicBoxVectors(box[0], box[1], box[2]);
            system.addParticle(1.0);
            HippoNonbondedForce* force = new HippoNonbondedForce();
            system.addForce(force);
            force->setNonbondedMethod(HippoNonbondedForce::PME);
            force->setReciprocalSpaceKernelType(useC5 ? HippoNonbondedForce::ESPC5Kernel : HippoNonbondedForce::ESPKernel);
            force->setCutoffDistance(cutoff);
            force->setSwitchingDistance(cutoff-0.1);
            force->setEwaldErrorTolerance(tolerance);
            force->addParticle(0.0, vector<double>(3, 0.0), vector<double>(9, 0.0), 0.0, 40.0, 0.0, 40.0, c6, 0.0, 0.0, 40.0, 0.001,
                    HippoNonbondedForce::NoAxisType, -1, -1, -1);
            VerletIntegrator integrator(0.001);
            Context context(system, integrator, platform);
            const double expected = -0.5*c6*c6*computeLatticeSum(box);
            for (const Vec3& position : {Vec3(0, 0, 0), Vec3(0.0123, 0.0456, 0.0789), Vec3(0.3, -0.4, 0.2), Vec3(1.04, 0.77, 1.19)}) {
                context.setPositions({position});
                State state = context.getState(State::Energy | State::Forces);
                const Vec3 f = state.getForces()[0];
                const double energyError = fabs(state.getPotentialEnergy()-expected)/selfEnergy;
                const double forceError = sqrt(f.dot(f))*cutoff/selfEnergy;
                cout << (box == cubic ? "cubic" : "triclinic") << " lattice sum, tolerance " << tolerance << (useC5 ? ", C5" : "") << ": energy " << state.getPotentialEnergy()
                     << ", expected " << expected << ", error/self energy " << energyError << ", force " << forceError << endl;
                ASSERT(energyError < energyLimit);
                ASSERT(forceError < forceLimit);
            }
        }
    }
}

/**
 * If all C6 coefficients are 0 when the Context is created, the mesh is still used after they are changed.
 */
static void testUpdateParameters() {
    const vector<Vec3> pos = makeCluster(2, 0.31);
    const Vec3 box[3] = {Vec3(1.6, 0, 0), Vec3(0, 1.6, 0), Vec3(0, 0, 1.6)};
    Options withoutDispersion;
    withoutDispersion.zeroC6 = true;
    System system, reference;
    HippoNonbondedForce* force = buildSystem(system, pos.size()/3, box, withoutDispersion);
    HippoNonbondedForce* referenceForce = buildSystem(reference, pos.size()/3, box, Options());
    VerletIntegrator integrator(0.001);
    Context context(system, integrator, platform);
    context.setPositions(pos);
    const double before = context.getState(State::Energy).getPotentialEnergy();
    for (int i = 0; i < force->getNumParticles(); i++) {
        double charge, coreCharge, alpha, epsilon, damping, c6, pauliK, pauliQ, pauliAlpha, polarizability;
        int axisType, atomZ, atomX, atomY;
        vector<double> dipole, quadrupole;
        referenceForce->getParticleParameters(i, charge, dipole, quadrupole, coreCharge, alpha, epsilon, damping, c6, pauliK,
                pauliQ, pauliAlpha, polarizability, axisType, atomZ, atomX, atomY);
        force->setParticleParameters(i, charge, dipole, quadrupole, coreCharge, alpha, epsilon, damping, c6, pauliK, pauliQ,
                pauliAlpha, polarizability, axisType, atomZ, atomX, atomY);
    }
    force->updateParametersInContext(context);
    State state = context.getState(State::Energy | State::Forces);
    const Evaluation expected = evaluate(pos, box, Options());
    ASSERT(relativeError(before, expected.energy) > 0.01);
    compare("updated parameters", {state.getPotentialEnergy(), state.getForces()}, expected, 1e-5, 1e-5);
}

/**
 * The single precision damping functions selected with HippoDamping (used in mixed precision) must reproduce the analytic ones.
 */
static void testDampingPolicy() {
    const vector<Vec3> pos = makeCluster(6, 0.31);
    const Vec3 box[3] = {Vec3(1.9, 0, 0), Vec3(0, 1.9, 0), Vec3(0, 0, 1.9)};
    Options accurate;
    accurate.damping = "Accurate";
    const Evaluation ref = evaluate(pos, box, accurate);
    for (const char* damping : {"Standard", "Auto"}) {
        Options opt;
        opt.damping = damping;
        const Evaluation test = evaluate(pos, box, opt);
        compare(string("HippoDamping ")+damping, test, ref, 5e-5, 1e-5);
        ASSERT(relativeError(test.dipoles, ref.dipoles) < 1e-5);
    }
}

void runPlatformTests() {
    testAgainstDispersionPme();
    testC5();
    testRejectsDispersionPmeParameters();
    testLatticeSum();
    testUpdateParameters();
    testDampingPolicy();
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
