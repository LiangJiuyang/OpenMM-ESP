/* -------------------------------------------------------------------------- *
 *                                OpenMMAmoeba                                *
 * -------------------------------------------------------------------------- *
 * This is part of the OpenMM molecular simulation toolkit.                   *
 * See https://openmm.org/development.                                        *
 *                                                                            *
 * Portions copyright (c) 2019 Stanford University and the Authors.           *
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

#include "openmm/Platform.h"
#include "openmm/internal/AssertionUtilities.h"
#include "openmm/HippoNonbondedForce.h"
#include "openmm/OpenMMException.h"
#include "openmm/serialization/XmlSerializer.h"
#include "sfmt/SFMT.h"
#include <iostream>
#include <memory>
#include <sstream>
#include <stdlib.h>

using namespace OpenMM;
using namespace std;

extern "C" void registerAmoebaSerializationProxies();


static void assertESPParameters(const HippoNonbondedForce& force, int order, int nx, int ny, int nz,
        int dnx, int dny, int dnz) {
    int actualOrder, actualX, actualY, actualZ;
    force.getESPParameters(actualOrder, actualX, actualY, actualZ);
    ASSERT_EQUAL(order, actualOrder);
    ASSERT_EQUAL(nx, actualX);
    ASSERT_EQUAL(ny, actualY);
    ASSERT_EQUAL(nz, actualZ);
    force.getDispersionESPParameters(actualX, actualY, actualZ);
    ASSERT_EQUAL(dnx, actualX);
    ASSERT_EQUAL(dny, actualY);
    ASSERT_EQUAL(dnz, actualZ);
}

void testESPParameters() {
    HippoNonbondedForce force;
    assertESPParameters(force, 0, 0, 0, 0, 0, 0, 0);
    for (int order : {0, 5, 6, 7}) {
        const int minimum = 2*(order == 0 ? 7 : order);
        force.setESPParameters(order, minimum, minimum+1, minimum+2);
        force.setDispersionESPParameters(minimum+3, minimum+4, minimum+5);
        assertESPParameters(force, order, minimum, minimum+1, minimum+2,
                minimum+3, minimum+4, minimum+5);
    }
    force.setESPParameters(5, 12, 14, 16);
    force.setDispersionESPParameters(10, 11, 12);
    for (int order : {-1, 1, 4, 8}) {
        bool threw = false;
        try {
            force.setESPParameters(order, 20, 20, 20);
        }
        catch (const OpenMMException&) {
            threw = true;
        }
        ASSERT(threw);
        assertESPParameters(force, 5, 12, 14, 16, 10, 11, 12);
    }
    const int invalidDimensions[][3] = {
        {-1, 12, 12}, {12, -1, 12}, {12, 12, -1}, {0, 12, 12}, {12, 0, 12}, {12, 12, 0},
        {9, 12, 12}, {12, 9, 12}, {12, 12, 9}
    };
    for (const auto& dimensions : invalidDimensions) {
        bool threw = false;
        try {
            force.setESPParameters(5, dimensions[0], dimensions[1], dimensions[2]);
        }
        catch (const OpenMMException&) {
            threw = true;
        }
        ASSERT(threw);
        threw = false;
        try {
            force.setDispersionESPParameters(dimensions[0], dimensions[1], dimensions[2]);
        }
        catch (const OpenMMException&) {
            threw = true;
        }
        ASSERT(threw);
        assertESPParameters(force, 5, 12, 14, 16, 10, 11, 12);
    }
    // The Context revalidates existing dispersion dimensions after an order change.
    force.setESPParameters(7, 0, 0, 0);
    assertESPParameters(force, 7, 0, 0, 0, 10, 11, 12);
    bool threw = false;
    try {
        force.setDispersionESPParameters(12, 14, 16);
    }
    catch (const OpenMMException&) {
        threw = true;
    }
    ASSERT(threw);
    force.setDispersionESPParameters(0, 0, 0);
    force.setESPParameters(0, 0, 0, 0);
    threw = false;
    try {
        force.setESPParameters(0, 12, 14, 16);
    }
    catch (const OpenMMException&) {
        threw = true;
    }
    ASSERT(threw);
    assertESPParameters(force, 0, 0, 0, 0, 0, 0, 0);
}

static string replaceXmlAttribute(string xml, const string& name, const string& value) {
    const size_t root = xml.find("<Force ");
    ASSERT(root != string::npos);
    const size_t start = xml.find(" "+name+"=\"", root);
    ASSERT(start != string::npos);
    const size_t valueStart = start+name.size()+3;
    const size_t end = xml.find('"', valueStart);
    ASSERT(end != string::npos);
    xml.replace(valueStart, end-valueStart, value);
    return xml;
}

void testESPSerialization() {
    HippoNonbondedForce force;
    for (int order : {0, 5, 6, 7}) {
        const int minimum = 2*(order == 0 ? 7 : order);
        force.setESPParameters(order, minimum, minimum+2, minimum+4);
        force.setDispersionESPParameters(minimum+1, minimum+3, minimum+5);
        stringstream buffer;
        XmlSerializer::serialize<HippoNonbondedForce>(&force, "Force", buffer);
        unique_ptr<HippoNonbondedForce> copy(XmlSerializer::deserialize<HippoNonbondedForce>(buffer));
        assertESPParameters(*copy, order, minimum, minimum+2, minimum+4,
                minimum+1, minimum+3, minimum+5);
    }
    stringstream buffer;
    XmlSerializer::serialize<HippoNonbondedForce>(&force, "Force", buffer);
    const string xml = buffer.str();
    // Earlier schemas ignore new attributes and retain automatic ESP settings.
    for (int version = 0; version <= 3; version++) {
        stringstream legacyBuffer(replaceXmlAttribute(xml, "version", to_string(version)));
        unique_ptr<HippoNonbondedForce> legacy(XmlSerializer::deserialize<HippoNonbondedForce>(legacyBuffer));
        assertESPParameters(*legacy, 0, 0, 0, 0, 0, 0, 0);
    }
    force.setESPParameters(5, 0, 0, 0);
    force.setDispersionESPParameters(10, 10, 10);
    force.setESPParameters(7, 0, 0, 0);
    stringstream changedOrderBuffer;
    XmlSerializer::serialize<HippoNonbondedForce>(&force, "Force", changedOrderBuffer);
    unique_ptr<HippoNonbondedForce> changedOrder(XmlSerializer::deserialize<HippoNonbondedForce>(changedOrderBuffer));
    assertESPParameters(*changedOrder, 7, 0, 0, 0, 10, 10, 10);

    const char* names[] = {"espOrder", "espGridX", "espGridY", "espGridZ",
        "dispersionEspGridX", "dispersionEspGridY", "dispersionEspGridZ"};
    const char* values[] = {"4", "0", "-1", "12", "0", "-1", "9"};
    for (int i = 0; i < 7; i++) {
        bool threw = false;
        try {
            stringstream invalidBuffer(replaceXmlAttribute(xml, names[i], values[i]));
            unique_ptr<HippoNonbondedForce> invalid(XmlSerializer::deserialize<HippoNonbondedForce>(invalidBuffer));
        }
        catch (const exception&) {
            threw = true;
        }
        ASSERT(threw);
        string missingXml = xml;
        const size_t start = missingXml.find(" "+string(names[i])+"=\"");
        ASSERT(start != string::npos);
        const size_t end = missingXml.find('"', start+string(names[i]).size()+3);
        missingXml.erase(start, end-start+1);
        threw = false;
        try {
            stringstream invalidBuffer(missingXml);
            unique_ptr<HippoNonbondedForce> invalid(XmlSerializer::deserialize<HippoNonbondedForce>(invalidBuffer));
        }
        catch (const exception&) {
            threw = true;
        }
        ASSERT(threw);
    }
    for (const char* name : names) {
        for (const char* value : {"", "invalid", "14junk", "14.0", " 14", "2147483648"}) {
            bool threw = false;
            try {
                stringstream invalidBuffer(replaceXmlAttribute(xml, name, value));
                unique_ptr<HippoNonbondedForce> invalid(XmlSerializer::deserialize<HippoNonbondedForce>(invalidBuffer));
            }
            catch (const exception&) {
                threw = true;
            }
            ASSERT(threw);
        }
    }
}

void testSerialization() {
    // Create a Force.

    HippoNonbondedForce force1;
    force1.setForceGroup(3);
    force1.setName("custom name");
    force1.setNonbondedMethod(HippoNonbondedForce::PME);
    force1.setReciprocalSpaceKernelType(HippoNonbondedForce::ESPKernel);
    force1.setCutoffDistance(0.7);
    force1.setSwitchingDistance(0.6);
    force1.setEwaldErrorTolerance(1.0e-5); 
    force1.setPMEParameters(0.5, 20, 22, 24);
    force1.setDPMEParameters(0.4, 15, 16, 18);
    force1.setExtrapolationCoefficients({0.0, -0.1, 1.1});
    OpenMM_SFMT::SFMT sfmt;
    init_gen_rand(0, sfmt);
    for (int i = 0; i < 3; i++) {
        vector<double> dipole = {genrand_real2(sfmt), genrand_real2(sfmt), genrand_real2(sfmt)};
        vector<double> quadrupole = {genrand_real2(sfmt), genrand_real2(sfmt), genrand_real2(sfmt),
                                     genrand_real2(sfmt), genrand_real2(sfmt), genrand_real2(sfmt),
                                     genrand_real2(sfmt), genrand_real2(sfmt), genrand_real2(sfmt)};
        force1.addParticle(genrand_real2(sfmt), dipole, quadrupole, genrand_real2(sfmt), genrand_real2(sfmt), genrand_real2(sfmt),
                           genrand_real2(sfmt), genrand_real2(sfmt), genrand_real2(sfmt), genrand_real2(sfmt), genrand_real2(sfmt),
                           genrand_real2(sfmt), HippoNonbondedForce::Bisector, i+1, i+2, i+3);
    }
    for (int i = 0; i < 2; i++)
        force1.addException(i, i+1, genrand_real2(sfmt), genrand_real2(sfmt), genrand_real2(sfmt), genrand_real2(sfmt), genrand_real2(sfmt), genrand_real2(sfmt));

    // Serialize and then deserialize it.

    stringstream buffer;
    XmlSerializer::serialize<HippoNonbondedForce>(&force1, "Force", buffer);
    HippoNonbondedForce* copy = XmlSerializer::deserialize<HippoNonbondedForce>(buffer);

    // Without ESP settings the force is written as version 0, which stock OpenMM can read.

    {
        HippoNonbondedForce defaults;
        stringstream defaultBuffer;
        XmlSerializer::serialize<HippoNonbondedForce>(&defaults, "Force", defaultBuffer);
        ASSERT(defaultBuffer.str().find("version=\"0\"") != string::npos);
        ASSERT(defaultBuffer.str().find("reciprocalSpaceKernelType") == string::npos);
        ASSERT(defaultBuffer.str().find("espOrder") == string::npos);
        ASSERT(defaultBuffer.str().find("EspGrid") == string::npos);
        HippoNonbondedForce* defaultCopy = XmlSerializer::deserialize<HippoNonbondedForce>(defaultBuffer);
        assertESPParameters(*defaultCopy, 0, 0, 0, 0, 0, 0, 0);
        delete defaultCopy;
    }
    // Versions 1 to 3 contain the reciprocal-space kernel selector, but no explicit ESP order or meshes.

    for (int oldVersion = 1; oldVersion <= 3; oldVersion++) {
        stringstream olderBuffer(replaceXmlAttribute(buffer.str(), "version", to_string(oldVersion)));
        HippoNonbondedForce* olderCopy = XmlSerializer::deserialize<HippoNonbondedForce>(olderBuffer);
        ASSERT_EQUAL(HippoNonbondedForce::PME, olderCopy->getNonbondedMethod());
        ASSERT_EQUAL(HippoNonbondedForce::ESPKernel, olderCopy->getReciprocalSpaceKernelType());
        assertESPParameters(*olderCopy, 0, 0, 0, 0, 0, 0, 0);
        delete olderCopy;
    }

    // An unknown nonbonded method is rejected.

    {
        bool threw = false;
        try {
            stringstream invalidBuffer(replaceXmlAttribute(buffer.str(), "nonbondedMethod", "2"));
            unique_ptr<HippoNonbondedForce> invalid(XmlSerializer::deserialize<HippoNonbondedForce>(invalidBuffer));
        }
        catch (const OpenMMException&) {
            threw = true;
        }
        ASSERT(threw);
    }

    {
        // Periodic ESP with automatic settings still needs the current version, which carries the kernel selector.
        for (auto kernelType : {HippoNonbondedForce::ESPKernel, HippoNonbondedForce::ESPC5Kernel}) {
            HippoNonbondedForce periodicEsp;
            periodicEsp.setNonbondedMethod(HippoNonbondedForce::PME);
            periodicEsp.setReciprocalSpaceKernelType(kernelType);
            stringstream espBuffer;
            XmlSerializer::serialize<HippoNonbondedForce>(&periodicEsp, "Force", espBuffer);
            ASSERT(espBuffer.str().find("version=\"4\"") != string::npos);
            HippoNonbondedForce* espCopy = XmlSerializer::deserialize<HippoNonbondedForce>(espBuffer);
            ASSERT_EQUAL(kernelType, espCopy->getReciprocalSpaceKernelType());
            ASSERT_EQUAL(HippoNonbondedForce::PME, espCopy->getNonbondedMethod());
            assertESPParameters(*espCopy, 0, 0, 0, 0, 0, 0, 0);
            delete espCopy;
        }
    }

    {
        // An explicit ESP order or mesh alone also selects the current version, with the PME kernel selector kept.
        HippoNonbondedForce explicitMesh;
        explicitMesh.setNonbondedMethod(HippoNonbondedForce::PME);
        explicitMesh.setDispersionESPParameters(20, 22, 24);
        stringstream meshBuffer;
        XmlSerializer::serialize<HippoNonbondedForce>(&explicitMesh, "Force", meshBuffer);
        ASSERT(meshBuffer.str().find("version=\"4\"") != string::npos);
        HippoNonbondedForce* meshCopy = XmlSerializer::deserialize<HippoNonbondedForce>(meshBuffer);
        ASSERT_EQUAL(HippoNonbondedForce::PMEKernel, meshCopy->getReciprocalSpaceKernelType());
        assertESPParameters(*meshCopy, 0, 0, 0, 0, 20, 22, 24);
        delete meshCopy;
    }

    // Version 0 documents did not contain a reciprocal-space kernel selector.

    string legacyXml = buffer.str();
    size_t version = legacyXml.find("version=\"4\"");
    size_t kernel = legacyXml.find(" reciprocalSpaceKernelType=\"1\"");
    ASSERT(version != string::npos);
    ASSERT(kernel != string::npos);
    legacyXml.replace(version, 11, "version=\"0\"");
    legacyXml.erase(kernel, 30);
    stringstream legacyBuffer(legacyXml);
    HippoNonbondedForce* legacyCopy = XmlSerializer::deserialize<HippoNonbondedForce>(legacyBuffer);
    ASSERT_EQUAL(HippoNonbondedForce::PMEKernel, legacyCopy->getReciprocalSpaceKernelType());
    delete legacyCopy;

    // Compare the two forces to see if they are identical.  

    HippoNonbondedForce& force2 = *copy;
    ASSERT_EQUAL(force1.getForceGroup(), force2.getForceGroup());
    ASSERT_EQUAL(force1.getName(), force2.getName());
    ASSERT_EQUAL(force1.getNonbondedMethod(), force2.getNonbondedMethod());
    ASSERT_EQUAL(force1.getReciprocalSpaceKernelType(), force2.getReciprocalSpaceKernelType());
    ASSERT_EQUAL(force1.getCutoffDistance(), force2.getCutoffDistance());
    ASSERT_EQUAL(force1.getSwitchingDistance(), force2.getSwitchingDistance());
    ASSERT_EQUAL(force1.getEwaldErrorTolerance(), force2.getEwaldErrorTolerance());
    double alpha1, alpha2;
    int nx1, nx2, ny1, ny2, nz1, nz2;
    force1.getPMEParameters(alpha1, nx1, ny1, nz1);
    force2.getPMEParameters(alpha2, nx2, ny2, nz2);
    ASSERT_EQUAL(alpha1, alpha2);
    ASSERT_EQUAL(nx1, nx2);
    ASSERT_EQUAL(ny1, ny2);
    ASSERT_EQUAL(nz1, nz2);
    force1.getDPMEParameters(alpha1, nx1, ny1, nz1);
    force2.getDPMEParameters(alpha2, nx2, ny2, nz2);
    ASSERT_EQUAL(alpha1, alpha2);
    ASSERT_EQUAL(nx1, nx2);
    ASSERT_EQUAL(ny1, ny2);
    ASSERT_EQUAL(nz1, nz2);
    ASSERT_EQUAL_CONTAINERS(force1.getExtrapolationCoefficients(), force2.getExtrapolationCoefficients());
    ASSERT_EQUAL(force1.getNumParticles(), force2.getNumParticles());
    for (int i = 0; i < force1.getNumParticles(); i++) {
        double charge1, coreCharge1, alpha1, epsilon1, damping1, c61, pauliK1, pauliQ1, pauliAlpha1, polarizability1;
        double charge2, coreCharge2, alpha2, epsilon2, damping2, c62, pauliK2, pauliQ2, pauliAlpha2, polarizability2;
        int axisType1, atomX1, atomY1, atomZ1;
        int axisType2, atomX2, atomY2, atomZ2;
        vector<double> dipole1, quadrupole1;
        vector<double> dipole2, quadrupole2;
        force1.getParticleParameters(i, charge1, dipole1, quadrupole1, coreCharge1, alpha1, epsilon1, damping1, c61, pauliK1, pauliQ1, pauliAlpha1,
                                    polarizability1, axisType1, atomZ1, atomX1, atomY1);
        force2.getParticleParameters(i, charge2, dipole2, quadrupole2, coreCharge2, alpha2, epsilon2, damping2, c62, pauliK2, pauliQ2, pauliAlpha2,
                                    polarizability2, axisType2, atomZ2, atomX2, atomY2);
        ASSERT_EQUAL(charge1, charge2);
        ASSERT_EQUAL(coreCharge1, coreCharge2);
        ASSERT_EQUAL(alpha1, alpha2);
        ASSERT_EQUAL(epsilon1, epsilon2);
        ASSERT_EQUAL(damping1, damping2);
        ASSERT_EQUAL(c61, c62);
        ASSERT_EQUAL(pauliK1, pauliK2);
        ASSERT_EQUAL(pauliQ1, pauliQ2);
        ASSERT_EQUAL(pauliAlpha1, pauliAlpha2);
        ASSERT_EQUAL(polarizability1, polarizability2);
        ASSERT_EQUAL(axisType1, axisType2);
        ASSERT_EQUAL(atomX1, atomX2);
        ASSERT_EQUAL(atomY1, atomY2);
        ASSERT_EQUAL(atomZ1, atomZ2);
        ASSERT_EQUAL_CONTAINERS(dipole1, dipole2);
        ASSERT_EQUAL_CONTAINERS(quadrupole1, quadrupole2);
    }
    ASSERT_EQUAL(force1.getNumExceptions(), force2.getNumExceptions());
    for (int i = 0; i < force1.getNumExceptions(); i++) {
        int p11, p21;
        int p12, p22;
        double mm1, dm1, dd1, disp1, rep1, ct1;
        double mm2, dm2, dd2, disp2, rep2, ct2;
        force1.getExceptionParameters(i, p11, p21, mm1, dm1, dd1, disp1, rep1, ct1);
        force2.getExceptionParameters(i, p12, p22, mm2, dm2, dd2, disp2, rep2, ct2);
        ASSERT_EQUAL(p11, p12);
        ASSERT_EQUAL(p21, p22);
        ASSERT_EQUAL(mm1, mm2);
        ASSERT_EQUAL(dm1, dm2);
        ASSERT_EQUAL(dd1, dd2);
        ASSERT_EQUAL(disp1, disp2);
        ASSERT_EQUAL(rep1, rep2);
        ASSERT_EQUAL(ct1, ct2);
    }
}

int main() {
    try {
        registerAmoebaSerializationProxies();
        testESPParameters();
        testESPSerialization();
        testSerialization();
    }
    catch(const exception& e) {
        cout << "exception: " << e.what() << endl;
        return 1;
    }
    cout << "Done" << endl;
    return 0;
}
