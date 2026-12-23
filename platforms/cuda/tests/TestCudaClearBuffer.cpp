/* -------------------------------------------------------------------------- *
 *                                   OpenMM                                   *
 * -------------------------------------------------------------------------- *
 * This is part of the OpenMM molecular simulation toolkit originating from   *
 * Simbios, the NIH National Center for Physics-Based Simulation of           *
 * Biological Structures at Stanford, funded under the NIH Roadmap for        *
 * Medical Research, grant U54 GM072970. See https://simtk.org.               *
 *                                                                            *
 * Portions copyright (c) 2026 Stanford University and the Authors.           *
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

/**
 * Clearing buffers larger than 8 GB (more words than an int can count): clearBuffer() and the autoclear list must
 * zero the whole buffer.  Skipped when the GPU does not have room for the test buffer.
 */

#include "openmm/internal/AssertionUtilities.h"
#include "CudaArray.h"
#include "CudaContext.h"
#include "openmm/System.h"
#include <iostream>
#include <vector>

using namespace OpenMM;
using namespace std;

#define CHECK_RESULT(result, message) \
    if ((result) != CUDA_SUCCESS) \
        throw OpenMMException(string(message)+": "+CudaContext::getErrorString(result));

static CudaPlatform platform;

static void checkZero(CudaArray& array, size_t words) {
    // Sample the first, middle and last words, and the words around each 2^30-word chunk boundary.
    vector<size_t> offsets = {0, words/2, words-1};
    for (size_t b = ((size_t) 1)<<30; b < words; b += ((size_t) 1)<<30) {
        offsets.push_back(b-1);
        offsets.push_back(b);
    }
    for (size_t offset : offsets) {
        unsigned int value = 1;
        CHECK_RESULT(cuMemcpyDtoH(&value, array.getDevicePointer()+offset*4, 4), "Error downloading a word");
        ASSERT_EQUAL(0u, value);
    }
}

void testLargeClear() {
    System system;
    system.addParticle(0.0);
    CudaPlatform::PlatformData platformData(NULL, system, "", "true", platform.getPropertyDefaultValue("CudaPrecision"), "false",
            platform.getPropertyDefaultValue(CudaPlatform::CudaTempDirectory()),
            platform.getPropertyDefaultValue(CudaPlatform::CudaDisablePmeStream()), "false", 1, NULL);
    CudaContext& context = *platformData.contexts[0];
    context.initialize();
    context.setAsCurrent();
    const size_t bytes = ((size_t) 9)<<30; // 9 GB: 2.4e9 words, more than INT_MAX
    size_t freeMemory, totalMemory;
    cuMemGetInfo(&freeMemory, &totalMemory);
    if (freeMemory < bytes+(((size_t) 1)<<30)) {
        cout << "Skipping: needs 10 GB of free GPU memory, " << (freeMemory>>20) << " MB available" << endl;
        return;
    }
    const size_t words = bytes/4;
    CudaArray array(context, bytes/16, 16, "largeBuffer");

    // clearBuffer()
    CHECK_RESULT(cuMemsetD32(array.getDevicePointer(), 0x3f800000, words), "Error filling the buffer");
    context.clearBuffer(array);
    CHECK_RESULT(cuCtxSynchronize(), "Error synchronizing");
    checkZero(array, words);

    // autoclear list
    context.addAutoclearBuffer(array);
    CHECK_RESULT(cuMemsetD32(array.getDevicePointer(), 0x3f800000, words), "Error filling the buffer");
    context.clearAutoclearBuffers();
    CHECK_RESULT(cuCtxSynchronize(), "Error synchronizing");
    checkZero(array, words);
}

int main(int argc, char* argv[]) {
    try {
        if (argc > 1)
            platform.setPropertyDefaultValue("CudaPrecision", string(argv[1]));
        testLargeClear();
    }
    catch(const exception& e) {
        cout << "exception: " << e.what() << endl;
        return 1;
    }
    cout << "Done" << endl;
    return 0;
}
