#include "EspCudaBuffers.h"
#include "openmm/System.h"
#include "openmm/common/ContextSelector.h"
#include <iostream>

using namespace OpenMM;

static void check(CUresult result) {
    if (result != CUDA_SUCCESS)
        throw OpenMMException(CudaContext::getErrorString(result));
}

int main() {
    try {
        System system;
        system.addParticle(1.0);
        CudaPlatform platform;
        CudaPlatform::PlatformData data(nullptr, system, "0", "true", "mixed", "false",
            platform.getPropertyDefaultValue(CudaPlatform::CudaTempDirectory()),
            platform.getPropertyDefaultValue(CudaPlatform::CudaDisablePmeStream()), "false", 1, nullptr);
        CudaContext& context = *data.contexts[0];
        context.initialize();
        ContextSelector select(context);

        const std::size_t boundary = espClearChunkBytes/sizeof(unsigned int);
        const std::size_t words = boundary+257;
        CudaArray buffer(context, words, sizeof(unsigned int), "espLargeClearTest");
        const CUdeviceptr base = buffer.getDevicePointer();
        auto fill = [&] { check(cuMemsetD32(base, 1, words)); };
        auto verify = [&] {
            check(cuCtxSynchronize());
            for (std::size_t index : {std::size_t(0), boundary-1, boundary, words-1}) {
                unsigned int value = 1;
                check(cuMemcpyDtoH(&value, base+index*sizeof(value), sizeof(value)));
                if (value != 0)
                    throw OpenMMException("CUDA ESP clear left a nonzero value at a tested offset");
            }
        };

        fill();
        clearEspBuffer(context, buffer);
        verify();
        fill();
        addEspAutoclearBuffer(context, buffer);
        context.clearAutoclearBuffers();
        verify();
        std::cout << "Cleared " << words*sizeof(unsigned int) << " bytes in both CUDA paths\n";
        return 0;
    }
    catch (const std::exception& error) {
        std::cerr << error.what() << '\n';
        return 1;
    }
}
