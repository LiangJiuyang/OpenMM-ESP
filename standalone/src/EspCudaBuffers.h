#pragma once

#include "CudaContext.h"
#include "openmm/OpenMMException.h"
#include <algorithm>
#include <limits>

namespace OpenMM {

// Temporarily release a selected ComputeContext while calculating forces
// through ContextImpl, which manages its own current context.
class EspContextDeselector {
public:
    explicit EspContextDeselector(ComputeContext& context) : context(context) {
        context.popAsCurrent();
    }
    ~EspContextDeselector() {
        context.pushAsCurrent();
    }
    EspContextDeselector(const EspContextDeselector&) = delete;
    EspContextDeselector& operator=(const EspContextDeselector&) = delete;
private:
    ComputeContext& context;
};

// Stock OpenMM 8.5.0 takes an int byte count and clears through int4 stores.
// Keep the start of every span aligned for the vectorized stores.
constexpr std::size_t espClearChunkBytes =
        (std::numeric_limits<int>::max()/sizeof(int4))*sizeof(int4);

inline void clearEspBuffer(ComputeContext& context, ArrayInterface& buffer) {
    const std::size_t bytes = buffer.getSize()*static_cast<std::size_t>(buffer.getElementSize());
    if (bytes <= espClearChunkBytes) {
        context.clearBuffer(buffer);
        return;
    }
    auto& cuda = static_cast<CudaContext&>(context);
    const CUdeviceptr base = cuda.unwrap(buffer).getDevicePointer();
    for (std::size_t offset = 0; offset < bytes; offset += espClearChunkBytes) {
        const int count = static_cast<int>(std::min(espClearChunkBytes, bytes-offset));
        cuda.clearBuffer(base+offset, count);
    }
}

inline void addEspAutoclearBuffer(ComputeContext& context, ArrayInterface& buffer) {
    const std::size_t bytes = buffer.getSize()*static_cast<std::size_t>(buffer.getElementSize());
    if (bytes <= espClearChunkBytes) {
        context.addAutoclearBuffer(buffer);
        return;
    }
    auto& cuda = static_cast<CudaContext&>(context);
    const CUdeviceptr base = cuda.unwrap(buffer).getDevicePointer();
    for (std::size_t offset = 0; offset < bytes; offset += espClearChunkBytes) {
        const int count = static_cast<int>(std::min(espClearChunkBytes, bytes-offset));
        cuda.addAutoclearBuffer(base+offset, count);
    }
}

// Get how much data, in bytes, a sequence of kernels should process at a time so
// that it stays in the L2 cache, or 0 if this is not faster.  GPUs with HBM have
// a memory bus of at least 1024 bits.
inline double getEspCacheBlockSize(ComputeContext& context) {
    auto& cuda = static_cast<CudaContext&>(context);
    int memoryBusWidth;
    const CUresult result = cuDeviceGetAttribute(&memoryBusWidth, CU_DEVICE_ATTRIBUTE_GLOBAL_MEMORY_BUS_WIDTH, cuda.getDevice());
    if (result != CUDA_SUCCESS)
        throw OpenMMException("Error querying the memory bus width: "+cuda.getErrorString(result));
    return (memoryBusWidth >= 1024 ? 0 : 48*1024*1024);
}

} // namespace OpenMM
