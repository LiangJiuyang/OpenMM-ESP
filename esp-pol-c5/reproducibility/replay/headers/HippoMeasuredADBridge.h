#ifndef HIPPO_MEASURED_AD_BRIDGE_H
#define HIPPO_MEASURED_AD_BRIDGE_H
#include <stddef.h>
#include <stdint.h>
// Private experimental ABI. Only the Coulomb spreading window may change.
// All arrays are GPU-layout FP32, lane-major descending polynomial powers.
// Derivative arrays must be recursive FP32 derivatives of the base array.
struct HippoMeasuredADWindow {
    uint32_t abi_version; // exactly 1
    uint32_t struct_size;
    int32_t support;
    int32_t mesh; // cubic mesh, fixed for the lifetime of a Context
    int32_t counts[4]; // coefficients per lane, degree+1 through degree-2
    double window_bandwidth;
    const float* coefficients[4];
    const float* inverse_moduli; // mesh entries; same array for X/Y/Z
    const char* candidate_id;
};
// Return 0 on success. evidence is null-terminated JSON, including actual GPU
// readback hashes. Nonzero means the Context must not be used again.
extern "C" int hippo_measured_ad_update(void* context, const HippoMeasuredADWindow* window,
                                       char* evidence, size_t capacity);
typedef int (*HippoMeasuredADUpdateFunction)(void*, const HippoMeasuredADWindow*, char*, size_t);
#endif
