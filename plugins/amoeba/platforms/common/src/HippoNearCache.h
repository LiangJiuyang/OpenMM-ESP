#ifndef HIPPO_NEAR_CACHE_H
#define HIPPO_NEAR_CACHE_H

#include <cstdlib>
#include <stdexcept>
#include <string>

// Portable cache policy and JSON evidence. CUDA driver calls belong to the CUDA
// platform implementation, under its existing ContextSelector.
namespace hippoNearCache {

struct PolicyResult {
    std::string requested;
    int before;
    int after;
    bool changed;
};

// Values verified against CUDA 12.5's CUfunc_cache enum. The -1 sentinel means
// preserve the current value; it deliberately does not mean PREFER_NONE (0).
inline int parsePolicy(const std::string& policy) {
    if (policy == "default")
        return -1;
    if (policy == "shared")
        return 1;
    if (policy == "l1")
        return 2;
    if (policy == "equal")
        return 3;
    throw std::invalid_argument(
        "OPENMM_HIPPO_NEAR_CACHE must be exactly default, shared, l1, or equal");
}

// Driver contract: get(int&) and set(int) return 0 on success, otherwise the
// CUDA error code. Dependency injection keeps the policy logic CPU-testable.
template <class Driver>
PolicyResult applyPolicy(const std::string& policy, Driver& driver) {
    const int target = parsePolicy(policy);
    int before = -1;
    const int getStatus = driver.get(before);
    if (getStatus != 0)
        throw std::runtime_error(
            "cuCtxGetCacheConfig failed before policy selection with CUDA error code " +
            std::to_string(getStatus) +
            "; the caller must supply an existing active CUDA Context");
    if (target == -1 || target == before)
        return {policy, before, before, false};

    const int setStatus = driver.set(target);
    if (setStatus != 0)
        throw std::runtime_error(
            "cuCtxSetCacheConfig failed for policy " + policy +
            " with CUDA error code " + std::to_string(setStatus));
    int after = -1;
    const int readbackStatus = driver.get(after);
    if (readbackStatus != 0)
        throw std::runtime_error(
            "cuCtxGetCacheConfig readback failed for policy " + policy +
            " with CUDA error code " + std::to_string(readbackStatus));
    // A device whose L1 cache and shared memory have fixed sizes ignores the preference and always reports
    // CU_FUNC_CACHE_PREFER_NONE (0).  The preference affects only the speed, so this is not an error.
    if (after != target && after != 0)
        throw std::runtime_error(
            "cuCtxGetCacheConfig readback mismatch for policy " + policy +
            ": expected " + std::to_string(target) +
            ", observed " + std::to_string(after));
    return {policy, before, after, before != after};
}

namespace detail {

inline std::string quoteJson(const std::string& value) {
    static constexpr char hex[] = "0123456789abcdef";
    std::string quoted = "\"";
    for (unsigned char c : value) {
        switch (c) {
            case '"': quoted += "\\\""; break;
            case '\\': quoted += "\\\\"; break;
            case '\b': quoted += "\\b"; break;
            case '\f': quoted += "\\f"; break;
            case '\n': quoted += "\\n"; break;
            case '\r': quoted += "\\r"; break;
            case '\t': quoted += "\\t"; break;
            default:
                if (c < 0x20) {
                    quoted += "\\u00";
                    quoted += hex[c >> 4];
                    quoted += hex[c & 0x0f];
                } else {
                    quoted += static_cast<char>(c);
                }
        }
    }
    quoted += '"';
    return quoted;
}

} // namespace detail

inline std::string encode(const PolicyResult& result) {
    return "{\"requested\":" + detail::quoteJson(result.requested) +
           ",\"before\":" + std::to_string(result.before) +
           ",\"after\":" + std::to_string(result.after) +
           ",\"changed\":" + (result.changed ? "true" : "false") + "}";
}

// Print the coefficient files, meshes and table checks of the C3 configuration to stderr.
inline bool reportSettings() {
    return std::getenv("OPENMM_HIPPO_REPORT") != nullptr;
}

// Read and validate before a platform driver is touched.
inline std::string policyFromEnvironment() {
    const char* value=std::getenv("OPENMM_HIPPO_NEAR_CACHE");
    const std::string policy=value==nullptr?"default":value;
    parsePolicy(policy);
    return policy;
}

} // namespace hippoNearCache
#endif // HIPPO_NEAR_CACHE_H
