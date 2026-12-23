#ifndef HIPPO_NEAR_CACHE_H
#define HIPPO_NEAR_CACHE_H

#include <cstdlib>
#include <dlfcn.h>
#include <stdexcept>
#include <string>

// A Linux host-side cache-policy experiment. Calling configureFromEnvironment()
// requires the caller's existing CUDA Context to be current on this thread.
// This header performs no work at load time and never initializes CUDA, creates
// a Context, allocates GPU storage, or changes numerical kernel parameters.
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
    if (after != target)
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

class CudaLibrary {
public:
    CudaLibrary() : handle_(dlopen("libcuda.so.1", RTLD_NOW | RTLD_LOCAL)) {
        if (handle_ == nullptr) {
            const char* error = dlerror();
            throw std::runtime_error(
                std::string("HIPPO near-cache: dlopen(libcuda.so.1) failed: ") +
                (error == nullptr ? "unknown dynamic-loader error" : error));
        }
    }

    ~CudaLibrary() noexcept {
        if (handle_ != nullptr)
            dlclose(handle_);
    }

    CudaLibrary(const CudaLibrary&) = delete;
    CudaLibrary& operator=(const CudaLibrary&) = delete;

    template <class Function>
    Function symbol(const char* name) const {
        dlerror();
        void* address = dlsym(handle_, name);
        const char* error = dlerror();
        if (error != nullptr || address == nullptr)
            throw std::runtime_error(
                std::string("HIPPO near-cache: dlsym(") + name + ") failed: " +
                (error == nullptr ? "null symbol address" : error));
        // POSIX permits converting a dlsym result to the function's pointer type.
        return reinterpret_cast<Function>(address);
    }

private:
    void* handle_;
};

class CudaDriver {
public:
    CudaDriver()
        : library_(),
          get_(library_.symbol<Get>("cuCtxGetCacheConfig")),
          set_(library_.symbol<Set>("cuCtxSetCacheConfig")) {
    }

    int get(int& value) const { return get_(&value); }
    int set(int value) const { return set_(value); }

private:
    // CUDA's Linux driver ABI uses a 32-bit enum/result for these entry points;
    // no CUDA headers or driver link dependency are needed for CPU-only tests.
    using Get = int (*)(int*);
    using Set = int (*)(int);
    CudaLibrary library_;
    Get get_;
    Set set_;
};

} // namespace detail

inline std::string encode(const PolicyResult& result) {
    return "{\"requested\":" + detail::quoteJson(result.requested) +
           ",\"before\":" + std::to_string(result.before) +
           ",\"after\":" + std::to_string(result.after) +
           ",\"changed\":" + (result.changed ? "true" : "false") + "}";
}

// Call only while the caller's ContextSelector is active. Reading policy before
// loading the driver rejects malformed environment values without driver access.
// The library reference is RAII-owned, including on symbol-resolution or CUDA
// errors. Logging is explicit through encode(); this function prints nothing.
inline PolicyResult configureFromEnvironment() {
    const char* environment = std::getenv("OPENMM_HIPPO_NEAR_CACHE");
    const std::string policy = environment == nullptr ? "default" : environment;
    parsePolicy(policy);
    detail::CudaDriver driver;
    return applyPolicy(policy, driver);
}

} // namespace hippoNearCache

#endif // HIPPO_NEAR_CACHE_H
