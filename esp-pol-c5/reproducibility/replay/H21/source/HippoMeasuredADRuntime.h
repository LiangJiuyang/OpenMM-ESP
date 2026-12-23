#ifndef HIPPO_MEASURED_AD_RUNTIME_H
#define HIPPO_MEASURED_AD_RUNTIME_H
#include "HippoMeasuredADBridge.h"
#include <array>
#include <cmath>
#include <cstring>
#include <cstdint>
#include <functional>
#include <iomanip>
#include <limits>
#include <locale>
#include <map>
#include <mutex>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>

// Private host validation and lifetime registry. No OpenMM public class changes.
namespace hippoMeasuredAD {
struct Shape {
    int support, mesh;
    std::array<int, 4> counts;
    Shape(int support, int mesh, const int* sizes) : support(support), mesh(mesh) {
        for (int d = 0; d < 4; ++d) counts[d] = sizes[d];
    }
};
struct Snapshot {
    int support, mesh;
    std::array<int, 4> counts;
    double bandwidth;
    std::string candidate;
    std::vector<float> coefficients[4], inverse;
};
struct Readback {
    std::array<std::string, 7> hashes;
    std::string combined;
};
inline std::string quote(const std::string& value) {
    std::ostringstream out;
    out << '"';
    for (unsigned char c : value) {
        if (c == '"' || c == '\\') out << '\\' << c;
        else if (c < 32 || c >= 127) out << "\\u" << std::hex << std::setw(4) << std::setfill('0') << int(c);
        else out << c;
    }
    out << '"';
    return out.str();
}
inline Snapshot validate(const HippoMeasuredADWindow* window, const Shape& shape) {
    if (!window) throw std::runtime_error("window is null");
    if (window->abi_version != 1 || window->struct_size != sizeof(HippoMeasuredADWindow))
        throw std::runtime_error("unsupported window ABI version or struct size");
    if (shape.support < 5 || shape.support > 7 || shape.mesh < 1 || shape.mesh > 162 ||
            window->support != shape.support || window->mesh != shape.mesh)
        throw std::runtime_error("P and cubic mesh must match the existing Context");
    if (!std::isfinite(window->window_bandwidth) || window->window_bandwidth < 8 || window->window_bandwidth > 16)
        throw std::runtime_error("window bandwidth must be finite in [8,16]");
    if (!window->candidate_id) throw std::runtime_error("candidate ID is null");
    size_t length = 0;
    while (length <= 256 && window->candidate_id[length]) ++length;
    if (!length || length > 256) throw std::runtime_error("candidate ID length must be 1..256");
    Snapshot result;
    result.support = shape.support; result.mesh = shape.mesh; result.counts = shape.counts;
    result.bandwidth = window->window_bandwidth;
    result.candidate.assign(window->candidate_id, length);
    for (int d = 0; d < 4; ++d) {
        const int count = window->counts[d];
        if (count != shape.counts[d] || count < 1 || count > 64 ||
                (d && count != shape.counts[d-1]-1) || !window->coefficients[d])
            throw std::runtime_error("coefficient counts must match the existing lane-major arrays");
        result.coefficients[d].assign(window->coefficients[d], window->coefficients[d]+shape.support*count);
        for (float value : result.coefficients[d])
            if (!std::isfinite(value)) throw std::runtime_error("coefficient contains a nonfinite FP32 value");
        if (d) {
            const int previous = shape.counts[d-1];
            for (int lane = 0; lane < shape.support; ++lane)
                for (int j = 0; j < count; ++j) {
                    const float expected = static_cast<float>((previous-1-j)*result.coefficients[d-1][lane*previous+j]);
                    if (result.coefficients[d][lane*count+j] != expected)
                        throw std::runtime_error("derivatives must be recursively derived from stored FP32 coefficients");
                }
        }
    }
    if (!window->inverse_moduli) throw std::runtime_error("inverse moduli pointer is null");
    result.inverse.assign(window->inverse_moduli, window->inverse_moduli+shape.mesh);
    for (float value : result.inverse)
        if (!std::isfinite(value) || value <= 0) throw std::runtime_error("inverse moduli must be positive finite FP32 values");
    return result;
}
inline void hashFloats(std::uint64_t& hash, const std::vector<float>& values) {
    static_assert(sizeof(float) == 4 && std::numeric_limits<float>::is_iec559, "bridge requires IEEE754 FP32");
    for (float value : values) {
        std::uint32_t bits;
        std::memcpy(&bits, &value, sizeof(bits));
        for (int b = 0; b < 4; ++b) { hash ^= (bits >> (8*b)) & 255; hash *= 1099511628211ULL; }
    }
}
inline std::string hashString(std::uint64_t hash) {
    std::ostringstream out;
    out << "fnv1a64:" << std::hex << std::setw(16) << std::setfill('0') << hash;
    return out.str();
}
inline std::string successEvidence(const Snapshot& window, std::uint64_t generation, const Readback& readback) {
    static const char* names[7] = {"spread", "d1", "d2", "d3", "inverse_moduli_x", "inverse_moduli_y", "inverse_moduli_z"};
    std::ostringstream out;
    out.imbue(std::locale::classic()); out << std::setprecision(17);
    out << "{\"status\":\"ok\",\"abi_version\":1,\"candidate_id\":" << quote(window.candidate)
        << ",\"generation\":" << generation << ",\"P_charge\":" << window.support << ",\"mesh\":" << window.mesh
        << ",\"window_bandwidth\":" << window.bandwidth << ",\"counts\":[";
    for (int d = 0; d < 4; ++d) { if (d) out << ','; out << window.counts[d]; }
    out << "],\"readback_exact\":true,\"gpu_buffer_fingerprints\":{";
    for (int d = 0; d < 7; ++d) { if (d) out << ','; out << quote(names[d]) << ':' << quote(readback.hashes[d]); }
    out << "},\"actual_gpu_buffers_fnv\":" << quote(readback.combined)
        << ",\"buffer_fingerprint_encoding\":\"FNV1a64 canonical little-endian IEEE754 readback bytes; order spread,d1,d2,d3,inv_x,inv_y,inv_z\""
        << ",\"updated_buffers\":[\"spread\",\"d1\",\"d2\",\"d3\",\"inverse_moduli_x\",\"inverse_moduli_y\",\"inverse_moduli_z\"]"
        << ",\"frozen_components\":[\"scalar_split\",\"native_near_4096\",\"fourier\",\"self\",\"D6\"]"
        << ",\"initial_c3_config_is_live_evidence\":false}";
    return out.str();
}
struct Entry {
    const void* kernel;
    Shape shape;
    std::function<Readback(const Snapshot&, std::uint64_t)> upload;
    std::uint64_t generation;
    bool poisoned;
    Entry(const void* kernel, const Shape& shape, const std::function<Readback(const Snapshot&, std::uint64_t)>& upload)
        : kernel(kernel), shape(shape), upload(upload), generation(0), poisoned(false) {}
};
inline std::map<void*, Entry>& registry() { static std::map<void*, Entry> value; return value; }
inline std::mutex& mutex() { static std::mutex value; return value; }
inline void registerKernel(void* owner, const void* kernel, const Shape& shape,
        const std::function<Readback(const Snapshot&, std::uint64_t)>& upload) {
    std::lock_guard<std::mutex> lock(mutex());
    if (!owner || !kernel || !upload || registry().count(owner))
        throw std::runtime_error("HIPPO measured AD requires exactly one registered kernel per Context");
    registry().emplace(owner, Entry(kernel, shape, upload));
}
inline void release(const void* kernel) {
    // The lock is held through callbacks, so destruction waits for an active update.
    std::lock_guard<std::mutex> lock(mutex());
    for (auto it = registry().begin(); it != registry().end(); )
        if (it->second.kernel == kernel) it = registry().erase(it); else ++it;
}
inline void assertUsable(const void* kernel) {
    std::lock_guard<std::mutex> lock(mutex());
    for (const auto& item : registry())
        if (item.second.kernel == kernel && item.second.poisoned)
            throw std::runtime_error("HIPPO measured AD Context is unusable after a failed update; destroy it");
}
inline bool writeEvidence(char* destination, size_t capacity, const std::string& value) {
    if (!destination || capacity < value.size()+1) {
        if (destination && capacity >= 3) std::memcpy(destination, "{}", 3);
        else if (destination && capacity) destination[0] = 0;
        return false;
    }
    std::memcpy(destination, value.c_str(), value.size()+1);
    return true;
}
inline int update(void* owner, const HippoMeasuredADWindow* window, char* evidence, size_t capacity) {
    std::lock_guard<std::mutex> lock(mutex());
    auto found = registry().find(owner);
    try {
        if (!evidence || capacity < 3) throw std::runtime_error("evidence output buffer is missing or too small");
        if (found == registry().end()) throw std::runtime_error("Context has no enabled private measured AD kernel");
        Entry& entry = found->second;
        if (entry.poisoned) throw std::runtime_error("Context is unusable after a failed update; destroy it");
        const Snapshot copied = validate(window, entry.shape);
        if (entry.generation == std::numeric_limits<std::uint64_t>::max()) throw std::runtime_error("generation overflow");
        Readback sizing;
        sizing.hashes.fill("fnv1a64:0000000000000000"); sizing.combined = sizing.hashes[0];
        if (successEvidence(copied, entry.generation+1, sizing).size()+1 > capacity)
            throw std::runtime_error("evidence output buffer is too small for full readback evidence");
        const Readback readback = entry.upload(copied, entry.generation+1);
        const std::string json = successEvidence(copied, entry.generation+1, readback);
        if (!writeEvidence(evidence, capacity, json)) throw std::runtime_error("readback evidence exceeds output buffer");
        ++entry.generation;
        return 0;
    } catch (const std::exception& error) {
        if (found != registry().end()) found->second.poisoned = true;
        const std::string json = "{\"status\":\"error\",\"context_unusable\":true,\"message\":"+quote(error.what())+"}";
        writeEvidence(evidence, capacity, json);
        return 1;
    } catch (...) {
        if (found != registry().end()) found->second.poisoned = true;
        writeEvidence(evidence, capacity, "{\"status\":\"error\",\"context_unusable\":true,\"message\":\"unknown bridge failure\"}");
        return 2;
    }
}
} // namespace hippoMeasuredAD
#endif
