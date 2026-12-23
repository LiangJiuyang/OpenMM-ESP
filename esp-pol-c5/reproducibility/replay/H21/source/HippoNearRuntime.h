#ifndef HIPPO_NEAR_RUNTIME_H
#define HIPPO_NEAR_RUNTIME_H

#include "near_cache.h"
#include "near_pack.h"
#include "openmm/common/ComputeArray.h"
#include <cstdint>
#include <cstring>
#include <iomanip>
#include <limits>
#include <locale>
#include <map>
#include <memory>
#include <mutex>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>

// Private owner registry: no additions to the ABI-frozen OpenMM kernel class.
// States remain local to initialize() until all its work has succeeded. Owners
// explicitly release committed states before their ComputeContext is destroyed.
namespace hippoNearRuntime {

inline bool parseNarrow(const char* value) {
    if (value == NULL || std::string(value) == "0")
        return false;
    if (std::string(value) == "1")
        return true;
    throw std::invalid_argument("OPENMM_HIPPO_NEAR_NARROW must be unset, 0, or 1");
}

inline bool validate(bool enabled, bool esp, bool c3Table, bool mixed,
                     bool packed, int directPoints) {
    if (enabled && (!esp || !c3Table || !mixed || !packed || directPoints != 4096))
        throw std::invalid_argument(
            "OPENMM_HIPPO_NEAR_NARROW=1 requires ESP, C3 table mode, mixed precision, "
            "the packed direct table, and exactly 4096 table points");
    return enabled;
}

inline bool narrowFromEnvironment(bool esp, bool c3Table, bool mixed,
                                  bool packed, int directPoints) {
    return validate(parseNarrow(std::getenv("OPENMM_HIPPO_NEAR_NARROW")),
                    esp, c3Table, mixed, packed, directPoints);
}

inline std::string fingerprint(const std::vector<hippoNearPack::Pair>& values) {
    static_assert(sizeof(float) == 4 && std::numeric_limits<float>::is_iec559,
                  "near table fingerprint requires IEEE754 FP32");
    std::uint64_t hash = 14695981039346656037ULL;
    for (const auto& value : values) {
        const float components[2] = {value.x, value.y};
        for (float component : components) {
            std::uint32_t bits;
            std::memcpy(&bits, &component, sizeof(bits));
            for (int byte = 0; byte < 4; ++byte) {
                hash ^= (bits >> (8*byte)) & 255;
                hash *= 1099511628211ULL;
            }
        }
    }
    std::ostringstream out;
    out.imbue(std::locale::classic());
    out << "fnv1a64:" << std::hex << std::setw(16) << std::setfill('0') << hash;
    return out.str();
}

struct State {
    OpenMM::ComputeArray table;
    std::string hostHash, gpuHash;
    size_t rows;
    bool verified;
    State() : rows(0), verified(false) {}
    State(const State&) = delete;
    State& operator=(const State&) = delete;
};

inline std::shared_ptr<State> stage(OpenMM::ComputeContext& cc, bool enabled,
        int directPoints, const std::vector<float>& bn1, const std::vector<float>& bn2) {
    if (!enabled)
        return std::shared_ptr<State>();
    if (directPoints != 4096 || bn1.size() != 4100 || bn2.size() != 4100)
        throw std::invalid_argument("narrow bn12 requires all 4100 stored rows of the 4096-point direct table");
    const auto packed = hippoNearPack::pack(bn1, bn2);
    std::shared_ptr<State> candidate(new State());
    candidate->table.initialize<hippoNearPack::Pair>(cc, packed.size(), "hippoEspNearBn12ScaleTable");
    candidate->table.upload(packed, false);
    std::vector<hippoNearPack::Pair> actual;
    candidate->table.download(actual, false);
    if (actual.size() != packed.size() ||
            std::memcmp(actual.data(), packed.data(), packed.size()*sizeof(hippoNearPack::Pair)) != 0)
        throw std::runtime_error("narrow bn12 GPU readback differs from the exact stored FP32 components");
    candidate->hostHash = fingerprint(packed);
    candidate->gpuHash = fingerprint(actual);
    if (candidate->hostHash != candidate->gpuHash)
        throw std::runtime_error("narrow bn12 GPU readback fingerprint mismatch");
    candidate->rows = packed.size();
    candidate->verified = true;
    return candidate;
}

inline std::map<const void*, std::shared_ptr<State> >& registry() {
    static std::map<const void*, std::shared_ptr<State> > value;
    return value;
}
inline std::mutex& registryMutex() {
    static std::mutex value;
    return value;
}

inline void publish(const void* owner, const std::shared_ptr<State>& state) {
    if (!state)
        return;
    if (owner == NULL || !state->verified || state->rows != 4100 ||
            state->hostHash != state->gpuHash)
        throw std::runtime_error("cannot publish an unverified or ownerless narrow bn12 table");
    std::lock_guard<std::mutex> lock(registryMutex());
    if (!registry().emplace(owner, state).second)
        throw std::runtime_error("narrow bn12 owner is already registered");
}

inline std::shared_ptr<State> get(const void* owner) {
    std::lock_guard<std::mutex> lock(registryMutex());
    const auto found = registry().find(owner);
    return found == registry().end() ? std::shared_ptr<State>() : found->second;
}

inline void release(const void* owner) {
    std::shared_ptr<State> retired;
    {
        std::lock_guard<std::mutex> lock(registryMutex());
        const auto found = registry().find(owner);
        if (found != registry().end()) {
            retired.swap(found->second);
            registry().erase(found);
        }
    }
    // Destroy outside the registry lock. ComputeArray owns the platform buffer;
    // its CUDA implementation selects the still-live Context while freeing it.
}

inline std::string evidence(const std::shared_ptr<State>& state, int directPoints) {
    if (!state)
        return "{\"enabled\":false,\"table_points\":" + std::to_string(directPoints) +
            ",\"rows\":0,\"element_bytes\":8,\"payload_bytes\":0,\"readback_exact\":null,"
            "\"host_fnv1a64\":null,\"gpu_fnv1a64\":null}";
    if (!state->verified)
        throw std::runtime_error("narrow bn12 evidence requested before readback verification");
    return "{\"enabled\":true,\"table_points\":" + std::to_string(directPoints) +
        ",\"rows\":" + std::to_string(state->rows) +
        ",\"element_bytes\":8,\"payload_bytes\":" +
        std::to_string(state->rows*sizeof(hippoNearPack::Pair)) +
        ",\"readback_exact\":true,\"host_fnv1a64\":\"" + state->hostHash +
        "\",\"gpu_fnv1a64\":\"" + state->gpuHash + "\"}";
}

} // namespace hippoNearRuntime
#endif // HIPPO_NEAR_RUNTIME_H
