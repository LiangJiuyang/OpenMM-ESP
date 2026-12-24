// CPU-only contract tests: this executable never calls a real CUDA driver.
#include "HippoNearCache.h"
#include <functional>
#include <iostream>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

namespace {
void require(bool condition, const char* message) {
    if (!condition)
        throw std::runtime_error(message);
}

struct FakeDriver {
    int current = 0;
    int gets = 0;
    int sets = 0;
    int requested = -1;
    int getError = 0;
    int failGetCall = 0;
    int setError = 0;
    bool ignoreSet = false;

    int get(int& value) {
        ++gets;
        if (getError != 0 && (failGetCall == 0 || gets == failGetCall))
            return getError;
        value = current;
        return 0;
    }
    int set(int value) {
        ++sets;
        requested = value;
        if (setError != 0)
            return setError;
        if (!ignoreSet)
            current = value;
        return 0;
    }
};

template <class Exception, class Operation>
std::string expectException(Operation operation) {
    try {
        operation();
    } catch (const Exception& error) {
        return error.what();
    }
    throw std::runtime_error("expected exception was not thrown");
}

void parsingRecognizesExactPolicyNames() {
    require(hippoNearCache::parsePolicy("default") == -1, "default must mean preserve");
    require(hippoNearCache::parsePolicy("shared") == 1, "shared CUDA enum mismatch");
    require(hippoNearCache::parsePolicy("l1") == 2, "l1 CUDA enum mismatch");
    require(hippoNearCache::parsePolicy("equal") == 3, "equal CUDA enum mismatch");
}

void parsingRejectsAliasesWhitespaceAndEmbeddedNull() {
    const std::vector<std::string> invalid = {
        "", "balanced", "Default", "Shared", "L1", "0", "1", "-1",
        " shared", "shared ", "l1\n", std::string("l1\0", 3)
    };
    for (const auto& policy : invalid) {
        const auto message = expectException<std::invalid_argument>([&] {
            hippoNearCache::parsePolicy(policy);
        });
        require(message.find("OPENMM_HIPPO_NEAR_CACHE") != std::string::npos,
                "invalid policy error must identify the environment variable");
    }
}

void defaultPreservesEveryExistingPolicyWithoutSetter() {
    for (int initial = 0; initial <= 3; ++initial) {
        FakeDriver driver;
        driver.current = initial;
        const auto result = hippoNearCache::applyPolicy("default", driver);
        require(result.requested == "default", "default requested label mismatch");
        require(result.before == initial && result.after == initial, "default changed state");
        require(!result.changed, "default must report unchanged");
        require(driver.gets == 1 && driver.sets == 0, "default must only query state");
    }
}

void explicitPoliciesSetAndVerifyTheRequestedValue() {
    const std::vector<std::pair<std::string, int>> policies = {
        {"shared", 1}, {"l1", 2}, {"equal", 3}
    };
    for (const auto& policy : policies) {
        FakeDriver driver;
        const auto result = hippoNearCache::applyPolicy(policy.first, driver);
        require(result.requested == policy.first, "requested policy label mismatch");
        require(result.before == 0 && result.after == policy.second, "wrong policy transition");
        require(result.changed, "successful transition must report changed");
        require(driver.gets == 2 && driver.sets == 1, "explicit policy needs set and readback");
        require(driver.requested == policy.second, "wrong enum sent to setter");
    }
}

void alreadyCorrectPolicyAvoidsRedundantSetter() {
    const std::vector<std::pair<std::string, int>> policies = {
        {"shared", 1}, {"l1", 2}, {"equal", 3}
    };
    for (const auto& policy : policies) {
        FakeDriver driver;
        driver.current = policy.second;
        const auto result = hippoNearCache::applyPolicy(policy.first, driver);
        require(result.before == policy.second && result.after == policy.second,
                "stable policy result mismatch");
        require(!result.changed && driver.sets == 0 && driver.gets == 1,
                "stable policy must not invoke setter");
    }
}

void invalidPolicyNeverTouchesDriver() {
    FakeDriver driver;
    expectException<std::invalid_argument>([&] {
        hippoNearCache::applyPolicy("L1", driver);
    });
    require(driver.gets == 0 && driver.sets == 0, "invalid input touched driver");
}

void initialGetFailureReportsOperationAndCode() {
    for (const auto& policy : {"default", "l1"}) {
        FakeDriver driver;
        driver.getError = 201;
        const auto message = expectException<std::runtime_error>([&] {
            hippoNearCache::applyPolicy(policy, driver);
        });
        require(message.find("cuCtxGetCacheConfig") != std::string::npos &&
                message.find("201") != std::string::npos, "get error lacks operation/code");
        require(driver.gets == 1 && driver.sets == 0, "failed initial get must prevent set");
    }
}

void setterFailurePreventsReadbackAndReportsCode() {
    FakeDriver driver;
    driver.setError = 999;
    const auto message = expectException<std::runtime_error>([&] {
        hippoNearCache::applyPolicy("l1", driver);
    });
    require(message.find("cuCtxSetCacheConfig") != std::string::npos &&
            message.find("999") != std::string::npos, "set error lacks operation/code");
    require(driver.gets == 1 && driver.sets == 1, "failed set must prevent readback");
}

void readbackFailureIsRejected() {
    FakeDriver driver;
    driver.getError = 42;
    driver.failGetCall = 2;
    const auto message = expectException<std::runtime_error>([&] {
        hippoNearCache::applyPolicy("equal", driver);
    });
    require(message.find("cuCtxGetCacheConfig") != std::string::npos &&
            message.find("readback") != std::string::npos &&
            message.find("42") != std::string::npos, "readback error lacks phase/code");
    require(driver.gets == 2 && driver.sets == 1, "readback failure call sequence mismatch");
}

void mismatchingReadbackIsRejected() {
    FakeDriver driver;
    driver.current = 1;
    driver.ignoreSet = true;
    const auto message = expectException<std::runtime_error>([&] {
        hippoNearCache::applyPolicy("l1", driver);
    });
    require(message.find("readback") != std::string::npos &&
            message.find("2") != std::string::npos &&
            message.find("1") != std::string::npos, "mismatch error lacks expected/actual");
    require(driver.gets == 2 && driver.sets == 1, "readback mismatch sequence mismatch");
}

void fixedCacheIgnoresThePreference() {
    FakeDriver driver;
    driver.current = 0;
    driver.ignoreSet = true;
    const auto result = hippoNearCache::applyPolicy("equal", driver);
    require(result.before == 0 && result.after == 0 && !result.changed, "a fixed cache must keep its configuration");
    require(driver.gets == 2 && driver.sets == 1, "fixed cache call sequence mismatch");
}

void encodingProducesStructuredJsonWithBoolean() {
    const hippoNearCache::PolicyResult result = {"l1", 1, 2, true};
    require(hippoNearCache::encode(result) ==
            "{\"requested\":\"l1\",\"before\":1,\"after\":2,\"changed\":true}",
            "policy JSON must encode names, integer states and boolean changed");
    const hippoNearCache::PolicyResult stable = {"default", 3, 3, false};
    require(hippoNearCache::encode(stable) ==
            "{\"requested\":\"default\",\"before\":3,\"after\":3,\"changed\":false}",
            "stable JSON must contain boolean false");
}

void encodingEscapesJsonStringCharacters() {
    hippoNearCache::PolicyResult result = {"\"\\\b\f\n\r\t", 0, 0, false};
    result.requested.push_back('\0');
    result.requested.push_back('\x01');
    require(hippoNearCache::encode(result) ==
            "{\"requested\":\"\\\"\\\\\\b\\f\\n\\r\\t\\u0000\\u0001\",\"before\":0,\"after\":0,\"changed\":false}",
            "policy JSON string escaping failed");
}
} // namespace

int main() {
    const std::vector<std::pair<const char*, std::function<void()>>> tests = {
        {"parsing recognizes exact policy names", parsingRecognizesExactPolicyNames},
        {"parsing rejects aliases/whitespace/null", parsingRejectsAliasesWhitespaceAndEmbeddedNull},
        {"default preserves policy without setter", defaultPreservesEveryExistingPolicyWithoutSetter},
        {"explicit policies set and verify", explicitPoliciesSetAndVerifyTheRequestedValue},
        {"already-correct policy avoids setter", alreadyCorrectPolicyAvoidsRedundantSetter},
        {"invalid policy never touches driver", invalidPolicyNeverTouchesDriver},
        {"initial get failure", initialGetFailureReportsOperationAndCode},
        {"setter failure", setterFailurePreventsReadbackAndReportsCode},
        {"readback failure", readbackFailureIsRejected},
        {"readback mismatch", mismatchingReadbackIsRejected},
        {"fixed cache", fixedCacheIgnoresThePreference},
        {"JSON encoding", encodingProducesStructuredJsonWithBoolean},
        {"JSON string escaping", encodingEscapesJsonStringCharacters}
    };
    int failures = 0;
    for (const auto& test : tests) {
        try {
            test.second();
            std::cout << "PASS " << test.first << '\n';
        } catch (const std::exception& error) {
            ++failures;
            std::cerr << "FAIL " << test.first << ": " << error.what() << '\n';
        }
    }
    std::cout << (tests.size()-failures) << '/' << tests.size() << " CPU tests passed\n";
    return failures == 0 ? 0 : 1;
}
