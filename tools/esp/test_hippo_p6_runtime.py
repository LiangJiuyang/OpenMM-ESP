#!/usr/bin/env python3
"""Portable near runtime lifecycle and integration contracts; no GPU execution."""
from pathlib import Path
import os
import shlex
import subprocess
import tempfile
import textwrap
import unittest
ROOT=Path(__file__).resolve().parents[2]
COMMON=ROOT / "plugins/amoeba/platforms/common/src"
COMPILER=shlex.split(os.environ.get("CXX","c++"))

class RuntimeContracts(unittest.TestCase):
    def common(self): return (COMMON / "HippoCommonKernels.cpp").read_text()
    def test_portable_typed_cache_calls_are_in_cuda_selector(self):
        policy=(COMMON / "HippoNearCache.h").read_text()
        self.assertNotIn("dlfcn",policy)
        self.assertNotIn("dlopen",policy)
        self.assertNotIn("cuCtx",self.common())
        source=(ROOT / "plugins/amoeba/platforms/cuda/src/AmoebaCudaKernels.cpp").read_text()
        init=source.split("void CudaCalcHippoNonbondedForceKernel::initialize(",1)[1].split("void CudaCalcHippoNonbondedForceKernel::sortGridIndex",1)[0]
        self.assertIn("hippoNearCache::applyPolicy",init)
        self.assertLess(init.index("ContextSelector selector(cc);"),init.index("hippoNearCache::applyPolicy"))
        self.assertIn("cuCtxGetCacheConfig",source)
        self.assertIn("cuCtxSetCacheConfig",source)
    def test_narrow_lifecycle_and_mutual_only_bindings(self):
        source=self.common()
        init=source.split("::initialize(const System&",1)[1].split("::initializeReciprocalSpace(",1)[0]
        self.assertIn("hippoNearRuntime::stage(cc, hippoNearEnabled, hippoDirectTablePoints, directTables[1], directTables[2])",init)
        self.assertGreater(init.index("hippoNearRuntime::publish(this, hippoNearStaged);"),init.index("fieldThreadBlockSize = max(32,"))
        destructor=source.split("::~CommonCalcHippoNonbondedForceKernel() {",1)[1].split("\n}",1)[0]
        self.assertLess(destructor.index("hippoNearRuntime::release(this);"),destructor.index("hippoC3::release(this);"))
        field=source.split("::createFieldKernel(",1)[1].split("\ndouble CommonCalcHippo",1)[0]
        self.assertIn("hippoNearPack::select(",field)
        self.assertIn("kernel->addArg(hippoNearNarrow ? hippoNearState->table : hippoEspBn0123ScaleTable);",field)
        self.assertIn("exceptionKernel->addArg(hippoNearNarrow ? hippoNearState->table : hippoEspBn0123ScaleTable);",field)
        self.assertEqual(source.count("hippoEspBn0123ScaleTable.upload(packedTable);"),1)
    def test_h7_upload_uses_full_array_sizes_and_compilation_coordinate(self):
        source=self.common()
        for name in ("spread_coeffs","spread_der_coeffs","spread_der2_coeffs","spread_der3_coeffs"):
            self.assertIn("hippoEspCoeffs."+name+".size(), elementSize",source)
        self.assertIn('pmeDefines["HIPPO_C3_SUBCELLS"]',source)
        self.assertIn("HIPPO_C3_SUBCELL_BUFFERS",source)
        self.assertIn("std::memcmp",source)

    def test_fake_arrays_cover_disabled_exact_readback_failures_and_registry(self):
        self.assertTrue((COMMON / "HippoNearRuntime.h").is_file())
        fake_header = r"""
#pragma once
#include <cstring>
#include <stdexcept>
#include <string>
#include <vector>
namespace OpenMM {
struct ComputeContext {};
class ComputeArray {
public:
    static int live, allocations, failure;
    static bool corrupt;
    bool initialized = false;
    std::vector<unsigned char> bytes;
    ~ComputeArray() { if (initialized) --live; }
    template <class T> void initialize(ComputeContext&, size_t n, const std::string&) {
        if (failure == 1) throw std::runtime_error("fake initialize failure");
        bytes.resize(n*sizeof(T)); initialized = true; ++live; ++allocations;
    }
    template <class T> void upload(const std::vector<T>& v, bool convert) {
        if (convert) throw std::runtime_error("conversion forbidden");
        if (failure == 2) throw std::runtime_error("fake upload failure");
        if (v.size()*sizeof(T) != bytes.size()) throw std::runtime_error("wrong upload size");
        std::memcpy(bytes.data(), v.data(), bytes.size());
    }
    template <class T> void download(std::vector<T>& v, bool convert) const {
        if (convert) throw std::runtime_error("conversion forbidden");
        if (failure == 3) throw std::runtime_error("fake download failure");
        v.resize(bytes.size()/sizeof(T)); std::memcpy(v.data(), bytes.data(), bytes.size());
        if (corrupt && !v.empty()) reinterpret_cast<unsigned char*>(v.data())[0] ^= 1;
    }
};
int ComputeArray::live = 0;
int ComputeArray::allocations = 0;
int ComputeArray::failure = 0;
bool ComputeArray::corrupt = false;
}
"""
        cpp = r"""
#include "HippoNearRuntime.h"
#include "CommonAmoebaKernelSources.h"
#include <iostream>
void check(bool b) { if (!b) throw std::runtime_error("fake-array contract failed"); }
template <class F> void throws(F f) {
    try { f(); } catch (const std::exception&) { return; }
    throw std::runtime_error("expected failure was accepted");
}
int main() {
    using namespace hippoNearRuntime;
    using OpenMM::ComputeArray;
    check(!parseNarrow(NULL) && !parseNarrow("0") && parseNarrow("1"));
    for (const char* value : {"", "yes", " 1", "1 ", "01", "true"}) throws([&] { parseNarrow(value); });
    check(!validate(false, false, false, false, false, 0));
    check(validate(true, true, true, true, true, 4096));
    throws([&] { validate(true, false, true, true, true, 4096); });
    throws([&] { validate(true, true, false, true, true, 4096); });
    throws([&] { validate(true, true, true, false, true, 4096); });
    throws([&] { validate(true, true, true, true, false, 4096); });
    throws([&] { validate(true, true, true, true, true, 4095); });
    const auto source = OpenMM::CommonAmoebaKernelSources::hippoComputeField;
    check(hippoNearPack::render(source, false) == source);
    const bool fixedNarrow = hippoNearPack::select(true, true, true,
            OpenMM::CommonAmoebaKernelSources::hippoFixedField);
    const bool mutualNarrow = hippoNearPack::select(true, true, true,
            OpenMM::CommonAmoebaKernelSources::hippoMutualField);
    check(!fixedNarrow && mutualNarrow);
    check(hippoNearPack::render(source, fixedNarrow) == source);
    const auto narrowSource = hippoNearPack::render(source, mutualNarrow);
    check(narrowSource != source);
    check(narrowSource.find("lookupEspScaleBn12(real r, GLOBAL const float2*") != std::string::npos);
    const auto helper = source.find("DEVICE void lookupEspScaleBn123(");
    const auto helperEnd = source.find("\n}\n", helper);
    check(helper != std::string::npos && helperEnd != std::string::npos);
    check(narrowSource.find(source.substr(helper, helperEnd+3-helper)) != std::string::npos);
    OpenMM::ComputeContext cc;
    std::vector<float> one(4100), two(4100);
    for (int i = 0; i < 4100; ++i) { one[i] = float(i)+0.25f; two[i] = -float(i)-0.5f; }
    one[0] = -0.0f;
    check(!stage(cc, false, 0, {}, {}));
    check(ComputeArray::allocations == 0 && ComputeArray::live == 0);
    auto state = stage(cc, true, 4096, one, two);
    check(state && ComputeArray::live == 1 && ComputeArray::allocations == 1);
    check(state->hostHash == state->gpuHash && state->rows == 4100);
    std::vector<hippoNearPack::Pair> actual;
    state->table.download(actual, false);
    for (size_t i=0; i<actual.size(); ++i) {
        check(std::memcmp(&actual[i].x, &one[i], sizeof(float)) == 0);
        check(std::memcmp(&actual[i].y, &two[i], sizeof(float)) == 0);
    }
    check(fingerprint(std::vector<hippoNearPack::Pair>{{1.0f, -0.0f}}) == "fnv1a64:0979a9ee2da1bb98");
    int owner = 0;
    check(!get(&owner));
    publish(&owner, state);
    check(get(&owner) == state);
    throws([&] { publish(&owner, state); });
    throws([&] { publish(NULL, state); });
    state.reset();
    release(&owner);
    check(!get(&owner) && ComputeArray::live == 0);
    release(&owner);
    publish(&owner, {});
    check(!get(&owner));
    for (int failure = 1; failure <= 3; ++failure) {
        ComputeArray::failure = failure;
        throws([&] { stage(cc, true, 4096, one, two); });
        check(ComputeArray::live == 0 && !get(&owner));
    }
    ComputeArray::failure = 0;
    ComputeArray::corrupt = true;
    throws([&] { stage(cc, true, 4096, one, two); });
    check(ComputeArray::live == 0 && !get(&owner));
    ComputeArray::corrupt = false;
    throws([&] { stage(cc, true, 4095, one, two); });
    one.pop_back();
    throws([&] { stage(cc, true, 4096, one, two); });
    check(ComputeArray::live == 0);
    const auto disabled = evidence({}, 4096);
    check(disabled.find("\"enabled\":false") != std::string::npos);
    check(disabled.find("\"readback_exact\":null") != std::string::npos);
    std::cout << "fake-array runtime contracts passed\n";
}
"""
        with tempfile.TemporaryDirectory(prefix="near-runtime-fake-") as temporary:
            temporary = Path(temporary)
            header = temporary / "openmm/common/ComputeArray.h"
            header.parent.mkdir(parents=True)
            header.write_text(textwrap.dedent(fake_header))
            test = temporary / "test.cpp"
            test.write_text(textwrap.dedent(cpp))
            executable = temporary / "test"
            embedded_header = temporary
            shader_names = ("hippoComputeField", "hippoFixedField", "hippoMutualField")
            (temporary / "CommonAmoebaKernelSources.h").write_text(
                "#include <string>\nnamespace OpenMM { struct CommonAmoebaKernelSources {\n"+
                "".join('static const std::string '+name+';\n' for name in shader_names)+"};}\n"+
                "".join('const std::string OpenMM::CommonAmoebaKernelSources::'+name+'=R"KERNEL('+
                        (COMMON / "kernels" / (name+".cc")).read_text()+')KERNEL";\n'
                        for name in shader_names))
            command = COMPILER+["-std=c++17", "-O2", "-Wall", "-Wextra", "-Werror", "-pthread",
                       "-I" + str(temporary), "-I" + str(COMMON),
                       str(test), "-o", str(executable)]
            result = subprocess.run(command, capture_output=True, text=True, timeout=120)
            self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
            result = subprocess.run([str(executable)], capture_output=True, text=True, timeout=20)
            self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
            self.assertIn("fake-array runtime contracts passed", result.stdout)


if __name__ == "__main__": unittest.main(verbosity=2)
