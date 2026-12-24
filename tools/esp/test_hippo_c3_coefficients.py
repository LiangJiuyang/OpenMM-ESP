#!/usr/bin/env python3
"""CPU regression for the explicit HIPPO C3/S6 configuration; no OpenMM or GPU.

The default portable CPU profile requires a C++17 compiler. The optional
validated-host profile requires GNU 13.3 on x86_64 and reproduces the historical
host table bytes; neither profile executes a GPU. --reference-source-dir
compares public and immutable snapshot helpers under the same compiler/flags.
All compiler products and source previews live in a temporary directory.
"""
import argparse
import hashlib
import json
import os
from pathlib import Path
import shlex
import subprocess
import tempfile

ROOT = Path(__file__).resolve().parents[2]
COMMON = Path("plugins/amoeba/platforms/common/src")
NATIVE_TABLE_KEYS = ("direct", "correction", "packed_bn0123")


def run(command, **kwargs):
    result = subprocess.run(command, capture_output=True, text=True, timeout=120, **kwargs)
    if result.returncode:
        raise AssertionError("Command failed: " + " ".join(map(str, command)) + "\n" + result.stdout + result.stderr)
    return result.stdout


def compiler_identity(compiler, env):
    macros = {}
    for line in run(compiler+["-dM", "-E", "-x", "c++", "-"], input="", env=env).splitlines():
        fields = line.split(maxsplit=2)
        if len(fields) == 3 and fields[0] == "#define":
            macros[fields[1]] = fields[2]
    if "__clang__" in macros:
        family = "Clang"
        version = ".".join(macros.get(key, "?") for key in ("__clang_major__", "__clang_minor__", "__clang_patchlevel__"))
    elif "__GNUC__" in macros:
        family = "GNU"
        version = ".".join(macros.get(key, "?") for key in ("__GNUC__", "__GNUC_MINOR__", "__GNUC_PATCHLEVEL__"))
    else:
        family, version = "unknown", "unknown"
    architecture = "x86_64" if "__x86_64__" in macros else "other"
    return dict(family=family, version=version, architecture=architecture)


def check_buffer_evidence(actual, manifest, profile, identity):
    expected_loaded = manifest["loaded_buffer_fingerprints"]
    assert set(actual) == set(expected_loaded) | set(NATIVE_TABLE_KEYS), "Unexpected probe evidence fields"
    loaded = {key: actual[key] for key in expected_loaded}
    assert loaded == expected_loaded, "Loaded coefficient-buffer bytes changed"
    native = {key: actual[key] for key in NATIVE_TABLE_KEYS}
    pinned = ("required_compiler_identity" in profile or identity in profile.get("reference_compiler_identities", []))
    if pinned:
        assert native == profile["generated_coulomb_table_fingerprints"], "Generated native table bytes differ for the selected compiler profile"
    return native, pinned


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source-dir", type=Path, default=ROOT)
    parser.add_argument("--reference-source-dir", type=Path)
    parser.add_argument("--staged-source-dir", type=Path)
    parser.add_argument("--compiler-profile", choices=("portable", "validated-host"), default="portable")
    args = parser.parse_args()
    root = args.source_dir.resolve()
    data = root/"tools/esp/hippo_c3/coefficients"
    files = [root/COMMON/"HippoC3Coefficients.h", root/COMMON/"HippoD6C3Coefficients.h",
             data/"coulomb-P7.txt", data/"dispersion-P5.txt", data/"manifest.json",
             root/"tools/esp/reproduce_hippo_c3.py"]
    for path in files:
        assert path.is_file(), "Missing public C3/S6 release artifact: " + str(path)
    manifest = json.loads((data/"manifest.json").read_text())
    assert manifest["format"] == "hippo-c3-s6-release-v2"
    profile = manifest["compiler_profiles"][args.compiler_profile]
    flags = profile["flags"]
    for name, evidence in manifest["math_header_provenance"]["headers"].items():
        assert hashlib.sha256((root/COMMON/name).read_bytes()).hexdigest() == evidence["release_sha256"], "Release math header changed: " + name
    # The original release hashes describe the frozen validation snapshot.
    # New damping policies change the integrated source text, including inactive branches.
    integrated_sources = manifest.get("integrated_sources", {})
    for name, expected in integrated_sources.get("raw_kernel_sha256", manifest["validated_raw_kernel_sha256"]).items():
        assert hashlib.sha256((root/COMMON/"kernels"/name).read_bytes()).hexdigest() == expected, "Validated source changed: "+name
    for name, expected in manifest["sha256"].items():
        assert hashlib.sha256((data/name).read_bytes()).hexdigest() == expected, "Artifact digest changed: " + name
    compiler = shlex.split(os.environ.get("CXX", "c++"))
    env = {k: v for k, v in os.environ.items() if not k.startswith("OPENMM_HIPPO_")}
    env.update(OMP_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1", MKL_NUM_THREADS="1")
    identity = compiler_identity(compiler, env)
    if "required_compiler_identity" in profile:
        assert identity == profile["required_compiler_identity"], ("validated-host profile requires the recorded compiler identity", profile["required_compiler_identity"], identity)
    with tempfile.TemporaryDirectory(prefix="hippo_c3_release_") as temporary:
        temporary = Path(temporary)
        run([os.sys.executable, str(root/"tools/esp/reproduce_hippo_c3.py"),
             "--output", str(temporary/"exported"), "--verify"], env=env)
        def probe(include, label, reference=False):
            executable = temporary/(label+"_probe")
            sources = temporary/label
            sources.mkdir()
            defines = ["-DHIPPO_C3_REFERENCE=1"] if reference else []
            run(compiler+flags+defines+["-I"+str(include), str(root/"tools/esp/hippo_c3/TestHippoC3Coefficients.cpp"),
                "-o", str(executable)], env=env)
            if not reference:
                mutations = [
                    ("coulomb", "P 7\n", "P 7\nP 7\n", "invalid scalar P"),
                    ("coulomb", "c_s 14.471", "c_s nan", "invalid scalar c_s"),
                    ("coulomb", "end\n", "end\ntrailing\n", "trailing fields"),
                    ("dispersion", "self_value ", "unknown_field ", "unknown field"),
                    ("dispersion", "end\n", "end\ntrailing\n", "trailing fields"),
                ]
                original = (data/"coulomb-P7.txt").read_text()
                overflowing = []
                for line in original.splitlines():
                    fields = line.split()
                    if fields and fields[0] in ("spread", "d1", "d2", "d3"):
                        fields[2:] = ["1e300"]*int(fields[1])
                        line = " ".join(fields)
                    overflowing.append(line)
                mutations.append(("coulomb", original, "\n".join(overflowing)+"\n",
                                  "window coefficient exceeds FP32 range"))
                overflowing_inv = []
                for line in original.splitlines():
                    fields = line.split()
                    if fields and fields[0] == "inv_moduli42":
                        fields[2:] = ["1e300"]*int(fields[1])
                        line = " ".join(fields)
                    overflowing_inv.append(line)
                mutations.append(("coulomb", original, "\n".join(overflowing_inv)+"\n",
                                  "inverse modulus exceeds storage precision"))
                for index, (channel, old, new, message) in enumerate(mutations):
                    original = data/("coulomb-P7.txt" if channel == "coulomb" else "dispersion-P5.txt")
                    text = original.read_text()
                    assert old in text
                    changed = temporary/("invalid-"+str(index)+".txt")
                    changed.write_text(text.replace(old, new, 1))
                    failure = subprocess.run([str(executable), "--load-"+channel, str(changed)],
                                             capture_output=True, text=True, timeout=30, env=env)
                    assert failure.returncode != 0 and message in failure.stderr, ("Malformed payload accepted or wrong error", message, failure.returncode, failure.stderr)
            payload = json.loads(run([str(executable), str(data/"coulomb-P7.txt"),
                str(data/"dispersion-P5.txt"), str(root/COMMON/"kernels"), str(sources)], env=env))
            fingerprints = {path.name: hashlib.sha256(path.read_bytes()).hexdigest()
                            for path in sources.iterdir()}
            return payload, fingerprints, sources
        include = args.staged_source_dir or root/COMMON
        actual, source_hashes, emitted = probe(include, "public")
        native, pinned = check_buffer_evidence(actual, manifest, profile, identity)
        assert source_hashes == integrated_sources.get("assembled_source_sha256", manifest["assembled_source_sha256"]), "Assembled active sources differ from the validated candidate"
        if args.reference_source_dir:
            reference, reference_hashes, unused = probe(args.reference_source_dir.resolve(), "reference", True)
            assert actual == reference, "Public/snapshot buffer parity failed under the same compiler profile"
            assert source_hashes == reference_hashes, "Assembled source parity failed"
        standard_profile = root/"wrappers/python/openmm/app/hippo_esp_presets/dispersion-P5-pme.txt"
        (emitted/"standard_hermite.h").write_text(run(
            [str(temporary/"public_probe"), "--emit-standard-dispersion", str(standard_profile)], env=env))
        executable = temporary/"kernel_probe"
        run(compiler+flags+["-I"+str(include), "-I"+str(emitted),
            str(root/"tools/esp/hippo_c3/TestHippoC3Kernels.cpp"), "-o", str(executable)], env=env)
        output = run([str(executable), str(data/"coulomb-P7.txt"), str(data/"dispersion-P5.txt"), str(standard_profile)], env=env)
        assert "PASS" in output
    print("PASS: profile "+args.compiler_profile+"; strict controls, disabled source restoration, loaded coefficient/source parity, emitted helpers; no GPU execution")
    print("Compiler context: "+json.dumps(dict(command=compiler, identity=identity, flags=flags), sort_keys=True))
    print("Computed Coulomb native tables: "+json.dumps(native, sort_keys=True)+(" (profile reference matched)" if pinned else " (compiler-specific; no fixed historical native-table claim)"))
    print(output.strip())


if __name__ == "__main__":
    main()
