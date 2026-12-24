#!/usr/bin/env python3
"""Check the actual staging of the standalone sources and the compiled helpers without a GPU."""
from pathlib import Path
import hashlib
import os
import subprocess
import sys
import tempfile

ROOT = Path(__file__).resolve().parents[2]


def run(command):
    result = subprocess.run(command, capture_output=True, text=True, timeout=120,
        env=dict(os.environ, OMP_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1", MKL_NUM_THREADS="1"))
    assert result.returncode == 0, result.stdout+result.stderr
    return result.stdout


def main():
    with tempfile.TemporaryDirectory(prefix="hippo_c3_standalone_") as temporary:
        staged = Path(temporary)
        run([sys.executable, str(ROOT/"standalone/prepare_sources.py"), str(ROOT), str(staged)])
        for name in ("HippoC3Coefficients.h", "HippoD6C3Coefficients.h", "HippoEspPswf.h", "AmoebaC5Coefficients.h",
                     "HippoC5Coefficients.h", "openmm/common/GridBricks.h", "openmm/common/GridConvolution.h"):
            assert (staged/"include"/name).is_file(), "Header missing from actual repack: "+name
        data = ROOT/"tools/esp/hippo_c3/coefficients"
        for name in ("coulomb-P7.txt", "coulomb-P7.json", "dispersion-P5.txt", "dispersion-P5.json", "manifest.json"):
            assert (staged/"hippo_c3_coefficients"/name).read_bytes() == (data/name).read_bytes(), "Staged payload changed: "+name
        embedded = (staged/"src/EspKernelSources.cpp").read_text()
        common, cuda = "plugins/amoeba/platforms/common/src/kernels", "plugins/amoeba/platforms/cuda/src/kernels"
        kernels = (("hippoInteractionHeader", common+"/hippoInteractionHeader.cc"), ("hippoPme", common+"/hippoPme.cc"),
                   ("espDispersion", common+"/espDispersion.cc"), ("corePme", "platforms/common/src/kernels/pme.cc"),
                   ("multipoleInducedField", common+"/multipoleInducedField.cc"), ("compactTiles", cuda+"/compactTiles.cu"),
                   ("hippoCompactField", cuda+"/hippoCompactField.cu"), ("amoebaCompact", cuda+"/amoebaCompact.cu"),
                   ("gridBricks", "platforms/cuda/src/kernels/gridBricks.cu"),
                   ("gridConvolution", "platforms/cuda/src/kernels/gridConvolution.cu"))
        for name, source in kernels:
            prefix = 'const std::string OpenMM::EspKernelSources::'+name+' = R"OPENMMESP_KERNEL('
            begin = embedded.index(prefix)+len(prefix)
            end = embedded.index(')OPENMMESP_KERNEL";', begin)
            raw = (ROOT/source).read_text()
            if name == "compactTiles":  # the neighbor list of official OpenMM does not record the pairs inside the cutoff
                raw = "#define FIND_PAIRS_IN_ALL_TILES\n"+raw
            assert embedded[begin:end] == raw, "Embedded kernel changed: "+name
        host = (staged/"src/HippoCommonKernels.cpp").read_text()
        assert "hippoD6C3::configure" in host and "HippoEspForce::ESPC5Kernel" in host
        for path in (staged/"src").iterdir():
            text = path.read_text()
            for name in ("CommonAmoebaKernelSources::", "CudaAmoebaKernelSources::", "CommonKernelSources::", "CudaKernelSources::"):
                assert name not in text, path.name+" uses "+name
        print(run([sys.executable, str(ROOT/"tools/esp/test_hippo_c3_coefficients.py"),
                   "--source-dir", str(ROOT), "--staged-source-dir", str(staged/"include")]).strip())
    print("PASS: actual standalone header/data/kernel repack and staged helper compilation")


if __name__ == "__main__":
    main()
