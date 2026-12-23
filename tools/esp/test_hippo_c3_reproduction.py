#!/usr/bin/env python3
"""Rebuild the pinned scalar/window sources and check every runtime array.

Recorded stack: Python 3.11.11, NumPy 2.2.4, SciPy 1.15.2. No OpenMM
installation or GPU is needed. The full source
integral, Hermite, Fourier, and independent periodic-cell checks run once.
"""
from pathlib import Path
import json
import os
import subprocess
import sys
import tempfile
import numpy as np
from hippo_c3 import hippo_d6_coefficients as d

ROOT = Path(__file__).resolve().parents[2]
DATA = ROOT/"tools/esp/hippo_c3/coefficients"


def charge_arrays(record):
    window = record["window_fit"]
    result = {"spread": np.asarray(window["runtime_float32_coefficients"], dtype="<f4")}
    result.update({"d"+str(k): np.asarray(window["runtime_float32_derivative_coefficients"][str(k)], dtype="<f4") for k in (1,2,3)})
    result.update({"h": np.asarray(record["scalar_fit"]["h_chebyshev"], dtype="<f8"),
                   "fourier": np.asarray(record["fourier_split_fit"]["chebyshev"], dtype="<f8")})
    result.update({"radial"+str(k): np.asarray(a, dtype="<f8") for k,a in enumerate(record["scalar_fit"]["radial_chebyshev"])})
    result.update({"inv_moduli"+n: np.asarray(a["inverse_moduli"], dtype="<f4") for n,a in record["deconvolution"].items()})
    return result


def main():
    with tempfile.TemporaryDirectory(prefix="hippo_c3_rebuild_") as temporary:
        result = subprocess.run([sys.executable, str(ROOT/"tools/esp/reproduce_hippo_c3.py"),
            "--rebuild-selected", "--output", temporary], capture_output=True, text=True, timeout=240,
            env=dict(os.environ, OMP_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1", MKL_NUM_THREADS="1", PYTHONDONTWRITEBYTECODE="1"))
        assert result.returncode == 0, result.stdout+result.stderr
        maximum = 0.
        for name, arrays in (("coulomb-P7", charge_arrays), ("dispersion-P5", d.coefficient_arrays)):
            actual = json.loads((Path(temporary)/(name+".json")).read_text())
            expected = json.loads((DATA/(name+".json")).read_text())
            assert actual["cpu_integrity"]["admissible"]
            assert actual["window"]["c_w"] == expected["window"]["c_w"], "Pinned window was reselected"
            left, right = arrays(actual), arrays(expected)
            for key, reference in right.items():
                value = left[key]
                assert value.shape == reference.shape, (name, key, value.shape, reference.shape)
                error = float(np.max(abs(value.astype(float)-reference.astype(float)))/max(np.max(abs(reference.astype(float))),1e-300))
                # The highest derivative amplifies the rounding errors of the linear algebra library.
                tolerance = 1e-6 if reference.dtype.itemsize == 4 else (1e-8 if key == "radial5" else 1e-10)
                assert error < tolerance, (name, key, error)
                maximum = max(maximum, error)
        print(result.stdout.strip())
    print("PASS: every pinned-source runtime array agrees within its storage/fit tolerance; max relative difference", maximum)


if __name__ == "__main__":
    main()
