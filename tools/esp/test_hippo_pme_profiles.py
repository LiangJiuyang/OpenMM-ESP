#!/usr/bin/env python3
"""Verify the PME-accuracy C3 split, reciprocal transfer and shipped P5 windows on a CPU."""
import json
import os
import shlex
import subprocess
import tempfile
from pathlib import Path

import numpy as np
from numpy.polynomial import chebyshev as cheb, legendre

from hippo_c3 import hippo_c3_coefficients as coulomb
from hippo_c3 import hippo_d6_coefficients as dispersion
from hippo_c3 import hippo_d6_tables as tables


ROOT = Path(__file__).resolve().parents[2]
DATA = ROOT/"wrappers/python/openmm/app/hippo_esp_presets"


def read_profile(name):
    return {fields[0]: fields[1:] for fields in (line.split() for line in (DATA/name).read_text().splitlines())}


def array(profile, key):
    size, *data = profile[key]
    assert int(size) == len(data)
    return np.asarray(data, dtype=np.float64)


def inverse_moduli(profile, channel, mesh):
    # Integrate the polynomial that the GPU actually samples, including FP32 coefficient rounding.
    nodes, weights = legendre.leggauss(32)
    u = nodes/2
    order = int(profile["spread_order"][0])
    coefficients = array(profile, "spread")
    if channel == "coulomb":
        cells = int(profile["subcells"][0])
        lanes = coefficients.reshape(order, 5, cells).transpose(1, 2, 0)[::-1].reshape(5*cells, order)
        x = -2.5+(np.arange(5*cells)[:, None]+.5+u)/cells
    else:
        cells = 1
        lanes = coefficients.reshape(order, 5).T
        x = 2-np.arange(5)[:, None]+u
    window = sum(lanes[:, j, None]*u**j for j in range(order))
    q = 2*np.pi*np.minimum(np.arange(mesh), mesh-np.arange(mesh))/mesh
    response = np.cos(q[:, None]*x.ravel())@(window*weights/(2*cells)).ravel()
    return (1/response**2).astype(np.float32)


def check_splits(charge, disp, preset):
    source = coulomb.design_split(preset["coulomb_c_s"], count=8)
    # Reconstruct the six tensors from the stored potential. Check the independent
    # PSWF in real space against the original fitting tolerance for each derivative.
    h = array(charge, "far_h_cheb")
    rc = float(charge["cutoff_nm"][0])
    z = np.linspace(0, 1, 2001)
    for i in range(6):
        derivative = cheb.chebder(h, i, scl=2)
        expected = (-2.)**i/rc**(2*i+1)*derivative
        np.testing.assert_allclose(array(charge, f"far_r{i}_cheb"), expected, rtol=2e-13, atol=2e-13)
        target = coulomb._scalar_reference(z, source, i)
        residual = np.max(abs(cheb.chebval(2*z-1, derivative)-target))/np.max(abs(target))
        assert residual <= 1.2e-7, (i, residual)
    nodes, weights = legendre.leggauss(256)
    origin = cheb.chebval(-1, h)
    c0 = float(charge["c0"][0])
    np.testing.assert_allclose(c0, source["c0"], rtol=1e-7)
    plasma = (1-weights@(nodes**2*cheb.chebval(2*nodes**2-1, h)))/4
    for key, expected in (("psi0", c0*origin),
                          ("dipole_far_field_A0", 2*cheb.chebval(-1, cheb.chebder(h, scl=2))),
                          ("quadrupole_far_field_B0", 4*cheb.chebval(-1, cheb.chebder(h, 2, scl=2))),
                          ("plasma_energy_factor", plasma)):
        np.testing.assert_allclose(float(charge[key][0]), expected, rtol=2e-12)
    q = np.linspace(0, preset["reciprocal_q_cut"], 1025)
    # The normalized charge density is d[x*h(x²)]/dx, including its value at the origin.
    t = 2*nodes**2-1
    density = cheb.chebval(t, h)+2*nodes**2*cheb.chebval(t, cheb.chebder(h, scl=2))
    transform = np.cos(q[:, None]*nodes)@(weights*density)
    stored = cheb.chebval(2*(q/q[-1])**2-1, array(charge, "split_cheb"))
    assert np.max(abs(stored-transform)) < 4e-11

    source = dispersion.design_split(preset["dispersion_c_s"])
    scalar = dict(h6_cheb=array(disp, "h6_cheb"), cutoff_nm=float(disp["cutoff_nm"][0]))
    for i in (0, 1):
        target = dispersion.independent_h6(z, source, i)
        actual = dispersion.scalar_eval(z, scalar, i)
        assert np.max(abs(actual-target))/np.max(abs(target)) <= 1e-7
    self_value = dispersion.scalar_eval(0, scalar)/scalar["cutoff_nm"]**6
    np.testing.assert_allclose(float(disp["self_value"][0]), self_value, rtol=2e-13)
    # Recompute the compact inverse-sixth transform, including its nonzero zero mode.
    q = np.arange(4100)*32/4096
    actual = array(disp, "fourier_values")
    np.testing.assert_allclose(actual, tables.compact_fourier(q, scalar, quadrature=384), atol=2e-7, rtol=1e-9)


def main():
    manifest = json.loads((DATA/"manifest.json").read_text())
    large = manifest["pme_accuracy"]["H-171k-P5"]
    charge, disp = [read_profile(large[k]["file"]) for k in ("coulomb", "dispersion")]
    check_splits(charge, disp, large)
    for channel, profile in (("coulomb", charge), ("dispersion", disp)):
        high = read_profile(manifest["presets"]["H-21k-P5"][channel]["file"])
        for key in (("spread", "d1", "d2", "d3") if channel == "coulomb" else ("spread", "d1")):
            assert profile[key] == high[key]
        mesh = large[channel+"_mesh"]
        inv = array(profile, f"inv_moduli{mesh}" if channel == "coulomb" else "inv_moduli")
        for stride in (1, 2):
            np.testing.assert_array_equal(inv[::stride], inverse_moduli(profile, channel, mesh//stride))
    print("Verified both C3 splits, self terms, transforms, P5 windows and all four FFT meshes")
    with tempfile.TemporaryDirectory() as tmp:
        probe = Path(tmp)/"water_mutual_field"
        compiler = shlex.split(os.environ.get("CXX", "c++"))
        subprocess.run(compiler+["-std=c++11", "-O2", "-I", ROOT/"plugins/amoeba/platforms/common/src",
                                 "-I", ROOT/"openmmapi/include", ROOT/"tools/esp/hippo_c3/TestHippoWaterMutualField.cpp",
                                 "-o", probe], check=True)
        subprocess.run([probe, DATA/"coulomb-P5-pme.txt"], check=True)
        mesh_probe = Path(tmp)/"automatic_mesh"
        subprocess.run(compiler+["-std=c++11", "-O2", "-I", ROOT/"plugins/amoeba/platforms/common/src",
                                 ROOT/"tools/esp/hippo_c3/TestHippoC3AutomaticMesh.cpp", "-o", mesh_probe], check=True)
        for suffix in ("P5-pme", "H21-P5"):
            charge_file = "coulomb-"+suffix+".txt"
            disp_file = "dispersion-"+("H21-quartic-preset" if suffix == "H21-P5" else suffix)+".txt"
            c, d = read_profile(charge_file), read_profile(disp_file)
            args = [mesh_probe, DATA/charge_file, DATA/disp_file]
            env = os.environ.copy()
            if suffix == "P5-pme":
                args.append("check-automatic-splits")
                env.update(OPENMM_HIPPO_C3_GRID="auto", OPENMM_HIPPO_C3_NEAR_MODE="table",
                           OPENMM_HIPPO_D6_C3_EVALUATOR="hermite", OPENMM_HIPPO_C3_COEFFICIENTS=str(DATA/charge_file),
                           OPENMM_HIPPO_D6_C3_COEFFICIENTS=str(DATA/disp_file),
                           OPENMM_HIPPO_C3_TIGHT_COEFFICIENTS=str(DATA/"coulomb-H21-P5.txt"),
                           OPENMM_HIPPO_D6_C3_TIGHT_COEFFICIENTS=str(DATA/"dispersion-H21-quartic-preset.txt"))
            rows = subprocess.check_output(args, env=env, text=True).splitlines()
            samples = np.array([line.split()[1:] for line in rows if line.startswith("window ")], float)
            for n in np.unique(samples[:, 0]).astype(int):
                values = samples[samples[:, 0] == n]
                np.testing.assert_array_equal(values[:, 2].astype(np.float32), inverse_moduli(c, "coulomb", n))
                np.testing.assert_array_equal(values[:, 3].astype(np.float32), inverse_moduli(d, "dispersion", n))
            tail = np.array([line.split()[1:] for line in rows if line.startswith("tail ")], float)
            scalar = dict(cutoff_nm=float(d["cutoff_nm"][0]), h6_cheb=array(d, "h6_cheb"))
            np.testing.assert_allclose(tail[:, 1], tables.compact_fourier(tail[:, 0], scalar), rtol=0, atol=1e-12)


if __name__ == "__main__":
    main()
