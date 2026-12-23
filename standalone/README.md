# Standalone AMOEBA and HIPPO ESP

`openmm-esp` provides the `AmoebaEspForce` and `HippoEspForce` classes for the official OpenMM 8.5.0 CUDA 12 wheels on Linux x86-64.

Build from the repository root with a C++17 compiler and a CUDA 12
toolkit. Use a dedicated Python environment with the stock OpenMM wheels.
When switching from the integrated build, remove its paths from
`OPENMM_PLUGIN_DIR`, `OPENMM_LIB_PATH`, and `LD_LIBRARY_PATH` before
importing OpenMM.

```sh
git clone --branch standalone-esp-plugin https://github.com/LiangJiuyang/OpenMM-ESP.git
cd OpenMM-ESP
python -m pip install "openmm[cuda12]==8.5.0"
python -m pip install .
```

To install the same build on several machines, run `python -m pip wheel --no-deps -w dist .` and install the result with `python -m pip install --no-deps dist/openmm_esp-0.1.0-*.whl`.

After constructing an OpenMM `System` with the usual AMOEBA or HIPPO force, call the replacement helper **before creating a Context**.

```python
import openmm
from openmmesp import replace_forces

esp_forces = replace_forces(system)
context = openmm.Context(
    system, integrator, openmm.Platform.getPlatformByName("CUDA"),
    {"Precision": "mixed"},
)
```

The helper copies force groups, names, particle parameters, covalent maps and HIPPO exceptions. It retains the cutoff, switching distance, polarization settings and Ewald tolerance. Use `tolerance=...` to override the tolerance. The ESP solver selects its own mesh, so explicit PME/DPME mesh parameters are discarded. Replacements are appended, so force indices can change. Keep the returned forces if you want to inspect their ESP settings. Use `convert_force(force)` if you want to select and replace individual forces yourself.

Conversion accepts stock `AmoebaMultipoleForce.PME` and `HippoNonbondedForce.PME` forces. AMOEBA with Generalized Kirkwood is outside the plugin's scope.

Each Context uses one CUDA device. AMOEBA ESP supports single and mixed precision. HIPPO ESP supports single, mixed, and double precision. Import `openmmesp` before deserializing a System containing the new force types.

The plugin exposes the native Force parameters in OpenMM's MD unit system. After deserialization, use `AmoebaEspForce.cast(force)` or `HippoEspForce.cast(force)` to access methods specific to the ESP class.

## Periodic HIPPO plain PSWF

Periodic `HippoEspForce` uses the plain PSWF assignment window, without a taper (`q = 0`), for electrostatics and dispersion. Both channels use the same spreading order. With automatic settings, the order is 7 at Ewald tolerances of `1e-5` or larger; tighter tolerances retain a conservative tolerance-dependent order with a minimum of 7. Automatic grids have at least 16 points per axis and at least twice the selected order. The cutoff and Ewald tolerance still determine the physical splitting.

The returned HIPPO force exposes separate electrostatic and dispersion grid controls. Set them before creating a Context:

```python
from openmmesp import HippoEspForce

for force in esp_forces:
    if isinstance(force, HippoEspForce):
        force.setESPParameters(7, 0, 0, 0)     # order 7, automatic Coulomb grid
        force.setDispersionESPParameters(0, 0, 0)  # automatic dispersion grid
        # To supply independently calibrated grids, use e.g.
        # force.setESPParameters(7, 42, 42, 42)
        # force.setDispersionESPParameters(48, 48, 48)
```

`getESPParameters()` returns `(order, nx, ny, nz)`, and `getDispersionESPParameters()` returns `(nx, ny, nz)`. Order 0 selects automatic order; explicit orders 5, 6 and 7 are supported. Grid dimensions must be all zero or each at least twice the order (14 for automatic order). Context creation checks dimensions against the actual automatic order, and FFT constraints may round dimensions upward. Smaller orders require joint grid calibration against forces and induced dipoles on the intended system; the settings alone do not guarantee a relative error of `1e-4`.

These controls are serialized in XML version 4. Older XML restores automatic settings. Each Context still uses one CUDA device, including dispersion ESP. The HIPPO scalar damping helpers use double-precision intermediates in mixed precision to reduce cancellation error. HIPPO ESP of the plugin is therefore meant for GPUs with fast double precision such as the H100. On L40S, RTX PRO 6000 and similar GPUs use the [integrated build](https://github.com/LiangJiuyang/OpenMM-ESP/tree/main) and its `create_hippo_esp_context`.

## Validation

The plugin was tested on 23 December 2026 on Rocky Linux 9 with CPython 3.11, the official OpenMM 8.5.0 CUDA 12 wheels and an NVIDIA H100 PCIe (plugin built with CUDA 12.5). An earlier revision was also tested on an RTX PRO 6000 Blackwell. The installation leaves the libraries of the official wheels unchanged. Conversion and XML round trips, the C3/S6 staging check and both CUDA clear paths on a buffer larger than 2 GiB passed. The [P5 preset guide](../docs/esp/HIPPO_P5_PRESETS.md) has the checks of the presets.

The table gives the relative L2 difference between the plugin and the [integrated build](https://github.com/LiangJiuyang/OpenMM-ESP/tree/main).

| System | Precision | Energy | Forces | Induced dipoles |
|---|---|---:|---:|---:|
| AMOEBA dimer, direct polarization | mixed | 1.6e-6 | 2.0e-5 | 1.3e-6 |
| AMOEBA dimer, mutual polarization | single | 1.5e-6 | 2.0e-5 | 7.5e-6 |
| AMOEBA dimer, extrapolated polarization | mixed | 1.1e-7 | 1.2e-7 | 1.3e-7 |
| AMOEBA water, 21,480 atoms, mutual polarization | mixed | 3.6e-8 | 2.2e-6 | 1.2e-6 |
| HIPPO dimer | mixed | 2.4e-6 | 5.0e-6 | 2.2e-7 |
| HIPPO dimer | double | 0 | 0 | 0 |

The AMOEBA pair kernels of the plugin come from OpenMM. In single and mixed precision their rounding error on this dimer is 1.8e-5 in the forces, for PME as well. The integrated build has its own kernels for direct and mutual polarization with a rounding error of 1.6e-6, which explains the difference of 2.0e-5. The forces of both builds are within 9e-5 of converged PME.

The periodic HIPPO dimer differed from double-precision official PME by `5.1e-5` in mixed precision and `4.4e-5` in double precision. These are relative L2 force differences. On this fixture, official HIPPO PME in mixed precision differs from its own double-precision forces by `1.8e-3`. The ESP forces no longer share that rounding error, so the reference is double-precision PME. The 21,480-atom AMOEBA case differed from double-precision official PME by `1.2e-5`.

To check a new installation, run these commands from the repository root in the environments indicated. The two CUDA runs use the same GPU and case settings. The comparison records the relative L2 difference in energies, forces, and induced dipoles. The stock PME checks use a tighter Ewald tolerance of `1e-7` and double precision.

```sh
# In the integrated ESP environment
python standalone/tests/validate_cuda.py --save-integrated /tmp/integrated-esp.npz

# In the stock OpenMM environment with openmm-esp installed
python standalone/tests/test_conversion.py
python standalone/tests/test_hippo_presets_native.py
python standalone/tests/test_c3_prepare_sources.py
python standalone/tests/validate_cuda.py --compare-to /tmp/integrated-esp.npz

# With CMake 3.24, SWIG 4.4.1, Python 3.11 with NumPy, a CUDA 12 toolkit and the OpenMM wheels
cmake -S standalone -B /tmp/openmm-esp-test -DOPENMM_ESP_BUILD_TESTS=ON
cmake --build /tmp/openmm-esp-test --target TestEspCudaBuffers
ctest --test-dir /tmp/openmm-esp-test --output-on-failure
```

## Performance

### AMOEBA at matched force accuracy

The table gives official OpenMM 8.5.0 PME time divided by standalone ESP plugin time for the AMOEBA multipole force on an H100 PCIe, with both runs in CUDA mixed precision. Each method ran at the fastest cutoff and tolerance whose relative RMS force error met the target. These runs are from November 2026. At 1e-4, ESP used a 0.6 nm cutoff and a tolerance of 3e-5. On a second set of configurations this setting had an error of 1.02e-4.

| Water box | Precision of force check | 1e-3 | 1e-4 | 1e-5 |
|---|---|---:|---:|---:|
| AMOEBA, 2,685 atoms | Mixed | 1.09x | 1.08x | 1.08x |
| AMOEBA, 21,480 atoms | Mixed | 1.40x | 1.59x | 1.67x |
| AMOEBA, 171,840 atoms | Mixed | 1.85x | 2.11x | 1.90x |

For a complete AMOEBA MD step the speedups are 1.04-1.11x, 1.37-1.64x and 1.81-2.03x for the three sizes.

### HIPPO P5 benchmark and installed-plugin checks

The [P5 preset guide](../docs/esp/HIPPO_P5_PRESETS.md) gives the three
complete-MD timing pairs from the integrated research build, plus the
separate five-frame and 100-step checks of the installed standalone plugin.
PME in this comparison is that of the research build, which evaluates the HIPPO
damping functions in double precision. PME of the official wheel uses single
precision there. It takes 3.12 and 21.2 ms per step for the two sizes on an
H100, with a relative force error of 8.7e-4 instead of 5.5e-5.

## Explicit HIPPO C3/S6 coefficients

The wheel installs the selected Coulomb and dispersion coefficient files under `openmmesp/hippo_c3_coefficients`. Use `importlib.resources.files("openmmesp") / "hippo_c3_coefficients"` to locate them. Configure `HippoEspForce` through its existing ESP order/grid setters and the five documented controls before creating a Context. See [configuration, precision and validation scope](../docs/esp/HIPPO_C3_S6.md).

Run `python standalone/tests/test_c3_prepare_sources.py` to check actual source/header/data staging and compiled coefficient helpers without a GPU.

## HIPPO ESP presets

The one-call factory selects the P5 benchmark settings. It is meant for GPUs with
fast double precision such as the H100.

```python
from openmmesp import create_hippo_esp_context
context = create_hippo_esp_context(system, integrator, properties={"DeviceIndex": "0"})
```

The function converts the HIPPO force and uses the caller's integrator.
The supported automatic sizes are 21,480 and 171,840 particles. Select
`H-1375k-periodic-clone-P5` explicitly for the exact periodic replica.
The original P6 settings remain available through `H-21k` and `H-171k`.
See the [preset parameters and validation scope](../docs/esp/HIPPO_P5_PRESETS.md).

## Citation

Please cite Jiuyang Liang, Libin Lu, Alex Barnett, Leslie Greengard and Shidong Jiang. *Accelerating molecular dynamics simulations using fast Ewald summation with prolates*. Nature Communications **17**, 6681 (2026). [doi:10.1038/s41467-026-73232-8](https://doi.org/10.1038/s41467-026-73232-8)

## License

The plugin is under the LGPL 3.0 or later. [LICENSE](../LICENSE) gives the scope of each license, and [NOTICE](../NOTICE) credits the upstream projects.
