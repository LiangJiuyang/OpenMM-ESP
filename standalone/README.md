# Standalone AMOEBA and HIPPO ESP

The package `openmm-esp` adds Ewald summation with prolates (ESP) for the force fields AMOEBA and HIPPO to the official OpenMM 8.5.0 CUDA 12 wheels on Linux x86-64. It provides the force classes `AmoebaEspForce` and `HippoEspForce`. The installation does not change the libraries of the official wheels.

- [Installation](#installation)
- [Selecting ESP](#selecting-esp)
- [HIPPO presets](#hippo-presets)
- [Settings](#settings)
- [Performance](#performance)
- [Validation](#validation)

The plugin uses the ESP solvers of the [integrated build](https://github.com/LiangJiuyang/OpenMM-ESP/tree/main). The integrated build is a complete version of OpenMM that also contains ESP for fixed charges and faster PME kernels for AMOEBA and HIPPO.

## Installation

The build requires a C++17 compiler and a CUDA 12 toolkit. Use a dedicated Python environment with the official OpenMM wheels.

```sh
git clone --branch standalone-esp-plugin https://github.com/LiangJiuyang/OpenMM-ESP.git
cd OpenMM-ESP
python -m pip install "openmm[cuda12]==8.5.0"
python -m pip install .
```

If the integrated build was used in the same shell, remove its paths from `OPENMM_PLUGIN_DIR`, `OPENMM_LIB_PATH` and `LD_LIBRARY_PATH` before you import OpenMM.

To install the same build on several machines, create a wheel with `python -m pip wheel --no-deps -w dist .` and install it with `python -m pip install --no-deps dist/openmm_esp-0.2.0-*.whl`.

## Selecting ESP

Construct an OpenMM `System` with the usual AMOEBA or HIPPO force and the nonbonded method `PME`. Replace the force **before** you create the `Context`.

```python
import openmm
from openmmesp import replace_forces

for force in replace_forces(system, tolerance=1e-5):
    force.setReciprocalSpaceKernelType(force.ESPC5Kernel)
context = openmm.Context(
    system, integrator, openmm.Platform.getPlatformByName("CUDA"),
    {"Precision": "mixed"},
)
```

The example also works with `openmm.app.Simulation` if the forces are replaced before the `Simulation` is created.

Both force classes provide two ESP kernels:

| Kernel | AMOEBA | HIPPO |
|---|---|---|
| `ESPC5Kernel` | C⁵ ESP with windows of order five | C⁵ ESP with windows of order five |
| `ESPKernel` (default) | window order from 4 to 8, selected from the tolerance | plain window of order seven (nine or ten for tolerances below 10⁻⁵), or C³ ESP through the [presets](#hippo-presets) |

The superscript in C³ and C⁵ is the number of continuous derivatives of the splitting function and the spreading window. C⁵ ESP is the method of the [paper on polarizable force fields](#citation). The user guide of the integrated build describes the [kernels for AMOEBA](https://github.com/LiangJiuyang/OpenMM-ESP/blob/main/docs/esp/INTEGRATED.md#amoeba) and [HIPPO](https://github.com/LiangJiuyang/OpenMM-ESP/blob/main/docs/esp/INTEGRATED.md#hippo) in detail. The descriptions also apply to the force classes of the plugin.

The example selects C⁵ ESP. To use `ESPKernel`, replace `force.ESPC5Kernel` with `force.ESPKernel`. In the [benchmarks below](#performance) `ESPKernel` was faster for AMOEBA than C⁵ ESP and had smaller errors.

`replace_forces()` copies force groups, names, particle parameters, covalent maps and HIPPO exceptions. It retains the cutoff, the switching distance, the polarization settings and the Ewald error tolerance. The argument `tolerance` replaces the Ewald error tolerance. The new forces are appended to the `System`, so force indices can change. The function `convert_force(force)` converts a single force without changing the `System`.

## HIPPO presets

The function `create_hippo_esp_context` converts the HIPPO force of a `System` and creates a CUDA `Context` with C³ ESP in mixed precision.

```python
from openmmesp import create_hippo_esp_context

force.setEwaldErrorTolerance(1e-5)  # the HIPPO force of the system
context = create_hippo_esp_context(system, integrator, properties={"DeviceIndex": "0"})
```

By default the function selects the meshes from the box, the cutoff and the tolerance. The argument `accuracy="high"` selects finer meshes. At a cutoff of 0.7 nm and a tolerance of 10⁻⁵, the relative force error of two water boxes was 3.7 × 10⁻⁴ with the default and below 10⁻⁴ with `accuracy="high"`. The [preset guide](../docs/esp/HIPPO_P5_PRESETS.md) lists the parameters, the errors and the named presets. With automatic meshes, C⁵ ESP has a smaller force error than the default preset and requires more time per step.

## Settings

- **Supported systems.** The plugin supports periodic systems with one CUDA device per `Context`. AMOEBA ESP supports direct, mutual and extrapolated polarization in single and mixed precision. HIPPO ESP supports single, mixed and double precision. The plugin does not support `AmoebaGeneralizedKirkwoodForce`.
- **Tolerance.** The Ewald error tolerance must lie between 5 × 10⁻⁷ and 0.1 for `ESPKernel` and between 10⁻⁵ and 0.1 for `ESPC5Kernel`.
- **Meshes.** The solver selects its meshes when the `Context` is created. Explicit PME meshes of the original force are discarded. For HIPPO, `setESPParameters(order, nx, ny, nz)` and `setDispersionESPParameters(nx, ny, nz)` set the window order and explicit meshes. Zeros select automatic values.
- **HIPPO damping functions.** In mixed precision, the damping functions of water are evaluated with single-precision expansions. This setting is called `Standard`. The other settings are `Accurate` and `Auto`. They are described in the [preset guide](../docs/esp/HIPPO_P5_PRESETS.md#damping-functions). `create_hippo_esp_context` accepts the setting as the property `HippoDamping`. The default accuracy of this function requires `Standard`, and `accuracy="high"` uses `Accurate` or `Auto`. For a `Context` that is created directly, set the environment variable `OPENMM_HIPPO_DAMPING` before you create it.
- **Energy minimization.** `LocalEnergyMinimizer` and `Simulation.minimizeEnergy()` support the ESP forces of the plugin. If atoms nearly coincide, OpenMM evaluates the forces on the CPU. The plugin does not provide ESP on the CPU, so the minimization stops with an error. Move such atoms apart before the minimization, or minimize the structure with the original PME force before you call `replace_forces()`.
- **Explicit coefficients.** The package also contains coefficient files for one [explicit C³ configuration](../docs/esp/HIPPO_C3_S6.md) of HIPPO. The directory is `importlib.resources.files("openmmesp") / "hippo_c3_coefficients"`.
- **Serialization.** Import `openmmesp` before you deserialize a `System` that contains the new forces. `AmoebaEspForce.cast(force)` and `HippoEspForce.cast(force)` give access to the methods of the ESP classes after deserialization. These methods use the MD unit system of OpenMM.

## Performance

The table gives the time per complete MD step in mixed precision. For AMOEBA the force error of C⁵ ESP equals that of PME. The force errors of `ESPKernel` for AMOEBA and of ESP for HIPPO are smaller than those of PME. The systems, the settings and the errors are the ones of the [integrated build](https://github.com/LiangJiuyang/OpenMM-ESP/tree/main#equal-accuracy). The electrostatic cutoff is 0.7 nm except for ESP with HIPPO. These runs used a cutoff of 0.55 nm. PME uses a tolerance of 3 × 10⁻⁵ for AMOEBA and 2 × 10⁻⁴ for HIPPO. ESP uses a tolerance of 10⁻⁵. For AMOEBA the relative force error is about 4 × 10⁻⁵ with PME and C⁵ ESP. With `ESPKernel` it is 2.5–2.6 × 10⁻⁵. The HIPPO runs with C³ ESP used the default preset. For HIPPO the relative force error is 9.8 × 10⁻⁴ with PME, 7.2 × 10⁻⁴ with C³ ESP and 8.7 × 10⁻⁴ with C⁵ ESP.

| Force field | System | GPU | PME, OpenMM 8.5.0 (ms) | ESP, plugin (ms) | Speedup |
|---|---|---|---:|---:|---:|
| AMOEBA, C⁵ ESP | Solvated protein, 34,255 atoms | RTX PRO 6000 | 7.04 | 2.05 | 3.4× |
| AMOEBA, C⁵ ESP | Solvated protein, 34,255 atoms | H100 PCIe | 13.93 | 3.90 | 3.6× |
| AMOEBA, C⁵ ESP | Solvated protein, 34,255 atoms | L40S | 9.86 | 2.63 | 3.7× |
| AMOEBA, C⁵ ESP | Water, 171,840 atoms | RTX PRO 6000 | 52.88 | 9.82 | 5.4× |
| AMOEBA, C⁵ ESP | Water, 171,840 atoms | H100 PCIe | 58.63 | 17.72 | 3.3× |
| AMOEBA, C⁵ ESP | Water, 171,840 atoms | L40S | 110.36 | 13.42 | 8.2× |
| AMOEBA, `ESPKernel` | Solvated protein, 34,255 atoms | RTX PRO 6000 | 7.04 | 1.83 | 3.8× |
| AMOEBA, `ESPKernel` | Solvated protein, 34,255 atoms | H100 PCIe | 13.93 | 3.35 | 4.2× |
| AMOEBA, `ESPKernel` | Solvated protein, 34,255 atoms | L40S | 9.86 | 2.12 | 4.7× |
| AMOEBA, `ESPKernel` | Water, 171,840 atoms | RTX PRO 6000 | 52.88 | 6.76 | 7.8× |
| AMOEBA, `ESPKernel` | Water, 171,840 atoms | H100 PCIe | 58.63 | 12.95 | 4.5× |
| AMOEBA, `ESPKernel` | Water, 171,840 atoms | L40S | 110.36 | 9.25 | 11.9× |
| HIPPO, C³ ESP | Water, 21,480 atoms | RTX PRO 6000 | 1.07 | 0.48 | 2.2× |
| HIPPO, C³ ESP | Water, 21,480 atoms | H100 PCIe | 2.39 | 0.75 | 3.2× |
| HIPPO, C³ ESP | Water, 21,480 atoms | L40S | 1.41 | 0.53 | 2.7× |
| HIPPO, C³ ESP | Water, 171,840 atoms | RTX PRO 6000 | 5.42 | 2.13 | 2.5× |
| HIPPO, C³ ESP | Water, 171,840 atoms | H100 PCIe | 10.55 | 3.64 | 2.9× |
| HIPPO, C³ ESP | Water, 171,840 atoms | L40S | 7.18 | 2.79 | 2.6× |
| HIPPO, C⁵ ESP | Water, 21,480 atoms | RTX PRO 6000 | 1.07 | 0.48 | 2.2× |
| HIPPO, C⁵ ESP | Water, 21,480 atoms | H100 PCIe | 2.39 | 0.79 | 3.0× |
| HIPPO, C⁵ ESP | Water, 21,480 atoms | L40S | 1.41 | 0.54 | 2.6× |
| HIPPO, C⁵ ESP | Water, 171,840 atoms | RTX PRO 6000 | 5.42 | 2.24 | 2.4× |
| HIPPO, C⁵ ESP | Water, 171,840 atoms | H100 PCIe | 10.55 | 4.01 | 2.6× |
| HIPPO, C⁵ ESP | Water, 171,840 atoms | L40S | 7.18 | 2.89 | 2.5× |

The PME times are means of three runs. The ESP times are means of four runs. RTX PRO 6000 denotes the RTX PRO 6000 Blackwell Server Edition. The step is 1 fs for water. For the protein it is the 2 fs outer step of a multiple time step integrator.

For HIPPO, ESP used a cutoff of 0.55 nm, a switching distance of 0.45 nm and explicit meshes:

| Kernel | Atoms | Coulomb mesh | Dispersion mesh |
|---|---:|---:|---:|
| C³ ESP | 21,480 | 56³ | 45³ |
| C³ ESP | 171,840 | 112³ | 90³ |
| C⁵ ESP | 21,480 | 70³ | 48³ |
| C⁵ ESP | 171,840 | 140³ | 96³ |

The following code selects the settings of C³ ESP for 171,840 atoms:

```python
from openmmesp import create_hippo_esp_context, replace_forces

force, = replace_forces(system, tolerance=1e-5)  # the HIPPO force
force.setCutoffDistance(0.55)
force.setSwitchingDistance(0.45)
force.setESPParameters(5, 112, 112, 112)
force.setDispersionESPParameters(90, 90, 90)
context = create_hippo_esp_context(system, integrator)
```

For C⁵ ESP, the last three lines are replaced by the following code:

```python
import openmm

force.setReciprocalSpaceKernelType(force.ESPC5Kernel)
force.setESPParameters(5, 140, 140, 140)
force.setDispersionESPParameters(96, 96, 96)
context = openmm.Context(
    system, integrator, openmm.Platform.getPlatformByName("CUDA"),
    {"Precision": "mixed"},
)
```

Water boxes of other sizes require the same mesh spacing. The [benchmark page of the integrated build](https://github.com/LiangJiuyang/OpenMM-ESP/blob/main/docs/esp/PERFORMANCE_BENCHMARKS.md#hippo-at-a-cutoff-of-055-nm) gives the spacing and all errors.

On average, an MD step with the plugin takes 1% longer than with the integrated build on the same GPU. The neighbor list of official OpenMM does not record which atom pairs are inside the cutoff. The kernels of the plugin determine these pairs.

## Validation

The plugin was tested on 24 December 2026 on Rocky Linux 9 with CPython 3.11, the official OpenMM 8.5.0 CUDA 12 wheels and CUDA 12.5. The GPUs were an NVIDIA H100 PCIe, an RTX PRO 6000 Blackwell Server Edition and an L40S. The tests cover the conversion of forces, the XML serialization, the HIPPO presets, the staging of the sources and the clearing of a buffer larger than 2 GiB.

The table gives the largest relative differences on the three GPUs. A relative difference is the Euclidean norm of the difference divided by that of the reference. The first reference is the integrated build with the same settings. The second is the PME of official OpenMM in double precision with a tolerance of 10⁻⁷. This tolerance was 10⁻⁶ for the HIPPO water box.

| System | Precision | Forces, integrated build | Induced dipoles, integrated build | Forces, PME | Induced dipoles, PME |
|---|---|---:|---:|---:|---:|
| AMOEBA dimer, direct polarization, `ESPKernel` | mixed | 0 | 0 | — | — |
| AMOEBA dimer, mutual polarization, `ESPKernel` | single | 0 | 0 | — | — |
| AMOEBA dimer, extrapolated polarization, `ESPKernel` | mixed | 0 | 0 | — | — |
| AMOEBA dimer, direct polarization, `ESPC5Kernel` | single | 0 | 0 | — | — |
| AMOEBA water, 21,480 atoms, `ESPKernel` | mixed | 2.1e-7 | 2.0e-7 | 1.2e-5 | 1.1e-5 |
| AMOEBA water, 21,480 atoms, `ESPC5Kernel` | mixed | 2.3e-7 | 1.6e-7 | 2.2e-5 | 2.4e-5 |
| HIPPO dimer, `ESPKernel` | mixed | 0 | 0 | 4.9e-5 | 3.9e-6 |
| HIPPO dimer, `ESPKernel` | double | 0 | 0 | 4.4e-5 | 3.8e-6 |
| HIPPO water, 21,480 atoms, `ESPKernel` | mixed | 2.2e-7 | 4.9e-8 | 7.8e-5 | 2.5e-5 |
| HIPPO water, 21,480 atoms, `ESPC5Kernel` | mixed | 3.4e-7 | 8.4e-8 | 6.7e-5 | 1.3e-5 |
| HIPPO water, 21,480 atoms, `ESPC5Kernel` | single | 3.3e-7 | 8.1e-8 | 7.5e-4 | 2.6e-4 |

The dimers give the same numbers as the integrated build. In the water boxes the differences are rounding errors. They are as large as the differences between two GPUs. In single precision the damping functions of HIPPO are evaluated in single precision, which determines the error in the last row. Official OpenMM also evaluates them in single precision in the mixed precision mode. The forces of the HIPPO dimer with the PME of official OpenMM in mixed precision differ by 1.8e-3 from those in double precision.

The forces of the timed systems were also compared with those of the integrated build. They differ by at most 4 × 10⁻⁷ except for C³ ESP for HIPPO with 171,840 atoms, where the difference is 1.6 × 10⁻⁶. The neighbor list of official OpenMM 8.5.0 has a rounding error that increases with the size of the box. In this box it omits a few atom pairs whose distance is less than 3 × 10⁻⁵ nm below the cutoff. The PME of official OpenMM uses the same neighbor list.

To check a new installation, run the following commands from the root directory of the repository. The two CUDA runs use the same GPU.

```sh
# In the environment of the integrated build
python standalone/tests/validate_cuda.py --save-integrated /tmp/integrated-esp.npz

# In the environment with the official wheels and openmm-esp
python standalone/tests/test_conversion.py
python standalone/tests/test_hippo_presets_native.py
python standalone/tests/test_c3_prepare_sources.py
python standalone/tests/validate_cuda.py --compare-to /tmp/integrated-esp.npz

# With CMake 3.24, SWIG 4.4.1, Python 3.11 with NumPy, a CUDA 12 toolkit and the OpenMM wheels
cmake -S standalone -B /tmp/openmm-esp-test -DOPENMM_ESP_BUILD_TESTS=ON
cmake --build /tmp/openmm-esp-test --target TestEspCudaBuffers
ctest --test-dir /tmp/openmm-esp-test --output-on-failure
```

## Citation

Please cite one or both of the following papers. The first introduces ESP. The second extends it to polarizable force fields.

1. Jiuyang Liang, Libin Lu, Alex Barnett, Leslie Greengard and Shidong Jiang. *Accelerating molecular dynamics simulations using fast Ewald summation with prolates*. Nature Communications **17**, 6681 (2026). [doi:10.1038/s41467-026-73232-8](https://doi.org/10.1038/s41467-026-73232-8)
2. Jiuyang Liang, Libin Lu, Alex Barnett, Leslie Greengard and Shidong Jiang. *Accelerating polarizable molecular dynamics using fast Ewald summation with prolates*. Preprint (2026).

## License

The plugin is under the LGPL 3.0 or later. [LICENSE](../LICENSE) gives the scope of each license, and [NOTICE](../NOTICE) credits the upstream projects.
