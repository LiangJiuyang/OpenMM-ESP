# OpenMM-ESP user guide

This guide describes how to build, test and use the CUDA solvers for Ewald summation with prolates (ESP) in this fork of OpenMM. ESP computes long-range interactions in periodic systems. Like particle mesh Ewald (PME), it evaluates one part of each interaction directly for pairs within a cutoff and the other part on a Fourier mesh. ESP constructs the functions for this division from prolate spheroidal wave functions (PSWFs). At the same cutoff and accuracy, its mesh for the electrostatic interactions has fewer points than that of PME.

This fork is based on the OpenMM development version of 2 June 2026 ([commit 5ae1e72a](https://github.com/openmm/openmm/commit/5ae1e72a)). This version includes the fixes of OpenMM 8.5.1 and 8.5.2. The water examples of the [paper on polarizable force fields](../../README.md#citation) use separate builds. The [page of these examples](../../esp-pol-c5/README.md) describes how to build and run them.

[Supported configurations](#supported-configurations) · [Build and test](#build-and-test) · [Select ESP](#select-esp) · [HIPPO presets](#hippo-esp-presets) · [Fixed-charge systems](#fixed-charge-coulomb-and-lj-dispersion) · [Algorithms](#algorithms) · [Benchmarks](#benchmarks)

## Terms and notation

| Term | Meaning in this guide |
|---|---|
| PME | Particle mesh Ewald for Coulomb or multipole interactions |
| LJPME | PME for the Coulomb interaction and for the r⁻⁶ dispersion of the Lennard-Jones (LJ) potential |
| Direct space | The part of an interaction that is evaluated for pairs within the cutoff |
| Reciprocal space | The part of an interaction that is evaluated on the mesh with fast Fourier transforms (FFTs) |
| Splitting function | The function that divides an interaction between direct space and reciprocal space |
| Spreading window, window | The function that spreads the charges, multipoles or dispersion coefficients of the particles onto the mesh. It also interpolates from the mesh to the particles. |
| Order | The number of mesh points that the window covers along each axis. The label P5 denotes order five. |
| C², C³ and C⁵ ESP | ESP with two, three or five continuous derivatives of the splitting function and the window. The names of kernels and files use C2, C3 and C5. |
| Preset | A predefined set of ESP parameters for HIPPO. The function `create_hippo_esp_context` applies it. |
| Cutoff | The distance set with `setCutoffDistance()` of the force. For AMOEBA it is the electrostatic cutoff. |
| Ewald error tolerance, tolerance | The value set with `setEwaldErrorTolerance()`. It selects the parameters of PME and ESP. It is not the resulting force error. |
| α | The splitting parameter of PME in nm⁻¹ |
| Relative RMS force error | The root mean square of the force differences over all atoms, divided by the root mean square of the reference forces |
| Speedup | The time of PME or LJPME divided by the time of ESP |
| OpenMM 8.5.0 | The official release of OpenMM |
| This fork | The code in this repository |

## Supported configurations

ESP is supported on the CUDA platform with one device per `Context`. PME remains the default kernel of every force. The table lists the forces that support ESP and the available precision modes.

| Periodic force | CUDA precision |
|---|---|
| Fixed charges (`NonbondedForce`) with PME or LJPME, C² and C³ ESP | single, mixed, double |
| AMOEBA (`AmoebaMultipoleForce`) with direct, mutual or extrapolated polarization | single, mixed |
| HIPPO (`HippoNonbondedForce`) | single, mixed, double |

The Ewald error tolerance must lie in the following ranges:

- AMOEBA and HIPPO with `ESPKernel`: from 5 × 10⁻⁷ to 0.1
- AMOEBA and HIPPO with `ESPC5Kernel`: from 10⁻⁵ to 0.1
- Fixed charges: 10⁻⁵ or larger

The creation of a `Context` fails for a tolerance outside these ranges. It also fails for AMOEBA ESP in double precision and for ESP on more than one device. On platforms other than CUDA it fails for AMOEBA and fixed-charge ESP. The kernel `ESPC5Kernel` for HIPPO also requires CUDA. The kernel `ESPKernel` for HIPPO can also run on the OpenCL and HIP platforms. The dispersion interaction then uses PME. HIPPO ESP has been validated only on the CUDA platform.

## Build and test

Run all commands of this guide from the root directory of the repository. The first two build commands create this directory and change to it.

### Requirements

The complete Python package requires the following software:

- CUDA
- a C++17 compiler
- CMake 3.20 or later
- Python with NumPy, Cython and setuptools
- SWIG and Doxygen

The Python wrappers also require the AMOEBA, RPMD and Drude plugins of OpenMM. The three plugins are enabled by default. The build was tested on Rocky Linux 9 with GCC 13.3, CUDA 12.5 and Python 3.11.

### Build

Activate a dedicated Python environment first. The last command installs the `openmm` package into the active environment.

```sh
git clone --branch main https://github.com/LiangJiuyang/OpenMM-ESP.git
cd OpenMM-ESP
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release \
  -DCMAKE_INSTALL_PREFIX="$PWD/install" \
  -DPYTHON_EXECUTABLE="$(command -v python)" \
  -DOPENMM_BUILD_CUDA_LIB=ON -DOPENMM_BUILD_OPENCL_LIB=OFF \
  -DOPENMM_BUILD_HIP_LIB=OFF -DOPENMM_BUILD_CUDA_TESTS=ON \
  -DOPENMM_BUILD_CUDA_DOUBLE_PRECISION_TESTS=ON
cmake --build build --parallel 8
cmake --install build
cmake --build build --target PythonInstall
```

### Tests that require a GPU

The following command runs the C++ tests of the ESP solvers and of the force serialization:

```sh
ctest --test-dir build --output-on-failure \
  -R 'Test(Cuda(FixedChargeEsp|DispersionPME|AmoebaEspMultipole|HippoNonbondedForce|HippoEspDispersion|GridConvolution|EspPswfTables|EspDispersionSplit)|Serialize(NonbondedForce|AmoebaMultipoleForce|HippoNonbondedForce))'
```

Two Python scripts test the installed package:

- `python tools/esp/smoke.py` creates four Contexts in one process, for AMOEBA and HIPPO with PME and ESP. It checks that they can be used together. It also minimizes the energy of overlapping atoms with ESP.
- `python tools/esp/amoeba_large_mutual.py` checks the ESP forces of a large AMOEBA water box with mutual polarization against converged PME in double precision.

### Tests without a GPU

The following scripts check the coefficients, the damping functions and the presets on the CPU. They require Python, NumPy, SciPy, setuptools and a C++17 compiler. They do not require a GPU or an OpenMM installation.

```sh
python tools/esp/test_amoeba_c5_coefficients.py
python tools/esp/test_hippo_c5_coefficients.py
python tools/esp/test_hippo_damping.py
python tools/esp/test_hippo_plain_coefficients.py
python tools/esp/test_hippo_c3_coefficients.py
python tools/esp/test_hippo_p5_coefficients.py
python tools/esp/test_hippo_presets.py
python tools/esp/test_hippo_p6_coefficients.py
python tools/esp/test_hippo_p6_runtime.py
python tools/esp/test_hippo_pme_profiles.py
```

Two of these tests depend on the compiler and the processor:

- `test_hippo_plain_coefficients.py` compares coefficients with stored reference values. The reference values were generated with GCC 13.3 on x86-64 Linux. Use the same environment for this test. On macOS with an arm64 processor, small high-order coefficients can differ from the reference values by more than the tolerance of the test.
- `test_hippo_p6_coefficients.py` requires bitwise agreement of two versions of a table lookup. With floating-point contraction enabled, this comparison failed with Apple Clang 21 on arm64. It passed with GCC 15 on arm64 and with Clang 21 for x86-64.

The [validation page](VALIDATION.md) reports the test results.

## Select ESP

The kernel is a property of the force. Select it with `setReciprocalSpaceKernelType()` before you create the `Context`. The following sections describe AMOEBA and HIPPO. The section on [fixed-charge systems](#fixed-charge-coulomb-and-lj-dispersion) describes `NonbondedForce`.

In the examples of this guide, `system` is a periodic `System` that contains the force to be configured. The variables `integrator` and `topology` are the integrator and the `Topology` of the simulation.

Compare the forces of a new system with a converged reference to select the cutoff and the tolerance. PME in double precision with a tolerance of 10⁻⁷ is a suitable reference.

### AMOEBA

`AmoebaMultipoleForce` provides two ESP kernels. The following example selects `ESPKernel`:

```python
from openmm import AmoebaMultipoleForce

force = next(f for f in system.getForces() if isinstance(f, AmoebaMultipoleForce))
force.setNonbondedMethod(force.PME)
force.setReciprocalSpaceKernelType(force.ESPKernel)
force.setEwaldErrorTolerance(1e-4)
```

`ESPC5Kernel` selects C⁵ ESP. It uses the splitting function and the window of the C⁵ results in the [paper on polarizable force fields](../../README.md#citation).

```python
force.setReciprocalSpaceKernelType(force.ESPC5Kernel)
force.setEwaldErrorTolerance(1e-5)
```

The two kernels select the window order and the mesh as follows:

| AMOEBA kernel | Window order | Mesh |
|---|---|---|
| `ESPKernel` | 4 to 8, selected from the tolerance | selected from the cutoff and the tolerance |
| `ESPC5Kernel` | 5 | at least nine points per cutoff distance at every tolerance |

The coefficients of `ESPC5Kernel` were determined for a tolerance of 10⁻⁵ and do not depend on the selected tolerance. A larger tolerance therefore does not reduce its computing time.

The two kernels were compared at a cutoff of 0.7 nm and a tolerance of 10⁻⁵. For a water box of 2,685 atoms, the relative RMS force error was 2.5 × 10⁻⁵ with `ESPKernel` and 4.3 × 10⁻⁵ with `ESPC5Kernel`. For the water box of 171,840 atoms it was 2.62 × 10⁻⁵ and 4.28 × 10⁻⁵. An MD step of this box was 1.4–1.5× faster with `ESPKernel` than with `ESPC5Kernel`. Further results are given in the [C⁵ ESP benchmarks](PERFORMANCE_BENCHMARKS.md#amoeba-with-c5-esp) and the [C⁵ ESP validation](VALIDATION.md#amoeba-c5-esp).

### HIPPO

ESP for `HippoNonbondedForce` is available in four forms:

- The [HIPPO ESP presets](#hippo-esp-presets) use C³ ESP with windows of order five. A function creates the `Context`.
- [C⁵ ESP](#hippo-with-c5-esp) uses windows of order five and finer meshes than the default preset. It is selected on the force and also works with `app.Simulation`.
- The plain window is a PSWF that is not multiplied by a taper function. It is selected on the force and also works with `app.Simulation`.
- The [explicit C³ configuration](HIPPO_C3_S6.md) uses coefficients that are loaded from files. It is available for one set of parameters.

The following example selects the plain window of order seven with automatic meshes for the Coulomb and dispersion interactions:

```python
from openmm import HippoNonbondedForce

force = next(f for f in system.getForces() if isinstance(f, HippoNonbondedForce))
force.setNonbondedMethod(force.PME)
force.setReciprocalSpaceKernelType(force.ESPKernel)
force.setEwaldErrorTolerance(1e-5)
force.setESPParameters(7, 0, 0, 0)           # order 7, automatic Coulomb mesh
force.setDispersionESPParameters(0, 0, 0)    # automatic dispersion mesh
```

The parameters have the following meaning:

- **Order.** The order can be set to 5, 6 or 7. It applies to both interactions. Zero selects the order from the tolerance. The automatic order is 7 for tolerances of 10⁻⁵ or larger. It is 9 or 10 for smaller tolerances. Orders 5 and 6 do not guarantee a specific accuracy.
- **Automatic mesh.** Three zeros select the mesh automatically. An automatic mesh has at least 16 points along each axis. It can be [slightly finer](#changes-of-the-periodic-box) than necessary.
- **Explicit mesh.** Each dimension must be at least twice the order. The solver increases it to the next supported FFT size. For example, `force.setESPParameters(6, 84, 84, 84)` and `force.setDispersionESPParameters(96, 96, 96)` select order six and two explicit meshes.

These settings are available in C++ and Python. They are saved with the serialized force. In HIPPO, the cutoff also applies to short-range interactions such as repulsion and charge transfer.

The explicit C³ configuration uses a Coulomb window of order seven, a dispersion window of order five and a mesh of 42³ points for each interaction. It requires mixed precision, a cutoff of 0.7 nm and a tolerance of 10⁻⁵. It does not change the default settings of HIPPO ESP. The C³ continuity applies to the splitting functions and the windows. It does not apply to the radial tables from which the direct-space Coulomb interaction is interpolated.

### HIPPO with C5 ESP

`ESPC5Kernel` selects C⁵ ESP for the electrostatic interactions and the dispersion. It uses the splitting functions and the windows of the C⁵ results in the [paper on polarizable force fields](../../README.md#citation).

```python
from openmm import HippoNonbondedForce

force = next(f for f in system.getForces() if isinstance(f, HippoNonbondedForce))
force.setNonbondedMethod(force.PME)
force.setReciprocalSpaceKernelType(force.ESPC5Kernel)
force.setEwaldErrorTolerance(1e-5)
```

- **Precision.** C⁵ ESP supports the single, mixed and double precision modes of the CUDA platform.
- **Order.** The order is always five. `setESPParameters()` accepts an order of 0 or 5.
- **Mesh.** The automatic meshes have at least 10.2 points per cutoff distance for the electrostatic interactions and 4.8 for the dispersion. They have at least 16 points along each axis. Explicit meshes are set as for the plain window. Each dimension must be at least 10 if the order is set to 5 and at least 14 if it is 0.
- **Tolerance.** The splitting functions, the windows and the automatic meshes do not depend on the tolerance. A larger tolerance therefore does not reduce the computing time.
- **Cutoff.** The benchmarks used cutoffs of 0.7 nm and [0.55 nm](PERFORMANCE_BENCHMARKS.md#hippo-at-a-cutoff-of-055-nm). Other cutoffs are supported. The relative error of the dispersion increases at shorter cutoffs. Verify the forces at cutoffs below 0.7 nm.

For two water boxes at a cutoff of 0.7 nm, the relative RMS force error was 7.4–7.5 × 10⁻⁵. The error of the induced dipoles was 1.4 × 10⁻⁵. Both values were measured in mixed precision. The [benchmark page](PERFORMANCE_BENCHMARKS.md#hippo-at-equal-accuracy) compares the time per step and the errors with those of the presets and PME.

### HIPPO damping functions

HIPPO modifies the interactions at short distances with damping functions. In mixed precision, the CUDA platform property `HippoDamping` selects how these functions are evaluated. The property applies to PME and ESP.

- `Standard` is the default. It uses single-precision expansions for pairs of water atoms at distances from 0.078 to 1.5 nm. It uses double precision for all other pairs.
- `Accurate` uses double precision for all pairs. Its force errors are nearly the same as those of `Standard`. It is considerably slower on GPUs with low double-precision throughput such as the L40S and the RTX PRO 6000 Blackwell.
- `Auto` uses compensated single-precision polynomials for pairs of water atoms at distances from 0.078 to 0.72 nm. This requires a GPU that reports a ratio of single-precision to double-precision throughput of at least 16. `Auto` uses double precision in all other cases.

The property has no effect in single or double precision. The single precision mode evaluates the damping functions in single precision. OpenMM 8.5.0 also does this in the mixed precision mode. The resulting rounding errors keep the relative RMS force error of PME and ESP above about 8 × 10⁻⁴ at every tolerance. The [preset guide](HIPPO_P5_PRESETS.md#optional-cuda-damping-policy) gives timings and errors for each value of the property.

### Changes of the periodic box

The mesh is selected when the `Context` is created. It is based on the default box vectors of the `System`. On the CUDA platform, the automatic meshes of all ESP kernels skip FFT sizes up to 400 for which a slightly larger size is faster or about as fast. This choice is based on timings in single and mixed precision. The mesh dimensions do not change when a barostat or `setPeriodicBoxVectors()` changes the box. The mesh spacing increases when the box expands, and the force error increases with it.

The table shows this effect for a system of 3,210 fixed charges with windows of order seven. It gives the relative RMS force error after all box vectors were lengthened.

| Increase in length | C³ ESP | C² ESP |
|---:|---:|---:|
| none | 2.8 × 10⁻⁵ | 2.3 × 10⁻⁵ |
| 10% | 4.6 × 10⁻⁵ | 1.1 × 10⁻⁴ |
| 20% | 1.6 × 10⁻⁴ | 4.8 × 10⁻⁴ |

If the box vectors have become longer by more than about 10%, call `system.setDefaultPeriodicBoxVectors()` with the current box vectors and create a new `Context`.

### Energy minimization

`LocalEnergyMinimizer` and `Simulation.minimizeEnergy()` support ESP. If the forces are too large for the numerical range of the GPU, OpenMM evaluates them on the CPU. This evaluation uses PME with the same cutoff and tolerance.

### PME parameters and serialization

Explicit PME parameters cannot be combined with ESP. This applies to `setPMEParameters()`, `setLJPMEParameters()`, `setDPMEParameters()`, `setAEwald()` and `setPmeGridDimensions()`. For ESP, `getPMEParametersInContext()` returns α = 0 and the dimensions of the ESP mesh.

A `System` without ESP settings is serialized in the standard OpenMM format.

## HIPPO ESP presets

The function `create_hippo_esp_context` in `openmm.app` creates a CUDA `Context` for periodic HIPPO in mixed precision. The force must use the nonbonded method `PME`. The presets use C³ splitting functions and C³ windows. The windows have order five. In the earlier [P6 presets](HIPPO_P6_PRESETS.md) the window for the electrostatic interactions has order six.

```python
from openmm.app import create_hippo_esp_context
context = create_hippo_esp_context(system, integrator, properties={"DeviceIndex": "0"})
```

By default the function uses `preset="auto"` and `accuracy="pme"`. It selects the Coulomb and dispersion meshes from the box, the cutoff and the tolerance. It uses `Standard` damping.

OpenMM does not include a force field file for HIPPO. For a first test, the function `hippo_system(2, 0.7, 1e-5)` in [espbench.py](../../tools/esp/espbench.py) builds a periodic water box of 21,480 atoms.

### Accuracy settings

The argument `accuracy` accepts two values:

- `"pme"` is the default. It requires `Standard` damping.
- `"high"` uses finer meshes than `"pme"` and different coefficients of the splitting functions. It uses `Accurate` damping by default. On GPUs with low double-precision throughput, `properties={"HippoDamping": "Auto"}` reduces the computing time.

For two water boxes at a cutoff of 0.7 nm and a tolerance of 10⁻⁵, the relative RMS force error was 3.67 × 10⁻⁴ with `"pme"` and below 10⁻⁴ with `"high"`. The reference was PME in double precision. The [benchmark page](PERFORMANCE_BENCHMARKS.md#hippo-at-equal-accuracy) lists the timings and the errors.

### Named presets

The presets `H-21k-P5` and `H-171k-P5` select fixed meshes for water boxes of 21,480 and 171,840 atoms. They also set the cutoff to 0.7 nm and the tolerance to 10⁻⁵. The switching distance and the extrapolation coefficients of the polarization are set to the values of the benchmarks. Use these presets to reproduce the benchmarks of the two boxes. The [preset guide](HIPPO_P5_PRESETS.md) lists the parameters and the measured errors of all presets. The [standalone plugin](https://github.com/LiangJiuyang/OpenMM-ESP/blob/standalone-esp-plugin/standalone/README.md) for the OpenMM 8.5.0 wheels provides the same presets through `openmmesp.create_hippo_esp_context`.

### Use with Simulation

The function returns a `Context`. `app.Simulation` always creates its own `Context` and cannot use the presets. Select C⁵ ESP on the force instead:

```python
import openmm
from openmm import app

force.setReciprocalSpaceKernelType(force.ESPC5Kernel)
force.setEwaldErrorTolerance(1e-5)
simulation = app.Simulation(topology, system, integrator, openmm.Platform.getPlatformByName("CUDA"),
                            {"Precision": "mixed"})
```

### Reuse of a System

The function sets the window order of the force in the `System` to that of the preset, which is five by default. The coefficients of the preset belong only to the `Context` that the function returns. They are not part of the `System` or its XML file.

Any other `Context` of the same `System` uses the plain window of this order, which is less accurate. For a water box of 2,685 atoms, the relative RMS force error was 2.6 × 10⁻³ with the plain window of order five and 3.1 × 10⁻⁴ with the preset. After you load a `System` from XML, call the function again or select C⁵ ESP as shown above. A named preset also stores its fixed meshes in the force. Before you select C⁵ ESP for such a `System`, restore the automatic meshes with `force.setESPParameters(0, 0, 0, 0)` and `force.setDispersionESPParameters(0, 0, 0)`.

## Fixed-charge Coulomb and LJ dispersion

`NonbondedForce` supports C² and C³ ESP on the CUDA platform. This includes the forces that `ForceField.createSystem()` creates. Select the kernel before you create the `Context`:

```python
from openmm import NonbondedForce

force = next(f for f in system.getForces() if isinstance(f, NonbondedForce))
force.setNonbondedMethod(NonbondedForce.LJPME)
force.setReciprocalSpaceKernelType(NonbondedForce.ESPC2Kernel)  # ESPKernel selects C3
force.setESPParameters(5)  # Five mesh points per axis for both reciprocal transforms
force.setCutoffDistance(0.9)  # nm
force.setEwaldErrorTolerance(1e-5)
```

### Options

- **Kernel.** `ESPC2Kernel` selects C² ESP and `ESPKernel` selects C³ ESP. The default is `PMEKernel`, the standard PME and LJPME of OpenMM.
- **Nonbonded method.** With `PME`, ESP applies to the Coulomb interaction and the LJ interaction uses its cutoff. With `LJPME`, ESP also applies to the attractive r⁻⁶ dispersion. The two interactions then use separate transforms with the same window and the same mesh. The direct-space part retains the repulsive LJ term, the Lorentz–Berthelot mixing rules and the potential shift of LJPME at the cutoff.
- **Order.** C² and C³ ESP support windows of order five and seven. The default is seven. It also applies to XML files that do not contain this setting.
- **Mesh.** `force.setESPParameters(5, nx, ny, nz)` specifies the mesh. Each dimension must be at least equal to the order. The solver increases it to the next supported FFT size.

The kernel, the order and the requested mesh are saved in the XML files of the force and the `System`. ESP cannot be combined with explicit PME parameters or with the platform property `UseCpuPme`.

### Automatic mesh

The automatic mesh follows from the initial box and the cutoff. It does not depend on the tolerance. The table gives the nominal mesh spacing. The mesh can be [slightly finer](#changes-of-the-periodic-box).

| Fixed-charge ESP | Window of order five | Window of order seven (default) |
|---|---:|---:|
| C² | cutoff/7 | cutoff/4.65 |
| C³ | cutoff/8 | cutoff/5 |

Spreading and interpolation each access 125 mesh points per atom with order five and 343 with order seven. Order five generally requires a finer mesh for a similar force error. The computing time also depends on the FFT dimensions and the GPU.

`force.getPMEParametersInContext(context)` returns the mesh of the Coulomb interaction. `force.getLJPMEParametersInContext(context)` returns the mesh of the dispersion. Both functions return α = 0 for ESP. For LJPME with `PMEKernel`, they return the separate values of α and the separate meshes of the two interactions.

Compare the forces of a new system with converged PME or LJPME. Specify a finer mesh if the force error must be smaller.

### Accuracy tests

The program `TestCudaFixedChargeEsp` evaluates nine particles in rectangular and triclinic cells. It covers the Coulomb interaction, the dispersion and their combination. It also checks exclusions, scaled 1–4 interactions, parameter updates, force groups and the agreement of a force with the finite difference of the energy.

The first table gives the maximum errors of ESP over 24 comparisons for each row. The reference is PME or LJPME on the Reference platform with a tolerance of 10⁻⁷. The comparisons used an earlier version of the ESP kernels on an H100 PCIe in single, mixed and double precision.

| Fixed-charge ESP | Maximum relative RMS force error | Maximum absolute energy difference (kJ/mol) |
|---|---:|---:|
| C² | 5.87141 × 10⁻⁵ | 0.000419001 |
| C³ | 4.71267 × 10⁻⁵ | 0.000294435 |

The second table compares C² and C³ ESP on the same two meshes. The system is a cubic TIP3P water box of 3.0 nm with 2,685 atoms and a cutoff of 0.9 nm. The windows have order seven. The entries are relative RMS force errors in mixed precision on an H200. The reference is LJPME on the CUDA platform in mixed precision with a tolerance of 10⁻⁷. Bold type marks the automatic mesh of each kernel.

| Mesh for Coulomb and dispersion | Mesh points | C² | C³ |
|---|---:|---:|---:|
| 16 × 16 × 16 | 4,096 | **1.83 × 10⁻⁵** (default) | 2.69 × 10⁻⁵ |
| 18 × 18 × 18 | 5,832 | 1.33 × 10⁻⁵ | **1.73 × 10⁻⁵** (default) |

The automatic mesh of C² ESP has 29.8% fewer points than that of C³ ESP in this box. On the automatic meshes, the energy per atom differed from that of LJPME by +1.37 × 10⁻⁵ kJ/mol for C² and by −1.15 × 10⁻⁵ kJ/mol for C³. The systems with all four combinations of kernel and mesh were restored from XML. Each then completed 100 Verlet steps of 1 fs with constraints. Their final forces and energies were finite.

The following commands run the nine-particle tests, the serialization tests and the tests of water boxes:

```sh
ctest --test-dir build --output-on-failure -R 'TestCudaFixedChargeEsp|TestSerializeNonbondedForce'
python tools/esp/test_fixed_charge_esp_water.py --order 5
python tools/esp/test_fixed_charge_esp_water.py --order 7
```

## Algorithms

This section describes the implementation for developers. It is not required for the use of the solvers.

### AMOEBA and HIPPO

The AMOEBA and HIPPO solvers use PSWFs to divide the long-range interactions between direct space and reciprocal space. They evaluate the reciprocal-space part with FFTs on a mesh.

- **AMOEBA.** Multipoles and induced dipoles require derivatives of the window. The solver differentiates the polynomials of the window analytically. For a periodic cell with a net charge, the energy includes the neutralizing background.
- **HIPPO.** `ESPKernel` uses a plain PSWF window and the analytic derivatives of its fitted polynomial. `ESPC5Kernel` uses built-in C⁵ splitting functions and windows. The function `create_hippo_esp_context` replaces the functions of `ESPKernel` with those of the C³ presets. The long-range r⁻⁶ dispersion has its own ESP mesh on the CUDA platform. The direct-space part is tabulated at 4,096 points. In single and mixed precision without the property `DeterministicForces`, the CUDA pair kernels use cubic polynomials on 128 segments that were fitted to these points.

### Splitting functions and windows for fixed charges

The splitting function of C² ESP matches the value and the first two derivatives of each interaction at the cutoff. The derivatives of its window up to second order are zero at both ends of the window. The script [fixed_charge_c2.py](../../tools/esp/fixed_charge_c2.py) generates the splitting functions for Coulomb and dispersion, the window of order seven and the Fourier table of the dispersion. It writes them to the file given by `--output`.

C³ ESP uses the [HIPPO C³ coefficients](HIPPO_C3_S6.md) for its splitting functions, its window of order seven and the Fourier table of the dispersion.

The windows of order five were fitted separately for C² and C³ ESP. They have the following properties:

- The window values at the mesh points sum to one for every particle position.
- Neighboring polynomials join with two continuous derivatives for C² and three for C³.
- The force error due to aliasing is minimized over the Fourier modes that the Coulomb splitting function retains.
- The polynomials have degree eight for C² and degree five for C³.

Spreading, force interpolation and the deconvolution in Fourier space use the same coefficients. Run `python tools/esp/fixed_charge_p5.py` to check the coefficients. The option `--output coefficients.txt` generates them again and requires SciPy.

### Direct-space evaluation for fixed charges

The direct-space part is computed from polynomials for the gradient of the reciprocal-space potential. The variable is `u = (1-z)(1 + a*z)` with `z = (r/cutoff)^2`. The constant `a` has one value for C² and another for C³ ESP. The degree is eight for C² and nine for C³ for both interactions. Integration of the gradient gives the potential. The fit preserves the value at the origin, which determines the self energy. It also preserves the derivatives at the cutoff up to order two for C² and order three for C³.

In single and mixed precision, the form of the polynomial depends on the CUDA compute capability of the GPU:

- **Polynomial in `t = s + βs²` with `s = 1-z`.** The constant β has one value for C² and another for C³ ESP. Single-precision polynomials in `t` represent the Coulomb and dispersion interactions of the regular pairs, which are all pairs that are not excluded. The energy evaluation reuses part of the force polynomial. This form applies to compute capability 9.0 (H100) and to all other GPUs that report a ratio of single-precision to double-precision throughput of at least 16. Compute capability 12.0 (RTX PRO 6000 Blackwell) is an exception. There the form applies only to the method `PME` without LJ interactions and to the method `LJPME`.
- **Compensated arithmetic.** Compensated single precision stores the rounding error of a value in a second single-precision number. On compute capability 12.0, excluded pairs in systems without LJ interactions use compensated single precision near the origin. Coulomb interactions that are combined with a cutoff LJ interaction use a form that is factored at the origin and the cutoff. This form is also evaluated in compensated single precision.
- **Polynomial in `u`.** Other GPUs use the polynomial in `u` or an equivalent form that is factored at the origin and the cutoff. The choice depends on the interaction.

Double precision uses the polynomial in `u`.

In single and mixed precision without the property `DeterministicForces`, the neighbor list records which atoms of each tile are close enough to interact. The pair kernel omits the other atoms.

The script `python tools/esp/fixed_charge_direct.py` checks the potentials, gradients, curvatures and endpoint constraints against the original splitting functions. It also computes a lower bound for the curvature error of polynomials with a degree lower by one.

### Reciprocal-space evaluation for fixed charges

The FFT dimensions are determined from the initial periodic cell. When the box changes, the GPU recomputes the influence function in double precision. This function contains the Fourier transforms of the splitting functions. The calculation includes a symmetrization at the Nyquist planes for triclinic cells. The deconvolution factors of the window along each axis do not depend on the box and are reused.

In single and mixed precision, the kernels divide the mesh into bricks of 4 to 8 points along each axis. The atoms are sorted by brick. All atoms of a brick are spread and interpolated together while the mesh points of the brick are held in shared memory. The FFT kernels omit all wave vectors for which the influence function is zero. They include the multiplication by the influence function.

On GPUs without high-bandwidth memory (HBM), a large mesh is processed in slabs along the first axis. The particles of one slab are spread and the mesh points are transformed along the third axis before the next slab starts. On an L40S and an RTX PRO 6000 Blackwell, the mesh points of a slab thus remain in the L2 cache between these two steps. AMOEBA and HIPPO use the same method.

Separate kernels for spreading, FFT, convolution and interpolation are used in the following cases:

- The precision is double.
- The property `DeterministicForces` is set.
- A mesh dimension is not a product of two supported radices.
- The bricks would require more than about 2 GB of memory.

These separate kernels have two further properties. With the nonbonded method `PME` in single and mixed precision without `DeterministicForces`, eight GPU threads process the window of one particle during spreading. For systems with more than 15,000 particles and nonzero charges, the spatial order of the particles is reused for 16 successive evaluations. Both interactions of LJPME share this order. The mesh positions and the weights are always computed from the current coordinates. The interpolation combines each row of mesh values with the window and its derivative and obtains all three force components.

## Benchmarks

The following benchmarks used one GPU and the mixed precision mode of the CUDA platform. The GPU models were the NVIDIA H100 PCIe, the NVIDIA RTX PRO 6000 Blackwell Server Edition and the NVIDIA L40S. The HIPPO timings of 23 December 2026 used kernels of the same speed as the current ones. All other timings in this section were measured in November 2026 with earlier kernels. The current kernels are faster. The [benchmark page](PERFORMANCE_BENCHMARKS.md) contains further measurements, including current timings for [AMOEBA with C⁵ ESP](PERFORMANCE_BENCHMARKS.md#amoeba-with-c5-esp).

A complete molecular dynamics (MD) step includes all forces and the integration. For the fixed-charge systems, the time of a force evaluation at fixed coordinates was measured instead.

### HIPPO molecular dynamics

The table compares C³ ESP with the PME of OpenMM 8.5.0 for HIPPO water. ESP used the default preset of `create_hippo_esp_context`. The column heads denote the PME of OpenMM 8.5.0 as "official PME". Each entry gives the time per step of PME, the time per step of ESP and the speedup.

| Water atoms | H100 PCIe, official PME → ESP (ms/step) | RTX PRO 6000 Blackwell, official PME → ESP (ms/step) | L40S, official PME → ESP (ms/step) |
|---|---:|---:|---:|
| 21,480 | 2.385 → 0.876 (2.7×) | 1.089 → 0.568 (1.9×) | 1.411 → 0.586 (2.4×) |
| 171,840 | 10.563 → 4.538 (2.3×) | 5.397 → 2.490 (2.2×) | 7.095 → 3.251 (2.2×) |

The times are means over five runs of complete MD steps of 1 fs at a cutoff of 0.7 nm. They were measured on 23 December 2026. The tolerance was 10⁻⁵ for ESP and 2 × 10⁻⁴ for PME. The relative RMS force error of both methods was below 10⁻³. The benchmark page lists [all runs, the errors and the PME of this fork](PERFORMANCE_BENCHMARKS.md#hippo-at-equal-accuracy).

In a separate test on the RTX PRO 6000 Blackwell, both methods used a tolerance of 10⁻⁵. The maximum errors of the forces, the induced dipoles and the potential energy were smaller with C³ ESP than with the PME of OpenMM 8.5.0. The test used ten configurations of 21,480 atoms and five of 171,840 atoms. These configurations were not used to calibrate the preset. The reference was PME in double precision. The preset guide describes the [meshes, the energy drift and earlier timings](HIPPO_P5_PRESETS.md#c3-at-official-pme-accuracy). It also reports the [accuracy for rectangular cells, triclinic cells and ethene in water](HIPPO_P5_PRESETS.md#automatic-mesh-validation).

### HIPPO with the high-accuracy preset

This benchmark compares ESP and the PME of this fork on one H100 PCIe. ESP used the parameters of the named presets for `accuracy="high"`. Both methods used a cutoff of 0.7 nm and a tolerance of 10⁻⁵. Each method ran 1,000 warm-up steps and 5,000 timed steps of 1 fs from the same initial state.

| Water box | ESP (ms/step) | PME (ms/step) | Speedup |
|---|---:|---:|---:|
| 21,480 atoms | 3.771 | 4.497 | 1.19× |
| 171,840 atoms | 15.720 | 26.478 | 1.68× |
| 1,374,720 atoms | 112.881 | 214.325 | 1.90× |

Both methods evaluated the damping functions in double precision. OpenMM 8.5.0 uses single precision for these functions. For the two smaller boxes, its PME took 3.123 and 21.180 ms/step at a tolerance of 10⁻⁵. Its relative RMS force error was 8.7 × 10⁻⁴, compared with 5.5 × 10⁻⁵ for the PME of this fork.

The largest system consists of 2 × 2 × 2 periodic copies of the box with 171,840 atoms. The [preset guide](HIPPO_P5_PRESETS.md) reports the force and dipole errors for five configurations, a comparison with PME at a cutoff of 1.0 nm and the validation of the installed builds. The benchmark page gives the [current timings](PERFORMANCE_BENCHMARKS.md#hippo-at-equal-accuracy).

### AMOEBA with ESPKernel

The table gives the speedup of `ESPKernel` over the PME of OpenMM 8.5.0 for complete MD steps of 1 fs in periodic water. The timed PME runs used a tolerance of 10⁻⁴. Their cutoff was 0.8 nm for 21,480 atoms and 0.9 nm for 171,840 atoms. The ESP runs used a tolerance of 10⁻⁵ and a cutoff of 0.6 nm. The relative RMS error of the multipole forces was below 10⁻⁴ for both methods on three configurations. The reference was PME in double precision with a cutoff of 1.2 nm and a tolerance of 10⁻⁷. The time per step is the median of ten blocks of 200 steps.

| Water model | Atoms | H100 PCIe | RTX PRO 6000 Blackwell |
|---|---:|---:|---:|
| AMOEBA2018 | 21,480 | 1.39× | 1.29× |
| AMOEBA2018 | 171,840 | 1.80× | 1.64× |

For 171,840 atoms on the RTX PRO 6000 Blackwell, the time per step was 17.98 ms with PME and 10.99 ms with ESP. The benchmark page lists the [settings, timings and accuracy checks](PERFORMANCE_BENCHMARKS.md#polarizable-water-on-h100-and-blackwell). These runs used earlier versions of the kernels. The [current timings](PERFORMANCE_BENCHMARKS.md#amoeba-timings-at-equal-accuracy) of `ESPKernel` were measured at a cutoff of 0.7 nm. They are compared with PME at a tolerance of 3 × 10⁻⁵, which requires a finer mesh.

### AMOEBA at matched force accuracy

The table gives the speedup of `ESPKernel` over the PME of OpenMM 8.5.0 on one H100 PCIe for three targets of the relative RMS force error. The first value applies to the evaluation of the AMOEBA multipole force. The value in parentheses applies to a complete MD step. Each method used the fastest combination of cutoff and tolerance that met the target.

| Water box | Target 10⁻³ | Target 10⁻⁴ | Target 10⁻⁵ |
|---|---:|---:|---:|
| 2,685 atoms | 1.11× (1.08×) | 1.09× (1.11×) | 1.06× (1.06×) |
| 21,480 atoms | 1.38× (1.36×) | 1.64× (1.56×) | 1.67× (1.63×) |
| 171,840 atoms | 1.85× (1.80×) | 2.09× (2.04×) | 1.90× (1.87×) |

For the target of 10⁻⁴, ESP used a cutoff of 0.6 nm and a tolerance of 3 × 10⁻⁵. The error of this setting is 1.02 × 10⁻⁴ for the configurations of the section [AMOEBA with ESPKernel](#amoeba-with-espkernel). The runs in that section therefore used a tolerance of 10⁻⁵. Their speedups are smaller.

### Fixed-charge ESP performance

The table summarizes the speedups for a TIP3P water box of 72,495 atoms with a cutoff of 0.9 nm. C² and C³ ESP used windows of order five. In this and the following two sections, PME and LJPME denote the standard kernels that `PMEKernel` selects. Their parameters were chosen to match the force and potential-energy errors of ESP on 12 calibration configurations. The speedup is the ratio of the median times per evaluation at fixed coordinates.

| Interaction | ESP | H100 PCIe, forces | H100 PCIe, forces and energy | RTX PRO 6000 Blackwell, forces | RTX PRO 6000 Blackwell, forces and energy |
|---|---|---:|---:|---:|---:|
| Coulomb | C² | 2.55× | 2.46× | 2.09× | 1.83× |
| Coulomb | C³ | 2.96× | 2.90× | 2.10× | 1.81× |
| Coulomb + LJ dispersion | C² | 2.10× | 1.74× | 2.06× | 1.84× |
| Coulomb + LJ dispersion | C³ | 1.79× | 1.51× | 1.83× | 1.68× |

The largest reduction in time occurs in reciprocal space. For Coulomb forces with C³ ESP, the reciprocal-space time decreased from 0.5412 to 0.1137 ms on the H100 PCIe. It decreased from 0.2459 to 0.0689 ms on the RTX PRO 6000 Blackwell.

For Coulomb and dispersion forces on the RTX PRO 6000 Blackwell, the direct-space time was 0.1333 ms with C² ESP and 0.1359 ms with C³ ESP. It was 0.1423 and 0.1393 ms with the corresponding LJPME settings.

The following two sections give the results on the H100 PCIe. The benchmark page gives the results on the RTX PRO 6000 Blackwell for [Coulomb](PERFORMANCE_BENCHMARKS.md#blackwell-charge-only-pme) and for [Coulomb and dispersion](PERFORMANCE_BENCHMARKS.md#blackwell-ljpme-pair-profiles).

### Fixed-charge Coulomb on H100 PCIe

This benchmark evaluates the Coulomb interaction in the TIP3P water box of 72,495 atoms at fixed coordinates. The cutoff was 0.9 nm and the charge spreading used the default settings. The ESP windows and the B-splines of PME both have order five.

The errors were measured on 12 calibration configurations against PME in double precision with a mesh of 756³ points. The force error is the relative RMS force error. The energy error is the maximum absolute error of the potential energy per atom. For each kind of ESP, the table lists the fastest PME setting among the preselected candidates with closely matched errors. The ratio of the PME error to the ESP error was 1.013 for the forces and 0.986 for the energy with C² ESP. It was 0.986 and 1.027 with C³ ESP.

| ESP | ESP mesh | PME α (nm⁻¹) / mesh | Evaluation | ESP direct / reciprocal / total (ms) | PME direct / reciprocal / total (ms) | Reduction in total time |
|---|---:|---:|---|---:|---:|---:|
| C² | 70³ | 3.686514 / 192³ | Forces only | 0.1866 / 0.1102 / **0.2016** | 0.2275 / 0.4329 / **0.5139** | 60.8% |
| C² | 70³ | 3.686514 / 192³ | Forces and energy | 0.2288 / 0.1284 / **0.2423** | 0.2529 / 0.5100 / **0.5964** | 59.3% |
| C³ | 80³ | 3.603500 / 200³ | Forces only | 0.1861 / 0.1137 / **0.2084** | 0.2314 / 0.5412 / **0.6160** | 66.2% |
| C³ | 80³ | 3.603500 / 200³ | Forces and energy | 0.2321 / 0.1304 / **0.2466** | 0.2572 / 0.6347 / **0.7149** | 65.5% |

The times are medians over 12 interleaved rounds. Each timing block consisted of 60 warm-up evaluations and 400 timed evaluations. The direct-space and reciprocal-space calculations can overlap in time. The total time was therefore measured separately with both force groups active. The last column is the median of the reductions in the individual rounds.

The meshes of C² and C³ ESP contain 4.85% and 6.40% of the mesh points of the corresponding PME settings. This reduces the cost of the FFTs and the convolution. The reciprocal-space time decreased by 74.5–79.4% in the four comparisons. The direct-space time decreased by 9.5–19.6%.

GPU kernel times were measured with NVIDIA Nsight Systems for forces and energy with C³ ESP. The kernel for the regular pairs took 130.2 µs with ESP and 118.5 µs with PME. The clearing of GPU buffers in the same direct-space evaluation took 2.9 µs with ESP and 35.6 µs with PME.

### Fixed-charge Coulomb and LJPME on H100 PCIe

This benchmark evaluates the Coulomb interaction and the LJ dispersion in the same water box of 72,495 atoms. The cutoff was 0.9 nm and the charge spreading used the default settings. C² and C³ ESP used windows of order five. LJPME used separate values of α and separate meshes for the two interactions.

The LJPME parameters were selected as follows:

1. The search covered 7,510 Coulomb settings and 4,254 dispersion settings. The errors of 2,740 complete combinations were measured on 12 calibration configurations.
2. The reference was LJPME in double precision with α = 5.6 nm⁻¹ for both interactions. It used meshes of 756³ points for Coulomb and 378³ points for dispersion.
3. Combinations qualified if both errors over all calibration configurations matched those of ESP within a factor of 1.05. The errors were the relative RMS force error and the maximum absolute error of the potential energy per atom.
4. The qualified combinations were checked on eight further configurations and against a second and finer reference.
5. The fastest combination in preliminary timings was selected for each kind of ESP. The criterion was the geometric mean of the times for forces only and for forces and energy.

| ESP and mesh (both interactions) | LJPME Coulomb α (nm⁻¹) / mesh | LJPME dispersion α (nm⁻¹) / mesh | Evaluation | ESP direct / reciprocal / total (ms) | LJPME direct / reciprocal / total (ms) | Reduction in total time |
|---|---:|---:|---|---:|---:|---:|
| C² · 70³ | 3.85 / 144³ | 3.87501 / 84³ | Forces only | 0.2196 / 0.1742 / **0.2698** | 0.2524 / 0.4498 / **0.5676** | 52.5% |
| C² · 70³ | 3.85 / 144³ | 3.87501 / 84³ | Forces and energy | 0.2921 / 0.1930 / **0.3724** | 0.2969 / 0.5025 / **0.6487** | 42.6% |
| C³ · 80³ | 3.78 / 128³ | 3.7206 / 70³ | Forces only | 0.2260 / 0.1878 / **0.2885** | 0.2437 / 0.3930 / **0.5174** | 44.3% |
| C³ · 80³ | 3.78 / 128³ | 3.7206 / 70³ | Forces and energy | 0.2985 / 0.2054 / **0.3882** | 0.2869 / 0.4371 / **0.5857** | 33.7% |

The timing protocol and the definition of the last column are those of the Coulomb benchmark above.

The next table gives the ratio of the LJPME error to the ESP error. The held-out configurations were not used in the selection.

| Configurations | C², force / energy | C³, force / energy |
|---|---:|---:|
| 12 calibration configurations | 1.000 / 0.954 | 0.979 / 1.014 |
| 9 held-out configurations | 0.999 / 0.945 | 0.978 / 1.040 |
| 9 held-out configurations, attractive r⁻⁶ term only | 8.21 / 7.31 | 16.18 / 20.26 |

The Coulomb and dispersion energy errors of LJPME partly cancel in this water box. The last row therefore lists the error ratios of the attractive r⁻⁶ term separately.

ESP reduced the reciprocal-space time by 0.205–0.310 ms per evaluation in the four comparisons. The change in direct-space time ranged from an increase of 0.012 ms to a decrease of 0.033 ms. For C³ ESP, the Coulomb mesh is smaller than that of LJPME (80³ instead of 128³). The dispersion mesh is larger (80³ instead of 70³). The reciprocal-space times include both meshes.

### Benchmark tools

The script `tools/esp/espbench.py` compares PME and ESP at matched accuracy for AMOEBA and HIPPO water. The options `--tiles 1`, `--tiles 2` and `--tiles 4` select boxes of 2,685, 21,480 and 171,840 atoms. The script generates configurations and converged PME references. It measures the force error for lists of cutoffs and tolerances. It measures the time of the electrostatic force alone or of the complete system. HIPPO runs with this fork use `Standard` damping for PME and ESP.

Two further scripts evaluate the results:

- `tools/esp/select_candidates.py` lists the largest tolerance that meets an accuracy target for each method and cutoff.
- `tools/esp/working_points.py` selects the fastest timed setting that meets the target for the timed system.

On systems without address-space randomization, concurrent OpenMM processes can use the same name for a temporary kernel file. A process can then load the kernel of another process. This fork adds the process ID to the file name. `espbench.py` also assigns a separate temporary directory to each process.
