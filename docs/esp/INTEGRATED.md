# Integrated ESP solvers for OpenMM

This guide covers the CUDA solvers built from the [repository root](../../README.md). They are based on the OpenMM development version of 2 June 2026, [commit 5ae1e72a](https://github.com/openmm/openmm/commit/5ae1e72a), which includes the fixes of OpenMM 8.5.1 and 8.5.2. Run shell commands there unless the example starts with a fresh clone. To reproduce the paper's water examples with its own builds, use the [ESP-POL launcher](../../esp-pol-c5/README.md) and its separate build instructions.

[Build and test](#build-and-test) · [AMOEBA and HIPPO](#select-esp) · [HIPPO presets](#hippo-esp-presets) · [Fixed-charge systems](#fixed-charge-coulomb-and-lj-dispersion) · [Benchmarks](#benchmarks)

| ESP configuration | CUDA precision |
|---|---|
| Fixed-charge periodic PME and LJPME, C2 and C3 | single, mixed, double |
| AMOEBA periodic with direct, mutual or extrapolated polarization | single, mixed |
| HIPPO periodic | single, mixed, double |

ESP runs on the CUDA platform with one device per Context. AMOEBA and fixed-charge ESP on other platforms, double-precision AMOEBA and multi-device Contexts are rejected when the Context is created. HIPPO ESP also runs on OpenCL and HIP, with PME for the dispersion, but it has been validated only on CUDA. AMOEBA and HIPPO ESP support Ewald error tolerances from 5e-7 to 0.1. C⁵ ESP for AMOEBA supports tolerances from 1e-5 to 0.1.

## Build and test

A Release build with CUDA, a C++17 compiler, CMake 3.20 or later, Python, NumPy, Cython, setuptools, SWIG and Doxygen is required for the complete Python package. Python wrappers also require the standard RPMD and Drude plugins, which remain enabled by default. The build was tested on Rocky Linux 9 with GCC 13.3, CUDA 12.5 and Python 3.11.

Activate a dedicated Python environment first. The last build step installs the `openmm` package into it.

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
ctest --test-dir build --output-on-failure \
  -R 'Test(Cuda(FixedChargeEsp|DispersionPME|AmoebaEspMultipole|HippoNonbondedForce|HippoEspDispersion|EspPswfTables|EspDispersionSplit)|Serialize(NonbondedForce|AmoebaMultipoleForce|HippoNonbondedForce))'
```

Run `python tools/esp/amoeba_large_mutual.py` for the large-system regression. The script `python tools/esp/smoke.py` checks that four AMOEBA/HIPPO PME/ESP Contexts coexist.

Run the host regressions with Python, NumPy, SciPy, setuptools and a C++17 compiler. They run without a GPU or an OpenMM installation.

```sh
python tools/esp/test_amoeba_c5_coefficients.py
python tools/esp/test_hippo_damping.py
python tools/esp/test_hippo_plain_coefficients.py
python tools/esp/test_hippo_c3_coefficients.py
python tools/esp/test_hippo_p5_coefficients.py
python tools/esp/test_hippo_presets.py
python tools/esp/test_hippo_p6_coefficients.py
python tools/esp/test_hippo_p6_runtime.py
python tools/esp/test_hippo_pme_profiles.py
```

The plain-window reference was generated with GCC 13.3 on x86-64 Linux. Use that environment for the fixture comparison. On macOS arm64, the small trailing coefficients can differ beyond the fixture tolerance. The P6 fast-contraction lookup also differed with Apple Clang 21 on arm64. The same bitwise test passed with GCC 15 on arm64 and Clang 21 targeting x86-64. Both checks run on the host.

CUDA tests require a GPU. [Validation results](VALIDATION.md)

## Select ESP

The integrated build uses PME by default. To enable periodic ESP, configure the `AmoebaMultipoleForce` or `HippoNonbondedForce` before creating the `Context`.

```python
from openmm import AmoebaMultipoleForce

force = next(f for f in system.getForces() if isinstance(f, AmoebaMultipoleForce))
force.setNonbondedMethod(force.PME)
force.setReciprocalSpaceKernelType(force.ESPKernel)
force.setEwaldErrorTolerance(1e-4)
```

`AmoebaMultipoleForce` also offers C⁵ ESP. Its split and assignment window have five continuous derivatives. They are the ones used for the C⁵ results in the paper.

```python
force.setReciprocalSpaceKernelType(force.ESPC5Kernel)
force.setEwaldErrorTolerance(1e-5)
```

| AMOEBA kernel | Mesh points per axis covered by the window | Mesh |
|---|---|---|
| `ESPKernel` | 4 to 8, from the tolerance | from the cutoff and tolerance |
| `ESPC5Kernel` | 5 | at least nine points per cutoff distance at every tolerance |

`ESPC5Kernel` always uses the coefficients made for a tolerance of 1e-5, so a looser tolerance does not make it faster. With a 0.7 nm cutoff and a tolerance of 1e-5, the relative force errors for 2,685 water atoms were 2.5e-5 with `ESPKernel` and 4.3e-5 with `ESPC5Kernel`. For 171,840 water atoms on an H100 PCIe, a step took 12.2 and 17.0 ms. [Benchmarks](PERFORMANCE_BENCHMARKS.md#amoeba-with-c5-esp) · [Validation](VALIDATION.md#amoeba-c5-esp)

The mesh is chosen when the Context is created, from the default box vectors of the `System`. It does not change when a barostat or `setPeriodicBoxVectors()` changes the box, so the accuracy decreases if the box grows. In a test with 3,210 charges and the seven-point fixed-charge windows, box vectors that were 10% longer raised the relative force error from 2.8e-5 to 4.6e-5 with C3 and from 2.3e-5 to 1.1e-4 with C2. At 20% it was 1.6e-4 and 4.8e-4. If the box has grown by more than about 10%, call `system.setDefaultPeriodicBoxVectors()` with its present vectors and create a new Context.

`LocalEnergyMinimizer` and `Simulation.minimizeEnergy()` work with ESP. If forces are too large for the GPU, OpenMM evaluates them on the CPU, and uses PME with the same cutoff and tolerance there.

By default `ESPKernel` chooses its mesh from the cutoff and tolerance. Explicit PME parameters (`setPMEParameters()`, `setDPMEParameters()`, `setAEwald()`, `setPmeGridDimensions()`) cannot be combined with ESP, and `getPMEParametersInContext()` reports alpha = 0. Systems that do not use ESP serialize in the stock OpenMM format.

For periodic HIPPO, the plain window supports spreading orders 5, 6 and 7. Set the order and the Coulomb and dispersion meshes before creating the `Context`. This example selects order seven and automatic meshes.

```python
from openmm import HippoNonbondedForce

force = next(f for f in system.getForces() if isinstance(f, HippoNonbondedForce))
force.setNonbondedMethod(force.PME)
force.setReciprocalSpaceKernelType(force.ESPKernel)
force.setEwaldErrorTolerance(1e-5)
force.setESPParameters(7, 0, 0, 0)           # order 7, automatic Coulomb mesh
force.setDispersionESPParameters(0, 0, 0)    # automatic dispersion mesh
```

For explicit meshes, use `force.setESPParameters(6, 84, 84, 84)` and `force.setDispersionESPParameters(96, 96, 96)`. The solver rounds each dimension up to a supported FFT size.

Order zero selects the automatic order. Zero mesh dimensions select the automatic mesh. Otherwise all dimensions must be positive and at least twice the active order. Automatic periodic meshes use a minimum dimension of 16. PME/DPME parameter setters remain specific to PME. The ESP controls are serialized and exposed in C++ and Python. Five- and six-point windows are tuning options, not guaranteed accuracy presets.

An explicit [Coulomb C3 / inverse-sixth C3 configuration](HIPPO_C3_S6.md) is available for one case: a seven-point Coulomb window and a five-point dispersion window on 42³ meshes in mixed precision. It loads portable coefficient files without changing the default plain configuration. The Coulomb near path retains independent radial tables. Only the retained scalar split and assignment window have the stated C3 construction.

Choose the cutoff and tolerance by comparing the resulting forces with a converged reference. In HIPPO, the cutoff also controls short-range terms such as repulsion and charge transfer.

In mixed precision, the CUDA property `HippoDamping` selects how the damping functions are evaluated. The default `Standard` uses single precision expansions for pairs of water atoms up to 1.5 nm apart, and double precision for all other pairs. `Accurate` uses double precision for all pairs. It gave the same errors, but it is much slower on GPUs with little FP64 hardware, such as the L40S and the RTX PRO 6000. In single precision the property has no effect. The damping functions then have the rounding errors of official OpenMM. With PME and ESP, the relative force error does not go below about 8e-4, however tight the tolerance is. [Damping settings](HIPPO_P5_PRESETS.md#optional-cuda-damping-policy)

## HIPPO ESP presets

For periodic HIPPO in mixed precision, the factory defaults to `preset="auto"` and `accuracy="pme"`. It uses a five-point window, chooses the electrostatic and dispersion meshes from the box, cutoff and tolerance, and uses `Standard` damping.

```python
from openmm.app import create_hippo_esp_context
context = create_hippo_esp_context(system, integrator, properties={"DeviceIndex": "0"})
```

OpenMM has no HIPPO force field file. For a first test, `hippo_system(2, 0.7, 1e-5)` in [espbench.py](../../tools/esp/espbench.py) builds a periodic box of 21,480 water atoms.

The factory returns a Context, but `app.Simulation` always creates its own. To use `Simulation`, select the plain window of order seven on the force:

```python
import openmm
from openmm import app

force.setReciprocalSpaceKernelType(force.ESPKernel)
force.setESPParameters(7, 0, 0, 0)
force.setDispersionESPParameters(0, 0, 0)
simulation = app.Simulation(topology, system, integrator, openmm.Platform.getPlatformByName("CUDA"),
                            {"Precision": "mixed"})
```

The factory changes the force in the `System` to window order five. The coefficients that make this order accurate are loaded only while the factory creates its Context. They are not part of the `System` or its XML file. Any other Context of the same `System` uses the plain five-point window, whose force error was 2.6e-3 instead of 3.1e-4 for 2,685 water atoms. Call the factory again after loading a `System` from XML, or set the order to seven as shown above.

The `accuracy="high"` tier uses a finer profile and defaults to analytic `Accurate` damping. On GPUs with low FP64 throughput, this tier also accepts `properties={"HippoDamping": "Auto"}` for compensated FP32 water damping. [Damping settings and measurements](HIPPO_P5_PRESETS.md#optional-cuda-damping-policy)

To reproduce the fixed water settings, specify a named preset such as `H-21k-P5` or `H-171k-P5`. Validate a new system against a converged reference. The standalone plugin provides its original presets through `openmmesp.create_hippo_esp_context`. [Preset parameters and measured accuracy](HIPPO_P5_PRESETS.md)

## Algorithms

The AMOEBA and HIPPO solvers use prolate spheroidal wave functions (PSWFs) to split long-range interactions into real-space and reciprocal-space terms. They evaluate the reciprocal terms on FFT meshes.

- AMOEBA ESP analytically differentiates the spreading polynomial for multipole and induced-dipole calculations. It includes the neutralizing-background energy in net-charged periodic cells.
- Periodic HIPPO ESP uses a plain PSWF assignment window (no taper) and analytic differentiation of its fitted polynomial. At tolerance 1e-5, the plain kernel selects order seven for both channels. Tighter tolerances can increase the order. It uses 4096-point tables for the real-space split. In single and mixed precision without `DeterministicForces`, the CUDA pair kernels use cubic polynomials on 128 segments fitted to these points. CUDA ESP evaluates long-range `1/r^6` dispersion on a separate ESP mesh.

## Fixed-charge Coulomb and LJ dispersion

In the integrated build, select C2 or C3 ESP on a standard `NonbondedForce` before creating
the CUDA Context. This also works with the force returned by `ForceField.createSystem()`.

```python
from openmm import NonbondedForce

force = next(f for f in system.getForces() if isinstance(f, NonbondedForce))
force.setNonbondedMethod(NonbondedForce.LJPME)
force.setReciprocalSpaceKernelType(NonbondedForce.ESPC2Kernel)  # ESPKernel selects C3
force.setESPParameters(5)  # Five mesh points per axis for both reciprocal transforms
force.setCutoffDistance(0.9)  # nm
force.setEwaldErrorTolerance(1e-5)
```

`LJPME` uses separate transforms for charge and attractive `-C6/r^6` dispersion.
Both channels use the selected assignment width, five or seven grid points per axis.
C2 and C3 each support both widths. Seven is the default, including when loading older System XML.
The direct kernel retains
the repulsive LJ term, Lorentz–Berthelot short-range mixing and the LJPME
cutoff shift. Selecting `PME` applies ESP to charge alone and uses the
configured cutoff LJ interaction. The default kernel is native PME.

The C2 split matches the value and first two derivatives of each bare interaction
at the cutoff. Its compact gridding window has zero endpoint derivatives through
order two. The [coefficient generator](../../tools/esp/fixed_charge_c2.py) builds the
Coulomb and dispersion polynomials, window, and dispersion Fourier table. It writes them to
the file given by `--output`.
C3 takes its Coulomb scalar and seven-point window, and its dispersion scalar and Fourier
table, from the [HIPPO C3 coefficients](HIPPO_C3_S6.md). The five-point windows were fitted separately for
the two splits. They form a partition of unity at every particle offset, join through
the second or third derivative, and minimize force aliasing over the retained Coulomb
band. Their within-cell polynomials have degree eight for C2 and five for C3.
Spreading, force interpolation and Fourier deconvolution use the same coefficients.
Run `python tools/esp/fixed_charge_p5.py` to audit the coefficients or pass
`--output coefficients.txt` to regenerate them with SciPy.

The compact direct-space fit represents the gradient of the far potential in
`u = (1-z)(1 + a*z)`, with `z = (r/cutoff)^2`. Its degree is eight for C2
and nine for C3 in both channels. Integrating the gradient gives the potential.
The fit preserves the self value at the origin and the cutoff derivatives
through the selected continuity order.

In single and mixed precision, devices of CUDA compute capability 9.0 (H100) and GPUs reporting an FP32-to-FP64
throughput ratio of at least 16 evaluate ordinary Coulomb and dispersion pairs with
an FP32 polynomial in `t = s + βs²`, with `s = 1-z`. The energy evaluation reuses
part of the force polynomial. Compute capability 12.0 (RTX PRO 6000 Blackwell) also uses this form
for charge-only PME and for LJPME with active dispersion. It folds the Coulomb
scale into the final energy multiply-add at ordinary cutoffs. Charge-only
exclusion corrections use compensated FP32 near the origin. Charges with a cutoff LJ
interaction use compensated FP32 endpoint arithmetic there.
Other CUDA devices use the compact gradient or its endpoint-factored form,
depending on the interaction. Double precision uses the FP64 compact fit.
In single and mixed precision without the `DeterministicForces` property, the neighbor list
also records which atoms of each tile are close enough to interact, and the pair kernel skips
the other ones.

In single and mixed precision, the reciprocal space part divides the mesh into bricks
of 4 to 8 points along each axis. It sorts the atoms by brick, and spreads and
interpolates all atoms of a brick together while the mesh points they touch are held in
shared memory. The Fourier transforms skip all wave vectors for which the
transformed kernel is zero, and they include the multiplication by the influence
function.

Double precision, the `DeterministicForces` property, and meshes that are not a product of
two supported radices along every axis or that would need more than about 2 GB for the bricks
use separate kernels for spreading, FFT, convolution and interpolation.
In their floating-point Coulomb mesh spread, eight CUDA lanes cooperate on
one particle's assignment window. With more than 15,000 particles and active
charges, ESP reuses the spatial visit order for 16 reciprocal evaluations,
including the shared charge and dispersion order in LJPME. Each evaluation
computes grid locations and weights from the current coordinates. Interpolation
contracts each row of mesh values with the window and its derivative to obtain
all three force components.

Run `python tools/esp/fixed_charge_direct.py` to check the potentials, gradients,
curvatures and endpoint constraints against the released scalars. For each
fixed coordinate, the script also bounds the curvature error one degree below
the selected fit. The H100 benchmarks below report real-space, reciprocal-space
and full evaluation times at matched force and energy accuracy.
[Coulomb](#fixed-charge-coulomb-on-h100-pcie) · [Coulomb and LJPME](#fixed-charge-coulomb-and-ljpme-on-h100-pcie)

Both profiles rescale to the requested cutoff, choose
FFT dimensions from the initial periodic cell, and update the reciprocal
weights on the GPU when the box changes. The GPU reuses the per-axis window
deconvolution factors and evaluates the transforms in double precision, including
the Hermitian projection on the Nyquist planes of tilted cells. Across accepted Ewald tolerances of 1e-5 or
looser, the automatic mesh uses the following nominal spacings.

| Fixed-charge profile | Five-point window | Seven-point window (default) |
|---|---:|---:|
| C2 | cutoff/7 | cutoff/4.65 |
| C3 | cutoff/8 | cutoff/5 |

Each five-point spread or interpolation visits 125 grid points per atom, compared
with 343 for seven points. It generally needs a finer FFT grid for comparable force
accuracy. FFT factorization and GPU architecture also affect runtime.
Use `force.setESPParameters(5, nx, ny, nz)` to specify a mesh. Each dimension rounds
up to a supported FFT size. Obtain the actual dimensions from
`force.getPMEParametersInContext(context)` for charge and
`force.getLJPMEParametersInContext(context)` for dispersion. For native LJPME these queries
return the independent Coulomb and dispersion α values and meshes. Both return
α zero for ESP. The kernel, order and requested mesh are saved in force and System XML.
Use a converged PME/LJPME reference to check the accuracy of a new system.
Explicit native PME parameters and CPU PME offload are incompatible with this CUDA solver.

The nine-particle CUDA test runs pure Coulomb, pure dispersion and combined
interactions in orthorhombic and triclinic cells. It checks exclusions, scaled
1–4 interactions, parameter updates, force groups and an energy finite
difference. The table lists the maximum errors against Reference PME/LJPME at
tolerance `1e-7` across 24 comparisons per profile on an H100 PCIe in single, mixed
and double precision. They were measured with an earlier version of the kernels.

| ESP profile | Maximum relative RMS force error | Maximum absolute energy difference (kJ/mol) |
|---|---:|---:|
| C2 | 5.87141e-5 | 0.000419001 |
| C3 | 4.71267e-5 | 0.000294435 |

In the original H200 seven-point mesh comparison, both profiles were evaluated on both meshes in the same 3.0 nm
cubic TIP3P box (2,685 atoms, 0.9 nm cutoff). The table gives relative RMS
force errors against native CUDA LJPME at `1e-7` in mixed precision.

| Actual mesh for both Coulomb and dispersion | Grid points | C2 | C3 |
|---|---:|---:|---:|
| 16 × 16 × 16 | 4,096 | **1.83e-5** (default) | 2.69e-5 |
| 18 × 18 × 18 | 5,832 | 1.33e-5 | **1.73e-5** (default) |

The seven-point C2 default uses 29.8% fewer grid points in this box. Signed energy
differences on the default meshes were +1.37e-5 (C2) and −1.15e-5 (C3)
kJ/mol per atom. All four XML-restored systems completed 100 constrained
Verlet steps of 1 fs with finite final forces and energy.

```sh
ctest --test-dir build --output-on-failure -R 'TestCudaFixedChargeEsp|TestSerializeNonbondedForce'
python tools/esp/test_fixed_charge_esp_water.py --order 5
python tools/esp/test_fixed_charge_esp_water.py --order 7
```

## AMOEBA and HIPPO MD performance

The AMOEBA timings in this section and the timings in the [fixed-charge section](#fixed-charge-esp-performance)
are from November 2026. The present kernels are faster.

### AMOEBA with ESPKernel

These speedups measure complete 1 fs MD steps for periodic water in CUDA mixed
precision. Both `ESPKernel` and official OpenMM 8.5.0 PME met a 1e-4
relative RMS multipole-force error target, for which PME used a tolerance of 1e-4. The
[C⁵ ESP benchmarks](PERFORMANCE_BENCHMARKS.md#amoeba-with-c5-esp) compare with PME at tolerances of 3e-5 and
1e-5, which need denser meshes.

| Water model | Atoms | H100 PCIe | RTX PRO 6000 Blackwell |
|---|---:|---:|---:|
| AMOEBA2018 | 21,480 | 1.39× | 1.29× |
| AMOEBA2018 | 171,840 | 1.80× | 1.64× |

At 171,840 atoms on Blackwell, AMOEBA went from 17.98 to 10.99 ms/step. [Step timings and accuracy checks](PERFORMANCE_BENCHMARKS.md#polarizable-water-on-h100-and-blackwell)

### HIPPO C3 at official PME accuracy

`app.create_hippo_esp_context(system, integrator)` defaults to `accuracy="pme"` for periodic HIPPO on one mixed-precision CUDA device. It selects separate width-five Coulomb and dispersion meshes from the box, cutoff and tolerance. Each axis is rounded up for the FFT after selection. Pass `accuracy="high"` for the finer C3 profile. On Blackwell, C3 had lower maximum force, induced-dipole and potential-energy errors than official OpenMM 8.5.0 CUDA mixed PME over ten held-out configurations at 21,480 atoms and five at 171,840 atoms. [Automatic meshes and accuracy on rectangular, triclinic and ethene-water systems](HIPPO_P5_PRESETS.md#automatic-mesh-validation)

| Water atoms | H100 PCIe, official PME → ESP (ms/step) | RTX PRO 6000 Blackwell, official PME → ESP (ms/step) | L40S, official PME → ESP (ms/step) |
|---|---:|---:|---:|
| 21,480 | 2.385 → 0.876 (2.7×) | 1.089 → 0.568 (1.9×) | 1.411 → 0.586 (2.4×) |
| 171,840 | 10.563 → 4.538 (2.3×) | 5.397 → 2.490 (2.2×) | 7.095 → 3.251 (2.2×) |

Times are means over five runs of complete 1 fs MD steps at a 0.7 nm cutoff, measured on 2026-12-23 with the present kernels. Both methods kept the relative RMS force error below 1e-3. ESP used a tolerance of 1e-5 and the PME of the official OpenMM 8.5.0 release used 2e-4. [All runs, errors and the PME of this build](PERFORMANCE_BENCHMARKS.md#hippo-at-equal-accuracy) · [Meshes, energy drift and earlier timings](HIPPO_P5_PRESETS.md#c3-at-official-pme-accuracy)

## Fixed-charge ESP performance

On a 72,495-atom TIP3P water box with a 0.9 nm cutoff, we tuned native PME
and LJPME to match each ESP profile's force and potential-energy errors on
12 calibration frames. C2 and C3 both used a five-point window. Speedup is
the median native evaluation time divided by the median ESP time at fixed
coordinates, using one GPU in CUDA mixed precision.

| Interaction | ESP | H100 PCIe forces | H100 PCIe forces + energy | Blackwell forces | Blackwell forces + energy |
|---|---|---:|---:|---:|---:|
| Coulomb | C2 | 2.55× | 2.46× | 2.09× | 1.83× |
| Coulomb | C3 | 2.96× | 2.90× | 2.10× | 1.81× |
| Coulomb + LJ dispersion | C2 | 2.10× | 1.74× | 2.06× | 1.84× |
| Coulomb + LJ dispersion | C3 | 1.79× | 1.51× | 1.83× | 1.68× |

Relative to native PME and LJPME, the largest saving came from reciprocal space.
For Coulomb C3 forces, reciprocal time fell from 0.5412 to 0.1137 ms on H100
PCIe and from 0.2459 to 0.0689 ms on RTX PRO 6000 Blackwell Server Edition.
[H100 Coulomb timings](#fixed-charge-coulomb-on-h100-pcie)
· [H100 LJPME timings](#fixed-charge-coulomb-and-ljpme-on-h100-pcie)
· [Blackwell Coulomb timings and accuracy](PERFORMANCE_BENCHMARKS.md#blackwell-charge-only-pme)

For joint LJPME on Blackwell, a new pair kernel reduced direct-space force
time from 0.1953 to 0.1333 ms for C2 and from 0.2062 to 0.1359 ms for C3.
Matched native LJPME took 0.1423 and 0.1393 ms. An earlier change to the ESP
near field had already yielded 5.65× and 5.71× over its original implementation.
[Timings and accuracy of this kernel](PERFORMANCE_BENCHMARKS.md#blackwell-ljpme-pair-profiles)
· [Earlier ESP comparison](PERFORMANCE_BENCHMARKS.md#blackwell-ljpme-near-field-optimization)

## Benchmarks

### Fixed-charge Coulomb on H100 PCIe

This benchmark evaluates the Coulomb interaction at fixed coordinates in a
72,495-atom TIP3P box, with a 0.9 nm cutoff, CUDA mixed precision and default
charge spreading. Both the ESP window and the native PME B-spline span five
grid points per axis.

For each ESP profile we selected the fastest shortlisted native PME setting
with closely matched force and potential-energy errors on 12 calibration frames,
using double-precision PME on a 756³ mesh as the reference. The ratios of native
PME to ESP error (relative RMS force / maximum absolute energy error per atom)
were 1.013 / 0.986 for C2 and 0.986 / 1.027 for C3.

| ESP profile | ESP mesh | Native PME α (nm⁻¹) / mesh | Evaluation | ESP direct / reciprocal / total (ms) | Native PME direct / reciprocal / total (ms) | Reduction in total time |
|---|---:|---:|---|---:|---:|---:|
| C2 | 70³ | 3.686514 / 192³ | Forces only | 0.1866 / 0.1102 / **0.2016** | 0.2275 / 0.4329 / **0.5139** | 60.8% |
| C2 | 70³ | 3.686514 / 192³ | Forces and energy | 0.2288 / 0.1284 / **0.2423** | 0.2529 / 0.5100 / **0.5964** | 59.3% |
| C3 | 80³ | 3.603500 / 200³ | Forces only | 0.1861 / 0.1137 / **0.2084** | 0.2314 / 0.5412 / **0.6160** | 66.2% |
| C3 | 80³ | 3.603500 / 200³ | Forces and energy | 0.2321 / 0.1304 / **0.2466** | 0.2572 / 0.6347 / **0.7149** | 65.5% |

Times are medians over 12 interleaved rounds with 60 warm-up and 400 timed
evaluations per block. Direct and reciprocal work can overlap, so the total
was measured with both force groups active. The last column is the median of
the per-round reductions in total time.

The main saving is in reciprocal space. The C2 and C3 meshes contain 4.85% and
6.40% as many grid points as their respective native PME controls, reducing
the work of the FFTs and mesh convolution. Reciprocal time fell by 74.5–79.4%
across the four comparisons, and direct time fell by 9.5–19.6%. For C3 forces
and energy, Nsight Systems measured 130.2 µs for the ESP ordinary-pair kernel
and 118.5 µs for native PME. Clearing GPU buffers during the same direct-space
evaluation took 2.9 µs for ESP and 35.6 µs for native PME.

### Fixed-charge Coulomb and LJPME on H100 PCIe

Both the Coulomb and dispersion mesh calculations were active in the
72,495-atom TIP3P box with a 0.9 nm cutoff, CUDA mixed precision and default
spreading. Both ESP profiles used a five-point window. The native LJPME
controls used independent Coulomb and dispersion α values (nm⁻¹) and meshes.

We screened 7,510 Coulomb and 4,254 dispersion settings and measured
2,740 complete native combinations on 12 calibration frames. The two
error metrics were relative RMS force error and maximum absolute potential-energy
error per atom. The double-precision native LJPME reference used α = 5.6 nm⁻¹
for both channels, with 756³ charge and 378³ dispersion meshes. Qualifying
controls matched both pooled errors within a factor of 1.05 and were checked
on eight further frames and against a second, finer reference. Each profile
uses the fastest measured finalist by the geometric mean of the force-only
and force-plus-energy pilot times.

| ESP profile and mesh (both channels) | Native Coulomb α / mesh | Native dispersion α / mesh | Evaluation | ESP direct / reciprocal / total (ms) | Native LJPME direct / reciprocal / total (ms) | Total time reduction |
|---|---:|---:|---|---:|---:|---:|
| C2 · 70³ | 3.85 / 144³ | 3.87501 / 84³ | Forces only | 0.2196 / 0.1742 / **0.2698** | 0.2524 / 0.4498 / **0.5676** | 52.5% |
| C2 · 70³ | 3.85 / 144³ | 3.87501 / 84³ | Forces and energy | 0.2921 / 0.1930 / **0.3724** | 0.2969 / 0.5025 / **0.6487** | 42.6% |
| C3 · 80³ | 3.78 / 128³ | 3.7206 / 70³ | Forces only | 0.2260 / 0.1878 / **0.2885** | 0.2437 / 0.3930 / **0.5174** | 44.3% |
| C3 · 80³ | 3.78 / 128³ | 3.7206 / 70³ | Forces and energy | 0.2985 / 0.2054 / **0.3882** | 0.2869 / 0.4371 / **0.5857** | 33.7% |

Native-to-ESP error ratios (force / energy) were 1.000 / 0.954 for C2
and 0.979 / 1.014 for C3 on the calibration frames. On nine held-out
frames they were 0.999 / 0.945 and 0.978 / 1.040, respectively.

Times are medians of 12 interleaved rounds on one H100 PCIe at fixed
coordinates, with 60 warm-up and 400 timed calls per block. The total was
timed with all force groups active. The reduction is the median paired
reduction in total time. Direct and reciprocal execution can overlap.

Across the four comparisons ESP saved 0.205–0.310 ms per evaluation
in reciprocal space. The change in direct time ranged from a 0.012 ms
cost to a 0.033 ms saving.
For C3 the charge mesh shrank from 128³ to 80³, while the dispersion mesh
grew from 70³ to 80³. The reciprocal timings include both meshes.

The native Coulomb and dispersion energy errors partly cancelled on this
water box. On the held-out frames the native-to-ESP error ratios for the
isolated attractive C₆ term (force / energy) were 8.21 / 7.31 for C2
and 16.18 / 20.26 for C3.

### AMOEBA at matched force accuracy

The table gives the time of official OpenMM 8.5.0 PME divided by the time of `ESPKernel` on one H100 PCIe in CUDA mixed precision. The main value is for the AMOEBA multipole force and the value in parentheses is for a complete MD step. Each method ran at the fastest cutoff and tolerance whose relative RMS force error met the target. These runs are from November 2026. At 1e-4, ESP used a 0.6 nm cutoff and a tolerance of 3e-5. On the configurations of the [table above](#amoeba-with-espkernel) this setting has an error of 1.02e-4, so those runs used a tolerance of 1e-5 and have smaller speedups. The [C⁵ ESP benchmarks](PERFORMANCE_BENCHMARKS.md#amoeba-with-c5-esp) use the current kernels.

| Water box | 1e-3 | 1e-4 | 1e-5 |
|---|---:|---:|---:|
| 2,685 atoms | 1.11x (1.08x) | 1.09x (1.11x) | 1.06x (1.06x) |
| 21,480 atoms | 1.38x (1.36x) | 1.64x (1.56x) | 1.67x (1.63x) |
| 171,840 atoms | 1.85x (1.80x) | 2.09x (2.04x) | 1.90x (1.87x) |

### HIPPO P5 benchmark

This benchmark of the high-accuracy P5 preset used one H100 PCIe and CUDA mixed precision.
It is from November 2026. The present kernels are faster. [Current timings](PERFORMANCE_BENCHMARKS.md#hippo-at-equal-accuracy)
Each method ran 1,000 warm-up and 5,000 timed 1 fs steps from the same
initial state. The matching-cutoff comparison uses 0.7 nm and a PME
Ewald tolerance of 1e-5.

| Water box | ESP (ms/step) | PME (ms/step) | PME / ESP |
|---|---:|---:|---:|
| 21,480 atoms | 3.771 | 4.497 | 1.19× |
| 171,840 atoms | 15.720 | 26.478 | 1.68× |
| 1,374,720 atoms | 112.881 | 214.325 | 1.90× |

Both methods evaluated the damping functions in double precision. Official OpenMM 8.5.0
uses single precision for them. With a tolerance of 1e-5 its PME took 3.123 and 21.180 ms/step for the
two smaller boxes, with a force error of 8.7e-4 instead of 5.5e-5.

The largest system is an exact 2×2×2 periodic replica. The [P5 preset guide](HIPPO_P5_PRESETS.md)
records the five-frame force and dipole checks, the separate 1.0 nm PME
comparison and the public-build validation.

### Benchmark tools

`tools/esp/espbench.py` runs matched-accuracy benchmarks for water boxes of 2,685, 21,480 and 171,840 atoms (`--tiles 1/2/4`). It generates snapshots and converged PME references, scans cutoff and tolerance, and times the force group or complete system. HIPPO runs of this build use the default `Standard` damping for PME and ESP.

- `tools/esp/select_candidates.py` lists, for each cutoff, the loosest tolerance that meets an accuracy target.
- `tools/esp/working_points.py` picks the fastest timed candidate that meets the target on the timed system.

The harness gives each process its own OpenMM temporary directory. On hosts without address-space randomization, stock OpenMM can load another concurrent process's compiled kernel. This build adds the process ID to the file name.
