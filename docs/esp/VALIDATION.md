# Validation

The commands that build and run the tests are in the [user guide](INTEGRATED.md#build-and-test). The [benchmark page](PERFORMANCE_BENCHMARKS.md) has the timings with their accuracy checks.

## Test programs

These runs were made on 23 December 2026 with GCC 13.3, CUDA 12.5 and Python 3.11 on Rocky Linux 9.

- The CUDA test programs passed on an H100 PCIe in single and mixed precision and on an RTX PRO 6000 Blackwell in mixed and double precision. They are the programs of the AMOEBA plugin, `TestCudaFixedChargeEsp`, `TestCudaNonbondedForce`, `TestCudaEwald`, `TestCudaDispersionPME`, `TestCudaGridConvolution`, `TestCudaCustomNonbondedForce` and `TestCudaCompoundIntegrator`. The programs of the AMOEBA plugin and `TestCudaGridConvolution` also passed on an L40S in all three precisions on 22 December.
- The Reference, CPU and serialization tests and the host scripts of the user guide passed. Three Reference tests compare averages over random numbers and can fail by chance: `TestReferenceDrudeSCFIntegrator`, `TestReferenceMonteCarloFlexibleBarostat` and `TestReferenceQTBIntegrator`.
- The four [water examples of the paper](../../esp-pol-c5/README.md) ran on an H100 PCIe with the errors given there.

The following programs were run on 24 December 2026, after two changes of the ESP meshes. Large meshes are now divided into slabs on GPUs without high-bandwidth memory. Automatic meshes no longer use slow FFT sizes.

- `TestCudaGridConvolution`, `TestCudaHippoEspDispersion`, `TestCudaEspDispersionSplit`, `TestCudaEspPswfTables`, `TestCudaAmoebaEspMultipole`, `TestCudaFixedChargeEsp`, `TestCudaNonbondedForce`, `TestCudaAmoebaMultipoleForce` and `TestCudaHippoNonbondedForce` passed in mixed precision on an H100 PCIe, an L40S and an RTX PRO 6000 Blackwell. They also passed in single precision on the RTX PRO 6000 Blackwell. `TestCudaHippoEspDispersion`, `TestCudaEspDispersionSplit` and `TestCudaEspPswfTables` passed in double precision on the same GPU.
- `TestCudaGridConvolution` compares the potential from a mesh in slabs with that from an undivided mesh. It also checks the selection of the FFT sizes.
- For the AMOEBA and HIPPO water boxes with 171,840 atoms, the forces with and without slabs agree to 4e-7 (relative RMS, C⁵ ESP, mixed precision). This was tested on an L40S and an RTX PRO 6000 Blackwell.

## Review before the release

These checks were made on 23 December 2026 with the changes that resulted from the review.

- All 359 test programs were run on an H100 PCIe, the CUDA programs in all three precisions. 358 passed. `TestCudaCustomIntegrator` failed in mixed precision, because the mean of its random numbers was 3.3 standard deviations from zero and the test allows 3. It passed four times when it was repeated. Other tests that use random numbers can also fail by chance. For example, `TestReferenceMonteCarloAnisotropicBarostat` failed in 6 of 100 runs before the review and in 10 of 100 runs after it.
- Sixteen CUDA programs passed in single and mixed precision on an A100 SXM4 and on an RTX PRO 6000 Blackwell. The errors of the ESP solvers were the same as on the H100. These runs were made before the last changes of the review. The OpenCL programs of the changed kernels passed on the H100.
- The forces of HIPPO agree with energy differences in double precision, with ESP as well as with PME. `TestReferenceHippoNonbondedForce` and `TestCudaHippoNonbondedForce` check this for repulsion and charge transfer between the switching distance and the cutoff.
- For 1,000 random configurations each of AMOEBA and HIPPO water (21,480 atoms), two Contexts with different histories gave the same ESP forces to 7e-6 and 3e-7.
- At constant energy, the drift and the fluctuations of the total energy were similar with ESP and PME. The runs with 2,685 water atoms were 200 ps long for fixed charges, 25 ps for AMOEBA and 60 ps for HIPPO.
- At 300 K and 1 bar, the density of TIP3P water was between 0.9843 and 0.9849 g/mL with PME and ESP. The statistical error was 0.0004 g/mL.

## AMOEBA C5 ESP

`ESPC5Kernel` uses the split and window of the paper's C⁵ results in the integrated solver. These checks were made on 2026-12-22.

- `tools/esp/test_amoeba_c5_coefficients.py` compares the coefficients to the published profile. The window coefficients are identical and the self energies agree to 1e-12.
- The multipole forces of the paper's protein and water benchmark systems agree with those of the paper's builds to 1.3e-6 and 2.0e-6 (relative RMS, mixed precision). [Comparison](PERFORMANCE_BENCHMARKS.md#amoeba-with-c5-esp)
- `TestCudaAmoebaEspMultipole` compares forces, induced dipoles and energy to PME at a tolerance of 1e-7. The cases cover mutual, direct and extrapolated polarization, cutoffs of 0.7 and 0.9 nm, and a triclinic box with a net charge. It also compares the forces with and without `DeterministicForces`, and checks that they are exactly reproducible with this property.
- The same program checks for eight tolerances from 1e-3 to 5e-7 that a tighter tolerance does not increase the force error of `ESPKernel` by more than 20%, and that atoms connected only by covalent maps stay together when atoms are reordered.
- In 10 ps runs of 21,480 water atoms at constant energy (1 fs Verlet steps, mixed precision), the total energy fluctuated by 7e-4 to 1.0e-3 kJ/mol per atom with PME, `ESPKernel` and `ESPC5Kernel`.

## HIPPO ESP

- `tools/esp/test_hippo_plain_coefficients.py` compares the split and the assignment windows of orders 5, 6 and 7 with stored reference values.
- `tools/esp/test_hippo_damping.py` compares the damping functions of the shader with 80-digit derivatives. PME and ESP share these functions.
- `TestCudaHippoNonbondedForce` covers triclinic cells, parameter changes, mesh selection from loose to tight tolerances, growing neighbor lists, damping exponents that differ only by rounding, `DeterministicForces` and the [damping settings](HIPPO_P5_PRESETS.md#optional-cuda-damping-policy).
- `TestCudaHippoEspDispersion` compares the 1/r⁶ mesh with dispersion PME and with direct lattice sums.
- The [C³ presets](HIPPO_P5_PRESETS.md) and the [explicit C³ coefficients](HIPPO_C3_S6.md) have their own accuracy checks.

## HIPPO C5 ESP

`HippoNonbondedForce.ESPC5Kernel` uses the splitting functions and the windows of the C⁵ results in the [paper on polarizable force fields](../../README.md#citation). These checks were made on 23 December 2026.

- `tools/esp/test_hippo_c5_coefficients.py` compares these functions with the coefficient files of the paper. It also checks the self energies, the scaling with the cutoff, the smoothness of the windows and the automatic meshes.
- For five configurations of 21,480 atoms, the largest relative RMS errors of the forces and the induced dipoles are 7.38 × 10⁻⁵ and 1.37 × 10⁻⁵ in mixed precision. These errors are the same on an H100 PCIe, an RTX PRO 6000 Blackwell and an L40S. The [builds of the paper](../../esp-pol-c5/patches/timed-build/README.md) gave 7.33 × 10⁻⁵ and 1.36 × 10⁻⁵.
- `TestCudaHippoNonbondedForce` compares the forces and the induced dipoles with PME. The cases cover cutoffs of 0.6 and 0.9 nm, rectangular and triclinic cells and automatic and explicit meshes. The program also checks changes of the parameters and of the box, `DeterministicForces` and the rejection of unsupported settings.
- `TestCudaHippoEspDispersion` compares the dispersion with PME and with direct lattice sums.
- Both programs passed in single, mixed and double precision.

## Integration build of 4 November 2026

The supporting information of the paper refers to this earlier build, which used a tapered window for HIPPO. The [validation record](validation.json) has its test results, timing samples, force errors and file hashes. [Provenance](provenance.json) gives the two source commits.

### Environment

Release build; Rocky Linux 9; GCC 13.3.0; CUDA 12.5.1; Python 3.11.11; NVIDIA H100 PCIe 80 GB. CUDA, Reference, the AMOEBA/RPMD/Drude plugins, Python bindings, and C/Fortran wrapper generation were built. CUDA is the ESP backend validated here.

AMOEBA ESP retains the clean source's single/mixed-precision support and explicit rejection of double precision. HIPPO ESP is checked in single, mixed and double precision. PME remains the default reciprocal kernel for both models.

### Completed checks

- The host, Reference and serialization test programs passed: AMOEBA/HIPPO Reference multipoles, both force serializers and the PSWF tables.
- CUDA AMOEBA ESP tests passed for Direct, Mutual and Extrapolated polarization in single/mixed precision, including the charged-system background-energy regression; the double-precision rejection test passed.
- Full HIPPO PME/ESP tests passed in single, mixed and double precision. These cover triclinic cells, parameter changes, extrapolation coefficients, cached geometry refresh, grid selection, multipole self-fields, periodic-boundary rounding and charge/plasma terms.
- The complete AMOEBA multipole CUDA program passed in mixed precision.
- Python serialization and four simultaneous AMOEBA/HIPPO PME/ESP Contexts passed in both single and mixed precision.
- Direct and automatic clearing of a 9 GiB CUDA buffer passed, including chunk boundaries and the final word.
- Four HIPPO reciprocal-kernel preprocessor configurations matched the original expanded code after removing unused AMOEBA branches. All pre-existing AMOEBA PSWF coefficient vectors at four tolerances remained bit-identical to the clean baseline.

The HIPPO cache regression keeps float coordinates inside the primary cell, isolating cache refresh from OpenMM's different first/later molecule-wrapping paths. It uses the original 5e-6 relative threshold for energy, forces and induced dipoles; double precision uses 1e-10 and additionally jumps by periodic cell vectors. A separate float boundary-rounding regression remains enabled. The independent 18-case diagnostic measured a maximum relative difference of 2.71e-09.

### AMOEBA large-system correction

`tools/esp/amoeba_large_mutual.py` builds a self-contained 21,480-atom AMOEBA2018 water system. It compares the multipole force with Mutual polarization (induced epsilon 1e-8) against double-precision PME at tolerance 1e-7. ESP tolerance is 1e-5 and cutoff is 0.9 nm.

| Implementation | Precision | Relative RMS force error |
|---|---|---:|
| Clean source before the batch fix | mixed | 0.0076724935 |
| Integrated, corrected | single | 1.2218525e-05 |
| Integrated, corrected | mixed | 1.2219258e-05 |

The original failure was caused by cached induced-field recovery processing only the first physical CUDA grid of atom batches. The grid-stride fix processes the remaining atoms. The independent plasma fix changes the net-charge background energy; existing neutral coefficients and self-energy factors remain unchanged.

Reproduce the large-system check with this build:

```sh
python tools/esp/amoeba_large_mutual.py --precision single
python tools/esp/amoeba_large_mutual.py --precision mixed
python tools/esp/smoke.py --precision mixed
```

### HIPPO performance

171,840 atoms, three identical input snapshots, and a converged double-PME reference. Each row retains the previously selected cutoff/tolerance and its measured force-error ceiling. Independent baseline/integrated processes run in ABBA or BAAB order; each installation contributes fourteen native timing blocks of twenty force/energy calls, following warm-up. Context construction and MD integration are excluded. The record retains the medians, median absolute deviations and individual timing blocks. Each method has its own selected cutoff.

| Kernel | Precision | Cutoff (nm) | Force error ceiling | Measured worst error | Original (ms) | Integrated (ms) | Integrated/original |
|---|---|---:|---:|---:|---:|---:|---:|
| ESP | mixed | 0.61 | 1.0e-03 | 0.000936043 | 13.133 | 13.361 | 1.0173 |
| ESP | double | 0.60 | 3.0e-05 | 2.86401e-05 | 33.010 | 33.117 | 1.0032 |
| PME | mixed | 0.64 | 1.0e-03 | 0.000994256 | 12.440 | 12.343 | 0.9922 |
| PME | double | 0.90 | 3.0e-05 | 2.95747e-05 | 50.686 | 50.666 | 0.9996 |

The integrated/original ratio compares the combined source with the frozen optimized HIPPO implementation. All rows met the actual-force error ceiling, retained identical grid parameters, and passed the 10% performance-regression guard. The original frozen binaries were hash-verified before comparison. Numerical differential limits are 1e-6 (mixed) / 1e-8 (double) for forces, and 1e-6 / 1e-9 for energy. Larger systems, other GPUs and long trajectories need their own validation.
