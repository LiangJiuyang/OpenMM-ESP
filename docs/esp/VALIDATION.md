# Validation

The commands that build and run the tests are in the [user guide](INTEGRATED.md#build-and-test). The [benchmark page](PERFORMANCE_BENCHMARKS.md) has the timings with their accuracy checks.

## Test programs

These runs were made on 23 December 2026 with GCC 13.3, CUDA 12.5 and Python 3.11 on Rocky Linux 9.

- The CUDA test programs passed on an H100 PCIe in single and mixed precision and on an RTX PRO 6000 Blackwell in mixed and double precision. They are the programs of the AMOEBA plugin, `TestCudaFixedChargeEsp`, `TestCudaNonbondedForce`, `TestCudaEwald`, `TestCudaDispersionPME`, `TestCudaGridConvolution`, `TestCudaCustomNonbondedForce` and `TestCudaCompoundIntegrator`. The programs of the AMOEBA plugin and `TestCudaGridConvolution` also passed on an L40S in all three precisions on 22 December.
- The Reference, CPU and serialization tests and the host scripts of the user guide passed. Three Reference tests compare averages over random numbers and can fail by chance: `TestReferenceDrudeSCFIntegrator`, `TestReferenceMonteCarloFlexibleBarostat` and `TestReferenceQTBIntegrator`.
- The four [water examples of the paper](../../esp-pol-c5/README.md) ran on an H100 PCIe with the errors given there.

## AMOEBA C5 ESP

`ESPC5Kernel` uses the split and window of the paper's C⁵ results in the integrated solver. These checks were made on 2026-12-22.

- `tools/esp/test_amoeba_c5_coefficients.py` compares the coefficients to the published profile. The window coefficients are identical and the self energies agree to 1e-12.
- The multipole forces of the paper's protein and water benchmark systems agree with those of the paper's builds to 1.3e-6 and 2.0e-6 (relative RMS, mixed precision). [Comparison](PERFORMANCE_BENCHMARKS.md#amoeba-with-c5-esp)
- `TestCudaAmoebaEspMultipole` compares forces, induced dipoles and energy to PME at a tolerance of 1e-7. The cases cover mutual, direct and extrapolated polarization, cutoffs of 0.7 and 0.9 nm, and a triclinic box with a net charge. It also compares the forces with and without `DeterministicForces`.
- In 10 ps runs of 21,480 water atoms at constant energy (1 fs Verlet steps, mixed precision), the total energy fluctuated by 7e-4 to 1.0e-3 kJ/mol per atom with PME, `ESPKernel` and `ESPC5Kernel`.

## HIPPO ESP

- `tools/esp/test_hippo_plain_coefficients.py` compares the split and the assignment windows of orders 5, 6 and 7 with stored reference values.
- `tools/esp/test_hippo_damping.py` compares the damping functions of the shader with 80-digit derivatives. PME and ESP share these functions.
- `TestCudaHippoNonbondedForce` covers triclinic cells, parameter changes, mesh selection, growing neighbor lists and the [damping settings](HIPPO_P5_PRESETS.md#optional-cuda-damping-policy).
- `TestCudaHippoEspDispersion` compares the 1/r⁶ mesh with dispersion PME and with direct lattice sums.
- The [C³ presets](HIPPO_P5_PRESETS.md) and the [explicit C³ coefficients](HIPPO_C3_S6.md) have their own accuracy checks.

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
