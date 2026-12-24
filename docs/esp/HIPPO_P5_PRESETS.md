# HIPPO P5 ESP presets

The integrated factory `openmm.app.create_hippo_esp_context` defaults to
`accuracy="pme"` for periodic HIPPO on one mixed-precision CUDA device.
With `preset="auto"`, it selects Coulomb and dispersion meshes for the supplied
cell and retains the force's cutoff, switching distance, Ewald tolerance and
polarization extrapolation coefficients. Pass `accuracy="high"` to select the
finer C3 profile. The following named presets reproduce the benchmark
configurations. The standalone plugin exposes its original presets through
`openmmesp.create_hippo_esp_context`. Both factories use the caller's integrator.

| Preset | Particles | PME-accuracy Coulomb / dispersion meshes | High-accuracy Coulomb / dispersion meshes |
|---|---:|---:|---:|
| `H-21k-P5` | 21,480 | 48³ / 30³ | 90³ / 42³ |
| `H-171k-P5` | 171,840 | 96³ / 60³ | 180³ / 84³ |
| `H-1375k-periodic-clone-P5` | 1,374,720 | — | 360³ / 168³ |

A named preset has a fixed mesh. If the box is larger than the one of the preset, the force error grows. It is twice as large in a
box that is about 14% longer with the PME-accuracy meshes. Creating the Context fails if the mesh is more than 10% coarser than the
automatic one, which is at a box length of about 6.8 nm for `H-21k-P5` and 13.6 nm for `H-171k-P5`.

The coefficients are not stored in the `System` or its XML file, so call the factory again after loading a `System`.
[Using the same System without the factory](INTEGRATED.md#hippo-esp-presets)

Select the replica preset by name for the exact 2×2×2 replica. It uses its
original configuration when accuracy is omitted.

The timings on this page are from November 2026. They compare PME and ESP at the same tolerance of 1e-5.
The present ESP kernels are faster. The [current timings](PERFORMANCE_BENCHMARKS.md#hippo-at-equal-accuracy) use a tolerance of 2e-4 for the official
PME. This makes it faster with nearly the same error.

## Original high-accuracy P5 parameters

Both spreading orders are five. Coulomb uses C3 splitting and a piecewise
quartic C3 window with 256 subcells per grid interval. The Coulomb bandwidths
are c_s = 14.471 and c_w = 12.432, with reciprocal cutoff q = 18.
The native near-field lookup is linear on 4,096 intervals and uses the
compact bn1/bn2 pack. The CUDA pair kernels use cubic polynomials on 128
segments fitted to these tables. Dispersion uses independent C3 splitting and spreading,
a degree-10 spreading polynomial with c_w = 8, seventh-degree Hermite scalar
evaluation, and one thread per z stencil lane. Neither window uses a
multiplicative taper.

All three presets use single-device CUDA mixed precision, a 0.7 nm cutoff,
a 0.6 nm switching distance, Ewald tolerance 1e-5, and OPT coefficients
[0.042, 0.635, 0.414]. The 1e-4 force target describes measured relative RMS
error against a converged reference on the water systems below.

| System | Largest whole-system force RRMS | Largest induced-dipole RRMS |
|---|---:|---:|
| H-21k | 9.636e-5 | 2.770e-5 |
| H-171k | 9.681e-5 | 2.795e-5 |
| H-171k×8 | 9.932e-5 | 2.896e-5 |

Each maximum uses five held-out configurations. The periodic replica uses the
corresponding tiled reference. The
worst individual replica block has force RRMS 1.017e-4. Exact resources and
their hashes ship in `hippo_esp_presets/manifest.json`. The earlier P6
profiles remain accessible with the explicit names `H-21k` and `H-171k`.

## C3 at official PME accuracy

```python
from openmm import app

context = app.create_hippo_esp_context(system, integrator)
```

Both tiers use independent C3 Coulomb and dispersion splits and width-five windows. During Context initialization each axis gets a continuous target `|a_i| × density / cutoff`, using the full length of the direct box vector, including its tilt. At tolerance 1e-5 the PME-tier densities are 5.4 and 3.4 planes per cutoff. The high-tier densities are 10.2 and 4.8. These reference densities reproduce the previously tested FFT grids. The selector scales densities with the continuous fifth-order PME estimate for the requested tolerance and applies lower sampling bounds. Below 1e-5 the PME tier uses the stronger high-tier scalar splits with Standard damping and the PME-tier mesh targets. This switch uses the requested tolerance before rounding. The backend takes the ceiling of each target, applies a minimum of 16 for automatic axes and selects an FFT dimension with prime factors 2, 3, 5 or 7. For automatic axes, the CUDA platform skips dimensions up to 400 for which a [slightly larger one](INTEGRATED.md#changes-of-the-periodic-box) is faster or about as fast. An explicit mesh always uses the smallest sufficient product of these prime factors. Explicit ESP meshes supply their own targets. Native PME alpha and mesh overrides are cleared on conversion.

The runtime computes the reciprocal compensation from the fitted window on each selected axis. Set the environment variable `OPENMM_HIPPO_REPORT` to print the selected configuration to stderr. Its entries `electrostatic_grid_target` and `dispersion_grid_target` give the continuous targets alongside the FFT dimensions. The meshes stay fixed during integration. Reinitializing the Context repeats selection from the System's default box. The calibrated water boxes below use a 0.7 nm cutoff and tolerance 1e-5.

| Accuracy | Coulomb split / window bandwidth | Coulomb Fourier cutoff | Dispersion split / window bandwidth | Coulomb / dispersion mesh at 21,480 atoms | At 171,840 atoms |
|---|---:|---:|---:|---:|---:|
| PME (default) | 12.021 / 12.432 | 16 | 13 / 8 | 48³ / 30³ | 96³ / 60³ |
| High | 14.471 / 12.432 | 18 | 14.471 / 8 | 90³ / 42³ | 180³ / 84³ |

Calibration varied the two C3 splits, charge Fourier cutoff, window functions and both meshes on five snapshots per water box. The selected P5 windows use the original coefficients with reciprocal compensation evaluated on the new meshes. The selected charge and dispersion splits have new radial, Fourier and self terms. Standard damping derives the overlap, mutual-field, Pauli and dispersion factors from analytic Slater expansions in FP32 for the water exponents. Other exponents and radii outside [0.078125, 1.5) nm use analytic fallback. The original high tier uses `HippoDamping="Accurate"` by default and also supports `Auto`.

### Automatic mesh validation

In the 6.08393 nm water cube the continuous Coulomb and dispersion targets are 46.933 and 29.551 planes per axis. CUDA uses 48 and 30. In the 12.17231 nm cube the targets are 93.901 and 59.123, giving 96 and 60. Each target comes from the original cell geometry.

Each error cell gives **ESP / native PME** on one RTX PRO 6000 Blackwell. The entries are the maxima over five held-out water snapshots, five frozen ethene orientations, or three configurations of a rectangular or tilted water lattice. Both solvers used the same physical force settings. Forces and induced dipoles use relative RMS error against double-precision order-seven PME. Potential energy uses absolute kJ/mol per atom with a common energy zero.

| System | Cutoff (nm) | Tolerance | C3 Coulomb / dispersion FFT | Force RRMS | Dipole RRMS | Potential error |
|---|---:|---:|---|---:|---:|---:|
| Water, 21,480 | 0.7 | 1e-05 | 48³ / 30³ | 3.66e-04 / 8.57e-04 | 1.38e-04 / 2.41e-04 | 5.15e-05 / 8.79e-05 |
| Water, 171,840 | 0.7 | 1e-05 | 96³ / 60³ | 3.66e-04 / 8.51e-04 | 1.37e-04 / 2.50e-04 | 2.93e-05 / 6.81e-05 |
| Rectangular water, 3,432 | 0.82 | 1e-04 | 16×24×27 / 16³ | 2.31e-04 / 1.12e-02 | 2.48e-04 / 1.52e-02 | 1.56e-03 / 5.42e-02 |
| Triclinic water, 3,432 | 0.82 | 1e-05 | 18×24×28 / 16×16×18 | 2.21e-04 / 6.56e-03 | 2.25e-04 / 8.83e-03 | 9.10e-04 / 3.77e-02 |
| Rectangular water, 3,432 | 0.82 | 5e-07 | 35×48×56 / 24×30×35 | 7.29e-05 / 2.51e-03 | 3.49e-05 / 3.54e-03 | 2.47e-04 / 2.05e-02 |
| Triclinic water, 3,432 | 0.82 | 5e-07 | 35×49×60 / 24×32×40 | 8.51e-05 / 2.90e-03 | 4.12e-05 / 3.98e-03 | 1.44e-04 / 2.21e-02 |
| Ethene in water, 21,480 | 0.78 | 1e-05 | 45³ / 27³ | 2.36e-04 / 1.03e-03 | 1.03e-04 / 2.37e-04 | 2.98e-04 / 9.50e-05 |

The rectangular and cubic baselines use the official OpenMM 8.5.0 CUDA mixed wheel. Its triclinic exception kernel fails to compile because the third box-vector parameter is missing its final Z. For the two tilted-cell comparisons we rebuilt the official CUDA plugin with that single spelling correction. On the rectangular control, the rebuilt and wheel results agreed within 1.1e-9 in force and dipole RRMS and 2.3e-7 kJ/mol/atom in maximum energy error. [Official 8.5.0 kernel](https://github.com/openmm/openmm/blob/b55e60882dffcddb2532cceda4201c0fdc9ec2d5/plugins/amoeba/platforms/common/src/kernels/hippoNonbondedExceptions.cc#L16)

In ethene-water, C3 gave smaller force and dipole errors while native PME had the smaller total-energy error. On the first orientation the signed native error was +6.74e-4 kJ/mol/atom in the electrostatics-only control and +5.32e-6 in the full system. The other interactions offset most of that electrostatic error. The corresponding C3 values were +3.83e-4 and +2.98e-4. The H100 rectangular control, the stock Reference-platform triclinic checks, the tighter reference refinement and the per-frame results are included in the validation data. [Automatic mesh validation data](hippo_c3_automatic_mesh.json)

### Independent errors

Each row gives the largest error across ten held-out snapshots on H100 PCIe. Forces and induced dipoles use frame-wise relative RMS errors. Potential energy uses the absolute error per atom in kJ/mol against double-precision, order-seven PME, with no energy offset. Five of the ten snapshots were reserved for a second validation after prototype screening.

| Water atoms | Method | Force RRMS | Induced-dipole RRMS | Potential error (kJ/mol/atom) |
|---|---|---:|---:|---:|
| 21,480 | Official PME | 8.668e-04 | 2.422e-04 | 1.140e-04 |
| 21,480 | ESP PME accuracy | 3.662e-04 | 1.376e-04 | 6.068e-05 |
| 21,480 | ESP high | 9.637e-05 | 2.770e-05 | 1.431e-05 |
| 171,840 | Official PME | 8.585e-04 | 2.500e-04 | 6.755e-05 |
| 171,840 | ESP PME accuracy | 3.665e-04 | 1.368e-04 | 2.928e-05 |
| 171,840 | ESP high | 9.682e-05 | 2.795e-05 | 2.359e-05 |

### Complete MD timings

The original cross-device measurements below report ms per 1 fs constrained Verlet step, with fixed HIPPO OPT coefficients and CUDA mixed precision. Each solver warmed for 250 steps. Eight interleaved timing blocks used 100 steps for the smaller box and 70 for the larger one, with a GPU synchronization after each block.

| GPU | Water atoms | Official PME | ESP PME accuracy | ESP high | ESP high + Auto | Official / ESP PME accuracy |
|---|---:|---:|---:|---:|---:|---:|
| H100 PCIe | 21,480 | 3.123 | 2.510 | 3.418 | — | 1.24× |
| RTX PRO 6000 Blackwell | 21,480 | 1.462 | 1.348 | 8.390 | 1.810 | 1.08× |
| L40S | 21,480 | 1.944 | 1.613 | 9.905 | 2.340 | 1.20× |
| H100 PCIe | 171,840 | 21.180 | 10.990 | 14.799 | — | 1.93× |
| RTX PRO 6000 Blackwell | 171,840 | 16.997 | 6.237 | — | 10.693 | 2.73× |

On five ethene-in-water configurations, the whole-system force RRMS was 3.402e-04 with the PME-accuracy tier and 1.036e-03 with official PME. Maximum potential energy errors were 4.052e-05 and 5.206e-05 kJ/mol/atom against a tighter official double PME reference.

For the 21,480-atom water box, the maximum absolute total-energy slope across three 20 ps NVE trajectories was 3.787e-06 for ESP and 1.205e-05 kJ/mol/atom/ps for official PME. A separate 100 ps trajectory gave 6.719e-07 and 8.300e-06 kJ/mol/atom/ps. These profiles are calibrated for the two water boxes. Check a representative set of configurations before transferring them to another composition or density.

`tools/esp/benchmark_hippo_damping.py --mode pme` exercises the public preset. Use `--heldout` with `--energy-reference` to report forces, induced dipoles and per-atom potential errors. Run `tools/esp/test_hippo_pme_profiles.py` to verify both splits, self terms, window transfer functions and four mesh axes. [Timing rounds, calibration, reference refinements and per-trajectory results](hippo_c3_pme_accuracy.json)

### Blackwell real and reciprocal space

The RTX PRO 6000 Blackwell Server Edition ran both water boxes and all three solvers on the same GPU with a 400 W power limit. Each wall time is the median of 12 interleaved blocks of 224 constrained 1 fs MD steps. CUDA mixed precision, the 0.7 nm cutoff, the 0.6 nm switching distance and the HIPPO polarization coefficients were identical.

| Atoms | Method | Main pair | Polarization fields | Real total | FFT | Reciprocal total | Full step | Speedup vs PME |
|---:|---|---:|---:|---:|---:|---:|---:|---:|
| 21,480 | Official PME | 0.411 | 0.141 | 0.623 | 0.390 | 0.702 | 1.457 | 1.00× |
| 21,480 | C3 before tuning | 0.648 | 0.259 | 0.985 | 0.064 | 0.251 | 1.341 | 1.09× |
| 21,480 | C3 tuned | 0.444 | 0.212 | 0.734 | 0.065 | 0.254 | 1.079 | 1.35× |
| 171,840 | Official PME | 2.238 | 0.823 | 3.263 | 7.350 | 13.268 | 16.960 | 1.00× |
| 171,840 | C3 before tuning | 3.209 | 1.245 | 4.658 | 0.113 | 1.235 | 6.190 | 2.74× |
| 171,840 | C3 tuned | 2.656 | 1.159 | 4.017 | 0.113 | 1.238 | 5.550 | 3.06× |

Times are ms/step. Nsight Systems measured GPU kernels over 48 warmed-up steps in a separate capture. Real space includes the main pair kernel, one fixed and three mutual field launches, their exception kernels and neighbor-list work. The fields column counts the four regular launches. Reciprocal space includes Coulomb and dispersion mesh work, including the FFT subset. The complete step also covers shared buffers, polarization bookkeeping, integration, constraints and host overhead.

Official PME selected 192³/96³ Coulomb/dispersion grids for the small box and 384³/192³ for the large box. Its FFT time grew from 0.390 to 7.350 ms. C3 used 48³/30³ and 96³/60³, with FFT times of 0.065 and 0.113 ms. In the small box, the prior C3 saved 0.451 ms of reciprocal work but spent 0.362 ms more in real space.

The kernels measured here used 64 threads per block for the main pair kernel and 128 for the field kernels on GPUs of compute capability 12.0. The direct dispersion energy and derivative use the same local Hermite polynomial, evaluated in FP32 from the stored FP64 coefficients. In a separate Nsight Compute capture of the 21,480-atom main pair launch, achieved occupancy rose from 9.42% to 14.89%. The number of predicated-on FP64 add, multiply and fused multiply-add thread instructions fell from 31,834,785 to 0.

A separate small-box timing run measured 1.397 ms before tuning, 1.165 ms with the new launch sizes and FP64 Hermite evaluation, and 1.122 ms with both changes.

Each accuracy entry is the largest error across ten held-out frames against double-precision order-seven PME. Potential energy is reported in kJ/mol/atom.

| Atoms | Method | Force RRMS | Induced-dipole RRMS | Absolute potential error |
|---:|---|---:|---:|---:|
| 21,480 | Official PME | 8.5790e-04 | 2.4226e-04 | 9.9013e-05 |
| 21,480 | C3 before tuning | 3.6617e-04 | 1.3764e-04 | 6.0733e-05 |
| 21,480 | C3 tuned | 3.6617e-04 | 1.3764e-04 | 6.0732e-05 |
| 171,840 | Official PME | 8.5134e-04 | 2.5010e-04 | 6.7893e-05 |
| 171,840 | C3 before tuning | 3.6645e-04 | 1.3684e-04 | 2.9257e-05 |
| 171,840 | C3 tuned | 3.6645e-04 | 1.3684e-04 | 2.9262e-05 |

Three 20 ps NVE trajectories in the small box gave maximum absolute energy slopes of 4.92e-06 and 4.43e-06 kJ/mol/atom/ps before and after tuning. [Timing blocks, kernel breakdowns, accuracy and NVE slopes](hippo_c3_blackwell_profile.json)

### Blackwell polarization fields at 21,480 atoms

Of the 71.30 µs excess field time measured for the earlier C3 build, the fixed field accounted for 13.23 µs and the three induced fields for 58.06 µs (81.4%). A fresh same-GPU comparison timed the four regular launches individually. Columns below give mean µs per MD step over 48 profiled steps.

| Method | Fixed | Induced 1 | Induced 2 | Induced 3 | Four fields |
|---|---:|---:|---:|---:|---:|
| Official OpenMM 8.5.0 PME | 40.74 | 35.23 | 35.67 | 35.53 | 147.18 |
| C3 before field lookup | 52.92 | 54.28 | 53.95 | 53.77 | 214.92 |
| C3 with field lookup | 52.97 | 40.73 | 40.63 | 40.58 | 174.92 |

The three induced passes traverse the same atom pairs with different input dipoles. C3 now combines the Slater damping and the active C3 split into two radial weights at the knots of the 4,096-interval C3 table for OO, OH and HH. The regular kernel interpolates the weights for each eligible pair. Exceptions retain their scaling and correction terms, and other exponents and distances use the existing evaluator. The optimization applies to the PME-accuracy C3 preset and to `ESPC5Kernel` on GPUs of compute capability 12.0. It requires `Standard` damping and a cutoff of at most 0.7 nm. On one induced launch, executed warp instructions fell from 31.15 to 21.19 million, and local-memory load sectors fell from 965,898 to zero.

Complete step times below are medians of 12 interleaved blocks of 224 constrained 1 fs steps on one 400 W RTX PRO 6000 Blackwell. Kernel times in ms use the same real and reciprocal categories as the preceding section. The Coulomb and dispersion mesh sides were 192/96 for official PME and 48/30 for C3.

| Method | Main pair | Real total | Reciprocal total | Full step |
|---|---:|---:|---:|---:|
| Official OpenMM 8.5.0 PME | 0.4321 | 0.6540 | 0.7365 | 1.5255 |
| C3 before field lookup | 0.4498 | 0.7442 | 0.2584 | 1.1210 |
| C3 with field lookup | 0.4507 | 0.7050 | 0.2584 | 1.0778 |

The field lookup saved 40.0 µs across the four fields and reduced wall time by 3.85%. On a second GPU, 15 interleaved blocks of 256 steps gave 1.4884, 1.1013 and 1.0753 ms in the same method order. As a size check, eight blocks of 150 steps at 171,840 atoms gave 17.019, 5.555 and 5.318 ms.

The accuracy entries are maxima over ten held-out configurations against double-precision order-seven PME. Absolute potential error is measured in kJ/mol per atom.

| Method | Force RRMS | Induced-dipole RRMS | Absolute potential error |
|---|---:|---:|---:|
| Official OpenMM 8.5.0 PME | 8.57899e-04 | 2.42260e-04 | 9.90139e-05 |
| C3 before field lookup | 3.66170e-04 | 1.37640e-04 | 6.07193e-05 |
| C3 with field lookup | 3.66171e-04 | 1.37641e-04 | 6.05591e-05 |

Across three 20 ps NVE trajectories, maximum absolute total-energy slopes were 1.36e-05 for official PME, 2.62e-06 for the earlier C3 and 6.25e-06 for the new C3 in kJ/mol/atom/ps. With identical starting velocities, the absolute 100 ps slopes were 3.24e-06, 4.29e-06 and 1.36e-06, respectively. [Timing blocks, per-frame errors and profiler counters](hippo_c3_blackwell_fields.json)

## Optional CUDA damping policy

The integrated build accepts a per-Context CUDA property named `HippoDamping`.
The default is `Standard`, which evaluates FP32 expansions for pairs of water atoms
that are 0.078 to 1.5 nm apart. The PME-accuracy factory requires it. `Accurate` evaluates the analytic
damping functions in FP64 for all pairs, and is the default of the high-accuracy factory.
`Auto` enables FP32 interval polynomials in CUDA mixed precision when the CUDA
driver reports an FP32-to-FP64 throughput ratio of at least 16. The policy
applies to native HIPPO PME and ESP. For other precisions
and faster-FP64 GPUs, Auto uses the analytic functions.

On GPUs with little FP64 hardware this choice
decides the speed, because the FP64 damping functions take most of the time. These are ms per 1 fs step for PME with 21,480 water
atoms in a 6.0 nm box and a tolerance of 1e-5, measured on 2026-12-23.

| GPU | Cutoff | Official PME | `Standard` | `Accurate` | `Auto` |
|---|---:|---:|---:|---:|---:|
| RTX PRO 6000 Blackwell | 0.7 nm | 1.66 | 1.25 | 2.86 | 2.02 |
| A100 SXM4 | 0.7 nm | 4.89 | 3.21 | 3.32 | 3.32 |
| H100 PCIe | 0.7 nm | 3.32 | 2.12 | 2.18 | — |

The errors of `Standard` and `Accurate` were nearly the same. For 2,685 water atoms with a 0.9 nm cutoff and the tightest ESP tolerance,
5e-7, the relative force errors were 1.518e-5 and 1.513e-5.

The factory accepts the property as well.

```python
context = app.create_hippo_esp_context(
    system, integrator, preset="H-21k-P5", accuracy="high",
    properties={"Precision": "mixed", "HippoDamping": "Auto"},
)
```

The fitted density exponents are 47.075 and 47.909 nm⁻¹, and the Pauli
exponents are 43.097 and 46.450 nm⁻¹. Each pair and radius is checked at
evaluation time. Other exponents use the analytic evaluator. So do radii
below 0.078125 nm and radii from 0.71875 nm with `Auto` or 1.5 nm with
`Standard`. Choose `Standard` for cutoffs beyond 0.72 nm on GPUs with little
FP64 hardware. The factory offers it only with `accuracy="pme"`. The 41
degree-seven interval polynomials of `Auto` retain
the FP32 rounding residual of each constant coefficient in the final sum.
The scalar audit covers point, mutual, dispersion and Pauli damping against
an 80-digit reference.

| GPU | Atoms | Official PME (ms/step) | ESP Accurate (ms/step) | ESP Auto (ms/step) | Accurate / Auto |
|---|---:|---:|---:|---:|---:|
| RTX PRO 6000 Blackwell | 21,480 | 1.446 | 8.734 | 2.278 | 3.83× |
| L40S | 21,480 | 1.948 | 9.887 | 2.293 | 4.31× |
| H100 PCIe | 171,840 | 21.274 | 14.912 | 14.893 | 1.00× |

Each row used one GPU and eight interleaved timing blocks of 1 fs MD on the
original HIPPO water preset. After 250 warm-up steps per solver, each block
contained 100 steps at 21,480 atoms and 70 at 171,840. The table reports
median wall times. The official column used OpenMM 8.5.0 CUDA in
mixed precision. On Blackwell, the maximum whole-system force RRMS over five
held-out frames was 8.572e-04 for official PME, 9.637e-05
for Accurate and 9.637e-05 for Auto. The corresponding Auto
induced-dipole RRMS was 2.771e-05. Across these frames the largest
absolute Auto–Accurate energy difference was 9.28e-08 kJ/mol per atom.

An additional fixed-coordinate model combined HIPPO19 ethene parameters with 7,158 waters.
Across five solute orientations, the largest absolute energy errors against
double-precision native PME were 1.409e-05 (Accurate) and
1.414e-05 (Auto) kJ/mol per atom. Three 20 ps NVE water
trajectories at 1 fs produced maximum absolute fitted total-energy slopes
of 9.42e-07 and 5.54e-07 kJ/mol per atom per ps,
respectively. Longer timescales and additional force fields require their
own validation.
[Measurements](hippo_damping_measurements.json)

To repeat the comparison on another GPU, run
[`benchmark_hippo_damping.py`](../../tools/esp/benchmark_hippo_damping.py)
with the same `--system`, `--state` and `--heldout` inputs for each solver.
The first two are the XML files of a `System` and a `State` with 21,480 or 171,840 HIPPO water atoms.
`hippo_system()` in [`espbench.py`](../../tools/esp/espbench.py) builds such a system. The optional
`--heldout` file adds reference frames for an accuracy check.
Use `--mode stock` with official OpenMM 8.5.0 and `--mode accurate` or
`--mode auto` with this build. For a system saved in the fork's extended XML
format, use `--export-native native.xml` with the integrated build first.
The script reports one JSON record with per-round times, input hashes and
per-frame force and induced-dipole errors.

## Complete-MD research benchmarks

Each case used one H100 PCIe, CUDA mixed precision, 1 fs, and one timed
segment of 5,000 steps after 1,000 warm-up steps. Both PME baselines use
Ewald tolerance 1e-5. PME 0.7 nm matches the ESP cutoff. At 1.0 nm the
short-range switch interval also changes.

| Particles | ESP (ms/step) | PME 0.7 nm (ms/step) | PME 1.0 nm (ms/step) | 0.7 nm PME / ESP | 1.0 nm PME / ESP |
|---:|---:|---:|---:|---:|---:|
| 21,480 | 3.771 | 4.497 | 5.194 | 1.19× | 1.38× |
| 171,840 | 15.720 | 26.478 | 27.974 | 1.68× | 1.78× |
| 1,374,720 | 112.881 | 214.325 | 217.471 | 1.90× | 1.93× |

PME and ESP evaluated the damping functions in double precision here. Official
OpenMM 8.5.0 uses single precision for them. At 0.7 nm and a tolerance of 1e-5
its PME took 3.123 and 21.180 ms/step for the two smaller boxes, with a force error of 8.7e-4 instead of 5.5e-5.

## Installed-build validation

Both builds of 18 November 2026 ran on one H100 PCIe. Each row uses
five held-out configurations for relative RMS error and one 100-step,
1 fs constrained MD run with state-preserving Context reinitialization
at step 50.

| Build | System | Largest whole-system force RRMS | Largest induced-dipole RRMS |
|---|---|---:|---:|
| Integrated | H-21k | 9.6357e-05 | 2.7703e-05 |
| Integrated | H-171k | 9.6813e-05 | 2.7947e-05 |
| Standalone | H-21k | 9.6358e-05 | 2.7703e-05 |
| Standalone | H-171k | 9.6813e-05 | 2.7947e-05 |

The largest relative constraint residual was 3.45e-9.
The measurements of the periodic replica above use the research executable.
