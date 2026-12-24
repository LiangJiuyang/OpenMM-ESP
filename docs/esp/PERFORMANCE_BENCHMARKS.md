# ESP performance measurements

The [integrated solver guide](INTEGRATED.md) reports speedups within each GPU as native PME or LJPME time divided
by ESP time. Unless a section states otherwise, the measurements below used CUDA mixed precision on one NVIDIA H100
PCIe or RTX PRO 6000 Blackwell Server Edition per comparison. They were made in November 2026 with earlier
kernels, except for [AMOEBA with C5 ESP](#amoeba-with-c5-esp) and [HIPPO at equal accuracy](#hippo-at-equal-accuracy). The
[source data](performance_measurements.json) of the first fixed-charge tables, the LJPME near-field comparison and
the polarizable water runs include the times of every round and the accuracy checks. The other sections link their
own data files.

## Fixed-charge on Blackwell

The tables immediately below describe an earlier build. The later pair-kernel
studies remeasured native PME and LJPME alongside the revised implementations.
[Charge-only PME](#blackwell-charge-only-pme) · [Joint LJPME](#blackwell-ljpme-pair-profiles)

We reused the 72,495-atom TIP3P box, 0.9 nm cutoff, five-point ESP window and
native parameter candidates from the H100 studies. On Blackwell we screened
the candidates against double-precision native PME or LJPME with α = 5.6 nm⁻¹,
a 756³ Coulomb grid and, for LJPME, a 378³ dispersion grid. On 12 calibration
frames we matched both the RMS of the per-frame relative force errors
and the largest absolute potential-energy error per atom. For joint LJPME we
also checked eight additional frames during screening. [H100 Coulomb study](INTEGRATED.md#fixed-charge-coulomb-on-h100-pcie)
· [H100 Coulomb and dispersion study](INTEGRATED.md#fixed-charge-coulomb-and-ljpme-on-h100-pcie)

Among candidates that matched both calibration errors within a factor of 1.05,
we timed the five fastest pilots per profile again in eight interleaved rounds.
We selected one native setting per row by the geometric mean of its median
force-only and force-plus-energy times. Error ratios below are native / ESP,
in force / energy order. The combined C2 native energy error was about 10%
smaller on the nine held-out frames. The combined metric includes both Coulomb
and dispersion contributions.

| Interaction and profile | ESP grid | Native Coulomb α (nm⁻¹) / grid | Native dispersion α (nm⁻¹) / grid | Calibration ratios | Held-out ratios |
|---|---:|---:|---:|---:|---:|
| Coulomb C2 | 70³ | 3.686514 / 192³ | — | 1.013 / 0.993 | 1.017 / 0.951 |
| Coulomb C3 | 80³ | 3.6035 / 200³ | — | 0.986 / 1.006 | 0.986 / 0.947 |
| Coulomb + LJ dispersion C2 | 70³ | 3.84 / 144³ | 3.8275 / 80³ | 1.008 / 0.985 | 1.007 / 0.899 |
| Coulomb + LJ dispersion C3 | 80³ | 3.78 / 128³ | 3.7206 / 70³ | 0.979 / 1.016 | 0.979 / 1.043 |

Each final time is the median of 12 interleaved rounds at fixed coordinates,
with 60 warm-up and 400 timed evaluations per block. The total was timed with
both force groups active and includes their overlap.

| Interaction and profile | Evaluation | Native direct / reciprocal / total (ms) | ESP direct / reciprocal / total (ms) |
|---|---|---:|---:|
| Coulomb C2 | Forces | 0.1373 / 0.2426 / 0.2986 | 0.1589 / 0.0663 / 0.1753 |
| Coulomb C2 | Forces + energy | 0.1948 / 0.2874 / 0.3591 | 0.2274 / 0.0865 / 0.2656 |
| Coulomb C3 | Forces | 0.1405 / 0.2924 / 0.3490 | 0.1629 / 0.0683 / 0.1850 |
| Coulomb C3 | Forces + energy | 0.1949 / 0.3389 / 0.4168 | 0.2436 / 0.0883 / 0.2891 |
| Coulomb + LJ dispersion C2 | Forces | 0.1471 / 0.2879 / 0.3600 | 0.2085 / 0.1076 / 0.2366 |
| Coulomb + LJ dispersion C2 | Forces + energy | 0.1853 / 0.3211 / 0.4317 | 0.3059 / 0.1244 / 0.3386 |
| Coulomb + LJ dispersion C3 | Forces | 0.1465 / 0.2588 / 0.3311 | 0.2201 / 0.1136 / 0.2525 |
| Coulomb + LJ dispersion C3 | Forces + energy | 0.1839 / 0.2888 / 0.4002 | 0.3314 / 0.1338 / 0.3699 |

In the earlier build, ESP spent less time in reciprocal space and more time in direct space in all
eight Blackwell comparisons. The smallest net gain was 1.08× for C3 LJPME
when computing both forces and energy.

### Blackwell charge-only PME

This experiment used the 72,495-atom TIP3P coordinates and retained only the
fixed-charge Coulomb interaction. All Lennard-Jones epsilons, including
exceptions, were zero. ESP used P5, a 0.9 nm cutoff and grids of 70³ (C2) and
80³ (C3). The table compares native PME with the optimized ESP pair kernel.

We screened 108 native C2 control settings and 93 native C3 control settings.
To qualify, native PME had to match both ESP calibration errors within a
factor of 1.05 over 12 frames. We retimed the six fastest pilots per profile
in ten interleaved rounds. Ranking by the geometric mean of the median
force-only and force-plus-energy times selected α = 3.686514 nm⁻¹ at 192³ for C2
and 3.6035 nm⁻¹ at 192³ for C3.

| Profile | Evaluation | Native pair / direct / reciprocal / total (µs) | New ESP pair / direct / reciprocal / total (µs) | Native / new total |
|---|---|---:|---:|---:|
| C2 | Forces | 65.1 / 135.6 / 244.6 / 297.1 | 62.8 / 122.7 / 68.2 / 142.0 | 2.09× |
| C2 | Forces + energy | 103.2 / 187.1 / 292.3 / 362.0 | 104.6 / 178.1 / 88.4 / 197.7 | 1.83× |
| C3 | Forces | 65.2 / 135.9 / 245.9 / 300.7 | 62.9 / 122.8 / 68.9 / 143.2 | 2.10× |
| C3 | Forces + energy | 103.1 / 186.8 / 293.3 / 364.4 | 102.8 / 176.5 / 90.0 / 201.5 | 1.81× |

All four durations are microseconds per evaluation on the same physical RTX
PRO 6000 Blackwell Server Edition in CUDA mixed precision. Pair denotes GPU
time for the ordinary `computeNonbonded` kernel, measured separately with
Nsight Systems in six ranges of 120 calls per case. Direct, reciprocal and
total are wall times from 12 interleaved rounds, each with 60 warm-ups and
400 timed calls at fixed coordinates. The total was measured with both force groups active and includes their overlap.

Against the previous ESP implementation, direct-space time fell by 18–19%
for C2 and 23–25% for C3 across the two request types.
The new ordinary pair kernel reuses the FP32 gradient when energy is requested
and uses one final Coulomb multiply-add in energy units. It masks the result
for both request types. Excluded intramolecular pairs use compensated FP32 to
preserve the small differences between large electrostatic energy contributions.

Each entry below gives the RMS over per-frame relative force errors and the
maximum absolute energy error, in kJ/mol per atom. Both numbers are scaled by
10⁵. The reference was native PME in double precision at α = 5.6 nm⁻¹
on a 756³ grid.

| Profile | Frames | Native force / energy | Previous ESP force / energy | New ESP force / energy |
|---|---|---:|---:|---:|
| C2 | 12 calibration | 1.370 / 1.193 | 1.352 / 1.200 | 1.352 / 1.188 |
| C2 | 8 confirmation | 1.337 / 1.151 | 1.320 / 1.124 | 1.320 / 1.118 |
| C2 | 9 held out | 1.361 / 1.102 | 1.338 / 1.154 | 1.338 / 1.162 |
| C3 | 12 calibration | 2.139 / 1.142 | 2.166 / 1.103 | 2.166 / 1.111 |
| C3 | 8 confirmation | 2.115 / 1.067 | 2.146 / 1.010 | 2.146 / 1.002 |
| C3 | 9 held out | 2.133 / 1.001 | 2.161 / 1.036 | 2.161 / 1.041 |

On nine held-out frames, the native/ESP force and energy error ratios were
1.017 / 0.948 for C2 and 0.987 / 0.961 for C3.
Further checks used the charges of solvated villin, zero and finite separation
for excluded pairs, and ordinary pairs on both sides of the cutoff. The largest
peak-normalized force versus energy finite-difference discrepancy in single or
mixed precision was 2.64e-05 across the tested cutoffs from 0.55 to 1.37 nm.
[Per-round times, native screening and frame errors](blackwell_coulomb_pair_measurements.json)

### Blackwell LJPME near-field optimization

An earlier benchmark compared ESP before and after the
pair-kernel change on one RTX PRO 6000 Blackwell Server Edition. Both builds
used the same 72,495-atom TIP3P box, 0.9 nm cutoff and five-point window.
That pair kernel used compensated FP32 for the radial
polynomials, skips excluded and out-of-cutoff pairs, and skips the dispersion
correction when a pair's C₆ coefficient is zero.

| ESP profile (grid) | Direct forces, previous → optimized (ms) | Direct speedup | Complete MD step, previous → optimized (ms) | Step speedup |
|---|---:|---:|---:|---:|
| C2 (70³) | 1.1045 → 0.1954 | 5.65× | 1.2150 → 0.3094 | 3.93× |
| C3 (80³) | 1.1861 → 0.2076 | 5.71× | 1.3002 → 0.3219 | 4.04× |

Times are medians of six interleaved rounds. Each direct-space block timed
300 force evaluations at fixed coordinates after 35 warm-ups. Each complete
MD block timed 800 constrained 1 fs steps at fixed volume after 150 warm-ups
and included the reciprocal-space changes in the same build. [Per-round measurements](performance_measurements.json)

### Blackwell LJPME pair profiles

We compared native LJPME, the previous ESP implementation and the new pair
kernel on a 72,495-atom TIP3P box with a 0.9 nm cutoff,
CUDA mixed precision and a five-point ESP window. Each row uses the same physical
RTX PRO 6000 Blackwell Server Edition for all three methods. The C2 ESP grid
was 70³ for both channels and the C3 grid was 80³. Native C2-matched settings
used Coulomb α = 3.84 nm⁻¹ at 144³ and dispersion α = 3.8275 nm⁻¹ at 80³.
The C3-matched settings used 3.78 nm⁻¹ at 128³ and 3.7206 nm⁻¹ at 70³.

| Profile | Evaluation | Native direct / reciprocal / total (ms) | Previous ESP direct / reciprocal / total (ms) | New ESP direct / reciprocal / total (ms) | Native / new total |
|---|---|---:|---:|---:|---:|
| C2 | Forces | 0.1423 / 0.2887 / 0.3545 | 0.1953 / 0.1079 / 0.2326 | 0.1333 / 0.1074 / 0.1720 | 2.06× |
| C2 | Forces + energy | 0.1910 / 0.3234 / 0.4368 | 0.2890 / 0.1288 / 0.3369 | 0.1843 / 0.1261 / 0.2371 | 1.84× |
| C3 | Forces | 0.1393 / 0.2589 / 0.3263 | 0.2062 / 0.1137 / 0.2451 | 0.1359 / 0.1142 / 0.1781 | 1.83× |
| C3 | Forces + energy | 0.1908 / 0.2904 / 0.4047 | 0.3206 / 0.1336 / 0.3654 | 0.1848 / 0.1336 / 0.2413 | 1.68× |

Times are medians of 12 counterbalanced rounds, each with 60 warm-up and
400 timed calls at fixed coordinates. Direct and reciprocal work can overlap in
the independently measured total. New ESP beat the native direct time in all
12 force-only rounds and 11 of 12 force-plus-energy rounds for each profile.

Nsight Systems measured the duration of the ordinary pair kernel on another
single GPU. Six blocks of 120 calls per case gave the following medians.
The direct group also includes exclusion corrections, buffer clearing and
neighbor-list work.

| Profile | Evaluation | Native pair (µs) | Previous ESP pair (µs) | New ESP pair (µs) | Native / previous / new warp instructions (millions) |
|---|---|---:|---:|---:|---:|
| C2 | Forces | 79.4 | 138.2 | 76.2 | 91.9 / 172.9 / 84.5 |
| C2 | Forces + energy | 109.7 | 222.5 | 112.5 | 110.6 / 290.2 / 125.6 |
| C3 | Forces | 79.0 | 144.7 | 76.8 | 91.9 / 190.7 / 86.4 |
| C3 | Forces + energy | 109.7 | 242.1 | 113.2 | 110.6 / 329.1 / 127.0 |

To estimate the cost of each radial split inside the fused kernel, we compiled
four diagnostic variants per method. All retained the pair traversal and the
ordinary LJ interaction including its cutoff shift. Variants enabled neither
split, Coulomb only, dispersion only, or both. The table attributes to each
split its mean incremental time over the two orders of adding it. Each profile
was tested on one GPU in six interleaved blocks. Shared work and instruction
overlap affect these marginal costs. Only the full interaction was used for
physical validation and wall-time comparisons.

| Profile | Evaluation | Native Coulomb / dispersion (µs) | Previous ESP Coulomb / dispersion (µs) | New ESP Coulomb / dispersion (µs) |
|---|---|---:|---:|---:|
| C2 | Forces | 9.1 / 8.6 | 43.0 / 28.5 | 8.3 / 6.5 |
| C2 | Forces + energy | 4.0 / 1.6 | 72.9 / 37.0 | 4.2 / 3.2 |
| C3 | Forces | 10.0 / 7.5 | 52.4 / 33.8 | 11.1 / 5.7 |
| C3 | Forces + energy | 5.8 / 2.9 | 99.7 / 46.9 | 5.6 / 2.8 |

The previous kernel carried high and low parts through separate endpoint
calculations for the gradient and potential. Coulomb contributed most of the
extra time, particularly when energy was requested. The new kernel evaluates
a shorter FP32 gradient and reuses its higher-order terms for energy. In the
force-only path, it applies the interaction mask to the result. When energy
is requested it skips excluded and out-of-cutoff pairs and skips the dispersion
split for zero C₆. The separate exclusion kernel also skips zero-C₆ dispersion.
With energy, the ordinary pair kernel still took 2.8–3.5 µs longer than native.
ESP cleared its buffers in 2.3–2.7 µs versus 6.2–8.1 µs for native, and the
bonded kernel containing the exclusion corrections took 7.9 µs versus 4.5–4.6 µs.

**Accuracy.** We compared all three methods with double-precision native
LJPME at α = 5.6 nm⁻¹ on 756³ Coulomb and 378³ dispersion grids. Each entry
gives the RMS of the per-frame relative force errors and the largest absolute
potential-energy error in kJ/mol per atom. Both numbers are in units of 10⁻⁵.

| Profile | Frames | Native force / energy | Previous ESP force / energy | New ESP force / energy |
|---|---|---:|---:|---:|
| C2 | 12 calibration | 1.405 / 1.041 | 1.394 / 1.057 | 1.394 / 1.053 |
| C2 | 9 held out | 1.373 / 0.869 | 1.363 / 0.989 | 1.363 / 0.988 |
| C3 | 12 calibration | 2.125 / 1.277 | 2.171 / 1.257 | 2.172 / 1.266 |
| C3 | 9 held out | 2.109 / 1.273 | 2.155 / 1.221 | 2.155 / 1.230 |

On eight additional confirmation frames, the maximum energy error changed by
+2.0% for C2 and −1.3% for C3 relative to the previous ESP. On the nine
held-out frames, native C2 had a 12% smaller maximum energy error than new ESP.
Tests also covered isolated C₆ forces and energies, water with LJ sites on
every atom, solvated villin, finite differences across the cutoff and three
10 ps fixed-volume NVE trials per profile and build. Across 0.55, 0.90, 1.37 and
2.0 nm cutoffs, two-site energy and force errors relative to the same ESP split
in double precision were at most 6.9×10⁻⁷ and 1.04×10⁻⁶ of their respective
peak magnitudes in single and mixed precision. On villin (8,867 atoms),
the new kernel reduced direct force time from 0.0671 to 0.0487 ms for C2
and from 0.0704 to 0.0493 ms for C3. Full force evaluation improved by
2.4–2.7% on this smaller system. [Block timings, kernel profiles, frame errors and regression results](blackwell_ljpme_pair_measurements.json)

## AMOEBA with C5 ESP

These are the systems of the paper's AMOEBA benchmarks, timed on 2026-12-22 and 23 with the current solver on one
GPU in mixed precision. In the first table PME and `ESPC5Kernel` ran alternately in the same build with an
Ewald error tolerance of 1e-5. Each run was a new process that started from the same state.
A run measures complete MD steps: 5,000 timed steps after 1,000 warm-up steps for the protein; 1,000 timed steps after 300 warm-up steps for the water (2,000 after 500 at 0.9 nm on the H100 PCIe).
The protein used a multiple time step integrator with a 2 fs outer step and eight 0.25 fs inner steps. The water
used 1 fs Verlet steps.
OpenMM selected the PME parameters from the tolerance. The induced dipoles were converged to
1e-5 D for the protein and 1e-6 D for the water. The paper reports speedups of 4.76× for the protein at 0.7 nm and 4.55×
for the water at 0.9 nm. They were measured on an H100 PCIe with a [development version of this solver](../../esp-pol-c5/patches/timed-build/README.md),
which has the same kernels.

| System | Cutoff | GPU | Method | Times of the runs (ms/step) | Mean |
|---|---:|---|---|---:|---:|
| Solvated protein (1EZG) | 0.7 nm | L40S | PME | 25.731 / 25.349 / 25.690 / 25.511 / 25.665 | 25.589 |
| Solvated protein (1EZG) | 0.7 nm | L40S | C⁵ ESP | 2.580 / 2.660 / 2.560 / 2.565 / 2.566 | 2.586 |
| Solvated protein (1EZG) | 0.7 nm | RTX PRO 6000 Blackwell | PME | 10.002 / 10.164 / 10.063 / 10.120 / 10.061 | 10.082 |
| Solvated protein (1EZG) | 0.7 nm | RTX PRO 6000 Blackwell | C⁵ ESP | 1.975 / 1.956 / 1.963 / 1.958 / 1.952 | 1.961 |
| Solvated protein (1EZG) | 0.7 nm | H100 PCIe | PME | 17.566 / 17.810 / 17.795 / 17.886 / 17.679 | 17.747 |
| Solvated protein (1EZG) | 0.7 nm | H100 PCIe | C⁵ ESP | 3.817 / 3.774 / 3.813 / 3.824 / 3.772 | 3.800 |
| Water | 0.7 nm | RTX PRO 6000 Blackwell | PME | 86.494 / 86.511 / 86.503 / 86.504 / 86.519 | 86.506 |
| Water | 0.7 nm | RTX PRO 6000 Blackwell | C⁵ ESP | 9.810 / 9.820 / 9.835 / 9.825 / 9.816 | 9.821 |
| Water | 0.7 nm | H100 PCIe | PME | 82.889 / 82.567 / 82.557 / 82.763 / 82.685 | 82.692 |
| Water | 0.7 nm | H100 PCIe | C⁵ ESP | 17.287 / 17.368 / 17.455 / 17.394 / 17.459 | 17.393 |
| Water | 0.9 nm | L40S | PME | 179.227 / 179.316 / 179.288 / 179.272 / 179.279 | 179.276 |
| Water | 0.9 nm | L40S | C⁵ ESP | 12.867 / 12.877 / 12.857 / 12.852 / 12.878 | 12.866 |
| Water | 0.9 nm | RTX PRO 6000 Blackwell | PME | 79.616 / 79.630 / 79.630 / 79.637 / 79.630 | 79.629 |
| Water | 0.9 nm | RTX PRO 6000 Blackwell | C⁵ ESP | 9.134 / 9.165 / 9.167 / 9.165 / 9.153 | 9.157 |
| Water | 0.9 nm | H100 PCIe | PME | 78.308 / 78.371 / 78.311 / 78.391 / 78.381 | 78.352 |
| Water | 0.9 nm | H100 PCIe | C⁵ ESP | 17.455 / 17.492 / 17.453 / 17.491 / 17.456 | 17.469 |

The [default Ewald cutoff of Tinker](https://github.com/TinkerTools/tinker/blob/68e3a022c9859c3b924943a7cf9028cbabe363cd/source/cutoffs.f) is 0.7 nm.
OpenMM's own [AMOEBA benchmark](../../examples/benchmarks/benchmark.py) uses it as well, with a tolerance of 7.5e-4.
At 0.7 nm and 1e-5 the PME of this build is faster than that of the official OpenMM 8.5.0 wheel:

| PME at 0.7 nm (ms/step) | RTX PRO 6000 Blackwell | H100 PCIe |
|---|---:|---:|
| Solvated protein (1EZG), official OpenMM 8.5.0 | 11.96 | 20.97 |
| Solvated protein (1EZG), this build | 10.08 | 17.75 |
| Water, official OpenMM 8.5.0 | 93.70 | 93.20 |
| Water, this build | 86.51 | 82.69 |

The official values are means of two runs of the same length. The release 8.6.1 has the same AMOEBA kernels as 8.5.0.

With the same tolerance the forces of PME are more accurate than those of ESP. The forces of both methods are equally accurate
with a PME tolerance of 3e-5. It is the largest tested one that keeps the errors of the multipole forces and the induced
dipoles below 5e-5, as ESP does with 1e-5. The PME of this build shares the near-field kernels of ESP. ESP also has its own
kernels for spreading, interpolation and FFT.
The L40S used the tolerances found on the other two GPUs. The following times at 0.7 nm are from separate runs of the same length:

| System | GPU | Method | Tolerance | Times of the runs (ms/step) | Mean | PME / ESP |
|---|---|---|---:|---:|---:|---:|
| Solvated protein (1EZG) | RTX PRO 6000 Blackwell | PME, official OpenMM 8.5.0 | 3e-5 | 7.075 / 6.988 / 7.083 / 7.021 / 6.953 | 7.024 | 3.5× |
| Solvated protein (1EZG) | RTX PRO 6000 Blackwell | PME, this build | 3e-5 | 5.439 / 5.462 / 5.471 / 5.433 / 5.338 | 5.429 | 2.7× |
| Solvated protein (1EZG) | RTX PRO 6000 Blackwell | C⁵ ESP | 1e-5 | 1.985 / 1.966 / 1.985 / 2.008 / 1.977 | 1.984 | |
| Solvated protein (1EZG) | H100 PCIe | PME, official OpenMM 8.5.0 | 3e-5 | 13.752 / 13.789 / 13.822 / 13.648 / 13.996 | 13.801 | 3.6× |
| Solvated protein (1EZG) | H100 PCIe | PME, this build | 3e-5 | 10.698 / 10.632 / 10.765 / 10.759 / 10.891 | 10.749 | 2.8× |
| Solvated protein (1EZG) | H100 PCIe | C⁵ ESP | 1e-5 | 3.871 / 3.772 / 3.781 / 3.784 / 3.810 | 3.804 | |
| Solvated protein (1EZG) | L40S | PME, official OpenMM 8.5.0 | 3e-5 | 9.767 / 9.909 / 9.889 / 9.907 / 10.050 | 9.904 | 3.9× |
| Solvated protein (1EZG) | L40S | PME, this build | 3e-5 | 8.036 / 8.047 / 8.046 / 8.108 / 8.130 | 8.073 | 3.2× |
| Solvated protein (1EZG) | L40S | C⁵ ESP | 1e-5 | 2.538 / 2.519 / 2.540 / 2.575 / 2.549 | 2.544 | |
| Water | RTX PRO 6000 Blackwell | PME, official OpenMM 8.5.0 | 3e-5 | 52.106 / 52.136 / 52.146 / 52.114 / 52.103 | 52.121 | 5.3× |
| Water | RTX PRO 6000 Blackwell | PME, this build | 3e-5 | 44.842 / 44.852 / 44.827 / 44.848 / 44.839 | 44.842 | 4.6× |
| Water | RTX PRO 6000 Blackwell | C⁵ ESP | 1e-5 | 9.811 / 9.833 / 9.831 / 9.822 / 9.831 | 9.826 | |
| Water | H100 PCIe | PME, official OpenMM 8.5.0 | 3e-5 | 57.953 / 57.904 / 57.961 / 57.997 / 57.801 | 57.923 | 3.3× |
| Water | H100 PCIe | PME, this build | 3e-5 | 47.365 / 47.270 / 47.372 / 47.279 / 47.377 | 47.333 | 2.7× |
| Water | H100 PCIe | C⁵ ESP | 1e-5 | 17.347 / 17.347 / 17.302 / 17.439 / 17.358 | 17.359 | |
| Water | L40S | PME, official OpenMM 8.5.0 | 3e-5 | 109.320 / 109.362 / 109.398 / 109.362 / 109.365 | 109.361 | 7.2× |
| Water | L40S | PME, this build | 3e-5 | 101.910 / 101.926 / 101.941 / 101.945 / 101.940 | 101.932 | 6.7× |
| Water | L40S | C⁵ ESP | 1e-5 | 15.144 / 15.183 / 15.196 / 15.184 / 15.181 | 15.178 | |

The speedup grows with the accuracy that a simulation needs, because a looser tolerance makes PME faster but not C⁵ ESP.
In single runs with tolerances of 5e-5 and 1e-4 the PME of this build took 26.4 and 16.8 ms/step for the water
on the RTX PRO 6000 Blackwell and 37.4 and 28.7 ms/step on the H100 PCIe. The errors of its multipole forces
were 6.35e-5 and 1.17e-4.

The next table compares electrostatic cutoffs with a tolerance of 1e-5 for PME and ESP (times in ms/step, fastest in
bold). The cutoff of the van der Waals interactions did not change. Cutoffs that the first table does not list were
timed in one to three shorter runs each.

| System | GPU | Method | 0.6 nm | 0.7 nm | 0.8 nm | 0.9 nm | 1.0 nm | 1.1 nm | 1.2 nm | 1.3 nm | 1.4 nm | 1.5 nm | 1.6 nm |
|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Solvated protein (1EZG) | L40S | PME | — | 25.59 | 10.98 | 8.70 | 7.12 | **6.36** | 7.28 | 6.91 | 7.49 | — | — |
| Solvated protein (1EZG) | L40S | C⁵ ESP | 2.94 | 2.59 | **2.47** | 2.62 | 2.89 | — | — | — | — | — | — |
| Solvated protein (1EZG) | RTX PRO 6000 Blackwell | PME | — | 10.08 | 5.96 | 5.73 | 4.78 | **4.58** | 5.15 | 5.04 | 5.34 | — | — |
| Solvated protein (1EZG) | RTX PRO 6000 Blackwell | C⁵ ESP | 2.22 | 1.96 | **1.96** | 2.09 | 2.36 | — | — | — | — | — | — |
| Solvated protein (1EZG) | H100 PCIe | PME | — | 17.75 | 12.75 | 11.51 | 9.22 | **7.99** | 9.42 | 8.98 | 9.90 | — | — |
| Solvated protein (1EZG) | H100 PCIe | C⁵ ESP | 4.24 | 3.80 | **3.76** | 4.05 | 4.62 | — | — | — | — | — | — |
| Water | L40S | PME | — | — | — | 179.28 | 96.17 | 64.72 | 48.52 | 43.24 | **40.22** | 42.31 | 45.87 |
| Water | L40S | C⁵ ESP | — | 15.08 | **12.33** | 12.87 | 14.29 | 16.43 | 19.24 | — | — | — | — |
| Water | RTX PRO 6000 Blackwell | PME | — | 86.51 | — | 79.63 | 41.31 | 27.85 | **26.82** | 26.97 | 28.17 | 30.38 | — |
| Water | RTX PRO 6000 Blackwell | C⁵ ESP | — | 9.82 | **8.75** | 9.16 | 10.54 | 12.32 | 14.47 | — | — | — | — |
| Water | H100 PCIe | PME | — | 82.69 | — | 78.35 | 50.01 | **45.69** | 46.71 | 48.69 | 51.10 | 55.50 | — |
| Water | H100 PCIe | C⁵ ESP | — | 17.39 | **16.16** | 17.47 | 20.13 | 23.74 | — | — | — | — | — |

PME gains from a longer cutoff because its mesh becomes smaller. The PME mesh of the protein shrinks from
224³ at 0.7 nm to 144³ at 1.1 nm, and that of the water from 378³ at 0.7 nm to 189³ at 1.4 nm. ESP already
uses 96³ and 160³ at 0.7 nm. With the same tolerance of 1e-5 and each method at its own fastest cutoff, ESP was 2.6× / 2.3× / 2.1× faster for the protein
and 3.3× / 3.1× / 2.8× faster for the water on the L40S / RTX PRO 6000 Blackwell / H100 PCIe.

| Compared forces of the starting configuration | Protein | Water |
|---|---:|---:|
| Multipole forces, integrated C⁵ ESP against the paper's build | 1.3e-6 | 2.0e-6 |
| Induced dipoles, integrated C⁵ ESP against the paper's build | 8.1e-7 | 1.0e-6 |

All differences are relative RMS values over the whole system. The next table gives the errors of the starting
configuration at the cutoffs of the first table and at the fastest ones. At 0.7 nm the official PME has the same errors as the PME of this build. The errors of the equal-accuracy settings were also measured on the L40S and agree with the table. The fastest PME cutoff of the water on the H100 PCIe, 1.1 nm, lies between those
of the table. The reference is PME in double precision with a 1.2 nm cutoff, the splitting
parameter for a tolerance of 1e-7, meshes of 400³ and 672³ points and induced dipoles converged to 1e-7 D.

| System | Method | Tolerance | Cutoff | Mesh | Multipole forces | Induced dipoles |
|---|---|---:|---:|---:|---:|---:|
| Solvated protein (1EZG) | PME | 1e-5 | 0.7 nm | 224³ | 1.76e-5 | 2.38e-5 |
| Solvated protein (1EZG) | PME | 3e-5 | 0.7 nm | 175³ | 3.85e-5 | 4.97e-5 |
| Solvated protein (1EZG) | PME | 1e-5 | 1.1 nm | 144³ | 8.85e-6 | 1.88e-5 |
| Solvated protein (1EZG) | C⁵ ESP | 1e-5 | 0.7 nm | 96³ | 3.82e-5 | 4.20e-5 |
| Solvated protein (1EZG) | C⁵ ESP | 1e-5 | 0.8 nm | 80³ | 2.70e-5 | 3.43e-5 |
| Water | PME | 1e-5 | 0.7 nm | 378³ | 1.83e-5 | 1.86e-5 |
| Water | PME | 3e-5 | 0.7 nm | 288³ | 4.12e-5 | 4.91e-5 |
| Water | PME | 1e-5 | 0.9 nm | 294³ | 1.19e-5 | 1.39e-5 |
| Water | PME | 1e-5 | 1.2 nm | 224³ | 9.33e-6 | 1.07e-5 |
| Water | PME | 1e-5 | 1.4 nm | 189³ | 8.95e-6 | 9.70e-6 |
| Water | C⁵ ESP | 1e-5 | 0.7 nm | 160³ | 4.28e-5 | 4.15e-5 |
| Water | C⁵ ESP | 1e-5 | 0.9 nm | 120³ | 2.16e-5 | 2.38e-5 |
| Water | C⁵ ESP | 1e-5 | 0.8 nm | 135³ | 2.90e-5 | 3.13e-5 |

[Source data](amoeba_c5_measurements.json)

The protein system is part of the paper's [companion data](../../esp-pol-c5/README.md). For water, the following command times both
methods on a box of the same size that the script generates itself:

```sh
python tools/esp/espbench.py timing --model amoeba --tiles 4 --what full --cutoffs 0.9 --tols 1e-5 \
  --epsilon 1e-6 --method pme --method esp-c5
```

## HIPPO at equal accuracy

These are the two smaller water boxes of the paper's HIPPO benchmarks, timed on 2026-12-23 with the current solver on
one GPU in mixed precision. ESP used the presets of [`create_hippo_esp_context`](INTEGRATED.md#hippo-esp-presets) with
a tolerance of 1e-5. The baselines are two versions of PME:

- the PME of the official OpenMM 8.5.0 release (wheels `OpenMM` and `OpenMM-CUDA-12`, git revision b55e608). The release
  8.6.1 has the same HIPPO kernels.
- the PME of this build with `HippoDamping=Standard`. It shares the near-field kernels of ESP with one exception.
  On the RTX PRO 6000 Blackwell the default preset has its own
  [kernel for the field of the induced dipoles](HIPPO_P5_PRESETS.md#blackwell-polarization-fields-at-21480-atoms).
  ESP also has its own kernels for spreading, interpolation and FFT.

Both used the fifth-order PME of OpenMM with the parameters that OpenMM selects from the tolerance. The force error is the
relative RMS error over the whole system against PME in double precision. The tables give the largest value over 5
configurations of the smaller box and 3 of the larger one. For the PME of this build each row uses the fastest tested
tolerance with a force error not larger than that of ESP. For the official release each row uses the largest tested
tolerance with a force error below 1e-3.
On the L40S we timed the default preset, and PME used the tolerances found on the other two GPUs.

| Atoms | PME, tolerance | Its force error | ESP | Its force error | RTX PRO 6000 Blackwell, PME → ESP (ms/step) | H100 PCIe, PME → ESP (ms/step) | L40S, PME → ESP (ms/step) |
|---:|---|---:|---|---:|---:|---:|---:|
| 21,480 | official OpenMM 8.5.0, 2e-4 | 9.83e-4 | default preset | 3.67e-4 | 1.089 → 0.568 (1.9×) | 2.385 → 0.876 (2.7×) | 1.411 → 0.586 (2.4×) |
| 21,480 | this build, 1.3e-4 | 3.21e-4 | default preset | 3.67e-4 | 0.693 → 0.568 (1.2×) | 1.144 → 0.876 (1.3×) | 0.855 → 0.586 (1.5×) |
| 21,480 | this build, 2.8e-5 | 9.55e-5 | `accuracy="high"` | 9.65e-5 | 0.901 → 0.815 (1.1×) | 1.544 → 1.129 (1.4×) | — |
| 171,840 | official OpenMM 8.5.0, 2e-4 | 9.74e-4 | default preset | 3.67e-4 | 5.397 → 2.490 (2.2×) | 10.563 → 4.538 (2.3×) | 7.095 → 3.251 (2.2×) |
| 171,840 | this build, 1.5e-4 | 3.57e-4 | default preset | 3.67e-4 | 3.779 → 2.490 (1.5×) | 6.417 → 4.538 (1.4×) | 5.235 → 3.251 (1.6×) |
| 171,840 | this build, 2.8e-5 | 9.54e-5 | `accuracy="high"` | 9.74e-5 | 6.470 → 5.146 (1.3×) | 10.911 → 6.396 (1.7×) | — |

In mixed precision OpenMM computes the forces in single precision. The damping functions of the official release lose
digits there. This keeps its force error above 8.5e-4, so that a tolerance below 2e-4 costs time but gains little:

| Atoms | Tolerance of the official PME | Coulomb / dispersion mesh | Force error | RTX PRO 6000 Blackwell (ms/step) | H100 PCIe (ms/step) |
|---:|---:|---:|---:|---:|---:|
| 21,480 | 1e-5 | 192³ / 96³ | 8.64e-4 | 1.478 | 3.145 |
| 21,480 | 5e-5 | 128³ / 64³ | 8.74e-4 | 1.153 | 2.550 |
| 21,480 | 1e-4 | 108³ / 54³ | 8.99e-4 | 1.096 | 2.499 |
| 21,480 | 2e-4 | 90³ / 45³ | 9.83e-4 | 1.089 | 2.385 |
| 21,480 | 5e-4 | 70³ / 35³ | 1.53e-3 | 1.020 | 2.396 |
| 171,840 | 1e-5 | 384³ / 192³ | 8.59e-4 | 16.748 | 21.264 |
| 171,840 | 5e-5 | 256³ / 128³ | 8.69e-4 | 6.263 | 12.648 |
| 171,840 | 1e-4 | 216³ / 108³ | 8.93e-4 | 5.715 | 11.132 |
| 171,840 | 2e-4 | 180³ / 90³ | 9.74e-4 | 5.397 | 10.563 |
| 171,840 | 5e-4 | 140³ / 70³ | 1.46e-3 | 5.178 | 10.034 |

The [damping functions](HIPPO_P5_PRESETS.md#optional-cuda-damping-policy) of this build avoid this loss. The high-accuracy ESP
preset ran with `HippoDamping=Auto` instead of its default `Accurate`. On the RTX PRO 6000 `Auto` is slower than the
`Standard` damping of the PME runs, which lowers the speedup there.

Every run was a new process that started from the same state. It measured complete 1 fs Verlet steps with rigid water:
5,000 timed steps after 1,000 warm-up steps for 21,480 atoms and 2,000 after 500 for 171,840 atoms. The real-space
cutoff was 0.7 nm and the switching distance 0.6 nm. The times are means of five runs. The official PME ran once at each of
the tolerances 5e-5, 1e-4 and 5e-4. For 171,840 atoms these runs had 1,000 timed steps after 300 warm-up steps.

The paper reports speedups of 1.74× for 21,480 atoms and 2.66× for 171,840 atoms over PME with a tolerance of 1e-5 on an
H100 PCIe. They were measured with a [development version of this solver](../../esp-pol-c5/patches/timed-build/README.md). There C⁵ ESP used the
meshes of the high-accuracy preset, and both methods evaluated the two-center damping functions in double precision.

| Atoms | GPU | Method | Tolerance | Times of the runs (ms/step) | Mean |
|---:|---|---|---:|---:|---:|
| 21,480 | RTX PRO 6000 Blackwell | PME, official OpenMM 8.5.0 | 2e-4 | 1.131 / 1.090 / 1.075 / 1.072 / 1.079 | 1.089 |
| 21,480 | RTX PRO 6000 Blackwell | PME, this build, `Standard` damping | 1.3e-4 | 0.716 / 0.699 / 0.681 / 0.684 / 0.687 | 0.693 |
| 21,480 | RTX PRO 6000 Blackwell | PME, this build, `Standard` damping | 2.8e-5 | 0.914 / 0.899 / 0.901 / 0.890 / 0.900 | 0.901 |
| 21,480 | RTX PRO 6000 Blackwell | ESP, default preset | 1e-5 | 0.577 / 0.569 / 0.572 / 0.560 / 0.564 | 0.568 |
| 21,480 | RTX PRO 6000 Blackwell | ESP, `accuracy="high"`, `Auto` damping | 1e-5 | 0.830 / 0.813 / 0.816 / 0.812 / 0.805 | 0.815 |
| 21,480 | H100 PCIe | PME, official OpenMM 8.5.0 | 2e-4 | 2.368 / 2.422 / 2.365 / 2.430 / 2.341 | 2.385 |
| 21,480 | H100 PCIe | PME, this build, `Standard` damping | 1.3e-4 | 1.130 / 1.149 / 1.128 / 1.150 / 1.161 | 1.144 |
| 21,480 | H100 PCIe | PME, this build, `Standard` damping | 2.8e-5 | 1.544 / 1.565 / 1.544 / 1.544 / 1.523 | 1.544 |
| 21,480 | H100 PCIe | ESP, default preset | 1e-5 | 0.880 / 0.867 / 0.883 / 0.868 / 0.880 | 0.876 |
| 21,480 | H100 PCIe | ESP, `accuracy="high"`, `Auto` damping | 1e-5 | 1.124 / 1.133 / 1.123 / 1.140 / 1.125 | 1.129 |
| 21,480 | L40S | PME, official OpenMM 8.5.0 | 2e-4 | 1.411 / 1.411 / 1.409 / 1.412 / 1.413 | 1.411 |
| 21,480 | L40S | PME, this build, `Standard` damping | 1.3e-4 | 0.854 / 0.854 / 0.853 / 0.855 / 0.857 | 0.855 |
| 21,480 | L40S | ESP, default preset | 1e-5 | 0.584 / 0.585 / 0.587 / 0.587 / 0.587 | 0.586 |
| 171,840 | RTX PRO 6000 Blackwell | PME, official OpenMM 8.5.0 | 2e-4 | 5.387 / 5.402 / 5.404 / 5.398 / 5.394 | 5.397 |
| 171,840 | RTX PRO 6000 Blackwell | PME, this build, `Standard` damping | 1.5e-4 | 3.777 / 3.779 / 3.777 / 3.781 / 3.779 | 3.779 |
| 171,840 | RTX PRO 6000 Blackwell | PME, this build, `Standard` damping | 2.8e-5 | 6.455 / 6.461 / 6.511 / 6.463 / 6.458 | 6.470 |
| 171,840 | RTX PRO 6000 Blackwell | ESP, default preset | 1e-5 | 2.476 / 2.536 / 2.483 / 2.478 / 2.475 | 2.490 |
| 171,840 | RTX PRO 6000 Blackwell | ESP, `accuracy="high"`, `Auto` damping | 1e-5 | 5.122 / 5.143 / 5.211 / 5.131 / 5.122 | 5.146 |
| 171,840 | H100 PCIe | PME, official OpenMM 8.5.0 | 2e-4 | 10.541 / 10.463 / 10.556 / 10.700 / 10.553 | 10.563 |
| 171,840 | H100 PCIe | PME, this build, `Standard` damping | 1.5e-4 | 6.395 / 6.422 / 6.422 / 6.422 / 6.422 | 6.417 |
| 171,840 | H100 PCIe | PME, this build, `Standard` damping | 2.8e-5 | 10.937 / 10.909 / 10.893 / 10.932 / 10.886 | 10.911 |
| 171,840 | H100 PCIe | ESP, default preset | 1e-5 | 4.519 / 4.527 / 4.527 / 4.559 / 4.558 | 4.538 |
| 171,840 | H100 PCIe | ESP, `accuracy="high"`, `Auto` damping | 1e-5 | 6.360 / 6.402 / 6.402 / 6.409 / 6.409 | 6.396 |
| 171,840 | L40S | PME, official OpenMM 8.5.0 | 2e-4 | 7.092 / 7.112 / 7.106 / 7.086 / 7.077 | 7.095 |
| 171,840 | L40S | PME, this build, `Standard` damping | 1.5e-4 | 5.238 / 5.239 / 5.230 / 5.233 / 5.233 | 5.235 |
| 171,840 | L40S | ESP, default preset | 1e-5 | 3.251 / 3.258 / 3.248 / 3.249 / 3.248 | 3.251 |

The next table gives the largest errors over 5 configurations of the smaller box and 3 of the larger one. Forces and
induced dipoles are relative RMS errors over the whole system and energies are in kJ/mol per atom. The reference is PME in
double precision with a splitting parameter of 5.2 nm⁻¹ and Coulomb meshes of 600³ and 1000³ points. Its forces differ
from those of a second reference with 5.4 nm⁻¹, 540³ and 900³ points by 1.3e-5 and 1.9e-5. The errors of the settings timed on the
L40S were also measured there and agree with the table.

| Atoms | Method | Tolerance | Coulomb / dispersion mesh | Forces | Induced dipoles | Energy |
|---:|---|---:|---:|---:|---:|---:|
| 21,480 | PME, official OpenMM 8.5.0 | 2e-4 | 90³ / 45³ | 9.83e-4 | 3.16e-4 | 3.56e-4 |
| 21,480 | PME, this build, `Standard` damping | 1.3e-4 | 100³ / 50³ | 3.21e-4 | 1.39e-4 | 1.98e-4 |
| 21,480 | PME, this build, `Standard` damping | 2.8e-5 | 150³ / 75³ | 9.55e-5 | 3.45e-5 | 9.37e-5 |
| 21,480 | ESP, default preset | 1e-5 | 48³ / 30³ | 3.67e-4 | 1.37e-4 | 2.00e-5 |
| 21,480 | ESP, `accuracy="high"`, `Auto` damping | 1e-5 | 90³ / 42³ | 9.65e-5 | 2.81e-5 | 1.57e-5 |
| 171,840 | PME, official OpenMM 8.5.0 | 2e-4 | 180³ / 90³ | 9.74e-4 | 3.21e-4 | 1.76e-4 |
| 171,840 | PME, this build, `Standard` damping | 1.5e-4 | 196³ / 98³ | 3.57e-4 | 1.56e-4 | 1.69e-4 |
| 171,840 | PME, this build, `Standard` damping | 2.8e-5 | 300³ / 150³ | 9.54e-5 | 3.43e-5 | 1.06e-4 |
| 171,840 | ESP, default preset | 1e-5 | 96³ / 60³ | 3.67e-4 | 1.37e-4 | 2.16e-5 |
| 171,840 | ESP, `accuracy="high"`, `Auto` damping | 1e-5 | 180³ / 84³ | 9.74e-5 | 2.81e-5 | 2.92e-5 |

### Shorter cutoffs

The cutoff of 0.7 nm above is the default Ewald cutoff of Tinker for electrostatics and dispersion. On the H100 the near field takes
two thirds of an ESP step for 171,840 atoms. A shorter cutoff therefore saves time as long as the meshes stay cheap. For 171,840 atoms
a step with a cutoff of 0.6 nm and finer meshes takes 10% to 14% less time than with 0.7 nm and the automatic meshes. The force error
rises from 3.67e-4 to 4.34e-4.

In HIPPO the cutoff truncates only repulsion and charge transfer. Tinker truncates both at 0.6 nm by default. For 21,480 atoms the
forces at 0.6 nm differ from those at 1.0 nm by 2.4e-5.

| Cutoff (nm) | Coulomb / dispersion mesh, 21,480 atoms | Coulomb / dispersion mesh, 171,840 atoms | Force error | RTX PRO 6000 Blackwell, 21,480 / 171,840 atoms (ms/step) | H100 PCIe, 21,480 / 171,840 atoms (ms/step) |
|---:|---:|---:|---:|---:|---:|
| 0.7 | 48³ / 30³, automatic | 96³ / 60³, automatic | 3.67e-4 | 0.568 / 2.504 | 0.867 / 4.512 |
| 0.65 | 56³ / 35³ | 112³ / 70³ | 3.66e-4 | 0.545 / 2.421 | 0.816 / 4.234 |
| 0.6 | 60³ / 40³ | 120³ / 80³ | 4.34e-4 | 0.535 / 2.243 | 0.803 / 3.889 |
| 0.6 | 56³ / 35³, automatic | 112³ / 70³, automatic | 6.47e-4 | 0.528 / 2.241 | 0.782 / 3.865 |

The PME of this build gains little from a shorter cutoff. With a tolerance of 1.5e-4 and 171,840 atoms it is fastest at 0.65 nm among the
tested cutoffs from 0.6 to 0.9 nm. There it takes 3.744 ms/step on the RTX PRO 6000 and 6.460 ms/step on the H100.
At 0.7 nm it takes 3.868 and 6.478 ms/step. ESP at 0.6 nm with 120³ and 80³ points is 1.7× faster than PME at 0.65 nm on both GPUs.
The force errors are similar, 4.34e-4 for ESP and 4.57e-4 for PME.

These settings select the third row for 171,840 atoms:

```python
from openmm import app

# force is the HippoNonbondedForce of the system
force.setEwaldErrorTolerance(1e-5)
force.setCutoffDistance(0.6)
force.setSwitchingDistance(0.5)
force.setESPParameters(5, 120, 120, 120)
force.setDispersionESPParameters(80, 80, 80)
context = app.create_hippo_esp_context(system, integrator)
```

Other water boxes need the same mesh spacing, about 0.101 nm for the Coulomb mesh and 0.152 nm for the dispersion mesh.

The switching distance was 0.1 nm shorter than the cutoff. The errors of ESP are the largest values over 5 configurations of the smaller
box, against double-precision PME with the same cutoff. The error of PME is the largest value over 3 configurations of the larger box.
The times are means of at least 3 runs. They come from other runs than the tables above and differ from them by less than 3%.

[Source data](hippo_measurements.json)

## Polarizable water on H100 and Blackwell

These timings are from November 2026. AMOEBA used `ESPKernel`. Its PME tolerance was 1e-4 instead of the
3e-5 and 1e-5 of the [C⁵ ESP benchmarks](#amoeba-with-c5-esp).
Each pair started from the same periodic box, positions and velocities. Both
GPUs used the same builds and working points. We timed complete 1 fs Verlet
steps, including all forces and integration. After 300 warm-up steps per
method, each pair ran ten interleaved blocks of 200 steps on the same device.
The table gives the median time per step.

| Water model | Atoms | H100 PCIe native / ESP (ms/step) | Blackwell native / ESP (ms/step) |
|---|---:|---:|---:|
| AMOEBA2018 | 21,480 | 5.225 / 3.746 | 3.088 / 2.385 |
| AMOEBA2018 | 171,840 | 33.036 / 18.364 | 17.982 / 10.992 |
| HIPPO P5 | 21,480 | 4.531 / 3.772 | 9.536 / 9.331 |
| HIPPO P5 | 171,840 | 26.391 / 15.652 | 67.234 / 57.319 |

**AMOEBA2018** used flexible water and mutual polarization. The reference was
double-precision PME at 1.2 nm, with Ewald tolerance 1e-7 and induced-dipole
tolerance 1e-8. On three snapshots, both timed methods met the 1e-4 relative
RMS multipole-force target. Official OpenMM 8.5.0 PME used 0.8 nm for 21,480
atoms and 0.9 nm for 171,840 atoms, with Ewald tolerance 1e-4. ESP used
0.6 nm and 1e-5 on both boxes. [Other accuracy targets](INTEGRATED.md#amoeba-at-matched-force-accuracy)

**HIPPO** used constrained water, the integrated build's native PME and its high-accuracy P5
ESP preset. Both evaluated the damping functions in double precision. Official OpenMM 8.5.0 uses single
precision for them. With a tolerance of 1e-5 its PME took 3.123 and 21.180 ms/step on the H100 and 1.526 and
17.019 ms/step on Blackwell, with a force error of 8.7e-4. [Comparison with official PME](HIPPO_P5_PRESETS.md#c3-at-official-pme-accuracy) Both methods used a 0.7 nm cutoff, a 0.6 nm switching distance and
Ewald tolerance 1e-5. Across five held-out configurations per size, the largest
relative RMS errors for both methods stayed below 1e-4 for whole-system forces
and 3e-5 for induced dipoles. The earlier H100 research timings include a
1,374,720-atom periodic replica. [HIPPO P5 presets and research timings](HIPPO_P5_PRESETS.md#complete-md-research-benchmarks)
