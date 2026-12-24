# Performance benchmarks

This page reports timings and errors of the CUDA solvers for Ewald summation with prolates (ESP) in this fork of OpenMM. Each benchmark compares ESP with particle mesh Ewald (PME) on the same GPU. The [user guide](INTEGRATED.md) describes how to select and configure the solvers.

The following table lists the benchmarks of this page. MD denotes molecular dynamics.

| Benchmark | System | Timed quantity | Date |
|---|---|---|---|
| [AMOEBA with C⁵ ESP and `ESPKernel`](#amoeba-with-c5-esp) | Solvated protein with 34,255 atoms and water with 171,840 atoms | Complete MD step | December 2026 |
| [HIPPO at equal accuracy](#hippo-at-equal-accuracy) | Water with 21,480 and 171,840 atoms | Complete MD step | December 2026 |
| [AMOEBA and HIPPO with earlier kernels](#polarizable-water-on-h100-and-blackwell) | Water with 21,480 and 171,840 atoms | Complete MD step | November 2026 |
| [Fixed charges with earlier kernels](#fixed-charge-water-on-blackwell) | TIP3P water with 72,495 atoms | Force evaluation with and without the energy | November 2026 |

The December measurements used the current kernels or kernels of the same speed. The November measurements used earlier versions of the kernels.

At a cutoff of 0.7 nm and matched accuracy, an MD step of AMOEBA was 3.4–8.4× faster with C⁵ ESP and 4.0–12.0× faster with `ESPKernel` than with the PME of OpenMM 8.5.0. An MD step of HIPPO was 1.9–2.7× faster with the default ESP preset, and the force error of ESP was smaller. With ESP at a cutoff of 0.55 nm it was 2.2–3.2× faster with C³ ESP and 2.2–3.0× faster with C⁵ ESP than with this PME at 0.7 nm. At 0.7 nm, C⁵ ESP for HIPPO has a force error below 10⁻⁴. A step with C⁵ ESP was 1.4–3.3× faster than with the PME of this fork at this accuracy. It was 1.6–2.2× faster than with the PME of OpenMM 8.5.0, whose force error is 13 times that of C⁵ ESP. For fixed charges on the RTX PRO 6000 Blackwell, an evaluation with ESP was 1.7–2.1× faster than with the PME or LJPME of this fork at matched force and energy errors.

## Definitions and methods

### Solvers

- **PME.** Particle mesh Ewald as implemented in OpenMM with B-splines of order five. Its splitting parameter is denoted by α. LJPME applies PME to the Coulomb interaction and to the r⁻⁶ dispersion of the Lennard-Jones (LJ) potential.
- **ESP.** Ewald summation with prolates. It uses prolate spheroidal wave functions to split each long-range interaction into a direct-space part and a reciprocal-space part. The reciprocal-space part is evaluated on a Fourier mesh.
- **C², C³ and C⁵.** The superscript is the number of continuous derivatives of the splitting function and the spreading window of ESP. The tables for fixed charges list C² and C³ ESP as profiles.
- **P5.** A spreading window that covers five mesh points along each axis. C⁵ ESP, the HIPPO presets and the fixed-charge benchmarks use windows of this width.
- **Preset.** A predefined set of ESP parameters for HIPPO. The function `create_hippo_esp_context` applies it.
- **OpenMM 8.5.0.** The official release from the wheels `OpenMM` and `OpenMM-CUDA-12` (git revision b55e608). The tables and the data files label it "official OpenMM 8.5.0". The release 8.6.1 has the same AMOEBA and HIPPO kernels.
- **This fork.** The code of this repository, which contains both PME and ESP. The tables and the data files label it "this build".
- **The paper.** The article on polarizable force fields in the [list of references](../../README.md#citation).

For AMOEBA and HIPPO, PME and ESP in this fork use the same direct-space kernels apart from the evaluation of the splitting functions. On the RTX PRO 6000 Blackwell, the default HIPPO preset and C⁵ ESP for HIPPO also have a separate [kernel for the field of the induced dipoles](HIPPO_P5_PRESETS.md#blackwell-polarization-fields-at-21480-atoms). ESP also has separate kernels for spreading, interpolation and fast Fourier transforms (FFTs).

### Hardware and precision

Each run used one GPU. The GPU models were the NVIDIA H100 PCIe, the NVIDIA RTX PRO 6000 Blackwell Server Edition and the NVIDIA L40S. The second model is abbreviated as RTX PRO 6000 Blackwell in the text and as Blackwell in headings. All timings used the CUDA platform in mixed precision. In this mode OpenMM computes the forces in single precision and integrates the equations of motion in double precision. The data files of the November measurements record version 615.71.10 of the NVIDIA driver.

### Timings

- **Time per step (ms).** The wall time of the timed MD steps divided by their number. A step includes all forces of the system and the integration.
- **Time per evaluation (ms or µs).** The wall time of one evaluation at fixed coordinates. An evaluation computes either the forces or the forces and the energy.
- **Speedup.** The time of PME or LJPME divided by the time of ESP on the same GPU.

All timed steps and evaluations were preceded by warm-up steps or evaluations. The reported times do not include the warm-up. In the December benchmarks, every run was a new process that started from the same state.

### Accuracy

- **Relative RMS error.** The ratio ‖x − x_ref‖ / ‖x_ref‖ of Euclidean norms. The vector x contains the forces or the induced dipoles of all atoms in the system. The forces are the multipole forces for AMOEBA and the nonbonded forces for HIPPO and fixed charges.
- **Energy error.** The absolute difference between the potential energy and its reference value, divided by the number of atoms.
- **Reference.** PME in double precision with a finer mesh than in the timed runs. The parameters are given in each section.
- **Ewald error tolerance.** The argument of `setEwaldErrorTolerance()`. By default OpenMM selects α and the mesh of PME from this tolerance and the cutoff. The ESP meshes were also selected automatically unless a section states otherwise.

At equal tolerance, PME and ESP have different errors. Comparisons at equal accuracy therefore use a different tolerance for each method.

The tables write powers of ten as in 1e-5, which denotes 10⁻⁵. A mesh of n³ points has n points along each axis. A dash marks an entry that was not measured or does not apply.

## AMOEBA with C5 ESP

These benchmarks use two of the AMOEBA systems in the paper. The first is a solvated protein (PDB entry 1EZG). The second is a water box. ESP used the C⁵ kernel `ESPC5Kernel` of `AmoebaMultipoleForce`. The timings at equal accuracy and the errors also include `ESPKernel`. The runs were performed from 22 to 24 December 2026.

### AMOEBA settings

| Setting | Solvated protein (1EZG) | Water |
|---|---|---|
| Atoms | 34,255 | 171,840 |
| Integrator | Multiple time step, 2 fs outer step with eight 0.25 fs inner steps | Verlet, 1 fs step |
| Convergence tolerance of the induced dipoles | 1e-5 D | 1e-6 D |
| Warm-up steps per run | 1,000 | 300 |
| Timed steps per run | 5,000 | 1,000 |

The time per step of the protein refers to the outer step. The PME runs of the water at 0.9 nm on the H100 PCIe had 2,000 timed steps after 500 warm-up steps. The van der Waals cutoff was 1.2 nm in all AMOEBA runs of this page. The PME parameters and the ESP meshes were selected automatically.

### AMOEBA timings at equal accuracy

The tolerance was 3 × 10⁻⁵ for PME and 10⁻⁵ for ESP because the forces of PME are more accurate at equal tolerance. The PME value is the largest tested tolerance that keeps the errors of the multipole forces and the induced dipoles below 5 × 10⁻⁵. C⁵ ESP satisfies the same limit. For `ESPKernel`, 10⁻⁵ is the largest tested tolerance that satisfies it. The [AMOEBA errors](#amoeba-errors) are listed below. The tolerances were determined on the RTX PRO 6000 Blackwell and the H100 PCIe. The L40S runs used the same values.

The electrostatic cutoff was 0.7 nm, the [default Ewald cutoff of Tinker](https://github.com/TinkerTools/tinker/blob/68e3a022c9859c3b924943a7cf9028cbabe363cd/source/cutoffs.f). The [AMOEBA benchmark of OpenMM](../../examples/benchmarks/benchmark.py) uses the same cutoff with a tolerance of 7.5 × 10⁻⁴.

The following table lists the time per step of the individual runs. The last two columns are the speedups of the two ESP kernels over the PME version in the same row.

| System | GPU | Method | Tolerance | Times of the runs (ms/step) | Mean (ms/step) | Speedup of C⁵ ESP | Speedup of `ESPKernel` |
|---|---|---|---:|---:|---:|---:|---:|
| Solvated protein (1EZG) | RTX PRO 6000 Blackwell | PME, official OpenMM 8.5.0 | 3e-5 | 7.075 / 6.988 / 7.083 / 7.021 / 6.953 | 7.024 | 3.5× | 4.0× |
| Solvated protein (1EZG) | RTX PRO 6000 Blackwell | PME, this build | 3e-5 | 5.439 / 5.462 / 5.471 / 5.433 / 5.338 | 5.429 | 2.7× | 3.1× |
| Solvated protein (1EZG) | RTX PRO 6000 Blackwell | C⁵ ESP | 1e-5 | 2.037 / 1.964 / 1.957 / 1.971 / 1.979 | 1.982 | | |
| Solvated protein (1EZG) | RTX PRO 6000 Blackwell | `ESPKernel` | 1e-5 | 1.812 / 1.726 / 1.738 / 1.738 / 1.738 | 1.750 | | |
| Solvated protein (1EZG) | H100 PCIe | PME, official OpenMM 8.5.0 | 3e-5 | 13.752 / 13.789 / 13.822 / 13.648 / 13.996 | 13.801 | 3.6× | 4.2× |
| Solvated protein (1EZG) | H100 PCIe | PME, this build | 3e-5 | 10.698 / 10.632 / 10.765 / 10.759 / 10.891 | 10.749 | 2.8× | 3.3× |
| Solvated protein (1EZG) | H100 PCIe | C⁵ ESP | 1e-5 | 3.828 / 3.814 / 3.755 / 3.829 / 3.782 | 3.802 | | |
| Solvated protein (1EZG) | H100 PCIe | `ESPKernel` | 1e-5 | 3.209 / 3.324 / 3.258 / 3.272 / 3.235 | 3.260 | | |
| Solvated protein (1EZG) | L40S | PME, official OpenMM 8.5.0 | 3e-5 | 9.767 / 9.909 / 9.889 / 9.907 / 10.050 | 9.904 | 3.9× | 4.7× |
| Solvated protein (1EZG) | L40S | PME, this build | 3e-5 | 8.036 / 8.047 / 8.046 / 8.108 / 8.130 | 8.073 | 3.2× | 3.8× |
| Solvated protein (1EZG) | L40S | C⁵ ESP | 1e-5 | 2.523 / 2.563 / 2.530 / 2.523 / 2.486 | 2.525 | | |
| Solvated protein (1EZG) | L40S | `ESPKernel` | 1e-5 | 2.066 / 2.089 / 2.114 / 2.111 / 2.108 | 2.098 | | |
| Water | RTX PRO 6000 Blackwell | PME, official OpenMM 8.5.0 | 3e-5 | 52.106 / 52.136 / 52.146 / 52.114 / 52.103 | 52.121 | 5.4× | 7.9× |
| Water | RTX PRO 6000 Blackwell | PME, this build | 3e-5 | 44.842 / 44.852 / 44.827 / 44.848 / 44.839 | 44.842 | 4.6× | 6.8× |
| Water | RTX PRO 6000 Blackwell | C⁵ ESP | 1e-5 | 10.008 / 9.588 / 9.586 / 9.671 / 9.582 | 9.687 | | |
| Water | RTX PRO 6000 Blackwell | `ESPKernel` | 1e-5 | 6.701 / 6.570 / 6.579 / 6.578 / 6.578 | 6.601 | | |
| Water | H100 PCIe | PME, official OpenMM 8.5.0 | 3e-5 | 57.953 / 57.904 / 57.961 / 57.997 / 57.801 | 57.923 | 3.4× | 4.6× |
| Water | H100 PCIe | PME, this build | 3e-5 | 47.365 / 47.270 / 47.372 / 47.279 / 47.377 | 47.333 | 2.7× | 3.8× |
| Water | H100 PCIe | C⁵ ESP | 1e-5 | 17.313 / 17.234 / 17.223 / 17.360 / 17.225 | 17.271 | | |
| Water | H100 PCIe | `ESPKernel` | 1e-5 | 12.594 / 12.507 / 12.465 / 12.465 / 12.596 | 12.525 | | |
| Water | L40S | PME, official OpenMM 8.5.0 | 3e-5 | 109.320 / 109.362 / 109.398 / 109.362 / 109.365 | 109.361 | 8.4× | 12.0× |
| Water | L40S | PME, this build | 3e-5 | 101.910 / 101.926 / 101.941 / 101.945 / 101.940 | 101.932 | 7.8× | 11.2× |
| Water | L40S | C⁵ ESP | 1e-5 | 12.910 / 12.972 / 13.030 / 13.029 / 13.055 | 12.999 | | |
| Water | L40S | `ESPKernel` | 1e-5 | 8.948 / 9.035 / 9.123 / 9.147 / 9.128 | 9.076 | | |

The speedup of C⁵ ESP is larger for simulations that require more accurate forces. A larger tolerance reduces the mesh and the time per step of PME. At a given cutoff, C⁵ ESP uses the same coefficients and the same mesh at every tolerance. `ESPKernel` selects its window and its mesh from the tolerance. At 10⁻⁵ its window has order seven and its mesh has 48³ points for the protein and 80³ points for the water. The PME of this fork was also timed for the water in single runs with tolerances of 5 × 10⁻⁵ and 10⁻⁴. The time per step was 26.4 and 16.8 ms on the RTX PRO 6000 Blackwell and 37.4 and 28.7 ms on the H100 PCIe. The errors of the multipole forces were 6.35 × 10⁻⁵ and 1.17 × 10⁻⁴.

### AMOEBA timings at equal tolerance

The following table compares PME and C⁵ ESP in this fork. Both methods used an Ewald error tolerance of 10⁻⁵. The ESP runs at 0.7 nm are the same as in the preceding table.

| System | Cutoff | GPU | Method | Times of the runs (ms/step) | Mean (ms/step) |
|---|---:|---|---|---:|---:|
| Solvated protein (1EZG) | 0.7 nm | L40S | PME | 25.731 / 25.349 / 25.690 / 25.511 / 25.665 | 25.589 |
| Solvated protein (1EZG) | 0.7 nm | L40S | C⁵ ESP | 2.523 / 2.563 / 2.530 / 2.523 / 2.486 | 2.525 |
| Solvated protein (1EZG) | 0.7 nm | RTX PRO 6000 Blackwell | PME | 10.002 / 10.164 / 10.063 / 10.120 / 10.061 | 10.082 |
| Solvated protein (1EZG) | 0.7 nm | RTX PRO 6000 Blackwell | C⁵ ESP | 2.037 / 1.964 / 1.957 / 1.971 / 1.979 | 1.982 |
| Solvated protein (1EZG) | 0.7 nm | H100 PCIe | PME | 17.566 / 17.810 / 17.795 / 17.886 / 17.679 | 17.747 |
| Solvated protein (1EZG) | 0.7 nm | H100 PCIe | C⁵ ESP | 3.828 / 3.814 / 3.755 / 3.829 / 3.782 | 3.802 |
| Water | 0.7 nm | RTX PRO 6000 Blackwell | PME | 86.494 / 86.511 / 86.503 / 86.504 / 86.519 | 86.506 |
| Water | 0.7 nm | RTX PRO 6000 Blackwell | C⁵ ESP | 10.008 / 9.588 / 9.586 / 9.671 / 9.582 | 9.687 |
| Water | 0.7 nm | H100 PCIe | PME | 82.889 / 82.567 / 82.557 / 82.763 / 82.685 | 82.692 |
| Water | 0.7 nm | H100 PCIe | C⁵ ESP | 17.313 / 17.234 / 17.223 / 17.360 / 17.225 | 17.271 |
| Water | 0.9 nm | L40S | PME | 179.227 / 179.316 / 179.288 / 179.272 / 179.279 | 179.276 |
| Water | 0.9 nm | L40S | C⁵ ESP | 12.787 / 12.903 / 12.951 / 12.988 / 13.000 | 12.926 |
| Water | 0.9 nm | RTX PRO 6000 Blackwell | PME | 79.616 / 79.630 / 79.630 / 79.637 / 79.630 | 79.629 |
| Water | 0.9 nm | RTX PRO 6000 Blackwell | C⁵ ESP | 8.955 / 9.018 / 9.049 / 9.056 / 9.059 | 9.027 |
| Water | 0.9 nm | H100 PCIe | PME | 78.308 / 78.371 / 78.311 / 78.391 / 78.381 | 78.352 |
| Water | 0.9 nm | H100 PCIe | C⁵ ESP | 17.421 / 17.479 / 17.482 / 17.438 / 17.535 | 17.471 |

The paper reports speedups of 4.76× for the protein at 0.7 nm and 4.55× for the water at 0.9 nm on an H100 PCIe. These values were measured with a [development version of this fork](../../esp-pol-c5/patches/timed-build/README.md) that has the same speed on this GPU.

The next table compares the PME of OpenMM 8.5.0 with the PME of this fork at a cutoff of 0.7 nm and a tolerance of 10⁻⁵. The values for OpenMM 8.5.0 are means of two runs with the run length given in the [AMOEBA settings](#amoeba-settings). The values for this fork are the means of the preceding table.

| System and version of PME | RTX PRO 6000 Blackwell (ms/step) | H100 PCIe (ms/step) |
|---|---:|---:|
| Solvated protein (1EZG), official OpenMM 8.5.0 | 11.96 | 20.97 |
| Solvated protein (1EZG), this build | 10.08 | 17.75 |
| Water, official OpenMM 8.5.0 | 93.70 | 93.20 |
| Water, this build | 86.51 | 82.69 |

### AMOEBA timings at different cutoffs

The following table gives the time per step (ms) at electrostatic cutoffs from 0.6 to 1.6 nm. PME and ESP used a tolerance of 10⁻⁵. The van der Waals cutoff was 1.2 nm at every electrostatic cutoff. The shortest time of each row is printed in bold. Entries that are not listed in the two preceding sections are means of one to three shorter runs. These runs had 1,000 timed steps after 500 warm-up steps for the protein and 500 after 200 for the water.

| System | GPU | Method | 0.6 nm | 0.7 nm | 0.8 nm | 0.9 nm | 1.0 nm | 1.1 nm | 1.2 nm | 1.3 nm | 1.4 nm | 1.5 nm | 1.6 nm |
|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Solvated protein (1EZG) | L40S | PME | — | 25.59 | 10.98 | 8.70 | 7.12 | **6.36** | 7.28 | 6.91 | 7.49 | — | — |
| Solvated protein (1EZG) | L40S | C⁵ ESP | 2.95 | 2.53 | **2.44** | 2.61 | 2.88 | — | — | — | — | — | — |
| Solvated protein (1EZG) | RTX PRO 6000 Blackwell | PME | — | 10.08 | 5.96 | 5.73 | 4.78 | **4.58** | 5.15 | 5.04 | 5.34 | — | — |
| Solvated protein (1EZG) | RTX PRO 6000 Blackwell | C⁵ ESP | 2.29 | **1.98** | 1.99 | 2.09 | 2.37 | — | — | — | — | — | — |
| Solvated protein (1EZG) | H100 PCIe | PME | — | 17.75 | 12.75 | 11.51 | 9.22 | **7.99** | 9.42 | 8.98 | 9.90 | — | — |
| Solvated protein (1EZG) | H100 PCIe | C⁵ ESP | 4.27 | 3.80 | **3.74** | 4.01 | 4.62 | — | — | — | — | — | — |
| Water | L40S | PME | — | — | — | 179.28 | 96.17 | 64.72 | 48.52 | 43.24 | **40.22** | 42.31 | 45.87 |
| Water | L40S | C⁵ ESP | — | 13.00 | **12.25** | 12.93 | 14.51 | 16.66 | 19.52 | — | — | — | — |
| Water | RTX PRO 6000 Blackwell | PME | — | 86.51 | — | 79.63 | 41.31 | 27.85 | **26.82** | 26.97 | 28.17 | 30.38 | — |
| Water | RTX PRO 6000 Blackwell | C⁵ ESP | — | 9.69 | **8.42** | 9.03 | 10.50 | 12.38 | 14.48 | — | — | — | — |
| Water | H100 PCIe | PME | — | 82.69 | — | 78.35 | 50.01 | **45.69** | 46.71 | 48.69 | 51.10 | 55.50 | — |
| Water | H100 PCIe | C⁵ ESP | — | 17.27 | **16.18** | 17.47 | 20.13 | 23.66 | — | — | — | — | — |

A longer cutoff reduces the time per step of PME because the mesh becomes smaller. The PME mesh of the protein decreases from 224³ at 0.7 nm to 144³ at 1.1 nm. That of the water decreases from 378³ at 0.7 nm to 189³ at 1.4 nm. At 0.7 nm the meshes of C⁵ ESP are 96³ for the protein and 160³ for the water.

At a tolerance of 10⁻⁵ and with the fastest cutoff of each method, C⁵ ESP was also faster than PME. For the protein the speedup was 2.6× on the L40S, 2.3× on the RTX PRO 6000 Blackwell and 2.1× on the H100 PCIe. For the water it was 3.3×, 3.2× and 2.8× on the same GPUs.

### AMOEBA errors

The following table gives the relative RMS errors of the multipole forces and the induced dipoles for the starting configuration. It includes the settings of the timings at equal accuracy and at equal tolerance. For `ESPKernel` it also includes larger tolerances. It also includes the fastest cutoffs of PME and C⁵ ESP with one exception. The fastest PME cutoff for the water on the H100 PCIe is 1.1 nm and is not listed. The table contains the neighboring cutoffs of 0.9 and 1.2 nm.

The reference is PME in double precision with a cutoff of 1.2 nm and the splitting parameter for a tolerance of 10⁻⁷. Its meshes have 400³ points for the protein and 672³ points for the water. The induced dipoles of the reference were converged to 10⁻⁷ D.

| System | Method | Tolerance | Cutoff | Mesh | Multipole forces | Induced dipoles |
|---|---|---:|---:|---:|---:|---:|
| Solvated protein (1EZG) | PME | 1e-5 | 0.7 nm | 224³ | 1.76e-5 | 2.38e-5 |
| Solvated protein (1EZG) | PME | 3e-5 | 0.7 nm | 175³ | 3.85e-5 | 4.97e-5 |
| Solvated protein (1EZG) | PME | 1e-5 | 1.1 nm | 144³ | 8.85e-6 | 1.88e-5 |
| Solvated protein (1EZG) | C⁵ ESP | 1e-5 | 0.7 nm | 96³ | 3.82e-5 | 4.20e-5 |
| Solvated protein (1EZG) | C⁵ ESP | 1e-5 | 0.8 nm | 80³ | 2.70e-5 | 3.43e-5 |
| Solvated protein (1EZG) | `ESPKernel` | 1e-5 | 0.7 nm | 48³ | 2.51e-5 | 2.67e-5 |
| Solvated protein (1EZG) | `ESPKernel` | 2e-5 | 0.7 nm | 45³ | 6.72e-5 | 7.40e-5 |
| Solvated protein (1EZG) | `ESPKernel` | 3e-5 | 0.7 nm | 45³ | 6.62e-5 | 6.56e-5 |
| Solvated protein (1EZG) | `ESPKernel` | 5e-5 | 0.7 nm | 42³ | 8.62e-5 | 8.69e-5 |
| Water | PME | 1e-5 | 0.7 nm | 378³ | 1.83e-5 | 1.86e-5 |
| Water | PME | 3e-5 | 0.7 nm | 288³ | 4.12e-5 | 4.91e-5 |
| Water | PME | 1e-5 | 0.9 nm | 294³ | 1.19e-5 | 1.39e-5 |
| Water | PME | 1e-5 | 1.2 nm | 224³ | 9.33e-6 | 1.07e-5 |
| Water | PME | 1e-5 | 1.4 nm | 189³ | 8.95e-6 | 9.70e-6 |
| Water | C⁵ ESP | 1e-5 | 0.7 nm | 160³ | 4.28e-5 | 4.15e-5 |
| Water | C⁵ ESP | 1e-5 | 0.9 nm | 120³ | 2.16e-5 | 2.38e-5 |
| Water | C⁵ ESP | 1e-5 | 0.8 nm | 135³ | 2.90e-5 | 3.13e-5 |
| Water | `ESPKernel` | 1e-5 | 0.7 nm | 80³ | 2.62e-5 | 2.29e-5 |
| Water | `ESPKernel` | 2e-5 | 0.7 nm | 75³ | 8.15e-5 | 8.71e-5 |
| Water | `ESPKernel` | 3e-5 | 0.7 nm | 75³ | 7.03e-5 | 6.71e-5 |
| Water | `ESPKernel` | 5e-5 | 0.7 nm | 70³ | 9.12e-5 | 8.81e-5 |

At 0.7 nm the errors of PME in OpenMM 8.5.0 and in this fork agree to all digits of the table. The errors of the settings at equal accuracy were also measured on the L40S. They agree with the table. The errors of `ESPKernel` were measured on all three GPUs and agree to all digits of the table. At tolerances from 2 × 10⁻⁵ to 5 × 10⁻⁵ its window has order six instead of seven, and the errors exceed 5 × 10⁻⁵. The errors at 2 × 10⁻⁵ are larger than those at 3 × 10⁻⁵, although the window order and the mesh are the same. A tolerance of 10⁻⁵ is therefore recommended for this accuracy.

The next table compares C⁵ ESP in this fork with the build that was used for the paper. It gives the relative RMS difference between the two builds for the starting configuration.

| Quantity | Solvated protein (1EZG) | Water |
|---|---:|---:|
| Multipole forces | 1.3e-6 | 2.0e-6 |
| Induced dipoles | 8.1e-7 | 1.0e-6 |

The [source data](amoeba_c5_measurements.json) contain all runs and errors of this section.

### Reproduction of the AMOEBA water timings

The following command times PME and C⁵ ESP for a water box with 171,840 atoms. The script generates the box. The method `esp` instead of `esp-c5` selects `ESPKernel`. The option `--vdw-cutoff 1.2` selects the van der Waals cutoff of the benchmarks instead of the default of 0.9 nm. The protein system is part of the [companion data](../../esp-pol-c5/README.md) of the paper.

```sh
python tools/esp/espbench.py timing --model amoeba --tiles 4 --what full --cutoffs 0.9 --tols 1e-5 \
  --epsilon 1e-6 --vdw-cutoff 1.2 --method pme --method esp-c5
```

## HIPPO at equal accuracy

These benchmarks use the two smaller water boxes of the HIPPO benchmarks in the paper. The runs were performed on 23 and 24 December 2026.

### HIPPO settings

- **ESP.** The runs used the default preset and the high-accuracy preset of [`create_hippo_esp_context`](INTEGRATED.md#hippo-esp-presets) with a tolerance of 10⁻⁵. Both use C³ ESP with P5 windows and automatic meshes. The option `accuracy="high"` selects the high-accuracy preset. [C⁵ ESP](INTEGRATED.md#hippo-with-c5-esp) was selected with the kernel `ESPC5Kernel` of `HippoNonbondedForce`. It also used a tolerance of 10⁻⁵ and automatic meshes.
- **PME.** The baselines are the PME of OpenMM 8.5.0 and the PME of this fork. OpenMM selected their parameters from the tolerance.
- **Damping functions.** The CUDA property [`HippoDamping`](HIPPO_P5_PRESETS.md#optional-cuda-damping-policy) selects how this fork evaluates the damping functions. The PME of this fork, the default ESP preset and C⁵ ESP used `Standard`. The high-accuracy preset used `Auto` instead of its default `Accurate`.
- **Cutoffs.** The direct-space cutoff was 0.7 nm and the switching distance was 0.6 nm.
- **Integration.** The water molecules were rigid. The integrator was Verlet with a step of 1 fs.
- **Runs.** The runs had 5,000 timed steps after 1,000 warm-up steps for 21,480 atoms and 2,000 after 500 for 171,840 atoms. The reported times are means of five runs unless stated otherwise.

The tolerance of PME was selected from the measured force errors. For the comparisons of the presets with the PME of this fork, the tested tolerances with a force error not larger than that of ESP were compared. The time per step at the selected tolerance is within 1% of the shortest time among them. For OpenMM 8.5.0, the selected tolerance is the largest tested one with a force error below 10⁻³. The tolerances were determined on the RTX PRO 6000 Blackwell and the H100 PCIe. The comparison with C⁵ ESP uses the PME tolerance that was selected for the high-accuracy preset, 2.8 × 10⁻⁵. At this tolerance the force and induced-dipole errors of PME are larger than those of C⁵ ESP. The L40S runs used the same tolerances. They did not include the high-accuracy preset.

### HIPPO timings and force errors

Each row of the following table compares one PME setting with one ESP preset or with C⁵ ESP. Each force error refers to the method in the preceding column. It is the largest relative RMS force error over five configurations of the smaller box or three of the larger one. The last three columns give the time per step of PME and ESP with the speedup in parentheses.

| Atoms | PME, tolerance | Its force error | ESP | Its force error | RTX PRO 6000 Blackwell, PME → ESP (ms/step) | H100 PCIe, PME → ESP (ms/step) | L40S, PME → ESP (ms/step) |
|---:|---|---:|---|---:|---:|---:|---:|
| 21,480 | official OpenMM 8.5.0, 2e-4 | 9.83e-4 | default preset | 3.67e-4 | 1.089 → 0.568 (1.9×) | 2.385 → 0.876 (2.7×) | 1.411 → 0.586 (2.4×) |
| 21,480 | official OpenMM 8.5.0, 2e-4 | 9.83e-4 | `ESPC5Kernel` | 7.38e-5 | 1.089 → 0.639 (1.7×) | 2.385 → 1.101 (2.2×) | 1.411 → 0.739 (1.9×) |
| 21,480 | this build, 1.3e-4 | 3.21e-4 | default preset | 3.67e-4 | 0.693 → 0.568 (1.2×) | 1.144 → 0.876 (1.3×) | 0.855 → 0.586 (1.5×) |
| 21,480 | this build, 2.8e-5 | 9.55e-5 | `accuracy="high"` | 9.65e-5 | 0.901 → 0.815 (1.1×) | 1.544 → 1.129 (1.4×) | — |
| 21,480 | this build, 2.8e-5 | 9.55e-5 | `ESPC5Kernel` | 7.38e-5 | 0.901 → 0.639 (1.4×) | 1.544 → 1.101 (1.4×) | 1.123 → 0.739 (1.5×) |
| 171,840 | official OpenMM 8.5.0, 2e-4 | 9.74e-4 | default preset | 3.67e-4 | 5.397 → 2.490 (2.2×) | 10.563 → 4.538 (2.3×) | 7.095 → 3.251 (2.2×) |
| 171,840 | official OpenMM 8.5.0, 2e-4 | 9.74e-4 | `ESPC5Kernel` | 7.48e-5 | 5.397 → 3.407 (1.6×) | 10.563 → 6.206 (1.7×) | 7.095 → 4.411 (1.6×) |
| 171,840 | this build, 1.5e-4 | 3.57e-4 | default preset | 3.67e-4 | 3.779 → 2.490 (1.5×) | 6.417 → 4.538 (1.4×) | 5.235 → 3.251 (1.6×) |
| 171,840 | this build, 2.8e-5 | 9.54e-5 | `accuracy="high"` | 9.74e-5 | 6.470 → 5.146 (1.3×) | 10.911 → 6.396 (1.7×) | — |
| 171,840 | this build, 2.8e-5 | 9.54e-5 | `ESPC5Kernel` | 7.48e-5 | 6.470 → 3.407 (1.9×) | 10.911 → 6.206 (1.8×) | 14.651 → 4.411 (3.3×) |

On the RTX PRO 6000 Blackwell, the damping setting `Auto` of the high-accuracy preset is slower than the setting `Standard` of PME. This reduces the speedup of the high-accuracy preset on this GPU.

The paper reports speedups of 1.74× for 21,480 atoms and 2.66× for 171,840 atoms over PME with a tolerance of 10⁻⁵ on an H100 PCIe. These values were measured with a [development version of this fork](../../esp-pol-c5/patches/timed-build/README.md). Those runs used the functions and meshes that `ESPC5Kernel` selects. Both methods evaluated the two-center damping functions in double precision.

### Force error of OpenMM 8.5.0 for HIPPO

In mixed precision, OpenMM 8.5.0 evaluates the HIPPO damping functions in single precision. The resulting rounding errors keep its relative RMS force error above 8.5 × 10⁻⁴ at every tested tolerance. A tolerance below 2 × 10⁻⁴ therefore increases the time per step with only a small reduction of the force error. The [damping functions of this fork](HIPPO_P5_PRESETS.md#optional-cuda-damping-policy) avoid these rounding errors.

The following table shows this dependence. The times at tolerances of 5 × 10⁻⁵, 10⁻⁴ and 5 × 10⁻⁴ are from single runs. For 171,840 atoms these single runs had 1,000 timed steps after 300 warm-up steps.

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

### HIPPO individual runs

The following table lists the time per step of the individual runs.

| Atoms | GPU | Method | Tolerance | Times of the runs (ms/step) | Mean (ms/step) |
|---:|---|---|---:|---:|---:|
| 21,480 | RTX PRO 6000 Blackwell | PME, official OpenMM 8.5.0 | 2e-4 | 1.131 / 1.090 / 1.075 / 1.072 / 1.079 | 1.089 |
| 21,480 | RTX PRO 6000 Blackwell | PME, this build, `Standard` damping | 1.3e-4 | 0.716 / 0.699 / 0.681 / 0.684 / 0.687 | 0.693 |
| 21,480 | RTX PRO 6000 Blackwell | PME, this build, `Standard` damping | 2.8e-5 | 0.914 / 0.899 / 0.901 / 0.890 / 0.900 | 0.901 |
| 21,480 | RTX PRO 6000 Blackwell | ESP, default preset | 1e-5 | 0.577 / 0.569 / 0.572 / 0.560 / 0.564 | 0.568 |
| 21,480 | RTX PRO 6000 Blackwell | ESP, `accuracy="high"`, `Auto` damping | 1e-5 | 0.830 / 0.813 / 0.816 / 0.812 / 0.805 | 0.815 |
| 21,480 | RTX PRO 6000 Blackwell | ESP, `ESPC5Kernel` | 1e-5 | 0.649 / 0.640 / 0.634 / 0.640 / 0.633 | 0.639 |
| 21,480 | H100 PCIe | PME, official OpenMM 8.5.0 | 2e-4 | 2.368 / 2.422 / 2.365 / 2.430 / 2.341 | 2.385 |
| 21,480 | H100 PCIe | PME, this build, `Standard` damping | 1.3e-4 | 1.130 / 1.149 / 1.128 / 1.150 / 1.161 | 1.144 |
| 21,480 | H100 PCIe | PME, this build, `Standard` damping | 2.8e-5 | 1.544 / 1.565 / 1.544 / 1.544 / 1.523 | 1.544 |
| 21,480 | H100 PCIe | ESP, default preset | 1e-5 | 0.880 / 0.867 / 0.883 / 0.868 / 0.880 | 0.876 |
| 21,480 | H100 PCIe | ESP, `accuracy="high"`, `Auto` damping | 1e-5 | 1.124 / 1.133 / 1.123 / 1.140 / 1.125 | 1.129 |
| 21,480 | H100 PCIe | ESP, `ESPC5Kernel` | 1e-5 | 1.112 / 1.087 / 1.088 / 1.108 / 1.110 | 1.101 |
| 21,480 | L40S | PME, official OpenMM 8.5.0 | 2e-4 | 1.411 / 1.411 / 1.409 / 1.412 / 1.413 | 1.411 |
| 21,480 | L40S | PME, this build, `Standard` damping | 1.3e-4 | 0.854 / 0.854 / 0.853 / 0.855 / 0.857 | 0.855 |
| 21,480 | L40S | PME, this build, `Standard` damping | 2.8e-5 | 1.121 / 1.124 / 1.125 / 1.123 / 1.123 | 1.123 |
| 21,480 | L40S | ESP, default preset | 1e-5 | 0.584 / 0.585 / 0.587 / 0.587 / 0.587 | 0.586 |
| 21,480 | L40S | ESP, `ESPC5Kernel` | 1e-5 | 0.739 / 0.738 / 0.739 / 0.741 / 0.739 | 0.739 |
| 171,840 | RTX PRO 6000 Blackwell | PME, official OpenMM 8.5.0 | 2e-4 | 5.387 / 5.402 / 5.404 / 5.398 / 5.394 | 5.397 |
| 171,840 | RTX PRO 6000 Blackwell | PME, this build, `Standard` damping | 1.5e-4 | 3.777 / 3.779 / 3.777 / 3.781 / 3.779 | 3.779 |
| 171,840 | RTX PRO 6000 Blackwell | PME, this build, `Standard` damping | 2.8e-5 | 6.455 / 6.461 / 6.511 / 6.463 / 6.458 | 6.470 |
| 171,840 | RTX PRO 6000 Blackwell | ESP, default preset | 1e-5 | 2.476 / 2.536 / 2.483 / 2.478 / 2.475 | 2.490 |
| 171,840 | RTX PRO 6000 Blackwell | ESP, `accuracy="high"`, `Auto` damping | 1e-5 | 5.122 / 5.143 / 5.211 / 5.131 / 5.122 | 5.146 |
| 171,840 | RTX PRO 6000 Blackwell | ESP, `ESPC5Kernel` | 1e-5 | 3.401 / 3.409 / 3.406 / 3.409 / 3.408 | 3.407 |
| 171,840 | H100 PCIe | PME, official OpenMM 8.5.0 | 2e-4 | 10.541 / 10.463 / 10.556 / 10.700 / 10.553 | 10.563 |
| 171,840 | H100 PCIe | PME, this build, `Standard` damping | 1.5e-4 | 6.395 / 6.422 / 6.422 / 6.422 / 6.422 | 6.417 |
| 171,840 | H100 PCIe | PME, this build, `Standard` damping | 2.8e-5 | 10.937 / 10.909 / 10.893 / 10.932 / 10.886 | 10.911 |
| 171,840 | H100 PCIe | ESP, default preset | 1e-5 | 4.519 / 4.527 / 4.527 / 4.559 / 4.558 | 4.538 |
| 171,840 | H100 PCIe | ESP, `accuracy="high"`, `Auto` damping | 1e-5 | 6.360 / 6.402 / 6.402 / 6.409 / 6.409 | 6.396 |
| 171,840 | H100 PCIe | ESP, `ESPC5Kernel` | 1e-5 | 6.221 / 6.198 / 6.199 / 6.217 / 6.197 | 6.206 |
| 171,840 | L40S | PME, official OpenMM 8.5.0 | 2e-4 | 7.092 / 7.112 / 7.106 / 7.086 / 7.077 | 7.095 |
| 171,840 | L40S | PME, this build, `Standard` damping | 1.5e-4 | 5.238 / 5.239 / 5.230 / 5.233 / 5.233 | 5.235 |
| 171,840 | L40S | PME, this build, `Standard` damping | 2.8e-5 | 14.641 / 14.649 / 14.653 / 14.653 / 14.660 | 14.651 |
| 171,840 | L40S | ESP, default preset | 1e-5 | 3.251 / 3.258 / 3.248 / 3.249 / 3.248 | 3.251 |
| 171,840 | L40S | ESP, `ESPC5Kernel` | 1e-5 | 4.379 / 4.415 / 4.417 / 4.422 / 4.424 | 4.411 |

### HIPPO errors

The following table gives the largest errors over five configurations of the smaller box and three of the larger one. The errors of the forces and the induced dipoles are relative RMS errors.

The reference is PME in double precision with a cutoff of 0.7 nm and α = 5.2 nm⁻¹. Its Coulomb meshes have 600³ points for the smaller box and 1000³ points for the larger one. A second reference used α = 5.4 nm⁻¹ with meshes of 540³ and 900³ points. The forces of the two references differ by 1.3 × 10⁻⁵ for the smaller box and 1.9 × 10⁻⁵ for the larger one.

| Atoms | Method | Tolerance | Coulomb / dispersion mesh | Forces | Induced dipoles | Energy (kJ/mol per atom) |
|---:|---|---:|---:|---:|---:|---:|
| 21,480 | PME, official OpenMM 8.5.0 | 2e-4 | 90³ / 45³ | 9.83e-4 | 3.16e-4 | 3.56e-4 |
| 21,480 | PME, this build, `Standard` damping | 1.3e-4 | 100³ / 50³ | 3.21e-4 | 1.39e-4 | 1.98e-4 |
| 21,480 | PME, this build, `Standard` damping | 2.8e-5 | 150³ / 75³ | 9.55e-5 | 3.45e-5 | 9.37e-5 |
| 21,480 | ESP, default preset | 1e-5 | 48³ / 30³ | 3.67e-4 | 1.37e-4 | 2.00e-5 |
| 21,480 | ESP, `accuracy="high"`, `Auto` damping | 1e-5 | 90³ / 42³ | 9.65e-5 | 2.81e-5 | 1.57e-5 |
| 21,480 | ESP, `ESPC5Kernel` | 1e-5 | 90³ / 42³ | 7.38e-5 | 1.37e-5 | 2.30e-4 |
| 171,840 | PME, official OpenMM 8.5.0 | 2e-4 | 180³ / 90³ | 9.74e-4 | 3.21e-4 | 1.76e-4 |
| 171,840 | PME, this build, `Standard` damping | 1.5e-4 | 196³ / 98³ | 3.57e-4 | 1.56e-4 | 1.69e-4 |
| 171,840 | PME, this build, `Standard` damping | 2.8e-5 | 300³ / 150³ | 9.54e-5 | 3.43e-5 | 1.06e-4 |
| 171,840 | ESP, default preset | 1e-5 | 96³ / 60³ | 3.67e-4 | 1.37e-4 | 2.16e-5 |
| 171,840 | ESP, `accuracy="high"`, `Auto` damping | 1e-5 | 180³ / 84³ | 9.74e-5 | 2.81e-5 | 2.92e-5 |
| 171,840 | ESP, `ESPC5Kernel` | 1e-5 | 180³ / 84³ | 7.48e-5 | 1.43e-5 | 2.20e-4 |

The errors of the settings timed on the L40S were also measured on this GPU. They agree with the table.

The energy error of C⁵ ESP in mixed precision results from rounding in the direct-space part. In double precision it is 2.9 × 10⁻⁵ kJ/mol per atom for 21,480 atoms. The force error in double precision is 7.2 × 10⁻⁵. It is therefore nearly the same in both precision modes.

### Shorter cutoffs

The cutoff of 0.7 nm in the preceding tables is the default Ewald cutoff of Tinker for electrostatics and dispersion. A shorter cutoff reduces the direct-space work but requires finer meshes. For 171,840 atoms on the H100 PCIe, the direct-space part accounts for about two thirds of the GPU kernel time of an ESP step. A shorter cutoff therefore reduces the time per step as long as the reciprocal-space time remains small.

In HIPPO the cutoff truncates only repulsion and charge transfer. Tinker truncates both interactions at 0.6 nm [by default](https://github.com/TinkerTools/tinker/blob/68e3a022c9859c3b924943a7cf9028cbabe363cd/source/cutoffs.f). For 21,480 atoms, the relative RMS difference between the forces at 0.6 nm and at 1.0 nm is 2.4 × 10⁻⁵.

The following table compares cutoffs from 0.6 to 0.7 nm for the default ESP preset with a tolerance of 10⁻⁵. The switching distance was 0.1 nm shorter than the cutoff. The force error is the largest value over five configurations of the smaller box. Its reference is PME in double precision with the same cutoff. The times are means of at least three runs. These runs are separate from those of the preceding tables, and their times differ by less than 3%.

| Cutoff (nm) | Coulomb / dispersion mesh, 21,480 atoms | Coulomb / dispersion mesh, 171,840 atoms | Force error, 21,480 atoms | RTX PRO 6000 Blackwell, 21,480 / 171,840 atoms (ms/step) | H100 PCIe, 21,480 / 171,840 atoms (ms/step) |
|---:|---:|---:|---:|---:|---:|
| 0.7 | 48³ / 30³, automatic | 96³ / 60³, automatic | 3.67e-4 | 0.568 / 2.504 | 0.867 / 4.512 |
| 0.65 | 56³ / 35³ | 112³ / 70³ | 3.66e-4 | 0.545 / 2.421 | 0.816 / 4.234 |
| 0.6 | 60³ / 40³ | 120³ / 80³ | 4.34e-4 | 0.535 / 2.243 | 0.803 / 3.889 |
| 0.6 | 56³ / 35³, automatic | 112³ / 70³, automatic | 6.47e-4 | 0.528 / 2.241 | 0.782 / 3.865 |

For 171,840 atoms, a step with a cutoff of 0.6 nm and meshes of 120³ and 80³ points takes 10% to 14% less time than a step with 0.7 nm and automatic meshes. At the same mesh spacing, the force error of the smaller box increases from 3.67 × 10⁻⁴ to 4.34 × 10⁻⁴.

The following code selects these settings. They correspond to the third row of the table for 171,840 atoms.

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

Water boxes of other sizes require the same mesh spacing. It is about 0.101 nm for the Coulomb mesh and 0.152 nm for the dispersion mesh.

A shorter cutoff has little effect on the time per step of PME in this fork. With a tolerance of 1.5 × 10⁻⁴ and 171,840 atoms, the fastest tested cutoff between 0.6 and 0.9 nm is 0.65 nm. The time per step at 0.65 nm is 3.744 ms on the RTX PRO 6000 Blackwell and 6.460 ms on the H100 PCIe. At 0.7 nm it is 3.868 and 6.478 ms.

ESP at 0.6 nm with meshes of 120³ and 80³ points is 1.7× faster than PME at 0.65 nm on both GPUs. The force errors are 4.34 × 10⁻⁴ for ESP and 4.57 × 10⁻⁴ for PME. The value for ESP is the largest over five configurations of the smaller box. The value for PME is the largest over three configurations of the larger box.

### HIPPO at a cutoff of 0.55 nm

The HIPPO rows in the table of the [README](../../README.md#equal-accuracy) show these results. ESP used a cutoff of 0.55 nm, a switching distance of 0.45 nm and explicit meshes. These are the fastest tested settings for which the errors of the forces and the induced dipoles are smaller than those of the PME of OpenMM 8.5.0. The settings were compared by the geometric mean of the time per step over the three GPUs. Settings within 1% of the fastest were regarded as equal.

The PME of OpenMM 8.5.0 used a tolerance of 2 × 10⁻⁴. The PME of this build used 3 × 10⁻⁴, the largest tested tolerance with a force error not above that of ESP. Both used a cutoff of 0.7 nm. An additional column gives the time of the PME of OpenMM 8.5.0 at its fastest tested cutoff between 0.6 and 0.8 nm. On the L40S the longest tested cutoff was 0.7 nm. The times in this column are means of two or three runs. All other times are means of five runs.

| Atoms | GPU | PME, official, 0.7 nm (ms/step) | PME, official, fastest cutoff (ms/step) | PME, this build, 0.7 nm (ms/step) | C³ ESP (ms/step) | C⁵ ESP (ms/step) | Speedup of C³ ESP over the three PME columns | Speedup of C⁵ ESP over the three PME columns |
|---:|---|---:|---:|---:|---:|---:|---:|---:|
| 21,480 | RTX PRO 6000 Blackwell | 1.089 | 1.086 (0.7 nm) | 0.699 | 0.502 | 0.505 | 2.2× / 2.2× / 1.4× | 2.2× / 2.2× / 1.4× |
| 21,480 | H100 PCIe | 2.385 | 2.191 (0.6 nm) | 1.113 | 0.742 | 0.792 | 3.2× / 3.0× / 1.5× | 3.0× / 2.8× / 1.4× |
| 21,480 | L40S | 1.411 | 1.343 (0.65 nm) | 0.810 | 0.529 | 0.532 | 2.7× / 2.5× / 1.5× | 2.7× / 2.5× / 1.5× |
| 171,840 | RTX PRO 6000 Blackwell | 5.397 | 5.025 (0.6 nm) | 3.419 | 2.135 | 2.305 | 2.5× / 2.4× / 1.6× | 2.3× / 2.2× / 1.5× |
| 171,840 | H100 PCIe | 10.563 | 9.550 (0.65 nm) | 5.737 | 3.588 | 3.969 | 2.9× / 2.7× / 1.6× | 2.7× / 2.4× / 1.4× |
| 171,840 | L40S | 7.095 | 6.786 (0.65 nm) | 4.580 | 2.767 | 2.867 | 2.6× / 2.5× / 1.7× | 2.5× / 2.4× / 1.6× |

The following table gives the largest errors over five configurations of the smaller box or three of the larger one. The reference for each row is PME in double precision with the same cutoff. The force error of the PME of OpenMM 8.5.0 is larger at 0.6 and 0.65 nm than at 0.7 nm. At these two cutoffs it is 1.03–1.09 × 10⁻³ for 21,480 atoms and 1.03–1.32 × 10⁻³ for 171,840 atoms.

| Atoms | Method | Cutoff (nm) | Coulomb / dispersion mesh | Forces | Induced dipoles | Energy (kJ/mol per atom) |
|---:|---|---:|---:|---:|---:|---:|
| 21,480 | PME, official OpenMM 8.5.0, 2e-4 | 0.7 | 90³ / 45³ | 9.83e-4 | 3.16e-4 | 3.56e-4 |
| 21,480 | PME, this build, 3e-4 | 0.7 | 80³ / 40³ | 6.66e-4 | 2.96e-4 | 5.62e-4 |
| 21,480 | C³ ESP, default preset | 0.55 | 56³ / 45³ | 7.17e-4 | 2.67e-4 | 8.17e-4 |
| 21,480 | C⁵ ESP, `ESPC5Kernel` | 0.55 | 70³ / 48³ | 8.73e-4 | 2.68e-4 | 7.05e-4 |
| 171,840 | PME, official OpenMM 8.5.0, 2e-4 | 0.7 | 180³ / 90³ | 9.74e-4 | 3.21e-4 | 1.76e-4 |
| 171,840 | PME, this build, 3e-4 | 0.7 | 160³ / 80³ | 7.11e-4 | 2.92e-4 | 1.22e-3 |
| 171,840 | C³ ESP, default preset | 0.55 | 112³ / 90³ | 7.16e-4 | 2.68e-4 | 8.25e-4 |
| 171,840 | C⁵ ESP, `ESPC5Kernel` | 0.55 | 140³ / 96³ | 8.75e-4 | 2.69e-4 | 6.94e-4 |

The dispersion mesh has a large influence on the force error at this cutoff. For 21,480 atoms and C³ ESP with a Coulomb mesh of 56³ points, the force error is 8.77 × 10⁻⁴ with a dispersion mesh of 40³ points and 7.17 × 10⁻⁴ with 45³ points. The relative RMS difference between the forces at 0.55 nm and at 1.0 nm is 1.2 × 10⁻⁴.

The following code selects the settings of C³ ESP for 171,840 atoms:

```python
from openmm import app

# force is the HippoNonbondedForce of the system
force.setEwaldErrorTolerance(1e-5)
force.setCutoffDistance(0.55)
force.setSwitchingDistance(0.45)
force.setESPParameters(5, 112, 112, 112)
force.setDispersionESPParameters(90, 90, 90)
context = app.create_hippo_esp_context(system, integrator)
```

For C⁵ ESP the last three lines are replaced by the following code:

```python
from openmm import Context, Platform

force.setReciprocalSpaceKernelType(force.ESPC5Kernel)
force.setESPParameters(5, 140, 140, 140)
force.setDispersionESPParameters(96, 96, 96)
context = Context(system, integrator, Platform.getPlatformByName('CUDA'), {'Precision': 'mixed'})
```

Water boxes of other sizes require the same mesh spacing. For C³ ESP it is about 0.109 nm for the Coulomb mesh and 0.135 nm for the dispersion mesh. For C⁵ ESP the values are 0.087 and 0.127 nm.

The [source data](hippo_measurements.json) contain all runs of the HIPPO benchmarks and all errors in mixed precision.

## Polarizable water on H100 and Blackwell

These timings of AMOEBA and HIPPO water were measured in November 2026 with earlier kernels. Both GPUs used the same builds and the same settings. PME and ESP started from the same periodic box, positions and velocities. The integrator was Verlet with a step of 1 fs. After 300 warm-up steps per method, the timed steps of PME and ESP ran in interleaved blocks on the same GPU. Each method had ten blocks of 200 steps. The following table gives the median time per step. PME denotes the PME of OpenMM 8.5.0 for AMOEBA and the PME of this fork for HIPPO.

| Water model | Atoms | H100 PCIe, PME / ESP (ms/step) | RTX PRO 6000 Blackwell, PME / ESP (ms/step) |
|---|---:|---:|---:|
| AMOEBA2018 | 21,480 | 5.225 / 3.746 | 3.088 / 2.385 |
| AMOEBA2018 | 171,840 | 33.036 / 18.364 | 17.982 / 10.992 |
| HIPPO P5 | 21,480 | 4.531 / 3.772 | 9.536 / 9.331 |
| HIPPO P5 | 171,840 | 26.391 / 15.652 | 67.234 / 57.319 |

### Settings for AMOEBA water

The model was AMOEBA2018 with flexible water and mutual polarization. The PME of OpenMM 8.5.0 used a tolerance of 10⁻⁴. Its cutoff was 0.8 nm for 21,480 atoms and 0.9 nm for 171,840 atoms. ESP used the kernel `ESPKernel`, which selects its spreading window from the tolerance. It had a cutoff of 0.6 nm and a tolerance of 10⁻⁵ for both boxes. The relative RMS error of the multipole forces was below 10⁻⁴ for both methods on three configurations. The reference was PME in double precision with a cutoff of 1.2 nm and a tolerance of 10⁻⁷. Its induced dipoles were converged to 10⁻⁸ D. The user guide reports [other accuracy targets](INTEGRATED.md#amoeba-at-matched-force-accuracy). The [C⁵ ESP benchmarks](#amoeba-with-c5-esp) use smaller PME tolerances of 3 × 10⁻⁵ and 10⁻⁵.

### Settings for HIPPO water

The water molecules were rigid. The table compares the PME of this fork with the high-accuracy P5 preset of ESP. Both methods used a cutoff of 0.7 nm, a switching distance of 0.6 nm and a tolerance of 10⁻⁵. Both evaluated the damping functions in double precision. The largest relative RMS errors over five held-out configurations per box were below 10⁻⁴ for the forces and below 3 × 10⁻⁵ for the induced dipoles. The held-out configurations were not used to calibrate the preset.

The PME of OpenMM 8.5.0 evaluates the HIPPO damping functions in single precision. With a tolerance of 10⁻⁵ its time per step was 3.123 and 21.180 ms on the H100 PCIe for the two boxes. On the RTX PRO 6000 Blackwell it was 1.526 and 17.019 ms. Its relative RMS force error was 8.7 × 10⁻⁴. The page on the HIPPO presets contains a [comparison with this version of PME](HIPPO_P5_PRESETS.md#c3-at-official-pme-accuracy). It also contains [H100 PCIe timings for a periodic replica with 1,374,720 atoms](HIPPO_P5_PRESETS.md#complete-md-research-benchmarks).

The [source data](performance_measurements.json) contain the times of every block and the errors of every configuration.

## Fixed-charge water on Blackwell

These benchmarks were performed in November 2026 with earlier kernels. They measure single evaluations of `NonbondedForce` on the RTX PRO 6000 Blackwell. The user guide reports the corresponding H100 PCIe results for the [Coulomb interaction](INTEGRATED.md#fixed-charge-coulomb-on-h100-pcie) and for [Coulomb and dispersion](INTEGRATED.md#fixed-charge-coulomb-and-ljpme-on-h100-pcie).

### Fixed-charge settings

The following settings apply to all fixed-charge benchmarks unless a section states otherwise.

- **System.** A TIP3P water box with 72,495 atoms and a cutoff of 0.9 nm.
- **ESP.** P5 windows with a mesh of 70³ points for C² and 80³ points for C³. The Coulomb and the dispersion mesh have the same size.
- **PME and LJPME.** The PME and LJPME solvers of this fork. LJPME used independent values of α and independent meshes for the Coulomb interaction and the dispersion.
- **Timing.** Each time is the median of 12 interleaved rounds. In each round, 400 timed evaluations followed 60 warm-up evaluations. The direct-space and the reciprocal-space part were timed separately. The total time was measured with both parts active. It is shorter than the sum because the two parts can overlap on the GPU. All methods in a table row ran on the same GPU.
- **Reference.** PME or LJPME in double precision with α = 5.6 nm⁻¹. The Coulomb mesh had 756³ points and the dispersion mesh had 378³ points.
- **Force error.** The RMS over all configurations of the relative RMS force error of each configuration.
- **Energy error.** The largest absolute potential-energy error over all configurations in kJ/mol per atom.
- **Configurations.** The parameters of PME and LJPME were selected on 12 calibration configurations. The errors were verified on 8 confirmation configurations and 9 held-out configurations. The held-out configurations were not used for the selection.
- **Selection of PME and LJPME parameters.** A parameter set was accepted if both calibration errors agreed with those of ESP within a factor of 1.05. The fastest accepted sets in short pilot runs were timed again in interleaved rounds. The selected set has the smallest geometric mean of the median time for forces and the median time for forces and energy.

Two sections compare a previous and a revised version of the ESP pair kernel. The pair kernel evaluates the direct-space interaction of all atom pairs within the cutoff that are not excluded. Pairs of this type are called regular pairs below. FP32 denotes single-precision arithmetic. Compensated FP32 represents a value by the sum of two FP32 numbers.

### Blackwell charge-only PME

This benchmark contains only the Coulomb interaction. The LJ well depths of all particles and exceptions were zero. In total 108 PME parameter sets were tested for C² and 93 for C³. The six fastest accepted sets per profile were timed again in ten interleaved rounds. The selected parameters are α = 3.686514 nm⁻¹ with a mesh of 192³ points for C² and α = 3.6035 nm⁻¹ with 192³ points for C³.

The following table compares PME with ESP. ESP used the revised pair kernel. The columns give the pair time and the direct-space, reciprocal-space and total times. The pair time is the GPU time of the kernel `computeNonbonded`. It was measured separately with NVIDIA Nsight Systems in six blocks of 120 calls.

| Profile | Evaluation | PME, pair / direct / reciprocal / total (µs) | ESP, pair / direct / reciprocal / total (µs) | Speedup (total time) |
|---|---|---:|---:|---:|
| C² | Forces | 65.1 / 135.6 / 244.6 / 297.1 | 62.8 / 122.7 / 68.2 / 142.0 | 2.09× |
| C² | Forces and energy | 103.2 / 187.1 / 292.3 / 362.0 | 104.6 / 178.1 / 88.4 / 197.7 | 1.83× |
| C³ | Forces | 65.2 / 135.9 / 245.9 / 300.7 | 62.9 / 122.8 / 68.9 / 143.2 | 2.10× |
| C³ | Forces and energy | 103.1 / 186.8 / 293.3 / 364.4 | 102.8 / 176.5 / 90.0 / 201.5 | 1.81× |

The revised pair kernel reduced the direct-space time of ESP by 18–19% for C² and by 23–25% for C³. The kernel reuses the FP32 gradient of the interaction when the energy is requested. The Coulomb energy is obtained with one final multiply-add operation in energy units. An interaction mask then sets the contributions of excluded pairs and of pairs beyond the cutoff to zero. Excluded intramolecular pairs use compensated FP32 because their energy is a small difference between large contributions.

The following table gives the force errors in units of 10⁻⁵ and the energy errors in units of 10⁻⁵ kJ/mol per atom.

| Profile | Configurations | PME, force / energy | ESP with previous kernel, force / energy | ESP with revised kernel, force / energy |
|---|---|---:|---:|---:|
| C² | 12 calibration | 1.370 / 1.193 | 1.352 / 1.200 | 1.352 / 1.188 |
| C² | 8 confirmation | 1.337 / 1.151 | 1.320 / 1.124 | 1.320 / 1.118 |
| C² | 9 held out | 1.361 / 1.102 | 1.338 / 1.154 | 1.338 / 1.162 |
| C³ | 12 calibration | 2.139 / 1.142 | 2.166 / 1.103 | 2.166 / 1.111 |
| C³ | 8 confirmation | 2.115 / 1.067 | 2.146 / 1.010 | 2.146 / 1.002 |
| C³ | 9 held out | 2.133 / 1.001 | 2.161 / 1.036 | 2.161 / 1.041 |

On the nine held-out configurations, the ratios of the PME errors to the ESP errors with the revised kernel were 1.017 for the forces and 0.948 for the energy with C². With C³ they were 0.987 and 0.961.

Additional tests used the charges of a solvated villin system. They also covered excluded pairs at zero and finite separation and regular pairs on both sides of the cutoff. The force between two sites was compared with a finite difference of the energy at cutoffs from 0.55 to 1.37 nm. In single and mixed precision, the largest difference was 2.64 × 10⁻⁵ of the peak force.

The [source data](blackwell_coulomb_pair_measurements.json) contain the times of every round, all tested PME parameters and the errors of every configuration.

### Blackwell LJPME pair profiles

This benchmark contains the Coulomb interaction and the LJ interaction with long-range dispersion. It compares LJPME with the previous and the revised version of the ESP pair kernel. The LJPME parameters are those of the [measurements with an earlier build](#blackwell-timings-with-an-earlier-build).

- **C².** LJPME used α = 3.84 nm⁻¹ with 144³ points for the Coulomb interaction and α = 3.8275 nm⁻¹ with 80³ points for the dispersion.
- **C³.** LJPME used α = 3.78 nm⁻¹ with 128³ points for the Coulomb interaction and α = 3.7206 nm⁻¹ with 70³ points for the dispersion.

The following table gives the direct-space, reciprocal-space and total times of the three methods.

| Profile | Evaluation | LJPME, direct / reciprocal / total (ms) | ESP with previous kernel, direct / reciprocal / total (ms) | ESP with revised kernel, direct / reciprocal / total (ms) | Speedup with revised kernel (total time) |
|---|---|---:|---:|---:|---:|
| C² | Forces | 0.1423 / 0.2887 / 0.3545 | 0.1953 / 0.1079 / 0.2326 | 0.1333 / 0.1074 / 0.1720 | 2.06× |
| C² | Forces and energy | 0.1910 / 0.3234 / 0.4368 | 0.2890 / 0.1288 / 0.3369 | 0.1843 / 0.1261 / 0.2371 | 1.84× |
| C³ | Forces | 0.1393 / 0.2589 / 0.3263 | 0.2062 / 0.1137 / 0.2451 | 0.1359 / 0.1142 / 0.1781 | 1.83× |
| C³ | Forces and energy | 0.1908 / 0.2904 / 0.4047 | 0.3206 / 0.1336 / 0.3654 | 0.1848 / 0.1336 / 0.2413 | 1.68× |

The direct-space time of ESP with the revised kernel was shorter than that of LJPME in all 12 rounds for forces. For forces and energy it was shorter in 11 of 12 rounds. Both statements hold for C² and for C³.

The GPU time of the pair kernel was measured with NVIDIA Nsight Systems on another GPU of the same model. The following table gives the medians of six blocks of 120 calls. It also gives the number of executed warp instructions, which was measured with NVIDIA Nsight Compute. The direct-space time in the preceding table includes the pair kernel, the exclusion corrections, buffer clearing and the neighbor list.

| Profile | Evaluation | LJPME, pair (µs) | ESP with previous kernel, pair (µs) | ESP with revised kernel, pair (µs) | Warp instructions, LJPME / previous / revised (millions) |
|---|---|---:|---:|---:|---:|
| C² | Forces | 79.4 | 138.2 | 76.2 | 91.9 / 172.9 / 84.5 |
| C² | Forces and energy | 109.7 | 222.5 | 112.5 | 110.6 / 290.2 / 125.6 |
| C³ | Forces | 79.0 | 144.7 | 76.8 | 91.9 / 190.7 / 86.4 |
| C³ | Forces and energy | 109.7 | 242.1 | 113.2 | 110.6 / 329.1 / 127.0 |

The pair kernel evaluates the direct-space part of the Coulomb interaction (Coulomb split) and of the dispersion (dispersion split) together with the short-range LJ interaction. Four diagnostic variants per method were compiled to estimate the cost of each split. One variant contains neither split. The other three contain only the Coulomb split, only the dispersion split or both splits. All variants retain the pair traversal and the LJ interaction with its cutoff shift. The following table gives the time that each split adds to the kernel. Each value is the mean of the increase without the other split and the increase with it. Each profile was measured on one GPU in six interleaved blocks. The values are marginal costs because the two splits share work and instructions. The diagnostic variants were not used for the accuracy tests or for the wall times.

| Profile | Evaluation | LJPME, Coulomb / dispersion (µs) | ESP with previous kernel, Coulomb / dispersion (µs) | ESP with revised kernel, Coulomb / dispersion (µs) |
|---|---|---:|---:|---:|
| C² | Forces | 9.1 / 8.6 | 43.0 / 28.5 | 8.3 / 6.5 |
| C² | Forces and energy | 4.0 / 1.6 | 72.9 / 37.0 | 4.2 / 3.2 |
| C³ | Forces | 10.0 / 7.5 | 52.4 / 33.8 | 11.1 / 5.7 |
| C³ | Forces and energy | 5.8 / 2.9 | 99.7 / 46.9 | 5.6 / 2.8 |

The previous kernel evaluated the gradient and the potential separately in compensated FP32. The Coulomb split caused most of the additional time, in particular when the energy was requested. The revised kernel evaluates a shorter FP32 polynomial for the gradient and reuses its higher-order terms for the energy. If only forces are requested, the interaction mask is applied to the result. If the energy is requested, the kernel skips excluded pairs and pairs beyond the cutoff. It also skips the dispersion split of pairs with a C₆ coefficient of zero. The separate exclusion kernel skips the dispersion of these pairs as well.

When the energy was requested, the revised pair kernel took 2.8–3.5 µs longer than that of LJPME. Buffer clearing took 2.3–2.7 µs for ESP and 6.2–8.1 µs for LJPME. The bonded kernel contains the exclusion corrections. It took 7.9 µs for ESP and 4.5–4.6 µs for LJPME.

The following table gives the force errors in units of 10⁻⁵ and the energy errors in units of 10⁻⁵ kJ/mol per atom.

| Profile | Configurations | LJPME, force / energy | ESP with previous kernel, force / energy | ESP with revised kernel, force / energy |
|---|---|---:|---:|---:|
| C² | 12 calibration | 1.405 / 1.041 | 1.394 / 1.057 | 1.394 / 1.053 |
| C² | 9 held out | 1.373 / 0.869 | 1.363 / 0.989 | 1.363 / 0.988 |
| C³ | 12 calibration | 2.125 / 1.277 | 2.171 / 1.257 | 2.172 / 1.266 |
| C³ | 9 held out | 2.109 / 1.273 | 2.155 / 1.221 | 2.155 / 1.230 |

On the eight confirmation configurations, the revised kernel changed the energy error of ESP by +2.0% for C² and by −1.3% for C³ relative to the previous kernel. For C² on the nine held-out configurations, the energy error of LJPME was 12% smaller than that of ESP with the revised kernel.

Additional tests covered isolated C₆ forces and energies, water with LJ sites on every atom, solvated villin and finite differences across the cutoff. They also included three simulations of 10 ps at constant volume and energy (NVE) per profile and kernel version. The energy and force of two sites were compared with the same ESP split in double precision at cutoffs of 0.55, 0.90, 1.37 and 2.0 nm. In single and mixed precision, the errors of the revised kernel were at most 6.9 × 10⁻⁷ of the peak energy and 1.04 × 10⁻⁶ of the peak force.

For solvated villin with 8,867 atoms, the revised kernel reduced the direct-space time for forces from 0.0671 to 0.0487 ms with C². With C³ it was reduced from 0.0704 to 0.0493 ms. The total time for forces decreased by 2.4–2.7%. These values are medians of eight rounds.

The [source data](blackwell_ljpme_pair_measurements.json) contain the times of every block, the kernel profiles, the errors of every configuration and the regression results.

### Blackwell LJPME direct-space optimization

This benchmark measures an optimization of the ESP pair kernel for the Coulomb interaction and dispersion that preceded the revised kernel. It compares C² and C³ ESP before and after the optimization in the same water box. Each ratio is the time before the optimization divided by the time after it. The optimized kernel evaluates the radial polynomials in compensated FP32. It skips excluded pairs and pairs beyond the cutoff. It also skips the dispersion split of pairs with a C₆ coefficient of zero.

| ESP profile (mesh) | Direct-space time for forces, before → after (ms) | Ratio of direct-space times | Time per step, before → after (ms) | Ratio of times per step |
|---|---:|---:|---:|---:|
| C² (70³) | 1.1045 → 0.1954 | 5.65× | 1.2150 → 0.3094 | 3.93× |
| C³ (80³) | 1.1861 → 0.2076 | 5.71× | 1.3002 → 0.3219 | 4.04× |

The times are medians of six interleaved rounds. The direct-space time for forces was measured in blocks of 300 evaluations after 35 warm-up evaluations. The time per step was measured in blocks of 800 steps after 150 warm-up steps. These steps used constraints, a step size of 1 fs and a constant volume. The time per step includes changes of the reciprocal-space kernels in the same build. The [source data](performance_measurements.json) contain the times of every round.

### Blackwell timings with an earlier build

These measurements used an earlier build of the ESP kernels. They precede the revised pair kernels of the preceding sections. The candidate parameters of PME and LJPME were those of the H100 PCIe benchmarks in the user guide. The five fastest accepted sets per profile were timed again in eight interleaved rounds. For LJPME, the eight confirmation configurations were also checked during the selection.

The following table gives the selected parameters. The error ratio is the error of PME or LJPME divided by the error of ESP. The errors of LJPME and of ESP with dispersion include both the Coulomb and the dispersion contribution.

| Interaction and profile | ESP mesh | Coulomb α (nm⁻¹) / mesh of PME or LJPME | Dispersion α (nm⁻¹) / mesh of LJPME | Error ratio on calibration configurations, force / energy | Error ratio on held-out configurations, force / energy |
|---|---:|---:|---:|---:|---:|
| Coulomb C² | 70³ | 3.686514 / 192³ | — | 1.013 / 0.993 | 1.017 / 0.951 |
| Coulomb C³ | 80³ | 3.6035 / 200³ | — | 0.986 / 1.006 | 0.986 / 0.947 |
| Coulomb + LJ dispersion C² | 70³ | 3.84 / 144³ | 3.8275 / 80³ | 1.008 / 0.985 | 1.007 / 0.899 |
| Coulomb + LJ dispersion C³ | 80³ | 3.78 / 128³ | 3.7206 / 70³ | 0.979 / 1.016 | 0.979 / 1.043 |

For C² ESP with dispersion, the energy error of LJPME on the held-out configurations was about 10% smaller than that of ESP. The following table gives the direct-space, reciprocal-space and total times.

| Interaction and profile | Evaluation | PME or LJPME, direct / reciprocal / total (ms) | ESP, direct / reciprocal / total (ms) |
|---|---|---:|---:|
| Coulomb C² | Forces | 0.1373 / 0.2426 / 0.2986 | 0.1589 / 0.0663 / 0.1753 |
| Coulomb C² | Forces and energy | 0.1948 / 0.2874 / 0.3591 | 0.2274 / 0.0865 / 0.2656 |
| Coulomb C³ | Forces | 0.1405 / 0.2924 / 0.3490 | 0.1629 / 0.0683 / 0.1850 |
| Coulomb C³ | Forces and energy | 0.1949 / 0.3389 / 0.4168 | 0.2436 / 0.0883 / 0.2891 |
| Coulomb + LJ dispersion C² | Forces | 0.1471 / 0.2879 / 0.3600 | 0.2085 / 0.1076 / 0.2366 |
| Coulomb + LJ dispersion C² | Forces and energy | 0.1853 / 0.3211 / 0.4317 | 0.3059 / 0.1244 / 0.3386 |
| Coulomb + LJ dispersion C³ | Forces | 0.1465 / 0.2588 / 0.3311 | 0.2201 / 0.1136 / 0.2525 |
| Coulomb + LJ dispersion C³ | Forces and energy | 0.1839 / 0.2888 / 0.4002 | 0.3314 / 0.1338 / 0.3699 |

In all eight comparisons, ESP required less time in reciprocal space and more time in direct space. The smallest speedup in total time was 1.08× for forces and energy with LJPME and C³. The [source data](performance_measurements.json) contain the times of every round and the errors of every configuration.
