<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="docs/esp/images/logo-dark.svg">
    <img src="docs/esp/images/logo-light.svg" alt="OpenMM-ESP: polarizable molecular dynamics on GPUs" width="520">
  </picture>
</p>

# Fast Ewald summation with prolates for OpenMM

ESP splits long-range interactions between real space and a Fourier mesh with prolate spheroidal wave functions. At the same cutoff and tolerance it needs a much coarser mesh than PME. This fork of OpenMM 8.5 adds CUDA solvers for periodic **AMOEBA**, **HIPPO** and **fixed-charge** systems. PME remains the default.

## Performance

<p align="center">
  <img src="docs/esp/images/systems.png" alt="Two of the benchmark systems: a solvated protein with 34,255 atoms and a box of water with 171,840 atoms" width="100%">
</p>

Time per MD step at equal accuracy with the default Ewald cutoff of Tinker, 0.7 nm. The HIPPO forces of OpenMM 8.5.0 are less accurate than those of ESP:

| Force field | System | GPU | PME, OpenMM 8.5.0 (ms) | PME, this build (ms) | ESP (ms) | Speedup over OpenMM 8.5.0 | Speedup over PME of this build |
|---|---|---|---:|---:|---:|---:|---:|
| AMOEBA | Solvated protein, 34,255 atoms | RTX PRO 6000 Blackwell | 7.02 | 5.43 | 1.98 | **3.5×** | 2.7× |
| | | H100 PCIe | 13.80 | 10.75 | 3.80 | **3.6×** | 2.8× |
| | Water, 171,840 atoms | RTX PRO 6000 Blackwell | 52.12 | 44.84 | 9.83 | **5.3×** | 4.6× |
| | | H100 PCIe | 57.92 | 47.33 | 17.36 | **3.3×** | 2.7× |
| HIPPO | Water, 21,480 atoms | RTX PRO 6000 Blackwell | 1.09 | 0.69 | 0.57 | **1.9×** | 1.2× |
| | | H100 PCIe | 2.39 | 1.14 | 0.88 | **2.7×** | 1.3× |
| | Water, 171,840 atoms | RTX PRO 6000 Blackwell | 5.40 | 3.78 | 2.49 | **2.2×** | 1.5× |
| | | H100 PCIe | 10.56 | 6.42 | 4.54 | **2.3×** | 1.4× |

All runs used one GPU and mixed precision. One step is 2 fs for the protein and 1 fs for water. ESP used an error tolerance of 10⁻⁵. OpenMM selected the PME parameters and the ESP meshes. The newer official release 8.6.1 has the same AMOEBA and HIPPO kernels as 8.5.0. The PME of this build shares the near-field kernels of ESP with one exception. On the RTX PRO 6000 the default HIPPO preset has its own kernel for the field of the induced dipoles. ESP also has its own kernels for spreading, interpolation and FFT. Errors are relative RMS errors against converged PME in double precision.

- **AMOEBA**: The errors of the multipole forces and the induced dipoles were below 5 × 10⁻⁵ for PME and C⁵ ESP. Both versions of PME used a tolerance of 3 × 10⁻⁵, the largest tested one that meets this limit. [Same tolerance, longer cutoffs, meshes and all timings](docs/esp/PERFORMANCE_BENCHMARKS.md#amoeba-with-c5-esp)
- **HIPPO**: ESP used the default preset of `create_hippo_esp_context` with a force error of 3.7 × 10⁻⁴. The PME of this build ran with `HippoDamping=Standard` and the fastest tested tolerance with at most this error. The PME of OpenMM 8.5.0 cannot reach this accuracy in mixed precision because its damping functions lose digits. It used a tolerance of 2 × 10⁻⁴, the largest tested one with a force error below 10⁻³. [Tolerances, higher accuracy, meshes and all timings](docs/esp/PERFORMANCE_BENCHMARKS.md#hippo-at-equal-accuracy)

The next two tables compare PME and ESP at the same error tolerance of 10⁻⁵. In these runs the forces of PME are more accurate than those of ESP.

Water boxes with millions of atoms ran on one H100 PCIe for the paper on polarizable models. PME and C⁵ ESP ran in the same development version of this fork. The ESP meshes were set by hand for errors below 10⁻⁴ in the electrostatic forces and the induced dipoles. For HIPPO they are finer than those of the default preset. [Settings of these runs](esp-pol-c5/patches/timed-build/README.md)

| Force field | System | Cutoff | PME (ms) | ESP (ms) | Speedup over PME |
|---|---|---|---:|---:|---:|
| AMOEBA | Water, 1,374,720 atoms | 0.9 nm | 447.3 | 145.0 | **3.1×** |
| | Water, 10,997,760 atoms | 0.9 nm | 4,265.5 | 1,324.9 | **3.2×** |
| HIPPO | Water, 1,374,720 atoms | 0.7 nm | 154.2 | 55.2 | **2.8×** |

AMOEBA with C⁵ ESP also ran on the L40S. [All L40S timings, also with longer cutoffs](docs/esp/PERFORMANCE_BENCHMARKS.md#amoeba-with-c5-esp)

| AMOEBA system | Cutoff | PME, this build (ms) | ESP (ms) | Speedup over PME of this build |
|---|---|---:|---:|---:|
| Solvated protein, 34,255 atoms | 0.7 nm | 25.59 | 2.59 | **9.9×** |
| Water, 171,840 atoms | 0.9 nm | 179.28 | 12.87 | **13.9×** |

## Use ESP

[Build the fork](docs/esp/INTEGRATED.md#build-and-test). Then select the kernel before you create the CUDA context. For an AMOEBA system:

```python
from openmm import AmoebaMultipoleForce

force = next(f for f in system.getForces() if isinstance(f, AmoebaMultipoleForce))
force.setNonbondedMethod(force.PME)
force.setReciprocalSpaceKernelType(force.ESPC5Kernel)
force.setEwaldErrorTolerance(1e-5)
```

| Force | ESP kernels | Precision |
|---|---|---|
| `AmoebaMultipoleForce` | `ESPC5Kernel` (C⁵), `ESPKernel` | single, mixed |
| `HippoNonbondedForce` | `ESPKernel` | single, mixed, double |
| `NonbondedForce` with PME or LJPME | `ESPKernel` (C³), `ESPC2Kernel` (C²) | single, mixed, double |

C², C³ and C⁵ give the number of continuous derivatives of the splitting function and of the window. The solver selects the mesh. For HIPPO, create the context with [create_hippo_esp_context](docs/esp/INTEGRATED.md#hippo-esp-presets), which also selects fast damping functions. Check the accuracy of a new system against converged PME.

## Documentation

- [User guide](docs/esp/INTEGRATED.md): installation, settings, HIPPO presets and fixed-charge options
- [Standalone plugin](https://github.com/LiangJiuyang/OpenMM-ESP/blob/standalone-esp-plugin/standalone/README.md): ESP for AMOEBA and HIPPO with the official OpenMM 8.5.0 wheel. It has neither the C⁵ kernel nor the faster kernels of this build.
- [Paper examples and data](esp-pol-c5/README.md): C³ and C⁵ water systems, with checks that need no GPU
- [Benchmarks](docs/esp/PERFORMANCE_BENCHMARKS.md) and [validation](docs/esp/VALIDATION.md)

## Citation

Please cite the paper that introduced ESP and the paper that extends it to polarizable models:

1. Jiuyang Liang, Libin Lu, Alex Barnett, Leslie Greengard and Shidong Jiang. *Accelerating molecular dynamics simulations using fast Ewald summation with prolates*. Nature Communications **17**, 6681 (2026). [doi:10.1038/s41467-026-73232-8](https://doi.org/10.1038/s41467-026-73232-8)
2. Jiuyang Liang, Libin Lu, Alex Barnett, Leslie Greengard and Shidong Jiang. *Accelerating polarizable molecular dynamics using fast Ewald summation with prolates*. Preprint (2026).

To cite the software, use [CITATION.cff](CITATION.cff).

## License

The ESP tools listed in [LICENSE](LICENSE) are under the Apache License 2.0. OpenMM's API, Reference and CPU code is under the MIT License. The GPU code, including the ESP solvers for AMOEBA, HIPPO and fixed charges, is under the LGPL 3.0 or later. [NOTICE](NOTICE) credits the upstream projects.
