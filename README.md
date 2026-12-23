# Fast Ewald summation with prolates for OpenMM

ESP splits long-range interactions between real space and a Fourier mesh with prolate spheroidal wave functions. At the same cutoff and tolerance it needs a much coarser mesh than PME. This fork of OpenMM 8.5 adds CUDA solvers for periodic **AMOEBA**, **HIPPO** and **fixed-charge** systems. PME remains the default.

## Performance

Time per MD step with the default Ewald cutoff of Tinker, 0.7 nm:

| Force field | System | GPU | PME (ms) | ESP (ms) | Speedup |
|---|---|---|---:|---:|---:|
| AMOEBA | Solvated protein, 34,255 atoms | L40S | 25.59 | 2.59 | **9.9×** |
| | | RTX PRO 6000 Blackwell | 10.08 | 1.96 | **5.1×** |
| | | H100 PCIe | 17.75 | 3.80 | **4.7×** |
| | Water, 171,840 atoms | RTX PRO 6000 Blackwell | 86.51 | 9.82 | **8.8×** |
| | | H100 PCIe | 82.69 | 17.39 | **4.8×** |
| HIPPO | Water, 21,480 atoms | RTX PRO 6000 Blackwell | 1.48 | 0.55 | **2.7×** |
| | | H100 PCIe | 3.15 | 0.87 | **3.6×** |
| | Water, 171,840 atoms | RTX PRO 6000 Blackwell | 16.75 | 2.48 | **6.8×** |
| | | H100 PCIe | 21.26 | 4.53 | **4.7×** |

All runs used one GPU, mixed precision and an error tolerance of 10⁻⁵. OpenMM selected the PME parameters and the ESP meshes.

- **AMOEBA**: PME and C⁵ ESP ran in the same build. Multipole forces and induced dipoles were within 5 × 10⁻⁵ of converged PME. [Longer cutoffs, meshes and all timings](docs/esp/PERFORMANCE_BENCHMARKS.md#amoeba-with-c5-esp)
- **HIPPO**: PME ran in official OpenMM 8.5.0. ESP ran in this build with its default preset, which targets the accuracy of that PME. The relative force error was 3.7 × 10⁻⁴ with ESP and 8.6 × 10⁻⁴ with PME. [Meshes, errors and all timings](docs/esp/PERFORMANCE_BENCHMARKS.md#hippo-with-the-default-preset)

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
