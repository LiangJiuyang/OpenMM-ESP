<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="docs/esp/images/logo-dark.svg">
    <img src="docs/esp/images/logo-light.svg" alt="OpenMM-ESP: polarizable molecular dynamics on GPUs" width="520">
  </picture>
</p>

<h1 align="center">Fast Ewald summation with prolates for OpenMM</h1>

<p align="center">
  <a href="#performance">Performance</a> &nbsp;·&nbsp;
  <a href="#quick-start">Quick start</a> &nbsp;·&nbsp;
  <a href="docs/esp/INTEGRATED.md">User guide</a> &nbsp;·&nbsp;
  <a href="docs/esp/PERFORMANCE_BENCHMARKS.md">Benchmarks</a> &nbsp;·&nbsp;
  <a href="#citation">Citation</a>
</p>

OpenMM-ESP is a fork of OpenMM 8.5 with CUDA solvers for periodic **AMOEBA**, **HIPPO** and **fixed-charge** systems. ESP stands for Ewald summation with prolates. It uses prolate spheroidal wave functions to split long-range interactions between real space and a Fourier mesh. At the same cutoff and accuracy its electrostatic mesh is much coarser than that of particle mesh Ewald (PME). For 171,840 atoms of AMOEBA water at a cutoff of 0.7&nbsp;nm it uses 160³ mesh points instead of 288³.

- **Fast at equal or better accuracy.** A full MD step is 3.3–7.2× faster for AMOEBA with C⁵ ESP and 1.9–2.7× faster for HIPPO with C³ ESP than with the PME of OpenMM 8.5.0. The HIPPO forces are also more accurate.
- **Millions of atoms on one GPU.** We ran AMOEBA water with 11&nbsp;million atoms on a single H100&nbsp;PCIe.
- **Beyond point charges.** ESP handles permanent multipoles, induced dipoles and the r⁻⁶ dispersion of HIPPO and LJPME. It supports triclinic cells.
- **Easy to select.** ESP is an option of the standard OpenMM forces. PME remains the default.

## Performance

<p align="center">
  <img src="docs/esp/images/systems.png" alt="Two of the benchmark systems: a solvated protein with 34,255 atoms and a box of water with 171,840 atoms" width="100%">
</p>

All runs used one GPU (RTX PRO 6000 Blackwell, H100 PCIe or L40S) and mixed precision. One MD step is 2&nbsp;fs for the protein and 1&nbsp;fs for water.

### Equal accuracy

The electrostatic cutoff is 0.7&nbsp;nm, the default Ewald cutoff of Tinker. AMOEBA used C⁵ ESP. HIPPO used C³ ESP with the default preset of `create_hippo_esp_context`. The [quick start](#quick-start) shows both. The exponent is the number of [continuous derivatives](#available-kernels).

<table>
  <thead>
    <tr><th rowspan="2" align="left">Force<br>field</th><th rowspan="2" align="left">System</th><th rowspan="2" align="left">GPU</th><th colspan="3">Time per step (ms)</th><th colspan="2">Speedup of ESP over</th></tr>
    <tr><th align="right">PME<br>OpenMM<br>8.5.0</th><th align="right">PME<br>this<br>fork</th><th align="right">ESP<br>this<br>fork</th><th align="right">PME<br>OpenMM<br>8.5.0</th><th align="right">PME<br>this<br>fork</th></tr>
  </thead>
  <tbody>
    <tr><td rowspan="6">AMOEBA<br>C⁵&nbsp;ESP</td><td rowspan="3">Solvated&nbsp;protein<br>34,255&nbsp;atoms</td><td>RTX&nbsp;PRO&nbsp;6000</td><td align="right">7.02</td><td align="right">5.43</td><td align="right">1.98</td><td align="right"><b>3.5×</b></td><td align="right">2.7×</td></tr>
    <tr><td>H100&nbsp;PCIe</td><td align="right">13.80</td><td align="right">10.75</td><td align="right">3.80</td><td align="right"><b>3.6×</b></td><td align="right">2.8×</td></tr>
    <tr><td>L40S</td><td align="right">9.90</td><td align="right">8.07</td><td align="right">2.54</td><td align="right"><b>3.9×</b></td><td align="right">3.2×</td></tr>
    <tr><td rowspan="3">Water<br>171,840&nbsp;atoms</td><td>RTX&nbsp;PRO&nbsp;6000</td><td align="right">52.12</td><td align="right">44.84</td><td align="right">9.83</td><td align="right"><b>5.3×</b></td><td align="right">4.6×</td></tr>
    <tr><td>H100&nbsp;PCIe</td><td align="right">57.92</td><td align="right">47.33</td><td align="right">17.36</td><td align="right"><b>3.3×</b></td><td align="right">2.7×</td></tr>
    <tr><td>L40S</td><td align="right">109.36</td><td align="right">101.93</td><td align="right">15.18</td><td align="right"><b>7.2×</b></td><td align="right">6.7×</td></tr>
  </tbody>
  <tbody>
    <tr><td rowspan="6">HIPPO<br>C³&nbsp;ESP</td><td rowspan="3">Water<br>21,480&nbsp;atoms</td><td>RTX&nbsp;PRO&nbsp;6000</td><td align="right">1.09</td><td align="right">0.69</td><td align="right">0.57</td><td align="right"><b>1.9×</b></td><td align="right">1.2×</td></tr>
    <tr><td>H100&nbsp;PCIe</td><td align="right">2.39</td><td align="right">1.14</td><td align="right">0.88</td><td align="right"><b>2.7×</b></td><td align="right">1.3×</td></tr>
    <tr><td>L40S</td><td align="right">1.41</td><td align="right">0.85</td><td align="right">0.59</td><td align="right"><b>2.4×</b></td><td align="right">1.5×</td></tr>
    <tr><td rowspan="3">Water<br>171,840&nbsp;atoms</td><td>RTX&nbsp;PRO&nbsp;6000</td><td align="right">5.40</td><td align="right">3.78</td><td align="right">2.49</td><td align="right"><b>2.2×</b></td><td align="right">1.5×</td></tr>
    <tr><td>H100&nbsp;PCIe</td><td align="right">10.56</td><td align="right">6.42</td><td align="right">4.54</td><td align="right"><b>2.3×</b></td><td align="right">1.4×</td></tr>
    <tr><td>L40S</td><td align="right">7.09</td><td align="right">5.23</td><td align="right">3.25</td><td align="right"><b>2.2×</b></td><td align="right">1.6×</td></tr>
  </tbody>
</table>

The relative force error is about 4&nbsp;×&nbsp;10⁻⁵ for AMOEBA. For HIPPO it is 3.2–3.7&nbsp;×&nbsp;10⁻⁴ in this fork and 9.7–9.8&nbsp;×&nbsp;10⁻⁴ in OpenMM 8.5.0. Its HIPPO damping functions lose digits in mixed precision. Its HIPPO forces therefore do not reach the accuracy of ESP at any tested tolerance.

<details>
<summary><b>Tolerances, errors and settings</b></summary>

<br>

<table>
  <thead>
    <tr><th align="left">Force field</th><th align="left">Method</th><th align="right">Tolerance</th><th align="right">Force error</th><th align="right">Dipole error</th></tr>
  </thead>
  <tbody>
    <tr><td rowspan="3">AMOEBA</td><td>PME, OpenMM 8.5.0</td><td align="right">3&nbsp;×&nbsp;10⁻⁵</td><td align="right">3.85–4.12&nbsp;×&nbsp;10⁻⁵</td><td align="right">4.91–4.97&nbsp;×&nbsp;10⁻⁵</td></tr>
    <tr><td>PME, this fork</td><td align="right">3&nbsp;×&nbsp;10⁻⁵</td><td align="right">3.85–4.12&nbsp;×&nbsp;10⁻⁵</td><td align="right">4.91–4.97&nbsp;×&nbsp;10⁻⁵</td></tr>
    <tr><td>C⁵ ESP</td><td align="right">10⁻⁵</td><td align="right">3.82–4.28&nbsp;×&nbsp;10⁻⁵</td><td align="right">4.15–4.20&nbsp;×&nbsp;10⁻⁵</td></tr>
  </tbody>
  <tbody>
    <tr><td rowspan="3">HIPPO</td><td>PME, OpenMM 8.5.0</td><td align="right">2&nbsp;×&nbsp;10⁻⁴</td><td align="right">9.74–9.83&nbsp;×&nbsp;10⁻⁴</td><td align="right">3.16–3.21&nbsp;×&nbsp;10⁻⁴</td></tr>
    <tr><td>PME, this fork</td><td align="right">1.3–1.5&nbsp;×&nbsp;10⁻⁴</td><td align="right">3.21–3.57&nbsp;×&nbsp;10⁻⁴</td><td align="right">1.39–1.56&nbsp;×&nbsp;10⁻⁴</td></tr>
    <tr><td>C³ ESP, default preset</td><td align="right">10⁻⁵</td><td align="right">3.67&nbsp;×&nbsp;10⁻⁴</td><td align="right">1.37&nbsp;×&nbsp;10⁻⁴</td></tr>
  </tbody>
</table>

Both errors are relative RMS errors of the whole system against converged PME in double precision. The dipole error is that of the induced dipoles. For AMOEBA the force error is that of the multipole forces. Ranges span the two systems of each force field.

- **Tolerance of PME.** AMOEBA used the largest tested tolerance that keeps both errors below 5&nbsp;×&nbsp;10⁻⁵. HIPPO in this fork used the fastest tested tolerance with a force error not above that of ESP. HIPPO in OpenMM 8.5.0 used the largest tested tolerance with a force error below 10⁻³. The L40S used the tolerances found on the other two GPUs. The errors measured there agree with the table.
- **Parameters.** OpenMM selected the PME parameters and the ESP meshes.
- **Kernels.** The PME of this fork shares the near-field kernels of ESP with one exception. On the RTX PRO 6000 the default HIPPO preset has its own kernel for the field of the induced dipoles. ESP also has its own kernels for spreading, interpolation and FFT. The PME of this fork ran HIPPO with `HippoDamping=Standard`.
- **Versions.** OpenMM 8.6.1 has the same AMOEBA and HIPPO kernels as 8.5.0.

</details>

The benchmark page lists the individual runs. It also has [AMOEBA at longer cutoffs](docs/esp/PERFORMANCE_BENCHMARKS.md#amoeba-with-c5-esp) and [HIPPO at higher accuracy](docs/esp/PERFORMANCE_BENCHMARKS.md#hippo-at-equal-accuracy).

### Equal tolerance: millions of atoms

Each row compares PME and C⁵ ESP in the same build of this fork with the same Ewald error tolerance of 10⁻⁵. In these runs the forces of PME are more accurate than those of ESP.

<table>
  <thead>
    <tr><th rowspan="2" align="left">GPU</th><th rowspan="2" align="left">Force<br>field</th><th rowspan="2" align="left">System</th><th rowspan="2" align="right">Cutoff</th><th colspan="2">Time per step (ms)</th><th rowspan="2" align="right">Speedup</th></tr>
    <tr><th align="right">PME</th><th align="right">ESP</th></tr>
  </thead>
  <tbody>
    <tr><td rowspan="3">H100&nbsp;PCIe</td><td rowspan="2">AMOEBA</td><td>Water,&nbsp;1,374,720&nbsp;atoms</td><td align="right">0.9&nbsp;nm</td><td align="right">447.3</td><td align="right">145.0</td><td align="right"><b>3.1×</b></td></tr>
    <tr><td>Water,&nbsp;10,997,760&nbsp;atoms</td><td align="right">0.9&nbsp;nm</td><td align="right">4,265.5</td><td align="right">1,324.9</td><td align="right"><b>3.2×</b></td></tr>
    <tr><td>HIPPO</td><td>Water,&nbsp;1,374,720&nbsp;atoms</td><td align="right">0.7&nbsp;nm</td><td align="right">154.2</td><td align="right">55.2</td><td align="right"><b>2.8×</b></td></tr>
  </tbody>
</table>

These boxes were timed for the paper on polarizable models. The runs used a development version of this fork that also has C⁵ ESP for HIPPO ([settings and meshes](esp-pol-c5/patches/timed-build/README.md)). Their ESP meshes were set by hand for errors below 10⁻⁴ in the electrostatic forces and the induced dipoles. For HIPPO they are finer than those of the default preset. The benchmark page has [AMOEBA timings at the tolerance of 10⁻⁵](docs/esp/PERFORMANCE_BENCHMARKS.md#amoeba-with-c5-esp) for the smaller systems on all three GPUs.

## Quick start

[Build the fork](docs/esp/INTEGRATED.md#build-and-test) and select ESP before you create the CUDA context.

### AMOEBA

```python
from openmm import AmoebaMultipoleForce

force = next(f for f in system.getForces() if isinstance(f, AmoebaMultipoleForce))
force.setNonbondedMethod(force.PME)
force.setReciprocalSpaceKernelType(force.ESPC5Kernel)
force.setEwaldErrorTolerance(1e-5)
```

### HIPPO

```python
from openmm import HippoNonbondedForce
from openmm.app import create_hippo_esp_context

force = next(f for f in system.getForces() if isinstance(f, HippoNonbondedForce))
force.setNonbondedMethod(force.PME)
force.setEwaldErrorTolerance(1e-5)
context = create_hippo_esp_context(system, integrator)
```

This function applies the default preset. It creates a mixed-precision context with ESP, automatic meshes and fast damping functions. The user guide explains [the presets](docs/esp/INTEGRATED.md#hippo-esp-presets) and how to use `Simulation`.

### Fixed charges

Follow the AMOEBA example with `NonbondedForce` and select `ESPKernel` or `ESPC2Kernel`. With the nonbonded method `PME`, ESP handles the charges. With `LJPME` it also handles the r⁻⁶ dispersion. The user guide lists the [fixed-charge options](docs/esp/INTEGRATED.md#fixed-charge-coulomb-and-lj-dispersion).

### Available kernels

| OpenMM force | ESP kernels | Precision |
|:---|:---|:---|
| `AmoebaMultipoleForce` | `ESPC5Kernel` (C⁵), `ESPKernel` | single, mixed |
| `HippoNonbondedForce` | `ESPKernel` (C³ in the presets) | single, mixed, double |
| `NonbondedForce` with PME or LJPME | `ESPKernel` (C³), `ESPC2Kernel` (C²) | single, mixed, double |

The exponent in C², C³ and C⁵ is the number of continuous derivatives of the splitting function and the spreading window. The solver selects the mesh. Check the accuracy of a new system against converged PME.

## Documentation

| Page | Content |
|:---|:---|
| [User guide](docs/esp/INTEGRATED.md) | Installation, settings, HIPPO presets and fixed-charge options |
| [Benchmarks](docs/esp/PERFORMANCE_BENCHMARKS.md) | Timings, meshes and errors for AMOEBA, HIPPO and fixed charges |
| [Validation](docs/esp/VALIDATION.md) | Tests and accuracy checks |
| [Paper&nbsp;examples&nbsp;and&nbsp;data](esp-pol-c5/README.md) | Water examples with C³ and C⁵ ESP and checks that need no GPU |
| [Standalone plugin](https://github.com/LiangJiuyang/OpenMM-ESP/blob/standalone-esp-plugin/standalone/README.md) | ESP for AMOEBA and HIPPO with the official OpenMM 8.5.0 wheel. It has neither the C⁵ kernel nor the faster kernels of this fork. |

## Citation

Please cite the paper that introduced ESP and the paper that extends it to polarizable models:

1. Jiuyang Liang, Libin Lu, Alex Barnett, Leslie Greengard and Shidong Jiang. *Accelerating molecular dynamics simulations using fast Ewald summation with prolates*. Nature Communications **17**, 6681 (2026). [doi:10.1038/s41467-026-73232-8](https://doi.org/10.1038/s41467-026-73232-8)
2. Jiuyang Liang, Libin Lu, Alex Barnett, Leslie Greengard and Shidong Jiang. *Accelerating polarizable molecular dynamics using fast Ewald summation with prolates*. Preprint (2026).

<details>
<summary><b>BibTeX</b></summary>

<br>

```bibtex
@article{Liang2026ESP,
  author  = {Liang, Jiuyang and Lu, Libin and Barnett, Alex and
             Greengard, Leslie and Jiang, Shidong},
  title   = {Accelerating molecular dynamics simulations using fast
             {Ewald} summation with prolates},
  journal = {Nature Communications},
  volume  = {17},
  pages   = {6681},
  year    = {2026},
  doi     = {10.1038/s41467-026-73232-8}
}

@misc{Liang2026Polarizable,
  author = {Liang, Jiuyang and Lu, Libin and Barnett, Alex and
            Greengard, Leslie and Jiang, Shidong},
  title  = {Accelerating polarizable molecular dynamics using fast
            {Ewald} summation with prolates},
  note   = {Preprint},
  year   = {2026}
}
```

</details>

To cite the software, use [CITATION.cff](CITATION.cff).

## License

| Part of the code | License |
|:---|:---|
| GPU code, including the ESP solvers for AMOEBA, HIPPO and fixed charges | LGPL 3.0 or later |
| API, Reference and CPU code of OpenMM | MIT |
| ESP tools listed in [LICENSE](LICENSE) | Apache 2.0 |

[NOTICE](NOTICE) credits the upstream projects.
